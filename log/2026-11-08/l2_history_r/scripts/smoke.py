"""Three engineering optimizer updates on an archived real train batch; no efficacy claim."""
import argparse, copy, hashlib, json, os, pickle, random, time
from pathlib import Path

p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args();root=a.root
import numpy as np
import torch
import hydra
from omegaconf import OmegaConf
from ksp11.workspace import warm_start_ksp11
from ksp11 import keyframes as KF
from ksp11.trace import summarize_trace11, trace_summary11
from behavior_prompting.common.pytorch_util import move_batch_to_device


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(8<<20),b''): h.update(chunk)
    return h.hexdigest()


def write(report):
    (root/'smoke.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


report=dict(status='initializing',engineering_only=True,optimizer_updates=3,
            formal_epochs=7,formal_training_started=False,full_dataset_training=False,
            schedule_tested=False,source_manifest_sha256=sha(root/'source_manifest.json'))
write(report)
try:
    torch.set_num_threads(4);torch.manual_seed(0);np.random.seed(0);random.seed(0)
    OmegaConf.register_new_resolver('eval',eval,replace=True)
    cfg=OmegaConf.load(root/'resolved_config.yaml')
    report['config_sha256']=sha(root/'resolved_config.yaml')
    policy=hydra.utils.instantiate(cfg.model)
    warm=warm_start_ksp11(policy,root/'inputs/stage0.ckpt')
    (root/'warm_start.json').write_text(json.dumps(warm,indent=2)+'\n')
    with (root/'inputs/normalizer.pkl').open('rb') as f: normalizer=pickle.load(f)
    with (root/'inputs/reference_normalizer.pkl').open('rb') as f: reference=pickle.load(f)
    actual,expected=normalizer.state_dict(),reference.state_dict()
    assert set(actual)==set(expected)
    assert all(torch.equal(actual[k],expected[k]) for k in actual)
    policy.set_normalizer(normalizer)
    # The native workspace normally supplies this curriculum length. This isolated smoke has three updates.
    policy.ksp_total_train_steps=3
    report.update(engineering_curriculum_steps=3,optimizer_lr=float(cfg.optimizer.lr))
    batch=torch.load(root/'inputs/validation_batch.pt',map_location='cpu',weights_only=False)
    report.update(batch_size=int(batch['action'].shape[0]),batch_sha256=sha(root/'inputs/validation_batch.pt'),
                  common_normalizer_tensors=len(actual),cond_layout=policy.cond_layout(),
                  spatial_weights_loaded=warm['spatial_backbone']['weights_loaded'])
    assert report['cond_layout']==dict(l2=22*768,slow=0,explicit=8*768)
    enc=policy.obs_encoder
    assert set(dict(enc.ksp11_slow.named_children()))=={'corr','history_reader'}
    assert not enc.obs_dropout_installed
    assert enc.ksp11_slow.history_reader.n_slots==4
    policy.to('cuda').train()
    batch=move_batch_to_device(batch,torch.device('cuda'))
    optimizer=policy.get_optimizer(**OmegaConf.to_container(cfg.optimizer,resolve=True))
    ema=hydra.utils.instantiate(cfg.ema,parameters=policy.parameters())
    losses=[];seconds=[];gradients=[]
    torch.cuda.reset_peak_memory_stats()
    for step in range(3):
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize();started=time.monotonic()
        with torch.autocast('cuda',dtype=torch.bfloat16): loss=policy.compute_loss(batch)
        assert torch.isfinite(loss)
        loss.backward()
        reader=enc.ksp11_slow.history_reader
        names={'query':reader.q_proj.weight,'key':reader.key_mlp[0].weight,
               'history':reader.history_encoder.layers[0].self_attn.in_proj_weight,
               'candidate':reader.candidate_encoder.layers[0].self_attn.in_proj_weight}
        row={k:float(v.grad.abs().max()) for k,v in names.items()}
        assert all(np.isfinite(list(row.values())))
        gradients.append(row)
        torch.nn.utils.clip_grad_norm_(policy.parameters(),float(cfg.training.clip_grad_norm),error_if_nonfinite=True)
        optimizer.step();ema.step(policy.parameters())
        torch.cuda.synchronize();seconds.append(time.monotonic()-started);losses.append(float(loss.detach()))
        report.update(status='training',completed_updates=step+1,losses=losses,step_seconds=seconds,
                      reader_gradients=gradients,offset_diagnostics=enc._ee_diag,
                      peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated())
        write(report);print(json.dumps(report),flush=True)
    assert all(v>0 for v in gradients[-1].values()),gradients
    assert report['offset_diagnostics']['ksp11_e_cam_err_px']<1.0
    assert report['offset_diagnostics']['ksp11_e_valid_frac']>0
    # Persist the trained and EMA weights, reload through the real policy, then predict.
    policy.to('cpu');ema.to('cpu')
    trained=copy.deepcopy(policy.state_dict())
    ema.copy_to(policy.parameters())
    ckpt=root/'checkpoints/smoke_final.ckpt';ckpt.parent.mkdir()
    import dill
    torch.save({'cfg':cfg,'state_dicts':{'model':trained,'ema_model':policy.state_dict()},
                'optimizer':optimizer.state_dict(),'engineering_only':True},ckpt,pickle_module=dill)
    report['generated_weights']=[dict(path=str(ckpt),sha256=sha(ckpt),bytes=ckpt.stat().st_size)]
    del trained,optimizer,ema,policy
    torch.cuda.empty_cache()
    payload=torch.load(ckpt,map_location='cpu',pickle_module=dill,weights_only=False)
    policy=hydra.utils.instantiate(cfg.model)
    keys=policy.load_state_dict(payload['state_dicts']['ema_model'],strict=True)
    del payload
    report['strict_ema_reload']=dict(missing=keys.missing_keys,unexpected=keys.unexpected_keys)
    policy.to('cuda').eval()
    enc=policy.obs_encoder
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        policy.prompt(batch['obs']['prompt'])
        world=batch['ksp9_query_world'].float()
        if world.max()>1: world=world/255.0
        enc.current_world_img=world
        obs={k:v for k,v in batch['obs'].items() if k!='prompt'}
        obs['ksp11_history']=batch['ksp11_history']
        result=policy.predict_action(obs,need_weights=True)
    assert torch.isfinite(result['action']).all()
    kinds=enc.trace['ksp11_kind']
    assert set(kinds.tolist())<=set(KF.type_index(k) for k in KF.EXPLICIT_KINDS)
    assert enc.trace['ksp11_valid'].shape[1]==4
    assert enc.trace['ksp11_valid_w'].shape[1]==4
    arr=summarize_trace11([0],[enc.trace],0)
    np.savez_compressed(root/'smoke_trace.npz',**arr)
    report.update(status='passed',prediction_shape=list(result['action'].shape),trace_summary=trace_summary11(arr),
                  checkpoint_cleanup_pending=True)
    write(report);print(json.dumps(report),flush=True)
except Exception as e:
    report.update(status='failed',error=f'{type(e).__name__}: {e}');write(report);raise
