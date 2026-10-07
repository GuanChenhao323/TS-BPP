#!/usr/bin/env python3
"""Read-only real TRAIN integration probe for the approved reference/scale repair.

Uses actual CanonicalJointBatchAdapter, production retained-vision logical
forward/backward, and captures the z/y/w passed to the REAL effect loss. It NEVER
constructs an optimizer, loads a trained checkpoint, changes a running job, runs
TEST or invents a history/label. Source plan identities are checked by the real
adapter; the plan is not a model input.

Run separate processes for A/B/C/D with identical config, plan, normalizer and
seed. This is an engineering gate, NOT a short-training or semantics result.
"""
from __future__ import annotations
import argparse,hashlib,json,os,pickle,random
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def bound(path,digest):
    if sha(path)!=digest:raise ValueError('SHA256 mismatch: '+str(path))

def jsonable(x):
    import numpy as np,torch
    if isinstance(x,torch.Tensor):return x.detach().cpu().tolist()
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {k:jsonable(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [jsonable(v) for v in x]
    return x

def tensor_digest(policy):
    import torch
    h=hashlib.sha256()
    for name,t in list(policy.named_parameters())+list(policy.named_buffers()):
        v=t.detach().contiguous().cpu()
        h.update((name+str(v.shape)+str(v.dtype)).encode())
        h.update(v.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('resolved-config','normalizer','source-plan'):
        p.add_argument('--'+name,type=Path,required=True);p.add_argument('--'+name+'-sha256',required=True)
    p.add_argument('--arm',choices=list('ABCD'),required=True)
    p.add_argument('--gpu',type=int,required=True)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    for name in ('resolved_config','normalizer','source_plan'):bound(getattr(a,name),getattr(a,name+'_sha256'))
    if a.output.exists():raise ValueError('Refuse to overwrite a diagnostic output')
    plan=json.loads(a.source_plan.read_text())
    if (plan.get('schema')!='tsbpp-refscale-source-plan-1' or plan.get('role')!='train'
            or not isinstance(plan.get('batches'),list) or not 1<=len(plan['batches'])<=4):
        raise ValueError('Require 1..4 explicit TRAIN batches; never TEST')
    for item in plan['batches']:
        if set(item)!={'prompt_uid','paired_prompt_uid','third_prompt_uid','queries'}:
            raise ValueError('Unexpected source-plan fields')
        if not 1<=len(item['queries'])<=100:raise ValueError('Probe limited to batch<=100')
        if any(set(q)!={'episode_uid','start_query'} for q in item['queries']):raise ValueError('Invalid query identity fields')
    os.environ['CUDA_VISIBLE_DEVICES']=str(a.gpu)
    os.environ.setdefault('HF_HUB_OFFLINE','1');os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
    import numpy as np,torch,hydra
    from omegaconf import OmegaConf
    cfg=OmegaConf.load(a.resolved_config)
    lib=cfg.training_state.protocol.get('native_libero_config')
    if lib is not None:
        bound(Path(lib.path),lib.sha256)
        os.environ['LIBERO_CONFIG_PATH']=str(Path(lib.path).parent)
    from tsbpp.refscale_protocol import CONTRACT_ID,model_for_arm
    from tsbpp.refscale_diagnostics import VerifierActivationCapture,effect_objective_summary,boundary_readout_summary
    from tsbpp import structured_training
    from tsbpp.training_reference import ObservedTrainingReference
    from tsbpp.refscale_diagnostics import activation_summary
    from tsbpp.canonical_joint_batch import QueryStart
    from tsbpp.joint_workspace import JointTrainPolicyWorkspace,joint_execution_source_receipt
    from tsbpp.logical_batch_gradients import backward_joint_logical_batch
    from accelerate.utils import send_to_device
    if not torch.cuda.is_available():raise RuntimeError('This entry requires a real CUDA GPU')
    if cfg.joint_data.supervision_mode!='weak_progress' or cfg.joint_data.supervision_provider:
        raise ValueError('Only the approved W data route is allowed')
    random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);torch.cuda.manual_seed_all(a.seed)
    torch.set_num_threads(4)
    model=model_for_arm(OmegaConf.to_container(cfg.model,resolve=True),a.arm)
    policy=hydra.utils.instantiate(OmegaConf.create(model))
    with a.normalizer.open('rb') as f:policy.set_normalizer(pickle.load(f))
    policy.cuda().train()
    before=tensor_digest(policy)
    dataset=hydra.utils.instantiate(cfg.task.dataset)
    if getattr(dataset,'role',cfg.task.dataset.get('role'))!='train':
        dataset.replay_buffer.close();raise ValueError('TRAIN dataset required')
    adapter=JointTrainPolicyWorkspace._adapter(SimpleNamespace(cfg=cfg),dataset)
    visual=OmegaConf.to_container(cfg.joint_training.visual_protocol,resolve=True)
    if visual.pop('name')!='episode-camera-view-temporally-consistent-v1':raise ValueError('Unexpected visual protocol')
    a.output.mkdir(parents=True)
    summaries=[]
    original_effect=structured_training.weak_locator_effect_loss
    original_boundary=structured_training.progress_boundary_loss
    original_prompt=policy.encode_training_prompt
    original_view=ObservedTrainingReference.progress_view
    try:
        for n,item in enumerate(plan['batches']):
            # Fix per-batch model RNG identically across arms; source plan is fixed.
            random.seed(a.seed+n);np.random.seed(a.seed+n);torch.manual_seed(a.seed+n);torch.cuda.manual_seed_all(a.seed+n)
            batch=adapter.build_batch(item['prompt_uid'],[QueryStart(**q) for q in item['queries']],
                paired_prompt_uid=item['paired_prompt_uid'],third_prompt_uid=item['third_prompt_uid'])
            batch=send_to_device(batch,torch.device('cuda'))
            policy.zero_grad(set_to_none=True);effects=[];boundaries=[];prompt_structures=[]
            boundary_indices={};reference_views=[]
            def capture_prompt(prompt):
                result=original_prompt(prompt)
                boundary_indices[result.diagnostics['boundary_logits'].data_ptr()] = result.diagnostics[
                    'internal_boundary_action_indices']
                prompt_structures.append(dict(
                    transition_count=int(result.structure.transition_tokens.shape[1]),
                    state_count=int(result.structure.states.shape[1]),
                    boundary_times=result.diagnostics['boundary_times'].detach().cpu().tolist(),
                    transition_valid=result.diagnostics['transition_valid'].detach().cpu().tolist()))
                return result
            def capture_view(reference,**kw):
                result=original_view(reference,**kw)
                reference_views.append(dict(mode=kw.get('mode','native'),
                    identities=[None if x is None else vars(x) for x in reference.identities],
                    masks_equal=bool(torch.equal(reference.native_valid,reference.valid)),
                    native=activation_summary(reference.native_tokens,reference.native_valid),
                    enriched=activation_summary(reference.tokens,reference.valid),
                    valid_rows=reference.valid.any(-1).detach().cpu().tolist()))
                return result
            def capture_effect(locator_logits,effect_logits,targets,**kw):
                result=original_effect(locator_logits,effect_logits,targets,**kw)
                if 'effect_target' in targets:
                    row=dict(logits=effect_logits.detach().cpu().clone(),
                        targets=targets['effect_target'].detach().cpu().clone(),
                        weights=targets['effect_weight'].detach().cpu().clone(),valid=kw['effect_valid'].detach().cpu().clone())
                    effects.append(row)
                    effect_logits.register_hook(lambda grad,row=row:row.update(actual_logit_gradient=grad.detach().cpu().clone()))
                return result
            def capture_boundary(logits,masks,target,**kw):
                result=original_boundary(logits,masks,target,**kw)
                weights=kw.get('target_weight')
                if weights is None:weights=torch.ones_like(target)
                boundaries.append(boundary_readout_summary(logits,masks[:len(target)],target,weights,
                    threshold=policy.obs_encoder.structure_encoder.boundary_threshold,
                    selected_action_indices=boundary_indices[logits.data_ptr()],eps=kw.get('eps',1e-6)))
                return result
            with VerifierActivationCapture(policy.obs_encoder.verifier,keep_tensors=False) as cap,\
                    patch.object(policy,'encode_training_prompt',side_effect=capture_prompt),\
                    patch.object(ObservedTrainingReference,'progress_view',capture_view),\
                    patch.object(structured_training,'weak_locator_effect_loss',side_effect=capture_effect),\
                    patch.object(structured_training,'progress_boundary_loss',side_effect=capture_boundary):
                report=backward_joint_logical_batch(policy,policy,batch,microbatch_size=len(item['queries']),
                    autocast=lambda:torch.autocast('cuda',dtype=torch.bfloat16),
                    visual_protocol=dict(visual,global_seed=a.seed,optimizer_step=n))
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in policy.parameters()):
                raise RuntimeError('Nonfinite parameter gradient')
            coefficient=policy.loss_weights.match
            for row in effects:
                row['summary']=effect_objective_summary(row['logits'],row['targets'],row['weights'],row['valid'],coefficient=coefficient)
            parent=a.output/f'batch_{n:02d}';parent.mkdir()
            torch.save(effects,parent/'actual_effect_loss_tensors.pt')
            summary=dict(arm=a.arm,source_plan=item,optimizer_updates=0,logical_report=report,
                activations=dict(cap.records),boundary_intervals=boundaries,prompt_structures=prompt_structures,
                reference_views=reference_views,
                effect_summaries=[row['summary'] for row in effects],
                verifier_gradient=[dict(name=name,l2=None if par.grad is None else float(par.grad.detach().float().norm()))
                    for name,par in policy.obs_encoder.verifier.named_parameters()])
            (parent/'report.json').write_text(json.dumps(jsonable(summary),indent=2,allow_nan=False)+'\n')
            summaries.append(dict(batch=n,report_sha256=sha(parent/'report.json'),
                                  tensors_sha256=sha(parent/'actual_effect_loss_tensors.pt')))
            del batch,effects,report
        if tensor_digest(policy)!=before:raise RuntimeError('Zero-update probe changed parameters/buffers')
        result=dict(status='zero_update_probe_complete',contract_id=CONTRACT_ID,arm=a.arm,optimizer_updates=0,
            initial_final_tensor_sha256=before,model_recipe=model,executed_package=joint_execution_source_receipt(),
            source_config_sha256=a.resolved_config_sha256,source_plan_sha256=a.source_plan_sha256,
            normalizer_sha256=a.normalizer_sha256,batches=summaries,
            scope='real source/graph check at fresh initialization; no training, recovery or final model claim')
        (a.output/'summary.json').write_text(json.dumps(jsonable(result),indent=2,allow_nan=False)+'\n')
        print(json.dumps(dict(status=result['status'],arm=a.arm,optimizer_updates=0)))
    finally:dataset.replay_buffer.close()

if __name__=='__main__':main()
