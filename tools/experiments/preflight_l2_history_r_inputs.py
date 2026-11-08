"""CPU-only full-data checks before the registered R-only run starts."""
import argparse
import copy
import hashlib
import json
import pickle
import random
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--labels-sha256',required=True);a=p.parse_args()
    import hydra
    import numpy as np
    import torch
    from omegaconf import OmegaConf
    from tsbpp.cross_episode_batching import shared_prompt_batch_scope
    from ksp11.data import KSP11Dataset
    from ksp11.workspace import data_config,warm_start_ksp11
    from ksp10.workspace import warm_start_ksp10
    from ksp11 import config as C
    from ksp11.eval import labels_module
    torch.set_num_threads(4)
    OmegaConf.register_new_resolver('eval',eval,replace=True)
    cfg=OmegaConf.load(a.run/'resolved_config.yaml')
    result={'status':'checking','gpu_used':False}
    def save(): (a.run/'input_equivalence.json').write_text(json.dumps(result,indent=2)+'\n')
    save()
    with shared_prompt_batch_scope():
        dataset=hydra.utils.instantiate(cfg.task.dataset)
        normalizer=dataset.get_normalizer()
        with (a.reference/'normalizer.pkl').open('rb') as f: reference=pickle.load(f)
        ns,rs=normalizer.state_dict(),reference.state_dict()
        assert set(ns)==set(rs)
        assert all(torch.equal(ns[k],rs[k]) for k in ns),'normalizer values changed'
        result.update(normalizer_tensor_equal=True,normalizer_tensors=len(ns));save()
        pcfg=OmegaConf.to_container(cfg.task.dataset,resolve=True)
        pcfg.update(only_prompt=True,training_split_info=dataset.get_training_split_info(),
                    replay_buffer=dataset.replay_buffer,dataset_path=None)
        prompt_dataset=hydra.utils.instantiate(pcfg);dataset.set_ignore_prompt(True)
        KSP11Dataset.data_config=data_config(cfg)
        adapter=KSP11Dataset(dataset,OmegaConf.to_container(cfg.dataloader,resolve=True),cfg.task.shape_meta,True,prompt_dataset)
        def sample(mode):
            torch.manual_seed(90210);np.random.seed(90210);random.seed(90210)
            adapter.cfg11['r_selection']=mode
            sample=adapter[0]
            return sample,(torch.get_rng_state().clone(),np.random.get_state(),random.getstate())
        base,rng_base=sample('hard');candidate,rng_new=sample('short_history')
        def same(x,y):
            if torch.is_tensor(x): torch.testing.assert_close(x,y,rtol=0,atol=0,equal_nan=True)
            elif isinstance(x,np.ndarray): assert np.array_equal(x,y,equal_nan=True)
            elif isinstance(x,dict):
                assert set(x)==set(y)
                for k in x:same(x[k],y[k])
            elif isinstance(x,(tuple,list)):
                assert len(x)==len(y)
                for v,w in zip(x,y):same(v,w)
            else: assert x==y
        same(base['obs'],candidate['obs']);same(base['action'],candidate['action']);same(rng_base,rng_new)
        same(base['metadata']['ksp_query_index'],candidate['metadata']['ksp_query_index'])
        for key,value in candidate['ksp11_history']['obs'].items():same(value[:,-1],candidate['obs'][key][:,-1])
        result.update(shared_batch_equal=True,shared_sampling_rng_equal=True,history_current_equal=True,
                      query_indices=candidate['metadata']['ksp_query_index'].tolist());save()
        dataset.replay_buffer.close()
    del dataset,prompt_dataset,adapter,base,candidate
    selection=json.loads((a.run/'selection.json').read_text())
    store=labels_module().LabelStore(cfg.ksp9_data.ksp11_labels_root)
    rows=[]
    for uid in sorted(selection['train_episode_uids']):
        raw=store.path(uid).read_bytes();rows.append((uid,hashlib.sha256(raw).hexdigest(),len(raw)))
    digest=hashlib.sha256(json.dumps(rows,separators=(',',':')).encode()).hexdigest()
    assert len(rows)==6220 and digest==a.labels_sha256,(len(rows),digest)
    (a.run/'label_fingerprints.json').write_text(json.dumps(rows,separators=(',',':'))+'\n')
    result.update(label_count=len(rows),label_content_sha256=digest);save()
    def tensor_hash(t):
        t=t.detach().cpu().contiguous()
        return hashlib.sha256(t.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()
    # Build the real L2 twin, including the same Stage 0 warm start. No copied candidate parameters.
    baseline=copy.deepcopy(cfg.model)
    baseline._target_='ksp10.policy.KSP10Policy'
    baseline.obs_encoder._target_='ksp10.policy.KSP10ObsEncoder'
    baseline.obs_encoder.ksp10=C.ksp10_view(C.resolve(OmegaConf.to_container(baseline.obs_encoder.ksp11,resolve=True)))
    del baseline.obs_encoder.ksp11
    baseline.ksp10_train=C.split_train(C.resolve_train(OmegaConf.to_container(baseline.ksp11_train,resolve=True)))[0]
    del baseline.ksp11_train
    torch.manual_seed(int(cfg.training.seed))
    model=hydra.utils.instantiate(baseline);warm_start_ksp10(model,cfg.ksp9_init.checkpoint)
    expected={k:(list(v.shape),tensor_hash(v)) for k,v in model.state_dict().items() if torch.is_tensor(v)}
    del model
    torch.manual_seed(int(cfg.training.seed))
    model=hydra.utils.instantiate(cfg.model);warm_start_ksp11(model,cfg.ksp9_init.checkpoint)
    actual=model.state_dict()
    for name,(shape,digest) in expected.items():
        value=actual[name]
        if list(value.shape)!=shape:
            assert name.startswith('model.') and name.endswith('cond_encoder.1.weight'),name
            assert list(value.shape)==[shape[0],shape[1]+8*768]
            assert not value[:,shape[1]:].count_nonzero(),name
            value=value[:,:shape[1]]
        assert tensor_hash(value)==digest,name
    result.update(shared_initialization_equal=True,shared_tensors=len(expected),status='passed');save()
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
