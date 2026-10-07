import os,json,hashlib,random
from pathlib import Path
from types import SimpleNamespace
import numpy as np,torch,hydra
from omegaconf import OmegaConf
from tsbpp.joint_workspace import JointTrainPolicyWorkspace
from tsbpp.joint_task_batching import JointBatchedByTaskDataset
from tsbpp.training_reference import sample_past_reference
run=Path('/data/guanchenhao/ts_bpp/runs/ts_bpp_W_CRPA_chain311_7epochs_seed0_20261006_perf12_6gpu')
out=Path('/data/guanchenhao/ts_bpp/audit/refscale_20261007')
cfg=OmegaConf.load(run/'resolved_config.yaml')
torch.set_num_threads(4)
dataset=hydra.utils.instantiate(cfg.task.dataset)
adapter=JointTrainPolicyWorkspace._adapter(SimpleNamespace(cfg=cfg),dataset)
aud=Path('/data/guanchenhao/ts_bpp/audit/perf08_20261006/epoch1_effect_gradient_3batch_v4')
batches=[];receipts=[]
for file in sorted(aud.glob('batch_*/diagnosis.json')):
    record=json.loads(file.read_text());prov=record['provenance'];d=prov['adapter_diagnostics']
    prompt=next(iter(d['clock_receipts']))
    refs=adapter.refs
    eligible=[uid for uid,r in refs.items() if r.task_uid==refs[prompt].task_uid and r.role==dataset.role and uid!=prompt and dataset.sampler.mask[adapter.positions[uid]]]
    candidates=tuple(uid for uid in adapter.pair_provider.candidate_prompt_uids(prompt) if uid in eligible)
    pair,third=adapter.pair_provider.choose_independent_prompt_uids(prompt,candidates,count=2)
    for uid,key in ((pair,'paired_prompt_visual_sources'),(third,'third_prompt_visual_sources')):
        _,clock,indices=adapter._clock(uid)
        actual=dict(prompt_raw_obs_indices=indices.obs_source_index[::20].tolist(),prompt_terminal_raw_obs_index=int(indices.terminal_obs_source_index))
        if actual!=d[key]:raise AssertionError('Audited alternate identity ordering mismatch')
    queries=[];present=0;missing=0
    for uid,raw in zip(prov['query_uids'],prov['query_meta']['observation_index']):
        _,clock,indices=adapter._clock(uid)
        logical=np.flatnonzero(indices.obs_source_index==raw)
        if len(logical)!=1:raise AssertionError('No unique actual logical query index')
        queries.append(dict(episode_uid=uid,start_query=int(logical[0])))
        chosen=sample_past_reference(uid,int(raw),clock['obs_time'],clock['manual_reset'],short_seconds=cfg.joint_data.max_history_seconds)
        present+=chosen is not None;missing+=chosen is None
    batches.append(dict(prompt_uid=prompt,paired_prompt_uid=pair,third_prompt_uid=third,queries=queries))
    receipts.append(dict(audit_path=str(file),audit_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),query_rows=len(queries),reference_present=present,reference_missing=missing,raw_to_logical_index_verified=True,alternate_source_visual_indices_match=True))
plan=dict(schema='tsbpp-refscale-source-plan-1',role='train',batches=batches)
(out/'real_source_plan.json').write_text(json.dumps(plan,indent=2)+'\n')
(out/'real_source_plan_receipt.json').write_text(json.dumps(dict(scope='Exact query identities/raw clocks from previous real audit; A/B/C recovered and checked against actual native source maps',receipts=receipts),indent=2)+'\n')
random.seed(0);np.random.seed(0);torch.manual_seed(0)
source=JointBatchedByTaskDataset(adapter,OmegaConf.to_container(cfg.dataloader,resolve=True),balanced=cfg.training.group_dataloader_by_task.balanced)
order=torch.randperm(len(source))[:100].tolist()
plans=[]
for i in order:
    p=source.plan_batch(i)
    plans.append(dict(task_name=p.task_name,prompt_uid=p.prompt_uid,paired_prompt_uid=p.paired_prompt_uid,third_prompt_uid=p.third_prompt_uid,queries=[vars(x) for x in p.queries],selected_indices=list(p.selected_indices),native_batch_index=i))
(out/'short_source_plan.json').write_text(json.dumps(dict(schema='tsbpp-refscale-short-source-plan-1',role='train',seed=0,native_epoch_batches=len(source),updates=100,plans=plans),indent=2)+'\n')
print(json.dumps(dict(status='source_plans_prepared',zero=receipts,short_updates=len(plans),native_epoch_batches=len(source)),indent=2))
dataset.replay_buffer.close()
