"""Build explicit full-run registration and queue plan from committed runtime files."""
from pathlib import Path
import copy,hashlib,json,subprocess,sys
import yaml
sys.path.insert(0,str(Path.cwd()/'implementation'))
from ksp11 import config as C
root=Path.cwd();out=root/'log/2026-11-08/l2_history_r_full7';commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
code='/mnt/data/gch/home_guanchenhao/BPP_cvpr_l2_history_r_'+commit[:7]
name='l2_history_r_full7_20261108';group='/mnt/data/gch/data_guanchenhao/ts_bpp/runs/short_history_20261107';run=group+'/'+name
source=code+'/run_sources/'+name;py='/data/guanchenhao/envs/bpp-cu128/bin/python';ref='/mnt/data/gch/data_guanchenhao/ts_bpp/runs/k112_screen_B_rep1'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
lock=json.loads((root/'docs/design/experiment_lock_20261030.json').read_text())
base=yaml.safe_load((root/lock['reference_config']).read_text());cfg=copy.deepcopy(base)
recipe=yaml.safe_load((root/'implementation/ksp11/configs/ksp12_chain_l2_history_r.yaml').read_text())
cfg['model']['obs_encoder']['ksp11'].update(recipe['encoder'])
cfg['model']['obs_encoder']['ksp11'].update(spatial_weights=base['model']['obs_encoder']['ksp11']['spatial_weights'],corr_camera=base['model']['obs_encoder']['ksp11']['corr_camera'])
cfg['model']['ksp11_train'].update(obs_dropout=0.0,log_every=50)
cfg['training_state']['stop_after_epoch']=None
cfg['training_state']['storage_budget']['root']=group
cfg['training_state']['protocol']['ksp_variant']=recipe['name']
receipts={}
for folder in ['implementation/'+n for n in ['tsbpp','ksp','ksp7','ksp9','ksp10','ksp11']]+['tools/'+n for n in ['ksp','ksp9','ksp10','ksp11']]:
 for p in sorted((root/folder).rglob('*.py')):
  if 'tests' not in p.parts and '__pycache__' not in p.parts:receipts[str(p.relative_to(root))]=sha(p)
for n in ['train_bpp_formal.py','evaluate_author_bpp.py','check_native_policy.py']:receipts['tools/'+n]=sha(root/'tools'/n)
cfg['training_state']['protocol']['implementation_files']=receipts
old_receipts=base['training_state']['protocol']['implementation_files']
assert set(old_receipts)<=set(receipts),'Unexpected runtime source removal'
source_delta={p:h for p,h in receipts.items() if old_receipts.get(p)!=h}
def diff(a,b,path=()):
 if isinstance(a,dict) and isinstance(b,dict):
  assert set(a)<=set(b),(path,'removed field')
  return [d for k in b for d in diff(a.get(k),b[k],path+(k,))]
 return [] if a==b else [dict(path=list(path),value=b)]
deltas=[d for d in diff(base,cfg) if d['path'][:3]!=['training_state','protocol','implementation_files']]
variant=dict(purpose='User explicitly requested full seven-epoch R-only training after predecessor, then epoch-7 clean and 5cm evaluation; screening exception recorded in protocol.',
 config_overrides=deltas,source_sha256_overrides=source_delta,eval_overrides=[{'path':['ksp11','switches'],'value':C.switches(C.resolve(cfg['model']['obs_encoder']['ksp11']))}],
 preparation_overrides={'variant':recipe['name']},eval_checkpoint_name='epoch_0007_ema.ckpt',source_revision=commit,
 protocol='docs/design/l2_history_r_full7_protocol_20261108.md')
lock['approved_variants']['l2_history_r_full7_clean']=variant
reloc=copy.deepcopy(variant);reloc['eval_overrides'].append({'path':['relocation'],'value':{'enabled':True,'params':{'distance_m':0.05}}})
lock['approved_variants']['l2_history_r_full7_reloc05']=reloc
(out/'experiment_lock.json').write_text(json.dumps(lock,indent=2)+'\n')
(out/'registration.json').write_text(json.dumps({'code_commit':commit,'variants':{k:lock['approved_variants'][k] for k in ['l2_history_r_full7_clean','l2_history_r_full7_reloc05']}},indent=2)+'\n')
(out/'source_manifest.json').write_text(json.dumps(receipts,indent=2)+'\n')
lockpath=run+'/experiment_lock.json';verifier=code+'/tools/experiments/check_experiment_lock.py'
common=[py,verifier,'--lock',lockpath,'--config',run+'/resolved_config.yaml','--preparation',run+'/preparation.json','--source-root',source]
check=common+['--variant','l2_history_r_full7_clean','--normalizer',ref+'/normalizer.pkl','--selection',run+'/selection.json','--verify-assets','--check-environment']
inputs=[py,code+'/tools/experiments/preflight_l2_history_r_inputs.py','--run',run,'--reference',ref,'--labels-sha256','55caebf16ff6f55b9e5778ce82db3aa41e76fadf54c0822f66b7919e12ce8ce9']
eval_base=json.loads((root/lock['reference_eval_run']).read_text())['command'][1:]
def replace_arg(cmd,flag,value):
 if flag in cmd:cmd[cmd.index(flag)+1]=str(value)
 else:cmd += [flag,str(value)]
evaluations=[]
for label,gpu,key in [('clean',0,'l2_history_r_full7_clean'),('reloc05',1,'l2_history_r_full7_reloc05')]:
 target=run+'/eval/'+label;cmd=list(eval_base)
 if '--allow-busy-gpu' in cmd:cmd.remove('--allow-busy-gpu')
 for flag,value in {'--checkpoint':run+'/checkpoints/epoch_0007_ema.ckpt','--checkpoint-sha256':'{checkpoint_sha256}','--bpp-root':'/home/guanchenhao/BPP','--gpu':gpu,'--out':target,'--batching':'by-prompt','--state-key':'ema_model','--prompt-slots':10}.items():replace_arg(cmd,flag,value)
 if label=='reloc05':cmd += ['--relocation','--relocation-param','distance_m=0.05']
 evaluations.append(dict(name=label,out=target,command=[py,source+'/tools/ksp/eval_run.py',*cmd],verify_command=common+['--variant',key,'--eval-run',target+'/run.json','--eval-trials',target+'/trials']))
helpers=['tools/experiments/check_experiment_lock.py','tools/experiments/preflight_l2_history_r_inputs.py','tools/experiments/queue_l2_history_r_full7.py']
env=dict(PYTHONPATH=f'{source}/implementation:{source}/tools:/home/guanchenhao/BPP:/home/guanchenhao/BPP/deps/LIBERO:/home/guanchenhao/BPP/deps/robomimic',
 HF_HOME='/data/guanchenhao/hf_cache',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',WANDB_MODE='disabled',PYNPUT_BACKEND='dummy',MUJOCO_GL='egl',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',TMPDIR='/tmp/tsbpp_l2_history_r_full7',PYTHONUNBUFFERED='1',KSP_LOG_DIR=run,LIBERO_CONFIG_PATH=run+'/libero_config')
plan=dict(run=run,source=source,code=code,commit=commit,predecessor=group+'/screen8_v2',predecessor_config_sha256='bc31c73c156d6380374db0e07ef2bf93b99663665a94cbea8f46dc4fc8604350',
 environment=env,pinned_helpers={code+'/'+p:sha(root/p) for p in helpers},storage_root=group,storage_headroom_bytes=160_000_000_000,
 preflight_command=check,input_check_command=inputs,train_command=[py,'-m','torch.distributed.run','--standalone','--nproc_per_node=8',source+'/tools/ksp11/train_ksp11.py','--worker','--out',run],evaluations=evaluations)
(out/'queue_plan.json').write_text(json.dumps(plan,indent=2)+'\n')
(out/'expected_config.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
print(json.dumps({'commit':commit,'code':code,'run':run,'source_files':len(receipts),'config_changes':['/'.join(d['path']) for d in deltas]},indent=2))
