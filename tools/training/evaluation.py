"""Fixed-checkpoint, paired evaluation with protocol-defined thresholds."""
import argparse
import copy
from pathlib import Path
from datetime import datetime,timezone
import sys
from tools.training.cache import Cache,read,sha,write
from tools.training.config import ROOT,require
import tools.training.backend as backend
sys.path.insert(0,str(ROOT/'tools/experiments'))
import check_experiment_lock as checker
import evaluate_action_cross_screen as legacy_eval
from nas_paths import normalize


def trials(directory, count):
    result={}
    for file in sorted(directory.glob('*/*.json')):
        row=read(file)
        key=tuple(row[k] for k in ('task_uid','init_index','prompt_episode_uid','prompt_index'))
        require(row['status']=='ok' and key not in result,'Incomplete/duplicate evaluation trial')
        result[key]=row
    require(len(result)==count,f'Expected {count} complete paired trials')
    return result


def completed_attempt(out, count):
    if not out.exists():return False
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        try:command=path.read_bytes().replace(b'\x00',b' ').decode(errors='replace')
        except OSError:continue
        require(not ('eval_run.py' in command and str(out) in command),'Evaluation is still running: '+str(out))
    try:
        if read(out/'run.json').get('status')=='success':
            trials(out/'trials',count)
            return True
    except (OSError,ValueError,KeyError):pass
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out.rename(out.with_name(out.name+'.incomplete.'+stamp))
    return False


def report(baseline, candidate, threshold):
    import numpy as np
    require(baseline.keys()==candidate.keys(),'Actual task/init/prompt pairs differ')
    grouped={}; regressions=[]; improvements=[]
    for key in sorted(baseline):
        a,b=baseline[key],candidate[key]
        require(a.get('relocation')==b.get('relocation') and a['transform']==b['transform'], 'Actual reset relocation or prompt frames differ')
        x,y=int(a['success']),int(b['success']);grouped.setdefault(key[0],[]).append((x,y))
        if x and not y:regressions.append(b['trial_id'])
        if y and not x:improvements.append(b['trial_id'])
    n=len(candidate);require(n==threshold['trials'],'Wrong evaluation sample count')
    rng=np.random.default_rng(0);boots=np.zeros(10000);tasks={}
    for task,values in grouped.items():
        arr=np.asarray(values);delta=arr[:,1]-arr[:,0]
        boots+=delta[rng.integers(0,len(delta),(10000,len(delta)))].sum(1)/n
        tasks[task]=dict(reference_successes=int(arr[:,0].sum()),candidate_successes=int(arr[:,1].sum()),trials=len(arr))
    successes=sum(t['candidate_successes'] for t in tasks.values())
    return dict(passed=successes>=threshold['min_successes'],candidate_successes=successes,trials=n,
                min_successes=threshold['min_successes'],per_task=tasks,regressions=regressions,improvements=improvements,
                paired_difference_95_ci=(100*np.quantile(boots,[.025,.975])).tolist())


def evaluate(run, exp, protocol, manager):
    prep=read(run/'preparation.json');source=Path(prep['source_root']);cfg=backend.load(run/'resolved_config.yaml')
    epoch=exp['training']['stop_after_epoch'];checkpoint=run/f'checkpoints/epoch_{epoch:04d}_ema.ckpt'
    ckpt_sha=sha(checkpoint);r=read(prep['registration_path'])
    backend.verify_baselines(prep,r,Cache(exp['cache']['root']))
    sys.path.insert(0,str(source/'implementation'))
    from ksp11 import config as C
    from ksp10 import config as C10
    encoder=C.resolve(cfg['model']['obs_encoder']['ksp11'])
    env=backend.environment(source,prep,run);env.pop('CUDA_VISIBLE_DEVICES',None)
    results={}
    for condition,threshold in protocol['screen']['conditions'].items():
        reference_dir=Path(protocol['reference_evaluation'])/condition
        ref=checker.load(reference_dir/'run.json');out=run/'eval'/condition
        if not completed_attempt(out,threshold['trials']):
            out.parent.mkdir(parents=True,exist_ok=True)
            command=legacy_eval.eval_command(ref,source,prep,checkpoint,ckpt_sha,exp['runtime']['gpus'][0],out)
            command=legacy_eval.replace_argument(command,'--prompt-slots',ref['prompt_slots'])
            command=legacy_eval.replace_argument(command,'--batching',ref['batching'])
            command[0]=exp['runtime']['python']
            manager.command('eval_'+condition,command,env)
        actual=read(out/'run.json');require(actual['checkpoint_sha256']==ckpt_sha,'Wrong evaluation checkpoint')
        lock=copy.deepcopy(read(run/'experiment_lock.json'))
        lock.update(reference_eval_run=str(reference_dir/'run.json'),eval_locked_paths=[list(p) for p in legacy_eval.EVAL_PATHS],
                    evaluation_pairing=r['evaluation_pairing'])
        variant=lock['approved_variants']['experiment'];variant['eval_checkpoint_name']=checkpoint.name
        variant['eval_overrides']=[dict(path=list(p),value=normalize(checker.get(ref,p))) for p in legacy_eval.EVAL_PATHS if normalize(checker.get(ref,p))!=checker.get(ref,p)]
        variant['eval_overrides'] += [dict(path=['ksp11','switches'],value=C.switches(encoder)),
                                     dict(path=['ksp11','ksp10_switches'],value=C10.switches(C.ksp10_view(encoder)))]
        path=run/f'eval_lock_{condition}.json';write(path,lock)
        args=argparse.Namespace(lock=path,variant='experiment',config=None,preparation=None,source_root=None,
            verify_assets=False,normalizer=None,selection=None,check_environment=False,eval_run=out/'run.json',eval_trials=out/'trials')
        errors,_=checker.check(args);require(not errors,'\n'.join(errors))
        results[condition]=report(trials(reference_dir/'trials',threshold['trials']),trials(out/'trials',threshold['trials']),threshold)
        write(run/'screening_result.json',dict(status='evaluating',conditions=results,formal_training_started=False))
    write(run/'screening_result.json',dict(status='complete',passed=all(x['passed'] for x in results.values()),
        conditions=results,checkpoint_sha256=ckpt_sha,formal_training_started=False,
        data_comparison=read(run/'asset_preflight.json').get('comparison_limit')))
