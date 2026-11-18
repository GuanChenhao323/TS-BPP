"""Fixed-checkpoint, paired evaluation with protocol-defined thresholds."""
import argparse
import copy
from pathlib import Path
from datetime import datetime,timezone
import sys
from tools.training.cache import Cache,read,sha,write
from tools.training.config import ROOT,digest,require
from tools.training.runtime import reserve_gpus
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


def completed_attempt(out, count, plan_id=None):
    if not out.exists():return False
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        try:command=path.read_bytes().replace(b'\x00',b' ').decode(errors='replace')
        except OSError:continue
        require(not ('eval_run.py' in command and str(out) in command),'Evaluation is still running: '+str(out))
    marker = out / 'parallel_plan.json'
    if plan_id and marker.is_file():
        if read(marker) == plan_id:
            return False  # Revalidate each published shard, including its trajectories.
    else:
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


def shard_rows(directory, task, plan_id, count):
    receipt = read(directory / '.shard')
    require(receipt['plan_id'] == plan_id and receipt['status'] == 'success', f'Stale shard: {directory}')
    info, = receipt['tasks']
    require((info['task_uid'], info['stem']) == (task['task_uid'], task['stem']), f'Wrong task: {directory}')
    order = receipt['init_order']
    require(sorted(order) == list(range(count)), f'Wrong initial states: {directory}')
    rows = []
    for index in order:
        path = directory / f'init_{index:03d}.json'
        row = read(path)
        require(row['status'] == 'ok' and row['task_uid'] == task['task_uid'] and
                row['init_index'] == index and row['condition'] == receipt['label'] and
                path.with_suffix('.npz').is_file(), f'Incomplete rollout: {path}')
        rows.append(row)
    require(len(list(directory.glob('*.json'))) == count, f'Extra trial records: {directory}')
    return receipt, rows


def pending_tasks(out, condition, ref, plan_id, attempt):
    (out / 'trials').mkdir(parents=True, exist_ok=True)
    write(out / 'parallel_plan.json', plan_id)
    jobs = []
    tasks = ref['tasks']
    require(len({t['stem'] for t in tasks}) == len({t['task_uid'] for t in tasks}) == len(tasks),
            f'Duplicate reference tasks: {condition}')
    for task in tasks:
        stem = task['stem']
        require(stem and Path(stem).name == stem and stem != '..', f'Invalid task stem: {stem}')
        directory = out / 'trials' / stem
        if directory.exists():
            try:
                shard_rows(directory, task, plan_id, ref['n_inits'])
                continue
            except (ValueError, OSError, KeyError, TypeError):
                archive = attempt / 'incomplete' / condition / stem
                archive.parent.mkdir(parents=True, exist_ok=True)
                directory.rename(archive)
        jobs.append(dict(condition=condition, uid=task['task_uid'], stem=stem, plan_id=plan_id,
                         seconds=task.get('elapsed_seconds', 0)))
    if jobs:
        write(out / 'run.json', dict(status='evaluating', plan_id=plan_id))
    return jobs


def merge_condition(out, ref, plan_id, command, ckpt_sha):
    from tools.ksp.eval_run import argument_parser, summarize
    rows, tasks, workers, starts = [], [], {}, []
    first = None
    for task in ref['tasks']:
        receipt, batch = shard_rows(out/'trials'/task['stem'], task, plan_id, ref['n_inits'])
        require(receipt['checkpoint_sha256'] == ckpt_sha, 'Shard checkpoint differs')
        if first is None:
            first = receipt
        for path in legacy_eval.EVAL_PATHS:
            require(checker.get(receipt, path) == checker.get(first, path),
                    f'Shard protocol differs at {path}: {task["stem"]}')
        rows.extend(batch)
        tasks.extend(receipt['tasks'])
        starts.append(receipt['started_utc'])
        workers[task['stem']] = dict(gpu=receipt['gpu'], worker_dir=receipt['worker_dir'])
    require(first is not None, 'Empty evaluation plan')
    args = argument_parser().parse_args(command[3:])
    summary = summarize(rows, first['label'], args.n_boot)
    write(out / 'summary.json', summary)
    manifest = dict(first, tasks=tasks, command=command[2:], summary=summary['overall'], workers=workers)
    for field in ('init_order', 'gpu', 'worker_dir', 'gpu_before_import'):
        manifest.pop(field, None)
    manifest.update(started_utc=min(starts), finished_utc=datetime.now(timezone.utc).isoformat())
    write(out / 'run.json', manifest)


def run_conditions(run, exp, protocol, prep, registration, refs, checkpoint, ckpt_sha, env, manager):
    gpus = exp['evaluation'].get('gpus', exp['runtime']['gpus'])
    source = Path(prep['source_root'])
    worker = source / 'tools/training/eval_pool.py'
    parallel = worker.is_file() and len(gpus) > 1
    jobs, commands, plans = [], {}, {}
    for name, threshold in protocol['screen']['conditions'].items():
        out = run / 'eval' / name
        ref = refs[name]
        command = legacy_eval.eval_command(ref, source, prep, checkpoint, ckpt_sha, gpus[0], out)
        for flag, key in [('--prompt-slots', 'prompt_slots'), ('--batching', 'batching')]:
            command = legacy_eval.replace_argument(command, flag, ref[key])
        command[0] = exp['runtime']['python']
        plan_id = digest([ckpt_sha, str(source), registration['reference_eval_sha256'][name]])
        if completed_attempt(out, threshold['trials'], plan_id if parallel else None):
            continue
        commands[name] = command
        if parallel:
            plans[name] = plan_id
            jobs.extend(pending_tasks(out, name, ref, plan_id, manager.logs))

    if commands:
        write(run/'screening_result.json', dict(status='evaluating', conditions={}, formal_training_started=False))
    if jobs or (commands and not parallel):
        indices = gpus[:len(jobs)] if parallel else gpus[:1]
        with reserve_gpus(indices, protocol, Cache(exp['cache']['root']), manager.status):
            if parallel:
                # eval_command starts with python, NAS adapter, evaluator.
                plan = dict(gpus=indices, commands={k: v[3:] for k, v in commands.items()},
                            jobs=sorted(jobs, key=lambda j: -j['seconds']))
                path = manager.logs / 'eval_plan.json'
                write(path, plan)
                manager.command('eval_parallel', backend.distributed_command(
                    exp['runtime']['python'], len(indices), source, worker, path), env)
            else:
                for name, command in commands.items():
                    manager.command('eval_'+name, command, env)

    for name, plan_id in plans.items():
        merge_condition(run/'eval'/name, refs[name], plan_id, commands[name], ckpt_sha)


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
    conditions = protocol['screen']['conditions']
    refs = {name: checker.load(Path(protocol['reference_evaluation']) / name / 'run.json') for name in conditions}
    run_conditions(run, exp, protocol, prep, r, refs, checkpoint, ckpt_sha, env, manager)

    results={}
    for condition,threshold in conditions.items():
        reference_dir=Path(protocol['reference_evaluation'])/condition
        ref=refs[condition];out=run/'eval'/condition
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
