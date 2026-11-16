#!/usr/bin/env python3
"""Fixed CLI: run/check/import-checks/resume/status/stop/self-test."""
from __future__ import annotations

import sys
from pathlib import Path
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))



import argparse
import copy
import json
import os
import socket
import subprocess
import tempfile
import time
import uuid
import yaml
from tools.training.config import ROOT,read_experiment,summary,load,digest,require,dump_yaml
from tools.training.cache import Cache,exclusive,read,sha,write
import tools.training.backend as backend
from tools.training.runtime import Manager,hardware,reserve_gpus,stop,alive


def load_run(run):
    exp=load(run/'experiment.yaml');meta=read(run/'provenance.json')
    require(sha(run/'experiment.yaml')==meta['experiment_sha256'],'Frozen experiment YAML changed')
    require(sha(run/'protocol.json')==meta['protocol_sha256'] and sha(run/'dataset.json')==meta['dataset_sha256'],'Frozen profiles changed')
    return exp,read(run/'protocol.json'),read(run/'dataset.json')


def asset_record(cache, dataset, cfg, run=None):
    record=cache.dataset(dataset['id'])
    # Manifests/sidecars remain independently pinned even when raw data hashes are reused.
    data=cfg['task']['dataset']
    cache.verify_file(data['causal_sidecar_manifest'],data['causal_sidecar_sha256'])
    for item in data['generated_manifest_paths']:cache.verify_file(item['path'],item['sha256'])
    for item in data['extra_causal_sidecars']:cache.verify_file(item['manifest'],item['sha256'])
    if run is not None:
        write(run/'asset_preflight.json',dict(status='passed',config_sha256=sha(run/'resolved_config.yaml'),
            dataset_content_id=record['content_id'],cache='hit',checked_files=len(record['files']),
            comparison_limit=record['comparison_limit'],historical_exception=record['historical_exception']))
    return record


def key_for(cfg,prep,protocol,record):
    r=read(prep['registration_path'])
    return backend.semantic_key(cfg,prep['world_size'],r['environment_pin'],record['content_id'])


def import_checks(config, origin=None):
    exp,protocol,dataset=read_experiment(config);cache=Cache(exp['cache']['root'])
    old=Path(origin or dataset['import_from']).resolve()
    cfg=load(old/'resolved_config.yaml');expected=backend.normalize(load(dataset['config']))['task']['dataset']
    for key in ('manifest_paths','train_episode_uids','generated_manifest_paths','generated_train_episode_uids','extra_causal_sidecars','causal_sidecar_manifest','causal_sidecar_sha256'):
        require(backend.normalize(cfg['task']['dataset'][key])==expected[key],'Imported dataset selection differs: '+key)
    record=cache.import_fingerprints(old,dataset['id'])
    key=backend.import_inputs(old,record,cache,protocol)
    # Legacy GPU receipts have no driver fingerprint. Retain their evidence without broadening its scope.
    engineering=[]
    for rank in range(len(exp['runtime']['gpus'])):
        path=old/f'engineering.rank{rank}.json'
        if not path.exists():break
        row=read(path)
        if row.get('status')!='passed' or row.get('config_sha256')!=sha(old/'resolved_config.yaml'):break
        engineering.append(row)
    if len(engineering)==len(exp['runtime']['gpus']) and (old/'gpu_preflight.json').exists():
        gpu_record=read(old/'gpu_preflight.json')
        require(len(gpu_record['gpus'])==len(engineering) and all(row[1]==protocol['gpu_model'] for row in gpu_record['gpus']), 'Legacy GPU model/count mismatch')
        cache.put('legacy_engineering',key,dict(origin=str(old),host=gpu_record['host'],
            completed_time=min((old/f'engineering.rank{i}.json').stat().st_mtime for i in range(len(engineering))),
            gradient_checks=[{'parameter':'obs_encoder.ksp11_slow.corr.cross_image.attn.out_proj.weight','after_step':2},
                             {'parameter':'obs_encoder.ksp11_slow.corr.cross_image.context.0.weight','after_step':3}],receipts=engineering))
    print(json.dumps(dict(status='imported',dataset_files=len(record['files']),input_key=key,
                         legacy_engineering_ranks=len(engineering),files_hashed=cache.hashes,cache_hits=cache.hits),indent=2))


def register_assets(config):
    """Explicit one-time full scan for a newly registered dataset descriptor."""
    exp,protocol,dataset=read_experiment(config);cache=Cache(exp['cache']['root'])
    target=cache.root/'datasets'/f"{dataset['id']}.json"
    require(not target.exists(),'Dataset ID already registered; use audit to verify it, or register a new version')
    cache.verify_file(dataset['config'],dataset['config_sha256'])
    cfg=backend.normalize(load(dataset['config']));data=cfg['task']['dataset'];paths=set()
    maps=[cfg['ksp9_data']['image_root_map']]
    if cfg['ksp9_data'].get('aug_image_root_map'):maps.append(cfg['ksp9_data']['aug_image_root_map'])
    manifests=[(p,None) for p in data['manifest_paths']]+[(i['path'],i['sha256']) for i in data.get('generated_manifest_paths',[])]
    for path,expected in manifests:
        if expected:cache.verify_file(path,expected)
        record=backend.normalize(load(path));raw=Path(record.get('canonical_path') or record['canonical']['path']).resolve()
        paths.add(str(raw))
        matching=[m for m in maps if raw.is_relative_to(Path(m['from']).resolve())]
        require(len(matching)==1,'No unique raw-to-rendered mapping: '+str(raw))
        paths.add(str(Path(matching[0]['to']).resolve()/raw.relative_to(Path(matching[0]['from']).resolve())))
    from tools.training.cache import stamp
    rows=[]
    for i,path in enumerate(sorted(paths),1):
        before=stamp(path);h=sha(path);require(stamp(path)==before,'Data changed while hashing: '+path)
        rows.append(dict(path=path,sha256=h,stamp=before));print(f'Fingerprint {i}/{len(paths)}: {path}',flush=True)
    require(all(stamp(r['path'])==r['stamp'] for r in rows),'Data changed during the complete scan')
    record=dict(schema=1,id=dataset['id'],content_id=digest([(r['path'],r['sha256']) for r in rows]),files=rows,
        comparison_limit='Current data version registered; historical content equality is not established by this scan.',
        historical_exception=read(ROOT/protocol['registration']).get('historical_fingerprint_exception'))
    with exclusive(target.with_suffix('.lock')):
        require(not target.exists(),'Another process registered this dataset ID')
        write(target,record)
    print(json.dumps(dict(status='registered',files=len(rows),content_id=record['content_id']),indent=2))


def audit(config, full=False):
    exp,protocol,dataset=read_experiment(config);cache=Cache(exp['cache']['root'])
    target=cache.root/'datasets'/f"{dataset['id']}.json"
    require(target.exists(),'Import the existing fingerprint receipt first; new datasets need a registered fingerprint manifest')
    record=read(target)
    from tools.training.cache import stamp
    with exclusive(target.with_suffix('.lock')):
        for i,row in enumerate(record['files'],1):
            now=stamp(row['path'])
            if full or now!=row['stamp']:
                require(sha(row['path'])==row['sha256'],'Registered data content changed: '+row['path'])
                require(now==stamp(row['path']),'File changed during audit: '+row['path'])
                row['stamp']=now
                print(f"Audited {i}/{len(record['files'])}: {row['path']}",flush=True)
        write(target,record)
    print('Audit passed; dataset content identity preserved.')


def prepare_run(config, validation_only=False):
    exp,protocol,dataset=read_experiment(config)
    require(Path(exp['runtime']['python']).is_file(),'runtime.python does not exist')
    cache=Cache(exp['cache']['root']);cache.dataset(dataset['id'])
    run_id=exp['output'].get('run_id') or (exp['name']+'-'+time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())+'-'+uuid.uuid4().hex[:6])
    run=Path(exp['output']['root'])/run_id;run.mkdir(parents=True,exist_ok=False)
    (run/'experiment.yaml').write_text(dump_yaml(exp))
    write(run/'protocol.json',protocol);write(run/'dataset.json',dataset)
    write(run/'provenance.json',dict(schema=1,experiment_sha256=sha(run/'experiment.yaml'),protocol_sha256=sha(run/'protocol.json'),
                                   dataset_sha256=sha(run/'dataset.json'),created_at=time.time(),validation_only=validation_only))
    write(run/'status.json',dict(status='prepared',phase='prepared',run=str(run)))
    return run,exp


def dispatch(run, exp):
    command=[exp['runtime']['python'],str(Path(__file__).resolve()),
             '_validate' if read(run/'provenance.json').get('validation_only') else '_execute',str(run)]
    if exp['runtime']['background']:
        with (run/'launcher.log').open('a') as stream:
            child=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        print(json.dumps(dict(run=str(run),pid=child.pid,log=str(run/'launcher.log'),status_command=f'train.sh status {run}'),indent=2))
    else:
        result=subprocess.run(command)
        raise SystemExit(result.returncode)


def completed_training(run, exp, protocol):
    n=len(exp['runtime']['gpus']);rows=[]
    for rank in range(n):
        p=run/f'progress.rank{rank}.json'
        if not p.exists():return False
        rows.append(read(p))
    return all(r.get('status')=='stopped_after_epoch' and r.get('completed_epochs')==exp['training']['stop_after_epoch'] and
               r.get('world_size')==n and r.get('gradient_steps')==protocol['screen']['optimizer_steps'] and
               r.get('config_sha256')==sha(run/'resolved_config.yaml') for r in rows)


def execute(run, validation_only=False):
    run=run.resolve();exp,protocol,dataset=load_run(run);cache=Cache(exp['cache']['root'])
    with exclusive(run/'run.lock'),Manager(run) as manager:
        if not (run/'prepared.json').exists():
            manager.status('preparing');backend.prepare(exp,protocol,dataset,run,cache)
        manager.status('checking_lock')
        cfg,prep=backend.verify_lock(run,cache);source=Path(prep['source_root'])
        manager.status('checking_assets')
        record=asset_record(cache,dataset,cfg,run)
        key=key_for(cfg,prep,protocol,record)
        manager.status('cache',dataset='hit',inputs='hit' if cache.get('inputs',key) else 'miss',
                       files_hashed=cache.hashes,metadata_hits=cache.hits)
        env=backend.environment(source,prep,run);(run/'aug_sampling').mkdir(exist_ok=True)
        python=exp['runtime']['python'];world=len(exp['runtime']['gpus'])
        receipt=cache.get('inputs',key)
        if receipt:
            write(run/'input_equivalence.json',dict(receipt['receipt'],config_sha256=sha(run/'resolved_config.yaml'),cache_key=key,cache='hit'))
        else:
            probe=source/'tools/training/probe.py'
            for mode in ('reference','candidate'):
                fresh=['reference_inputs.json'] if mode=='reference' else ['input_equivalence.json']
                manager.command('inputs_'+mode,[python,str(source/'tools/experiments/nas_runtime.py'),str(probe),'--run',str(run),'--mode',mode],
                    backend.environment(source,prep,run,reference=mode=='reference'),fresh=fresh)
            result=read(run/'input_equivalence.json');require(result['status']=='passed','Input equivalence did not pass')
            cache.put('inputs',key,dict(origin_run=str(run),receipt=result))
        done=completed_training(run,exp,protocol)
        resume=None
        if not done and any((run/'attempts').glob('*/training.log')):
            output=manager.logs/'resume_state.json'
            manager.command('resume_check',[python,str(source/'tools/training/state.py'),'--run',str(run),'--out',str(output)],env)
            state=read(output);done=state['training_complete'];resume=state['path']
        if not done:
            with reserve_gpus(exp['runtime']['gpus'],protocol,cache,manager.status) as rows:
                gpu_env=dict(env,CUDA_VISIBLE_DEVICES=','.join(map(str,exp['runtime']['gpus'])))
                engine_key=digest(dict(schema='native-engineering-1',input_key=key,hardware=hardware(rows),gradient_checks=protocol.get('gradient_checks',[])))
                engineering=cache.get('engineering',engine_key)
                if not engineering:
                    legacy=cache.get('legacy_engineering',key)
                    uptime=Path('/proc/uptime')
                    boot_time=time.time()-float(uptime.read_text().split()[0]) if uptime.exists() else time.time()
                    # A same-host, same-boot receipt can be bound to this boot's currently loaded driver.
                    if (legacy and legacy.get('gradient_checks')==protocol.get('gradient_checks',[]) and
                        legacy['host']==socket.gethostname() and boot_time <= legacy['completed_time'] <= time.time()+1):
                        require(all(r['world_size']==world and r['batch_size']==exp['training']['batch_per_gpu'] for r in legacy['receipts']), 'Legacy engineering dimensions differ')
                        engineering=legacy;cache.put('engineering',engine_key,engineering)
                if engineering:
                    manager.status('engineering_cached',cache_key=engine_key)
                else:
                    probe=source/'tools/training/probe.py'
                    manager.command('engineering',backend.distributed_command(python,world,source,probe,'--run',run,'--mode','smoke'),
                        gpu_env,fresh=[f'engineering.rank{i}.json' for i in range(world)])
                    receipts=[read(run/f'engineering.rank{i}.json') for i in range(world)]
                    require(all(r['status']=='passed' and r['world_size']==world and r['batch_size']==exp['training']['batch_per_gpu'] and
                                r['config_sha256']==sha(run/'resolved_config.yaml') for r in receipts),'Engineering check incomplete')
                    backend.verify_lock(run,cache)
                    asset_record(cache,dataset,cfg)
                    cache.put('engineering',engine_key,dict(receipts=receipts,hardware=hardware(rows),origin_run=str(run)))
                if validation_only:
                    write(run/'validation_result.json',dict(status='passed',input_key=key,engineering_key=engine_key,training_started=False))
                    manager.status('validated',status='complete',training_started=False)
                    return
                manager.status('final_preflight')
                backend.verify_lock(run,cache)
                asset_record(cache,dataset,cfg)
                command=backend.distributed_command(python,world,source,source/'tools/ksp11/train_ksp11.py','--worker','--out',run)
                if resume:command+=['--resume-state',resume]
                manager.command('training',command,gpu_env,fresh=[f'progress.rank{i}.json' for i in range(world)])
                require(completed_training(run,exp,protocol),'Training did not reach the registered two-epoch outcome')
        manager.status('training_complete')
        if exp['evaluation']['enabled']:
            with reserve_gpus([exp['runtime']['gpus'][0]],protocol,cache,manager.status):
                from tools.training.evaluation import evaluate
                evaluate(run,exp,protocol,manager)
        manager.status('completed',status='complete',screening=read(run/'screening_result.json').get('passed'),formal_training_started=False)


def check_config(path):
    exp,protocol,dataset=read_experiment(path);cache=Cache(exp['cache']['root'])
    record=cache.dataset(dataset['id'])
    checks=cache.root/'checks';checks.mkdir(parents=True,exist_ok=True)
    started=time.monotonic()
    with tempfile.TemporaryDirectory(dir=checks) as tmp:
        run=Path(tmp);cfg,prep=backend.prepare(exp,protocol,dataset,run,cache)
        backend.verify_lock(run,cache);asset_record(cache,dataset,cfg)
        key=key_for(cfg,prep,protocol,record)
        result=dict(summary(exp),status='checked_no_training',input_cache='hit' if cache.get('inputs',key) else 'miss',
                    files_hashed=cache.hashes,cache_hits=cache.hits,elapsed_seconds=round(time.monotonic()-started,2),input_key=key)
        print(json.dumps(result,indent=2))


def self_test(out, python):
    out.mkdir(parents=True,exist_ok=False)
    worker=out/'cpu_worker.py'
    worker.write_text("import argparse,os,json\np=argparse.ArgumentParser();p.add_argument('--run');p.add_argument('--mode');a=p.parse_args();assert a.mode=='smoke';print(json.dumps({'rank':os.environ['RANK'],'run':a.run}))\n")
    with Manager(out) as m:
        command=backend.distributed_command(python,4,ROOT,worker,'--run',out,'--mode','smoke')
        m.command('cpu_four_rank',command,dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1'),timeout=90)
        rows=[json.loads(line) for line in (m.logs/'cpu_four_rank.log').read_text().splitlines() if line.startswith('{')]
        require({int(r['rank']) for r in rows}=={0,1,2,3},'Not all four CPU workers completed')
        m.status('self_test_complete',status='complete',ranks=4,gpu_used=False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['run','resume','status','stop','plan','check','import-checks','self-test','audit','register-assets','validate','_execute','_validate'])
    p.add_argument('path',type=Path);p.add_argument('--from-run',type=Path);p.add_argument('--full',action='store_true')
    a=p.parse_args()
    try:
        if a.command=='plan':
            exp,_,_=read_experiment(a.path);print(json.dumps(summary(exp),indent=2))
        elif a.command=='check':check_config(a.path)
        elif a.command=='register-assets':register_assets(a.path)
        elif a.command=='audit':audit(a.path,a.full)
        elif a.command=='import-checks':import_checks(a.path,a.from_run)
        elif a.command in ('run','validate'):
            run,exp=prepare_run(a.path,validation_only=a.command=='validate');dispatch(run,exp)
        elif a.command=='resume':
            run=a.path.resolve();exp,_,_=load_run(run)
            state=read(run/'status.json')
            if state.get('status')=='running':
                require(state.get('controller',{}).get('host')==socket.gethostname(), 'Previous running attempt belongs to another host; verify/stop it there first')
                require(not alive(state['controller']) and not (state.get('worker') and alive(state['worker'])), 'A previous controller/worker is still running; use status or stop first')
            with exclusive(run/'run.lock'): pass
            dispatch(run,exp)
        elif a.command=='status':
            state=read(a.path/'status.json')
            info=state.get('controller')
            if info: state['process_state']='remote_host_unchecked' if info['host']!=socket.gethostname() else ('running' if alive(info) else 'exited')
            if (a.path/'progress.rank0.json').exists():state['training_progress']=read(a.path/'progress.rank0.json')
            if state.get('phase')=='engineering':
                state['engineering_progress']=[read(p) for p in sorted(a.path.glob('engineering.rank*.json'))]
            print(json.dumps(state,indent=2))
        elif a.command=='stop':print(stop(a.path))
        elif a.command=='self-test':self_test(a.path.resolve(),sys.executable)
        else:execute(a.path,validation_only=a.command=='_validate')
    except Exception as exc:
        print(f'{type(exc).__name__}: {exc}',file=sys.stderr);return 1
    return 0


if __name__=='__main__':raise SystemExit(main())
