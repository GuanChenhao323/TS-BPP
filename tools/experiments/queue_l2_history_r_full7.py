"""One persistent queue: predecessor -> full training -> two independently verified evaluations."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from datetime import datetime,timezone
import xml.etree.ElementTree as ET


def utc():return datetime.now(timezone.utc).isoformat()

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):h.update(block)
    return h.hexdigest()

def read(path):return json.loads(Path(path).read_text())

def write(path,value):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(path)

def rank_states(run,n=8):
    rows=[]
    for rank in range(n):
        try:rows.append(read(Path(run)/f'progress.rank{rank}.json'))
        except (OSError,ValueError):return []
    return rows

def run_processes(run):
    matches=[]
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        try:cmd=path.read_bytes().replace(b'\x00',b' ').decode(errors='replace')
        except OSError:continue
        if 'train_ksp11.py' in cmd and str(run) in cmd:matches.append(int(path.parent.name))
    return matches

def gpu_snapshot(indices):
    root=ET.fromstring(subprocess.check_output(['nvidia-smi','-q','-x'],text=True))
    gpus=root.findall('gpu');assert len(gpus)==8,len(gpus)
    rows=[]
    for index in indices:
        g=gpus[index]
        rows.append(dict(index=index,used_mib=int(g.findtext('fb_memory_usage/used').split()[0]),
                         utilization=int(g.findtext('utilization/gpu_util').split()[0]),
                         pids=[int(p.findtext('pid')) for p in g.findall('processes/process_info')]))
    return rows

def idle(rows):return all(r['used_mib']<2048 and r['utilization']==0 and not r['pids'] for r in rows)

def storage(root,headroom):
    root=Path(root);used=0
    for directory,_,names in os.walk(root):
        for name in names:
            try:used+=(Path(directory)/name).stat().st_size
            except FileNotFoundError:pass
    free=shutil.disk_usage(root).free
    assert used+headroom<=400_000_000_000 and free>=headroom,(used,free,headroom)
    return dict(used_bytes=used,filesystem_free_bytes=free,budget_bytes=400_000_000_000,required_headroom_bytes=headroom)

def main():
    p=argparse.ArgumentParser();p.add_argument('--plan',type=Path,required=True);a=p.parse_args()
    plan=read(a.plan);run=Path(plan['run']);run.mkdir(parents=True,exist_ok=True)
    lock=open(run/'queue.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state=dict(pid=os.getpid(),started_utc=utc(),plan=str(a.plan),run=str(run))
    def status(phase,**kw):
        state.update(phase=phase,updated_utc=utc(),**kw);write(run/'queue_status.json',state)
    def env(cpu=False):
        e=os.environ.copy();e.update(plan['environment'])
        if cpu:e['CUDA_VISIBLE_DEVICES']=''
        else:e.pop('CUDA_VISIBLE_DEVICES',None)
        return e
    def checked(cmd,log,cpu=True):
        with open(run/log,'a') as f:subprocess.run(cmd,env=env(cpu),stdout=f,stderr=subprocess.STDOUT,check=True)
    def wait_gpus(indices,phase):
        stable=0
        while stable<2:
            rows=gpu_snapshot(indices);stable=stable+1 if idle(rows) else 0
            status(phase,gpus=rows,idle_checks=stable)
            if stable<2:time.sleep(60)
    try:
        for path,digest in plan['pinned_helpers'].items():assert sha(path)==digest,path
        assert sha(Path(plan['predecessor'])/'resolved_config.yaml')==plan['predecessor_config_sha256']
        assert not (run/'train.log').exists(),'This run already has a training log; refuse duplicate launch'
        missing=0
        while True:
            rows=rank_states(plan['predecessor']);pids=run_processes(plan['predecessor'])
            if any(r['status']=='failed' for r in rows):raise RuntimeError('Predecessor failed; new training not launched')
            complete=len(rows)==8 and all(r['status'] in ('stopped_after_epoch','complete') and r['completed_epochs']==2 for r in rows)
            if complete and not pids:break
            missing=missing+1 if not pids and not complete else 0
            if missing>=5:raise RuntimeError('Predecessor has no workers and no complete eight-rank outcome')
            status('waiting_predecessor',predecessor_rank0=rows[0] if rows else None,predecessor_pids=pids)
            time.sleep(60)
        wait_gpus(list(range(8)),'waiting_gpus_before_preflight')
        status('preflight',storage=storage(plan['storage_root'],plan['storage_headroom_bytes']))
        checked(plan['preflight_command'],'queue_preflight.log')
        checked(plan['input_check_command'],'input_check.log')
        assert read(run/'input_equivalence.json')['status']=='passed'
        wait_gpus(list(range(8)),'waiting_gpus_before_training')
        status('starting_training',storage=storage(plan['storage_root'],plan['storage_headroom_bytes']))
        with open(run/'train.log','x') as f:
            e=env();e['CUDA_VISIBLE_DEVICES']='0,1,2,3,4,5,6,7'
            child=subprocess.Popen(plan['train_command'],cwd=plan['source'],env=e,stdout=f,stderr=subprocess.STDOUT)
            status('training',training_pid=child.pid)
            result=child.wait()
        assert result==0,f'training exit code {result}'
        rows=rank_states(run)
        assert len(rows)==8 and all(r['status']=='complete' and r['completed_epochs']==7 for r in rows),rows
        checkpoint=run/'checkpoints/epoch_0007_ema.ckpt';digest=sha(checkpoint)
        write(run/'evaluation_checkpoint.json',dict(path=str(checkpoint),sha256=digest))
        # Both requested conditions are evaluated even if one of the two processes fails.
        wait_gpus([0,1],'waiting_evaluation_gpus')
        jobs=[];logs=[]
        for item in plan['evaluations']:
            cmd=[x.replace('{checkpoint_sha256}',digest) for x in item['command']]
            log=open(run/(item['name']+'.log'),'x');logs.append(log)
            jobs.append((item,subprocess.Popen(cmd,env=env(),stdout=log,stderr=subprocess.STDOUT)))
        status('evaluating',evaluation_pids={item['name']:child.pid for item,child in jobs})
        failures=[];results={}
        try:
            for item,child in jobs:
                code=child.wait();results[item['name']]=code
                if code:failures.append(f"{item['name']} exit {code}");continue
                try:
                    record=read(Path(item['out'])/'run.json')
                    if record.get('checkpoint_sha256')!=digest:
                        raise ValueError('evaluation checkpoint hash differs')
                    checked(item['verify_command'],item['name']+'_verification.log')
                except (OSError,ValueError,KeyError,subprocess.CalledProcessError) as exc:
                    failures.append(f"{item['name']} verification: {type(exc).__name__}: {exc}")
        finally:
            for f in logs:f.close()
        status('evaluation_verification_complete',evaluation_exit_codes=results,evaluation_failures=failures)
        if failures:raise RuntimeError('; '.join(failures))
        status('completed',evaluation_exit_codes=results,finished_utc=utc())
    except Exception as exc:
        status('failed',error=f'{type(exc).__name__}: {exc}',finished_utc=utc());raise


if __name__=='__main__':main()
