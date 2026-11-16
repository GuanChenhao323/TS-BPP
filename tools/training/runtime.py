"""Owned process groups, atomic status, and cooperative GPU reservations."""
from __future__ import annotations
from contextlib import ExitStack, contextmanager
import csv
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
import uuid
from tools.training.cache import exclusive, read, write
from tools.training.config import digest, require


def boot_id():
    path = Path('/proc/sys/kernel/random/boot_id')
    return path.read_text().strip() if path.exists() else socket.gethostname()


def start_token(pid):
    path = Path(f'/proc/{pid}/stat')
    if path.exists(): return path.read_text().rsplit(')',1)[1].split()[19]
    return subprocess.check_output(['ps','-p',str(pid),'-o','lstart='],text=True).strip()


def identity(pid):
    return dict(pid=pid,host=socket.gethostname(),boot_id=boot_id(),start_token=start_token(pid))


def alive(info):
    if info.get('host') != socket.gethostname() or info.get('boot_id') != boot_id(): return False
    try:
        os.kill(info['pid'],0)
        return start_token(info['pid']) == info['start_token']
    except (OSError,subprocess.CalledProcessError): return False


def gpu_snapshot(indices):
    output = subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.used,utilization.gpu,driver_version',
                                      '--format=csv,noheader,nounits'],text=True)
    all_rows = {}
    for row in csv.reader(output.splitlines(),skipinitialspace=True):
        i,uid,name,mem,util,driver = row
        all_rows[int(i)] = dict(index=int(i),uuid=uid,name=name,memory_mib=int(mem),utilization=int(util),driver=driver)
    busy = subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True)
    occupied = {line.split(',')[0].strip() for line in busy.splitlines() if line.strip()}
    require(all(i in all_rows for i in indices), f'GPU indices unavailable: {indices}')
    rows = [all_rows[i] for i in indices]
    for row in rows: row['has_process'] = row['uuid'] in occupied
    return rows


def hardware(rows):
    return sorted([dict(model=r['name'],driver=r['driver']) for r in rows],key=lambda r:(r['model'],r['driver']))


@contextmanager
def reserve_gpus(indices, protocol, cache, progress):
    progress('checking_gpu', indices=indices)
    rows = gpu_snapshot(indices)
    with ExitStack() as stack:
        for row in sorted(rows,key=lambda r:r['uuid']):
            stack.enter_context(exclusive(cache.root/'gpu_locks'/(digest([boot_id(),row['uuid']])+'.lock')))
        for check in range(2):
            rows = gpu_snapshot(indices)
            for row in rows:
                require(row['name']==protocol['gpu_model'], f"GPU {row['index']} model differs from protocol")
                require(row['memory_mib']<2048 and row['utilization']==0 and not row['has_process'],
                        f"GPU {row['index']} is busy; no existing process will be stopped")
            progress('waiting_gpu', checks=check+1, gpus=rows)
            if check==0: time.sleep(protocol['idle_seconds'])
        yield rows


class Manager:
    def __init__(self, run):
        self.run = Path(run); self.child = None
        self.attempt = time.strftime('%Y%m%dT%H%M%SZ',time.gmtime())+'-'+uuid.uuid4().hex[:6]
        self.logs = self.run/'attempts'/self.attempt; self.logs.mkdir(parents=True)
        self.state = dict(attempt_id=self.attempt,controller=identity(os.getpid()),phase='starting',status='running')
        self.old_handlers = {}

    def status(self, phase, **values):
        self.state.update(phase=phase,updated_at=time.time(),**values)
        write(self.run/'status.json',self.state)
        print(f'[{phase}] '+str(values),flush=True)

    def signal(self, number, frame):
        if self.child is not None and self.child.poll() is None:
            os.killpg(self.child.pid,signal.SIGTERM)
            try: self.child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(self.child.pid,signal.SIGKILL); self.child.wait()
        raise KeyboardInterrupt(f'Received signal {number}')

    def __enter__(self):
        for s in (signal.SIGINT,signal.SIGTERM):
            self.old_handlers[s] = signal.signal(s,self.signal)
        return self

    def __exit__(self, kind, value, trace):
        if kind:
            self.status(self.state['phase'],status='stopped' if kind is KeyboardInterrupt else 'failed',error=str(value))
        for s,h in self.old_handlers.items(): signal.signal(s,h)

    def command(self, phase, command, env, fresh=(), timeout=None):
        for name in fresh:
            path = self.run/name
            if path.exists(): path.rename(self.logs/('previous_'+name))
        path = self.logs/(phase+'.log')
        self.status(phase,status='running',command=command,log=str(path))
        with path.open('w') as stream:
            self.child = subprocess.Popen(command,env=env,cwd=self.run,stdout=stream,stderr=subprocess.STDOUT,
                                          stdin=subprocess.DEVNULL,start_new_session=True)
            try: self.state['worker'] = identity(self.child.pid)
            except (OSError,subprocess.CalledProcessError): self.state['worker'] = None
            write(self.run/'status.json',self.state)
            try:
                code = self.child.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                os.killpg(self.child.pid,signal.SIGTERM)
                try:self.child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(self.child.pid,signal.SIGKILL);self.child.wait()
                self.child=None
                raise TimeoutError(f'{phase} exceeded {timeout}s; log: {path}')
            self.child = None
        self.state.pop('worker',None)
        if code:
            lines = path.read_text(errors='replace').splitlines()
            tail = lines[-35:]
            causes = [line for line in lines if ('Error:' in line or 'Exception:' in line or 'error:' in line)
                      and 'ChildFailedError' not in line and 'CalledProcessError' not in line][-5:]
            self.status(phase,status='failed',exit_code=code,error_tail=tail,root_causes=causes,log=str(path))
            raise RuntimeError(f'{phase} exited {code}\n'+'\n'.join(causes+tail)+f'\nFull log: {path}')
        self.status(phase,exit_code=0)


def stop(run):
    state = read(Path(run)/'status.json')
    controller = state['controller']
    require(controller['host']==socket.gethostname(), f"Run is on {controller['host']}; execute stop there")
    if alive(controller):
        os.kill(controller['pid'],signal.SIGTERM)
        return 'Stop requested; controller will stop and wait for its worker group.'
    worker = state.get('worker')
    if worker and alive(worker):
        require(os.getpgid(worker['pid'])==worker['pid'],'Worker group identity changed')
        os.killpg(worker['pid'],signal.SIGTERM)
        return 'Stopped the verified orphan worker group.'
    return 'No matching process is running.'
