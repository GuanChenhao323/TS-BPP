"""Poll acquisition and full-epoch training; continue authorized work on events.

Local, user-requested automation; does not change cron, system services or Codex
configuration. Data inspection is read-only. A separate non-interactive Codex
session receives the existing project instructions. A stop file disables checks.
"""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_root), str(_root / "implementation")]

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import time
from datetime import datetime, timezone

from tools.ops.continuation_supervisor import process_identity, same_process


REMOTE_INSPECTION = r'''python3 - <<'PY'
import hashlib,json,pathlib,re,collections
root=pathlib.Path('/data/guanchenhao/ts_bpp')
plan_path=root/'audit/libero_formal_data_plan_200gb_20260930.json'
plan=json.loads(plan_path.read_text())
plan_hash=hashlib.sha256(plan_path.read_bytes()).hexdigest()
reports=[]
for path in (root/'audit').glob('acquire_gen25_*.json'):
 try:
  record=json.loads(path.read_text())
 except (ValueError,OSError):
  continue
 if record.get('plan_sha256')==plan_hash and record.get('planned_this_invocation')==len(plan['files']):
  reports.append((record.get('started_utc',''),path,record))
if not reports:raise RuntimeError('No full-plan acquisition record found')
_,path,record=max(reports,key=lambda entry:entry[0])
staging=[(p.name,p.stat().st_size,p.stat().st_mtime_ns) for p in (root/'staging').iterdir() if p.is_file()]
snapshot={'plan_sha256':plan_hash,'report':str(path),'run_id':record['run_id'],
 'status':record['status'],'phase':record.get('phase'),'completed_files':len(record['completed']),
 'planned_files':len(plan['files']),'current_task':record.get('current_task'),
 'error':record.get('error'),'report_mtime_ns':path.stat().st_mtime_ns,
 'staging_signature':sorted(staging),'lock_present':(root/'staging/acquisition.lock').exists(),
 'completion_validated':False}
if record['status']=='completed_this_invocation':
 expected={item['task_uid']:item for item in plan['files']}
 actual=[item['task_uid'] for item in record['completed']]
 if len(actual)!=len(expected) or len(set(actual))!=len(actual) or set(actual)!=set(expected):
  raise ValueError('Completed acquisition does not match every planned task exactly once')
 for item in record['completed']:
  source=expected[item['task_uid']]
  target=root/'data/canonical'/source['relative_path']
  manifest=pathlib.Path(str(target)+'.manifest.json')
  data=json.loads(manifest.read_text())
  if data.get('status')!='success' or data.get('verified') is not True or data.get('canonical_published') is not True:
   raise ValueError('Canonical manifest is not verified and published')
  if data['task_uid']!=source['task_uid'] or data['split']!=source['split'] or data['source_sha256']!=source['source_sha256']:
   raise ValueError('Canonical identity differs from plan')
  roles=collections.Counter(e['role'] for e in data['episodes'])
  wanted=({'train':plan['train_demos_per_task'],'val':plan['validation_demos_per_task']}
          if source['split']=='train' else {'test':data['selection']['source_demo_count']})
  if roles!=wanted or not data['episodes'] or len({e['episode_uid'] for e in data['episodes']})!=len(data['episodes']):
   raise ValueError('Canonical episode roles/identities differ from plan')
  if target.is_symlink() or not target.is_file() or target.stat().st_size!=data['canonical']['bytes']:
   raise ValueError('Canonical file missing or size changed')
  if not re.fullmatch('[0-9a-f]{64}',data['canonical']['sha256']):raise ValueError('Missing canonical checksum')
 snapshot['completion_validated']=True
 snapshot['verification_scope']='All task identities, manifest success, episode roles and current file sizes; acquisition already hashed each file, watcher does not rehash the entire dataset.'
print(json.dumps(snapshot))
PY
'''


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + '.new')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def acquisition_alive(run_id):
    for process in Path('/proc').iterdir():
        if not process.name.isdigit():
            continue
        try:
            args = (process / 'cmdline').read_bytes().decode().split('\0')
            if any(arg.endswith('/acquire_libero.py') for arg in args) and '--run-id' in args:
                if args[args.index('--run-id') + 1] == run_id:
                    return True
        except (OSError, UnicodeError, IndexError):
            continue
    return False


def inspect(workspace, expected_hash):
    command = [sys.executable, str(workspace / 'TS_BPP/tools/ops/remote_exec.py')]
    result = subprocess.run(command, input=REMOTE_INSPECTION, text=True,
                            capture_output=True, timeout=120, cwd=workspace)
    if result.returncode:
        raise RuntimeError('Read-only SSH inspection failed: ' + result.stderr[-1200:])
    snapshot = json.loads(result.stdout)
    if snapshot['plan_sha256'] != expected_hash:
        raise ValueError('Remote acquisition plan changed; automatic continuation needs review')
    snapshot['acquisition_process_alive'] = acquisition_alive(snapshot['run_id'])
    return snapshot


def inspect_training(workspace, verified_cache):
    source = (workspace / 'TS_BPP/tools/ops/inspect_formal_training.py').read_text()
    source = source.replace('VERIFIED_CACHE = {}', 'VERIFIED_CACHE = ' + repr(verified_cache), 1)
    script = "/data/guanchenhao/envs/bpp-cu128/bin/python - <<'TSBPP_INSPECTION'\n" + source + '\nTSBPP_INSPECTION\n'
    result = subprocess.run([sys.executable, str(workspace / 'TS_BPP/tools/ops/remote_exec.py')],
                            input=script, text=True, capture_output=True, timeout=180, cwd=workspace)
    if result.returncode:
        raise RuntimeError('Read-only training inspection failed: ' + result.stderr[-1200:])
    return json.loads(result.stdout)


def training_event_for(snapshot, state, now, stale_seconds=1800):
    signature = snapshot.get('progress_signature')
    if signature != state.get('progress_signature'):
        state.update(progress_signature=signature, progress_at=now)
    state.setdefault('progress_at', now)
    prefix = 'training:' + snapshot['run_id']
    if snapshot.get('completion_validated') is True:
        return prefix + ':complete'
    if snapshot['status'] in {'failed', 'invalid', 'process_missing'}:
        # Include the actual worker generation when a resumed run fails again.
        generation = [p.get('started_utc') for p in snapshot.get('progress', [])]
        tag = hashlib.sha256(json.dumps(generation).encode()).hexdigest()[:12]
        return prefix + ':error:' + tag
    if snapshot['status'] not in {'prepared', 'complete', 'completed'} and now - state['progress_at'] >= stale_seconds:
        return prefix + ':stalled'
    return None


def event_eligible(event, state, now):
    entry = state.get('event_attempts', {}).get(event)
    if entry is None:
        return event not in state.get('handled_events', [])
    return entry['status'] == 'failed' and now >= entry['retry_after_epoch']


def poll_worker(state, now):
    """Nonblocking; a live/orphaned prior continuation prevents a second one."""
    if state.get('worker_status') not in {'starting', 'running', 'uncertain'}:
        return False
    receipt_path = Path(state['worker_receipt'])
    record = json.loads(receipt_path.read_text()) if receipt_path.exists() else {}
    if record.get('status') in {'exited', 'launch_failed'}:
        code = record.get('exit_code')
        event = state['worker_event']
        entry = state['event_attempts'][event]
        if code == 0 and event.endswith(':complete'):
            entry.update(status='handled')
            if event not in state['handled_events']:
                state['handled_events'].append(event)
        elif code == 0:
            # Successful CLI execution is not proof that a fault was repaired.
            # Retry only if the next real inspection still reports this event.
            entry.update(status='failed', retry_after_epoch=now + 600, exit_code=0)
        else:
            entry.update(status='failed', retry_after_epoch=now + 3600, exit_code=code)
        state.update(worker_status='exited', worker_exit_code=code,
                     worker_finished_utc=record.get('finished_utc'),
                     continuation_status=('handled' if code == 0 and event.endswith(':complete') else
                                          'awaiting_fault_resolution' if code == 0 else 'failed_retry_in_one_hour'))
        return False
    identities = [record.get('supervisor'), record.get('child'), state.get('worker_identity')]
    if any(same_process(identity) for identity in identities):
        state['worker_status'] = 'running'
        return True
    # If the watcher died between spawn and recording its PID, recognize the
    # exact supervisor job command, not a bare possibly-reused process number.
    job = state.get('worker_job')
    for path in Path('/proc').iterdir():
        if path.name.isdigit():
            identity = process_identity(int(path.name))
            if (identity and job in identity['command']
                    and any(arg.endswith('/continuation_supervisor.py') for arg in identity['command'])):
                state.update(worker_identity=identity, worker_status='running')
                return True
    # Do not guess that unacknowledged work never ran. Keep inspecting training,
    # but require an explicit recovery record before launching another agent.
    state.update(worker_status='uncertain', continuation_status='missing_exit_receipt_needs_inspection')
    return True


def launch_worker(event, workspace, state_path, state, codex):
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    output = state_path.parent / ('automatic_continuation_' + stamp)
    prompt_path = output.with_suffix('.prompt.txt')
    prompt_path.write_text(continuation(event, workspace, state_path))
    command = [codex, 'exec', '--skip-git-repo-check', '--sandbox', 'workspace-write',
               '-c', 'sandbox_workspace_write.network_access=true', '-c', 'approval_policy="never"',
               '--json', '--output-last-message', str(output.with_suffix('.result.md')), '-']
    job_path = output.with_suffix('.job.json')
    job = dict(event=event, command=command, workspace=str(workspace), prompt=str(prompt_path),
               log=str(output.with_suffix('.jsonl')), receipt=str(output.with_suffix('.exit.json')))
    atomic_json(job_path, job)
    previous = state['event_attempts'].get(event, {})
    state['event_attempts'][event] = dict(status='running', attempts=previous.get('attempts', 0) + 1)
    state.update(worker_status='starting', worker_event=event, worker_job=str(job_path),
                 worker_receipt=job['receipt'], worker_command=command, worker_log=job['log'],
                 worker_prompt=str(prompt_path), worker_result=str(output.with_suffix('.result.md')))
    state.pop('worker_identity', None)
    atomic_json(state_path, state)
    with output.with_suffix('.supervisor.log').open('xb') as log:
        worker = subprocess.Popen([sys.executable, str(workspace / 'TS_BPP/tools/ops/continuation_supervisor.py'),
                                   str(job_path)], stdin=subprocess.DEVNULL, stdout=log,
                                  stderr=subprocess.STDOUT, cwd=workspace, start_new_session=True)
    if event not in state['launched_events']:
        state['launched_events'].append(event)
    state.update(worker_status='running', worker_pid=worker.pid, worker_identity=process_identity(worker.pid),
                 worker_started_utc=utc_now())
    atomic_json(state_path, state)
    return worker


def event_for(snapshot, state, now, stale_seconds=1800):
    signature = json.dumps({key: snapshot.get(key) for key in
                           ('run_id', 'report_mtime_ns', 'staging_signature')}, sort_keys=True)
    if signature != state.get('progress_signature'):
        state.update(progress_signature=signature, progress_at=now)
    run_id = snapshot['run_id']
    if snapshot.get('completion_validated') is True:
        return run_id + ':complete'
    if snapshot['status'] == 'stopped_with_error':
        return run_id + ':error'
    if not snapshot['acquisition_process_alive']:
        return run_id + ':process_missing'
    if now - state['progress_at'] >= stale_seconds:
        return run_id + ':stalled'
    return None


def continuation(event, workspace, state_path):
    return f'''【用户授权的 TS-BPP 自动检测续作】事件：{event}。
用户明确要求“定个闹钟自动检测，等数据采集完成后自行继续进行”。
用户进一步授权正式训练也每隔一段时间检查，完成后自行继续。正式 Combination 必须13完整epoch，Chain7完整epoch，max_train_steps=null；不得缩减epoch或用短程效果选方案。
工作区 {workspace}；监控记录 {state_path}。先读取该记录、TS_BPP/README.md、research/data_plan_200gb_20260930.md 和最新远端 acquisition JSON，核实当前实际状态。
这是独立自动续作会话，原研究会话ID只作为来源记录；不要给原会话排队测试消息，不要另建监控器。先检查已有进程/运行记录，避免与正在执行的工作重叠。若有当前用户指令正在推进同一阶段，保留记录并等待该工作，而不是启动第二份。
如果是异常，定位根因，在已授权范围内修复和续传，保留已验证 canonical；使用新 acquire_gen25_ run-id。不要盲目删除锁或重下已验证数据。恢复采集后结束本次故障处理，原监控器会继续检查。
如果已完成，复核495任务覆盖、显式20 train+5 val、测试隔离与数据读取；随后继续既定 TS-BPP 研究实现：完成动作/RGB时间契约及可信弱监督、完整策略/runner接入、轻量验证，再开展BPP与TS-BPP公平训练对比。推进实际工作并记录结果，不仅回复“数据好了”，不将尚未完成的实现称为可训练策略。
若事件以 training: 开头，这是正式训练事件，优先读取 training_snapshots、该run的preparation/launch/progress和完整断点。完成必须全部rank跑满13/7epoch且最终state/模型完整；完成后按固定验证选模规则继续重载、原生仿真评测与既定下一组训练/TS-BPP实现，不以loss替代成功率。异常时先核实实际进程与最后完整断点，在同一冻结配置和原总epoch预算下恢复；禁止与存活worker并行重复恢复，禁止把半个epoch当完成。测试任务不得调参。每项后续正式训练仍采用可被本检测器识别的preparation.json/progress.rank*.json/完整state记录；不要另建定时器。已有六卡作业时不得占用第七张物理卡。
继续遵守400GB峰值总预算、代码/home/guanchenhao、数据/data/guanchenhao/ts_bpp、CUDA12.8现有环境、仅LIBERO机械臂任务。每次GPU使用前检查他人进程，最多6张空闲物理卡；双进程须实测显存。所有方法共享任务/demo预算；各N设置全部学习环节只用本设置train UID，测试不选模。不得暴露password.txt、不安装包/改全局配置、不覆盖独有原始数据或检查点。根据实际检查自主继续已授权工作；任何新限制须如实说明。'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--thread-id', required=True)
    parser.add_argument('--interval', type=int, default=600)
    parser.add_argument('--once', action='store_true', help='Read-only smoke check; never starts Codex')
    args = parser.parse_args()
    if args.interval < 60:
        parser.error('Polling interval must be at least 60 seconds')
    workspace = args.workspace.resolve()
    audit = workspace / 'TS_BPP/audit'
    state_path = audit / 'libero_acquisition_watch.json'
    stop_path = audit / 'libero_acquisition_watch.stop'
    plan_hash = hashlib.sha256((audit / 'libero_formal_data_plan_200gb_20260930.json').read_bytes()).hexdigest()
    if args.once:
        print(json.dumps(dict(acquisition=inspect(workspace, plan_hash), training=inspect_training(workspace, {})),
                         ensure_ascii=False, indent=2))
        return
    codex = shutil.which('codex')
    if codex is None:
        raise RuntimeError('Existing Codex CLI is unavailable')
    with (audit / 'libero_acquisition_watch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = json.loads(state_path.read_text()) if state_path.exists() else {'launched_events': []}
        if state.get('worker_status') in {'starting', 'running'} and not state.get('worker_receipt'):
            raise RuntimeError('An earlier continuation may still be active; inspect before restarting watcher')
        state.setdefault('handled_events', list(state.get('launched_events', [])))
        state.setdefault('event_attempts', {})
        state.setdefault('training_progress', {})
        state.setdefault('training_snapshots', {})
        state.setdefault('training_consecutive_errors', 0)
        state.update(status='watching', pid=os.getpid(), thread_id=args.thread_id,
                     interval_seconds=args.interval, plan_sha256=plan_hash,
                     started_utc=utc_now(), stop_file=str(stop_path), consecutive_errors=0)
        atomic_json(state_path, state)
        worker_handle = None
        while not stop_path.exists():
            now = time.time()
            events = []
            try:
                snapshot = inspect(workspace, plan_hash)
                state.update(snapshot=snapshot, checked_utc=utc_now(), consecutive_errors=0)
                state.pop('last_check_error', None)
                event = event_for(snapshot, state, now)
            except Exception as exc:
                state['consecutive_errors'] += 1
                state.update(checked_utc=utc_now(), last_check_error=f'{type(exc).__name__}: {exc}')
                event = 'monitor:inspection_failed' if state['consecutive_errors'] >= 3 else None
            if event:
                events.append(event)
            try:
                training = inspect_training(workspace, state['training_snapshots'])
                state.update(training_snapshots=training, training_checked_utc=utc_now(), training_consecutive_errors=0)
                state.pop('training_check_error', None)
                for name, snapshot in training.items():
                    record = state['training_progress'].setdefault(name, {})
                    event = training_event_for(snapshot, record, now)
                    if event:
                        events.append(event)
                    mirror = audit / name
                    mirror.mkdir(exist_ok=True)
                    for progress in snapshot.get('progress', []):
                        atomic_json(mirror / f"progress.rank{progress['rank']}.json", progress)
            except Exception as exc:
                state['training_consecutive_errors'] += 1
                state.update(training_check_error=f'{type(exc).__name__}: {exc}')
                if state['training_consecutive_errors'] >= 3:
                    events.append('monitor:training_inspection_failed')
            try:
                active = poll_worker(state, now)
            except Exception as exc:
                state.update(worker_status='uncertain', worker_error=f'{type(exc).__name__}: {exc}')
                active = True
            if worker_handle is not None and worker_handle.poll() is not None:
                worker_handle = None
            ready = [event for event in events if event_eligible(event, state, now)]
            state['pending_events'] = ready
            if ready and not active and not stop_path.exists():
                try:
                    worker_handle = launch_worker(ready[0], workspace, state_path, state, codex)
                except Exception as exc:
                    state.update(worker_status='uncertain', worker_error=f'{type(exc).__name__}: {exc}')
            state['next_check_epoch'] = time.time() + args.interval
            atomic_json(state_path, state)
            print(json.dumps({'checked_utc': state['checked_utc'], 'events': events,
                              'status': state['status']}, ensure_ascii=False), flush=True)
            # Short sleeps allow prompt stop-file handling without global services.
            while time.time() < state['next_check_epoch'] and not stop_path.exists():
                time.sleep(min(10, max(0, state['next_check_epoch'] - time.time())))
        state.update(status='stopped', stopped_utc=utc_now())
        atomic_json(state_path, state)


if __name__ == '__main__':
    main()
