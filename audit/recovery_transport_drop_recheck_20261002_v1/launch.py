"""One explicitly authorized fixed-condition P recheck; retain every outcome."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import time

def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            result.update(chunk)
    return result.hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def size(path):
    return sum(item.stat().st_size for item in Path(path).rglob('*') if item.is_file())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--plan-sha256', required=True)
    parser.add_argument('--worker', action='store_true')
    args = parser.parse_args()
    if digest(args.plan) != args.plan_sha256:
        raise ValueError('Fixed plan changed')
    plan = json.loads(args.plan.read_bytes())
    tools = (Path(__file__).parent / 'tools' if args.worker
             else Path('/home/guanchenhao/TS_BPP/tools'))
    sys.path.insert(0, str(tools))
    from check_native_policy import idle_gpu
    audit, data, source = map(Path, (plan['audit_root'], plan['data_root'], plan['source_root']))
    if not args.worker:
        if any(path.exists() for path in (audit, data, source)):
            raise ValueError('Require fresh source, data and evidence directories')
        for path, expected in plan['expected_source_hashes'].items():
            if digest(path) != expected:
                raise ValueError('Pinned native or collector source changed: ' + path)
        if (digest(__file__) != plan['launcher_sha256']
                or digest(tools / 'check_native_policy.py') != plan['gpu_checker_sha256']):
            raise ValueError('Reviewed launcher or GPU checker changed')
        if digest(plan['source_manifest']) != plan['source_manifest_sha256']:
            raise ValueError('TRAIN source manifest changed')
        base = Path('/data/guanchenhao/ts_bpp')
        used = int(subprocess.check_output(['du', '-sb', str(base)], text=True).split()[0])
        free = shutil.disk_usage(base).free
        if (used + plan['reserve_bytes'] > plan['total_budget_bytes']
                or free < plan['reserve_bytes']):
            raise ValueError('Insufficient actual disk space or authorized 400GB project budget')
        gpu = idle_gpu(plan['physical_gpu'])
        source.mkdir(parents=True, exist_ok=False)
        (source / 'tools').mkdir()
        copies = {}
        for name in ('collect_libero_recovery.py', 'libero_alignment_probe.py', 'check_native_policy.py'):
            original = Path('/home/guanchenhao/TS_BPP/tools') / name
            destination = source / 'tools' / name
            expected = (plan['gpu_checker_sha256'] if name == 'check_native_policy.py' else
                        plan['expected_source_hashes'][str(original)])
            if digest(original) != expected:
                raise ValueError('Source changed before freezing: ' + name)
            shutil.copyfile(original, destination)
            if digest(destination) != expected:
                raise ValueError('Frozen source differs: ' + name)
            copies[name] = expected
        shutil.copyfile(__file__, source / 'launch.py')
        copies['launch.py'] = digest(source / 'launch.py')
        if copies['launch.py'] != plan['launcher_sha256']:
            raise ValueError('Frozen launcher differs')
        shutil.copyfile(args.plan, source / 'fixed_plan.json')
        audit.mkdir(parents=True, exist_ok=False)
        data.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(args.plan, audit / 'fixed_plan.json')
        (audit / 'preflight.json').write_text(json.dumps(dict(utc=utc(), gpu=gpu,
            used_bytes=used, filesystem_free_bytes=free, plan_sha256=args.plan_sha256,
            frozen_source_hashes=copies), indent=2) + '\n', encoding='ascii')
        with (audit / 'supervisor.stdout.log').open('xb') as stream:
            process = subprocess.Popen([sys.executable, '-B', str(source / 'launch.py'),
                '--plan', str(source / 'fixed_plan.json'), '--plan-sha256', args.plan_sha256,
                '--worker'], stdin=subprocess.DEVNULL, stdout=stream,
                stderr=subprocess.STDOUT, start_new_session=True)
        (audit / 'supervisor_pid.json').write_text(json.dumps(dict(pid=process.pid,
            utc=utc(), approval=plan['approval'], maximum_trials=1)) + '\n', encoding='ascii')
        print(json.dumps(dict(supervisor_pid=process.pid, audit=str(audit))), flush=True)
        return
    idle_gpu(plan['physical_gpu'])
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    environment = dict(os.environ, **plan['environment'], PYTHONUNBUFFERED='1',
                       PYTHONFAULTHANDLER='1', TMPDIR='/data/guanchenhao/ts_bpp/tmp')
    report = dict(started_utc=utc(), supervisor_pid=os.getpid(), plan_sha256=args.plan_sha256,
                  maximum_trials=1, independence=plan['independence'], status='running',
                  new_bytes=None, final_byte_count_verified=False)
    started = time.monotonic()
    with (audit / 'collector.stdout.log').open('xb') as stream:
        process = subprocess.Popen(plan['command'], cwd=source, env=environment,
            stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
        report['collector_pid'] = process.pid
        new_bytes = None
        try:
            (audit / 'running.json').write_text(json.dumps(report, indent=2) + '\n', encoding='ascii')
            with (audit / 'resource_samples.jsonl').open('x', encoding='ascii', newline='\n') as monitor:
                while process.poll() is None:
                    new_bytes = size(audit) + size(data)
                    elapsed = time.monotonic() - started
                    if new_bytes > plan['max_new_bytes'] or elapsed > plan['max_wall_seconds']:
                        report['forced_stop_reason'] = 'new-byte limit' if new_bytes > plan['max_new_bytes'] else 'walltime limit'
                        break
                    gpu = subprocess.check_output(['nvidia-smi', '-i', str(plan['physical_gpu']),
                        '--query-gpu=index,memory.used,utilization.gpu', '--format=csv,noheader'],
                        text=True, timeout=min(5., max(.1, plan['max_wall_seconds'] - elapsed))).strip()
                    monitor.write(json.dumps(dict(utc=utc(), gpu_current=gpu, new_bytes=new_bytes)) + '\n')
                    monitor.flush()
                    time.sleep(min(2., max(0., plan['max_wall_seconds']-(time.monotonic()-started))))
        except Exception as error:
            report['supervisor_error'] = dict(type=type(error).__name__, message=str(error))
        finally:
            report['last_sampled_new_bytes'] = new_bytes
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        report['collector_exit_code'] = process.wait()
    try:
        if 'supervisor_error' not in report:
            report['new_bytes'] = size(audit) + size(data)
            report['final_byte_count_verified'] = True
        manifest = audit / 'trial_001/manifest.json'
        if manifest.exists():
            outcome = json.loads(manifest.read_bytes())
            report.update(collector_manifest_sha256=digest(manifest), result=outcome.get('result'),
                          collector_status=outcome['status'], executed_steps=outcome.get('executed_steps'))
    except Exception as error:
        report['postflight_error'] = dict(type=type(error).__name__, message=str(error))
    report.update(status='terminal', finished_utc=utc(), elapsed_seconds=time.monotonic()-started,
                  native_success_claim=False)
    (audit / 'launch_result.json').write_text(json.dumps(report, indent=2) + '\n', encoding='ascii')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
