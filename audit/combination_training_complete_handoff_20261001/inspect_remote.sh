set -eu
export CUDA_VISIBLE_DEVICES=''
export PYTHONDONTWRITEBYTECODE=1
/data/guanchenhao/envs/bpp-cu128/bin/python -B - <<'PY'
import collections
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, '/home/guanchenhao/TS_BPP/tools')
from summarize_libero_canonical import summarize
from inspect_formal_training import inspect_runs, state_identity

root = Path('/data/guanchenhao/ts_bpp')
prior = root / 'audit/acquisition_process_recovery_20261001/completion'
plan_path = root / 'audit/libero_formal_data_plan_200gb_20260930.json'
plan_raw = plan_path.read_bytes()
plan_sha = hashlib.sha256(plan_raw).hexdigest()
assert plan_sha == '6630c43a46b6511642dfa2731048a0c1af7fbd1dcfe6c5ca3fc78eb4bf034712'
plan = json.loads(plan_raw)
reports = []
for path in (root / 'audit').glob('acquire_gen25_*.json'):
    record = json.loads(path.read_bytes())
    if record.get('plan_sha256') == plan_sha and record.get('planned_this_invocation') == len(plan['files']):
        reports.append((record['started_utc'], path, record))
_, report_path, acquisition = max(reports, key=lambda row: row[0])
assert acquisition['status'] == 'completed_this_invocation'
expected = {row['task_uid'] for row in plan['files']}
actual = [row['task_uid'] for row in acquisition['completed']]
assert len(actual) == len(set(actual)) == len(expected) == 495 and set(actual) == expected

summary = summarize(plan, root / 'data/canonical')
assert not summary['invalid'] and summary['complete_validated'] == 495
old_summary = json.loads((prior / 'canonical_summary.json').read_bytes())
old_files = {row['task_uid']: row for row in old_summary['files']}
identity_keys = ('manifest_sha256', 'canonical_sha256_recorded', 'canonical_bytes', 'canonical_mtime_ns', 'episode_roles')
changed = [row['task_uid'] for row in summary['files'] if any(row[key] != old_files[row['task_uid']][key] for key in identity_keys)]
assert not changed
roles = collections.Counter()
uids = {}
for row in summary['files']:
    for episode in row['episodes']:
        assert episode['episode_uid'] not in uids
        uids[episode['episode_uid']] = episode['role']
        roles[episode['role']] += 1
assert roles == {'train': 9500, 'val': 2375, 'test': 1000}

duplicates = json.loads((prior / 'duplicates.json').read_bytes())
assert duplicates['status'] == 'complete_snapshot' and duplicates['plan_sha256'] == plan_sha
assert duplicates['coverage']['published_unique_valid_tasks'] == 495
duplicate_snapshot = Path(duplicates['snapshot_path'])
assert hashlib.sha256(duplicate_snapshot.read_bytes()).hexdigest() == duplicates['snapshot_sha256']
snapshot = json.loads(duplicate_snapshot.read_bytes())
new_files = {row['task_uid']: row for row in summary['files']}
assert len(snapshot['manifests']) == 495
for receipt in snapshot['manifests']:
    assert receipt['sha256'] == new_files[receipt['task_uid']]['manifest_sha256']
cross_role = {key: value['cross_role_groups'] for key, value in duplicates['episode_duplicate_summary'].items()}
assert all(value == 0 for value in cross_role.values())
reader_result = json.loads((prior / 'result.json').read_bytes())
assert reader_result['status'] == 'success' and len(reader_result['cpu_readers']) == 5
for reader in reader_result['cpu_readers']:
    assert reader['status'] == 'success' and reader['device'] == 'cpu' and reader['cache_created'] is False
    assert reader['train_episodes'] == 20 and reader['val_episodes'] == 5
    assert set(reader['task_uids']) <= set(new_files)

training = inspect_runs(root, {})
states = {}
for run_id, run in training.items():
    out = Path(run['out'])
    prep = json.loads((out / 'preparation.json').read_bytes())
    import yaml
    cfg = yaml.safe_load((out / 'resolved_config.yaml').read_bytes())
    complete_paths = sorted((out / 'training_state').glob('epoch_*/complete.json'))
    if complete_paths:
        complete_path = complete_paths[-1]
        complete = json.loads(complete_path.read_bytes())
        assert complete['identity'] == state_identity(cfg, prep['world_size'])
        assert complete['world_size'] == prep['world_size']
        assert complete['boundary'] == 'after_validation_ema_restore_and_counters'
        assert complete['output_dir'] == str(out)
        assert {p.name for p in complete_path.parent.iterdir()} == set(complete['files']) | {'complete.json'}
        assert all((complete_path.parent / name).stat().st_size == receipt['bytes'] for name, receipt in complete['files'].items())
        states[run_id] = {'path': str(complete_path), 'next_epoch': complete['next_epoch'],
                          'identity': complete['identity'], 'complete_json_sha256': hashlib.sha256(complete_path.read_bytes()).hexdigest(),
                          'member_count': len(complete['files']), 'member_bytes': sum(row['bytes'] for row in complete['files'].values()),
                          'verification': 'Published complete marker, frozen configuration identity and member sizes; live state payloads not rehashed.'}

processes = []
for path in Path('/proc').iterdir():
    if not path.name.isdigit():
        continue
    try:
        args = (path / 'cmdline').read_bytes().decode().rstrip('\0').split('\0')
        # Training identity is checked above; retain only other direct project tools here.
        if not any(arg.startswith('/home/guanchenhao/TS_BPP/') and arg.endswith('.py') and not arg.endswith('/train_bpp_formal.py') for arg in args):
            continue
        raw = (path / 'stat').read_text()
        fields = raw[raw.rfind(')') + 2:].split()
        processes.append({'pid': int(path.name), 'ppid': int(fields[1]), 'state': fields[0], 'start_ticks': fields[19], 'argv': args})
    except (OSError, UnicodeError):
        continue
gpu = []
for command in (
    ['nvidia-smi', '--query-gpu=index,uuid,memory.used,utilization.gpu', '--format=csv,noheader'],
    ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,process_name,used_memory', '--format=csv,noheader'],
):
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    gpu.append({'command': command, 'stdout': result.stdout})

usage = collections.Counter()
for directory, _, filenames in os.walk(root):
    for name in filenames:
        path = Path(directory) / name
        try:
            if path.is_symlink():
                continue
            part = path.relative_to(root).parts[0]
            category = 'data_and_required_cache' if part == 'data' else ('staging' if part in ('staging', 'tmp') else 'checkpoints_logs_diagnostics')
            usage[category] += path.stat().st_size
        except FileNotFoundError:
            pass
usage['total'] = sum(usage.values())
assert usage['total'] < 200_000_000_000
assert usage['data_and_required_cache'] < 150_000_000_000
assert usage['staging'] < 5_000_000_000
assert usage['checkpoints_logs_diagnostics'] < 45_000_000_000

candidate = root / 'audit/sparse_prompt_structure_cpu_20261001.json'
candidate_status = {'path': str(candidate), 'exists': candidate.is_file()}
if candidate.is_file():
    candidate_status.update(bytes=candidate.stat().st_size, mtime_ns=candidate.stat().st_mtime_ns)

print(json.dumps({
    'schema': 'tsbpp-combination-training-complete-readonly-handoff-1', 'status': 'verified',
    'observed_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
    'environment': {'python': sys.executable, 'version': sys.version, 'CUDA_VISIBLE_DEVICES': os.environ['CUDA_VISIBLE_DEVICES']},
    'plan_path': str(plan_path), 'plan_sha256': plan_sha,
    'acquisition': {'path': str(report_path), 'run_id': acquisition['run_id'], 'status': acquisition['status'], 'completed': len(actual),
                    'error': acquisition.get('error'), 'lock_present': (root / 'staging/acquisition.lock').exists()},
    'coverage': {key: value['complete'] for key, value in summary['suite_split_summary'].items()},
    'episode_roles': dict(roles), 'unique_episode_uids': len(uids),
    'unchanged_files_since_completion_validation': len(new_files), 'changed_files': changed,
    'cross_role_exact_duplicate_groups': cross_role,
    'duplicate_evidence': str(prior / 'duplicates.json'),
    'cpu_reader_evidence': {'path': str(prior / 'result.json'), 'finished_utc': reader_result['finished_utc'], 'tasks': 5,
                          'reused_after_manifest_sha_and_file_stat_revalidation': True,
                          'limitations': reader_result['limitations']},
    'training': training, 'latest_published_training_states': states,
    'run_artifacts': {run_id: {name: json.loads((Path(run['out']) / name).read_text()) for name in ('preparation.json', 'launch.json') if (Path(run['out']) / name).is_file()} for run_id, run in training.items()},
    'other_project_processes': processes, 'sparse_candidate_report': candidate_status,
    'gpu': gpu, 'usage_bytes': dict(usage),
    'limits': ['No GPU work started; nvidia-smi is observation only.',
               'No test array payloads, model updates, package installations, timers or remote output writes.',
               'All 495 manifest hashes and canonical sizes/mtimes matched the completed audit; canonical payloads not rehashed again.',
               'Disk usage is a live point-in-time file-size snapshot, not a historical peak measurement.',
               'Data readiness does not establish trusted weak supervision or a trainable TS-BPP policy.'],
}, ensure_ascii=False, indent=2))
PY
