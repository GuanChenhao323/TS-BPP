"""One-shot CPU validation after resume3 finishes; no timer or training."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

root = Path('/data/guanchenhao/ts_bpp')
tool_root = Path('/home/guanchenhao/TS_BPP/tools')
out = root / 'audit/acquisition_process_recovery_20261001/completion'
plan_path = root / 'audit/libero_formal_data_plan_200gb_20260930.json'
progress_path = root / 'audit/acquire_gen25_resume3_20261001.json'
plan = json.loads(plan_path.read_text())
progress = json.loads(progress_path.read_text())
assert progress['status'] == 'completed_this_invocation'
assert progress['plan_sha256'] == hashlib.sha256(plan_path.read_bytes()).hexdigest()
assert len(progress['completed']) == len(plan['files']) == 495
completed_uids = [item['task_uid'] for item in progress['completed']]
assert len(set(completed_uids)) == 495
assert set(completed_uids) == {item['task_uid'] for item in plan['files']}
assert not (root / 'staging/acquisition.lock').exists()
out.mkdir(exist_ok=False)
env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',
           OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1',
           PYTHONPATH='/home/guanchenhao/TS_BPP/implementation:/home/guanchenhao/BPP:/home/guanchenhao/BPP/deps/LIBERO:/home/guanchenhao/BPP/deps/robomimic')
commands = []

def run(name, *args):
    command = [sys.executable, '-B', str(tool_root / name), *map(str, args)]
    commands.append(command)
    with (out / (str(len(commands)) + '.stdout.log')).open('x') as log:
        subprocess.run(command, env=env, check=True, stdout=log, stderr=subprocess.STDOUT)

summary_path = out / 'canonical_summary.json'
run('summarize_libero_canonical.py', '--plan', plan_path,
    '--canonical-root', root / 'data/canonical', '--out', summary_path)
summary = json.loads(summary_path.read_text())
assert not summary['invalid'], summary['invalid']
assert summary['initial_manifest_count'] == summary['complete_validated'] == 495
assert {f['task_uid'] for f in summary['files']} == {f['task_uid'] for f in plan['files']}
expected = {'combination/train': 164, 'combination/test': 10,
            'chain/train': 311, 'chain/test': 10}
for group, count in expected.items():
    assert summary['suite_split_summary'][group]['complete'] == count
    assert summary['suite_split_summary'][group]['planned'] == count
roles = Counter()
uids = {r: set() for r in ('train', 'val', 'test')}
source_test_demos = 0
for item in summary['files']:
    if item['split'] == 'test':
        source_test_demos += item['source_demo_count']
    for ep in item['episodes']:
        role = ep['role']
        assert ep['episode_uid'] not in uids[role]
        uids[role].add(ep['episode_uid'])
        roles[role] += 1
assert roles == {'train': 9500, 'val': 2375, 'test': source_test_demos}
assert not uids['train'] & uids['val']
assert not uids['train'] & uids['test']
assert not uids['val'] & uids['test']
duplicate_path = out / 'duplicates.json'
run('audit_canonical_duplicates.py', '--plan', plan_path,
    '--manifest-root', root / 'data/canonical',
    '--bddl-table', root / 'audit/bddl_fingerprints_20261001_v1.json',
    '--out', duplicate_path)
duplicates = json.loads(duplicate_path.read_text())
assert duplicates['coverage']['published_unique_valid_tasks'] == 495
assert duplicates['coverage']['missing_task_uids'] == []
assert duplicates['status'] == 'complete_snapshot'
assert duplicates['bddl']['verified_tasks'] == 495
for tier, counts in duplicates['coverage']['fingerprint_tiers'].items():
    assert counts.get('eligible', 0) == sum(roles.values()), (tier, counts)
    assert counts.get('missing_or_unverified', 0) == 0, (tier, counts)
cross_role = {tier: sum(bool(g['cross_role']) for g in groups)
              for tier, groups in duplicates['episode_duplicate_groups'].items()}
assert not any(cross_role.values()), cross_role
selected = {}
ordered = sorted(summary['files'], key=lambda f: hashlib.sha256(f['task_uid'].encode()).hexdigest())
for item in ordered:
    if item['split'] == 'train':
        selected.setdefault((item['suite'], item['source_directory']), item)
assert len(selected) == 4
checks = list(selected.values())
new_uids = {f['task_uid'] for f in progress['completed'] if not f.get('reused')}
new_files = [f for f in ordered if f['task_uid'] in new_uids and f['split'] == 'train']
if new_files and new_files[0]['task_uid'] not in {f['task_uid'] for f in checks}:
    checks.append(new_files[0])
reader_results = []
for i, item in enumerate(checks):
    report = out / f'cpu_reader_task{i}.json'
    run('check_canonical_replay.py', '--manifest', item['manifest_path'],
        '--bpp-root', '/home/guanchenhao/BPP', '--data-root', root, '--report', report)
    d = json.loads(report.read_text())
    assert d['status'] == 'success'
    assert d['train_episodes'] == 20 and d['val_episodes'] == 5
    assert d['device'] == 'cpu' and d['cache_created'] is False
    assert d['task_uids'] == [item['task_uid']]
    reader_results.append(d)
result = {'status': 'success', 'finished_utc': datetime.now(timezone.utc).isoformat(),
          'python': sys.version, 'command': sys.argv, 'commands': commands,
          'environment': {k: env[k] for k in ('CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','PYTHONPATH')},
          'plan_path': str(plan_path), 'progress_path': str(progress_path), 'output_path': str(out),
          'coverage': expected, 'episode_roles': dict(roles),
          'cross_role_exact_duplicate_groups': cross_role, 'cpu_readers': reader_results,
          'limitations': 'Manifest/stat validation plus acquisition SHA checks; sampled CPU RGB/action reads, native unchanged time alignment. Not a full physical time audit, trainable TS-BPP policy, or success-rate evaluation.'}
with (out / 'result.json').open('x') as f:
    json.dump(result, f, ensure_ascii=False, indent=2)
print(json.dumps({k: v for k, v in result.items() if k not in ('commands','cpu_readers')}, ensure_ascii=False))
