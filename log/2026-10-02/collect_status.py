"""Read-only handoff snapshot; run with the existing remote bpp-cu128 Python."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, '/home/guanchenhao/TS_BPP/tools')
from inspect_formal_training import inspect_runs

ROOT = Path('/data/guanchenhao/ts_bpp')
CODE = Path('/home/guanchenhao/TS_BPP')

def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            value.update(block)
    return value.hexdigest()

result = {'checked_utc': datetime.now(timezone.utc).isoformat(),
          'timezone_for_daily_logs': 'Asia/Shanghai',
          'scope': 'Read-only; no CUDA initialization, training, evaluation or mutations',
          'training': inspect_runs(ROOT, {}), 'evaluations': [], 'files': {}}
for path in sorted((ROOT / 'audit').glob('*eval*/result.json')):
    record = json.loads(path.read_text())
    result['evaluations'].append(dict(path=str(path), sha256=digest(path), **{
        key: record.get(key) for key in ('status', 'successes', 'trials', 'success_fraction',
            'checkpoint', 'checkpoint_sha256', 'finished_utc', 'error')}))
for relative in (
    'TS_BPP_Method_Theory_Implementation.md', 'TS_BPP_Experiment_Execution_Playbook.md',
    'tools/evaluate_formal_bpp.py', 'implementation/tsbpp/canonical_joint_batch.py',
    'implementation/tsbpp/selection.py', 'implementation/tsbpp/prompt_tokenizer.py',
    'implementation/tsbpp/structured_training.py', 'tools/collect_libero_recovery.py',
):
    path = CODE / relative
    result['files'][str(path)] = {'exists': path.is_file(),
        'sha256': digest(path) if path.is_file() else None}
result['checkpoints'] = {
    run.name: [{'path': str(p), 'bytes': p.stat().st_size}
               for p in sorted((run / 'checkpoints').iterdir()) if p.is_file()]
    for run in sorted((ROOT / 'runs').glob('bpp_r1_*'))}
counts = {}
for path in ROOT.rglob('*'):
    if path.is_file():
        category = path.relative_to(ROOT).parts[0]
        counts[category] = counts.get(category, 0) + path.stat().st_size
result['storage_bytes_by_category'] = counts
result['storage_total_bytes'] = sum(counts.values())
result['gpu_snapshot'] = subprocess.check_output([
    'nvidia-smi', '--query-gpu=index,memory.used,utilization.gpu',
    '--format=csv,noheader,nounits'], text=True)
result['gpu_process_snapshot'] = subprocess.check_output([
    'nvidia-smi', 'pmon', '-c', '1'], text=True)
result['finished_utc'] = datetime.now(timezone.utc).isoformat()
print(json.dumps(result, indent=2, ensure_ascii=False))
