"""One-shot launch of the full reviewed Chain evaluation; no timer or retry."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, '/home/guanchenhao/TS_BPP/tools')
from check_native_policy import idle_gpu

audit = Path('/data/guanchenhao/ts_bpp/audit')
cpu = audit / 'formal_chain_eval_cpu_20261002_v1/result.json'
record = json.loads(cpu.read_text())
assert record['status'] == 'prepared_not_evaluated'
assert record['strict_loading'] == {'missing': [], 'unexpected': []}
assert record['checkpoint_sha256'] == '70eb084dcb7f9fb400260a9c6750d40b6f91baff3a589a05184461518800ec9e'
assert record['planned_trials'] == 500 and record['planned_tasks'] == 10
assert record['selected_epoch_zero_based'] == 5
out = audit / 'formal_chain_eval_20261002_v1'
assert not out.exists(), 'Do not repeat an existing evaluation'
run = '/data/guanchenhao/ts_bpp/runs/bpp_r1_chain311_7epochs_seed0_20261001'
for entry in Path('/proc').iterdir():
    if not entry.name.isdigit():
        continue
    try:
        args = (entry / 'cmdline').read_bytes().decode().strip('\0').split('\0')
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        continue
    if run in args and '--gpu' in args and any(a.endswith('/evaluate_formal_bpp.py') for a in args):
        raise RuntimeError('Another Chain evaluator is active: ' + entry.name)
gpu = idle_gpu(1)
command = Path('/home/guanchenhao/log/2026-10-02/1257_chain_eval.command.sh')
receipt = audit / 'formal_chain_eval_20261002_v1.launch.json'
data = {'status': 'launching', 'started_utc': datetime.now(timezone.utc).isoformat(),
        'owner': 'current TS-BPP root research session', 'run': run,
        'command': ['bash', str(command)], 'command_sha256': hashlib.sha256(command.read_bytes()).hexdigest(),
        'cpu_check_result_sha256': hashlib.sha256(cpu.read_bytes()).hexdigest(),
        'physical_gpu': 1, 'gpu_before': gpu, 'planned_trials': 500,
        'output': str(out), 'no_new_timer': True,
        'environment': {key: os.environ.get(key) for key in ('PATH', 'PYTHONPATH')}}
with receipt.open('x') as stream:
    json.dump(data, stream, indent=2)
try:
    process = subprocess.Popen(['bash', str(command)], cwd='/home/guanchenhao/TS_BPP',
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        start_new_session=True)
    data.update(status='launched', launcher_pid=process.pid)
except Exception as exc:
    data.update(status='launch_failed', error=type(exc).__name__ + ': ' + str(exc))
    raise
finally:
    receipt.write_text(json.dumps(data, indent=2) + '\n')
print(json.dumps(data), flush=True)
