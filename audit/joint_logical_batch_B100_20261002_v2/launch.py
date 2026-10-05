"""Detach one reviewed bounded preflight and preserve its actual worker PID."""
import json
from pathlib import Path
import subprocess

root = Path('/data/guanchenhao/ts_bpp/audit/joint_logical_batch_B100_20261002_v2')
root.mkdir(parents=True, exist_ok=False)
script = Path(__file__).with_name('launch.sh')
subprocess.run(['bash', '-n', str(script)], check=True)
with (root / 'stdout.log').open('wb') as stream:
    process = subprocess.Popen(['bash', str(script)], stdin=subprocess.DEVNULL,
        stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
(root / 'launch.json').write_text(json.dumps(dict(shell_pid=process.pid,
    script=str(script), frozen_source='/home/guanchenhao/TS_BPP/run_sources/joint_logical_batch_B100_20261002_v1',
    purpose='B100 single-GPU memory/optimizer/EMA preflight', formal_ready=False), indent=2) + '\n', encoding='ascii')
print(json.dumps(dict(shell_pid=process.pid, audit=str(root))), flush=True)
