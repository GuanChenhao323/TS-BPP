"""Freeze exact reviewed small code files, then detach one bounded GPU check."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

name = 'joint_logical_batch_longest_B100_20261002_v1'
live = Path('/home/guanchenhao/TS_BPP')
source = live / 'run_sources' / name
audit = Path('/data/guanchenhao/ts_bpp/audit') / name
expected_path = Path(__file__).with_name('source_receipt_expected.json')
expected = json.loads(expected_path.read_bytes())
if source.exists() or audit.exists():
    raise ValueError('Require fresh immutable source and evidence directories')
for relative, digest in expected.items():
    path = Path(relative)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError('Source receipt paths must stay inside the checkout')
    if hashlib.sha256((live / path).read_bytes()).hexdigest() != digest:
        raise ValueError('Live source differs from the reviewed receipt: ' + relative)
source.mkdir(parents=True, exist_ok=False)
for relative, digest in expected.items():
    target = source / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(live / relative, target)
    if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
        raise ValueError('Frozen source copy differs: ' + relative)
shutil.copyfile(expected_path, source / 'source_receipt.json')
audit.mkdir(parents=True, exist_ok=False)
shutil.copyfile(expected_path, audit / 'source_receipt.json')
script = source / 'audit' / name / 'launch.sh'
subprocess.run(['bash', '-n', str(script)], check=True)
with (audit / 'stdout.log').open('wb') as stream:
    process = subprocess.Popen(['bash', str(script)], stdin=subprocess.DEVNULL,
        stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
receipt = dict(shell_pid=process.pid, source=str(source), script=str(script),
    source_receipt_sha256=hashlib.sha256(expected_path.read_bytes()).hexdigest(),
    purpose='complete-contract longest TRAIN prompt; B100, micro1, U4/H16',
    formal_ready=False)
(audit / 'launch.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='ascii')
print(json.dumps(receipt), flush=True)
