"""Fixed engineering experiment; run remotely after the 35-UID contract passes."""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_root), str(_root / "implementation")]


import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
import subprocess

ROOT = Path('/data/guanchenhao/ts_bpp')
CODE = Path(__file__).resolve().parents[2]
NAME = 'r1_native_training_smoke_v1_20261001'

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--causal-manifest', type=Path, required=True)
parser.add_argument('--causal-sha256', required=True)
args = parser.parse_args()
sys.path.insert(0, str(CODE))
from tools.checks.check_native_policy import idle_gpu
from tools.trainers.train_bpp_shared import read_selection

if hashlib.sha256(args.causal_manifest.read_bytes()).hexdigest() != args.causal_sha256:
    raise ValueError('Final reviewed time contract hash differs')
run = ROOT / 'runs' / NAME
launch_path = ROOT / 'audit' / (NAME + '.launch.json')
selection_path = ROOT / 'audit' / (NAME + '.selection.json')
log_path = ROOT / 'audit' / (NAME + '.stdout.log')
if any(path.exists() for path in (run, launch_path, selection_path, log_path)):
    raise ValueError('Refusing to overwrite an existing engineering experiment')
source_plan = ROOT / 'audit/alignment_extension_plan_20261001.json'
plan = json.loads(source_plan.read_text())
selection = dict(purpose='engineering_training_smoke',
                 source_selection_plan=str(source_plan),
                 source_selection_plan_sha256=hashlib.sha256(source_plan.read_bytes()).hexdigest(),
                 manifest_paths=[t['manifest_path'] for t in plan['tasks']],
                 task_uids=[t['task_uid'] for t in plan['tasks']],
                 train_episode_uids=[e['episode_uid'] for t in plan['tasks'] for e in t['episodes']],
                 expected_train_demos=2, expected_val_demos=5,
                 causal_sidecar_manifest=str(args.causal_manifest),
                 causal_sidecar_sha256=args.causal_sha256)
with selection_path.open('x') as stream:
    json.dump(selection, stream, indent=2)
read_selection(selection_path)
sizes = {}
for path in ROOT.iterdir():
    sizes[path.name] = (sum(p.stat().st_size for p in path.rglob('*') if p.is_file())
                        if path.is_dir() else path.stat().st_size)
category = sum(size for name, size in sizes.items() if name not in ('data', 'staging'))
reserve = 8_000_000_000
if category + reserve > 30_000_000_000 or sum(sizes.values()) + reserve > 200_000_000_000:
    raise ValueError('Insufficient checkpoint/project budget for the bounded run')
gpu = idle_gpu(0)
environment = dict(os.environ,
                   PYTHONPATH=f'/home/guanchenhao/BPP:{CODE}:{CODE}/implementation',
                   HF_HOME='/data/guanchenhao/hf_cache', XDG_CACHE_HOME='/data/guanchenhao/xdg_cache',
                   TORCH_HOME='/data/guanchenhao/torch_cache', PYTHONDONTWRITEBYTECODE='1',
                   HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONUNBUFFERED='1',
                   WANDB_MODE='disabled', TOKENIZERS_PARALLELISM='false')
command = [sys.executable, str(CODE / 'tools/trainers/train_bpp_shared.py'),
           '--selection', str(selection_path), '--bpp-root', '/home/guanchenhao/BPP',
           '--out', str(run), '--gpu', '0', '--steps', '20', '--batch-size', '8', '--seed', '0']
with log_path.open('xb') as log:
    child = subprocess.Popen(command, env=environment, stdin=subprocess.DEVNULL,
                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
record = dict(started_utc=datetime.now(timezone.utc).isoformat(), pid=child.pid,
              command=command, log=str(log_path), output=str(run), gpu_before_launch=gpu,
              budget_before=sizes, reserved_checkpoint_bytes=reserve,
              environment={k: environment[k] for k in
                           ('PYTHONPATH','HF_HOME','XDG_CACHE_HOME','TORCH_HOME',
                            'HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','WANDB_MODE')},
              tool_sha256=hashlib.sha256((CODE / 'tools/trainers/train_bpp_shared.py').read_bytes()).hexdigest(),
              selection_sha256=hashlib.sha256(selection_path.read_bytes()).hexdigest())
with launch_path.open('x') as stream:
    json.dump(record, stream, indent=2)
print(json.dumps(record, indent=2))
