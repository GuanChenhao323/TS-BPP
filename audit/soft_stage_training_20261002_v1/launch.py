"""Launch one frozen-source, real-data soft-stage P diagnostic in background."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

root = Path('/home/guanchenhao/TS_BPP')
base = Path('/data/guanchenhao/ts_bpp')
audit = base / 'audit/soft_stage_training_20261002_v1'
name = 'ts_p_soft_stage_prompt_action_seed0_20261002_v1'
out = base / 'runs' / name
frozen = root / 'run_sources' / name
if out.exists() or frozen.exists():
    raise ValueError('Run identity already exists; inspect it instead of restarting')
test_log = (audit / 'tests.log').read_text()
if not test_log.rstrip().endswith('OK') or 'Ran 287 tests' not in test_log:
    raise ValueError('Require the completed native integration suite')
expected = json.loads((audit / 'source_sync.json').read_text())
for row in expected:
    if hashlib.sha256((root / row['relative_path']).read_bytes()).hexdigest() != row['sha256']:
        raise ValueError('Reviewed source changed before launch')
sys.path.insert(0, str(root / 'tools'))
from check_native_policy import idle_gpu
gpu = idle_gpu(1)
used = int(subprocess.check_output(['du', '-sb', str(base)], text=True).split()[0])
# Model plus optimizer checkpoint and atomic replacement require at most 16 GB.
if used + 16_000_000_000 > 200_000_000_000:
    raise ValueError('Insufficient project budget for checkpoint replacement')
if shutil.disk_usage(base).free < 16_000_000_000:
    raise ValueError('Insufficient filesystem space')
out.mkdir()
files = [path for path in (root / 'implementation').rglob('*')
         if path.is_file() and '__pycache__' not in path.parts
         and path.suffix in {'.py', '.json', '.txt'}]
files += [root / 'tools/train_ts_structure_pilot.py', root / 'tools/check_native_policy.py']
sources = []
for path in sorted(files):
    target = frozen / path.relative_to(root)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, target)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
        raise ValueError('Frozen source differs from reviewed source')
    sources.append(dict(source=str(path), frozen=str(target), sha256=digest))
for row in expected:
    if hashlib.sha256((frozen / row['relative_path']).read_bytes()).hexdigest() != row['sha256']:
        raise ValueError('Frozen source differs from the reviewed source')
(frozen / 'snapshot.json').write_text(json.dumps(sources, indent=2) + '\n')
env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1',
           TRANSFORMERS_OFFLINE='1', HF_HOME='/data/guanchenhao/hf_cache',
           TORCH_HOME='/data/guanchenhao/torch_cache', XDG_CACHE_HOME='/data/guanchenhao/xdg_cache',
           LIBERO_CONFIG_PATH='/data/guanchenhao/libero_config',
           MPLCONFIGDIR=str(out / 'plot_cache'), MUJOCO_GL='egl', PYNPUT_BACKEND='dummy',
           OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
           PYTHONPATH=str(frozen / 'implementation') + ':/home/guanchenhao/BPP')
argv = ['/data/guanchenhao/envs/bpp-cu128/bin/python', '-B',
        str(frozen / 'tools/train_ts_structure_pilot.py'), '--gpu', '1', '--out', str(out),
        '--steps', '100', '--libero-config', '/data/guanchenhao/libero_config']
with (out / 'stdout.log').open('xb') as stream:
    process = subprocess.Popen(argv, cwd=frozen, env=env, stdout=stream,
                               stderr=subprocess.STDOUT, start_new_session=True)
receipt = dict(status='launched_initialization_not_yet_optimizer_update',
               pid=process.pid, argv=argv, created_utc=datetime.now(timezone.utc).isoformat(),
               gpu_before=gpu, project_bytes_before=used, frozen_source=str(frozen),
               snapshot_sha256=hashlib.sha256((frozen / 'snapshot.json').read_bytes()).hexdigest(),
               native_tests_sha256=hashlib.sha256((audit / 'tests.log').read_bytes()).hexdigest(),
               scope='Two-demo P diagnostic for active prompt/action learning; not full benchmark training',
               actor_conditioning='predicted_soft_stage_training',
               inference_conditioning='runtime_confidence_gated')
(out / 'launch.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt), flush=True)
