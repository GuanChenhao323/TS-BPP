"""Fixed 10-task author reference, using three native-style task shards.

Run on the project GPU host with the existing BPP environment. This is an
experiment record, not a scheduler. Each child independently checks GPU idleness.
"""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_root), str(_root / "implementation")]

import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone

ROOT = Path('/data/guanchenhao/ts_bpp')
CODE = Path(__file__).resolve().parents[2]
RUN = ROOT / 'audit/author_combination_reference_seed2_v1_20261001'
sys.path.insert(0, str(CODE))
from tools.checks.check_native_policy import idle_gpu

paths = sorted((ROOT / 'data/canonical/libero_gen_spatial_combination_hdf5/demonstration_data/libero_spatial_selected_combinations_view').glob('*.hdf5.manifest.json'))
if len(paths) != 10:
    raise ValueError('Expected exactly 10 published Combination test tasks')
gpus = [0, 1, 2]
gpu_checks = [idle_gpu(gpu) for gpu in gpus]
RUN.mkdir(exist_ok=False)
environment = dict(os.environ, PYTHONPATH=f'/home/guanchenhao/BPP:{CODE}:{CODE}/implementation',
                   HF_HOME='/data/guanchenhao/hf_cache', XDG_CACHE_HOME='/data/guanchenhao/xdg_cache',
                   TORCH_HOME='/data/guanchenhao/torch_cache', PYTHONDONTWRITEBYTECODE='1',
                   TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1')
record = dict(started_utc=datetime.now(timezone.utc).isoformat(), status='launching',
              purpose='author reference; no fitting or test-based model selection',
              task_distribution='sorted tasks, round robin, as native load_env_runner with shuffle_tasks=False',
              seed=2, physical_gpus=gpus, gpu_checks=gpu_checks,
              expected_task_uids=[json.loads(p.read_text())['task_uid'] for p in paths],
              expected_trials=500, workers=[],
              environment={key: environment[key] for key in ['PYTHONPATH', 'HF_HOME', 'XDG_CACHE_HOME', 'TORCH_HOME', 'PYTHONDONTWRITEBYTECODE', 'TOKENIZERS_PARALLELISM']},
              tool_sha256=hashlib.sha256((CODE / 'tools/evaluation/evaluate_author_bpp.py').read_bytes()).hexdigest())
launch_path = RUN / 'launch.json'
for rank, gpu in enumerate(gpus):
    selected = paths[rank::len(gpus)]
    output = RUN / f'rank{rank}'
    command = [sys.executable, str(CODE / 'tools/evaluation/evaluate_author_bpp.py'),
               '--checkpoint', str(ROOT / 'models/author_libero_gen/liberogen_spatial_combination_behavior_prompting.ckpt'),
               '--checkpoint-sha256', '74e0f841f3b86f1383adda23dab59fddee8806a4bcb5685ed7f826afb320c097',
               '--checkpoint-revision', '0e4c1fdf496592583acfbde51ce82880006aa0f3',
               '--bpp-root', '/home/guanchenhao/BPP', '--out', str(output),
               '--gpu', str(gpu), '--purpose', 'reference_evaluation',
               '--n-inits', '50', '--n-envs', '10', '--seed', '2',
               '--manifest', *map(str, selected)]
    with (RUN / f'rank{rank}.log').open('xb') as log:
        child = subprocess.Popen(command, env=environment, stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    record['workers'].append(dict(rank=rank, physical_gpu=gpu, pid=child.pid,
                                   command=command, result=str(output / 'result.json'),
                                   log=str(RUN / f'rank{rank}.log')))
    launch_path.write_text(json.dumps(record, indent=2) + '\n')
record['status'] = 'launched'
launch_path.write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(record, indent=2))
