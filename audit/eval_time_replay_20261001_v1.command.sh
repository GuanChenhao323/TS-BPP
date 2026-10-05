set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/home/guanchenhao/TS_BPP/tools:/home/guanchenhao/TS_BPP/implementation:/home/guanchenhao/BPP:/home/guanchenhao/BPP/deps/LIBERO:/home/guanchenhao/BPP/deps/robomimic
export HF_HOME=/data/guanchenhao/hf_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=''
/data/guanchenhao/envs/bpp-cu128/bin/python -B - <<'PY'
import json
from pathlib import Path
from datetime import datetime, timezone
from inspect_formal_training import inspect_runs
from run_libero_alignment_suite import gpu_check

root = Path('/data/guanchenhao/ts_bpp')
states = inspect_runs(root, {})
run = 'bpp_r1_combination164_13epochs_seed0_20261001'
if states[run]['completion_validated'] is not True:
    raise RuntimeError('Combination has not completed all 13 epochs and final checksum validation')
for name, item in states.items():
    if item['status'] not in {'complete', 'prepared'}:
        raise RuntimeError('Another formal run is active or needs review: ' + name)
report = {'utc': datetime.now(timezone.utc).isoformat(), 'formal_runs': states,
          'gpu_before_launch': gpu_check(1), 'planned_physical_gpus': [1],
          'scope': 'Fixed TEST source timing diagnostics; no policy training or evaluation scores'}
with (root / 'audit/eval_time_replay_20261001_v1.guard.json').open('x') as stream:
    json.dump(report, stream, indent=2)
    stream.write('\n')
print(json.dumps({'status': 'full_training_complete_and_GPU1_idle', 'physical_gpu': 1}), flush=True)
PY
set -C
/data/guanchenhao/envs/bpp-cu128/bin/python -B /home/guanchenhao/TS_BPP/tools/run_eval_time_replay.py \
  --execute \
  --plan /data/guanchenhao/ts_bpp/audit/eval_time_replay_plan_20261001.json \
  --plan-sha256 070c12228eb79149710dfc4cf7d9f1ad55b2b6e310072b16e7071dfc80b896ef \
  --out-dir /data/guanchenhao/ts_bpp/audit/eval_time_replay_20261001_v1 \
  --gpu 1 --libero-config /data/guanchenhao/libero_config \
  > /data/guanchenhao/ts_bpp/audit/eval_time_replay_20261001_v1.stdout.log 2>&1
