#!/usr/bin/env bash
set -euo pipefail
r=/data/guanchenhao/ts_bpp/runs/l2_history_r_20261108
old=/data/guanchenhao/ts_bpp/runs/short_history_a100_20261108
export PYTHONPATH="$r/source/implementation:$r/source/tools:$old/support/runtime_helpers:/home/guanchenhao/BPP:/home/guanchenhao/BPP/deps/LIBERO:/home/guanchenhao/BPP/deps/robomimic"
export HF_HOME=/data/guanchenhao/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYNPUT_BACKEND=dummy WANDB_MODE=disabled
export KSP_LOG_DIR="$r/logs"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
export LIBERO_CONFIG_PATH="$old/libero_config" TMPDIR="$r/tmp" PYTHONUNBUFFERED=1
py=/data/guanchenhao/envs/bpp-cu128/bin/python
trap 's=$?; printf "{\"exit_code\":%d}\n" "$s" > "$r/smoke_exit.json"' EXIT
[[ ! -e "$r/checkpoints" ]]
CUDA_VISIBLE_DEVICES='' "$py" -c 'import json;from check_native_policy import idle_gpu;print(json.dumps(idle_gpu(0)))' > "$r/gpu_first.json"
sleep 60
CUDA_VISIBLE_DEVICES='' "$py" -c 'import json;from check_native_policy import idle_gpu;print(json.dumps(idle_gpu(0)))' > "$r/gpu_second.json"
export CUDA_VISIBLE_DEVICES=0
"$py" "$r/scripts/smoke.py" --root "$r" > "$r/logs/smoke.log" 2>&1
