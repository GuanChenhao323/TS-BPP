#!/usr/bin/env bash
set -euo pipefail
task_exit_file=/data/guanchenhao/ts_bpp/audit/joint_logical_batch_B100_20261002_v2/exit_code.txt
trap 'printf "%s\n" "$?" > "$task_exit_file"' EXIT
cd /home/guanchenhao/TS_BPP/run_sources/joint_logical_batch_B100_20261002_v1
export PYTHONPATH=/home/guanchenhao/TS_BPP/run_sources/joint_logical_batch_B100_20261002_v1/implementation:/home/guanchenhao/BPP:/home/guanchenhao/BPP/deps/LIBERO
export LIBERO_CONFIG_PATH=/data/guanchenhao/libero_config
export HF_HOME=/data/guanchenhao/hf_cache TORCH_HOME=/data/guanchenhao/torch_cache XDG_CACHE_HOME=/data/guanchenhao/xdg_cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1
/data/guanchenhao/envs/bpp-cu128/bin/python -B tools/check_joint_logical_batch.py \
  --gpu 0 --out /data/guanchenhao/ts_bpp/audit/joint_logical_batch_B100_20261002_v2/results \
  --libero-config /data/guanchenhao/libero_config --batch-size 100 --microbatch-size 4 --steps 2
