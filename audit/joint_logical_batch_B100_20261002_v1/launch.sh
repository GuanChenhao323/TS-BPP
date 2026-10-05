#!/usr/bin/env bash
set -u
cd /home/guanchenhao/TS_BPP/run_sources/joint_logical_batch_B100_20261002_v1
export PYTHONPATH=/home/guanchenhao/TS_BPP/run_sources/joint_logical_batch_B100_20261002_v1/implementation:/home/guanchenhao/BPP:/home/guanchenhao/BPP/deps/LIBERO
export LIBERO_CONFIG_PATH=/data/guanchenhao/libero_config
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1
/data/guanchenhao/envs/bpp-cu128/bin/python -B tools/check_joint_logical_batch.py \
  --gpu 0 --out /data/guanchenhao/ts_bpp/audit/joint_logical_batch_B100_20261002_v1/results \
  --libero-config /data/guanchenhao/libero_config --batch-size 100 --microbatch-size 4 --steps 2
task_result=$?
printf '%s\n' "$task_result" > /data/guanchenhao/ts_bpp/audit/joint_logical_batch_B100_20261002_v1/exit_code.txt
exit "$task_result"
