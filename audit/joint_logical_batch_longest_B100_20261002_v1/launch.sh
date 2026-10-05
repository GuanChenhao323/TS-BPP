#!/usr/bin/env bash
set -euo pipefail
task_exit_file=/data/guanchenhao/ts_bpp/audit/joint_logical_batch_longest_B100_20261002_v1/exit_code.txt
trap 'printf "%s\n" "$?" > "$task_exit_file"' EXIT
cd /home/guanchenhao/TS_BPP/run_sources/joint_logical_batch_longest_B100_20261002_v1
export PYTHONPATH=/home/guanchenhao/TS_BPP/run_sources/joint_logical_batch_longest_B100_20261002_v1/implementation:/home/guanchenhao/BPP:/home/guanchenhao/BPP/deps/LIBERO
export LIBERO_CONFIG_PATH=/data/guanchenhao/libero_config
export HF_HOME=/data/guanchenhao/hf_cache TORCH_HOME=/data/guanchenhao/torch_cache XDG_CACHE_HOME=/data/guanchenhao/xdg_cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1
/data/guanchenhao/envs/bpp-cu128/bin/python -B tools/check_joint_logical_batch.py \
  --gpu 0 --out /data/guanchenhao/ts_bpp/audit/joint_logical_batch_longest_B100_20261002_v1/results \
  --libero-config /data/guanchenhao/libero_config --batch-size 100 --microbatch-size 1 --steps 2 \
  --time-contract /data/guanchenhao/ts_bpp/audit/source_protocol_chain311_20261001_v1/manifest.json \
  --time-sha256 a851de0daedec09aec3cfa0f401ac972b9cce60be9ed4a374ae58c479239e9ef \
  --clock-registry /data/guanchenhao/ts_bpp/audit/canonical_clock_registry_20261002_v1/chain311_clock_registry.json \
  --clock-sha256 cc223433a252c70daa4fa83e244bb627448887100cc1f52d26fc315b37d44337
