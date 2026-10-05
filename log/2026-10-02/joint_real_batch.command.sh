#!/usr/bin/env bash
# Historical executed command: v1 failed, v2 passed. Output directories are protected;
# do not execute again during the user-requested pause.
set -euo pipefail
export PYTHONPATH=/home/guanchenhao/TS_BPP/tools:/home/guanchenhao/TS_BPP/implementation:/home/guanchenhao/BPP:/home/guanchenhao/BPP/deps/LIBERO:/home/guanchenhao/BPP/deps/robomimic
export PYTHONDONTWRITEBYTECODE=1
export HF_HOME=/data/guanchenhao/hf_cache TORCH_HOME=/data/guanchenhao/torch_cache XDG_CACHE_HOME=/data/guanchenhao/xdg_cache
export LIBERO_CONFIG_PATH=/data/guanchenhao/libero_config
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export PYNPUT_BACKEND=dummy HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
/data/guanchenhao/envs/bpp-cu128/bin/python -B /home/guanchenhao/TS_BPP/tools/check_joint_real_batch.py --gpu 2 --out /data/guanchenhao/ts_bpp/audit/joint_real_batch_cuda_20261002_v2
