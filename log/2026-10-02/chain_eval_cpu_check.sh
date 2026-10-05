#!/usr/bin/env bash
# Prepared handoff command; NOT executed during log creation. No GPU or rollout.
# Run on the GPU server after checking no other owner is starting this evaluation.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/home/guanchenhao/TS_BPP/tools:/home/guanchenhao/TS_BPP/implementation:/home/guanchenhao/BPP:/home/guanchenhao/BPP/deps/LIBERO:/home/guanchenhao/BPP/deps/robomimic
export CUDA_VISIBLE_DEVICES=''
export HF_HOME=/data/guanchenhao/hf_cache
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=offline
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
TSBPP_CHECK_OUT=/data/guanchenhao/ts_bpp/audit/formal_chain_eval_cpu_20261002_v1
test ! -e "$TSBPP_CHECK_OUT"
set -C
/data/guanchenhao/envs/bpp-cu128/bin/python -B /home/guanchenhao/TS_BPP/tools/evaluate_formal_bpp.py \
  --run /data/guanchenhao/ts_bpp/runs/bpp_r1_chain311_7epochs_seed0_20261001 \
  --plan /data/guanchenhao/ts_bpp/audit/libero_formal_data_plan_200gb_20260930.json \
  --plan-sha256 6630c43a46b6511642dfa2731048a0c1af7fbd1dcfe6c5ca3fc78eb4bf034712 \
  --canonical-root /data/guanchenhao/ts_bpp/data/canonical \
  --eval-time-bundle /data/guanchenhao/ts_bpp/audit/eval_time_contract_20261001_v1/manifest.json \
  --eval-time-bundle-sha256 c456b9788077fdcc98966ee502a1fb78e5d4fd6afd9de7393e1878f0405734b0 \
  --out "$TSBPP_CHECK_OUT" --check-only \
  > "${TSBPP_CHECK_OUT}.stdout.log" 2>&1
