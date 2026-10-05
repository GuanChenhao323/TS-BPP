set -euo pipefail
export HF_HOME=/data/guanchenhao/hf_cache
export XDG_CACHE_HOME=/data/guanchenhao/xdg_cache
export TORCH_HOME=/data/guanchenhao/torch_cache
export LIBERO_CONFIG_PATH=/data/guanchenhao/libero_config
export PYTHONPATH=/home/guanchenhao/TS_BPP/tools:/home/guanchenhao/TS_BPP/implementation:/home/guanchenhao/BPP
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
set -C
/data/guanchenhao/envs/bpp-cu128/bin/python -B /home/guanchenhao/TS_BPP/tools/check_weak_window_features.py \
  --plan /data/guanchenhao/ts_bpp/audit/weak_window_frontend_smoke_20261001.plan.json \
  --expected-plan-sha256 6618e2ac0e9e73836a2141b9d470bef1a237c94abd3bbe680a232d4887a69e53 \
  --time-sidecar /data/guanchenhao/ts_bpp/audit/alignment_extension_20261001/causal_indices_v1/manifest.json \
  --expected-time-sidecar-sha256 60e13380e1c8ebcc383b62d0998f4b327d0ae60e2374da958411a9e201e143a3 \
  --out-dir /data/guanchenhao/ts_bpp/audit/weak_window_frontend_smoke_20261001 \
  --report /data/guanchenhao/ts_bpp/audit/weak_window_frontend_smoke_20261001.report.json \
  --bpp-root /home/guanchenhao/BPP --gpu 0 \
  > /data/guanchenhao/ts_bpp/audit/weak_window_frontend_smoke_20261001.stdout.log 2>&1
