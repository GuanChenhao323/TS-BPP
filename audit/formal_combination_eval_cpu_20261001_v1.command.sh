set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/home/guanchenhao/TS_BPP/tools:/home/guanchenhao/TS_BPP/implementation:/home/guanchenhao/BPP:/home/guanchenhao/BPP/deps/LIBERO:/home/guanchenhao/BPP/deps/robomimic
export HF_HOME=/data/guanchenhao/hf_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=offline
export CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
set -C
/data/guanchenhao/envs/bpp-cu128/bin/python -B /home/guanchenhao/TS_BPP/tools/evaluate_formal_bpp.py \
  --run /data/guanchenhao/ts_bpp/runs/bpp_r1_combination164_13epochs_seed0_20261001 \
  --plan /data/guanchenhao/ts_bpp/audit/libero_formal_data_plan_200gb_20260930.json \
  --plan-sha256 6630c43a46b6511642dfa2731048a0c1af7fbd1dcfe6c5ca3fc78eb4bf034712 \
  --canonical-root /data/guanchenhao/ts_bpp/data/canonical \
  --eval-time-bundle /data/guanchenhao/ts_bpp/audit/eval_time_contract_20261001_v1/manifest.json \
  --eval-time-bundle-sha256 c456b9788077fdcc98966ee502a1fb78e5d4fd6afd9de7393e1878f0405734b0 \
  --out /data/guanchenhao/ts_bpp/audit/formal_combination_eval_cpu_20261001_v1 \
  --check-only \
  > /data/guanchenhao/ts_bpp/audit/formal_combination_eval_cpu_20261001_v1.stdout.log 2>&1
