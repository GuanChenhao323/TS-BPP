set -eu
export CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export HF_HOME=/data/guanchenhao/hf_cache
export TORCH_HOME=/data/guanchenhao/torch_cache
export XDG_CACHE_HOME=/data/guanchenhao/xdg_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export WANDB_MODE=disabled
export PYTHONDONTWRITEBYTECODE=1
export LIBERO_CONFIG_PATH=/data/guanchenhao/libero_config
export PYTHONPATH=/home/guanchenhao/TS_BPP/implementation:/home/guanchenhao/BPP:/home/guanchenhao/BPP/deps/LIBERO:/home/guanchenhao/BPP/deps/robomimic
/data/guanchenhao/envs/bpp-cu128/bin/python -B -u /home/guanchenhao/TS_BPP/tools/check_sparse_prompt_structure.py \
  --plan /data/guanchenhao/ts_bpp/audit/alignment_extension_plan_20261001.json \
  --plan-sha256 96e33dd29101a0a2a97874aa33b979313b9a39b4f7eb7dc46a78eab2f9458705 \
  --time-bundle /data/guanchenhao/ts_bpp/audit/alignment_extension_20261001/causal_indices_v1/manifest.json \
  --time-bundle-sha256 60e13380e1c8ebcc383b62d0998f4b327d0ae60e2374da958411a9e201e143a3 \
  --checkpoint /data/guanchenhao/bpp_runs/libero_all_seed0_5gpu_20260918/checkpoints/latest.ckpt \
  --expected-checkpoint-sha256 cf6536049a6c27f635887b6570869f0272e9b727cd457eedb90f5eb285e16fae \
  --checkpoint-provenance self_trained_original_LIBERO130_seed0_20260918_engineering_only_not_Gen_or_TS_initialization \
  --bpp-root /home/guanchenhao/BPP \
  --threads 4 \
  --report /data/guanchenhao/ts_bpp/audit/sparse_prompt_structure_cpu_20261001.json
