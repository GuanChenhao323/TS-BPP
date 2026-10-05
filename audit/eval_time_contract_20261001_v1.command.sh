set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=/home/guanchenhao/TS_BPP/tools:/home/guanchenhao/TS_BPP/implementation:/home/guanchenhao/BPP
export CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
set -C
/data/guanchenhao/envs/bpp-cu128/bin/python -B /home/guanchenhao/TS_BPP/tools/publish_eval_time_contract.py \
  --metadata-dir /data/guanchenhao/ts_bpp/audit/eval_prompt_time_20261001_v1 \
  --audit-summary-sha256 143a48de4564e7296deacf0a5cd1efef8be2fb217ae2521da94c45a3c7f81439 \
  --reviewed-sources /data/guanchenhao/ts_bpp/audit/eval_source_review_20261001_v1/reviewed_sources.json \
  --reviewed-sources-sha256 dac6eb46a06676761b5419564a3e4af2c0fd0a170877e885b36af93e357fbede \
  --replay-suite /data/guanchenhao/ts_bpp/audit/eval_time_replay_20261001_v1/suite.json \
  --replay-suite-sha256 e600952832613aef652684c8bc1815051b5f659f886ae5f925444323e07c6f2f \
  --out-dir /data/guanchenhao/ts_bpp/audit/eval_time_contract_20261001_v1 \
  > /data/guanchenhao/ts_bpp/audit/eval_time_contract_20261001_v1.stdout.log 2>&1
