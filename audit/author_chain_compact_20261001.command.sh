set -euo pipefail
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
/data/guanchenhao/envs/bpp-cu128/bin/python /home/guanchenhao/TS_BPP/tools/compact_bpp_inference_checkpoint.py \
  --source /data/guanchenhao/ts_bpp/models/author_libero_gen/liberogen_goal_chain_behavior_prompting.ckpt \
  --expected-source-sha256 f37e769c9460810be5f59b0ed77e1503c9dbbf2ed9780da85fe2760aac0ef7b4 \
  --source-hf-repo austinpatel/liberogen_goal_chain \
  --source-hf-path liberogen_goal_chain_behavior_prompting.ckpt \
  --source-hf-revision ab2ce394ad4a30b83356083ebdd32cb528be87f2 \
  --out /data/guanchenhao/ts_bpp/models/author_libero_gen/liberogen_goal_chain_behavior_prompting.inference_only.ckpt \
  --report /data/guanchenhao/ts_bpp/audit/author_chain_compact_20261001.json \
  --max-output-bytes 3000000000
