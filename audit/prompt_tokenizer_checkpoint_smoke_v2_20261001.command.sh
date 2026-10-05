set -eu
export HF_HOME=/data/guanchenhao/hf_cache
export XDG_CACHE_HOME=/data/guanchenhao/xdg_cache
export TORCH_HOME=/data/guanchenhao/torch_cache
export LIBERO_CONFIG_PATH=/data/guanchenhao/libero_config
export PYTHONPATH=/home/guanchenhao/BPP:/home/guanchenhao/TS_BPP/implementation
export PYTHONDONTWRITEBYTECODE=1
/data/guanchenhao/envs/bpp-cu128/bin/python -B /home/guanchenhao/TS_BPP/tools/check_prompt_tokenizer.py \
  --checkpoint /data/guanchenhao/bpp_runs/libero_all_seed0_5gpu_20260918/checkpoints/latest.ckpt \
  --expected-checkpoint-sha256 cf6536049a6c27f635887b6570869f0272e9b727cd457eedb90f5eb285e16fae \
  --checkpoint-provenance self_trained_original_LIBERO_130_seed0_20260918_not_author_LIBERO_Gen \
  --manifest /data/guanchenhao/ts_bpp/data/canonical/libero_gen_goal_chain_hdf5/demonstration_data/libero_goal_chain_firststep_view/turn_on_the_stove_demo.hdf5.manifest.json \
  --demo demo_33 \
  --alignment-report /data/guanchenhao/ts_bpp/audit/alignment_extension_20261001/task0_demo_33.json \
  --gpu 1 \
  --report /data/guanchenhao/ts_bpp/audit/prompt_tokenizer_checkpoint_smoke_v2_20261001.json
