#!/bin/bash
# Screen D launcher (Fable 8efa942 + f8929f3 amendment: aug_task_weight 10): mixed data (originals + 20-task relocation aug, aug_query_frac 0.5, aug_prompt_frac 0.5),
# 2 ep, ws4 x 100, init v92c Chain Stage 0, code k111D (8efa942 + aug plumbing EXEC-FIX, uncommitted patch v2).
# Usage: k11Dtrain4.sh NAME CONFIG GPUS(csv) [ksp11 labels/camera: yes|no]
set -u
NAME=$1; CFG=$2; G=$3; LAB=${4:-yes}
source /data/guanchenhao/ts_bpp/k7/env.sh
export CODE=/home/guanchenhao/BPP_cvpr_k111E
export PYTHONPATH=$CODE/implementation:$CODE/tools:$BPP_ROOT
export TMPDIR=/data/guanchenhao/ts_bpp/tmp PYTHONFAULTHANDLER=1
export KSP11_SPATIAL_WEIGHTS=/data/guanchenhao/ts_bpp/weights/vit_base_patch16_dinov3.lvd1689m/model.safetensors
DATA256=/data/guanchenhao/ts_bpp/data/canonical_256
CHAIN_PLAN=/data/guanchenhao/ts_bpp/audit/chain311_preparation_20261001/scope_plan.json
CHAIN_SIDECAR=/data/guanchenhao/ts_bpp/audit/source_protocol_chain311_20261001_v1/manifest.json
S0_CHAIN=$RUNS/k9_s0v92c_chain/checkpoints/latest.ckpt
OUT=$RUNS/$NAME
X="--stop-after-epoch 2 --aug-root /data/guanchenhao/ts_bpp/data/canonical_aug --aug-query-frac 0.5 --aug-prompt-frac 0.5 --aug-task-weight 10"
[ "$LAB" = yes ] && X="$X --labels-root $AUD/k11_labels/chain_train --aug-labels-root $AUD/k11_labels/chain_aug --corr-camera $AUD/k11_labels/cam_agentview_chain.npz"
cd $CODE; echo "### $(date -u) $CFG code $(git log --oneline -1 | cut -c1-12)+aug-plumbing-v3 gpus $G ws 4 out $NAME labels $LAB"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
$PY tools/ksp11/train_ksp11.py --config $CFG --suite chain --out $OUT \
  --bpp-root $BPP_ROOT --plan $CHAIN_PLAN --sidecar $CHAIN_SIDECAR --data-root $DATA256 --world-size 4 \
  --init-checkpoint $S0_CHAIN $X > $OUT.prepare.log 2>&1 || { echo "STOP prepare"; tail -20 $OUT.prepare.log; exit 1; }
grep -n -E "num_epochs|world_size|^  batch_size|stop_after|readout_offset|z_source|obs_dropout|slow:|lr:" $OUT/resolved_config.yaml | head -14
mkdir -p $OUT/aug_sampling
TSBPP_AUG_SAMPLING_LOG=$OUT/aug_sampling CUDA_VISIBLE_DEVICES=$G accelerate launch --num_processes 4 --main_process_port $((29500 + ${G:0:1})) \
  tools/ksp11/train_ksp11.py --worker --out $OUT > $OUT/train.out 2>&1
RC=$?; echo "### $(date -u) train rc=$RC"; ls $OUT/checkpoints
echo TRAIN_DONE
