#!/bin/bash
# v11.2 (Screen B config) retrain on 0414 to separate "1010 host" from "retrain variance" (classmate's 1010 rerun 38-40 vs our 49.4).
# Same code (BPP_cvpr_k111e), same command as k112_screen_B, only --out differs. Waits until all 8 GPUs are idle 10 min, launches ONCE,
# then evals clean (epoch-2 EMA, 10x50, seed 2, n-envs 25, labels) with BPP_cvpr_k111E.
set -u
RUN=k112_screen_B_rep1
source /data/guanchenhao/ts_bpp/k7/env.sh
export KSP11_SPATIAL_WEIGHTS=/data/guanchenhao/ts_bpp/weights/vit_base_patch16_dinov3.lvd1689m/model.safetensors
export TMPDIR=/data/guanchenhao/ts_bpp/tmp PYTHONFAULTHANDLER=1
CODE=/home/guanchenhao/BPP_cvpr_k111e
export PYTHONPATH=$CODE/implementation:$CODE/tools:$BPP_ROOT
OUT=$RUNS/$RUN
cd $CODE
echo "### $(date -u) prepare $RUN"
if [ ! -f $OUT/preparation.json ]; then
  $PY tools/ksp11/train_ksp11.py --config ksp11_chain_aux_v112 --suite chain --out $OUT --bpp-root /home/guanchenhao/BPP \
    --plan /data/guanchenhao/ts_bpp/audit/chain311_preparation_20261001/scope_plan.json \
    --sidecar /data/guanchenhao/ts_bpp/audit/source_protocol_chain311_20261001_v1/manifest.json \
    --data-root /data/guanchenhao/ts_bpp/data/canonical_256 --world-size 8 \
    --init-checkpoint /data/guanchenhao/ts_bpp/runs/k9_s0v92c_chain/checkpoints/latest.ckpt --stop-after-epoch 2 \
    --labels-root /data/guanchenhao/ts_bpp/audit/k11_labels/chain_train \
    --corr-camera /data/guanchenhao/ts_bpp/audit/k11_labels/cam_agentview_chain.npz || { echo "STOP prepare failed"; exit 1; }
fi
echo "PREPARED"
idle=0
while [ $idle -lt 10 ]; do
  busy=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>2000' | wc -l)
  [ $busy -eq 0 ] && idle=$((idle+1)) || idle=0
  sleep 60
done
U=$(du -s --block-size=1G $RUNS | cut -f1); [ $((U+16)) -le 400 ] || { echo "STOP storage $U"; exit 1; }
echo "### $(date -u) launch $RUN gpus 0-7"
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 accelerate launch --num_processes 8 --main_process_port 29671 \
  tools/ksp11/train_ksp11.py --worker --out $OUT > $OUT/train.out 2>&1
echo "### $(date -u) train rc=$?"; ls $OUT/checkpoints; echo TRAIN_DONE
CK=$OUT/checkpoints/epoch_0002_ema.ckpt; [ -f $CK ] || { echo "STOP no ema"; exit 1; }
O=$AUD/rep_v112; mkdir -p $O
SEED=2 NINITS=50 PERT=none EXTRA="--n-envs 25 --ksp9-mask-flip vertical --image-root $DATA=/data/guanchenhao/ts_bpp/data/canonical_256 --ksp9-world-key agentview_world_256 --log-attention --ksp11-labels $AUD/k11_labels/chain_heldout" \
  bash /data/guanchenhao/ts_bpp/k7/eval_suite_shm.sh 0 ksp11 chain $CK $O/clean r1_post_action /home/guanchenhao/BPP_cvpr_k111E > $O/clean.log 2>&1
echo "$(date -u) clean $(grep -o 'summary.: {.mean.: [0-9.]*, .lo.: [0-9.]*, .hi.: [0-9.]*' $O/clean.log | tail -1)"
echo "### $(date -u) REP_DONE"
