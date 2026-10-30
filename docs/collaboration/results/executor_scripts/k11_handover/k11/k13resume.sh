#!/bin/bash
# Screen F13: resume a run (ws4) from its complete epoch state after the 2026-10-30 18:34 UTC storage-guard abort at the epoch-2 save
# (runs/ was 398.9 GB; freed to 353 GB). Usage: k13resume.sh RUN STATE_DIR_NAME GPUS PORT
set -u
RUN=$1; ST=$2; G=$3; PORT=$4
source /data/guanchenhao/ts_bpp/k7/env.sh
export CODE=/home/guanchenhao/BPP_cvpr_k13
export PYTHONPATH=$CODE/implementation:$CODE/tools:$BPP_ROOT
export TMPDIR=/data/guanchenhao/ts_bpp/tmp PYTHONFAULTHANDLER=1
export KSP11_SPATIAL_WEIGHTS=/data/guanchenhao/ts_bpp/weights/vit_base_patch16_dinov3.lvd1689m/model.safetensors
OUT=$RUNS/$RUN
U=$(du -s --block-size=1G $RUNS | cut -f1); [ $((U+16+8)) -le 400 ] || { echo "STOP storage $U"; exit 1; }
cd $CODE; echo "### $(date -u) resume $RUN from $ST code $(git log --oneline -1 | cut -c1-12) gpus $G (runs $U GB)"
N=$(ls $OUT/train.out* | wc -l); mv $OUT/train.out $OUT/train.out.part$N
mkdir -p $OUT/aug_sampling
TSBPP_AUG_SAMPLING_LOG=$OUT/aug_sampling CUDA_VISIBLE_DEVICES=$G accelerate launch --num_processes 4 --main_process_port $PORT \
  tools/ksp11/train_ksp11.py --worker --out $OUT --resume-state $OUT/training_state/$ST > $OUT/train.out 2>&1
RC=$?; echo "### $(date -u) train rc=$RC"; ls $OUT/checkpoints
echo TRAIN_DONE
