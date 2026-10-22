#!/bin/bash
# 7-ep aug baselines (Fable bc810d4 / 45d847a, PI approved 2026-10-20 23:25 PDT): launch a PREPARED run dir (prep7.sh).
# usage: k11Gtrain.sh RUN TOOL(ksp11|ksp9) GPUS(csv) PORT
set -u
RUN=$1; TOOL=$2; G=$3; PORT=$4
source /data/guanchenhao/ts_bpp/k7/env.sh
export CODE=/home/guanchenhao/BPP_cvpr_k111E
export PYTHONPATH=$CODE/implementation:$CODE/tools:$BPP_ROOT
export TMPDIR=/data/guanchenhao/ts_bpp/tmp PYTHONFAULTHANDLER=1
export KSP11_SPATIAL_WEIGHTS=/data/guanchenhao/ts_bpp/weights/vit_base_patch16_dinov3.lvd1689m/model.safetensors
OUT=$RUNS/$RUN
[ -f $OUT/preparation.json ] || { echo "STOP not prepared"; exit 1; }
cd $CODE; echo "### $(date -u) launch $RUN ($TOOL) gpus $G code $(git log --oneline -1 | cut -c1-12)+aug-plumbing"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader
mkdir -p $OUT/aug_sampling
TSBPP_AUG_SAMPLING_LOG=$OUT/aug_sampling CUDA_VISIBLE_DEVICES=$G accelerate launch --num_processes 4 --main_process_port $PORT \
  tools/$TOOL/train_$TOOL.py --worker --out $OUT > $OUT/train.out 2>&1
RC=$?; echo "### $(date -u) train rc=$RC"; ls $OUT/checkpoints
echo TRAIN_DONE
