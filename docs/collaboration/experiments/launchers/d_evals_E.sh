#!/bin/bash
# Screen D evals (Fable 8efa942): held-out Chain 10 x 50, seed 2, r1_post_action, --n-envs 25 (checked: the eval is not
# deterministic run to run, 25 vs 10 differs no more than 10 vs 10). Cells: clean; relocation 3 / 5 cm independent and
# relational; relocation 8 cm independent (never in the training mix); knockout R (ksp11 slow-on runs only); pause_long.
# Packed: the cells share the given GPUs round-robin. Starts itself once the run's launcher log says TRAIN_DONE.
# usage: d_evals.sh RUN GPUS(csv) KNOCKOUT(yes|no)
set -u
RUN=$1; GPUS=(${2//,/ }); KO=$3
until grep -q TRAIN_DONE /data/guanchenhao/ts_bpp/k7/k11/$RUN.log; do sleep 60; done
CK=/data/guanchenhao/ts_bpp/runs/$RUN/checkpoints/epoch_0002_ema.ckpt
[ -f $CK ] || { echo "STOP no epoch-2 EMA"; exit 1; }
echo "### $(date -u) $RUN trained; launching evals on GPUs ${GPUS[*]}"
source /data/guanchenhao/ts_bpp/k7/env.sh
export KSP11_SPATIAL_WEIGHTS=/data/guanchenhao/ts_bpp/weights/vit_base_patch16_dinov3.lvd1689m/model.safetensors
CODE=/home/guanchenhao/BPP_cvpr_k111E
O=$AUD/k11E/$RUN; mkdir -p $O
F="--n-envs 25 --ksp9-mask-flip vertical --image-root $DATA=/data/guanchenhao/ts_bpp/data/canonical_256 --ksp9-world-key agentview_world_256 --log-attention --ksp11-labels $AUD/k11_labels/chain_heldout"
i=0
cell () { # NAME PERT EXTRA
  local g=${GPUS[$((i % ${#GPUS[@]}))]}; i=$((i + 1))
  ( SEED=2 NINITS=50 PERT=$2 EXTRA="$F $3" bash /data/guanchenhao/ts_bpp/k7/eval_suite.sh $g ksp11 chain $CK $O/$1 r1_post_action $CODE > $O/$1.log 2>&1
    echo "$(date -u) $1 $(grep -o 'summary.: {.mean.: [0-9.]*, .lo.: [0-9.]*, .hi.: [0-9.]*' $O/$1.log | tail -1)" ) & }
cell clean none ""
cell reloc_0.05 none "--relocation --relocation-param distance_m=0.05 --label d2c_0.05"
cell reloc_0.05_rel none "--relocation --relocation-param distance_m=0.05 --relocation-param mode=relational --label d2c_0.05_rel"
cell reloc_0.03 none "--relocation --relocation-param distance_m=0.03 --label d2c_0.03"
cell reloc_0.03_rel none "--relocation --relocation-param distance_m=0.03 --relocation-param mode=relational --label d2c_0.03_rel"
cell reloc_0.08 none "--relocation --relocation-param distance_m=0.08 --label d2c_0.08"
[ "$KO" = yes ] && cell knockout_R none "--ksp11-knockout R --label knockout_R"
cell pause_long none "--prompt-transform pause_long"
wait; echo "### $(date -u) D_EVALS_DONE $RUN"
