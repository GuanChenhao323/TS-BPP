#!/bin/bash
# 7-ep aug baselines evals (held-out Chain 10 x 50, seed 2, r1_post_action, --n-envs 25, /dev/shm BPP: Fable 45d847a).
# Epoch-7 EMA. Two waves of 5 cells on GPUs 4-7 (keeps the CPU load moderate while other runs train).
# usage: d_evals7.sh RUN KIND(ksp9|ksp11) [WAIT_LOG]   (WAIT_LOG: another chain's log that must say D7_EVALS_DONE first)
set -u
RUN=$1; KIND=$2; WAIT=${3:-}
K=/data/guanchenhao/ts_bpp/k7/k11
until grep -q TRAIN_DONE $K/$RUN.log; do sleep 120; done
[ -n "$WAIT" ] && until grep -q D7_EVALS_DONE $WAIT; do sleep 120; done
source /data/guanchenhao/ts_bpp/k7/env.sh
export KSP11_SPATIAL_WEIGHTS=/data/guanchenhao/ts_bpp/weights/vit_base_patch16_dinov3.lvd1689m/model.safetensors
CK=$RUNS/$RUN/checkpoints/epoch_0007_ema.ckpt
[ -f $CK ] || { echo "STOP no epoch-7 EMA"; exit 1; }
echo "### $(date -u) $RUN evals ($KIND, $CK)"
CODE=/home/guanchenhao/BPP_cvpr_k111E; O=$AUD/k11G/$RUN; mkdir -p $O; A=$AUD/k10_P1d/d2a
F="--n-envs 25 --ksp9-mask-flip vertical --image-root $DATA=/data/guanchenhao/ts_bpp/data/canonical_256 --ksp9-world-key agentview_world_256 --log-attention"
[ "$KIND" = ksp11 ] && F="$F --ksp11-labels $AUD/k11_labels/chain_heldout"
i=0
cell () { # NAME PERT EXTRA
  local g=$((${G0:-4} + i % 4)); i=$((i + 1))
  ( SEED=2 NINITS=50 PERT=$2 EXTRA="$F $3" bash /data/guanchenhao/ts_bpp/k7/eval_suite_shm.sh $g $KIND chain $CK $O/$1 r1_post_action $CODE > $O/$1.log 2>&1
    echo "$(date -u) $1 $(grep -o 'summary.: {.mean.: [0-9.]*, .lo.: [0-9.]*, .hi.: [0-9.]*' $O/$1.log | tail -1)" ) & }
cell clean none ""
cell reloc_0.05 none "--relocation --relocation-param distance_m=0.05 --label d2c_0.05"
cell reloc_0.05_rel none "--relocation --relocation-param distance_m=0.05 --relocation-param mode=relational --label d2c_0.05_rel"
cell reloc_0.03 none "--relocation --relocation-param distance_m=0.03 --label d2c_0.03"
cell reloc_0.08 none "--relocation --relocation-param distance_m=0.08 --label d2c_0.08"
wait
cell reloc_0.03_rel none "--relocation --relocation-param distance_m=0.03 --relocation-param mode=relational --label d2c_0.03_rel"
cell pause_long none "--prompt-transform pause_long"
cell P2 P2 "--perturbation-param distance_m=0.08"
cell d2b_nearest none "--prompt-assignment $A/assign_nearest.json --prompt-roles test --label d2b_nearest"
cell d2b_farthest none "--prompt-assignment $A/assign_farthest.json --prompt-roles test --label d2b_farthest"
wait; echo "### $(date -u) D7_EVALS_DONE $RUN"
