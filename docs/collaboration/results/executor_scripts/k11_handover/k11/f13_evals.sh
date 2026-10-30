#!/bin/bash
# Screen F13 evals (Fable eefd16f Phase 1k step 4). RUN=k13F_l2 -> GPUs 4-7, RUN=k13F_v13 -> GPUs 0-3; each waits for its own
# TRAIN_DONE. epoch-2 EMA, 10 x 50, seed 2, r1_post_action, n-envs 25, labels chain_heldout, /dev/shm BPP, code BPP_cvpr_k13.
# Cells: clean / reloc 5, 8, 10 cm ind + rel / P2 8 cm / pause_long (+ knockout servo / knockout R for v13). The 8 cm direction
# split is computed afterwards from the reloc_0.08 trials (k11_finals_split.py rule).
set -u
RUN=$1
K=/data/guanchenhao/ts_bpp/k7/k11
until grep -q TRAIN_DONE $K/$RUN.log; do sleep 120; done
source /data/guanchenhao/ts_bpp/k7/env.sh
export KSP11_SPATIAL_WEIGHTS=/data/guanchenhao/ts_bpp/weights/vit_base_patch16_dinov3.lvd1689m/model.safetensors
CODE=/home/guanchenhao/BPP_cvpr_k13
F="--n-envs 25 --ksp9-mask-flip vertical --image-root $DATA=/data/guanchenhao/ts_bpp/data/canonical_256 --ksp9-world-key agentview_world_256 --log-attention --ksp11-labels $AUD/k11_labels/chain_heldout"
CK=$RUNS/$RUN/checkpoints/epoch_0002_ema.ckpt; O=$AUD/k13F/$RUN; mkdir -p $O
[ -f $CK ] || { echo "STOP no epoch-2 EMA for $RUN"; exit 1; }
cell () { # GPU NAME PERT EXTRA
  ( SEED=2 NINITS=50 PERT=$3 EXTRA="$F $4" bash /data/guanchenhao/ts_bpp/k7/eval_suite_shm.sh $1 ksp11 chain $CK $O/$2 r1_post_action $CODE > $O/$2.log 2>&1
    echo "$(date -u) $RUN $2 $(grep -o 'summary.: {.mean.: [0-9.]*, .lo.: [0-9.]*, .hi.: [0-9.]*' $O/$2.log | tail -1)" ) & }
R="--relocation --relocation-param"
echo "### $(date -u) Screen F13 evals $RUN"
if [ $RUN = k13F_l2 ]; then G=(4 5 6 7); else G=(0 1 2 3); fi
cell ${G[0]} clean none ""
cell ${G[1]} reloc_0.05 none "$R distance_m=0.05 --label d2c_0.05"
cell ${G[2]} reloc_0.08 none "$R distance_m=0.08 --label d2c_0.08"
cell ${G[3]} reloc_0.10 none "$R distance_m=0.10 --label d2c_0.10"
wait
cell ${G[0]} reloc_0.05_rel none "$R distance_m=0.05 $R mode=relational --label d2c_0.05_rel"
cell ${G[1]} reloc_0.08_rel none "$R distance_m=0.08 $R mode=relational --label d2c_0.08_rel"
cell ${G[2]} reloc_0.10_rel none "$R distance_m=0.10 $R mode=relational --label d2c_0.10_rel"
cell ${G[3]} pause_long none "--prompt-transform pause_long"
wait
cell ${G[0]} P2 P2 "--perturbation-param distance_m=0.08"
if [ $RUN = k13F_v13 ]; then
  cell ${G[1]} knockout_servo none "--ksp11-knockout servo --label knockout_servo"
  cell ${G[2]} knockout_R none "--ksp11-knockout R --label knockout_R"
  cell ${G[3]} knockout_servo_reloc_0.08 none "--ksp11-knockout servo $R distance_m=0.08 --label d2c_0.08_knockout_servo"
fi
wait
echo "### $(date -u) F13_EVALS_DONE $RUN"
