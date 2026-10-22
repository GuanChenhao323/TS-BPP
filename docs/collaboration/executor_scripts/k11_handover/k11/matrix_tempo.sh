#!/bin/bash
# Fable 00191a6 (3): evaluation-matrix cells on the Chain 7-ep checkpoints in the idle window before the Combination pair:
# tempo transforms speed_0.5, mixed, retry for L2-aug w3, BPP-aug w3, M0-aug w3 (epoch-7 EMA), same eval settings as
# d_evals7.sh (seed 2, 50 inits x 10 held-out tasks, r1_post_action, n-envs 25, /dev/shm BPP), privileged view.
# Waits until the M0-aug and L2-aug w1 eval chains are done (no training / other evals on 0414 then). 2 waves (5 + 4).
set -u
K=/data/guanchenhao/ts_bpp/k7/k11
until grep -q D7_EVALS_DONE $K/d_evals7_m0.log 2>/dev/null && grep -q D7_EVALS_DONE $K/d_evals7_l2w1.log 2>/dev/null; do sleep 120; done
source /data/guanchenhao/ts_bpp/k7/env.sh
export KSP11_SPATIAL_WEIGHTS=/data/guanchenhao/ts_bpp/weights/vit_base_patch16_dinov3.lvd1689m/model.safetensors
CODE=/home/guanchenhao/BPP_cvpr_k111E
F="--n-envs 25 --ksp9-mask-flip vertical --image-root $DATA=/data/guanchenhao/ts_bpp/data/canonical_256 --ksp9-world-key agentview_world_256 --log-attention"
echo "### $(date -u) tempo matrix cells"
i=0
cell () { # RUN KIND TRANSFORM
  local g=$((i % 8)); i=$((i + 1))
  local X="$F --prompt-transform $3 --label $3"; [ "$2" = ksp11 ] && X="$X --ksp11-labels $AUD/k11_labels/chain_heldout"
  local O=$AUD/k11G/$1; mkdir -p $O
  ( SEED=2 NINITS=50 PERT=none EXTRA="$X" bash /data/guanchenhao/ts_bpp/k7/eval_suite_shm.sh $g $2 chain $RUNS/$1/checkpoints/epoch_0007_ema.ckpt $O/$3 r1_post_action $CODE > $O/$3.log 2>&1
    echo "$(date -u) $1 $3 $(grep -o 'summary.: {.mean.: [0-9.]*, .lo.: [0-9.]*, .hi.: [0-9.]*' $O/$3.log | tail -1)" ) & }
cell k11G_l2_aug7 ksp11 speed_0.5
cell k11G_bpp_aug7 ksp9 speed_0.5
cell k11G_m0_aug7 ksp9 speed_0.5
cell k11G_l2_aug7 ksp11 mixed
cell k11G_bpp_aug7 ksp9 mixed
wait
cell k11G_m0_aug7 ksp9 mixed
cell k11G_l2_aug7 ksp11 retry
cell k11G_bpp_aug7 ksp9 retry
cell k11G_m0_aug7 ksp9 retry
wait
echo "### $(date -u) MATRIX_TEMPO_DONE"
