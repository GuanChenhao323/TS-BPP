#!/bin/bash
# Fable d7fe631 item 2: L2-aug w3 (k11G_l2_aug7 epoch-7 EMA) with the non-privileged world view (the PI's main protocol):
# --ksp9-world-image masked_plate (online per-env plate, dilate 7 px), prompt side = rendered agentview_plate_256
# (canonical_256_plate), as k111_plate_v2.sh; clean + P2 8 cm + reloc 5 cm, held-out Chain, 500 / cell; 2 cards (6, 7),
# eval_suite_shm (/dev/shm BPP), n-envs 25, labels as the privileged evals of this run.
set -u
cd /data/guanchenhao/ts_bpp/k7/k11; source /data/guanchenhao/ts_bpp/k7/env.sh
export KSP11_SPATIAL_WEIGHTS=/data/guanchenhao/ts_bpp/weights/vit_base_patch16_dinov3.lvd1689m/model.safetensors
CODE=/home/guanchenhao/BPP_cvpr_k111E; CK=$RUNS/k11G_l2_aug7/checkpoints/epoch_0007_ema.ckpt
O=$AUD/k11G/k11G_l2_aug7_plate; mkdir -p $O
F="--n-envs 25 --ksp9-mask-flip vertical --image-root $DATA=/data/guanchenhao/ts_bpp/data/canonical_256_plate --ksp9-world-key agentview_world_256 --ksp9-world-image masked_plate --ksp9-plate-dilate-px 7 --log-attention --ksp11-labels $AUD/k11_labels/chain_heldout"
cell () { # GPU NAME PERT EXTRA
  ( SEED=2 NINITS=50 PERT=$3 EXTRA="$F $4" bash /data/guanchenhao/ts_bpp/k7/eval_suite_shm.sh $1 ksp11 chain $CK $O/$2 r1_post_action $CODE > $O/$2.log 2>&1
    echo "$(date -u) $2 $(grep -o 'summary.: {.mean.: [0-9.]*, .lo.: [0-9.]*, .hi.: [0-9.]*' $O/$2.log | tail -1)" ) & }
echo "### $(date -u) L2-aug w3 plate view"
cell 6 clean_plate none "--label plate_clean"
cell 6 P2_plate P2 "--perturbation-param distance_m=0.08 --label plate_P2"
cell 7 reloc_0.05_plate none "--relocation --relocation-param distance_m=0.05 --label plate_d2c_0.05"
wait; echo "### $(date -u) PLATE_L2AUG_DONE"
