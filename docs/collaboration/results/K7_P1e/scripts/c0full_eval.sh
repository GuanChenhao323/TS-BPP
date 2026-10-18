#!/bin/bash
# c0full_eval.sh GPU: C0-full final EMA, Combination clean eval, 50 inits x 10 held-out tasks, seed 2 (same runner and
# protocol as the BPP R1 baseline runs/k7_r1_comb_clean50_*; ksp7 default prompt time domain r1_post_action).
source /data/guanchenhao/ts_bpp/k7/env.sh
GPU=$1; R=$RUNS/k7_v75_C0full; CK=$R/checkpoints/latest.ckpt
SHA=$(cat /data/guanchenhao/ts_bpp/k7/p1e/ckpt_C0full_ep13.sha256 2>/dev/null || sha256sum $CK | cut -c1-64)
COMB_M=($(ls $DATA/libero_gen_spatial_combination_hdf5/demonstration_data/libero_spatial_selected_combinations_view/*.hdf5.manifest.json))
echo "### start $(date -u) sha=$SHA"
$PY $CODE/tools/ksp/eval_run.py --policy-kind ksp7 --checkpoint $CK --checkpoint-sha256 $SHA --bpp-root $BPP_ROOT \
   --manifest ${COMB_M[@]} --wrong-task-pool ${COMB_M[@]} --n-inits 50 \
   --gpu $GPU --out $RUNS/k7_v75_C0full_comb_clean50 2>&1 | grep -v -i "warning\|pygame\|macro" | tail -20
echo "### done $(date -u)"
