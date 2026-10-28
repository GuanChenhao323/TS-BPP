#!/bin/bash
# Cross-evaluation of the two v11.2 (Screen B config) checkpoints, clean, 10 x 50, seed 2: separates "training differs" from
# "eval code / flags differ".
#   X1: OUR Screen B ckpt (k112_screen_B, 0414-trained, our eval 49.4) with HIS eval code + HIS flags (his reeval: 40.0 on his ckpt)
#   X2: HIS baseline ckpt (v12_screen_20261024/baseline, 1010-trained) with OUR eval code BPP_cvpr_k111E (k111e cannot read the z_source key) + OUR flags
#   X3: OUR Screen B ckpt with OUR eval code BPP_cvpr_k111E (consistency check vs the original 49.4 under k111e)
set -u
source /data/guanchenhao/ts_bpp/k7/env.sh
export KSP11_SPATIAL_WEIGHTS=/data/guanchenhao/ts_bpp/weights/vit_base_patch16_dinov3.lvd1689m/model.safetensors
export TMPDIR=/data/guanchenhao/ts_bpp/tmp
O=$AUD/cross_v112; rm -rf $O; mkdir -p $O
M=($(ls $DATA/libero_gen_goal_chain_hdf5/demonstration_data/libero_goal_chain_selected_view/*.hdf5.manifest.json))
OURS=$RUNS/k112_screen_B/checkpoints/epoch_0002_ema.ckpt
HIS=$RUNS/v12_screen_20261024/baseline/checkpoints/epoch_0002_ema.ckpt
HC=/mnt/data/gch/home_guanchenhao/BPP_cvpr_v12_dynamic_20261024/run_sources/baseline
HCODE=/mnt/data/gch/home_guanchenhao/BPP_cvpr_v12_dynamic_20261024   # his PYTHONPATH root (screen_dynamic_r.py)
echo "### $(date -u) cross eval"
( PYTHONPATH=$HCODE/implementation:$HCODE/tools:$BPP_ROOT:$BPP_ROOT/deps/LIBERO:$BPP_ROOT/deps/robomimic $PY $HC/tools/ksp/eval_run.py --policy-kind ksp11 --checkpoint $OURS \
    --checkpoint-sha256 $(sha256sum $OURS | cut -c1-64) --state-key ema_model --bpp-root $BPP_ROOT --manifest ${M[@]} \
    --n-inits 50 --n-envs 25 --prompt-slots 10 --seed 2 --gpu 6 --out $O/X1_ours_ckpt_his_eval --prompt-time-protocol r1_post_action \
    --ksp9-mask-flip vertical --image-root $DATA=/data/guanchenhao/ts_bpp/data/canonical_256 --ksp9-world-key agentview_world_256 \
    --log-attention --ksp11-labels $AUD/k11_labels/chain_heldout > $O/X1.log 2>&1
  echo "$(date -u) X1 $(python3 -c "import json;print(json.load(open('$O/X1_ours_ckpt_his_eval/summary.json'))['overall'])" 2>&1)" ) &
for X in X2 X3; do
  CK=$HIS; G=7; N=X2_his_ckpt_our_eval; [ $X = X3 ] && { CK=$OURS; G=5; N=X3_ours_ckpt_our_eval; }
  ( SEED=2 NINITS=50 PERT=none EXTRA="--ksp9-mask-flip vertical --image-root $DATA=/data/guanchenhao/ts_bpp/data/canonical_256 --ksp9-world-key agentview_world_256 --log-attention --ksp11-labels $AUD/k11_labels/chain_heldout"       bash /data/guanchenhao/ts_bpp/k7/eval_suite.sh $G ksp11 chain $CK $O/$N r1_post_action /home/guanchenhao/BPP_cvpr_k111E > $O/$X.log 2>&1
    echo "$(date -u) $X $(python3 -c "import json;print(json.load(open('$O/$N/summary.json'))['overall'])" 2>&1 | tail -1)" ) &
done
wait
echo "### $(date -u) CROSS_DONE"
