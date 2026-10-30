#!/bin/bash
# M9 corr panel (d) on a v13 (k13F_v13 epoch-2 EMA) trial: eval_heat.py (Correspondence recorder) clean, 1 task x 4 inits, --n-envs 1,
# GPU 0, /dev/shm BPP; then paper_figs.py corr on each init with the heat file + corr camera.
set -u
source /data/guanchenhao/ts_bpp/k7/env.sh
export BPP_ROOT=/dev/shm/BPP_local
export CODE=/home/guanchenhao/BPP_cvpr_k13
export PYTHONPATH=$CODE/implementation:$CODE/tools:$BPP_ROOT:$BPP_ROOT/deps/LIBERO:$BPP_ROOT/deps/robomimic
export TMPDIR=/data/guanchenhao/ts_bpp/tmp
export KSP11_SPATIAL_WEIGHTS=/data/guanchenhao/ts_bpp/weights/vit_base_patch16_dinov3.lvd1689m/model.safetensors
CK=$RUNS/k13F_v13/checkpoints/epoch_0002_ema.ckpt; SHA=$(sha256sum $CK | cut -c1-64)
M=($(ls $DATA/libero_gen_goal_chain_hdf5/demonstration_data/libero_goal_chain_selected_view/*.hdf5.manifest.json))
TK=turn_on_the_stove_and_then_put_the_bowl_on_the_stove
O=$AUD/paper_figs; D=$O/heat_v13_clean; rm -rf $D; mkdir -p $D
cd $CODE
echo "### $(date -u) heat v13 clean $TK"
EVAL_RUN=$CODE/tools/ksp/eval_run.py HEAT_OUT=$D $PY docs/collaboration/results/figs/k11_heat/eval_heat.py --policy-kind ksp11 --checkpoint $CK \
  --checkpoint-sha256 $SHA --bpp-root $BPP_ROOT --manifest ${M[@]} --wrong-task-pool ${M[@]} --n-inits 4 --seed 2 --prompt-time-protocol r1_post_action \
  --ksp9-mask-flip vertical --image-root $DATA=/data/guanchenhao/ts_bpp/data/canonical_256 --ksp9-world-key agentview_world_256 \
  --log-attention --ksp11-labels $AUD/k11_labels/chain_heldout --task-filter $TK --n-envs 1 --gpu 0 --allow-busy-gpu --out $D/eval 2>&1 | grep -E "eval_heat|summary|Error" | tail -5
for f in $D/eval/trials/${TK}_demo/init_*.json; do
  i=$(basename $f .json); s=$(python3 -c "import json;print(json.load(open('$f'))['success'])")
  echo "== $i success=$s"
  $PY tools/ksp11/figs/paper_figs.py corr --trial $f --heat $D/heat_calls.npz --camera $AUD/k11_labels/cam_agentview_chain.npz \
    --bpp-root /home/guanchenhao/BPP --frames-cache $O/corr_v13_${i}_frames.npz --out $O/corr_v13_stove_${i} 2>&1 | tail -2
done
echo "### $(date -u) CORR_DONE"
