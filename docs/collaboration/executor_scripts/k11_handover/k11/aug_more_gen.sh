#!/bin/bash
# Fable f8929f3 (2): extend the relocation-aug set to the next 80 train tasks by held-out overlap — GENERATION ONLY here
# (1010 CPU, day window); render / labels / Stage 0 follow on 0414 after Screen D. Output kept apart from the 20-task set.
set -u
source /data/guanchenhao/ts_bpp/k7/env.sh
export CODE=/home/guanchenhao/BPP_cvpr_k111f
export PYTHONPATH=$CODE/implementation:$CODE/tools:$CODE/tools/ksp7:$CODE/tools/ksp9:$CODE/tools/data256:$BPP_ROOT:$BPP_ROOT/deps/LIBERO:$BPP_ROOT/deps/robomimic
export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=3 CUDA_VISIBLE_DEVICES=3 OMP_NUM_THREADS=2
V=$DATA/libero_gen_goal_chain_hdf5/demonstration_data/libero_goal_chain_selected_inverse_view
R=/data/guanchenhao/ts_bpp/data/canonical_aug_more
MANS=""; for t in $(cat /data/guanchenhao/ts_bpp/k7/k11/aug_tasks_more.txt); do MANS="$MANS $V/${t}_demo.hdf5.manifest.json"; done
cd $CODE; echo "### $(date -u) generate $(wc -l < /data/guanchenhao/ts_bpp/k7/k11/aug_tasks_more.txt) tasks"
$PY tools/ksp11/gen_aug_demos.py --bpp-root $BPP_ROOT --tools $CODE/tools --manifest $MANS --demos 0 --distances 0.03 0.05 0.08 \
  --draws 2 --workers ${GW:-32} --gain 2 --gate-tol 0.01 --reach-tol 0.01 --grids 3 --out $R 2>&1 | grep -v -i -E "warning|pygame|macro" > $R.gen.log
grep -c '"demo"' $R.gen.log; grep -c "wrote" $R.gen.log; grep -E "GEN_AUG_DONE|Error" $R.gen.log | tail -3
echo "### $(date -u) GEN_MORE_DONE"
