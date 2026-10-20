#!/bin/bash
# K11 P1i item 3 part 2 (Fable c0e068e): 20 train tasks x all train demos, v3 settings + fixture rule; generate ->
# render256 (rgb, then world; NW parallel workers over GPUs 0-7) -> labels -> labels check -> Stage 0. Replaces v2 data.
set -u
source /data/guanchenhao/ts_bpp/k7/env.sh
export CODE=/home/guanchenhao/BPP_cvpr_k111f
export PYTHONPATH=$CODE/implementation:$CODE/tools:$CODE/tools/ksp7:$CODE/tools/ksp9:$CODE/tools/data256:$BPP_ROOT:$BPP_ROOT/deps/LIBERO:$BPP_ROOT/deps/robomimic
export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 DATA256_LOCAL_TMP=/dev/shm/aug256
V=$DATA/libero_gen_goal_chain_hdf5/demonstration_data/libero_goal_chain_selected_inverse_view
R=/data/guanchenhao/ts_bpp/data/canonical_aug; O=/data/guanchenhao/ts_bpp/data/canonical_256_aug; L=$AUD/k11_labels/chain_aug
NW=${NW:-12}
MANS=""; for t in $(cat /data/guanchenhao/ts_bpp/k7/k11/aug_tasks20.txt); do MANS="$MANS $V/${t}_demo.hdf5.manifest.json"; done
rm -rf $R $O $L; cd $CODE
echo "### $(date -u) generate"
$PY tools/ksp11/gen_aug_demos.py --bpp-root $BPP_ROOT --tools $CODE/tools --manifest $MANS --demos 0 --distances 0.03 0.05 0.08 \
  --draws 2 --workers ${GW:-40} --gain 2 --gate-tol 0.01 --reach-tol 0.01 --grids 3 --out $R 2>&1 | grep -v -i -E "warning|pygame|macro" > $R.gen.log
grep -c '"demo"' $R.gen.log; grep -E "wrote|GEN_AUG_DONE|Error" $R.gen.log | tail -25
F=$(ls $R/libero_gen_goal_chain_hdf5/demonstration_data/*/*.hdf5); M=$(ls $R/libero_gen_goal_chain_hdf5/demonstration_data/*/*.manifest.json)
echo "### $(date -u) render256 rgb"
cd tools/data256; $PY render256.py plan --out-root $O --files $F --files-root $R 2>&1 | tail -1
for i in $(seq 0 $((NW - 1))); do
  MUJOCO_EGL_DEVICE_ID=$((i % 8)) CUDA_VISIBLE_DEVICES=$((i % 8)) $PY render256.py worker --out-root $O --bpp-root $BPP_ROOT --asset-marker /chiliocosm/assets/ --stage files > $O.rgb.$i.log 2>&1 &
done; wait; grep -h '"job"' $O.rgb.*.log | grep -c '"failures": 0'; grep -h '"job"' $O.rgb.*.log | grep -v '"failures": 0' | head -3
echo "### $(date -u) render256 world"
for i in $(seq 0 $((NW - 1))); do
  MUJOCO_EGL_DEVICE_ID=$((i % 8)) CUDA_VISIBLE_DEVICES=$((i % 8)) $PY render256.py worker --out-root $O --bpp-root $BPP_ROOT --asset-marker /chiliocosm/assets/ --stage files --robot-invisible > $O.world.$i.log 2>&1 &
done; wait; grep -h '"job"' $O.world.*.log | grep -c '"failures": 0'; grep -h '"job"' $O.world.*.log | grep -v '"failures": 0' | head -3
$PY render256.py status --out-root $O --stage files 2>&1 | tail -1; $PY render256.py status --out-root $O --stage files --robot-invisible 2>&1 | tail -1
cd $CODE
echo "### $(date -u) labels"
$PY tools/ksp11/gen_k11_labels.py --bpp-root $BPP_ROOT --manifest $M --roles train --out $L --workers ${LW:-16} --asset-marker /chiliocosm/assets/ 2>&1 | grep -E 'done|fail' | tail -2
$PY tools/ksp11/labels.py check --root $L --manifest $M --roles train --strict 2>&1 | tail -1
echo "### $(date -u) Stage 0"
$PY tools/ksp11/aug_stage0_check.py --bpp-root $BPP_ROOT --stage0 $RUNS/k9_s0v92c_chain/checkpoints/latest.ckpt --aug-raw $R --aug-256 $O --manifest $M --out $R/_gen/stage0.json 2>&1 | grep -v -i -E "warning|pygame|macro" | tail -2
echo "### $(date -u) CHAIN_DONE"
