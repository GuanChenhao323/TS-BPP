#!/bin/bash
# Fable d7fe631 item 1: Combination relocation-aug data, all 164 Combination train tasks (inverse view, train-role demos),
# generator settings as the Chain sets (3/5/8 cm, 2 draws, both modes, gain 2, gate 0.01, reach 0.01, --open-loop-first: no
# effect here, all pick-place); render256 (rgb, world) -> labels -> strict check -> Stage 0 (k9_s0v92c_comb, 8 parts) ->
# placement <= 1 cm filter -> canonical_aug_comb_f (hard links, manifests with the kept episodes, labels of the kept ones,
# strict check). CPU-moderate (GW / NW / LW workers, nice 10); env builds from the /dev/shm BPP copy.
set -u
source /data/guanchenhao/ts_bpp/k7/env.sh
LB=/dev/shm/BPP_local; [ -d $LB ] || cp -a /home/guanchenhao/BPP $LB
export BPP_ROOT=$LB CODE=/home/guanchenhao/BPP_cvpr_k111f
export PYTHONPATH=$CODE/implementation:$CODE/tools:$CODE/tools/ksp7:$CODE/tools/ksp9:$CODE/tools/data256:$BPP_ROOT:$BPP_ROOT/deps/LIBERO:$BPP_ROOT/deps/robomimic
export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=4 CUDA_VISIBLE_DEVICES=4 OMP_NUM_THREADS=2 DATA256_LOCAL_TMP=/dev/shm/aug256c
K=/data/guanchenhao/ts_bpp/k7/k11; DD=/data/guanchenhao/ts_bpp/data
V=$DATA/libero_gen_spatial_combination_hdf5/demonstration_data/libero_spatial_selected_combinations_inverse_view
R=$DD/canonical_aug_comb; O=$DD/canonical_256_aug_comb; L=$AUD/k11_labels/comb_aug
MANS=$(ls $V/*.manifest.json)
cd $CODE; echo "### $(date -u) generate $(echo $MANS | wc -w) Combination tasks, gen code md5 $(md5sum tools/ksp11/gen_aug_demos.py | cut -c1-12)"
nice -n 10 $PY tools/ksp11/gen_aug_demos.py --bpp-root $BPP_ROOT --tools $CODE/tools --manifest $MANS --demos 0 --distances 0.03 0.05 0.08 \
  --draws 2 --workers ${GW:-16} --gain 2 --gate-tol 0.01 --reach-tol 0.01 --grids 3 --open-loop-first --out $R 2>&1 \
  | grep -v -i -E "warning|pygame|macro" > $R.gen.log
grep -c '"demo"' $R.gen.log; grep -c "wrote" $R.gen.log; grep -E "GEN_AUG_DONE|Error" $R.gen.log | tail -3
grep -q GEN_AUG_DONE $R.gen.log || { echo "STOP generation did not finish"; exit 1; }
echo "### $(date -u) GEN_DONE"
F=$(ls $R/libero_gen_spatial_combination_hdf5/demonstration_data/*/*.hdf5); M=$(ls $R/libero_gen_spatial_combination_hdf5/demonstration_data/*/*.manifest.json)
rm -rf $O $L; cd tools/data256
echo "### $(date -u) render256 rgb"
$PY render256.py plan --out-root $O --files $F --files-root $R 2>&1 | tail -1
NW=${NW:-24}
for i in $(seq 0 $((NW - 1))); do
  MUJOCO_EGL_DEVICE_ID=$((i % 8)) CUDA_VISIBLE_DEVICES=$((i % 8)) nice -n 10 $PY render256.py worker --out-root $O --bpp-root $BPP_ROOT --asset-marker /chiliocosm/assets/ --stage files > $O.rgb.$i.log 2>&1 &
done; wait
$PY render256.py status --out-root $O --stage files 2>&1 | tail -1
echo "### $(date -u) render256 world"
for i in $(seq 0 $((NW - 1))); do
  MUJOCO_EGL_DEVICE_ID=$((i % 8)) CUDA_VISIBLE_DEVICES=$((i % 8)) nice -n 10 $PY render256.py worker --out-root $O --bpp-root $BPP_ROOT --asset-marker /chiliocosm/assets/ --stage files --robot-invisible > $O.world.$i.log 2>&1 &
done; wait
$PY render256.py status --out-root $O --stage files --robot-invisible 2>&1 | tail -1
cd $CODE
echo "### $(date -u) labels"
nice -n 10 $PY tools/ksp11/gen_k11_labels.py --bpp-root $BPP_ROOT --manifest $M --roles train --out $L --workers ${LW:-24} --asset-marker /chiliocosm/assets/ 2>&1 | grep -E '"done"|fail|rror' | tail -3
$PY tools/ksp11/labels.py check --root $L --manifest $M --roles train --strict 2>&1 | tail -1
echo "### $(date -u) Stage 0 (8 parts, Combination Stage 0)"
MA=($M); n=${#MA[@]}; mkdir -p $R/_gen/stage0_parts
for g in 0 1 2 3 4 5 6 7; do
  P=(); for ((i = g; i < n; i += 8)); do P+=(${MA[$i]}); done
  CUDA_VISIBLE_DEVICES=$g $PY tools/ksp11/aug_stage0_check.py --bpp-root $BPP_ROOT --stage0 $RUNS/k9_s0v92c_comb/checkpoints/latest.ckpt \
    --aug-raw $R --aug-256 $O --manifest ${P[@]} --out $R/_gen/stage0_parts/part$g.json > $R/_gen/stage0_parts/part$g.log 2>&1 &
done; wait
R=$R python3 $K/stage0_merge.py
echo "### $(date -u) placement filter"
nice -n 10 $PY $K/aug_place_filter.py --aug-root $R --canon $DATA --bpp-root $BPP_ROOT --tools $CODE/tools \
  --out $K/aug_place_filter_comb.json --workers 12 2>&1 | grep -E "SUMMARY|DONE|Traceback|Error" | cut -c1-700
RN=$DD/canonical_aug_comb_f; ON=$DD/canonical_256_aug_comb_f; LN=$AUD/k11_labels/comb_aug_f
rm -rf $RN $ON $LN; mkdir -p $RN $ON $LN/ep
(cd $R && find libero_gen_spatial_combination_hdf5 -name "*.hdf5" | while read f; do mkdir -p $RN/$(dirname $f); ln $R/$f $RN/$f; done)
(cd $O && find libero_gen_spatial_combination_hdf5 -type f | while read f; do mkdir -p $ON/$(dirname $f); ln $O/$f $ON/$f; done)
R=$R RN=$RN L=$L LN=$LN FJ=$K/aug_place_filter_comb.json python3 $K/comb_f_build.py
export CODE=/home/guanchenhao/BPP_cvpr_k111E; export PYTHONPATH=$CODE/implementation:$CODE/tools:$BPP_ROOT
M=$(ls $RN/libero_gen_spatial_combination_hdf5/demonstration_data/*/*.manifest.json)
cd $CODE; $PY tools/ksp11/labels.py check --root $LN --manifest $M --roles train --strict 2>&1 | tail -1
echo "### $(date -u) COMB_CHAIN_DONE"
