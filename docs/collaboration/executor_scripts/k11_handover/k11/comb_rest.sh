#!/bin/bash
# Combination aug chain, continued (replaces the tail of aug_comb_chain.sh, which was stopped by PID 2026-10-23 04:4x UTC):
# its labels stage ran at ~13 episodes/min with 23 / 25 workers in NFS D state (writing ep/*.npz + a 15 MB index.json to the
# NAS). Here: labels RESUMED with the output on /dev/shm (14 921 / 18 817 already done are kept), copied back to the NAS
# labels root, strict check, Stage 0 (8 parts), placement <= 1 cm filter, canonical_aug_comb_f build -- the same commands
# as aug_comb_chain.sh. Markers are appended to aug_comb_chain.log so comb13_queue.sh proceeds as planned.
set -u
source /data/guanchenhao/ts_bpp/k7/env.sh
LB=/dev/shm/BPP_local
export BPP_ROOT=$LB CODE=/home/guanchenhao/BPP_cvpr_k111f
export PYTHONPATH=$CODE/implementation:$CODE/tools:$CODE/tools/ksp7:$CODE/tools/ksp9:$CODE/tools/data256:$BPP_ROOT:$BPP_ROOT/deps/LIBERO:$BPP_ROOT/deps/robomimic
export MUJOCO_GL=egl OMP_NUM_THREADS=2
K=/data/guanchenhao/ts_bpp/k7/k11; DD=/data/guanchenhao/ts_bpp/data; LOG=$K/aug_comb_chain.log
R=$DD/canonical_aug_comb; O=$DD/canonical_256_aug_comb; L=$AUD/k11_labels/comb_aug; LS=/dev/shm/comb_aug_labels
M=$(ls $R/libero_gen_spatial_combination_hdf5/demonstration_data/*/*.manifest.json)
cd $CODE
echo "### $(date -u) labels resume on /dev/shm ($(ls $L/ep | wc -l) done on the NAS)" | tee -a $LOG
rm -rf $LS; mkdir -p $LS; (cd $L && tar cf - .) | (cd $LS && tar xf -)
echo "copied to shm: $(ls $LS/ep | wc -l) files" | tee -a $LOG
nice -n 10 $PY tools/ksp11/gen_k11_labels.py --bpp-root $BPP_ROOT --manifest $M --roles train --out $LS --resume --workers 48 --asset-marker /chiliocosm/assets/ 2>&1 | grep -E '"done"|fail|todo|rror' | tail -3 | tee -a $LOG
$PY tools/ksp11/labels.py check --root $LS --manifest $M --roles train --strict 2>&1 | tail -1 | tee -a $LOG
echo "### $(date -u) copy labels back to the NAS" | tee -a $LOG
rm -rf $L.new; mkdir -p $L.new; (cd $LS && tar cf - .) | (cd $L.new && tar xf -)
rm -rf $L.old; mv $L $L.old && mv $L.new $L && rm -rf $L.old
$PY tools/ksp11/labels.py check --root $L --manifest $M --roles train --strict 2>&1 | tail -1 | tee -a $LOG
echo "### $(date -u) Stage 0 (8 parts, Combination Stage 0)" | tee -a $LOG
MA=($M); n=${#MA[@]}; mkdir -p $R/_gen/stage0_parts
for g in 0 1 2 3 4 5 6 7; do
  P=(); for ((i = g; i < n; i += 8)); do P+=(${MA[$i]}); done
  CUDA_VISIBLE_DEVICES=$g $PY tools/ksp11/aug_stage0_check.py --bpp-root $BPP_ROOT --stage0 $RUNS/k9_s0v92c_comb/checkpoints/latest.ckpt \
    --aug-raw $R --aug-256 $O --manifest ${P[@]} --out $R/_gen/stage0_parts/part$g.json > $R/_gen/stage0_parts/part$g.log 2>&1 &
done; wait
R=$R python3 $K/stage0_merge.py | tee -a $LOG
echo "### $(date -u) placement filter" | tee -a $LOG
MUJOCO_EGL_DEVICE_ID=4 CUDA_VISIBLE_DEVICES=4 nice -n 10 $PY $K/aug_place_filter.py --aug-root $R --canon $DATA --bpp-root $BPP_ROOT --tools $CODE/tools \
  --out $K/aug_place_filter_comb.json --workers 32 2>&1 | grep -E "SUMMARY|DONE|Traceback|Error" | cut -c1-700 | tee -a $LOG
RN=$DD/canonical_aug_comb_f; ON=$DD/canonical_256_aug_comb_f; LN=$AUD/k11_labels/comb_aug_f
rm -rf $RN $ON $LN; mkdir -p $RN $ON $LN/ep
(cd $R && find libero_gen_spatial_combination_hdf5 -name "*.hdf5" | while read f; do mkdir -p $RN/$(dirname $f); ln $R/$f $RN/$f; done)
(cd $O && find libero_gen_spatial_combination_hdf5 -type f | while read f; do mkdir -p $ON/$(dirname $f); ln $O/$f $ON/$f; done)
R=$R RN=$RN L=$L LN=$LN FJ=$K/aug_place_filter_comb.json python3 $K/comb_f_build.py | tee -a $LOG
export CODE=/home/guanchenhao/BPP_cvpr_k111E; export PYTHONPATH=$CODE/implementation:$CODE/tools:$BPP_ROOT
MF=$(ls $RN/libero_gen_spatial_combination_hdf5/demonstration_data/*/*.manifest.json)
cd $CODE; $PY tools/ksp11/labels.py check --root $LN --manifest $MF --roles train --strict 2>&1 | tail -1 | tee -a $LOG
echo "### $(date -u) COMB_CHAIN_DONE" | tee -a $LOG
