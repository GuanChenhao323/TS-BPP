#!/bin/bash
# Fable 2220b9d (2): relocation-aug for the 27 open_* / push_* Chain train tasks (19 + 8, not in aug-100), generator
# --open-loop-first, same settings as the 80-task run (all train demos, 3/5/8 cm, 2 draws, gain 2, gate 0.01, reach 0.01);
# then render256 (rgb, world) -> labels -> strict check -> Stage 0 (8 parts). CPU-moderate (trainings + evals run):
# GW / NW / LW workers, nice 10; env builds from the /dev/shm BPP copy (NAS small-file stalls).
set -u
source /data/guanchenhao/ts_bpp/k7/env.sh
LB=/dev/shm/BPP_local; [ -d $LB ] || cp -a /home/guanchenhao/BPP $LB
export BPP_ROOT=$LB CODE=/home/guanchenhao/BPP_cvpr_k111f
export PYTHONPATH=$CODE/implementation:$CODE/tools:$CODE/tools/ksp7:$CODE/tools/ksp9:$CODE/tools/data256:$BPP_ROOT:$BPP_ROOT/deps/LIBERO:$BPP_ROOT/deps/robomimic
export MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=5 CUDA_VISIBLE_DEVICES=5 OMP_NUM_THREADS=2 DATA256_LOCAL_TMP=/dev/shm/aug256
K=/data/guanchenhao/ts_bpp/k7/k11
V=$DATA/libero_gen_goal_chain_hdf5/demonstration_data/libero_goal_chain_selected_inverse_view
R=/data/guanchenhao/ts_bpp/data/canonical_aug_oc; O=/data/guanchenhao/ts_bpp/data/canonical_256_aug_oc; L=$AUD/k11_labels/chain_aug_oc
MANS=""; for t in $(cat $K/aug_tasks_oc.txt); do MANS="$MANS $V/${t}_demo.hdf5.manifest.json"; done
cd $CODE; echo "### $(date -u) generate $(wc -l < $K/aug_tasks_oc.txt) tasks (open-loop-first), gen code md5 $(md5sum tools/ksp11/gen_aug_demos.py | cut -c1-12)"
nice -n 10 $PY tools/ksp11/gen_aug_demos.py --bpp-root $BPP_ROOT --tools $CODE/tools --manifest $MANS --demos 0 --distances 0.03 0.05 0.08 \
  --draws 2 --workers ${GW:-24} --gain 2 --gate-tol 0.01 --reach-tol 0.01 --grids 3 --open-loop-first --out $R 2>&1 \
  | grep -v -i -E "warning|pygame|macro" > $R.gen.log
grep -c '"demo"' $R.gen.log; grep -c "wrote" $R.gen.log; grep -E "GEN_AUG_DONE|Error" $R.gen.log | tail -3
grep -q GEN_AUG_DONE $R.gen.log || { echo "STOP generation did not finish"; exit 1; }
echo "### $(date -u) GEN_DONE"
F=$(ls $R/libero_gen_goal_chain_hdf5/demonstration_data/*/*.hdf5); M=$(ls $R/libero_gen_goal_chain_hdf5/demonstration_data/*/*.manifest.json)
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
echo "### $(date -u) Stage 0 (8 parts)"
MA=($M); n=${#MA[@]}; mkdir -p $R/_gen/stage0_parts
for g in 0 1 2 3 4 5 6 7; do
  P=(); for ((i = g; i < n; i += 8)); do P+=(${MA[$i]}); done
  CUDA_VISIBLE_DEVICES=$g $PY tools/ksp11/aug_stage0_check.py --bpp-root $BPP_ROOT --stage0 $RUNS/k9_s0v92c_chain/checkpoints/latest.ckpt \
    --aug-raw $R --aug-256 $O --manifest ${P[@]} --out $R/_gen/stage0_parts/part$g.json > $R/_gen/stage0_parts/part$g.log 2>&1 &
done; wait
python3 - <<PY
import json, glob, numpy as np
rows = [r for f in sorted(glob.glob('$R/_gen/stage0_parts/part*.json')) for r in json.load(open(f))['rows']]
summ = dict(n=len(rows), frac_same_K=float(np.mean([r['same_K'] for r in rows])),
            mean_src_edge_recall_pm1=float(np.mean([r['src_edge_recall_pm1'] for r in rows if r['src_edge_recall_pm1'] is not None])))
json.dump(dict(summary=summ, rows=rows), open('$R/_gen/stage0.json', 'w'), indent=1); print(json.dumps(summ))
PY
echo "### $(date -u) OC_CHAIN_DONE"
