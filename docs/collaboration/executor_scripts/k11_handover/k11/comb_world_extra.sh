#!/bin/bash
# Combination aug render256 world stage: +32 extra workers on the same plan (the chain's 24 workers run at ~7k frames/min,
# 0414 otherwise idle). Workers claim whole jobs from the plan, so nothing is rendered twice.
set -u
source /data/guanchenhao/ts_bpp/k7/env.sh
LB=/dev/shm/BPP_local
export BPP_ROOT=$LB CODE=/home/guanchenhao/BPP_cvpr_k111f
export PYTHONPATH=$CODE/implementation:$CODE/tools:$CODE/tools/ksp7:$CODE/tools/ksp9:$CODE/tools/data256:$BPP_ROOT:$BPP_ROOT/deps/LIBERO:$BPP_ROOT/deps/robomimic
export MUJOCO_GL=egl OMP_NUM_THREADS=2 DATA256_LOCAL_TMP=/dev/shm/aug256c
O=/data/guanchenhao/ts_bpp/data/canonical_256_aug_comb
cd $CODE/tools/data256
echo "### $(date -u) +32 world workers"
for i in $(seq 24 55); do
  MUJOCO_EGL_DEVICE_ID=$((i % 8)) CUDA_VISIBLE_DEVICES=$((i % 8)) nice -n 10 $PY render256.py worker --out-root $O --bpp-root $BPP_ROOT --asset-marker /chiliocosm/assets/ --stage files --robot-invisible > $O.world.$i.log 2>&1 &
done; wait
$PY render256.py status --out-root $O --stage files --robot-invisible 2>&1 | tail -1
echo "### $(date -u) EXTRA_WORLD_DONE"
