#!/bin/bash
# Rerun the missing held-out tasks of a hung eval cell (env worker stuck in NFS D state; the cell's processes were killed
# by PID) with the d_evals7.sh arguments, then hard-link the new trials into the cell (per-task union; a hung task dir
# with 0 trials is removed first).
# usage: rerun_tasks.sh RUN KIND(ksp9|ksp11) CELL GPU START COUNT [EXTRA eval_run args...]
set -u
RUN=$1; KIND=$2; CELL=$3; G=$4; S=$5; C=$6; shift 6
source /data/guanchenhao/ts_bpp/k7/env.sh
export BPP_ROOT=/dev/shm/BPP_local CODE=/home/guanchenhao/BPP_cvpr_k111E
export PYTHONPATH=$CODE/implementation:$CODE/tools:$BPP_ROOT:$BPP_ROOT/deps/LIBERO:$BPP_ROOT/deps/robomimic
export TMPDIR=/data/guanchenhao/ts_bpp/tmp
export KSP11_SPATIAL_WEIGHTS=/data/guanchenhao/ts_bpp/weights/vit_base_patch16_dinov3.lvd1689m/model.safetensors
CK=$RUNS/$RUN/checkpoints/epoch_0007_ema.ckpt; SHA=$(sha256sum $CK | cut -c1-64)
M=($(ls $DATA/libero_gen_goal_chain_hdf5/demonstration_data/libero_goal_chain_selected_view/*.hdf5.manifest.json))
O=$AUD/k11G/$RUN; P=${CELL}_t$((S + 1))
F="--n-envs 25 --ksp9-mask-flip vertical --image-root $DATA=/data/guanchenhao/ts_bpp/data/canonical_256 --ksp9-world-key agentview_world_256 --log-attention"
[ "$KIND" = ksp11 ] && F="$F --ksp11-labels $AUD/k11_labels/chain_heldout"
echo "### start $(date -u) $RUN $CELL tasks $((S + 1))-$((S + C)) gpu $G"
for d in $O/$CELL/trials/*/; do [ -z "$(ls $d 2>/dev/null)" ] && rmdir $d && echo "removed empty $(basename $d)"; done
$PY $CODE/tools/ksp/eval_run.py --policy-kind $KIND --checkpoint $CK --checkpoint-sha256 $SHA --bpp-root $BPP_ROOT \
  --manifest ${M[@]:$S:$C} --wrong-task-pool ${M[@]} --n-inits 50 --seed 2 --prompt-time-protocol r1_post_action $F "$@" \
  --gpu $G --allow-busy-gpu --out $O/$P 2>&1 | grep -v -i -E "robosuite warning|pygame|macro" | tail -20 > $O/$P.log
for d in $O/$P/trials/*/; do t=$(basename $d); mkdir -p $O/$CELL/trials/$t; ln $d/* $O/$CELL/trials/$t/; done
for d in $O/$CELL/trials/*/; do echo $(ls $d/*.json | wc -l) $(basename $d); done
echo "### done $(date -u)"; echo RERUN_DONE
