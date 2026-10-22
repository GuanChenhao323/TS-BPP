#!/bin/bash
# eval_suite.sh GPU KIND(bpp|ksp7) SUITE(combination|chain) CKPT OUT [TIME_PROTOCOL] [CODE_DIR]
# env: EXTRA (extra eval_run.py args, e.g. '--ksp7-legacy-v75 --window-source prior'), SEED (default 2), NINITS (default 100 = 1000 episodes, runbook Phase 1f rev.2, decision doc 7.1), PERT (P1..P4, default none)
# Eval x 10 held-out tasks: the runner / seeding of the BPP R1 Combination baseline
# (runs/k7_r1_comb_clean50_*). Held-out manifests: Combination = libero_spatial_selected_combinations_view,
# Chain = libero_goal_chain_selected_view (10 tasks each).
source /data/guanchenhao/ts_bpp/k7/env.sh
export BPP_ROOT=/dev/shm/BPP_local   # env-building from the RAM copy (Fable 45d847a)
GPU=$1; KIND=$2; SUITE=$3; CK=$4; OUT=$5; TP=${6:-}; [ -n "${7:-}" ] && export CODE=$7 && \
  export PYTHONPATH=$CODE/implementation:$CODE/tools:$BPP_ROOT:$BPP_ROOT/deps/LIBERO:$BPP_ROOT/deps/robomimic
export TMPDIR=/data/guanchenhao/ts_bpp/tmp
case $SUITE in
  combination) M=($(ls $DATA/libero_gen_spatial_combination_hdf5/demonstration_data/libero_spatial_selected_combinations_view/*.hdf5.manifest.json));;
  chain) M=($(ls $DATA/libero_gen_goal_chain_hdf5/demonstration_data/libero_goal_chain_selected_view/*.hdf5.manifest.json));;
esac
[ ${#M[@]} -eq 10 ] || { echo "STOP: ${#M[@]} manifests for $SUITE (want 10)"; exit 1; }
SHA=$(sha256sum $CK | cut -c1-64)
X=""; [ -n "$TP" ] && X="--prompt-time-protocol $TP"
[ -n "${PERT:-}" ] && [ "$PERT" != none ] && X="$X --perturbation $PERT"
X="$X ${EXTRA:-}"
echo "### start $(date -u) $KIND $SUITE $CK sha=$SHA tp=${TP:-default} seed=${SEED:-2} n_inits=${NINITS:-100} pert=${PERT:-none} extra='${EXTRA:-}' code=$(cd $CODE && git log --oneline -1 | cut -c1-40)"
$PY $CODE/tools/ksp/eval_run.py --policy-kind $KIND --checkpoint $CK --checkpoint-sha256 $SHA --bpp-root $BPP_ROOT \
   --manifest ${M[@]} --wrong-task-pool ${M[@]} --n-inits ${NINITS:-100} --seed ${SEED:-2} $X --gpu $GPU --allow-busy-gpu --out $OUT 2>&1 \
   | grep -v -i -E "robosuite warning|pygame|macro" | tail -20   # 2026-10-19: keep WARNING ksp9 lines (the old filter hid them)
echo "### done $(date -u)"
