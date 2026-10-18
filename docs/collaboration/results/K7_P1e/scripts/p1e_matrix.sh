#!/bin/bash
# K7 Phase 1e (runbook; design/v7_5_decision_fable.md §4 + §6): nine 2-epoch smokes (ws1) + C0-full (ws6, 13 epochs).
#   p1e_matrix.sh prepare            CPU, once: prepares all 10 run dirs on the NAS; stops on any failure
#   p1e_matrix.sh launch 0414|1012   0414: 8 smokes on GPUs 0-7; 1012: C0-full on GPUs 0-5, C-S1 on GPU 7 (GPU 6 = probes)
source /data/guanchenhao/ts_bpp/k7/env.sh
export TMPDIR=/data/guanchenhao/ts_bpp/tmp; mkdir -p $TMPDIR
K=/data/guanchenhao/ts_bpp/k7; HN=$K/hard_negatives_combination.json
# id | variant | extra prepare args | machine | gpus
MATRIX="C0|S2|--world-size 1 --stop-after-epoch 2|0414|0
C0s1|S2|--world-size 1 --stop-after-epoch 2 --seed 1|0414|1
CB|C_B|--world-size 1 --stop-after-epoch 2|0414|2
CI|C_I|--world-size 1 --stop-after-epoch 2|0414|3
CH|C_H|--world-size 1 --stop-after-epoch 2|0414|4
Cvel|C_vel|--world-size 1 --stop-after-epoch 2|0414|5
Cveldrop|C_veldrop|--world-size 1 --stop-after-epoch 2|0414|6
Cnec|C_nec|--world-size 1 --stop-after-epoch 2|0414|7
CS1|S1|--world-size 1 --stop-after-epoch 2|1012|7
C0full|S2|--world-size 6|1012|0,1,2,3,4,5"
run_dir () { [ "$1" = C0full ] && echo $RUNS/k7_v75_C0full || echo $RUNS/k7_v75_$1_ep2; }
case "$1" in
prepare)
  cd $CODE
  while IFS='|' read -r id var extra mach gpu; do
    R=$(run_dir $id)
    if [ -f $R/preparation.json ]; then echo "$id: already prepared"; continue; fi
    rm -rf $R run_sources/$(basename $R)
    CUDA_VISIBLE_DEVICES="" $PY tools/ksp7/train_ksp7.py --variant $var --suite combination --out $R --bpp-root $BPP_ROOT \
      --plan $COMB_PLAN --sidecar $COMB_SIDE --hard-negatives $HN $extra > $K/logs/p1e_prepare_$id.log 2>&1
    if [ ! -f $R/preparation.json ]; then echo "PREPARE FAILED: $id (see $K/logs/p1e_prepare_$id.log)"; exit 1; fi
    echo "$id ($var $extra): prepared $R"
  done <<< "$MATRIX"
  ;;
launch)
  mach=$2; n=0
  while IFS='|' read -r id var extra m gpu; do
    [ "$m" = "$mach" ] || continue
    R=$(run_dir $id)
    [ -f $R/preparation.json ] || { echo "NOT PREPARED: $id -> abort"; exit 1; }
    [ -f $R/launch.json ] && { echo "$id already launched"; continue; }
    ( cd $K && setsid nohup ./k7_run.sh $gpu $R > $K/logs/p1e_$id.log 2>&1 < /dev/null & )
    echo "$id ($var $extra) -> $mach GPU $gpu: $R"; n=$((n+1))
  done <<< "$MATRIX"
  echo "launched $n"
  ;;
*) echo "usage: $0 prepare | launch 0414|1012"; exit 1;;
esac
