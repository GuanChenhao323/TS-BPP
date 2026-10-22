#!/bin/bash
# Fable bc810d4 item 3: PREPARE (do not launch) the 7-ep aug baselines on the 100-task mix: L2-aug (train_ksp11
# ksp11_L2_regression, init v92c Stage 0), BPP-aug (train_ksp9 bpp_r1_256, from scratch), M0_tempo-aug (train_ksp9
# m0_tempo, from scratch); ws4 x 100, aug_task_weight 3, query / prompt frac 0.5. + a 5-step ws2 smoke of each (separate
# *_smoke dirs, deleted after). Launch later: accelerate launch --num_processes 4 tools/<k>/train_<k>.py --worker --out RUN
set -u
source /data/guanchenhao/ts_bpp/k7/env.sh
export CODE=/home/guanchenhao/BPP_cvpr_k111E
export PYTHONPATH=$CODE/implementation:$CODE/tools:$BPP_ROOT
export TMPDIR=/data/guanchenhao/ts_bpp/tmp
export KSP11_SPATIAL_WEIGHTS=/data/guanchenhao/ts_bpp/weights/vit_base_patch16_dinov3.lvd1689m/model.safetensors
DATA256=/data/guanchenhao/ts_bpp/data/canonical_256
PLAN=/data/guanchenhao/ts_bpp/audit/chain311_preparation_20261001/scope_plan.json
SIDE=/data/guanchenhao/ts_bpp/audit/source_protocol_chain311_20261001_v1/manifest.json
S0=$RUNS/k9_s0v92c_chain/checkpoints/latest.ckpt
AUGX="--aug-root /data/guanchenhao/ts_bpp/data/canonical_aug100 --aug-256-root /data/guanchenhao/ts_bpp/data/canonical_256_aug100 --aug-query-frac 0.5 --aug-prompt-frac 0.5 --aug-task-weight 3"
cd $CODE
prep () { # NAME LAUNCHER CONFIG WS EXTRA...
  local N=$1 L=$2 C=$3 W=$4; shift 4
  rm -rf $RUNS/$N $RUNS/$N.prepare.log $CODE/run_sources/$N
  $PY tools/$L/train_$L.py --config $C --suite chain --out $RUNS/$N --bpp-root $BPP_ROOT --plan $PLAN --sidecar $SIDE \
    --data-root $DATA256 --world-size $W $AUGX "$@" > $RUNS/$N.prepare.log 2>&1 && echo "prepared $N" || { echo "STOP prepare $N"; tail -15 $RUNS/$N.prepare.log; }
}
echo "### $(date -u) prepare (7 ep, ws4)"
prep k11G_l2_aug7 ksp11 ksp11_L2_regression 4 --init-checkpoint $S0
prep k11G_bpp_aug7 ksp9 bpp_r1_256 4
prep k11G_m0_aug7 ksp9 m0_tempo 4
for N in k11G_l2_aug7 k11G_bpp_aug7 k11G_m0_aug7; do [ -f $RUNS/$N/preparation.json ] && python3 -c "
import json; p=json.load(open('$RUNS/$N/preparation.json')); a=p.get('aug') or {}
print('$N', 'epochs', p.get('epochs'), 'ws', p.get('world_size'), 'lr', p.get('lr'), 'aug', {k: a.get(k) for k in ('aug_task_weight','aug_query_frac','aug_prompt_frac')}, 'n_aug', a.get('n_aug_episodes'), 'tasks_aug', sum(1 for v in (a.get('counts') or {}).values() if isinstance(v, dict) and v.get('aug')))"; done
echo "### $(date -u) smokes (ws2, 5 steps)"
g=0; port=29700
for spec in "k11G_l2_smoke ksp11 ksp11_L2_regression --init-checkpoint $S0" "k11G_bpp_smoke ksp9 bpp_r1_256" "k11G_m0_smoke ksp9 m0_tempo"; do
  set -- $spec; N=$1; L=$2; C=$3; shift 3
  prep $N $L $C 2 --smoke-steps 5 --epochs 1 "$@"
  mkdir -p $RUNS/$N/aug_sampling; port=$((port + 1))
  ( TSBPP_AUG_SAMPLING_LOG=$RUNS/$N/aug_sampling CUDA_VISIBLE_DEVICES=$g,$((g + 1)) accelerate launch --num_processes 2 --main_process_port $port \
      tools/$L/train_$L.py --worker --out $RUNS/$N > $RUNS/$N/train.out 2>&1
    echo "$N rc=$? unused=$(grep -a -c -i 'not used in producing loss' $RUNS/$N/train.out) errors=$(grep -a -E '^[A-Za-z]*Error' $RUNS/$N/train.out | grep -v -c nfs) $(tr '\r' '\n' < $RUNS/$N/train.out | grep -a -o -E '[0-9]+/[0-9]+ \[[^]]*s/it' | tail -1) ckpts=$(ls $RUNS/$N/checkpoints 2>/dev/null | tr '\n' ' ')"
    cat $RUNS/$N/aug_sampling/*.jsonl 2>/dev/null | python3 -c "
import sys,json; rows=[json.loads(l) for l in sys.stdin]; both=[r for r in rows if r['both']]; pw=[r for r in rows if r['prompt_weighted']]
print('  $N sampling', dict(batches=len(rows), aug_task_frac_seen=round(len(both)/max(1,len(rows)),3), q=round(sum(r['n_aug'] for r in both)/max(1,sum(r['n'] for r in both)),3), p=round(sum(r['prompt_aug'] for r in pw)/max(1,len(pw)),3)))" ) &
  g=$((g + 2))
done; wait
for N in k11G_l2_smoke k11G_bpp_smoke k11G_m0_smoke; do rm -rf $RUNS/$N $RUNS/$N.prepare.log $CODE/run_sources/$N; done
echo "### $(date -u) PREP7_DONE"
