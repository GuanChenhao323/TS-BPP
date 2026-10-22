#!/bin/bash
# Fable 235e6d1 item 2 / 00191a6 (3): Combination 13 ep, L2-aug + M0-aug in parallel (4 + 4 GPUs, all of 0414) on
# canonical_aug_comb_f (placement <= 1 cm), w3, aug query / prompt 0.5 / 0.5, ws4; L2 from the Combination Stage 0
# (k9_s0v92c_comb), config ksp11_L2_regression_combination (= ksp11_L2_regression with suite: combination). Waits for the
# Combination aug chain (COMB_CHAIN_DONE, strict labels check clean) and the tempo matrix cells (MATRIX_TEMPO_DONE: no
# training while the CPU-bound matrix runs), prepares both runs, then launches each ONCE (no retry).
set -u
K=/data/guanchenhao/ts_bpp/k7/k11
until grep -q COMB_CHAIN_DONE $K/aug_comb_chain.log 2>/dev/null; do sleep 120; grep -q "^STOP" $K/aug_comb_chain.log && { echo "STOP comb chain stopped"; exit 1; }; done
tail -n 2 $K/aug_comb_chain.log | grep -q "missing 0 invalid 0" || { echo "STOP: comb_aug_f strict labels check not clean"; tail -n 4 $K/aug_comb_chain.log; exit 1; }
source /data/guanchenhao/ts_bpp/k7/env.sh
export CODE=/home/guanchenhao/BPP_cvpr_k111E
export PYTHONPATH=$CODE/implementation:$CODE/tools:$BPP_ROOT
export TMPDIR=/data/guanchenhao/ts_bpp/tmp
export KSP11_SPATIAL_WEIGHTS=/data/guanchenhao/ts_bpp/weights/vit_base_patch16_dinov3.lvd1689m/model.safetensors
PLAN=/data/guanchenhao/ts_bpp/audit/libero_formal_data_plan_200gb_20260930.json
SIDE=/data/guanchenhao/ts_bpp/audit/source_protocol_snapshot_20261001_v1/manifest.json
D=/data/guanchenhao/ts_bpp/data
AUGX="--aug-root $D/canonical_aug_comb_f --aug-256-root $D/canonical_256_aug_comb_f --aug-query-frac 0.5 --aug-prompt-frac 0.5 --aug-task-weight 3"
cd $CODE
prep () { # NAME LAUNCHER CONFIG EXTRA...
  local N=$1 L=$2 C=$3; shift 3
  rm -rf $RUNS/$N $RUNS/$N.prepare.log $CODE/run_sources/$N
  $PY tools/$L/train_$L.py --config $C --suite combination --out $RUNS/$N --bpp-root $BPP_ROOT --plan $PLAN --sidecar $SIDE \
    --data-root $D/canonical_256 --world-size 4 $AUGX "$@" > $RUNS/$N.prepare.log 2>&1 && echo "prepared $N" || { echo "STOP prepare $N"; tail -15 $RUNS/$N.prepare.log; exit 1; }
  python3 -c "
import json; p=json.load(open('$RUNS/$N/preparation.json')); a=p.get('aug') or {}
print('$N', 'epochs', p.get('epochs'), 'ws', p.get('world_size'), 'aug', {k: a.get(k) for k in ('aug_task_weight','aug_query_frac','aug_prompt_frac')}, 'n_aug', a.get('n_aug_episodes'))"
}
echo "### $(date -u) prepare Combination 13 ep"
prep k11H_l2_aug_comb13 ksp11 ksp11_L2_regression_combination --init-checkpoint $RUNS/k9_s0v92c_comb/checkpoints/latest.ckpt
prep k11H_m0_aug_comb13 ksp9 m0_tempo
until grep -q MATRIX_TEMPO_DONE $K/matrix_tempo.log 2>/dev/null; do sleep 120; done
while pgrep -f "[e]val_run.py" > /dev/null || pgrep -f "[t]rain_ksp(9|11).py --worker" > /dev/null; do sleep 120; done
# storage guard (check_state_storage_budget: used + 16 GB <= 400 GB on runs/): the pair adds ~75 GB over 13 epochs ->
# hold the launch until runs/ is <= 300 GB (deletions need the user's / PI's approval; nothing is deleted here)
used () { python3 -c "
import os
t = 0
for r, d, f in os.walk('$RUNS'):
    for x in f:
        try: t += os.path.getsize(os.path.join(r, x))
        except OSError: pass
print(int(t / 1e9))"; }
while [ "$(used)" -gt 300 ]; do echo "$(date -u) HOLD: runs/ $(used) GB > 300 GB (needs approved deletions)"; sleep 600; done
echo "### $(date -u) launch Combination pair (runs/ $(used) GB)"
nohup bash $K/k11Gtrain.sh k11H_l2_aug_comb13 ksp11 0,1,2,3 29621 > $K/k11H_l2_aug_comb13.log 2>&1 < /dev/null &
nohup bash $K/k11Gtrain.sh k11H_m0_aug_comb13 ksp9 4,5,6,7 29622 > $K/k11H_m0_aug_comb13.log 2>&1 < /dev/null &
echo "### $(date -u) COMB13_LAUNCHED"
