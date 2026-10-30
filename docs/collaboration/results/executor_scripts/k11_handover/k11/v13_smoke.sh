#!/bin/bash
# Fable eefd16f Phase 1k step 3: DDP smoke (2 GPUs each, ~250 optimizer steps) of ksp11_chain_aux_v13 and _v13_R0 on the
# Screen F13 data (canonical_aug100_35, w3), code BPP_cvpr_k13 (3c6acd7 + the eval_run servo knockout choice). Checks: no
# unused-parameter error; warm_start.json lists exactly the 4 servo13 keys missing; validate_optimizer_parameters passes;
# servo_closed_frac 0.3-0.6, servo_closed_cmd_agree >= 0.9; after ~200 steps l_servo < l_servo_zero and servo13_W_norm > 0.
# Runs are scratch (*_smoke, deleted after the report); each is stopped by PID once its train log passes step 250 (or 45 min).
set -u
source /data/guanchenhao/ts_bpp/k7/env.sh
export CODE=/home/guanchenhao/BPP_cvpr_k13
export PYTHONPATH=$CODE/implementation:$CODE/tools:$BPP_ROOT
export TMPDIR=/data/guanchenhao/ts_bpp/tmp PYTHONFAULTHANDLER=1
export KSP11_SPATIAL_WEIGHTS=/data/guanchenhao/ts_bpp/weights/vit_base_patch16_dinov3.lvd1689m/model.safetensors
K=/data/guanchenhao/ts_bpp/k7/k11/k13; D=/data/guanchenhao/ts_bpp/data
COMMON="--suite chain --bpp-root $BPP_ROOT --plan /data/guanchenhao/ts_bpp/audit/chain311_preparation_20261001/scope_plan.json \
 --sidecar /data/guanchenhao/ts_bpp/audit/source_protocol_chain311_20261001_v1/manifest.json --data-root $D/canonical_256 \
 --world-size 2 --init-checkpoint $RUNS/k9_s0v92c_chain/checkpoints/latest.ckpt --stop-after-epoch 1 \
 --aug-root $D/canonical_aug100_35 --aug-256-root $D/canonical_256_aug100_35 --aug-query-frac 0.5 --aug-prompt-frac 0.5 --aug-task-weight 3 \
 --labels-root $AUD/k11_labels/chain_train --aug-labels-root $AUD/k11_labels/chain_aug100_35 \
 --corr-camera $AUD/k11_labels/cam_agentview_chain.npz"
cd $CODE
smoke () { # NAME CONFIG GPUS PORT
  local N=$1 C=$2 G=$3 P=$4 OUT=$RUNS/$1
  rm -rf $OUT $OUT.prepare.log $CODE/run_sources/$N
  $PY tools/ksp11/train_ksp11.py --config $C --out $OUT $COMMON > $OUT.prepare.log 2>&1 || { echo "STOP prepare $N"; tail -15 $OUT.prepare.log; return; }
  echo "$(date -u) prepared $N; launch on $G"
  CUDA_VISIBLE_DEVICES=$G accelerate launch --num_processes 2 --main_process_port $P tools/ksp11/train_ksp11.py --worker --out $OUT > $OUT/train.out 2>&1 &
  local PID=$! t0=$(date +%s) s=-1
  while kill -0 $PID 2>/dev/null; do
    s=$(python3 -c "
import json, glob
m = -1
for f in glob.glob('$OUT/ksp11_train_log.rank0.jsonl'):
    for l in open(f):
        try: m = max(m, int(json.loads(l).get('step', -1)))
        except Exception: pass
print(m)")
    [ "$s" -ge 250 ] && break
    [ $(( $(date +%s) - t0 )) -gt 2700 ] && { echo "$N: 45 min cap at step $s"; break; }
    sleep 30
  done
  kill -0 $PID 2>/dev/null && { pkill -P $PID; kill $PID; echo "$(date -u) $N stopped by PID at step $s"; } || { echo "$N EXITED early"; tail -30 $OUT/train.out; }
}
echo "### $(date -u) v13 smoke"
smoke k13_smoke_v13 ksp11_chain_aux_v13 2,3 29661 > $K/smoke_v13.log 2>&1 &
smoke k13_smoke_v13R0 ksp11_chain_aux_v13_R0 4,5 29662 > $K/smoke_v13R0.log 2>&1 &
wait
for N in k13_smoke_v13 k13_smoke_v13R0; do
  echo "== $N"
  grep -i -E "unused|find_unused|Traceback|Error" $RUNS/$N/train.out | grep -v -i warn | head -5
  grep -i -E "validate_optimizer|optimizer param" $RUNS/$N/train.out | head -3
  python3 -c "
import json, os
p = '$RUNS/$N/warm_start.json'
w = json.load(open(p)) if os.path.exists(p) else {}
print('warm_start missing:', w.get('missing_keys') or w.get('missing'))
print('warm_start unexpected:', w.get('unexpected_keys') or w.get('unexpected'))" 2>&1 | cut -c1-600
  python3 - <<PY
import json
keys = ['step', 'l_diff', 'l_servo', 'l_servo_zero', 'l_servo_const', 'servo13_W_norm', 'servo_shift_rms', 'servo_gain',
        'servo_closed_frac', 'servo_closed_cmd_agree', 'servo_eps_rms', 'servo_phi_valid_frac']
rows = [json.loads(l) for l in open('$RUNS/$N/ksp11_train_log.rank0.jsonl') if l.strip()]
rows = [r for r in rows if 'l_diff' in r]
for r in rows[:: max(1, len(rows) // 8)] + rows[-1:]:
    print({k: (round(r[k], 5) if isinstance(r.get(k), float) else r.get(k)) for k in keys})
PY
done
echo "### $(date -u) V13_SMOKE_DONE"
