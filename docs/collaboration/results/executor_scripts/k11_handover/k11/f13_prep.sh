#!/bin/bash
# Fable eefd16f Phase 1k step 4: PREPARE Screen F13 (no launch here) on canonical_aug100_35, w3, aug query / prompt frac 0.5 / 0.5,
# 2 ep of the 7-ep schedule, ws4, seed 0, v92c Chain Stage 0 init, code BPP_cvpr_k13 (3c6acd7 + the eval_run servo knockout choice):
#   k13F_v13 = ksp11_chain_aux_v13 (labels chain_train + chain_aug100_35, corr camera)
#   k13F_l2  = ksp11_L2_regression (the L2 twin)
# Launch later with k13train.sh RUN ksp11 GPUS PORT (4 + 4).
set -u
source /data/guanchenhao/ts_bpp/k7/env.sh
export CODE=/home/guanchenhao/BPP_cvpr_k13
export PYTHONPATH=$CODE/implementation:$CODE/tools:$BPP_ROOT
export TMPDIR=/data/guanchenhao/ts_bpp/tmp
export KSP11_SPATIAL_WEIGHTS=/data/guanchenhao/ts_bpp/weights/vit_base_patch16_dinov3.lvd1689m/model.safetensors
D=/data/guanchenhao/ts_bpp/data
COMMON="--suite chain --bpp-root $BPP_ROOT --plan /data/guanchenhao/ts_bpp/audit/chain311_preparation_20261001/scope_plan.json \
 --sidecar /data/guanchenhao/ts_bpp/audit/source_protocol_chain311_20261001_v1/manifest.json --data-root $D/canonical_256 \
 --world-size 4 --init-checkpoint $RUNS/k9_s0v92c_chain/checkpoints/latest.ckpt --stop-after-epoch 2 \
 --aug-root $D/canonical_aug100_35 --aug-256-root $D/canonical_256_aug100_35 --aug-query-frac 0.5 --aug-prompt-frac 0.5 --aug-task-weight 3"
cd $CODE
prep () { # NAME CONFIG EXTRA...
  local N=$1 C=$2; shift 2
  rm -rf $RUNS/$N $RUNS/$N.prepare.log $CODE/run_sources/$N
  $PY tools/ksp11/train_ksp11.py --config $C --out $RUNS/$N $COMMON "$@" > $RUNS/$N.prepare.log 2>&1 && echo "prepared $N" || { echo "STOP prepare $N"; tail -15 $RUNS/$N.prepare.log; exit 1; }
  python3 -c "
import json; p=json.load(open('$RUNS/$N/preparation.json')); a=p.get('aug') or {}; e=p.get('encoder') or {}
print('$N', p.get('variant'), 'epochs', p.get('epochs'), 'ws', p.get('world_size'), 'seed', p.get('seed'), 'aug', {k: a.get(k) for k in ('aug_task_weight','aug_query_frac','aug_prompt_frac')}, 'n_aug', a.get('n_aug_episodes'))
print('  enc', {k: e.get(k) for k in ('kf_select','servo_version','servo_apply','matcher','z_source','readout_offset','gate_mode','explicit_readout','servo_grip_thr')})"
}
echo "### $(date -u) prepare Screen F13"
prep k13F_v13 ksp11_chain_aux_v13 --labels-root $AUD/k11_labels/chain_train --aug-labels-root $AUD/k11_labels/chain_aug100_35 \
  --corr-camera $AUD/k11_labels/cam_agentview_chain.npz
prep k13F_l2 ksp11_L2_regression
sed -e 's#^export CODE=.*#export CODE=/home/guanchenhao/BPP_cvpr_k13#' -e 's#^\# Screen E launcher.*#\# Screen F13 launcher (k13 code): launch a PREPARED run dir.#' \
  /data/guanchenhao/ts_bpp/k7/k11/k12train.sh > /data/guanchenhao/ts_bpp/k7/k11/k13train.sh
grep -n "^export CODE" /data/guanchenhao/ts_bpp/k7/k11/k13train.sh
du -s --block-size=1G $RUNS
echo "### $(date -u) SCREEN_F13_PREPARED"
