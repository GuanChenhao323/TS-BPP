#!/bin/bash
# Phase 1k: feasibility study (CPU, smoke then full) and, in parallel, server tests (GPU 0 visible only for tests that need it).
set -u
source /data/guanchenhao/ts_bpp/k7/env.sh
export KSP11_SPATIAL_WEIGHTS=/data/guanchenhao/ts_bpp/weights/vit_base_patch16_dinov3.lvd1689m/model.safetensors
export TMPDIR=/data/guanchenhao/ts_bpp/tmp
CODE=/home/guanchenhao/BPP_cvpr_k13; cd $CODE
export PYTHONPATH=$CODE/implementation:$CODE/tools:$BPP_ROOT:$BPP_ROOT/deps/LIBERO:$BPP_ROOT/deps/robomimic
L=/data/guanchenhao/ts_bpp/k7/k11/k13; mkdir -p $L
( echo "### $(date -u) feas smoke"
  $PY tools/ksp11/servo_feasibility.py --labels-root $AUD/k11_labels/chain_train --canonical-root /data/guanchenhao/ts_bpp/data/canonical --out $AUD/k13_servo_feas_smoke --max-demos 300 > $L/feas_smoke.log 2>&1; echo "smoke rc=$?"
  echo "### $(date -u) feas full"
  $PY tools/ksp11/servo_feasibility.py --labels-root $AUD/k11_labels/chain_train --canonical-root /data/guanchenhao/ts_bpp/data/canonical --out $AUD/k13_servo_feas --save-steps > $L/feas_full.log 2>&1; echo "full rc=$?"
  echo "### $(date -u) FEAS_DONE" ) > $L/feas.status 2>&1 &
( echo "### $(date -u) tests"
  CUDA_VISIBLE_DEVICES=0 $PY -m pytest -q implementation/ksp11/tests/test_servo_feasibility.py > $L/t_feas.log 2>&1; echo "t_feas rc=$? $(tail -1 $L/t_feas.log)"
  CUDA_VISIBLE_DEVICES=0 $PY -m pytest -q implementation/ksp11/tests/test_ksp11_server.py -k "v13 or servo or next or matcher or every_shipped or knockout or warm_start or optimizer" > $L/t_sel.log 2>&1; echo "t_sel rc=$? $(tail -1 $L/t_sel.log)"
  CUDA_VISIBLE_DEVICES=0 $PY -m pytest -q implementation/ksp11/tests/test_ksp11_server.py > $L/t_all.log 2>&1; echo "t_all rc=$? $(tail -1 $L/t_all.log)"
  CUDA_VISIBLE_DEVICES=0 $PY -m pytest -q implementation/ksp11/tests/test_figs.py > $L/t_figs.log 2>&1; echo "t_figs rc=$? $(tail -1 $L/t_figs.log)"
  echo "### $(date -u) TESTS_DONE" ) > $L/tests.status 2>&1 &
wait
