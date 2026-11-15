#!/usr/bin/env bash
# Run manually on the intended developer node. Never on the old 0414 host.
set -euo pipefail
AC_CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
AC_PY="${ACTION_CROSS_PYTHON:-/mnt/data/gch/data_guanchenhao/envs/bpp-cu128/bin/python}"
AC_GPUS="${1:-0,1,2,3}"
AC_RUN="${2:-/mnt/data/gch/data_guanchenhao/ts_bpp/runs/action_cross_20261115/screen}"
if [[ "$(hostname)" == "di-20260414171222-n5wzl" ]]; then
  echo 'Refusing old 0414: run this command on the target developer node.' >&2
  exit 1
fi
if [[ ! -e "$AC_RUN" ]]; then
  "$AC_PY" "$AC_CODE/tools/experiments/action_cross_screen.py" prepare --out "$AC_RUN"
fi
"$AC_PY" "$AC_CODE/tools/experiments/action_cross_screen.py" launch --out "$AC_RUN" --gpus "$AC_GPUS"
"$AC_PY" "$AC_CODE/tools/experiments/evaluate_action_cross_screen.py" --run "$AC_RUN" --gpu "${AC_GPUS%%,*}"
