#!/usr/bin/env bash
# Run manually on the intended developer node. Host-independent NAS paths.
set -euo pipefail
AC_CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
AC_PY="${ACTION_CROSS_PYTHON:-/mnt/data/gch/data_guanchenhao/envs/bpp-cu128/bin/python}"
AC_GPUS="${1:-4,5,6,7}"
AC_RUN="${2:-/mnt/data/gch/data_guanchenhao/ts_bpp/runs/action_cross_20261115/screen}"
if [[ ! -e "$AC_RUN" ]]; then
  "$AC_PY" "$AC_CODE/tools/experiments/action_cross_screen.py" prepare --out "$AC_RUN"
fi
"$AC_PY" "$AC_CODE/tools/experiments/action_cross_screen.py" launch --out "$AC_RUN" --gpus "$AC_GPUS"
"$AC_PY" "$AC_CODE/tools/experiments/evaluate_action_cross_screen.py" --run "$AC_RUN" --gpu "${AC_GPUS%%,*}"
