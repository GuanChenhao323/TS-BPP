#!/usr/bin/env bash
set -euo pipefail
ENTRY="${BASH_SOURCE[0]}"
while [[ -L "$ENTRY" ]]; do
  BASE="$(cd -P "$(dirname "$ENTRY")" && pwd)"
  ENTRY="$(readlink "$ENTRY")"
  [[ "$ENTRY" == /* ]] || ENTRY="$BASE/$ENTRY"
done
BASE="$(cd -P "$(dirname "$ENTRY")" && pwd)"
PYTHON="${TSBPP_PYTHON:-/mnt/data/gch/data_guanchenhao/envs/bpp-cu128/bin/python}"
exec "$PYTHON" "$BASE/tools/training/runner.py" "$@"
