#!/bin/bash
# p1e_probeq.sh GPU ID RUN_DIR STAGE(S1|S2) PROGRESS CKPT [WAIT=1]: one-shot queue for the Phase 1e read-outs
# (decision §4.3): P-a'' posterior window (PRIMARY), P-a'' prior window (leak = L_p/L_q - 1 from the two npz),
# P-b' and, for S2-class runs, P-c'. With WAIT=1 it first waits until RUN stops (2-epoch smokes).
source /data/guanchenhao/ts_bpp/k7/env.sh
G=$1; ID=$2; R=$3; ST=$4; PR=$5; CK=$6; WAIT=${7:-1}
O=/data/guanchenhao/ts_bpp/k7/p1e; CLIP=/data/guanchenhao/ts_bpp/k7/p1b/clip_neighbours.json
status () { $PY -c "import json;print(json.load(open('$R/progress.rank0.json'))['status'])" 2>/dev/null; }
if [ "$WAIT" = 1 ]; then
  echo "### $ID wait $(date -u)"
  # wait through initializing / training (any non-terminal status, or no progress file yet)
  while S=$(status); case "$S" in stopped_after_epoch|complete|completed|failed) false;; *) true;; esac; do sleep 60; done
  S=$(status); echo "### $ID status=$S $(date -u)"
  case "$S" in stopped_after_epoch|complete|completed) ;; *) echo "### $ID NOT STOPPED CLEANLY ($S) -> no probes"; exit 1;; esac
  sleep 30
fi
[ -f "$CK" ] || { echo "### $ID missing $CK"; exit 1; }
sha256sum $CK | cut -c1-64 > $O/ckpt_$ID.sha256
run () { echo "### $ID $1 $(date -u)"; CUDA_VISIBLE_DEVICES=$G $PY -B $CODE/tools/ksp7/checks/k7_probes.py "$@" 2>&1 \
         | grep -v -i -e warning -e pygame -e macro | tail -6 | cut -c1-400; }
run pa --kind ksp7 --run $R --ckpt $CK --clip $CLIP --progress $PR --window posterior --out $O/paq_$ID.json
run pa --kind ksp7 --run $R --ckpt $CK --clip $CLIP --progress $PR --window prior --out $O/pap_$ID.json
run pb --mix-true --run $R --ckpt $CK --progress $PR --out $O/pbp_$ID.json
[ "$ST" = S2 ] && run pc --run $R --ckpt $CK --out $O/pc_$ID.json
echo "### $ID done $(date -u)"
