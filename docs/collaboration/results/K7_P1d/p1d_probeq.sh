#!/bin/bash
# p1d_probeq.sh GPU ID RUN_DIR STAGE(S1|S2): one-shot queue. Waits until RUN stops (epoch 2), then runs the Phase 1d
# read-out probes on the same GPU: P-a' (primary), P-a (deployment), P-b' and, for S2-class runs, P-c'.
source /data/guanchenhao/ts_bpp/k7/env.sh
G=$1; ID=$2; R=$3; ST=$4
O=/data/guanchenhao/ts_bpp/k7/p1d; CLIP=/data/guanchenhao/ts_bpp/k7/p1b/clip_neighbours.json; CK=$R/checkpoints/latest.ckpt
status () { $PY -c "import json;print(json.load(open('$R/progress.rank0.json'))['status'])" 2>/dev/null; }
echo "### $ID wait $(date -u)"
while [ "$(status)" = training ]; do sleep 60; done
S=$(status); echo "### $ID status=$S $(date -u)"
case "$S" in stopped_after_epoch|completed) ;; *) echo "### $ID NOT STOPPED CLEANLY ($S) -> no probes"; exit 1;; esac
sleep 30   # let the trainer exit and free the GPU
[ -f "$CK" ] || { echo "### $ID missing $CK"; exit 1; }
sha256sum $CK | cut -c1-64 > $O/ckpt_$ID.sha256
run () { echo "### $ID $1 $(date -u)"; CUDA_VISIBLE_DEVICES=$G $PY -B $CODE/tools/ksp7/checks/k7_probes.py "$@" 2>&1 \
         | grep -v -i -e warning -e pygame -e macro | tail -6 | cut -c1-400; }
LS=""; [ "$ST" = S2 ] && LS=--live-scaffold
run pa --kind ksp7 --run $R --ckpt $CK --clip $CLIP --progress 0.154 $LS --out $O/pa1_$ID.json
run pa --kind ksp7 --run $R --ckpt $CK --clip $CLIP --out $O/pa_$ID.json
run pb --mix-true --run $R --ckpt $CK --progress 0.154 --out $O/pbp_$ID.json
[ "$ST" = S2 ] && run pc --run $R --ckpt $CK --out $O/pc_$ID.json
echo "### $ID done $(date -u)"
