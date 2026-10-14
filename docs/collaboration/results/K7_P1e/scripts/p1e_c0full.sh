#!/bin/bash
# p1e_c0full.sh GPU: C0-full checkpoint copies after epochs 4, 6, 8 (+ the final) and their read-outs on GPU (one-shot).
# A copier keeps latest.ckpt as checkpoints/ep<N>.ckpt as soon as progress shows completed_epochs >= N (the trainer
# saves latest.ckpt at the end of epoch N before epoch N+1 starts writing progress), independent of the probe queue.
source /data/guanchenhao/ts_bpp/k7/env.sh
G=$1; R=$RUNS/k7_v75_C0full; C=$R/checkpoints; K=/data/guanchenhao/ts_bpp/k7
field () { $PY -c "import json;print(json.load(open('$R/progress.rank0.json')).get('$1'))" 2>/dev/null; }
copier () {
  for N in 4 6 8; do
    while :; do
      s=$(field status); e=$(field completed_epochs)
      [ "$s" = training ] && [ -n "$e" ] && [ "$e" -ge $N ] 2>/dev/null && break
      case "$s" in failed|complete|completed|stopped_after_epoch) echo "copier: status=$s before epoch $N"; return 1;; esac
      sleep 60
    done
    [ "$(field completed_epochs)" -eq $N ] || echo "copier: WARNING completed_epochs=$(field completed_epochs) > $N (copy is later)"
    cp $C/latest.ckpt $C/ep$N.ckpt.part && mv $C/ep$N.ckpt.part $C/ep$N.ckpt
    echo "copier: ep$N.ckpt $(date -u) completed_epochs=$(field completed_epochs)"
  done
  while s=$(field status); case "$s" in failed|complete|completed|stopped_after_epoch) false;; *) true;; esac; do sleep 60; done
  echo "copier: final status=$(field status) $(date -u)"; touch $C/FINAL_READY
}
copier > $K/p1e/c0full_copier.log 2>&1 &
CPID=$!
for N in 4 6 8 13; do
  if [ $N = 13 ]; then f=$C/FINAL_READY; ck=$C/latest.ckpt; else f=$C/ep$N.ckpt; ck=$f; fi
  while [ ! -f $f ]; do kill -0 $CPID 2>/dev/null || [ -f $f ] || { echo "copier ended without $f"; break 2; }; sleep 60; done
  [ $N = 13 ] && { st=$(field status); case "$st" in complete|completed) true;; *) false;; esac || { echo "final status $st -> no final probes"; break; }; }
  PR=$($PY -c "print(round($N/13, 4))")
  bash $K/p1e_probeq.sh $G C0full_ep$N $R S2 $PR $ck 0
done
wait
echo "### C0full queue done $(date -u)"
