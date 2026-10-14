#!/bin/bash
# p1e_probe_launch.sh: one p1e_probeq.sh per 0414 smoke (same GPU as its training; waits for the 2-epoch stop).
K=/data/guanchenhao/ts_bpp/k7; RUNS=/data/guanchenhao/ts_bpp/runs
T="C0|S2|0
C0s1|S2|1
CB|S2|2
CI|S2|3
CH|S2|4
Cvel|S2|5
Cveldrop|S2|6
Cnec|S2|7"
while IFS='|' read -r id st g; do
  R=$RUNS/k7_v75_${id}_ep2
  ( cd $K && setsid nohup bash $K/p1e_probeq.sh $g $id $R $st 0.154 $R/checkpoints/latest.ckpt 1 > $K/p1e/probe_$id.log 2>&1 < /dev/null & )
  echo "$id -> GPU $g ($st)"
done <<< "$T"
