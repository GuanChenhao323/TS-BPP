#!/bin/bash
# p1d_probe_launch.sh 0414|1012 : start one p1d_probeq.sh per smoke run on that machine (detached).
K=/data/guanchenhao/ts_bpp/k7; RUNS=/data/guanchenhao/ts_bpp/runs
# id | run suffix | stage | machine | gpu
T="V1|S2_fresh|S2|0414|0
V2|S2|S2|0414|1
V3|S2_veldrop|S2|0414|2
V4|S2_gapdrop|S2|0414|3
V5|S1_fresh|S1|0414|4
V6|S1|S1|0414|5
V7|S1_abspose|S1|0414|6
V8|S2|S2|0414|7
V9|S2_noaux|S2|1012|0
V10|S2_gapmin|S2|1012|1
V2b|S2|S2|1012|2
V1s1|S2_fresh|S2|1012|3
V6s1|S1|S1|1012|4"
while IFS='|' read -r id suf st m g; do
  [ "$m" = "$1" ] || continue
  R=$RUNS/k7_v74_${id}_${suf}_ep2
  [ -f $R/progress.rank0.json ] || { echo "$id: no run dir $R"; continue; }
  ( cd $K && setsid nohup bash $K/p1d_probeq.sh $g $id $R $st > $K/p1d/probe_$id.log 2>&1 < /dev/null & )
  echo "$id -> $1 GPU $g ($st) $R"
done <<< "$T"
