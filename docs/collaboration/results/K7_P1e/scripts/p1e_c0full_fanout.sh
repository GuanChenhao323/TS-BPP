#!/bin/bash
# p1e_c0full_fanout.sh: after C0-full has finished, stop the serial C0-full probe queue and run every C0-full probe
# that has no output yet in parallel, one probe per free GPU (1012 GPUs 0-6). Same probe commands as p1e_probeq.sh.
source /data/guanchenhao/ts_bpp/k7/env.sh
K=/data/guanchenhao/ts_bpp/k7; O=$K/p1e; R=$RUNS/k7_v75_C0full; C=$R/checkpoints
CLIP=$K/p1b/clip_neighbours.json
st=$($PY -c "import json;print(json.load(open('$R/progress.rank0.json'))['status'])")
case "$st" in complete|completed) ;; *) echo "C0full status=$st -> nothing to do"; exit 1;; esac
pids=$(ps -eo pid,args | grep -E '[p]1e_c0full.sh|[p]1e_probeq.sh 6 ' | awk '{print $1}')
[ -n "$pids" ] && kill $pids && echo "stopped serial queue: $pids"
sleep 2
# a probe the serial queue was in the middle of is restarted (its python child is stopped too)
pp=$(ps -eo pid,args | grep '[k]7_probes.py' | grep -- '--run '$R | awk '{print $1}')
[ -n "$pp" ] && kill $pp && echo "stopped running probe: $pp"
JOBS=()
for N in 4 6 8 13; do
  tag=C0full_ep$N; ck=$C/ep$N.ckpt; [ $N = 13 ] && ck=$C/latest.ckpt
  [ -f $ck ] || continue
  [ -f $O/ckpt_$tag.sha256 ] || sha256sum $ck | cut -c1-64 > $O/ckpt_$tag.sha256
  PR=$($PY -c "print(round($N/13, 4))")
  [ -f $O/paq_$tag.json ] || JOBS+=("pa --kind ksp7 --run $R --ckpt $ck --clip $CLIP --progress $PR --window posterior --out $O/paq_$tag.json")
  [ -f $O/pap_$tag.json ] || JOBS+=("pa --kind ksp7 --run $R --ckpt $ck --clip $CLIP --progress $PR --window prior --out $O/pap_$tag.json")
  [ -f $O/pbp_$tag.json ] || JOBS+=("pb --mix-true --run $R --ckpt $ck --progress $PR --out $O/pbp_$tag.json")
  [ -f $O/pc_$tag.json ] || JOBS+=("pc --run $R --ckpt $ck --out $O/pc_$tag.json")
done
echo "${#JOBS[@]} probes to run"
GPUS=(0 1 2 3 4 5 6); i=0
for g in "${GPUS[@]}"; do
  ( j=$i; while [ $j -lt ${#JOBS[@]} ]; do
      echo "### GPU $g: ${JOBS[$j]%% --out*} -> ${JOBS[$j]##*--out } $(date -u)"
      CUDA_VISIBLE_DEVICES=$g $PY -B $CODE/tools/ksp7/checks/k7_probes.py ${JOBS[$j]} 2>&1 \
        | grep -v -i -e warning -e pygame -e macro | tail -3 | cut -c1-300
      j=$((j + ${#GPUS[@]}))
    done ) &
  i=$((i + 1))
done
wait
echo "### C0full queue done $(date -u)"
