#!/bin/bash
# Pack-and-ship worker. Usage: packship.sh PORT   (22023 = 0414, 22024 = 1012; run one worker per port)
# Takes jobs from pack/jobs.tsv in order (atomic claim by mkdir), streams  tar | zstd  over the tunnel into
# /mnt/data/gch/pack/<job>.tar.zst on the NAS, then starts a detached unpack on that Volcano machine
# (zstd -dc | tar -x into the job's destination; the archive is deleted and <job>.done written on success).
M=/data/guanchenhao/ts_bpp/migrate/pack
PORT=$1
SSH="ssh -i $HOME/.ssh/id_a100_volc -p $PORT -o BatchMode=yes -o ServerAliveInterval=30 root@localhost"
REMOTE=/mnt/data/gch/pack
ZSTD=/mnt/data/gch/bin/zstd
log () { echo "[$(date -u +%F' '%T)] port $PORT $*"; }
$SSH "mkdir -p $REMOTE"
while IFS=$'\t' read -r job src dst list bytes; do
  mkdir "$M/claims/$job" 2>/dev/null || continue           # another worker has it
  log "start $job ($(awk -v b=$bytes 'BEGIN{printf "%.2f GB", b/1e9}'))"
  t0=$(date +%s)
  if tar -C "$src" --no-recursion -cf - -T "$list" 2>>"$M/$job.tar.err" | zstd -T16 -3 -q -c \
       | $SSH "cat > $REMOTE/$job.tar.zst.part && mv $REMOTE/$job.tar.zst.part $REMOTE/$job.tar.zst"; then
    t1=$(date +%s); sz=$($SSH "stat -c %s $REMOTE/$job.tar.zst")
    log "shipped $job: $(awk -v s=$sz 'BEGIN{printf "%.2f", s/1e9}') GB compressed in $((t1-t0)) s ($(awk -v s=$sz -v t=$((t1-t0+1)) 'BEGIN{printf "%.1f", s/t/1e6}') MB/s on the wire)"
    # only the unpack is detached (setsid, all fds redirected): the ssh session returns at once
    $SSH "mkdir -p $dst; cd $REMOTE; setsid nohup sh -c '$ZSTD -dc $job.tar.zst | tar -C $dst -xf - 2> $job.untar.err && rm -f $job.tar.zst && date -u > $job.done || echo FAILED > $job.failed' > /dev/null 2>&1 < /dev/null &"
  else
    log "FAILED $job"; rmdir "$M/claims/$job"
  fi
done < "$M/jobs.tsv"
log "no more jobs"
