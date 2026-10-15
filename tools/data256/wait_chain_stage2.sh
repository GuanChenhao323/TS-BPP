#!/bin/bash
# data256: wait for the Chain full-source download; re-run fetch_full_sources.py for failed files (up to 5 extra
# rounds; verified files are skipped); when every file is verified and no render worker runs, plan full_chain and
# start 6 workers per free GPU on this host. Log: k7/data256/wait_chain_stage2.log
K=/data/guanchenhao/ts_bpp/k7/data256; PY=/data/guanchenhao/envs/bpp-cu128/bin/python; T=/home/guanchenhao/BPP_cvpr_d256/tools/data256
O=/data/guanchenhao/ts_bpp/data/source_fulldata50/libero_gen_goal_chain_hdf5
LOG=$K/fetch_chain.log
for round in 0 1 2 3 4 5; do
  if [ $round -gt 0 ]; then
    LOG=$K/fetch_chain_retry$round.log
    echo "$(date -u) retry round $round"
    HF_ENDPOINT=https://hf-mirror.com $PY $T/fetch_full_sources.py --suite chain --out $O --workers 8 > $LOG 2>&1 < /dev/null
  fi
  until grep -q FETCH_DONE $LOG; do sleep 120; done
  grep FETCH_DONE $LOG
  grep FETCH_DONE $LOG | grep -q '"failed": 0' && break
done
grep FETCH_DONE $LOG | grep -q '"failed": 0' || { echo "STOP: download still has failures after retries"; exit 1; }
while ps -eo args | grep -q "[r]ender256.py worker"; do sleep 60; done
echo "$(date -u) planning full_chain"
cd /home/guanchenhao/BPP_cvpr_d256 && $PY $T/render256.py plan --stage full_chain || { echo "STOP: plan failed"; exit 1; }
bash $K/d256_launch.sh 6 full_chain
echo "$(date -u) chain stage 2 launched"
