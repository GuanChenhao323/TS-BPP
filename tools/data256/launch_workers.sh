#!/bin/bash
# data256 stage launcher: N_PER_GPU workers on every free GPU of this host. usage: d256_launch.sh N_PER_GPU [STAGE]
source /data/guanchenhao/ts_bpp/k7/env.sh
C=/home/guanchenhao/BPP_cvpr_d256; K=/data/guanchenhao/ts_bpp/k7/data256; mkdir -p $K/logs
export PYTHONPATH=$C/implementation:$C/tools:$BPP_ROOT:$BPP_ROOT/deps/LIBERO:$BPP_ROOT/deps/robomimic MUJOCO_GL=egl OMP_NUM_THREADS=1
ST=${2:-r1}; H=$(hostname | cut -c1-12)
f=$(bash /data/guanchenhao/ts_bpp/k7/free_gpus.sh); echo "$H free=$f"
for g in ${f//,/ }; do for i in $(seq 1 $1); do
  (CUDA_VISIBLE_DEVICES=$g MUJOCO_EGL_DEVICE_ID=$g setsid nohup $PY $C/tools/data256/render256.py worker --stage $ST \
     --asset-marker /chiliocosm/assets/ > $K/logs/w_${H}_g${g}_$i.log 2>&1 < /dev/null &)
done; done
sleep 2; echo "workers: $(ps -eo args | grep -c '[r]ender256.py worker')"
