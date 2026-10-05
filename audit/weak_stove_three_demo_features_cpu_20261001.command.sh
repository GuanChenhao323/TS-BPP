set -eu
ulimit -c 0
env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/data/guanchenhao/hf_cache TORCH_HOME=/data/guanchenhao/torch_cache XDG_CACHE_HOME=/data/guanchenhao/xdg_cache LIBERO_CONFIG_PATH=/data/guanchenhao/libero_config PYTHONPATH=/home/guanchenhao/TS_BPP/tools:/home/guanchenhao/TS_BPP/implementation:/home/guanchenhao/BPP:/home/guanchenhao/BPP/deps/LIBERO:/home/guanchenhao/BPP/deps/robomimic /data/guanchenhao/envs/bpp-cu128/bin/python -B -u - <<'CPU_WEAK_EXTRACTION'
from pathlib import Path
from datetime import datetime,timezone
import os,sys,json,time,resource,runpy,hashlib,importlib.metadata
import torch
args=['/home/guanchenhao/TS_BPP/tools/extract_weak_window_features.py', '--plan', '/data/guanchenhao/ts_bpp/audit/weak_stove_three_demo_pilot_20261001/selection.json', '--expected-plan-sha256', 'd48e70e61c50ce5393a0346298b194fb34999f146be659c6d62609dbd1f234c3', '--time-sidecar', '/data/guanchenhao/ts_bpp/audit/source_protocol_snapshot_20261001_v1/manifest.json', '--expected-time-sidecar-sha256', 'c6886e014c3be0492382089ac45d75aacff020835265cdf24d17381ff7ad12dd', '--out-dir', '/data/guanchenhao/ts_bpp/audit/weak_stove_three_demo_features_cpu_20261001', '--bpp-root', '/home/guanchenhao/BPP', '--window-radii', '4', '--stride', '2', '--batch-frames', '8', '--device', 'cpu']
receipt_path=Path('/data/guanchenhao/ts_bpp/audit/weak_stove_three_demo_features_cpu_20261001.run.json')
if receipt_path.exists():raise FileExistsError(receipt_path)
torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.manual_seed(0)
record={'started_utc':datetime.now(timezone.utc).isoformat(),'pid':os.getpid(),'argv':args,'environment':{k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'PYTHONDONTWRITEBYTECODE', 'HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'HF_HOME', 'TORCH_HOME', 'XDG_CACHE_HOME', 'LIBERO_CONFIG_PATH', 'PYTHONPATH']},'python':sys.version,'torch_threads':torch.get_num_threads(),'torch_interop_threads':torch.get_num_interop_threads(),'cuda_initialized_before':torch.cuda.is_initialized(),'software':{p:importlib.metadata.version(p) for p in ['torch','torchvision','timm','numpy','h5py','omegaconf','Pillow']},'status':'running'}
start=time.monotonic()
print(json.dumps({'phase':'cpu_extraction','pid':os.getpid(),'utc':record['started_utc']}),flush=True)
try:
 sys.argv=args
 runpy.run_path(args[0],run_name='__main__')
 manifest_path=Path('/data/guanchenhao/ts_bpp/audit/weak_stove_three_demo_features_cpu_20261001')/'manifest.json'
 manifest=json.loads(manifest_path.read_text())
 if manifest['encoder']['checkpoint_sha256']!='53b401837e5baa82115d3b6db60c6fff43cfd1a6412e48ed0193d54a69d2f993' or manifest['episodes']!=3:raise ValueError('Unexpected encoder identity or episode count')
 record.update(status='complete',manifest=str(manifest_path),manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),model_sha256=manifest['encoder']['checkpoint_sha256'])
except BaseException as exc:
 record.update(status='failed',error=type(exc).__name__+': '+str(exc));raise
finally:
 record.update(finished_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-start,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,cuda_initialized_after=torch.cuda.is_initialized())
 with receipt_path.open('x') as f:json.dump(record,f,indent=2)
print(json.dumps({'status':record['status'],'elapsed_seconds':record['elapsed_seconds'],'peak_rss_bytes':record['peak_rss_bytes'],'manifest_sha256':record['manifest_sha256']}),flush=True)

CPU_WEAK_EXTRACTION
