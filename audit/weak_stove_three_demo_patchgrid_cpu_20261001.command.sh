set -eu
ulimit -c 0
env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/data/guanchenhao/hf_cache TORCH_HOME=/data/guanchenhao/torch_cache XDG_CACHE_HOME=/data/guanchenhao/xdg_cache LIBERO_CONFIG_PATH=/data/guanchenhao/libero_config PYTHONPATH=/home/guanchenhao/TS_BPP/tools:/home/guanchenhao/TS_BPP/implementation:/home/guanchenhao/BPP:/home/guanchenhao/BPP/deps/LIBERO:/home/guanchenhao/BPP/deps/robomimic /data/guanchenhao/envs/bpp-cu128/bin/python -B -u - <<'CPU_WEAK_EXTRACTION'
from pathlib import Path
from datetime import datetime,timezone
import os,sys,json,time,resource,runpy,hashlib,importlib.metadata
import torch
args=['/home/guanchenhao/TS_BPP/tools/extract_weak_window_features.py', '--plan', '/data/guanchenhao/ts_bpp/audit/weak_stove_three_demo_pilot_20261001/selection.json', '--expected-plan-sha256', 'd48e70e61c50ce5393a0346298b194fb34999f146be659c6d62609dbd1f234c3', '--time-sidecar', '/data/guanchenhao/ts_bpp/audit/source_protocol_snapshot_20261001_v1/manifest.json', '--expected-time-sidecar-sha256', 'c6886e014c3be0492382089ac45d75aacff020835265cdf24d17381ff7ad12dd', '--out-dir', '/data/guanchenhao/ts_bpp/audit/weak_stove_three_demo_patchgrid_cpu_20261001', '--bpp-root', '/home/guanchenhao/BPP', '--window-radii', '4', '--stride', '2', '--batch-frames', '8', '--device', 'cpu']
args += ['--vision-descriptor', 'patch_grid', '--region-grid', '4', '4']
receipt_path=Path('/data/guanchenhao/ts_bpp/audit/weak_stove_three_demo_patchgrid_cpu_20261001.run.json')
if receipt_path.exists():raise FileExistsError(receipt_path)
torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.manual_seed(0)
record={'started_utc':datetime.now(timezone.utc).isoformat(),'pid':os.getpid(),'argv':args,'environment':{k:os.environ.get(k) for k in ['CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'PYTHONDONTWRITEBYTECODE', 'HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'HF_HOME', 'TORCH_HOME', 'XDG_CACHE_HOME', 'LIBERO_CONFIG_PATH', 'PYTHONPATH']},'python':sys.version,'torch_threads':torch.get_num_threads(),'torch_interop_threads':torch.get_num_interop_threads(),'cuda_initialized_before':torch.cuda.is_initialized(),'software':{p:importlib.metadata.version(p) for p in ['torch','torchvision','timm','numpy','h5py','omegaconf','Pillow']},'status':'running'}
record.update(engineering_only=True, labels_generated=False, extractor_sha256='1c00f371dbe96c79b1e8bf6b73f7cc984078b1e4086c7163a240692a512d6f4a')
if hashlib.sha256(Path(args[0]).read_bytes()).hexdigest()!=record['extractor_sha256']:raise ValueError('Extractor changed before launch')
start=time.monotonic()
print(json.dumps({'phase':'cpu_extraction','pid':os.getpid(),'utc':record['started_utc']}),flush=True)
try:
 sys.argv=args
 runpy.run_path(args[0],run_name='__main__')
 manifest_path=Path('/data/guanchenhao/ts_bpp/audit/weak_stove_three_demo_patchgrid_cpu_20261001')/'manifest.json'
 manifest=json.loads(manifest_path.read_text())
 if manifest['encoder']['checkpoint_sha256']!='53b401837e5baa82115d3b6db60c6fff43cfd1a6412e48ed0193d54a69d2f993' or manifest['episodes']!=3:raise ValueError('Unexpected encoder identity or episode count')

 from extract_weak_window_features import load_window_sequence, sha256_file, source_stat, digest
 import numpy as np
 out=manifest_path.parent
 checks=[];ids=set()
 for filename, expected_sha in manifest['sequence_metadata'].items():
  meta_path=out/filename
  if sha256_file(meta_path)!=expected_sha:raise ValueError('Metadata SHA mismatch')
  meta=json.loads(meta_path.read_text());seq=load_window_sequence(meta_path);ids.add(seq.feature_source_id)
  if meta['feature_source_id']!=digest(meta['feature_contract']):raise ValueError('Feature contract identity mismatch')
  if meta['raw_length'] not in [79,89,86] or seq.success_evidence is not None or seq.visibility.any():raise ValueError('Unexpected source or outcome evidence')
  if not all(np.isfinite(value).all() for value in seq.features.values()):raise ValueError('Nonfinite feature')
  visual={k:list(v.shape) for k,v in seq.features.items() if k.startswith('vision/')}
  if len(visual)!=2 or any(shape[1:]!=[3,12288] for shape in visual.values()):raise ValueError('Wrong spatial descriptor shape')
  desc=meta['feature_contract']['vision']['preprocessing']['patch_descriptor']
  if desc['region_grid']!=[4,4] or desc['patch_grid']!=[14,14] or desc['cls_included']:raise ValueError('Wrong patch protocol')
  if meta['source_stat']!=source_stat(meta['source_path']):raise ValueError('Source stat changed after extraction')
  old_path=Path('/data/guanchenhao/ts_bpp/audit/weak_stove_three_demo_features_cpu_20261001')/filename
  previous=json.loads(old_path.read_text())
  if previous['observation_array_receipts']!=meta['observation_array_receipts']:raise ValueError('Source arrays differ from old CLS run')
  checks.append({'metadata':filename,'metadata_sha256':expected_sha,'source_uid':seq.source_uid,'raw_length':meta['raw_length'],'feature_source_id':seq.feature_source_id,'window_count':len(seq.obs_intervals),'vision_shapes':visual,'all_features_finite':True,'success_evidence':None,'visibility_any':False,'observation_receipts_identical_to_cls':True,'source_stat_unchanged':True,'arrays_sha256':meta['arrays_sha256'],'arrays_bytes':(out/meta['arrays_path']).stat().st_size})
 if len(checks)!=3 or len(ids)!=1:raise ValueError('Need three same-protocol packages')
 if hashlib.sha256(Path(args[0]).read_bytes()).hexdigest()!=record['extractor_sha256']:raise ValueError('Extractor changed during run')
 verification={'status':'passed','engineering_only':True,'labels_generated':False,'source_array_hashes_verified':18,'sequences':checks,'feature_source_id':next(iter(ids)),'feature_payload_bytes':sum(p.stat().st_size for p in out.iterdir() if p.is_file())}
 with (out/'verification.json').open('x') as f:json.dump(verification,f,indent=2,allow_nan=False)
 record.update(verification_sha256=sha256_file(out/'verification.json'),feature_payload_bytes=verification['feature_payload_bytes'],feature_source_id=next(iter(ids)))
 record.update(status='complete',manifest=str(manifest_path),manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest(),model_sha256=manifest['encoder']['checkpoint_sha256'])
except BaseException as exc:
 record.update(status='failed',error=type(exc).__name__+': '+str(exc));raise
finally:
 record.update(finished_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.monotonic()-start,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,cuda_initialized_after=torch.cuda.is_initialized())
 with receipt_path.open('x') as f:json.dump(record,f,indent=2)
print(json.dumps({'status':record['status'],'elapsed_seconds':record['elapsed_seconds'],'peak_rss_bytes':record['peak_rss_bytes'],'manifest_sha256':record['manifest_sha256']}),flush=True)

CPU_WEAK_EXTRACTION
