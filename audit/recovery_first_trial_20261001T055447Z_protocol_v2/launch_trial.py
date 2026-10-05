"""One fixed recovery trial with fresh GPU/budget guards; no retry selection."""
import datetime,hashlib,json,os,pathlib,resource,subprocess,sys,time
sys.path.insert(0,'/home/guanchenhao/TS_BPP/tools')
from run_libero_alignment_suite import gpu_check

def now(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def digest(p): return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def sizes(p): return sum(q.stat().st_size for q in pathlib.Path(p).rglob('*') if q.is_file()) if pathlib.Path(p).exists() else 0
plan_path=pathlib.Path(sys.argv[1]);plan=json.loads(plan_path.read_text());audit=pathlib.Path(plan['audit_root']);audit.mkdir(parents=True,exist_ok=False)
(audit/'fixed_plan.json').write_bytes(plan_path.read_bytes())
base=pathlib.Path('/data/guanchenhao/ts_bpp')
raw=subprocess.check_output(['du','-sb',*[str(p) for p in base.iterdir() if p.is_dir()]],text=True)
byte_counts={pathlib.Path(line.split('\t')[1]).name:int(line.split('\t')[0]) for line in raw.strip().splitlines()}
data=byte_counts.get('data',0);temporary=sum(byte_counts.get(p,0) for p in ('staging','tmp'));other=sum(byte_counts.values())-data-temporary
assert data+plan['budget_new_bytes']<=165_000_000_000,(data,'data budget')
assert temporary<=5_000_000_000,(temporary,'temporary budget')
assert other+plan['budget_new_bytes']<=30_000_000_000,(other,'model/log/audit budget')
assert sum(byte_counts.values())+plan['budget_new_bytes']<=200_000_000_000
assert digest('/home/guanchenhao/TS_BPP/tools/collect_libero_recovery.py')==plan['collector_sha256']
assert digest(plan['task']['bddl_path'])==plan['local_bddl_sha256']
assert digest(plan['task']['manifest_path'])==plan['task']['manifest_sha256']
config=pathlib.Path(plan['environment']['LIBERO_CONFIG_PATH'])/'config.yaml'
assert config.is_file()
state=gpu_check(plan['physical_gpu'])
report={'started_utc':now(),'pid':os.getpid(),'plan_sha256':digest(plan_path),'gpu_before':state,'budget_before':byte_counts,'private_config_sha256':digest(config),'command':plan['command'],'environment':plan['environment'],'runs':[]}
(audit/'preflight.json').write_text(json.dumps(report,indent=2))
env=dict(os.environ,**plan['environment'],PYTHONUNBUFFERED='1',PYTHONFAULTHANDLER='1',TMPDIR='/data/guanchenhao/ts_bpp/tmp')
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
started=time.monotonic()
with (audit/'trial_003.stdout.log').open('x') as log, (audit/'gpu_monitor.jsonl').open('x') as monitor:
 process=subprocess.Popen(plan['command'],env=env,stdout=log,stderr=subprocess.STDOUT,cwd='/home/guanchenhao/TS_BPP',start_new_session=True)
 report['collector_pid']=process.pid
 while process.poll() is None:
  used=sizes(plan['data_root'])+sizes(audit)
  gpu=subprocess.check_output(['nvidia-smi','-i',str(plan['physical_gpu']),'--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip()
  monitor.write(json.dumps({'utc':now(),'gpu':gpu,'new_bytes':used})+'\n');monitor.flush()
  if used>900_000_000 or time.monotonic()-started>1800:
   report['forced_stop_reason']='new bytes > 900MB' if used>900_000_000 else 'runtime > 1800s'
   process.terminate()
   try: process.wait(timeout=20)
   except subprocess.TimeoutExpired: process.kill();process.wait()
   break
  time.sleep(2)
 report['exit_code']=process.wait()
report['elapsed_seconds']=time.monotonic()-started
report['finished_utc']=now();report['new_bytes']=sizes(plan['data_root'])+sizes(audit)
try: report['gpu_after']=gpu_check(plan['physical_gpu'])
except Exception as exc: report['gpu_after_error']=str(exc)
report['collector_manifest']=str(audit/'trial_003/manifest.json')
if pathlib.Path(report['collector_manifest']).exists(): report['result']=json.loads(pathlib.Path(report['collector_manifest']).read_text()).get('result')
(audit/'launch_result.json').write_text(json.dumps(report,indent=2))
print(json.dumps({'exit_code':report['exit_code'],'result':report.get('result'),'new_bytes':report['new_bytes'],'report':str(audit/'launch_result.json')}),flush=True)
