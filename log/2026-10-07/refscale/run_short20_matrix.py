import json,hashlib,subprocess,time
from pathlib import Path
root=Path('/home/guanchenhao/TS_BPP/review_sources/refscale_20261007')
out=Path('/data/guanchenhao/ts_bpp/audit/refscale_20261007')
run=Path('/data/guanchenhao/ts_bpp/runs/ts_bpp_W_CRPA_chain311_7epochs_seed0_20261006_perf12_6gpu')
for arm,path in [('B','zero_B_v2'),('D','zero_D')]:
    d=json.loads((out/path/'summary.json').read_text())
    if d['status']!='zero_update_probe_complete' or d['optimizer_updates']!=0:raise RuntimeError('Incomplete zero-update gate')
reg=json.loads((out/'related_native_cuda_final.exit.json').read_text())
if reg['exit_code']!=0:raise RuntimeError('Full module/CUDA regression gate failed')
plan=out/'short_source_plan.json'
digest=hashlib.sha256(plan.read_bytes()).hexdigest()
tool=root/'tools/run_refscale_short.py'
tool_sha=hashlib.sha256(tool.read_bytes()).hexdigest()
common=None
steps=[]
for arm in 'ABCD':
    if hashlib.sha256(tool.read_bytes()).hexdigest()!=tool_sha:raise RuntimeError('Diagnostic execution file changed during matrix')
    destination=out/f'short20_{arm}'
    args=['/data/guanchenhao/envs/bpp-cu128/bin/python','-u',str(tool),'--run',str(run),'--source-plan',str(plan),'--source-plan-sha256',digest,'--arm',arm,'--gpu','7','--updates','20','--out',str(destination)]
    if common:args+=['--common-initial-sha256',common]
    started=time.time()
    with (out/f'short20_{arm}.log').open('w') as stream:
        process=subprocess.run(args,cwd=root,stdout=stream,stderr=subprocess.STDOUT)
    receipt=dict(arm=arm,exit_code=process.returncode,started_at=started,finished_at=time.time(),args=args)
    (out/f'short20_{arm}.exit.json').write_text(json.dumps(receipt,indent=2)+'\n')
    steps.append(receipt)
    (out/'short20_progress.json').write_text(json.dumps(dict(tool_sha256=tool_sha,steps=steps),indent=2)+'\n')
    if process.returncode:raise RuntimeError('Bounded diagnostic failed: '+arm)
    summary=json.loads((destination/'summary.json').read_text())
    if summary['optimizer_updates']!=20 or summary['ema_updates']!=20:raise RuntimeError('Update/EMA count mismatch')
    actual=summary['common_initial_parameters_sha256']
    if common is not None and common!=actual:raise RuntimeError('Common initialization mismatch')
    common=actual
    print(json.dumps(dict(arm=arm,status='20_real_updates_completed',common_initial_sha256=common)),flush=True)
(out/'short20_matrix_summary.json').write_text(json.dumps(dict(status='four_arm_20_updates_complete',common_initial_parameters_sha256=common,tool_sha256=tool_sha,source_plan_sha256=digest,arms=list('ABCD'),updates_per_arm=20,physical_gpu=7,formal_training_started=False),indent=2)+'\n')
