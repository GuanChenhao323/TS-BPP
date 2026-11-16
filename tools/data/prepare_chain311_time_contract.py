"""One immutable Chain TRAIN scope, source protocol audit and CPU preparation.

This is NOT a download plan or training launcher. The derived scope is exactly
the 311 Chain TRAIN entries of the authorized parent acquisition plan. Reuses
the existing reviewed source-stratum generator; never changes its source or
the old Combination sidecar/configuration. No GPU, RGB, TEST or action payload.
"""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_root), str(_root / "implementation")]

import argparse
from collections import Counter
from datetime import datetime,timezone
import hashlib
import json
import os
import resource
import subprocess
import time


def now():return datetime.now(timezone.utc).isoformat()


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path,record):
    with Path(path).open('x') as stream:json.dump(record,stream,indent=2,allow_nan=False);stream.write('\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('parent-plan','old-contract','canonical-root','reviewed-strata','sidecar-out','work-out','code-root','generator-root','bpp-root','prepare-out','combination-config','storage-allocation'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--parent-plan-sha256',required=True)
    parser.add_argument('--old-contract-sha256',required=True)
    args=parser.parse_args()
    if args.work_out.exists() or args.sidecar_out.exists() or args.prepare_out.exists():
        raise ValueError('All owned output directories must be new')
    if sha(args.parent_plan)!=args.parent_plan_sha256 or sha(args.old_contract)!=args.old_contract_sha256:
        raise ValueError('The existing authorized plan/Combination contract changed')
    protected={str(p):sha(p) for p in (args.parent_plan,args.old_contract,args.combination_config)}
    parent=json.loads(args.parent_plan.read_text());old_manifest=json.loads(args.old_contract.read_text())
    allocation=json.loads(args.storage_allocation.read_text())
    if allocation['plan_sha256']!=args.parent_plan_sha256 or allocation['storage_budget_bytes']['total']!=200_000_000_000:
        raise ValueError('Runtime category allocation does not bind to the approved parent plan')
    old_snapshot_path=args.old_contract.parent/old_manifest['source_snapshot_file']
    if sha(old_snapshot_path)!=old_manifest['source_snapshot_sha256']:raise ValueError('Old snapshot SHA mismatch')
    old_snapshot=json.loads(old_snapshot_path.read_text())
    old_chain={e['task_uid'] for e in old_snapshot['files'] if e['suite']=='chain'}
    chain=[e for e in parent['files'] if e['suite']=='chain' and e['split']=='train']
    uids=[e['task_uid'] for e in chain]
    if (len(chain)!=311 or len(set(uids))!=311 or len(old_chain)!=282 or not old_chain<=set(uids)
            or (parent['train_demos_per_task'],parent['validation_demos_per_task'])!=(20,5)):
        raise ValueError('Unexpected parent/previous Chain scope or role quotas')
    additions=set(uids)-old_chain
    if len(additions)!=29:raise ValueError('Expected exactly 29 newly published tasks')
    args.work_out.mkdir(parents=True,exist_ok=False)
    scope={'schema':'tsbpp-derived-training-scope-1','created_utc':now(),'not_a_download_plan':True,
        'parent_plan':str(args.parent_plan),'parent_plan_sha256':args.parent_plan_sha256,
        'selection_rule':"Every original parent item with suite='chain' and split='train', in original order",
        'suite':'chain','split':'train','task_count':311,'train_demos_per_task':20,'validation_demos_per_task':5,
        'planned_train_demos':6220,'planned_validation_demos':1555,
        'source_bytes_sum_for_this_scope':sum(e['source_bytes'] for e in chain),
        'parent_budget_reference':{'original_parent_storage_budget_bytes':parent['storage_budget_bytes'],
            'active_category_allocation_file':str(args.storage_allocation),'active_category_allocation_sha256':sha(args.storage_allocation),
            'active_storage_budget_bytes':allocation['storage_budget_bytes'],
            'scope':'Shared unchanged 200GB project cap with approved category reallocation, not a new reservation or 311-task storage estimate'},
        'files':chain}
    scope_path=args.work_out/'scope_plan.json';save(scope_path,scope)
    receipt={'schema':'tsbpp-chain311-preparation-1','started_utc':now(),'pid':os.getpid(),'command':sys.argv,
        'runner_sha256':sha(__file__),'scope_plan':str(scope_path),'scope_plan_sha256':sha(scope_path),
        'parent_exact_uid_set_match':set(uids)=={e['task_uid'] for e in parent['files'] if e['suite']=='chain' and e['split']=='train'},
        'previous_chain_tasks':len(old_chain),'added_chain_tasks':len(additions),'added_task_uids':sorted(additions),
        'added_source_directory_counts':dict(Counter(Path(e['path']).parent.name for e in chain if e['task_uid'] in additions)),
        'protected_before_sha256':protected,'gpu_used':False,'training_started':False,'test_arrays_read':False,
        'normalizer_or_semantic_labels_fit':False}
    start=time.monotonic()
    try:
        sys.path.insert(0,str(args.generator_root))
        import tools.data.promote_causal_time_sidecar as generator
        if Path(generator.__file__).resolve() != args.generator_root.resolve() / 'tools/data/promote_causal_time_sidecar.py':
            raise ValueError('Loaded generator differs from --generator-root; use its classified tools checkout')
        receipt['generator_sha256']=sha(generator.__file__)
        print(json.dumps({'phase':'source_audit','scope_tasks':311,'train':6220,'val':1555,'new_tasks':29,'utc':now()}),flush=True)
        manifest=generator.generate(scope_path,args.canonical_root,args.reviewed_strata,args.sidecar_out)
        summary=json.loads((args.sidecar_out/'audit_summary.json').read_text())
        if (manifest['task_count']!=311 or manifest['role_counts']!={'train':6220,'val':1555}
                or summary['rejected_tasks'] or summary['snapshot_rejected'] or summary['unpublished_train_tasks']):
            raise ValueError('Full Chain protocol incomplete/rejected; do not prepare formal training')
        from tsbpp.causal_replay import CausalReplayContract
        from types import SimpleNamespace
        manifest_path=args.sidecar_out/'manifest.json'
        contract=CausalReplayContract(manifest_path,expected_sha256=sha(manifest_path))
        snapshot=json.loads((args.sidecar_out/'snapshot.json').read_text())
        count=0;roles=Counter()
        for item in snapshot['files']:
            if item['suite']!='chain' or item['split']!='train':raise ValueError('Scope escaped Chain TRAIN files')
            for e in item['episodes']:
                contract.validate_episode(SimpleNamespace(path=item['path'],task_uid=item['task_uid'],demo_key=e['demo_key'],
                    episode_uid=e['episode_uid'],role=e['role'],length=e['length']))
                count+=1;roles[e['role']]+=1
            if count%1000==0:print(json.dumps({'phase':'loader_validation','validated_uids':count,'utc':now()}),flush=True)
        if count!=7775 or roles!={'train':6220,'val':1555}:raise ValueError('Loader role/UID count mismatch')
        validation={'status':'passed','completed_utc':now(),'validated_uids':count,'role_counts':roles,
            'manifest_sha256':sha(manifest_path),'loader_file':str(Path(sys.modules['tsbpp.causal_replay'].__file__)),
            'loader_sha256':sha(sys.modules['tsbpp.causal_replay'].__file__),
            'scope_plan_exact_parent_chain_train_set':set(uids)=={item['task_uid'] for item in snapshot['files']}}
        save(args.work_out/'validation.json',validation)
        command=[sys.executable,'-B',str(args.code_root/'tools/trainers/train_bpp_formal.py'),'--suite','chain',
            '--world-size','6','--bpp-root',str(args.bpp_root),'--plan',str(scope_path),'--sidecar',str(manifest_path),
            '--out',str(args.prepare_out)]
        env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',
            PYTHONPATH=':'.join(map(str,(args.code_root/'implementation',args.bpp_root,args.bpp_root/'deps/LIBERO',args.bpp_root/'deps/robomimic'))))
        print(json.dumps({'phase':'cpu_prepare_only','command':command,'utc':now()}),flush=True)
        result=subprocess.run(command,env=env,text=True,capture_output=True)
        receipt['preparation_command']=command;receipt['preparation_stdout']=result.stdout;receipt['preparation_stderr']=result.stderr
        if result.returncode:raise RuntimeError('CPU formal preparation failed; see preparation_stderr in receipt')
        prep=json.loads((args.prepare_out/'preparation.json').read_text())
        if (prep['status']!='prepared_not_started' or prep['formal_epochs']!=7 or prep['max_train_steps'] is not None
                or prep['world_size']!=6 or prep['task_count']!=311 or prep['train_demos']!=6220 or prep['val_demos']!=1555
                or (args.prepare_out/'launch.json').exists() or list(args.prepare_out.glob('progress.rank*.json'))):
            raise ValueError('Unexpected formal preparation or worker launch evidence')
        after={path:sha(path) for path in protected}
        if after!=protected:raise ValueError('A protected parent/Combination identity changed')
        receipt.update(status='prepared_not_started',sidecar_manifest=str(manifest_path),sidecar_manifest_sha256=sha(manifest_path),
            protected_after_sha256=after,protected_unchanged=True,preparation=prep,
            lowdim_exact_pairs=summary['exact_joint_pairs'],stratum_role_counts=summary['stratum_role_counts'],
            sidecar_bytes=sum(p.stat().st_size for p in args.sidecar_out.rglob('*') if p.is_file()))
    except Exception as exc:
        receipt.update(status='failed',error=type(exc).__name__+': '+str(exc));raise
    finally:
        receipt.update(finished_utc=now(),elapsed_seconds=time.monotonic()-start,
            peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
        save(args.work_out/'run.json',receipt)
    print(json.dumps({'status':receipt['status'],'manifest':receipt['sidecar_manifest'],
        'manifest_sha256':receipt['sidecar_manifest_sha256'],'prepared_run':str(args.prepare_out)}),flush=True)


if __name__=='__main__':main()
