"""KSP11 adapter: build locked configs and call existing native training code."""
from __future__ import annotations
import argparse
import copy
import json
import os
from pathlib import Path
import shutil
import sys
import uuid

from config import ROOT, digest, load, require, dump_yaml
from cache import Cache, exclusive, read, sha, write, stamp
sys.path.insert(0, str(ROOT/'tools/experiments'))
import check_experiment_lock as checker
import action_cross_screen as legacy
from nas_paths import normalize


def registration(protocol):
    path = ROOT/protocol['registration']; r = read(path)
    require(r['criterion_confirmed'], 'Screening criterion is not approved')
    for name, expected in r['source_sha256'].items():
        require(sha(ROOT/name) == expected, 'Unregistered implementation change: ' + name)
    return r


def all_sources(root=ROOT):
    rows = legacy.source_files(root)
    for path in sorted((root/'tools/training').glob('*.py')):
        rows[str(path.relative_to(root))] = sha(path)
    return rows


def training_sources(rows):
    # Controller/test/logging changes do not change the learned model or samples.
    return {p:h for p,h in rows.items() if p.startswith('implementation/') or
            (p.startswith('tools/') and not p.startswith(('tools/experiments/','tools/training/'))) or
            p in ('tools/experiments/nas_runtime.py','tools/experiments/nas_paths.py')}


def semantic_key(cfg, world, environment_pin, data_id):
    x = normalize(copy.deepcopy(cfg))
    for keys in (('exp_name',),('logging','name'),('multi_run','run_dir'),('multi_run','wandb_name_base'),
                 ('task','dataset','cache_dir'),('training_state','storage_budget')):
        checker.remove(x, keys)
    x['training_state']['from_state'] = None
    files = x['training_state']['protocol']['implementation_files']
    x['training_state']['protocol']['implementation_files'] = training_sources(files)
    return digest(dict(schema='input-equivalence-2', config=x, world_size=world,
                       environment=environment_pin, dataset_content=data_id))


def snapshot(cache):
    files = all_sources(); extras = {str(p.relative_to(ROOT)):sha(p) for p in sorted((ROOT/'configs').rglob('*.yaml'))}
    extras['train.sh']=sha(ROOT/'train.sh')
    extras['registration']=sha(ROOT/'docs/design/action_cross_registration_20261115.json')
    extras['launcher_registration']=sha(ROOT/'docs/design/unified_launcher_registration_20261116.json')
    key = digest(dict(files=files,extras=extras)); final = cache.root/'code'/key
    with exclusive(cache.root/'code'/(key+'.lock'), blocking=True):
        if not (final/'snapshot.json').exists():
            temp = final.with_name(key+'.'+uuid.uuid4().hex+'.tmp'); temp.mkdir(parents=True)
            ignore = shutil.ignore_patterns('tests','__pycache__','*.pyc','._*')
            for package in legacy.PACKAGES:
                shutil.copytree(ROOT/'implementation'/package, temp/'implementation'/package, ignore=ignore)
            for package in (*legacy.TOOL_PACKAGES, 'training'):
                shutil.copytree(ROOT/'tools'/package, temp/'tools'/package, ignore=ignore)
            for name in legacy.TOOL_FILES: shutil.copy2(ROOT/'tools'/name, temp/'tools'/name)
            shutil.copytree(ROOT/'configs', temp/'configs', ignore=ignore)
            (temp/'docs/design').mkdir(parents=True)
            shutil.copy2(ROOT/'docs/design/action_cross_registration_20261115.json', temp/'docs/design')
            shutil.copy2(ROOT/'docs/design/unified_launcher_registration_20261116.json', temp/'docs/design')
            shutil.copy2(ROOT/'train.sh', temp/'train.sh')
            require(all_sources(temp) == files, 'Code changed during snapshot')
            write(temp/'snapshot.json', dict(source_files=files, id=key))
            os.rename(temp, final)
    require(read(final/'snapshot.json')['source_files'] == files, 'Snapshot manifest changed')
    for name, expected in files.items(): cache.verify_file(final/name, expected)
    return final, files


def compose(exp, protocol, dataset, run, files):
    r = registration(protocol)
    base_path = Path(protocol['reference_run'])/'resolved_config.yaml'
    require(sha(base_path) == r['reference_config_sha256'], 'Reference configuration changed')
    require(sha(dataset['config']) == dataset['config_sha256'], 'Dataset configuration changed')
    baseline = load(base_path); cfg = normalize(copy.deepcopy(baseline))
    data_cfg = normalize(load(dataset['config']))
    cfg['task']['dataset'] = data_cfg['task']['dataset']; cfg['ksp9_data'] = data_cfg['ksp9_data']
    recipe_path = ROOT/'implementation/ksp11/configs'/f"{exp['model']['preset']}.yaml"
    require(sha(recipe_path) == protocol['models'][exp['model']['preset']], 'Unregistered model recipe')
    recipe = load(recipe_path)
    cfg['model']['obs_encoder']['ksp11'] = dict(recipe['encoder'], spatial_weights=protocol['spatial_weights'], corr_camera=protocol['camera'])
    cfg['model']['ksp11_train'] = dict(recipe['train'], log_every=10)
    data = cfg['task']['dataset']; tr = exp['training']
    for field in ('aug_query_frac','aug_prompt_frac','aug_task_weight'): data[field] = float(exp['data'][field])
    data['aug_epoch_rows'] = exp['data']['epoch_rows']
    data['normalizer_reference_path'] = dataset['normalizer']['path']
    data['normalizer_reference_sha256'] = dataset['normalizer']['sha256']
    data['cache_dir'] = str(run/'forbidden_replay_cache')
    cfg['training'].update(seed=tr['seed'], num_epochs=tr['epochs'], gradient_accumulate_every=tr['gradient_accumulation'], mixed_precision=tr['precision'])
    cfg['dataloader']['batch_size'] = tr['batch_per_gpu']; cfg['optimizer']['lr'] = tr['base_lr']
    cfg['training_state']['stop_after_epoch'] = tr['stop_after_epoch']
    cfg['training_state']['from_state'] = None
    cfg['training_state']['storage_budget']['root'] = str(run)
    cfg['training_state']['protocol'].update(implementation_files=files, ksp_variant=recipe['name'],
        spatial_weights_sha256=r['spatial_weights_sha256'], corr_camera_sha256=r['corr_camera_sha256'],
        normalizer_reference_sha256=dataset['normalizer']['sha256'])
    cfg['exp_name'] = cfg['logging']['name'] = run.name
    return baseline, cfg, r


def deltas(left, right, path=()):
    if isinstance(left,dict) and isinstance(right,dict) and left.keys()==right.keys():
        return [d for k in left for d in deltas(left[k],right[k],(*path,k))]
    return [] if left == right else [dict(path=list(path), value=right)]


def prepare(exp, protocol, dataset, run, cache):
    source, files = snapshot(cache)
    baseline, cfg, r = compose(exp, protocol, dataset, run, files)
    ref = Path(protocol['reference_run']); ref_prep = normalize(read(ref/'preparation.json'))
    import yaml
    (run/'resolved_config.yaml').write_text(dump_yaml(cfg))
    shutil.copy2(ref/'selection.json', run/'selection.json')
    (run/'libero_config').mkdir(exist_ok=True)
    for file in (ref/'libero_config').glob('*.yaml'):
        (run/'libero_config'/file.name).write_text(dump_yaml(normalize(load(file))))
    prep = dict(status='prepared_not_started', variant=exp['model']['preset'], suite=ref_prep['suite'], family='ksp11',
                world_size=len(exp['runtime']['gpus']), epochs=exp['training']['epochs'], lr=exp['training']['base_lr'],
                seed=exp['training']['seed'], task_count=len(cfg['task']['dataset']['task_uids']),
                bpp_root=protocol['bpp_root'], init_checkpoint=cfg['ksp9_init']['checkpoint'], source_root=str(source),
                reference=str(ref), reference_source=ref_prep['source_root'], reference_eval=protocol['reference_evaluation'],
                config_sha256=sha(run/'resolved_config.yaml'), aug=ref_prep.get('aug'), labels=None,
                thresholds={k:v['min_successes'] for k,v in protocol['screen']['conditions'].items()})
    write(run/'registration.json', r)
    prep['registration_path']=str(run/'registration.json')
    prep['registration_sha256']=sha(run/'registration.json')
    write(run/'preparation.json', prep)
    external = [dict(name='stage0',path=prep['init_checkpoint'],sha256=baseline['training_state']['protocol']['init_checkpoint_sha256']),
        dict(name='DINO',path=protocol['spatial_weights'],sha256=r['spatial_weights_sha256']),
        dict(name='camera',path=protocol['camera'],sha256=r['corr_camera_sha256']),
        dict(name='reference_epoch2',path=str(ref/'checkpoints/epoch_0002_ema.ckpt'),sha256=r['reference_checkpoint_sha256']),
        dict(name='native_workspace',path=str(Path(protocol['bpp_root'])/'behavior_prompting/train_network/workspace/train_policy_workspace.py'),sha256=baseline['training_state']['protocol']['native_workspace_sha256'])]
    external += [dict(name='reference_source:'+p,path=str(Path(prep['reference_source'])/p),sha256=h)
                 for p,h in baseline['training_state']['protocol']['implementation_files'].items()]
    artifacts = {str(ref/'resolved_config.yaml'):r['reference_config_sha256'],str(ref/'preparation.json'):sha(ref/'preparation.json')}
    for cond, expected in r['reference_eval_sha256'].items():
        artifacts[str(Path(protocol['reference_evaluation'])/cond/'run.json')] = expected
    base_for_diff = copy.deepcopy(baseline)
    base_for_diff['training_state']['protocol']['implementation_files'] = files
    lock = dict(reference_config=str(ref/'resolved_config.yaml'),reference_artifacts_sha256=artifacts,
        preparation_fields={k:prep[k] for k in ('variant','suite','family','world_size','epochs','lr','seed','task_count','bpp_root','init_checkpoint')},
        allowed_run_metadata_paths=[['exp_name'],['logging','name'],['task','dataset','cache_dir']], external_assets=external,
        normalizer={'sha256':dataset['normalizer']['sha256']}, training_selection_file_sha256=sha(run/'selection.json'),
        environment_pin=r['environment_pin'], approved_variants={'experiment':dict(config_overrides=deltas(base_for_diff,cfg),
            source_sha256_overrides=files,eval_overrides=[])})
    write(run/'experiment_lock.json',lock)
    write(run/'prepared.json',{name:sha(run/name) for name in ('resolved_config.yaml','preparation.json','experiment_lock.json','registration.json')})
    return cfg, prep


def verify_baselines(prep, registration, cache):
    for condition, expected in registration['reference_outcomes_sha256'].items():
        directory=Path(prep['reference_eval'])/condition
        files=sorted((directory/'trials').glob('*/*.json'))
        require(len(files)==registration['evaluation_pairing']['count'],'Reference trial count changed')
        current=[dict(path=str(p),stamp=stamp(p)) for p in files]
        key=digest([str(directory),expected])
        saved=cache.get('baselines',key)
        if not saved or saved['files']!=current:
            require(legacy.reference_outcome_sha256(directory)==expected,'Reference outcome records changed')
            require(current==[dict(path=str(p),stamp=stamp(p)) for p in files],'Reference records changed during verification')
            cache.put('baselines',key,dict(files=current,sha256=expected))


def verify_lock(run, cache):
    for name,expected_sha in read(run/'prepared.json').items():
        require(sha(run/name)==expected_sha,'Prepared artifact changed: '+name)
    lock = read(run/'experiment_lock.json'); prep = read(run/'preparation.json'); cfg = load(run/'resolved_config.yaml')
    require(sha(prep['registration_path'])==prep['registration_sha256'],'Frozen registration changed')
    expected = {str(Path(p).resolve()):h for p,h in lock['reference_artifacts_sha256'].items()}
    expected.update({str(Path(a['path']).resolve()):a['sha256'] for a in lock['external_assets']})
    expected[str(Path(cfg['task']['dataset']['normalizer_reference_path']).resolve())] = lock['normalizer']['sha256']
    expected.update({str((Path(prep['source_root'])/p).resolve()):h for p,h in cfg['training_state']['protocol']['implementation_files'].items()})
    original = checker.sha
    original_load = checker.load
    checker.load = load
    def cached_sha(path):
        key = str(Path(path).resolve())
        return cache.verify_file(key, expected[key]) if key in expected else original(path)
    checker.sha = cached_sha
    try:
        args = argparse.Namespace(lock=run/'experiment_lock.json',variant='experiment',config=run/'resolved_config.yaml',
            preparation=run/'preparation.json',source_root=Path(prep['source_root']),verify_assets=True,
            normalizer=Path(cfg['task']['dataset']['normalizer_reference_path']),selection=run/'selection.json',
            check_environment=True,eval_run=None,eval_trials=None)
        errors, checked = checker.check(args)
    finally:
        checker.sha = original
        checker.load = original_load
    write(run/'lock_check.json',dict(ok=not errors,checked=checked,errors=errors,cache_hits=cache.hits,files_hashed=cache.hashes))
    require(not errors,'\n'.join(errors))
    verify_baselines(prep,read(prep['registration_path']),cache)
    return cfg, prep


def environment(source, prep, run, reference=False):
    env = legacy.environment(source,prep,run,reference=reference)
    env['TSBPP_AUG_SAMPLING_LOG'] = str(run/'aug_sampling')
    env['CUDA_VISIBLE_DEVICES'] = ''
    return env


def distributed_command(python, world, source, script, *args):
    return [python,'-m','torch.distributed.run','--standalone','--local-addr=127.0.0.1',f'--nproc_per_node={world}','--',
            str(source/'tools/experiments/nas_runtime.py'),str(script),*map(str,args)]


def import_inputs(old_run, dataset_record, cache, protocol):
    old_run = Path(old_run); receipt = read(old_run/'input_equivalence.json'); cfg = load(old_run/'resolved_config.yaml')
    prep = read(old_run/'preparation.json'); lock = read(old_run/'experiment_lock.json')
    require(receipt['status']=='passed' and receipt['config_sha256']==sha(old_run/'resolved_config.yaml'), 'Input receipt is not bound to current source config')
    require(receipt['shared_initial_tensors']>0 and receipt['initial_action_head_equal'] and receipt['shared_input_and_sampling_rng_equal'], 'Incomplete input evidence')
    require(prep['config_sha256']==receipt['config_sha256'] and lock['environment_pin']==read(ROOT/protocol['registration'])['environment_pin'], 'Imported run identity/environment mismatch')
    # Verify the original lock, including all assets, without modifying its run.
    mapping = {str(Path(a['path']).resolve()):a['sha256'] for a in lock['external_assets']}
    for p,h in lock['reference_artifacts_sha256'].items(): mapping[str(Path(p).resolve())]=h
    mapping.update({str(Path(prep['source_root'])/p):h for p,h in cfg['training_state']['protocol']['implementation_files'].items()})
    for path,h in mapping.items(): cache.verify_file(path,h)
    cache.verify_file(cfg['task']['dataset']['normalizer_reference_path'],lock['normalizer']['sha256'])
    require(sha(old_run/'selection.json')==lock['training_selection_file_sha256'],'Selection differs')
    variants=list(lock['approved_variants'])
    require(len(variants)==1,'Select an unambiguous registered variant before importing this run')
    mapping[str(Path(cfg['task']['dataset']['normalizer_reference_path']).resolve())]=lock['normalizer']['sha256']
    original=checker.sha
    original_load=checker.load
    checker.load=load
    def cached_old(path):
        name=str(Path(path).resolve())
        return cache.verify_file(name,mapping[name]) if name in mapping else original(path)
    checker.sha=cached_old
    try:
        args=argparse.Namespace(lock=old_run/'experiment_lock.json',variant=variants[0],config=old_run/'resolved_config.yaml',
            preparation=old_run/'preparation.json',source_root=Path(prep['source_root']),verify_assets=True,
            normalizer=Path(cfg['task']['dataset']['normalizer_reference_path']),selection=old_run/'selection.json',
            check_environment=True,eval_run=None,eval_trials=None)
        errors,_=checker.check(args)
    finally:
        checker.sha=original
        checker.load=original_load
    require(not errors,'Imported run failed its original lock: '+'; '.join(errors))
    key = semantic_key(cfg,prep['world_size'],lock['environment_pin'],dataset_record['content_id'])
    cache.put('inputs',key,dict(origin_run=str(old_run),receipt=receipt,original_config_sha256=receipt['config_sha256']))
    return key
