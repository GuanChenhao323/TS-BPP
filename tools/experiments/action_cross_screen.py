#!/usr/bin/env python3
"""Prepare and run the single, four-GPU Screen E action-cross candidate.

Preparation copies the reference's complete configuration and exact data lists.
Launch checks the registered source/config/assets, historical data evidence,
shared initialization/sampling and a separate four-rank engineering test first.
No command in this file starts seven-epoch formal training or trains a baseline.
"""
from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time

import check_experiment_lock as checker
from nas_paths import normalize, ALIASES

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools._snapshot import SHARED_TOOL_FILES, copy_shared_tools

REGISTRY = ROOT / 'docs/design/action_cross_registration_20261116_tools.json'
DEFAULT_REFERENCE = Path('/mnt/data/gch/data_guanchenhao/ts_bpp/runs/k12E_l2')
DEFAULT_EVAL = Path('/mnt/data/gch/data_guanchenhao/ts_bpp/audit/k12E/k12E_l2')
RECIPE = 'implementation/ksp11/configs/ksp12_chain_action_cross.yaml'
EXPECTED_STEPS = 13062
THRESHOLDS = {'clean': 303, 'reloc_0.05': 191}
PACKAGES = ('tsbpp', 'ksp', 'ksp7', 'ksp9', 'ksp10', 'ksp11')
TOOL_PACKAGES = ('ksp', 'ksp9', 'ksp10', 'ksp11', 'experiments')
TOOL_FILES = SHARED_TOOL_FILES


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)


def source_files(root):
    result = {}
    scopes = [root / 'implementation' / p for p in PACKAGES]
    scopes += [root / 'tools' / p for p in TOOL_PACKAGES]
    for scope in scopes:
        for path in sorted(scope.rglob('*.py')):
            if any(p in ('tests', '__pycache__') or p.startswith('.') for p in path.relative_to(root).parts):
                continue
            result[str(path.relative_to(root))] = checker.sha(path)
    for name in TOOL_FILES:
        result['tools/' + name] = checker.sha(root / 'tools' / name)
    return result


def registered_source(root=ROOT):
    registration = checker.load(REGISTRY)
    require(registration.get('criterion_confirmed') is True and registration['thresholds'] == THRESHOLDS,
            'Screening thresholds have not been confirmed for this registration')
    require(source_files(root) == registration['source_sha256'], 'Source differs from reviewed registration')
    require(checker.sha(root / RECIPE) == registration['recipe_sha256'], 'Recipe differs from reviewed registration')
    require(checker.sha(root / 'tools/experiments/start_action_cross_screen.sh') == registration['launcher_sha256'],
            'Shell launcher differs from reviewed registration')
    require(checker.sha(root / REGISTRY.relative_to(ROOT)) == checker.sha(REGISTRY), 'Snapshot registration differs')
    return registration


def validate_budget(config, prep):
    require(prep['world_size'] == 4, 'This screening protocol requires four GPUs')
    require(config['training']['num_epochs'] == 7 and config['training_state']['stop_after_epoch'] == 2,
            'Require seven-epoch schedule with stop_after_epoch=2')
    require(config['training'].get('max_train_steps') is None, 'Compressed smoke schedule is not a screen')
    require(config['dataloader']['batch_size'] == 100 and config['training']['gradient_accumulate_every'] == 1,
            'Require batch=100 per rank and accumulation=1')
    require(config['optimizer']['lr'] == 5e-5 and config['training']['seed'] == 0, 'LR/seed changed')
    require(config['training']['mixed_precision'] == 'bf16', 'Require the reference bf16 training precision')
    require(config['training']['lr_scheduler'] == 'cosine' and config['training']['lr_warmup_proportion'] == .05,
            'Require the reference cosine schedule and 5% warmup')
    require(config['training']['clip_grad_norm'] == .3 and config['training']['use_ema'], 'Clip/EMA protocol changed')
    data = config['task']['dataset']
    for key, expected in dict(aug_query_frac=.5, aug_prompt_frac=.5, aug_task_weight=3,
                              aug_epoch_rows='natural', normalizer_episodes='natural').items():
        require(data[key] == expected, 'Changed Screen E data setting: ' + key)
    require(len(data['generated_train_episode_uids']) == 5233, 'Expected Screen E 5233 aug episodes')


def reference_outcome_sha256(directory):
    rows = []
    for file in sorted((directory / 'trials').glob('*/*.json')):
        row = checker.load(file)
        rows.append({key: row.get(key) for key in ('task_uid', 'init_index', 'prompt_episode_uid', 'prompt_index',
                                                 'success', 'status', 'relocation', 'transform')})
    require(len(rows) == 500 and all(row['status'] == 'ok' for row in rows), 'Reference evaluation is incomplete')
    rows.sort(key=lambda row: (row['task_uid'], row['init_index'], row['prompt_episode_uid']))
    return hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()


def prepare(args):
    registration = registered_source()
    reference = args.reference.resolve()
    require(checker.sha(reference / 'resolved_config.yaml') == registration['reference_config_sha256'],
            'Reference is not the verified Screen E configuration')
    baseline = checker.load(reference / 'resolved_config.yaml')
    ref_prep = checker.load(reference / 'preparation.json')
    validate_budget(baseline, ref_prep)
    for rank in range(4):
        progress = checker.load(reference / f'progress.rank{rank}.json')
        require(progress['status'] == 'stopped_after_epoch' and progress['completed_epochs'] == 2 and
                progress['world_size'] == 4 and progress['gradient_steps'] == EXPECTED_STEPS,
                'Reference does not have a complete four-rank two-epoch outcome')
    require(checker.sha(reference / 'normalizer.pkl') == registration['normalizer_sha256'], 'Reference normalizer changed')
    cfg = normalize(copy.deepcopy(baseline))
    ref_prep = normalize(ref_prep)
    recipe = checker.load(ROOT / RECIPE)
    weights, camera = args.spatial_weights.resolve(), args.corr_camera.resolve()
    require(checker.sha(weights) == registration['spatial_weights_sha256'], 'DINO weights differ from registration')
    require(checker.sha(camera) == registration['corr_camera_sha256'], 'Fixed camera differs from registration')
    out = args.out.resolve()
    require(not out.exists(), 'Use a new output directory; existing runs are immutable')
    source = out / 'source'
    source.mkdir(parents=True)
    ignore = shutil.ignore_patterns('tests', '__pycache__', '*.pyc', '._*')
    for package in PACKAGES:
        shutil.copytree(ROOT / 'implementation' / package, source / 'implementation' / package, ignore=ignore)
    for package in TOOL_PACKAGES:
        shutil.copytree(ROOT / 'tools' / package, source / 'tools' / package, ignore=ignore)
    copy_shared_tools(ROOT, source)
    # The snapshot is self-contained, including its immutable registration and recipe.
    (source / 'docs/design').mkdir(parents=True)
    shutil.copy2(REGISTRY, source / REGISTRY.relative_to(ROOT))
    require(source_files(source) == registration['source_sha256'], 'Snapshot hash verification failed')
    encoder = dict(recipe['encoder'], spatial_weights=str(weights), corr_camera=str(camera))
    # Register every path-only change against the untouched historical configuration.
    updates = [
        (['model', 'obs_encoder', 'ksp11'], encoder),
        (['model', 'ksp11_train'], dict(recipe['train'], log_every=10)),
        (['task', 'dataset', 'normalizer_reference_path'], str(reference / 'normalizer.pkl')),
        (['task', 'dataset', 'normalizer_reference_sha256'], registration['normalizer_sha256']),
        (['training_state', 'protocol', 'ksp_variant'], recipe['name']),
        (['training_state', 'protocol', 'spatial_weights_sha256'], registration['spatial_weights_sha256']),
        (['training_state', 'protocol', 'corr_camera_sha256'], registration['corr_camera_sha256']),
        (['training_state', 'protocol', 'normalizer_reference_sha256'], registration['normalizer_sha256']),
        (['training_state', 'storage_budget', 'root'], str(out.parent)),
    ]
    path_updates = []
    def collect(old, new, path):
        if isinstance(old, dict):
            for key in old:
                collect(old[key], new[key], path + [key])
        elif old != new:
            path_updates.append((path, new))
    collect(baseline, cfg, [])
    updates = path_updates + updates
    for path, value in updates:
        checker.set_value(cfg, path, value)
    cfg['training_state']['protocol']['implementation_files'] = registration['source_sha256']
    cfg['exp_name'] = cfg['logging']['name'] = out.name
    cfg['task']['dataset']['cache_dir'] = str(out / 'forbidden_replay_cache')
    # All manifests/episode lists/time bundles/sidecars remain the exact Screen E objects.
    import yaml
    (out / 'resolved_config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    shutil.copy2(reference / 'selection.json', out / 'selection.json')
    shutil.copytree(reference / 'libero_config', out / 'libero_config')
    for file in (out / 'libero_config').glob('*.yaml'):
        file.write_text(yaml.safe_dump(normalize(checker.load(file)), sort_keys=False))
    prep = dict(status='prepared_not_started', variant=recipe['name'], suite='chain', family='ksp11',
                world_size=4, epochs=7, lr=5e-5, seed=0, task_count=311, bpp_root=ref_prep['bpp_root'],
                init_checkpoint=ref_prep['init_checkpoint'], source_root=str(source),
                reference=str(reference), reference_source=ref_prep['source_root'],
                reference_eval=str(args.reference_eval.resolve()), config_sha256=checker.sha(out / 'resolved_config.yaml'),
                aug=ref_prep['aug'], labels=None, label_use='not read or optimized; fixed camera only',
                thresholds=THRESHOLDS, launch_authorized=False)
    write(out / 'preparation.json', prep)
    external = [dict(name='stage0', path=prep['init_checkpoint'], sha256=baseline['training_state']['protocol']['init_checkpoint_sha256']),
                dict(name='DINO', path=str(weights), sha256=registration['spatial_weights_sha256']),
                dict(name='fixed_camera', path=str(camera), sha256=registration['corr_camera_sha256']),
                dict(name='reference_epoch2', path=str(reference / 'checkpoints/epoch_0002_ema.ckpt'),
                     sha256=registration['reference_checkpoint_sha256']),
                dict(name='native_workspace', path=str(Path(prep['bpp_root']) / 'behavior_prompting/train_network/workspace/train_policy_workspace.py'),
                     sha256=baseline['training_state']['protocol']['native_workspace_sha256'])]
    external += [dict(name='reference_source:' + relative, path=str(Path(ref_prep['source_root']) / relative), sha256=digest)
                 for relative, digest in baseline['training_state']['protocol']['implementation_files'].items()]
    refs = {str(reference / 'resolved_config.yaml'): registration['reference_config_sha256'],
            str(reference / 'preparation.json'): checker.sha(reference / 'preparation.json')}
    for condition in THRESHOLDS:
        path = args.reference_eval / condition / 'run.json'
        require(checker.sha(path) == registration['reference_eval_sha256'][condition], 'Reference eval record changed')
        require(reference_outcome_sha256(path.parent) == registration['reference_outcomes_sha256'][condition],
                'Reference actual trial records changed')
        refs[str(path.resolve())] = checker.sha(path)
    lock = dict(reference_config=str(reference / 'resolved_config.yaml'), reference_artifacts_sha256=refs,
                preparation_fields={k: prep[k] for k in ('variant', 'suite', 'family', 'world_size', 'epochs', 'lr', 'seed',
                                                       'task_count', 'bpp_root', 'init_checkpoint')},
                allowed_run_metadata_paths=[['exp_name'], ['logging', 'name'], ['task', 'dataset', 'cache_dir']],
                external_assets=external, normalizer={'sha256': registration['normalizer_sha256']},
                training_selection_file_sha256=checker.sha(out / 'selection.json'), environment_pin=registration['environment_pin'],
                approved_variants={'action_cross': dict(config_overrides=[dict(path=p, value=v) for p, v in updates],
                                                        source_sha256_overrides=registration['source_sha256'],
                                                        source_path_overrides=registration['source_path_overrides'], eval_overrides=[])},
                data_content_status='current fingerprint required; approved historical comparison limitation', thresholds=THRESHOLDS)
    write(out / 'experiment_lock.json', lock)
    check(out, assets=False)
    print(json.dumps(dict(status='prepared_not_started', run=str(out), source=str(source)), indent=2))


def check(run, assets=True):
    write(run / 'lock_check.json', dict(ok=False, status='checking', launch_authorized=False))
    prep = checker.load(run / 'preparation.json')
    cfg = checker.load(run / 'resolved_config.yaml')
    validate_budget(cfg, prep)
    require(cfg['model']['obs_encoder']['ksp11']['corr'] == 'action_cross', 'Wrong candidate')
    require(cfg['model']['ksp11_train']['corr_weight'] == 0, 'Auxiliary loss must be disabled')
    require(prep['thresholds'] == THRESHOLDS, 'Screening criterion changed')
    args = argparse.Namespace(lock=run / 'experiment_lock.json', variant='action_cross',
        config=run / 'resolved_config.yaml', preparation=run / 'preparation.json', source_root=Path(prep['source_root']),
        verify_assets=assets, normalizer=Path(prep['reference']) / 'normalizer.pkl', selection=run / 'selection.json',
        check_environment=assets, eval_run=None, eval_trials=None)
    errors, checked = checker.check(args)
    write(run / 'lock_check.json', dict(ok=not errors, checked=checked, errors=errors, launch_authorized=False))
    require(not errors, '\n'.join(errors))
    registered_source()
    registered_source(Path(prep['source_root']))
    registration = checker.load(REGISTRY)
    for condition in THRESHOLDS:
        directory = Path(prep['reference_eval']) / condition
        require(reference_outcome_sha256(directory) == registration['reference_outcomes_sha256'][condition],
                'Reference trial records changed')
    return prep


def environment(source, prep, run, *, reference=False):
    base = Path(prep['reference_source']) if reference else source
    bpp = Path(prep['bpp_root'])
    env = dict(os.environ)
    env.update(PYTHONPATH=f'{base}/implementation:{base}:{base}/tools:{bpp}:{bpp}/deps/LIBERO:{bpp}/deps/robomimic',
               HF_HOME='/mnt/data/gch/data_guanchenhao/hf_cache', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', WANDB_MODE='disabled',
               PYNPUT_BACKEND='dummy', MUJOCO_GL='egl', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4',
               TSBPP_MTIME_TOLERANCE_NS='1000', PYTHONUNBUFFERED='1', KSP_LOG_DIR=str(run),
               LIBERO_CONFIG_PATH=str(run / 'libero_config'), TSBPP_AUG_SAMPLING_LOG=str(run / 'aug_sampling'))
    return env


def idle_gpus(indices):
    output = subprocess.check_output(['nvidia-smi', '--query-gpu=index,name,memory.used,utilization.gpu,uuid',
                                      '--format=csv,noheader,nounits'], text=True)
    rows = {int(parts[0]): parts for parts in (line.split(', ') for line in output.splitlines())}
    processes = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                        '--format=csv,noheader,nounits'], text=True)
    occupied = {line.split(',')[0].strip() for line in processes.splitlines()}
    require(len(indices) == 4 and len(set(indices)) == 4, 'Choose exactly four distinct GPU indices')
    for index in indices:
        require(index in rows and 'A100' in rows[index][1], 'Require four A100 GPUs')
        require(int(rows[index][2]) < 2048 and int(rows[index][3]) == 0, f'GPU {index} is busy; no job launched')
        require(rows[index][4] not in occupied, f'GPU {index} has a compute process; no job launched')
    return [rows[index] for index in indices]


def checked_command(command, run, name, env):
    with (run / name).open('a') as stream:
        subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)


def repair_preflight(args):
    """Upgrade only the failed preflight helpers of a never-started run."""
    run = args.out.resolve()
    require(not (run / 'train.log').exists(), 'Cannot repair a run after training started')
    registration = registered_source()
    prep = checker.load(run / 'preparation.json')
    source = Path(prep['source_root'])
    cfg = checker.load(run / 'resolved_config.yaml')
    old = cfg['training_state']['protocol']['implementation_files']
    require(source_files(source) == old, 'Frozen source has unregistered changes')
    require(checker.sha(run / 'resolved_config.yaml') == prep['config_sha256'], 'Prepared configuration changed')
    asset = checker.load(run / 'asset_preflight.json')
    require(asset['status'] == 'passed' and asset['config_sha256'] == prep['config_sha256'], 'No valid completed asset stage')
    require(checker.sha(run / 'current_data_fingerprints.json') == asset['current_fingerprints_sha256'], 'Fingerprint receipt changed')
    new = registration['source_sha256']
    changed = {key for key in set(old) | set(new) if old.get(key) != new.get(key)}
    require(changed <= {'tools/experiments/action_cross_screen.py',
                        'tools/experiments/preflight_action_cross_inputs.py'}, 'Repair would change model/data code')
    if not changed:
        check(run)
        return
    backup = run / 'preflight_repair' / checker.sha(REGISTRY)[:12]
    backup.mkdir(parents=True, exist_ok=False)
    for name in ('resolved_config.yaml', 'preparation.json', 'experiment_lock.json', 'asset_preflight.json'):
        shutil.copy2(run / name, backup / name)
    for name in changed:
        shutil.copy2(ROOT / name, source / name)
    shutil.copy2(REGISTRY, source / REGISTRY.relative_to(ROOT))
    cfg['training_state']['protocol']['implementation_files'] = new
    import yaml
    (run / 'resolved_config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    previous_config_sha256 = prep['config_sha256']
    prep['config_sha256'] = checker.sha(run / 'resolved_config.yaml')
    write(run / 'preparation.json', prep)
    lock = checker.load(run / 'experiment_lock.json')
    lock['approved_variants']['action_cross']['source_sha256_overrides'] = new
    write(run / 'experiment_lock.json', lock)
    asset['config_sha256'] = prep['config_sha256']
    asset['preflight_helper_repair'] = sorted(changed)
    inputs_path = run / 'input_equivalence.json'
    if inputs_path.exists():
        inputs = checker.load(inputs_path)
        if (changed <= {'tools/experiments/action_cross_screen.py'} and
                inputs.get('status') == 'passed' and inputs.get('config_sha256') == previous_config_sha256):
            shutil.copy2(inputs_path, backup / inputs_path.name)
            inputs['config_sha256'] = prep['config_sha256']
            inputs['preflight_helper_repair'] = sorted(changed)
            write(inputs_path, inputs)
    write(run / 'asset_preflight.json', asset)
    check(run)
    print('Preflight helpers repaired; completed fingerprint evidence preserved.', flush=True)


def completed_assets(run):
    asset = checker.load(run / 'asset_preflight.json')
    path = run / 'current_data_fingerprints.json'
    require(asset['status'] == 'passed' and asset['config_sha256'] == checker.sha(run / 'resolved_config.yaml'),
            'Completed asset stage is not valid for this configuration')
    require(checker.sha(path) == asset['current_fingerprints_sha256'], 'Fingerprint receipt changed')
    completed = path.stat().st_mtime_ns
    for row in checker.load(path)['files']:
        st = Path(row['path']).stat()
        require(st.st_size == row['bytes'] and max(st.st_mtime_ns, st.st_ctime_ns) <= completed,
                'Data changed after the completed scan; rerun asset verification: ' + row['path'])


def distributed_prefix(python):
    # End torchrun option parsing before application flags such as --run.
    return [python, '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=4', '--']


def launch(args):
    run = args.out.resolve()
    lock_stream = (run / 'launch.lock').open('a')
    fcntl.flock(lock_stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    require(not (run / 'train.log').exists(), 'Run already launched; automatic restart/resume is forbidden')
    prep = check(run)
    source = Path(prep['source_root'])
    env = environment(source, prep, run)
    env['CUDA_VISIBLE_DEVICES'] = ''
    (run / 'aug_sampling').mkdir(exist_ok=True)
    # Evidence checks happen before any training, including engineering optimization steps.
    print('Fingerprint scan progress: ' + str(run / 'asset_preflight.log'), flush=True)
    if args.command == 'continue':
        completed_assets(run)
        print('Continuing after the completed asset stage; no full rescan.', flush=True)
    else:
        checked_command([sys.executable, str(source / 'tools/experiments/preflight_action_cross_assets.py'),
                         '--run', str(run)], run, 'asset_preflight.log', env)
    probe = source / 'tools/experiments/preflight_action_cross_inputs.py'
    receipt = checker.load(run / 'input_equivalence.json') if (run / 'input_equivalence.json').exists() else {}
    reuse_inputs = (args.command == 'continue' and receipt.get('status') == 'passed' and
                    receipt.get('config_sha256') == checker.sha(run / 'resolved_config.yaml'))
    if reuse_inputs:
        print('Input/initialization stage already passed; continuing to four-GPU engineering check.', flush=True)
    else:
        for mode in ('reference', 'candidate'):
            checked_command([sys.executable, str(source / 'tools/experiments/nas_runtime.py'), str(probe), '--run', str(run), '--mode', mode], run, mode + '_preflight.log',
                            environment(source, prep, run, reference=mode == 'reference') | {'CUDA_VISIBLE_DEVICES': ''})
    indices = [int(x) for x in args.gpus.split(',')]
    idle_gpus(indices)
    time.sleep(60)
    write(run / 'gpu_preflight.json', dict(host=socket.gethostname(), gpus=idle_gpus(indices)))
    env['CUDA_VISIBLE_DEVICES'] = ','.join(map(str, indices))
    launch_prefix = distributed_prefix(sys.executable)
    checked_command(launch_prefix + [str(source / 'tools/experiments/nas_runtime.py'), str(probe), '--run', str(run), '--mode', 'smoke'], run, 'engineering.log', env)
    check(run)  # refuse drift during preflight
    for rank in range(4):
        receipt = checker.load(run / f'engineering.rank{rank}.json')
        require(receipt['status'] == 'passed' and receipt['batch_size'] == 100, 'Engineering check did not pass')
    idle_gpus(indices)
    write(run / 'launch.json', dict(host=socket.gethostname(), gpus=indices, stage='screening',
                                   stop_after_epoch=2, full_schedule_epochs=7, formal_training_started=False))
    with (run / 'train.log').open('x') as stream:
        subprocess.run(launch_prefix + [str(source / 'tools/experiments/nas_runtime.py'), str(source / 'tools/ksp11/train_ksp11.py'), '--worker', '--out', str(run)],
                       env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
    for rank in range(4):
        progress = checker.load(run / f'progress.rank{rank}.json')
        require(progress['status'] == 'stopped_after_epoch' and progress['completed_epochs'] == 2 and
                progress['world_size'] == 4 and progress['gradient_steps'] == EXPECTED_STEPS,
                f'Unexpected screening outcome on rank {rank}')
    print('Two-epoch screen completed. Run tools/experiments/evaluate_action_cross_screen.py for the fixed epoch-2 EMA.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'check', 'launch', 'repair-preflight', 'continue'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--reference', type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument('--reference-eval', type=Path, default=DEFAULT_EVAL)
    parser.add_argument('--spatial-weights', type=Path, default=Path('/mnt/data/gch/data_guanchenhao/ts_bpp/weights/vit_base_patch16_dinov3.lvd1689m/model.safetensors'))
    parser.add_argument('--corr-camera', type=Path, default=Path('/mnt/data/gch/data_guanchenhao/ts_bpp/audit/k11_labels/cam_agentview_chain.npz'))
    parser.add_argument('--gpus', default='4,5,6,7')
    args = parser.parse_args()
    try:
        if args.command == 'prepare':
            prepare(args)
        elif args.command == 'repair-preflight':
            repair_preflight(args)
        elif args.command == 'check':
            check(args.out.resolve())
        else:
            launch(args)
    except Exception as exc:
        print(json.dumps(dict(status='blocked_or_failed', error=f'{type(exc).__name__}: {exc}',
                              formal_training_started=False)), file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
