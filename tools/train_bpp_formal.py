"""Full official-epoch BPP baseline on the complete selected LIBERO-Gen suite.

Preparation is CPU-only. Workers reuse the original training loop, optimizer,
model and schedule. No short-run or training-step cutoff argument exists.
"""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, data):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp-' + str(os.getpid()))
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    os.replace(temporary, path)


def selection_from_snapshot(plan_path, sidecar_path, suite):
    plan = json.loads(Path(plan_path).read_text())
    sidecar = json.loads(Path(sidecar_path).read_text())
    snapshot_path = Path(sidecar_path).parent / sidecar['source_snapshot_file']
    if (sidecar['status'] != 'complete' or sha(snapshot_path) != sidecar['source_snapshot_sha256']):
        raise ValueError('Incomplete or changed time protocol')
    snapshot = json.loads(snapshot_path.read_text())
    if sha(plan_path) != snapshot['plan_sha256']:
        raise ValueError('Acquisition plan changed')
    planned = {item['task_uid'] for item in plan['files'] if item['suite'] == suite and item['split'] == 'train'}
    items = [item for item in snapshot['files'] if item['suite'] == suite]
    if len(items) != len(planned) or {item['task_uid'] for item in items} != planned:
        raise ValueError('Require every TRAIN task in this suite before formal training')
    train, validation, receipts = [], [], []
    for item in items:
        path = Path(item['manifest_path'])
        if sha(path) != item['manifest_sha256']:
            raise ValueError('Published data manifest changed')
        record = json.loads(path.read_text())
        if not (record['status'] == 'success' and record['verified'] and record['canonical_published']
                and record['split'] == 'train' and record['task_uid'] == item['task_uid']):
            raise ValueError('Unverified or wrong-split task')
        current = Path(item['path']).stat()
        if (current.st_size != item['source_stat']['bytes']
                or current.st_mtime_ns != item['source_stat']['mtime_ns']):
            raise ValueError('Canonical source changed after time audit')
        roles = {role: [e['episode_uid'] for e in record['episodes'] if e['role'] == role]
                 for role in ('train', 'val', 'test')}
        if len(roles['train']) != 20 or len(roles['val']) != 5 or roles['test']:
            raise ValueError('Require the fixed 20 TRAIN / 5 validation episodes per task')
        train.extend(roles['train']); validation.extend(roles['val'])
        receipts.append({'task_uid': item['task_uid'], 'manifest_path': str(path),
                         'manifest_sha256': item['manifest_sha256'],
                         'canonical_sha256_recorded': item['canonical_sha256_recorded']})
    if len(set(train + validation)) != len(train) + len(validation):
        raise ValueError('Duplicate or overlapping training/validation UID')
    return dict(suite=suite, task_uids=[r['task_uid'] for r in items],
                manifest_paths=[r['manifest_path'] for r in items],
                train_episode_uids=train, validation_episode_uids=validation,
                manifest_receipts=receipts, expected_train_demos=20, expected_val_demos=5,
                causal_sidecar_manifest=str(sidecar_path), causal_sidecar_sha256=sha(sidecar_path),
                time_protocol='r1_post_action', plan_sha256=sha(plan_path),
                note='Full task coverage, fixed 20/5 demos; not the author full-demonstration pool')


def prepare(args):
    from omegaconf import OmegaConf, open_dict
    from tsbpp.formal_training_protocol import load_official_protocol, validate_formal_training_config
    from tsbpp.causal_eval_replay import EvalCausalReplayContract
    if args.out.exists() or type(args.world_size) is not int or not 1 <= args.world_size <= 8:
        raise ValueError('Require a new run directory and integer world_size 1..8')
    base_selected = selection_from_snapshot(args.plan, args.sidecar, args.suite)
    selected = base_selected
    if args.data_selection is not None:
        if args.data_selection_sha256 is None:
            raise ValueError('Recovery-augmented data selection requires its exact SHA256')
        from tsbpp.recovery_selection import load_recovery_augmented_selection
        selected = load_recovery_augmented_selection(
            args.data_selection, args.data_selection_sha256, base_selection=base_selected)
    eval_contract = EvalCausalReplayContract(args.eval_contract, expected_sha256=sha(args.eval_contract))
    official = load_official_protocol(args.bpp_root, args.suite)
    cfg = copy.deepcopy(official.cfg)
    OmegaConf.set_readonly(cfg, False)
    with open_dict(cfg):
        cfg._target_ = 'tsbpp.resumable_workspace.ResumableCrossEpisodeTrainPolicyWorkspace'
        cfg.exp_name = args.out.name
        cfg.logging.mode = 'disabled'
        cfg.logging.name = args.out.name
        cfg.logging.resume = False
        cfg.training.rollout_every = -1
        cfg.training.sample_every = -1
        cfg.checkpoint.topk.monitor_key = 'val_loss'
        cfg.checkpoint.topk.mode = 'min'
        cfg.checkpoint.topk.k = 0
        cfg.checkpoint.topk.format_str = 'epoch={epoch:04d}-val_loss={val_loss:.6f}.ckpt'
        cfg.checkpoint.save_train_loss_ckpt_every = None
        cfg.checkpoint.save_last_ckpt = False
        cfg.checkpoint.save_last_snapshot = False
        data = cfg.task.dataset
        data._target_ = 'tsbpp.cross_episode_batching.BatchPairedCanonicalDataset'
        for key in ('manifest_paths', 'task_uids', 'train_episode_uids', 'expected_train_demos',
                    'expected_val_demos', 'time_protocol', 'causal_sidecar_manifest', 'causal_sidecar_sha256'):
            data[key] = selected[key]
        for key in ('additional_manifest_paths', 'additional_train_episode_uids',
                    'additional_val_episode_uids'):
            if key in selected:
                data[key] = selected[key]
        data.role = 'train'
        data.use_cache = False
        data.val_ratio = 0.0
        data.cache_dir = str(args.out / 'forbidden_replay_cache')
        cfg.training_state = dict(from_state=None, stop_after_epoch=None, save_every=1,
            save_final=True, keep_last=1, storage_budget=dict(root=str(args.out.parent.parent),
                total_bytes=400_000_000_000, reserve_bytes=16_000_000_000),
            protocol=dict(selection_sha256=hashlib.sha256(json.dumps(selected, sort_keys=True).encode()).hexdigest(),
                          causal_sidecar_sha256=selected['causal_sidecar_sha256'],
                          final_eval_causal_sidecar_path=str(args.eval_contract.resolve()),
                          final_eval_causal_sidecar_sha256=eval_contract.sha256,
                          official_config_tree_sha256=official.provenance['config_tree_sha256']))
    # Pin code used by workers under the approved code directory, before run publication.
    code = Path(__file__).resolve().parents[1]
    frozen = code / 'run_sources' / args.out.name
    frozen.mkdir(parents=True, exist_ok=False)
    shutil.copytree(code / 'implementation/tsbpp', frozen / 'implementation/tsbpp',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    (frozen / 'tools').mkdir()
    shutil.copy2(__file__, frozen / 'tools/train_bpp_formal.py')
    code_receipts = {str(p.relative_to(frozen)): sha(p) for p in sorted(frozen.rglob('*.py'))}
    with open_dict(cfg.training_state.protocol):
        cfg.training_state.protocol['implementation_files'] = code_receipts
        cfg.training_state.protocol['native_workspace_sha256'] = sha(
            args.bpp_root / 'behavior_prompting/train_network/workspace/train_policy_workspace.py')
    audit = validate_formal_training_config(cfg, official, world_size=args.world_size)
    args.out.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(cfg, args.out / 'resolved_config.yaml')
    write_json(args.out / 'selection.json', selected)
    write_json(args.out / 'protocol.json', audit)
    import yaml
    libero = args.bpp_root / 'deps/LIBERO/libero/libero'
    native = args.bpp_root / 'behavior_prompting/train_network/env/libero'
    (args.out / 'libero_config').mkdir()
    (args.out / 'libero_config/config.yaml').write_text(yaml.safe_dump(dict(
        benchmark_root=str(libero), assets=str(libero / 'assets'), bddl_files=str(native / 'bddl_files'),
        init_states=str(native / 'init_files'), datasets=str(args.out.parent.parent / 'data/canonical'))))
    write_json(args.out / 'preparation.json', dict(status='prepared_not_started', created_utc=utc(),
        world_size=args.world_size, suite=args.suite, bpp_root=str(args.bpp_root), source_root=str(frozen),
        config_sha256=sha(args.out / 'resolved_config.yaml'), command=sys.argv,
        formal_epochs=cfg.training.num_epochs, max_train_steps=cfg.training.max_train_steps,
        task_count=len(selected['task_uids']),
        train_demos=len(selected['train_episode_uids']) + len(selected.get('additional_train_episode_uids', [])),
        val_demos=len(selected['validation_episode_uids']) + len(selected.get('additional_val_episode_uids', [])),
        recovery_query_episodes=len(selected.get('additional_train_episode_uids', [])),
        recovery_augmented=(args.data_selection is not None),
        author_policy_initialization=False,
        terminal_obs_in_native_prompt=False,
        checkpoint_policy='fixed_final_epoch_ema',
        epoch_selection_metric=None,
        test_used_for_epoch_selection=False,
        validation_recovery_used_for_epoch_selection=False,
        notes=['Native BPP architecture and full official epoch count; explicit R1 data/split/pairing protocol',
               'Generic pretrained vision only; no author LIBERO-Gen policy initialization',
               'CVPR R1 publishes the final-epoch EMA latest.ckpt; validation metrics are reporting only and never select an epoch']))
    print(json.dumps(dict(status='prepared_not_started', out=str(args.out), source_root=str(frozen),
                         epochs=cfg.training.num_epochs, tasks=len(selected['task_uids'])), indent=2))


def worker(args):
    preparation = json.loads((args.out / 'preparation.json').read_text())
    os.environ['LIBERO_CONFIG_PATH'] = str(args.out / 'libero_config')
    import hydra
    import torch
    from omegaconf import OmegaConf
    from tsbpp.formal_training_protocol import load_official_protocol, validate_formal_training_config
    torch.set_num_threads(4)
    cfg_path = args.out / 'resolved_config.yaml'
    if sha(cfg_path) != preparation['config_sha256']:
        raise ValueError('Prepared config changed')
    cfg = OmegaConf.load(cfg_path)
    world = int(os.environ.get('WORLD_SIZE', '1'))
    if world != preparation['world_size']:
        raise ValueError('World size differs from the validated formal protocol')
    official = load_official_protocol(Path(preparation['bpp_root']), preparation['suite'])
    validate_formal_training_config(cfg, official, world_size=world)
    frozen = Path(preparation['source_root'])
    for relative, expected in cfg.training_state.protocol.implementation_files.items():
        if sha(frozen / relative) != expected:
            raise ValueError('Frozen training implementation changed')
    workspace_path = Path(preparation['bpp_root']) / 'behavior_prompting/train_network/workspace/train_policy_workspace.py'
    if sha(workspace_path) != cfg.training_state.protocol.native_workspace_sha256:
        raise ValueError('Original workspace changed after preparation')
    if args.resume_state:
        cfg.training_state.from_state = str(args.resume_state)
    rank = int(os.environ.get('RANK', '0'))
    record = dict(status='initializing', started_utc=utc(), pid=os.getpid(), rank=rank,
                  world_size=world, formal_epochs=cfg.training.num_epochs, completed_epochs=0,
                  max_train_steps=None, config_sha256=sha(cfg_path), command=sys.argv,
                  python=sys.version.split()[0], torch=torch.__version__)
    progress = args.out / f'progress.rank{rank}.json'
    write_json(progress, record)
    workspace = None
    try:
        cls = hydra.utils.get_class(cfg._target_)
        workspace = cls(cfg, output_dir=str(args.out))
        last_write = 0.0
        def observe(module, inputs, output):
            nonlocal last_write
            if not torch.isfinite(output).all():
                raise RuntimeError('Nonfinite native loss')
            now = time.monotonic()
            if now - last_write >= 30:
                record.update(status='training' if module.training else 'validating', updated_utc=utc(),
                    completed_epochs=workspace.epoch, gradient_steps=workspace.num_grad_steps,
                    global_step=workspace.global_step, observed_loss=float(output.detach()),
                    peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                    peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved())
                write_json(progress, record)
                with (args.out / f'losses.rank{rank}.jsonl').open('a') as stream:
                    stream.write(json.dumps(record, allow_nan=False) + '\n')
                last_write = now
        handle = workspace.model.register_forward_hook(observe)
        workspace.run()
        handle.remove()
        if workspace.epoch != cfg.training.num_epochs:
            raise RuntimeError('Native run returned without completing every required epoch')
        record.update(status='complete', completed_epochs=workspace.epoch,
                      gradient_steps=workspace.num_grad_steps, finished_utc=utc())
    except Exception as exc:
        record.update(status='failed', error=f'{type(exc).__name__}: {exc}', finished_utc=utc())
        raise
    finally:
        write_json(progress, record)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--resume-state', type=Path)
    parser.add_argument('--bpp-root', type=Path)
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--sidecar', type=Path)
    parser.add_argument('--eval-contract', type=Path)
    parser.add_argument('--suite', choices=('combination', 'chain'))
    parser.add_argument('--world-size', type=int, default=6)
    parser.add_argument('--data-selection', type=Path,
                        help='Optional hash-pinned recovery-augmented selection shared with TS-BPP')
    parser.add_argument('--data-selection-sha256')
    args = parser.parse_args()
    if args.worker:
        worker(args)
    else:
        if not all((args.bpp_root, args.plan, args.sidecar, args.eval_contract, args.suite)) or args.resume_state:
            parser.error('Preparation requires bpp-root, plan, sidecar, eval-contract, suite; resume-state is worker-only')
        prepare(args)
