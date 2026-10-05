"""Complete native-epoch TS-BPP(P-I) training, with scheduled real task scores.

Preparation freezes source and resolved configuration after complete label
publication. Workers use the native-derived full lifecycle without step caps.
The existing 20-update diagnostic and stable P source are never resumed here.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess


APPROVAL_ID = 'A05-user-20261003-fullscale-P-I'
APPROVAL_SHA256 = 'e356dda74c85916b666fc8d6ef8c8843e6d5758eecc50cd7ce7ba34020b6e4c4'
TEMPORAL_VISUAL_APPROVAL_SHA256 = '6f267985c250ddcd8d181039276dff606d317b0e217d23627939b7aeecb49e65'


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='ascii')
    temporary.replace(path)


def prepared_record(output):
    record = json.loads((output / 'preparation.json').read_text())
    native_config = Path(record['libero_config_path'])
    if sha(native_config) != record['libero_config_sha256']:
        raise ValueError('Prepared native LIBERO configuration changed')
    os.environ['LIBERO_CONFIG_PATH'] = str(native_config.parent)
    return record


def device_batch(value):
    import torch
    if isinstance(value, torch.Tensor):
        return value.cuda()
    if isinstance(value, dict):
        return {key: device_batch(item) for key, item in value.items()}
    if isinstance(value, list):
        return [device_batch(item) for item in value]
    if isinstance(value, tuple):
        return tuple(device_batch(item) for item in value)
    return value


def gradient_groups(policy):
    import torch
    groups = {}
    for name, parameter in policy.named_parameters():
        key = '.'.join(name.split('.')[:2]) if name.startswith('obs_encoder.') else name.split('.')[0]
        group = groups.setdefault(key, dict(trainable=0, nonzero=0, finite=True))
        group['trainable'] += int(parameter.requires_grad)
        if parameter.grad is not None:
            group['finite'] &= bool(torch.isfinite(parameter.grad).all())
            group['nonzero'] += int(bool(parameter.grad.any()))
    return groups


def prepare(args):
    native_config = args.libero_config.resolve() / 'config.yaml'
    if not native_config.is_file():
        raise FileNotFoundError('Require the explicit native LIBERO catalogue configuration')
    os.environ['LIBERO_CONFIG_PATH'] = str(native_config.parent)
    from omegaconf import OmegaConf, open_dict
    from tsbpp.formal_training_protocol import load_official_protocol
    from tsbpp.joint_configuration import compose_joint_training_config
    from tsbpp.native_instantaneous_conditions import NativeInstantaneousConditionSupervision
    from tsbpp.causal_eval_replay import EvalCausalReplayContract
    if args.output.exists() or not 1 <= args.world_size <= 6:
        raise ValueError('Require a fresh full-scale run and one to six currently available GPUs')
    catalogue = OmegaConf.load(native_config)
    for key in ('assets', 'bddl_files', 'benchmark_root', 'datasets', 'init_states'):
        if not Path(catalogue[key]).is_dir():
            raise FileNotFoundError('Missing native LIBERO catalogue directory: ' + key)
    labels = NativeInstantaneousConditionSupervision(args.ontology, sha(args.ontology), approval_id=APPROVAL_ID)
    ontology = json.loads(args.ontology.read_text())
    source = json.loads(labels.source.path.read_text())
    if ontology['approval_evidence_sha256'] != APPROVAL_SHA256:
        raise ValueError('Require the actual full-scale user approval')
    selection_path = Path(source['selection_path'])
    if sha(selection_path) != source['selection_sha256']:
        raise ValueError('Label source selection changed')
    base_selection = json.loads(selection_path.read_text())
    selected = set(base_selection['train_episode_uids'] + base_selection['validation_episode_uids'])
    if (base_selection['suite'] != 'chain' or len(base_selection['task_uids']) != 311
            or set(labels.source.records) != selected):
        raise ValueError('Require complete selected Chain supervision, with unknown support retained')
    selection = base_selection
    if args.data_selection is not None:
        if args.data_selection_sha256 is None:
            raise ValueError('Recovery-augmented data selection requires its exact SHA256')
        from tsbpp.recovery_selection import load_recovery_augmented_selection
        selection = load_recovery_augmented_selection(
            args.data_selection, args.data_selection_sha256, base_selection=base_selection)
    EvalCausalReplayContract(args.eval_contract, expected_sha256=sha(args.eval_contract))
    official = load_official_protocol(args.bpp_root, 'chain')
    candidate = OmegaConf.load(args.method_config)
    joint_training = OmegaConf.to_container(candidate.joint_training, resolve=True)
    if 'visual_protocol' in joint_training and not args.temporal_visual:
        raise ValueError('A temporal visual configuration requires --temporal-visual and its approval receipt')
    if args.microbatch_size < 1:
        raise ValueError('Execution microbatch size must be positive')
    joint_training['microbatch_size'] = args.microbatch_size
    if args.temporal_visual:
        joint_training['visual_protocol'] = dict(name='episode-camera-view-temporally-consistent-v1',
            deduplicate=True, checkpoint_frames=args.visual_chunk_size)
    joint_data = OmegaConf.to_container(candidate.joint_data, resolve=True)
    approved_pairs = {}
    pair_config = None
    if args.equivalent_pairs is not None:
        if args.equivalent_pairs_sha256 is None or args.equivalent_pairs_approval_id is None:
            raise ValueError('Equivalent prompt pairs require exact SHA256 and approval/protocol ID')
        if sha(args.equivalent_pairs) != args.equivalent_pairs_sha256:
            raise ValueError('Equivalent prompt-pair manifest changed')
        from tsbpp.prompt_pair_supervision import EquivalentPromptPairManifest
        pairs = EquivalentPromptPairManifest(args.equivalent_pairs,
            args.equivalent_pairs_sha256, args.equivalent_pairs_approval_id)
        # Require both train and validation pair coverage so L_inv can be trained
        # and evaluated without silently changing the contract by split.
        pair_splits = {row['split'] for row in pairs.rows}
        if pair_splits != {'train', 'validation'}:
            raise ValueError('Equivalent prompt pairs must cover both train and validation roles')
        pair_config = dict(
            _target_='tsbpp.prompt_pair_supervision.EquivalentPromptPairManifest',
            path=str(args.equivalent_pairs),
            sha256=args.equivalent_pairs_sha256,
            approval_id=args.equivalent_pairs_approval_id)
        approved_pairs[args.equivalent_pairs_sha256] = args.equivalent_pairs_approval_id
    joint_data.update(supervision_mode='privileged_diagnostic', model_version=args.output.name,
        quality_provider=None, supervision_provider=None, pair_provider=pair_config)
    labels_config = dict(_target_='tsbpp.native_instantaneous_conditions.NativeInstantaneousConditionSupervision',
        manifest_path=str(args.ontology), expected_sha256=labels.sha256, approval_id=APPROVAL_ID)
    # CVPR R1 never selects an epoch from rollout success.  The final EMA
    # checkpoint is evaluated in a separate frozen final-evaluation pass.
    evaluation = None
    state = dict(from_state=None, stop_after_epoch=None, save_every=1, save_final=True, keep_last=1,
        storage_budget=dict(root='/data/guanchenhao/ts_bpp', total_bytes=400_000_000_000,
                            reserve_bytes=32_000_000_000),
        protocol=dict(
            selection_sha256=(args.data_selection_sha256 if args.data_selection is not None
                else sha(selection_path)),
            label_selection_sha256=sha(selection_path), label_sha256=labels.sha256,
            native_libero_config=dict(path=str(args.output / 'libero_config' / 'config.yaml'),
                sha256=sha(native_config)),
            causal_sidecar_sha256=selection['causal_sidecar_sha256'],
            official_config_tree_sha256=official.provenance['config_tree_sha256'],
            final_eval_causal_sidecar_path=str(args.eval_contract.resolve()),
            final_eval_causal_sidecar_sha256=sha(args.eval_contract),
            approval_id=APPROVAL_ID, approval_evidence_sha256=APPROVAL_SHA256,
            experiment_name=('TS-BPP(P-I) privileged recovery-augmented full-scale diagnostic'
                if args.data_selection is not None else
                'TS-BPP(P-I) privileged normal-data full-scale diagnostic'),
            data_selection_sha256=(args.data_selection_sha256 if args.data_selection is not None
                else sha(selection_path)),
            equivalent_prompt_pair_sha256=(None if args.equivalent_pairs is None
                else args.equivalent_pairs_sha256),
            equivalent_prompt_pair_approval_id=(None if args.equivalent_pairs is None
                else args.equivalent_pairs_approval_id)))
    if args.temporal_visual:
        state['protocol']['temporal_visual_approval_sha256'] = TEMPORAL_VISUAL_APPROVAL_SHA256
    if joint_data.get('visual_history') == 'sparse_reference_current':
        state['protocol'].update(
            training_organization='single_query_sparse_causal_v1',
            reorganization_approval_sha256=candidate.training_state.protocol.reorganization_approval_sha256,
            visual_evidence='causal_reference_plus_native_current2',
            locator_source='native_current')
    cfg = compose_joint_training_config(official, selection, run_name=args.output.name,
        encoder_config=OmegaConf.to_container(candidate.model.encoder_config, resolve=True),
        runtime_config=OmegaConf.to_container(candidate.model.runtime_config, resolve=True),
        loss_weights=OmegaConf.to_container(candidate.model.loss_weights, resolve=True), joint_data=joint_data,
        joint_training=joint_training, training_state=state,
        approved_sidecars={labels.sha256: APPROVAL_ID}, approved_prompt_pairs=approved_pairs,
        loss_supervision_provider=labels_config, joint_evaluation=evaluation, workers=args.loader_workers)
    with open_dict(cfg):
        cfg.logging.mode = 'disabled'
        cfg.training.rollout_every = -1
        cfg.checkpoint.topk.monitor_key = 'val_loss'
        cfg.checkpoint.topk.mode = 'min'
        cfg.checkpoint.topk.k = 0
        cfg.checkpoint.topk.format_str = 'epoch={epoch:04d}-val_loss={val_loss:.6f}.ckpt'
        cfg.checkpoint.save_train_loss_ckpt_every = None
        cfg.checkpoint.save_last_ckpt = False
        cfg.checkpoint.save_last_snapshot = False
        cfg.task.dataset.cache_dir = str(args.output / 'forbidden_replay_cache')
        cfg.training.seed = 0
        if args.loader_workers > 0:
            cfg.dataloader.prefetch_factor = 1
            cfg.val_dataloader.prefetch_factor = 1
            cfg.dataloader.multiprocessing_context = 'spawn'
            cfg.val_dataloader.multiprocessing_context = 'spawn'
    if (cfg.training.num_epochs != 7 or cfg.training.max_train_steps is not None
            or cfg.training.rollout_every != -1 or not cfg.training.use_ema
            or cfg.checkpoint.topk.monitor_key != 'val_loss'
            or cfg.checkpoint.topk.mode != 'min' or cfg.checkpoint.topk.k != 0):
        raise ValueError('CVPR R1 must use Chain7 and fixed final-epoch EMA with no epoch selection')
    code = Path(__file__).resolve().parents[1]
    frozen = code / 'run_sources' / args.output.name
    frozen.mkdir(parents=True, exist_ok=False)
    shutil.copytree(code / 'implementation/tsbpp', frozen / 'implementation/tsbpp',
        ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    (frozen / 'tools').mkdir()
    shutil.copy2(__file__, frozen / 'tools' / Path(__file__).name)
    receipts = {str(path.relative_to(frozen)): sha(path) for path in sorted(frozen.rglob('*.py'))}
    with open_dict(cfg.training_state.protocol):
        cfg.training_state.protocol.implementation_files = receipts
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'libero_config').mkdir()
    shutil.copyfile(native_config, args.output / 'libero_config' / 'config.yaml')
    OmegaConf.save(cfg, args.output / 'resolved_config.yaml')
    save_json(args.output / 'selection.json', selection)
    save_json(args.output / 'preparation.json', dict(status='prepared_not_optimizer_started',
        source_root=str(frozen), bpp_root=str(args.bpp_root), config_sha256=sha(args.output / 'resolved_config.yaml'),
        world_size=args.world_size, epochs=7, tasks=311,
        train_episodes=len(selection['train_episode_uids']) + len(selection.get('additional_train_episode_uids', [])),
        validation_episodes=len(selection['validation_episode_uids']) + len(selection.get('additional_val_episode_uids', [])),
        created_utc=datetime.now(timezone.utc).isoformat(), label_sha256=labels.sha256,
        libero_config_path=str(args.output / 'libero_config' / 'config.yaml'),
        libero_config_sha256=sha(native_config),
        name='TS-BPP(P-I)', final_W_method=False, P_inference_inputs=False,
        checkpoint_policy='fixed_final_epoch_ema', epoch_selection_metric=None,
        test_used_for_epoch_selection=False, validation_recovery_used_for_epoch_selection=False,
        recovery_trained=(args.data_selection is not None),
        recovery_query_episodes=len(selection.get('additional_train_episode_uids', [])),
        requirement_realization_invariance=(args.equivalent_pairs is not None),
        calibrated_runtime='fit_existing_thresholds_on_exact_evaluated_EMA_VAL; undefined_stays_explicit',
        differences=dict(supervision='extra_offline_native_predicates', unroll=joint_data['unroll_steps'],
            execution_query_microbatch=joint_training['microbatch_size'],
            temporal_visual_protocol=joint_training.get('visual_protocol'),
            visual_evidence=joint_data.get('visual_history', 'dense'),
            locator_source=candidate.model.encoder_config.get('locator_source', 'history'),
            loader_workers_per_rank=args.loader_workers,
            loader_prefetch_factor=1 if args.loader_workers > 0 else None,
            loader_process_context='spawn' if args.loader_workers > 0 else None,
            inference='structured_causal_runtime', action_MSE_hook='disabled_without_native_TS_context',
            baseline_world_size=6, current_world_size=args.world_size,
            current_native_scaled_lr=cfg.optimizer.lr * args.world_size,
            baseline_native_scaled_lr=cfg.optimizer.lr * 6,
            current_nominal_global_query_batch=cfg.dataloader.batch_size * args.world_size,
            baseline_nominal_global_query_batch=cfg.dataloader.batch_size * 6,
            same_world_size_auxiliary_control_required=args.world_size != 6,
            equivalent_prompt_pairs=(None if args.equivalent_pairs is None else
                dict(path=str(args.equivalent_pairs), sha256=args.equivalent_pairs_sha256,
                     approval_id=args.equivalent_pairs_approval_id)))))
    print(json.dumps(dict(status='prepared_not_optimizer_started', output=str(args.output),
        frozen_source=str(frozen), epochs=7, world_size=args.world_size)), flush=True)


def worker(args):
    record = prepared_record(args.output)
    native_config = Path(record['libero_config_path'])
    import hydra
    import torch
    from omegaconf import OmegaConf
    config = args.output / 'resolved_config.yaml'
    if sha(config) != record['config_sha256'] or int(os.environ.get('WORLD_SIZE', '1')) != record['world_size']:
        raise ValueError('Prepared configuration or declared world size differs')
    cfg = OmegaConf.load(config)
    bound = cfg.training_state.protocol.native_libero_config
    if str(native_config) != bound.path or sha(native_config) != bound.sha256:
        raise ValueError('LIBERO catalogue differs from the training-state protocol')
    frozen = Path(record['source_root'])
    for relative, expected in cfg.training_state.protocol.implementation_files.items():
        if sha(frozen / relative) != expected:
            raise ValueError('Frozen full-scale training source changed')
    if args.resume_state is not None:
        cfg.training_state.from_state = str(args.resume_state)
    torch.set_num_threads(4)
    rank = int(os.environ.get('RANK', '0'))
    progress = args.output / f'progress.rank{rank}.json'
    status = dict(status='initializing_full_training', pid=os.getpid(), rank=rank,
        world_size=record['world_size'], epochs=7, completed_epochs=0, optimizer_steps=0,
        started_utc=datetime.now(timezone.utc).isoformat())
    save_json(progress, status)
    workspace = None
    try:
        workspace = hydra.utils.get_class(cfg._target_)(cfg, output_dir=str(args.output))
        workspace.run()
        if workspace.epoch != 7:
            raise RuntimeError('Full workspace returned before completing all seven epochs')
        status.update(status='complete_7_epochs', completed_epochs=workspace.epoch,
            optimizer_steps=workspace.num_grad_steps, finished_utc=datetime.now(timezone.utc).isoformat())
    except Exception as error:
        status.update(status='failed', error_type=type(error).__name__, error=str(error))
        raise
    finally:
        if workspace is not None:
            status.update(completed_epochs=workspace.epoch,
                optimizer_steps=getattr(workspace, 'num_grad_steps', 0))
        save_json(progress, status)


def interface(args):
    preparation = prepared_record(args.output)
    if args.gpu is None or args.normalizer is None or args.normalizer_sha256 is None:
        raise ValueError('Interface requires an idle GPU and exact TRAIN-only normalizer receipt')
    usage = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.used,utilization.gpu',
        '--format=csv,noheader,nounits'], check=True, capture_output=True, text=True)
    devices = {int(row.split(',')[0]): tuple(int(value.strip()) for value in row.split(',')[1:])
               for row in usage.stdout.splitlines()}
    if args.gpu not in devices or devices[args.gpu] != (0, 0):
        raise ValueError('The requested physical GPU is no longer idle')
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    import hydra
    import pickle
    import torch
    from omegaconf import OmegaConf
    from tsbpp.canonical_joint_batch import QueryStart
    torch.set_num_threads(4)
    if sha(args.normalizer) != args.normalizer_sha256:
        raise ValueError('TRAIN-only normalizer differs from its exact source receipt')
    config = args.output / 'resolved_config.yaml'
    if sha(config) != preparation['config_sha256']:
        raise ValueError('Prepared configuration changed before its actual interface check')
    cfg = OmegaConf.load(config)
    workspace = hydra.utils.get_class(cfg._target_)(cfg, output_dir=str(args.output))
    policy = workspace.model
    with args.normalizer.open('rb') as stream:
        policy.set_normalizer(pickle.load(stream))
    policy.cuda().train()
    dataset = hydra.utils.instantiate(cfg.task.dataset)
    try:
        adapter = workspace._adapter(dataset)
        selection = json.loads((args.output / 'selection.json').read_text())
        task = selection['task_uids'][310]
        uids = [uid for uid in selection['train_episode_uids'] if uid.startswith(task + '::')]
        prompt = next(uid for uid in uids if uid.endswith('::demo_42'))
        queries = [uid for uid in uids if uid != prompt][:2]
        labels = policy.loss_supervision_provider
        starts = [len(labels.source.arrays[queries[0]]['observation_time']) - 2, 30]
        batch = device_batch(adapter.build_batch(prompt, [QueryStart(uid, start)
            for uid, start in zip(queries, starts)]))
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss = policy(batch)
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite full-scale native multi-step interface loss')
        loss.backward()
        gradients = gradient_groups(policy)
        if not all(group['finite'] for group in gradients.values()):
            raise RuntimeError('Nonfinite full-scale native multi-step interface gradients')
        report = policy.get_training_report()
        if report['valid_action_steps'] < 1 or gradients['model']['nonzero'] < 1:
            raise RuntimeError('The native action branch has no actual supported gradient')
        receipt = dict(status='single_real_multistep_interface_passed', optimizer_steps=0,
            full_training_started=False, config_sha256=sha(config), label_sha256=labels.sha256,
            normalizer_sha256=args.normalizer_sha256, gpu=args.gpu, prompt_uid=prompt,
            query_uids=queries, query_starts=starts, training_report=report, gradient_groups=gradients,
            parameter_count=sum(parameter.numel() for parameter in policy.parameters()),
            scope='one_existing_multigoal_batch; not full_batch_memory_or_mechanism_or_task_success')
        save_json(args.output / 'single_interface.json', receipt)
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        figure, axes = plt.subplots(1, 2, figsize=(11, 4))
        axes[0].bar(list(report['losses']), list(report['losses'].values()))
        axes[0].set(title='Actual zero-update native multi-goal batch', ylabel='Raw objective loss')
        names = ('boundary', 'locator', 'match', 'invariance')
        coverage = [sum(step['supervision_weight_sums'][name] for step in report['steps']) for name in names]
        axes[1].bar(names, coverage)
        axes[1].set(title='Actual supported supervision; unknown stays masked', ylabel='Effective loss weight')
        figure.tight_layout()
        figure.savefig(args.output / 'single_interface.png', dpi=140)
        plt.close(figure)
        print(json.dumps(dict(status=receipt['status'], optimizer_steps=0,
            losses=report['losses'], coverage=dict(zip(names, coverage)))), flush=True)
    finally:
        dataset.replay_buffer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('prepare', 'interface', 'worker'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--ontology', type=Path)
    parser.add_argument('--eval-contract', type=Path)
    parser.add_argument('--method-config', type=Path)
    parser.add_argument('--bpp-root', type=Path)
    parser.add_argument('--libero-config', type=Path)
    parser.add_argument('--world-size', type=int)
    parser.add_argument('--microbatch-size', type=int, default=1,
                        help='Internal query grouping only; native logical batch and optimizer cadence stay fixed')
    parser.add_argument('--resume-state', type=Path)
    parser.add_argument('--gpu', type=int)
    parser.add_argument('--normalizer', type=Path)
    parser.add_argument('--normalizer-sha256')
    parser.add_argument('--temporal-visual', action='store_true')
    parser.add_argument('--visual-chunk-size', type=int, default=64)
    parser.add_argument('--loader-workers', type=int, default=0,
                        help='Background readers per rank; workers use the native four-thread image resize')
    parser.add_argument('--equivalent-pairs', type=Path,
                        help='Approved same-task successful-prompt pair manifest for L_inv')
    parser.add_argument('--equivalent-pairs-sha256')
    parser.add_argument('--equivalent-pairs-approval-id')
    parser.add_argument('--data-selection', type=Path,
                        help='Optional hash-pinned recovery-augmented selection shared with BPP controls')
    parser.add_argument('--data-selection-sha256')
    args = parser.parse_args()
    if args.mode == 'prepare' and any(value is None for value in
            (args.ontology, args.eval_contract, args.method_config, args.bpp_root, args.world_size, args.libero_config)):
        parser.error('Preparation requires complete label, evaluation, method, native and world-size inputs')
    {'prepare': prepare, 'interface': interface, 'worker': worker}[args.mode](args)


if __name__ == '__main__':
    main()
