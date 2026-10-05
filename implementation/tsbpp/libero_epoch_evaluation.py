"""Actual LIBERO task evaluation for the TS training lifecycle.

Task ordering, initial states, prompt cycling and score aggregation follow BPP.
The TS runner owns causal histories and execution state. TEST prompts are read
through the evaluation-only time contract and never enter a training dataset.
"""
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import replace
from functools import partial
import hashlib
import json
import os
from pathlib import Path

import h5py
import hydra
import numpy as np
import torch
import robomimic.utils.file_utils as FileUtils
from libero.libero import get_libero_path
from libero.libero.benchmark import get_benchmark_dict
from omegaconf import OmegaConf

from behavior_prompting.train_network.dataset.libero_replay_image_dataset import LiberoReplayImageDataset
from behavior_prompting.train_network.utils.libero_util import hdf5_to_bddl, hdf5_to_task
from behavior_prompting.train_network.utils.load_env import aggregate_metrics
from .canonical_joint_batch import build_canonical_prompt
from .canonical_joint_batch import CanonicalJointBatchAdapter
from .canonical_libero_dataset import replay_options_from_shape_meta
from .causal_eval_replay import EvalCausalReplayContract
from .hdf5_replay import Hdf5ReplayView, episode_refs_from_manifests
from .libero_joint_runner import (LiberoJointRunner, LiberoTrial, ReviewedPrompt,
                                  create_native_environment, POLICY_KEYS)
from .structured_obs_encoder import PromptCacheKey
from .joint_task_batching import JointValidationDataset
from .runtime_calibration import fit_runtime_thresholds, collect_runtime_calibration_rows


def ordered_task_paths(refs, splits, filters, limit=None):
    """Native sorted split/file ordering, interleaved before task limits."""
    paths = sorted({ref.path for ref in refs})
    groups = defaultdict(list)
    for path in paths:
        item = Path(path)
        if item.parent.name not in splits:
            continue
        if filters and item.stem not in filters and item.stem.replace('_demo', '') not in filters:
            continue
        groups[item.parent.name].append(path)
    if filters and sum(map(len, groups.values())) != len(filters):
        raise ValueError('Evaluation catalogue differs from native file filters')
    result = []
    for index in range(max(map(len, groups.values()), default=0)):
        result.extend(groups[split][index] for split in sorted(groups) if index < len(groups[split]))
    return result if limit is None else result[:limit]


def task_trial_counts(settings, *, seen):
    n_train, n_test = int(settings.n_train), int(settings.n_test)
    train_vis, test_vis = int(settings.n_train_vis), int(settings.n_test_vis)
    if not seen:
        n_test += n_train
        test_vis += train_vis
        n_train, train_vis = 0, 0
        if settings.unseen_max_n is not None:
            n_test = min(n_test, int(settings.unseen_max_n))
    if n_train < 0 or n_test < 0 or n_train + n_test < 1:
        raise ValueError('Require a nonempty native trial plan')
    slots = n_train + n_test if settings.n_envs is None else min(int(settings.n_envs), n_train + n_test)
    if slots < 1:
        raise ValueError('Require a positive native prompt slot count')
    return n_train, n_test, min(train_vis, n_train), min(test_vis, n_test), slots


def task_scores(report, train_count, *, prefix):
    """Every planned trial stays in its split denominator, including errors."""
    trials = report['trials']
    if len(trials) != report['planned_trials']:
        raise ValueError('Incomplete evaluation result denominator')
    result = {}
    for split, rows in (('train', trials[:train_count]), ('test', trials[train_count:])):
        if rows:
            rewards = [0. if row['native_max_reward'] is None else float(row['native_max_reward']) for row in rows]
            result[f'mean_score/{split}/{prefix}'] = float(np.mean(rewards))
    return result


def _to_device(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: _to_device(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_device(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_to_device(item, device) for item in value)
    return value


def native_observation_clock(env):
    return float(env.sim.data.time)


def native_episode_order(refs):
    """The original LIBERO reader enumerates demos by their numeric index."""
    return tuple(sorted(refs, key=lambda ref: (ref.path, int(ref.demo_key[5:]))))


def policy_state_sha256(policy):
    """Bind tensor values and native training-split metadata deterministically."""
    state = policy.state_dict()
    digest = hashlib.sha256()

    def update(value):
        digest.update(len(value).to_bytes(8, 'big'))
        digest.update(value)

    update(json.dumps(getattr(state, '_metadata', {}), sort_keys=True,
        allow_nan=False, separators=(',', ':')).encode('utf8'))
    for name, value in sorted(state.items()):
        update(name.encode('utf8'))
        if isinstance(value, torch.Tensor):
            update(json.dumps(['tensor', str(value.dtype), list(value.shape)]).encode('ascii'))
            update(value.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes())
        else:
            update(b'json')
            update(json.dumps(value, sort_keys=True, allow_nan=False,
                separators=(',', ':')).encode('utf8'))
    return digest.hexdigest()


def validate_native_catalogue(paths, settings):
    """Reject catalogue and initial-state errors before any optimizer update."""
    records = []
    for group, selected in paths.items():
        n_test = task_trial_counts(settings, seen=group == 'seen')[1]
        for path in selected:
            task = hdf5_to_task(path)
            bddl = Path(hdf5_to_bddl(path))
            initial = Path(get_libero_path('init_states')) / task.problem_folder / task.init_states_file
            if not bddl.is_file() or not initial.is_file():
                raise FileNotFoundError('Missing native task assets: ' + str(path))
            states = torch.load(initial, map_location='cpu', weights_only=False)
            if len(states) < n_test:
                raise ValueError('Native test count exceeds initial states: ' + str(path))
            records.append(dict(group=group, path=str(path), split=task.problem_folder,
                task=task.name, bddl=str(bddl), initial_states=str(initial), available_initial_states=len(states)))
    return records


class LiberoEpochEvaluation:
    def __init__(self, *, cfg, output_dir, dataset, accelerator,
                 eval_causal_sidecar_manifest, eval_causal_sidecar_sha256,
                 quality_checker, quality_checker_id):
        if not quality_checker_id or quality_checker is None:
            raise ValueError('Actual TS evaluation requires observation-only quality checks')
        self.checker = hydra.utils.instantiate(quality_checker)
        if not callable(self.checker):
            raise TypeError('Quality checker must be callable')
        self.cfg, self.output = cfg, Path(output_dir)
        self.accelerator = accelerator
        self.checker_id = quality_checker_id
        self.train_contract = dataset.replay_buffer.causal_contract
        self.eval_contract = EvalCausalReplayContract(eval_causal_sidecar_manifest,
                                                    expected_sha256=eval_causal_sidecar_sha256)
        self.seen_refs = dataset._experiment_refs
        self.unseen_refs = native_episode_order(episode_refs_from_manifests(
            [item['manifest_path'] for item in self.eval_contract.tasks.values()]))
        settings = cfg.task.env_runner
        self.paths = {
            'seen': ordered_task_paths(self.seen_refs, settings.dataset_splits,
                settings.include_file_filters, cfg.task.train_rollout_max_tasks) if settings.eval_seen else [],
            'unseen': ordered_task_paths(self.unseen_refs, settings.unseen_dataset_splits,
                settings.unseen_include_file_filters, cfg.task.unseen_rollout_max_tasks) if settings.eval_unseen else []}
        if not self.paths['unseen']:
            raise ValueError('Native unseen success selection requires held-out tasks')
        self.native_catalogue = validate_native_catalogue(self.paths, settings)
        for path in self.paths['unseen']:
            self.eval_contract.validate_task_episodes(ref for ref in self.unseen_refs if ref.path == path)
        self.dataset_shape = OmegaConf.create(OmegaConf.to_container(cfg.task.shape_meta, resolve=True))
        self.shape = OmegaConf.to_container(self.dataset_shape, resolve=True)
        self.active_shape = {**self.shape, 'obs': {key: self.shape['obs'][key] for key in POLICY_KEYS}}
        validation = dataset.get_validation_dataset()
        clock = hydra.utils.instantiate(cfg.joint_data.clock_provider, dataset=validation)
        pair_provider = (None if cfg.joint_data.pair_provider is None else
                         hydra.utils.instantiate(cfg.joint_data.pair_provider))
        adapter = CanonicalJointBatchAdapter(validation, clock_provider=clock,
            quality_provider=None, supervision_provider=None, pair_provider=pair_provider,
            model_version='epoch_EMA_VAL_calibration', unroll_steps=cfg.joint_data.unroll_steps,
            history_size=cfg.joint_data.history_size, max_history_seconds=cfg.joint_data.max_history_seconds,
            query_stride=cfg.joint_data.query_stride, supervision_mode=cfg.joint_data.supervision_mode,
            visual_history=cfg.joint_data.get('visual_history', 'dense'))
        self.calibration_data = JointValidationDataset(adapter, batch_size=cfg.val_dataloader.batch_size, seed=0)
        plans = self.calibration_data.plans
        self.calibration_indices = sorted(range(len(plans)), key=lambda index: hashlib.sha256(
            (str(plans[index][0]) + ':' + ','.join(map(str, plans[index][1]))).encode('ascii')).hexdigest())
        if cfg.training.max_val_steps is not None:
            self.calibration_indices = self.calibration_indices[:int(cfg.training.max_val_steps)]
        self.last_calibration = None

    def _calibrate(self, policy, epoch, rank, world):
        reports = []
        precision = self.cfg.training.mixed_precision
        def autocast():
            if precision == 'no':
                return nullcontext()
            if precision not in {'bf16', 'fp16'}:
                raise ValueError('Require the native declared evaluation precision')
            return torch.autocast(policy.device.type, dtype=torch.bfloat16 if precision == 'bf16' else torch.float16)
        from .logical_batch_gradients import evaluate_joint_logical_batch
        for index in self.calibration_indices[rank::world]:
            batch = _to_device(self.calibration_data[index], policy.device)
            result = evaluate_joint_logical_batch(policy, policy, batch,
                microbatch_size=self.cfg.joint_training.validation_microbatch_size, autocast=autocast)
            reports.extend(result['microbatch_reports'])
        if world > 1:
            gathered = [None] * world
            torch.distributed.all_gather_object(gathered, reports)
            reports = [report for part in gathered for report in part]
        raw_calibration = collect_runtime_calibration_rows(reports)
        result = fit_runtime_thresholds(reports)
        if policy.supervision_mode == 'weak_progress':
            label_source_sha256 = self.cfg.training_state.protocol.equivalent_prompt_pair_sha256
            calibration_target_source = 'learned_CRPA_VAL_soft_targets_no_simulator_predicate'
        else:
            provider = policy.loss_supervision_provider
            if provider is None:
                raise ValueError('Non-CRPA runtime calibration requires its explicit label provider')
            label_source_sha256 = provider.sha256
            calibration_target_source = 'explicit_loss_supervision_provider'
        result.update(epoch=epoch, evaluated_weights_sha256=policy_state_sha256(policy),
            weights='complete_model_EMA' if self.cfg.training.use_ema else 'raw',
            source_role='val', label_source_sha256=label_source_sha256,
            calibration_target_source=calibration_target_source,
            calibration_batches=len(self.calibration_indices),
            calibration_selection='fixed_seed0_validation_plans_sorted_by_SHA256_then_native_max_val_steps',
            sensor_quality='numeric_range_clock_integrity_not_certified_semantic_visibility',
            physical_recoverability='unverified', rollback_support='not_certified')
        if result['settings']:
            policy.runtime_config = replace(policy.runtime_config, **result['settings'])
        result['runtime_settings'] = vars(policy.runtime_config)
        self.last_calibration = result
        if rank == 0:
            directory = self.output / 'evaluation' / f'epoch_{epoch:06d}'
            directory.mkdir(parents=True, exist_ok=True)
            (directory / 'VAL_runtime_calibration.json').write_text(
                json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='ascii')
        return result

    @torch.no_grad()
    def run(self, policy, *, epoch, enable_expensive_vis, max_tasks, init_runner_kwargs):
        if policy.training:
            raise ValueError('Evaluate the actual epoch policy in eval mode')
        rank = self.accelerator.process_index if self.accelerator is not None else 0
        world = self.accelerator.num_processes if self.accelerator is not None else 1
        calibration = self._calibrate(policy, epoch, rank, world)
        # A detector that has no discriminative validation operating point is
        # not silently replaced by stale/default thresholds.  Such a checkpoint
        # is non-deployable under the committed-progress contract, so its
        # planned closed-loop task score is conservatively zero rather than a
        # rollout under an arbitrary fallback gate.  Training may continue and
        # later epochs can become deployable.
        if calibration['status'] != 'deployable':
            log = {
                'seen_train_mean_score': 0.0,
                'seen_test_mean_score': 0.0,
                'unseen_test_mean_score': 0.0,
                'runtime_calibration_deployable': 0.0,
            }
            directory = self.output / 'evaluation' / f'epoch_{epoch:06d}'
            directory.mkdir(parents=True, exist_ok=True)
            (directory / f'metrics_rank{rank}.json').write_text(
                json.dumps(log, indent=2, allow_nan=False) + '\n', encoding='ascii')
            return log
        settings = OmegaConf.merge(self.cfg.task.env_runner, init_runner_kwargs or {})
        log = {'runtime_calibration_deployable': 1.0}
        for group in ('seen', 'unseen'):
            selected = self.paths[group] if max_tasks is None else self.paths[group][:max_tasks]
            selected = selected[rank::world]
            task_log = {}
            for path in selected:
                task_log.update(self._task(policy, path, group=group, settings=settings,
                    epoch=epoch, rank=rank, enable_expensive_vis=enable_expensive_vis))
            merged = aggregate_metrics(task_log, self.accelerator, list(get_benchmark_dict().keys()))
            for split in ('train', 'test'):
                key = f'mean_scores/{split}/all'
                if key in merged:
                    log[f'{group}_{split}_mean_score'] = merged[key]
            log.update({f'{group}/{key}': value for key, value in merged.items()})
        directory = self.output / 'evaluation' / f'epoch_{epoch:06d}'
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f'metrics_rank{rank}.json').write_text(
            json.dumps(log, indent=2, allow_nan=False) + '\n', encoding='ascii')
        return log

    def _task(self, policy, path, *, group, settings, epoch, rank, enable_expensive_vis):
        seen = group == 'seen'
        refs = native_episode_order(ref for ref in (self.seen_refs if seen else self.unseen_refs) if ref.path == path)
        task_uids = {ref.task_uid for ref in refs}
        if len(task_uids) != 1:
            raise ValueError('One physical task must have one canonical identity')
        task_uid = next(iter(task_uids))
        contract = self.train_contract if seen else self.eval_contract
        if not seen:
            contract.validate_task_episodes(refs)
        role = 'train' if seen else 'test'
        replay = Hdf5ReplayView(refs, roles=(role,), task_uids=(task_uid,),
            **replay_options_from_shape_meta(self.shape), time_protocol='r1_post_action', causal_contract=contract)
        try:
            prompt_dataset = LiberoReplayImageDataset(shape_meta=self.dataset_shape, dataset_splits=[Path(path).parent.name],
                dataset_name=Path(path).parent.name, replay_buffer=replay, action_padding=False,
                use_cache=False, overwrite_cache=False, cache_dir=settings.cache_dir,
                seed=0, val_ratio=0, sample_type='task', only_prompt=True, max_segments=-1,
                name_suffix=Path(path).stem, include_file_filters=[Path(path).stem])
            sampler = prompt_dataset.sampler
            prompt_positions = sampler.task_to_episode_idxs[np.asarray(sampler.prompt_indices, dtype=np.int64)]
            prompt_uids = [replay.episodes[int(position)].episode_uid for position in prompt_positions]
            if not prompt_uids:
                raise ValueError('The native prompt pool is empty')
            counts = task_trial_counts(settings, seen=seen)
            n_train, n_test, train_vis, test_vis, slots = counts
            prompts = {}
            for uid in dict.fromkeys(prompt_uids[index % len(prompt_uids)] for index in range(slots)):
                ref = next(ref for ref in replay.episodes if ref.episode_uid == uid)
                record = contract.validate_episode(ref)
                indices = record
                with h5py.File(path, 'r') as handle:
                    times = np.asarray(handle[f'data/{ref.demo_key}/states'][:, 0])
                if not np.isfinite(times).all() or not np.allclose(np.diff(times), .05, atol=1e-8, rtol=0):
                    raise ValueError('Actual prompt source clock differs from reviewed 20Hz ordering')
                clock = dict(obs_time=times + .05, action_time=times,
                    execution_valid=np.ones(ref.length, dtype=bool), manual_reset=np.zeros(ref.length, dtype=bool))
                payload = build_canonical_prompt(replay, uid, clock, indices,
                    rgb_keys=tuple(key for key in replay.rgb_keys if key in POLICY_KEYS), obs_keys=POLICY_KEYS)
                encoding = policy.encode_training_prompt(_to_device(payload, policy.device))
                key = PromptCacheKey(uid, f'epoch_{epoch}_evaluated_weights',
                    'run_fixed_training_normalizer', json.dumps(self.cfg.model.encoder_config, sort_keys=True,
                        default=str))
                prompts[uid] = ReviewedPrompt(encoding, key, record.source['canonical_sha256_recorded'],
                    contract.sha256, ref.length, ref.length, role, contract.manifest_path)
            task = hdf5_to_task(path)
            states = torch.load(Path(get_libero_path('init_states')) / task.problem_folder / task.init_states_file,
                                weights_only=False)
            if n_test > len(states):
                raise ValueError('Native test count exceeds benchmark initial states')
            initial = []
            with h5py.File(path, 'r') as handle:
                demos = sorted(int(name[5:]) for name in handle['data'])
                for index in range(n_train):
                    demo = demos[(int(settings.get('train_start_idx', 0)) + index) % len(demos)]
                    initial.append((f'train_{index:04d}', demo, np.asarray(handle[f'data/demo_{demo}/states'][0])))
            initial.extend((f'test_{index:04d}', index, np.asarray(states[index])) for index in range(n_test))
            trials = [LiberoTrial(uid, task.name, Path(path).parent.name, 'test', source_index, state,
                prompts[prompt_uids[(index % slots) % len(prompt_uids)]])
                for index, (uid, source_index, state) in enumerate(initial)]
            visual = {f'train_{index:04d}' for index in range(train_vis)}
            visual.update(f'test_{index:04d}' for index in range(test_vis))
            metadata = FileUtils.get_env_metadata_from_dataset(path)['env_kwargs']
            visible = os.environ.get('CUDA_VISIBLE_DEVICES')
            device_id = int(visible.split(',')[policy.device.index or 0]) if visible else (policy.device.index or 0)
            factory = partial(create_native_environment, bddl_file_name=hdf5_to_bddl(path),
                action_rep=self.shape['action']['rep'], camera_heights=metadata['camera_heights'],
                camera_widths=metadata['camera_widths'], render_gpu_device_id=device_id,
                render_size=settings.render_size)
            runner = LiberoJointRunner(policy, shape_meta=self.active_shape, env_factory=lambda trial: factory(),
                observation_clock=native_observation_clock, clock_id='mujoco_sim_data_time',
                quality_checker=self.checker, quality_checker_id=self.checker_id,
                exec_action_horizon=int(settings.exec_action_horizon), max_steps=int(settings.max_steps),
                history_steps=int(self.cfg.joint_data.history_size),
                history_seconds=float(self.cfg.joint_data.max_history_seconds))
            folder = self.output / 'evaluation' / f'epoch_{epoch:06d}' / f'rank{rank}' / group
            folder = folder / hashlib.sha256(task_uid.encode('utf8')).hexdigest()[:16]
            report = runner.run(trials, folder, rgb_trace_trials=visual)
            prefix = f'{Path(path).parent.name}/{Path(hdf5_to_bddl(path)).stem}_'
            return task_scores(report, n_train, prefix=prefix)
        finally:
            replay.close()
