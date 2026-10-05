"""Causal TS batches inside the complete BPP training lifecycle.

Optimizer, schedule, EMA, checkpoint and resume handling use the native-derived
workspace. This class changes batch factories and logical-batch backward only.
It does not supply semantic labels, certify calibration, or claim benchmark
readiness. A reviewed clock provider is required; quality and label providers
remain explicit. Native BPP rollout/action-MSE readers cannot consume TS causal
contexts and are refused until their TS runner integration is supplied.
"""
import hashlib
import json
import os
from pathlib import Path

import hydra
import torch
from torch.utils.data import Subset
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs
from accelerate.data_loader import prepare_data_loader

from .canonical_joint_batch import CanonicalJointBatchAdapter
from .epoch_resume import EpochResumeMixin
from .joint_task_batching import JointBatchedByTaskDataset, JointValidationDataset, take_single_joint_batch
from .logical_batch_gradients import backward_joint_logical_batch, evaluate_joint_logical_batch
from .native_training_workspace import TrainPolicyWorkspace
from .structured_training import JointStructuredDiffusionPolicy


def initialize_joint_loader_worker(worker_id):
    """Use the same native image-resize threading as the training processes."""
    torch.set_num_threads(4)


def joint_execution_source_receipt():
    """Bind the complete executed TS package, including the lifecycle fork."""
    root = Path(__file__).resolve().parent
    return dict(schema='tsbpp-executed-package-1', files={str(path.relative_to(root)).replace('\\', '/'):
        hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(root.rglob('*.py'))})


def _gradient_coverage(policy):
    result = {}
    for name, parameter in policy.named_parameters():
        module = '.'.join(name.split('.')[:2]) if name.startswith('obs_encoder.') else name.split('.')[0]
        item = result.setdefault(module, dict(trainable=0, finite=True, nonzero=0))
        item['trainable'] += int(parameter.requires_grad)
        if parameter.grad is not None:
            item['finite'] &= bool(torch.isfinite(parameter.grad).all())
            item['nonzero'] += int(bool(parameter.grad.any()))
    return result


def _effect_gradient_diagnostics(policy, *, detailed=False):
    """Summarize effect-verifier/evidence gradients after the real logical backward."""
    prefixes = ('obs_encoder.verifier.', 'obs_encoder.evidence_encoder.')
    summary, details = {}, {}
    for prefix in prefixes:
        rows, trainable, nonzero = [], 0, 0
        squared, maximum, finite = 0.0, 0.0, True
        for name, parameter in policy.named_parameters():
            if not name.startswith(prefix) or not parameter.requires_grad:
                continue
            trainable += 1
            gradient = parameter.grad
            present, norm = gradient is not None, 0.0
            if present:
                finite &= bool(torch.isfinite(gradient).all())
                if torch.isfinite(gradient).all():
                    value = gradient.detach().float()
                    norm = float(value.norm())
                    squared += norm * norm
                    maximum = max(maximum, float(value.abs().max()))
                    nonzero += int(norm > 0)
            if detailed:
                rows.append(dict(name=name, grad_present=present, grad_l2=norm))
        summary[prefix[:-1]] = dict(trainable=trainable, nonzero=nonzero,
                                   finite=finite, grad_l2=squared ** .5,
                                   grad_abs_max=maximum)
        if detailed:
            details[prefix[:-1]] = rows
    return dict(summary=summary, parameters=details if detailed else None)


class JointTrainPolicyWorkspace(TrainPolicyWorkspace):
    include_keys = TrainPolicyWorkspace.include_keys + ['inference_runtime_state']
    def __init__(self, cfg, output_dir=None):
        super().__init__(cfg, output_dir=output_dir)
        if cfg.training_state.protocol.get('executed_ts_package') != joint_execution_source_receipt():
            raise ValueError('Executed TS package does not match the prepared source receipt')
        if not isinstance(self.model, JointStructuredDiffusionPolicy):
            raise TypeError('Joint workspace requires JointStructuredDiffusionPolicy')
        if (cfg.training.gradient_accumulate_every != 1
                or not cfg.training.group_dataloader_by_task.enabled
                or cfg.training.max_train_steps is not None
                or cfg.training.freeze_encoder or cfg.training.repeat_dataset_n_times != 1):
            raise ValueError('Require full native task epochs, accumulation=1, no frozen encoder or repetition')
        if cfg.training.sample_every != -1:
            raise ValueError('Native BPP action-MSE evaluation lacks TS causal contexts')
        if cfg.training.rollout_every != -1 and cfg.get('joint_evaluation') is None:
            raise ValueError('TS rollout requires the explicit TS evaluation runner')
        if any(cfg[name].get('persistent_workers', False) for name in ('dataloader', 'val_dataloader')):
            raise ValueError('Joint epoch factories require nonpersistent workers')
        if any(type(cfg.joint_training[name]) is not int or cfg.joint_training[name] < 1
               for name in ('microbatch_size', 'validation_microbatch_size')):
            raise ValueError('Require positive logical-batch microbatch sizes')
        self._last_joint_batch = None
        self._validation_objectives = []
        self._validation_summary = None
        self.inference_runtime_state = None

    def run(self):
        if (self.cfg.checkpoint.topk.monitor_key == 'unseen_test_mean_score'
                and self.cfg.training.rollout_every == -1):
            raise ValueError('Native success checkpoint selection requires integrated TS task evaluation')
        return super().run()

    def make_accelerator(self, cfg, timeout, dynamo_plugin):
        return Accelerator(log_with='wandb', kwargs_handlers=[timeout,
            DistributedDataParallelKwargs(find_unused_parameters=True, static_graph=False)],
            mixed_precision=cfg.training.mixed_precision,
            gradient_accumulation_steps=cfg.training.gradient_accumulate_every,
            dynamo_plugin=dynamo_plugin)

    def make_prompt_dataset(self, cfg, dataset, training_split_info):
        # The causal adapter reads one explicit complete prompt, not a second
        # native dataset whose collator cannot carry the terminal/time metadata.
        return None

    def make_evaluation_runners(self, cfg, dataset, accelerator):
        if cfg.training.rollout_every == -1:
            return None
        return hydra.utils.instantiate(cfg.joint_evaluation, _recursive_=False, cfg=cfg,
            output_dir=self.output_dir, dataset=dataset,
            accelerator=accelerator if cfg.rollout.distribute else None)

    def evaluate_task_rollouts(self, cfg, runners, policy, *, accelerator,
                               enable_expensive_vis, max_tasks, init_runner_kwargs):
        metrics = runners.run(policy, epoch=self.epoch, enable_expensive_vis=enable_expensive_vis,
            max_tasks=max_tasks, init_runner_kwargs=init_runner_kwargs)
        self.inference_runtime_state = runners.last_calibration
        return metrics

    def load_payload(self, payload, exclude_keys=None, include_keys=None, **kwargs):
        super().load_payload(payload, exclude_keys=exclude_keys, include_keys=include_keys, **kwargs)
        if self.inference_runtime_state is not None:
            from .belief import BeliefConfig
            self.model.runtime_config = BeliefConfig(**self.inference_runtime_state['runtime_settings'])

    def prepare_epoch_dataloaders(self, accelerator, training, validation):
        if len(validation) < accelerator.num_processes:
            raise ValueError('Require at least one validation batch per rank for native epoch reductions')
        training = accelerator.prepare(training)
        # Keep native equal-sized training shards/optimizer steps. Validation
        # must not pad by repeating leading batches; it has no DDP backward.
        validation = prepare_data_loader(validation, device=accelerator.device,
            num_processes=accelerator.num_processes, process_index=accelerator.process_index,
            split_batches=False, put_on_device=True, rng_types=accelerator.rng_types,
            dispatch_batches=False, even_batches=False)
        return training, validation

    def on_training_epoch_start(self):
        self._validation_summary = None
        self._validation_objectives = []

    def update_task_frequency(self, batch, frequency):
        task = batch['adapter_diagnostics']['task_uid']
        for uid in batch['query_uids']:
            key = f'task_frequency/{task}/episode/{uid}'
            frequency[key] = frequency.get(key, 0) + 1
        key = f'task_frequency/{task}'
        frequency[key] = frequency.get(key, 0) + len(batch['query_uids'])
        key = f'task_frequency/prompt/{task}/episode/{batch["prompt_uid"]}'
        frequency[key] = frequency.get(key, 0) + 1
        key = f'task_frequency/prompt/{task}'
        frequency[key] = frequency.get(key, 0) + 1

    def on_epoch_metrics(self, *, accelerator, metrics, checkpoint_managers):
        if accelerator.is_main_process:
            result = dict(epoch=self.epoch, metrics=metrics, validation=self._validation_summary,
                validation_performed=self._validation_summary is not None,
                checkpoint_weights='complete_model_ema' if self.cfg.training.use_ema else 'raw',
                selected_checkpoints=[dict(manager.path_value_map) if manager is not None else None
                                      for manager in checkpoint_managers],
                executed_ts_package=self.cfg.training_state.protocol.executed_ts_package,
                formal_ready=False)
            from omegaconf import OmegaConf
            result['executed_ts_package'] = OmegaConf.to_container(result['executed_ts_package'], resolve=True)
            with (Path(self.output_dir) / 'joint_epoch_metrics.jsonl').open('a', encoding='ascii', newline='\n') as stream:
                stream.write(json.dumps(result, allow_nan=False) + '\n')

    def _adapter(self, dataset):
        settings = self.cfg.joint_data
        clock = hydra.utils.instantiate(settings.clock_provider, dataset=dataset)
        if not callable(clock):
            raise ValueError('Require an explicit reviewed clock provider')
        quality = hydra.utils.instantiate(settings.quality_provider) if settings.quality_provider else None
        labels = hydra.utils.instantiate(settings.supervision_provider) if settings.supervision_provider else None
        pairs = hydra.utils.instantiate(settings.pair_provider) if settings.get('pair_provider') else None
        return CanonicalJointBatchAdapter(dataset, clock_provider=clock, quality_provider=quality,
            supervision_provider=labels, pair_provider=pairs, model_version=settings.model_version,
            unroll_steps=settings.unroll_steps, history_size=settings.history_size,
            max_history_seconds=settings.max_history_seconds, query_stride=settings.query_stride,
            supervision_mode=settings.supervision_mode,
            visual_history=settings.get('visual_history', 'dense'))

    def make_train_batch_dataset(self, cfg, dataset, dataloader_config, prompt_dataset):
        data = JointBatchedByTaskDataset(self._adapter(dataset), dataloader_config,
                                        balanced=cfg.training.group_dataloader_by_task.balanced)
        return data, {**dataloader_config, 'batch_size': 1, 'collate_fn': take_single_joint_batch,
                      'worker_init_fn': initialize_joint_loader_worker}

    def make_validation_batch_dataset(self, cfg, dataset, dataloader_config):
        positions = None
        if isinstance(dataset, Subset):
            positions, dataset = dataset.indices, dataset.dataset
        seed = self.epoch if self.epoch > 0 else int(dataset.sampler_kwargs['seed'])
        data = JointValidationDataset(self._adapter(dataset), batch_size=cfg.val_dataloader.batch_size,
                                      seed=seed, native_query_positions=positions)
        # Preserve native max_val_steps query selection and every final short group.
        return data, {**dataloader_config, 'batch_size': 1, 'collate_fn': take_single_joint_batch,
                      'drop_last': False, 'shuffle': False,
                      'worker_init_fn': initialize_joint_loader_worker}

    def backward_training_batch(self, accelerator, batch):
        policy = accelerator.unwrap_model(self.model)
        visual_protocol = None
        settings = self.cfg.joint_training.get('visual_protocol')
        if settings is not None:
            if settings.name != 'episode-camera-view-temporally-consistent-v1':
                raise ValueError('Require the explicitly approved temporal visual protocol')
            visual_protocol = dict(global_seed=int(self.cfg.training.seed), optimizer_step=int(self.global_step),
                deduplicate=settings.deduplicate, checkpoint_frames=settings.checkpoint_frames)
        report = backward_joint_logical_batch(self.model, policy, batch,
            microbatch_size=self.cfg.joint_training.microbatch_size,
            autocast=accelerator.autocast, backward=accelerator.backward, no_sync=accelerator.no_sync,
            visual_protocol=visual_protocol)
        coverage = _gradient_coverage(policy)
        if not all(value['finite'] for value in coverage.values()):
            raise ValueError('Nonfinite TS gradients before optimizer update')
        effect_gradients = None
        if report['denominators'].get('match', 0) > 0:
            effect_gradients = _effect_gradient_diagnostics(
                policy, detailed=(self.num_grad_steps % 100 == 0))
            if not all(item['finite'] for item in effect_gradients['summary'].values()):
                raise ValueError('Nonfinite effect-path gradients before optimizer update')
        self._last_joint_batch = {**report, 'gradient_groups': coverage,
                                  'effect_gradient_diagnostics': effect_gradients}
        return torch.tensor(report['loss'], device=accelerator.device)

    def validation_batch_loss(self, accelerator, batch):
        policy = accelerator.unwrap_model(self.model)
        # Uneven exactly-once validation shards must not trigger DDP forward
        # collectives. All model weights were synchronized during training.
        result = evaluate_joint_logical_batch(policy, policy, batch,
            microbatch_size=self.cfg.joint_training.validation_microbatch_size, autocast=accelerator.autocast)
        self._validation_objectives.append({key: result[key] for key in ('losses', 'denominators', 'weights')})
        return torch.tensor(result['loss'], device=accelerator.device)

    def aggregate_validation_losses(self, accelerator, losses):
        # Use actual whole-validation support, not an unweighted average of
        # sparse-label microbatch means. No labels enter policy conditioning.
        values = self._validation_objectives
        keys = tuple(values[0]['denominators'])
        weights = values[0]['weights']
        if any(value['weights'] != weights for value in values):
            raise ValueError('Validation objective weights changed')
        local = torch.tensor([[sum(v['losses'][key] * v['denominators'][key] for v in values),
                               sum(v['denominators'][key] for v in values)] for key in keys],
                             dtype=torch.float64, device=accelerator.device)
        summed = accelerator.reduce(local, reduction='sum')
        components = {key: float(summed[i, 0] / summed[i, 1]) if summed[i, 1] > 0 else 0.
                      for i, key in enumerate(keys)}
        self._validation_objectives = []
        self._validation_summary = dict(losses=components,
            supervision_denominators={key: float(summed[i, 1]) for i, key in enumerate(keys)},
            weights='raw', selection_metric='whole_validation_support_weighted_loss',
            checkpoint_weights='complete_model_ema' if self.cfg.training.use_ema else 'raw')
        return sum(weights[key] * components[key] for key in keys)

    def on_optimizer_update(self, *, accelerator, batch, metrics):
        record = self._last_joint_batch
        if record is None:
            raise ValueError('Missing logical-batch record')
        metrics.update({f'joint/{key}': value for key, value in record['losses'].items()})
        action_steps = sum(value['valid_action_steps'] for value in record['microbatch_reports'])
        missing = sum(value['action_steps_without_lookup'] for value in record['microbatch_reports'])
        output = dict(metrics=metrics, query_rows=record['query_rows'], action_target_count=action_steps,
            action_fraction_without_lookup=missing / action_steps if action_steps else None,
            prompt_uid=batch['prompt_uid'], query_uids=batch['query_uids'],
            task_uid=batch['adapter_diagnostics']['task_uid'],
            supervision_mode=accelerator.unwrap_model(self.model).supervision_mode,
            loss_denominators=record['denominators'], gradient_groups=record['gradient_groups'],
            effect_gradient_diagnostics=record.get('effect_gradient_diagnostics'),
            actor_conditioning='predicted_soft_stage_training',\n            inference_conditioning='soft_progress_guidance_with_calibrated_discrete_commit',
            invariance_status=('reviewed_pair_active' if record['denominators']['invariance'] > 0 else
                'reviewed_pair_without_supported_query' if 'pair_supervision' in batch else
                'no_reviewed_pair_supplied'),
            paired_prompt_uid=batch.get('paired_prompt_uid'), formal_ready=False)
        output['temporal_visual'] = record.get('temporal_visual')
        path = Path(self.output_dir) / f'joint_updates_rank{accelerator.process_index}.jsonl'
        with path.open('a', encoding='ascii', newline='\n') as stream:
            stream.write(json.dumps(output, allow_nan=False) + '\n')
        progress = Path(self.output_dir) / f'progress.rank{accelerator.process_index}.json'
        temporary = progress.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(dict(status='optimizer_training', pid=os.getpid(),
            rank=accelerator.process_index, world_size=accelerator.num_processes,
            epochs=self.cfg.training.num_epochs, completed_epochs=self.epoch,
            optimizer_steps=self.num_grad_steps, global_step=self.global_step,
            observed_loss=float(metrics['train_loss'])), indent=2, allow_nan=False) + '\n', encoding='ascii')
        temporary.replace(progress)
        self._last_joint_batch = None


class ResumableJointTrainPolicyWorkspace(EpochResumeMixin, JointTrainPolicyWorkspace):
    """Raw optimizer/scheduler/EMA/RNG state at the native epoch boundary."""

    def training_state_metadata(self, *, accelerator):
        return dict(runtime_settings=vars(accelerator.unwrap_model(self.model).runtime_config),
                    inference_runtime_state=self.inference_runtime_state)

    def load_training_state_metadata(self, state, *, accelerator):
        from .belief import BeliefConfig
        if set(state) != {'runtime_settings', 'inference_runtime_state'}:
            raise ValueError('Require the exact TS runtime metadata in an epoch training state')
        accelerator.unwrap_model(self.model).runtime_config = BeliefConfig(**state['runtime_settings'])
        self.inference_runtime_state = state['inference_runtime_state']
