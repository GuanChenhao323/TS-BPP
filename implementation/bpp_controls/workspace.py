"""The original public training lifecycle with a separately named X10.2 control."""
import hashlib
import json
from pathlib import Path

import hydra
import torch
from accelerate import Accelerator
from accelerate.data_loader import prepare_data_loader
from accelerate.utils import DistributedDataParallelKwargs

from tsbpp.canonical_joint_batch import CanonicalJointBatchAdapter
from tsbpp.epoch_resume import EpochResumeMixin
from tsbpp.joint_task_batching import JointBatchedByTaskDataset, JointValidationDataset, take_single_joint_batch
from tsbpp.native_training_workspace import TrainPolicyWorkspace

from .history_policy import HistoryMatchedDiffusionPolicy
from .logical_batch import backward_control_batch, evaluate_control_batch


def control_source_receipt():
    own = Path(__file__).resolve().parent
    ts = own.parent / 'tsbpp'
    return dict(schema='bpp-history-matched-source-1',
        control={path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(own.glob('*.py'))},
        shared_causal_lifecycle={path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                                for path in sorted(ts.glob('*.py'))})


class HistoryMatchedWorkspace(TrainPolicyWorkspace):
    def __init__(self, cfg, output_dir=None):
        super().__init__(cfg, output_dir=output_dir)
        if not isinstance(self.model, HistoryMatchedDiffusionPolicy):
            raise ValueError('This workspace trains only the explicit X10.2 control')
        if cfg.training_state.protocol.get('history_control_sources') != control_source_receipt():
            raise ValueError('Control or shared causal/lifecycle source changed')
        if (cfg.training.gradient_accumulate_every != 1 or not cfg.training.group_dataloader_by_task.enabled
                or cfg.training.rollout_every != -1 or cfg.training.sample_every != -1
                or cfg.training.max_train_steps is not None
                or cfg.training.freeze_encoder or cfg.training.repeat_dataset_n_times != 1):
            raise ValueError('Require complete native epochs; evaluation uses the matched-input runner')
        if any(cfg[key].get('persistent_workers', False) for key in ('dataloader', 'val_dataloader')):
            raise ValueError('Require the existing nonpersistent epoch factory protocol')
        self._last_control = None
        self._validation_control = []

    def run(self):
        if (self.cfg.checkpoint.topk.monitor_key == 'unseen_test_mean_score'
                and self.cfg.training.rollout_every == -1):
            raise ValueError('Native success checkpoint selection requires integrated control task evaluation')
        return super().run()

    def make_accelerator(self, cfg, timeout, dynamo_plugin):
        return Accelerator(log_with='wandb', kwargs_handlers=[timeout,
            DistributedDataParallelKwargs(find_unused_parameters=True, static_graph=False)],
            mixed_precision=cfg.training.mixed_precision,
            gradient_accumulation_steps=cfg.training.gradient_accumulate_every, dynamo_plugin=dynamo_plugin)

    def make_prompt_dataset(self, cfg, dataset, training_split_info):
        return None

    def _adapter(self, dataset):
        settings = self.cfg.history_control_data
        clock = hydra.utils.instantiate(settings.clock_provider, dataset=dataset)
        return CanonicalJointBatchAdapter(dataset, clock_provider=clock,
            quality_provider=None, supervision_provider=None, pair_provider=None,
            model_version=settings.model_version, unroll_steps=settings.unroll_steps,
            history_size=settings.history_size, max_history_seconds=settings.max_history_seconds,
            query_stride=settings.query_stride, supervision_mode='weak_obs')

    def make_train_batch_dataset(self, cfg, dataset, settings, prompt_dataset):
        data = JointBatchedByTaskDataset(self._adapter(dataset), settings,
                                        balanced=cfg.training.group_dataloader_by_task.balanced)
        return data, {**settings, 'batch_size': 1, 'collate_fn': take_single_joint_batch}

    def make_validation_batch_dataset(self, cfg, dataset, settings):
        seed = self.epoch if self.epoch > 0 else int(dataset.sampler_kwargs['seed'])
        data = JointValidationDataset(self._adapter(dataset), batch_size=cfg.val_dataloader.batch_size, seed=seed)
        return data, {**settings, 'batch_size': 1, 'collate_fn': take_single_joint_batch,
                      'drop_last': False, 'shuffle': False}

    def prepare_epoch_dataloaders(self, accelerator, training, validation):
        if len(validation) < accelerator.num_processes:
            raise ValueError('Require nonempty validation shards on every rank')
        training = accelerator.prepare(training)
        validation = prepare_data_loader(validation, device=accelerator.device,
            num_processes=accelerator.num_processes, process_index=accelerator.process_index,
            split_batches=False, put_on_device=True, rng_types=accelerator.rng_types,
            dispatch_batches=False, even_batches=False)
        return training, validation

    def on_training_epoch_start(self):
        self._validation_control = []

    def backward_training_batch(self, accelerator, batch):
        policy = accelerator.unwrap_model(self.model)
        self._last_control = backward_control_batch(self.model, policy, batch,
            microbatch_size=self.cfg.history_control_training.microbatch_size, autocast=accelerator.autocast,
            backward=accelerator.backward, no_sync=accelerator.no_sync)
        return torch.tensor(self._last_control['loss'], device=accelerator.device)

    def validation_batch_loss(self, accelerator, batch):
        result = evaluate_control_batch(accelerator.unwrap_model(self.model), batch,
            microbatch_size=self.cfg.history_control_training.validation_microbatch_size,
            autocast=accelerator.autocast)
        self._validation_control.append(result)
        return torch.tensor(result['loss'], device=accelerator.device)

    def aggregate_validation_losses(self, accelerator, losses):
        numerator = sum(row['loss'] * row['action_target_count'] for row in self._validation_control)
        support = sum(row['action_target_count'] for row in self._validation_control)
        result = accelerator.reduce(torch.tensor([numerator, support], dtype=torch.float64,
                                    device=accelerator.device), reduction='sum')
        if not result[1] > 0:
            raise ValueError('Validation contains no admitted BC targets')
        return float(result[0] / result[1])

    def update_task_frequency(self, batch, frequency):
        task = batch['adapter_diagnostics']['task_uid']
        key = 'task_frequency/' + task
        frequency[key] = frequency.get(key, 0) + len(batch['query_uids'])

    def on_optimizer_update(self, *, accelerator, batch, metrics):
        record = {**self._last_control, 'metrics': metrics, 'prompt_uid': batch['prompt_uid'],
            'query_uids': batch['query_uids'], 'task_uid': batch['adapter_diagnostics']['task_uid'],
            'input_contract': 'same_canonical_sampled_history_and_real_prompt_endpoint',
            'retained_TS_attempt_frame_equivalence_verified': False,
            'semantic_labels_consumed': 0, 'formal_ready': False}
        path = Path(self.output_dir) / f'history_control_updates_rank{accelerator.process_index}.jsonl'
        with path.open('a', encoding='ascii', newline='\n') as stream:
            stream.write(json.dumps(record, allow_nan=False) + '\n')
        self._last_control = None

    def on_epoch_metrics(self, *, accelerator, metrics, checkpoint_managers):
        if accelerator.is_main_process:
            record = dict(control='bpp_history_matched', epoch=self.epoch, metrics=metrics,
                validation_action_targets=sum(row['action_target_count'] for row in self._validation_control),
                checkpoint_weights='native_EMA' if self.cfg.training.use_ema else 'raw', formal_ready=False)
            with (Path(self.output_dir) / 'history_control_epochs.jsonl').open('a', encoding='ascii', newline='\n') as stream:
                stream.write(json.dumps(record, allow_nan=False) + '\n')


class ResumableHistoryMatchedWorkspace(EpochResumeMixin, HistoryMatchedWorkspace):
    """Keep the existing complete raw optimizer/scheduler/EMA/RNG epoch state."""
