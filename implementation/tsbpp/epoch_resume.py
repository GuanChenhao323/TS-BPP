"""Epoch-boundary training state for the original BPP loop.

Inference checkpoints keep the native EMA model format. Separate immutable
Accelerate state directories contain the raw model, optimizer, scheduler, EMA,
progress and every rank's RNG. Partial directories are never resumable.
"""
from datetime import datetime, timezone
import hashlib
import json
import os
import stat as stat_module
from pathlib import Path
import random
import re
import shutil
import uuid

import numpy as np
from omegaconf import OmegaConf
import torch


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def configuration_identity(cfg, world_size):
    data = OmegaConf.to_container(cfg, resolve=True)
    # These only control state publication / reporting, not optimization.
    runtime = data.pop('training_state')
    data.pop('logging', None)
    data['training_state_protocol'] = runtime['protocol']
    data['world_size'] = world_size
    data['resume_implementation_sha256'] = file_sha256(__file__)
    data['executed_epoch_loop_sha256'] = file_sha256(Path(__file__).with_name('native_training_workspace.py'))
    from behavior_prompting.train_network.workspace import train_policy_workspace
    data['native_workspace_sha256'] = file_sha256(train_policy_workspace.__file__)
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def rng_state(accelerator):
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                torch_cpu=torch.get_rng_state(),
                torch_cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                accelerator_step=accelerator.step)


def restore_rng(state, accelerator):
    # Accelerate currently catches RNG restoration errors. Restore explicitly
    # from our hash-verified per-rank file so failure cannot be silently ignored.
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch_cpu'])
    if len(state['torch_cuda']) != (torch.cuda.device_count() if torch.cuda.is_available() else 0):
        raise ValueError('CUDA RNG device count changed')
    if state['torch_cuda']:
        torch.cuda.set_rng_state_all(state['torch_cuda'])
    accelerator.step = state['accelerator_step']


class TrainingProgress:
    fields = ('global_step', 'num_grad_steps', 'epoch', 'num_rollout_completed')

    def __init__(self, workspace, managers, accelerator):
        self.workspace, self.managers, self.accelerator = workspace, managers, accelerator

    def state_dict(self):
        return {'counters': {key: getattr(self.workspace, key) for key in self.fields},
                'workspace_metadata': self.workspace.training_state_metadata(accelerator=self.accelerator),
                'topk': [None if manager is None else dict(manager.path_value_map)
                         for manager in self.managers]}

    def load_state_dict(self, state):
        if set(state['counters']) != set(self.fields) or len(state['topk']) != len(self.managers):
            raise ValueError('Training progress schema changed')
        for key, value in state['counters'].items():
            if type(value) is not int or value < 0:
                raise ValueError('Invalid training counter')
            setattr(self.workspace, key, value)
        for manager, saved in zip(self.managers, state['topk']):
            if (manager is None) != (saved is None):
                raise ValueError('Checkpoint selection managers changed')
            if manager is not None:
                # Resume in the same run; native manager may remove its own old
                # top-k files, never files belonging to another run.
                for path in saved:
                    if Path(path).resolve().parent != Path(manager.save_dir).resolve():
                        raise ValueError('Top-k state points outside this run')
                manager.path_value_map = dict(saved)
        self.workspace.load_training_state_metadata(state['workspace_metadata'], accelerator=self.accelerator)


def published_state_position(name):
    match = re.fullmatch(r'epoch_(\d{6})(_evaluation_pending)?', name)
    if match is None:
        return None
    return (int(match.group(1)), int(match.group(2) is not None))


def verify_state_directory(path, *, identity, output_dir, world_size, allow_unpublished=False):
    path = Path(path)
    if not allow_unpublished and (path.is_symlink() or published_state_position(path.name) is None):
        raise ValueError('Resume requires a published epoch directory, never a partial attempt')
    record = json.loads((path / 'complete.json').read_text())
    boundaries = {
        'tsbpp-epoch-training-state-1': {'after_validation_ema_restore_and_counters'},
        'tsbpp-epoch-training-state-2': {'after_validation_ema_restore_and_counters',
                                         'training_updates_complete_evaluation_pending'},
    }
    if (record['schema'] not in boundaries
            or record['identity'] != identity or record['world_size'] != world_size
            or record['output_dir'] != str(Path(output_dir).resolve())
            or record['boundary'] not in boundaries[record['schema']]):
        raise ValueError('Resume config, source protocol, world size or run directory differs')
    if not allow_unpublished:
        pending = record['boundary'] == 'training_updates_complete_evaluation_pending'
        if published_state_position(path.name) != (record['next_epoch'], int(pending)):
            raise ValueError('Training state name and phase differ')
    names = set(record['files'])
    if not {'pytorch_model.bin', 'optimizer.bin', 'scheduler.bin', 'custom_checkpoint_0.pkl',
            'resolved_config.yaml', *(f'rng_rank_{rank}.pt' for rank in range(world_size))} <= names:
        raise ValueError('Incomplete training state')
    if {item.name for item in path.iterdir()} != names | {'complete.json'}:
        raise ValueError('Training state members changed')
    for name, receipt in record['files'].items():
        member = path / name
        if (Path(name).name != name or member.is_symlink() or not member.is_file()
                or member.stat().st_size != receipt['bytes'] or file_sha256(member) != receipt['sha256']):
            raise ValueError('Training state member failed integrity check: ' + name)
    return record


def prune_training_states(root, *, newest, keep_last, identity, output_dir, world_size):
    """Remove only verified older states after the new state is published.

    Partial attempts and unrelated files are deliberately left alone. A receipt
    precedes deletion, so a process interruption never hides which files were
    removed. The new complete state is never a deletion candidate.
    """
    if keep_last is None:
        return
    if type(keep_last) is not int or keep_last < 1:
        raise ValueError('keep_last must be null or a positive integer')
    root, newest = Path(root), Path(newest)
    verify_state_directory(newest, identity=identity, output_dir=output_dir, world_size=world_size)
    candidates = sorted(p for p in root.iterdir() if re.fullmatch(r'epoch_\d{6}', p.name))
    if newest not in candidates or candidates[-1] != newest:
        raise ValueError('Retention requires the latest published state')
    old = candidates[:-keep_last]
    # A completed epoch state supersedes its preceding pre-evaluation bundle.
    # Never remove the pending bundle until that complete successor exists.
    old += sorted(p for p in root.iterdir()
                  if published_state_position(p.name) is not None
                  and p.name.endswith('_evaluation_pending')
                  and published_state_position(p.name)[0] < published_state_position(newest.name)[0])
    # Verify every candidate before deleting any of them.
    records = [(p, verify_state_directory(p, identity=identity, output_dir=output_dir,
                                         world_size=world_size)) for p in old]
    if not records:
        return
    receipt = root / ('retention_' + newest.name + '_' + uuid.uuid4().hex + '.json')
    receipt.write_text(json.dumps(dict(newest=str(newest), keep_last=keep_last,
        created_utc=datetime.now(timezone.utc).isoformat(),
        removed_states=[dict(path=str(p), complete=record) for p, record in records]), indent=2) + '\n')
    for path, _ in records:
        shutil.rmtree(path)


def tree_file_bytes(root) -> int:
    """Sum of the sizes of the regular files under root (symlinked directories not followed). Files or directories that
    disappear while the tree is walked - other runs deleting their own outputs concurrently - are skipped instead of
    raising (an M0_tempo baseline died at an epoch end with FileNotFoundError when another run's directory was removed
    during this walk, 2026-10-17)."""
    total = 0
    for dirpath, _dirs, files in os.walk(str(root), onerror=lambda _e: None):
        for name in files:
            try:
                st = os.stat(os.path.join(dirpath, name))
            except (FileNotFoundError, NotADirectoryError):
                continue
            if stat_module.S_ISREG(st.st_mode):
                total += st.st_size
    return total


def check_state_storage_budget(runtime):
    """Reserve a complete new state while retaining the previous one."""
    budget = runtime.get('storage_budget')
    if budget is None:
        return
    root = Path(budget.root).resolve()
    reserve, limit = budget.reserve_bytes, budget.total_bytes
    if (not root.is_dir() or type(reserve) is not int or reserve < 1
            or type(limit) is not int or not 0 < limit <= 400_000_000_000):
        raise ValueError('Invalid explicit training-state storage budget')
    used = tree_file_bytes(root)
    if used + reserve > limit or shutil.disk_usage(root).free < reserve:
        raise RuntimeError(f'Insufficient space for complete state: used={used}, reserve={reserve}, limit={limit}')


class EpochResumeMixin:
    """Shared by BPP and future TS-BPP workspaces; no alternate training loop.

    Optimizer-complete pre-evaluation and committed epoch boundaries only.
    Pending resumes rebuild loaders then restore their precise pre-eval RNG.
    The initial implementation supports native AdamW with accumulation=1 and
    ordinary single-process/DDP Accelerate, not FSDP or mid-epoch recovery.
    """

    def training_state_metadata(self, *, accelerator):
        return {}

    def load_training_state_metadata(self, state, *, accelerator):
        if state:
            raise ValueError('This epoch workspace has no additional training-state metadata')

    def _resume_preflight(self, world_size):
        source = Path(self.cfg.training_state.from_state)
        record = verify_state_directory(source, identity=configuration_identity(self.cfg, world_size),
                                        output_dir=self.output_dir, world_size=world_size)
        pending = record['boundary'] == 'training_updates_complete_evaluation_pending'
        if not (0 <= record['next_epoch'] < self.cfg.training.num_epochs
                and (pending or record['next_epoch'] > 0)):
            raise ValueError('Resume requires a pending evaluation or nonfinal epoch boundary')
        stop = self.cfg.training_state.stop_after_epoch
        if stop is not None and stop <= record['next_epoch']:
            raise ValueError('Stop epoch must be after the restored epoch')
        position = published_state_position(source.name)
        if any(published_state_position(item.name) > position for item in source.parent.iterdir()
               if published_state_position(item.name) is not None):
            raise ValueError('A later published epoch exists; resume that state instead')
        return record

    def run(self):
        if self.cfg.training_state.from_state:
            # Fail before the native loop opens trackers or rewrites the run's
            # normalizer. torchrun/accelerate expose WORLD_SIZE before startup.
            self._resume_preflight(int(os.environ.get('WORLD_SIZE', '1')))
        return super().run()

    def on_training_ready(self, *, accelerator, dataset, ema_model, checkpoint_managers):
        cfg = self.cfg
        runtime = cfg.training_state
        if not runtime.protocol or not dataset.requires_epoch_shuffle():
            raise ValueError('Require explicit source protocol and epoch-rebuilt dataset')
        if cfg.training.gradient_accumulate_every != 1:
            raise ValueError('Epoch resume currently requires native accumulation=1')
        if accelerator.distributed_type.name not in ('NO', 'MULTI_GPU', 'MULTI_CPU'):
            raise ValueError('Unsupported distributed state backend')
        for name in ('dataloader', 'val_dataloader'):
            if cfg[name].get('persistent_workers', False):
                raise ValueError('Resume requires workers rebuilt at each epoch')
        if runtime.save_every < 0 or (runtime.stop_after_epoch is not None and
                                      not 0 < runtime.stop_after_epoch <= cfg.training.num_epochs):
            raise ValueError('Invalid state-save interval or stop epoch')
        keep_last = runtime.get('keep_last')
        if keep_last is not None and (type(keep_last) is not int or keep_last < 1):
            raise ValueError('keep_last must be null or a positive integer')
        self._pending_evaluation_context = None
        self._pending_evaluation_rng = None
        self._state_identity = configuration_identity(cfg, accelerator.num_processes)
        self._training_progress = TrainingProgress(self, checkpoint_managers, accelerator)
        accelerator.register_for_checkpointing(self._training_progress)
        if ema_model is not None:
            accelerator.register_for_checkpointing(ema_model)

        if runtime.from_state:
            source = Path(runtime.from_state)
            record = self._resume_preflight(accelerator.num_processes)
            # Optimizer.load_state_dict moves state to each parameter's device;
            # CPU loading also avoids the unsupported torch storage tag cpu:0
            # exposed by Accelerate's MULTI_CPU on_device path.
            accelerator.load_state(str(source), map_location='cpu')
            # BPP's normalizer (DictOfTensorMixin._load_from_state_dict) rebuilds its parameters from the loaded CPU
            # tensors, so they stay on the CPU after load_state; move the policy back (parameters already on the
            # device are unchanged, the optimizer keeps the same Parameter objects).
            self.model.to(accelerator.device)
            if ema_model is not None:
                ema_model.to(accelerator.device)
            if self.epoch != record['next_epoch']:
                raise ValueError('Training progress and state manifest epoch differ')
            rank_state = torch.load(source / f'rng_rank_{accelerator.process_index}.pt',
                                    map_location='cpu', weights_only=False)
            if record['schema'] == 'tsbpp-epoch-training-state-2':
                self._training_progress.load_state_dict(rank_state['training_progress'])
                if self.epoch != record['next_epoch']:
                    raise ValueError('Per-rank progress and state manifest epoch differ')
            if record['boundary'] == 'training_updates_complete_evaluation_pending':
                context = rank_state['pending_evaluation_context']
                if set(context) != {'metrics', 'batch_frequency'} or context['metrics']['epoch'] != self.epoch:
                    raise ValueError('Invalid pending evaluation context')
                self._pending_evaluation_context = context
                self._pending_evaluation_rng = rank_state
            restore_rng(rank_state, accelerator)
            accelerator.print(f'Restored complete training state at {record["boundary"]}; epoch: {self.epoch}')

    def pending_evaluation_context(self):
        return self._pending_evaluation_context

    def on_pending_evaluation_ready(self, *, accelerator):
        # Rebuilding loaders on a fresh process is setup, not an evaluation RNG
        # event. The pending state starts precisely before validation iteration.
        restore_rng(self._pending_evaluation_rng, accelerator)

    def on_training_updates_complete(self, *, accelerator, metrics, batch_frequency):
        import copy
        self._pending_evaluation_context = dict(metrics=copy.deepcopy(metrics),
                                                batch_frequency=copy.deepcopy(batch_frequency))
        self._save_training_state(accelerator, pending=True)

    def save_checkpoint(self, *args, **kwargs):
        # Native saves at this point with EMA weights swapped in. The complete
        # optimizer belongs only in the separate raw-training state bundle.
        excluded = set(kwargs.pop('exclude_keys', None) or self.exclude_keys)
        excluded.update(('optimizer', '_training_progress'))
        kwargs.update(exclude_keys=tuple(excluded), use_thread=False)
        return super().save_checkpoint(*args, **kwargs)

    def on_training_epoch_end(self, *, accelerator, ema_model, checkpoint_managers):
        self._pending_evaluation_context = None
        self._pending_evaluation_rng = None
        runtime = self.cfg.training_state
        stop = runtime.stop_after_epoch is not None and self.epoch >= runtime.stop_after_epoch
        save = (stop or (runtime.save_every > 0 and self.epoch % runtime.save_every == 0)
                or (runtime.save_final and self.epoch == self.cfg.training.num_epochs))
        if save:
            self._save_training_state(accelerator)
        return stop

    def _save_training_state(self, accelerator, *, pending=False):
        if accelerator.is_main_process:
            check_state_storage_budget(self.cfg.training_state)
        root = Path(self.output_dir) / 'training_state'
        target = root / (f'epoch_{self.epoch:06d}' + ('_evaluation_pending' if pending else ''))
        if target.exists():
            raise FileExistsError('Never overwrite a training state directory')
        accelerator.wait_for_everyone()
        from accelerate.utils import broadcast_object_list
        names = [target.name + '.incomplete-' + uuid.uuid4().hex if accelerator.is_main_process else None]
        broadcast_object_list(names)
        partial = root / names[0]
        if accelerator.is_main_process:
            root.mkdir(parents=True, exist_ok=True)
            partial.mkdir()
        accelerator.wait_for_everyone()
        # Capture before serialization; no new random operations occur on save.
        state = rng_state(accelerator)
        state['training_progress'] = self._training_progress.state_dict()
        if pending:
            state['pending_evaluation_context'] = self._pending_evaluation_context
        accelerator.save_state(str(partial), safe_serialization=False)
        torch.save(state, partial / f'rng_rank_{accelerator.process_index}.pt')
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            OmegaConf.save(self.cfg, partial / 'resolved_config.yaml')
            files = {item.name: {'bytes': item.stat().st_size, 'sha256': file_sha256(item)}
                     for item in sorted(partial.iterdir()) if item.is_file()}
            record = dict(schema='tsbpp-epoch-training-state-2', identity=self._state_identity,
                          created_utc=datetime.now(timezone.utc).isoformat(),
                          output_dir=str(Path(self.output_dir).resolve()),
                          world_size=accelerator.num_processes, next_epoch=self.epoch,
                          boundary='training_updates_complete_evaluation_pending' if pending else 'after_validation_ema_restore_and_counters', files=files)
            (partial / 'complete.json').write_text(json.dumps(record, indent=2) + '\n')
            verify_state_directory(partial, identity=self._state_identity,
                                   output_dir=self.output_dir, world_size=accelerator.num_processes,
                                   allow_unpublished=True)
            partial.rename(target)
            if not pending:
                prune_training_states(root, newest=target, keep_last=self.cfg.training_state.get('keep_last'),
                                      identity=self._state_identity, output_dir=self.output_dir,
                                      world_size=accelerator.num_processes)
        accelerator.wait_for_everyone()
        # Also preserve the uninterrupted path's RNG if a backend's save ever
        # starts consuming random numbers. The resumed path uses this same state.
        restore_rng(state, accelerator)
        accelerator.print(f'Saved complete training state: {target}')
