"""KSP v9 workspace (server only): R1's resumable shared-prompt workspace with KSP9 batches (partner demo, prompt
tempo augmentation, robot masks), the per-rank total step count for the curriculum, and the Stage 0 -> Stage 1 warm
start. Trains FROM SCRATCH in Stage 0 (CLIP-init ViTs exactly as BPP); Stage 1 starts from a Stage 0 checkpoint when
`ksp9_init.checkpoint` is set.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager

from omegaconf import OmegaConf

from behavior_prompting.train_network.dataset.batched_dataset import BatchedByTaskDataset
from behavior_prompting.train_network.workspace import train_policy_workspace as native_workspace

from tsbpp.cross_episode_batching import shared_prompt_batch_scope
from tsbpp.resumable_workspace import ResumableCrossEpisodeTrainPolicyWorkspace

from .data import DEFAULT_DATA9, KSP9CrossEpisodeBatchedByTaskDataset

_lock = threading.Lock()


def capped_schedule(total: int, max_train_steps, epochs: int, grad_accum: int, world: int, warmup_prop: float):
    """(num_training_steps, num_warmup_steps) for the LR scheduler and the KSP9 curriculum. BPP sizes both from
    len(train_dataloader) * epochs and ignores training.max_train_steps (the per-epoch cap that ends the epoch early),
    so a capped run (v9.2 Stage 0: 3000 steps of a 324k-batch epoch) never left the LR warm-up and never reached the
    curriculum's progress points (match_forced_frac 0.3). With a cap, the total is the steps actually run (global
    scheduler units: cap * epochs * world / grad_accum); without one, BPP's values are returned unchanged."""
    total = int(total)
    if max_train_steps:
        total = min(total, max(1, int(max_train_steps) * int(epochs) * int(world) // max(1, int(grad_accum))))
    return total, int(float(warmup_prop) * total)


@contextmanager
def ksp9_workspace_scope(workspace):
    if not _lock.acquire(blocking=False):
        raise RuntimeError('Concurrent/nested KSP9 workspace scopes are unsupported')
    original_batched = native_workspace.BatchedByTaskDataset
    original_scheduler = native_workspace.get_scheduler

    def capture_scheduler(*args, **kwargs):
        world = max(1, int(getattr(workspace, '_ksp_world_size', 1)))
        tr = getattr(getattr(workspace, 'cfg', None), 'training', None)
        if tr is not None and kwargs.get('num_training_steps') is not None:
            kwargs['num_training_steps'], kwargs['num_warmup_steps'] = capped_schedule(
                kwargs['num_training_steps'], tr.get('max_train_steps'), int(tr.num_epochs),
                int(tr.get('gradient_accumulate_every', 1) or 1), world, float(tr.lr_warmup_proportion))
        total = kwargs.get('num_training_steps')
        policy = workspace.model
        if total is not None and getattr(policy, 'ksp_total_train_steps', 'missing') is None:
            policy.ksp_total_train_steps = max(1, int(total) // world)
        return original_scheduler(*args, **kwargs)

    try:
        if original_batched is not BatchedByTaskDataset:
            raise RuntimeError('Native batching symbol already replaced; refusing to override')
        native_workspace.BatchedByTaskDataset = KSP9CrossEpisodeBatchedByTaskDataset
        native_workspace.get_scheduler = capture_scheduler
        with shared_prompt_batch_scope():
            yield
    finally:
        native_workspace.BatchedByTaskDataset = original_batched
        native_workspace.get_scheduler = original_scheduler
        _lock.release()


WORLD_HEAD_PREFIX = 'obs_encoder.ksp9_world.'


def check_stage1_keys(missing, unexpected, source_world_proj) -> None:
    """v9.1: a Stage 0 run with the FIXED world head has no head weights; the Stage 1 head ('trainable') is
    initialised from the same seed (= the Stage 0 features) and is the only thing allowed to be missing."""
    if unexpected:
        raise ValueError(f'Stage 0 checkpoint has unexpected keys: {sorted(unexpected)[:10]}')
    allowed = {k for k in missing if k.startswith(WORLD_HEAD_PREFIX)} if source_world_proj == 'fixed' else set()
    bad = sorted(set(missing) - allowed)
    if bad:
        raise ValueError(f'Stage 0 checkpoint lacks non-head keys: {bad[:10]}')


def drop_unused_task_pe(state: dict, model_keys: set):
    """A Stage 0 checkpoint always carries the task-coordinate PE projection (`obs_encoder.ksp9_pe.*`); a Stage 1 model
    with prompt_pe: absolute (abs-PE ablation, spec §15.16) has no such module, so those keys - and only those - are
    dropped instead of failing the strict key check. Returns (state, dropped key names)."""
    dropped = sorted(k for k in state if k.startswith('obs_encoder.ksp9_pe.') and k not in model_keys)
    return {k: v for k, v in state.items() if k not in dropped}, dropped


def stage1_trainable(name: str) -> bool:
    """Stage 1 trains every parameter except BPP's frozen ones: the `_dummy_variable` placeholders (BPP:
    nn.Parameter(requires_grad=False)) and the normalizer. Turning everything on made DDP wait for gradients of the
    dummies that never reach the loss (Stage 1 Chain smoke step 2, 2026-10-16: 'Expected to have finished reduction',
    unused parameter indices 0 1 5 6 = the four _dummy_variable). The comparator is frozen afterwards by set_stage(1)."""
    return not (name.endswith('_dummy_variable') or name.startswith('normalizer.'))


def stage1_init_state(state: dict) -> dict:
    """The Stage 0 weights a Stage 1 run starts from: the step counter reset to 0 and NO normalizer entries.
    The warm start runs before BPP builds the optimizer; loading the Stage 0 normalizer there materialised its
    ParameterDict early, so BPP's validate_optimizer_parameters (every model parameter must be in the optimizer) failed
    (Stage 1 Chain smoke, 2026-10-16). BPP computes the normalizer from the same R1 training data at the start of the
    run, exactly as in every other run."""
    import torch
    out = {k: v for k, v in dict(state).items() if not k.startswith('normalizer.')}
    out['ksp_step'] = torch.zeros_like(out.get('ksp_step', torch.zeros((), dtype=torch.long)))
    return out


def warm_start_stage1(policy, checkpoint) -> dict:
    """Stage 1 initialisation from a Stage 0 run: state_dicts['model'] (raw weights); the step counter is reset (the
    Stage 1 curriculum starts at 0). Strict except for the world head of a fixed-head Stage 0 (v9.1, spec §14.3.2:
    "Stage 1 loads nothing from the projector"; it starts from the seeded fixed values).          # FABLE-REVIEW"""
    import hashlib
    from pathlib import Path

    import dill
    import torch
    payload = torch.load(str(checkpoint), map_location='cpu', pickle_module=dill, weights_only=False)
    state = stage1_init_state(payload['state_dicts']['model'])
    state, dropped_pe = drop_unused_task_pe(state, set(policy.state_dict().keys()))
    source_proj = OmegaConf.select(payload['cfg'], 'model.obs_encoder.ksp9.world_proj', default='learned_v90')
    keys = policy.load_state_dict(state, strict=False)
    check_stage1_keys(keys.missing_keys, keys.unexpected_keys, source_proj)
    policy._ksp_step_host = None
    for name, p in policy.named_parameters():
        p.requires_grad_(stage1_trainable(name))
    policy.obs_encoder.set_stage(1)
    h = hashlib.sha256()
    with Path(checkpoint).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return dict(checkpoint=str(checkpoint), checkpoint_sha256=h.hexdigest(), source_world_proj=source_proj,
                dropped_task_pe=dropped_pe,
                world_vit_source=getattr(policy.obs_encoder, 'world_vit_source', None),        # §15.13
                world_vit_hash=getattr(policy.obs_encoder, 'world_vit_hash', None),
                missing=list(keys.missing_keys), unexpected=list(keys.unexpected_keys),
                source_stage=OmegaConf.select(payload['cfg'], 'model.ksp9_train.stage', default=None))


def cpu_state_copy(state):
    """CPU copy of a state_dict for the epoch EMA checkpoint: tensors cloned, any non-tensor entry (the ksp9 policy's
    state_dict carries dict-valued extra state) deep-copied (a bare v.detach() crashed Stage 0 at its epoch end)."""
    import copy

    import torch
    if isinstance(state, torch.Tensor):
        return state.detach().cpu().clone()
    if isinstance(state, dict):
        return type(state)((k, cpu_state_copy(v)) for k, v in state.items()) if not hasattr(state, '_metadata') else             _with_metadata(state, {k: cpu_state_copy(v) for k, v in state.items()})
    return copy.deepcopy(state)


def _with_metadata(src, items):
    import collections
    out = collections.OrderedDict(items)
    out._metadata = getattr(src, '_metadata', None)
    return out


class KSP9TrainPolicyWorkspace(ResumableCrossEpisodeTrainPolicyWorkspace):
    ksp_warm_start_report = None

    def __init__(self, cfg, output_dir=None):
        super().__init__(cfg, output_dir=output_dir)
        init = OmegaConf.select(cfg, 'ksp9_init.checkpoint', default=None)
        if init and not OmegaConf.select(cfg, 'training_state.from_state'):
            if int(OmegaConf.select(cfg, 'model.ksp9_train.stage', default=1)) != 1:
                raise ValueError('ksp9_init.checkpoint is for Stage 1 runs')
            self.ksp_warm_start_report = warm_start_stage1(self.model, init)

    def on_training_epoch_end(self, *, accelerator, ema_model, checkpoint_managers):
        """Native in-training rollouts are disabled (they would need online robot masks), so the BPP / PACE rule
        "select the checkpoint by unseen_test_mean_score" is applied OFFLINE: the EMA weights of every epoch are saved
        as checkpoints/epoch_XXXX_ema.ckpt (eval_run.py-loadable: cfg + state_dicts.ema_model).   # FABLE-REVIEW"""
        stop = super().on_training_epoch_end(accelerator=accelerator, ema_model=ema_model,
                                             checkpoint_managers=checkpoint_managers)
        if bool(OmegaConf.select(self.cfg, 'ksp9_save_epoch_ema', default=True)) and accelerator.is_main_process:
            import os
            from pathlib import Path

            import dill
            import torch
            policy = accelerator.unwrap_model(self.model)
            key = 'model'
            if ema_model is not None:           # the native loop has restored the live weights at this point
                ema_model.store(policy.parameters())
                ema_model.copy_to(policy.parameters())
                key = 'ema_model'
            try:
                state = cpu_state_copy(policy.state_dict())
            finally:
                if ema_model is not None:
                    ema_model.restore(policy.parameters())
            path = Path(self.output_dir) / 'checkpoints' / f'epoch_{int(self.epoch):04d}_ema.ckpt'
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + f'.tmp{os.getpid()}')
            torch.save(dict(cfg=self.cfg, state_dicts={key: state}, epoch=int(self.epoch)), tmp, pickle_module=dill)
            os.replace(tmp, path)
        return stop

    def run(self):
        import os
        self._ksp_world_size = int(os.environ.get('WORLD_SIZE', '1'))
        data = dict(DEFAULT_DATA9)
        user = OmegaConf.select(self.cfg, 'ksp9_data', default=None)
        if user is not None:
            user = OmegaConf.to_container(user, resolve=True)
            aug = dict(data['aug'])
            aug.update(user.pop('aug', None) or {})
            data.update(user)
            data['aug'] = aug
        KSP9CrossEpisodeBatchedByTaskDataset.data_config = data
        expected = 'tsbpp.cross_episode_batching.BatchPairedCanonicalDataset'
        if OmegaConf.select(self.cfg, 'task.dataset._target_') != expected:
            raise ValueError(f'KSP9 workspace requires dataset _target_={expected}')
        if self.cfg.training_state.from_state:
            self._resume_preflight(self._ksp_world_size)
        try:
            with ksp9_workspace_scope(self):
                return native_workspace.TrainPolicyWorkspace.run(self)
        finally:                                  # the step-time profiler's backward hook does not outlive the run
            policy = getattr(self.model, 'module', self.model)
            if hasattr(policy, 'remove_profile_hooks'):
                policy.remove_profile_hooks()


__all__ = ['ksp9_workspace_scope', 'warm_start_stage1', 'stage1_init_state', 'stage1_trainable', 'drop_unused_task_pe', 'KSP9TrainPolicyWorkspace']
