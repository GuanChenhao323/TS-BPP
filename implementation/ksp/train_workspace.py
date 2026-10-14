"""KSP workspace: R1's resumable shared-prompt workspace + (i) KSP batches with
counterfactual time-warp, (ii) warm start from a BPP checkpoint, (iii) per-rank total
step count for the KSP schedules (captured from the native LR scheduler construction)."""

from __future__ import annotations

import threading
from contextlib import contextmanager

from omegaconf import OmegaConf

from behavior_prompting.train_network.dataset.batched_dataset import BatchedByTaskDataset
from behavior_prompting.train_network.workspace import train_policy_workspace as native_workspace

from tsbpp.cross_episode_batching import shared_prompt_batch_scope
from tsbpp.resumable_workspace import ResumableCrossEpisodeTrainPolicyWorkspace

from .data.ksp_batching import DEFAULT_BELIEF, DEFAULT_WARP, KSPCrossEpisodeBatchedByTaskDataset
from .model.warmstart import warm_start_from_bpp

_lock = threading.Lock()


@contextmanager
def ksp_workspace_scope(workspace):
    if not _lock.acquire(blocking=False):
        raise RuntimeError('Concurrent/nested KSP workspace scopes are unsupported')
    original_batched = native_workspace.BatchedByTaskDataset
    original_scheduler = native_workspace.get_scheduler

    def capture_scheduler(*args, **kwargs):
        total = kwargs.get('num_training_steps')
        world = max(1, int(getattr(workspace, '_ksp_world_size', 1)))
        policy = workspace.model
        if total is not None and getattr(policy, 'ksp_total_train_steps', 'missing') is None:
            policy.ksp_total_train_steps = max(1, int(total) // world)
        return original_scheduler(*args, **kwargs)

    try:
        if original_batched is not BatchedByTaskDataset:
            raise RuntimeError('Native batching symbol already replaced; refusing to override')
        native_workspace.BatchedByTaskDataset = KSPCrossEpisodeBatchedByTaskDataset
        native_workspace.get_scheduler = capture_scheduler
        with shared_prompt_batch_scope():
            yield
    finally:
        native_workspace.BatchedByTaskDataset = original_batched
        native_workspace.get_scheduler = original_scheduler
        _lock.release()


class KSPTrainPolicyWorkspace(ResumableCrossEpisodeTrainPolicyWorkspace):
    def __init__(self, cfg, output_dir=None):
        super().__init__(cfg, output_dir=output_dir)
        init = OmegaConf.select(cfg, 'ksp_init', default=None)
        self.ksp_warm_start_report = None
        if init is not None and init.get('checkpoint') and not OmegaConf.select(cfg, 'training_state.from_state'):
            self.ksp_warm_start_report = warm_start_from_bpp(
                self.model, init.checkpoint, keep_checkpoint_normalizer=bool(init.get('keep_checkpoint_normalizer', True)))

    def run(self):
        import os
        self._ksp_world_size = int(os.environ.get('WORLD_SIZE', '1'))
        warp = dict(DEFAULT_WARP)
        user = OmegaConf.select(self.cfg, 'ksp_data.warp', default=None)
        if user is not None:
            warp.update(OmegaConf.to_container(user, resolve=True))
        KSPCrossEpisodeBatchedByTaskDataset.warp_config = warp
        belief = dict(DEFAULT_BELIEF)
        user = OmegaConf.select(self.cfg, 'ksp_data.belief', default=None)
        if user is not None:
            belief.update(OmegaConf.to_container(user, resolve=True))
        belief['mix'] = tuple(float(x) for x in belief['mix'])
        KSPCrossEpisodeBatchedByTaskDataset.belief_config = belief
        expected = 'tsbpp.cross_episode_batching.BatchPairedCanonicalDataset'
        if OmegaConf.select(self.cfg, 'task.dataset._target_') != expected:
            raise ValueError(f'KSP workspace requires dataset _target_={expected}')
        # Bypass CrossEpisodeTrainPolicyWorkspace.run's own scope; keep EpochResumeMixin.run preflight.
        if self.cfg.training_state.from_state:
            self._resume_preflight(self._ksp_world_size)
        with ksp_workspace_scope(self):
            return native_workspace.TrainPolicyWorkspace.run(self)
