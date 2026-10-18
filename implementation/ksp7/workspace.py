"""KSP v7.2 workspace: R1's resumable shared-prompt workspace with KSP7 batches (event frames, raw chunked actions,
online time-warp, query tags) and the per-rank total step count for the schedules. Trains FROM SCRATCH (no warm
start; the ViTs start from CLIP exactly as BPP)."""

from __future__ import annotations

import threading
from contextlib import contextmanager

from omegaconf import OmegaConf

from behavior_prompting.train_network.dataset.batched_dataset import BatchedByTaskDataset
from behavior_prompting.train_network.workspace import train_policy_workspace as native_workspace

from tsbpp.cross_episode_batching import shared_prompt_batch_scope
from tsbpp.resumable_workspace import ResumableCrossEpisodeTrainPolicyWorkspace

from .data import DEFAULT_PLAN, DEFAULT_WARP, KSP7CrossEpisodeBatchedByTaskDataset

_lock = threading.Lock()


@contextmanager
def ksp7_workspace_scope(workspace):
    if not _lock.acquire(blocking=False):
        raise RuntimeError('Concurrent/nested KSP7 workspace scopes are unsupported')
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
        native_workspace.BatchedByTaskDataset = KSP7CrossEpisodeBatchedByTaskDataset
        native_workspace.get_scheduler = capture_scheduler
        with shared_prompt_batch_scope():
            yield
    finally:
        native_workspace.BatchedByTaskDataset = original_batched
        native_workspace.get_scheduler = original_scheduler
        _lock.release()


class KSP7TrainPolicyWorkspace(ResumableCrossEpisodeTrainPolicyWorkspace):
    ksp_warm_start_report = None

    def run(self):
        import os
        self._ksp_world_size = int(os.environ.get('WORLD_SIZE', '1'))
        warp = dict(DEFAULT_WARP)
        user = OmegaConf.select(self.cfg, 'ksp_data.warp', default=None)
        if user is not None:
            warp.update(OmegaConf.to_container(user, resolve=True))
        KSP7CrossEpisodeBatchedByTaskDataset.warp_config = warp
        plan = dict(DEFAULT_PLAN)
        user = OmegaConf.select(self.cfg, 'ksp_data.plan', default=None)
        if user is not None:
            plan.update(OmegaConf.to_container(user, resolve=True))
        KSP7CrossEpisodeBatchedByTaskDataset.plan_config = plan
        expected = 'tsbpp.cross_episode_batching.BatchPairedCanonicalDataset'
        if OmegaConf.select(self.cfg, 'task.dataset._target_') != expected:
            raise ValueError(f'KSP7 workspace requires dataset _target_={expected}')
        if self.cfg.training_state.from_state:
            self._resume_preflight(self._ksp_world_size)
        with ksp7_workspace_scope(self):
            return native_workspace.TrainPolicyWorkspace.run(self)
