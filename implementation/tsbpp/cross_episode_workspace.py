"""Scoped R1 wiring into the unmodified native TrainPolicyWorkspace.run.

The original run function has no batch-dataset factory parameter. This adapter
temporarily replaces exactly that module symbol and restores it in finally.
There must be only one workspace run per process; nested/concurrent injection
is rejected. Distributed training uses one such scope independently per rank.
"""

from contextlib import contextmanager
import threading

from omegaconf import OmegaConf

from behavior_prompting.train_network.dataset.batched_dataset import BatchedByTaskDataset
from behavior_prompting.train_network.workspace import train_policy_workspace as native_workspace

from .cross_episode_batching import CrossEpisodeBatchedByTaskDataset, shared_prompt_batch_scope


_scope_lock = threading.Lock()


@contextmanager
def cross_episode_workspace_scope():
    if not _scope_lock.acquire(blocking=False):
        raise RuntimeError("Concurrent/nested shared-prompt workspace injection is unsupported")
    original = native_workspace.BatchedByTaskDataset
    try:
        if original is not BatchedByTaskDataset:
            raise RuntimeError("Native workspace batching symbol is already replaced; refusing to override it")
        native_workspace.BatchedByTaskDataset = CrossEpisodeBatchedByTaskDataset
        with shared_prompt_batch_scope():
            yield
    finally:
        native_workspace.BatchedByTaskDataset = original
        _scope_lock.release()


class CrossEpisodeTrainPolicyWorkspace(native_workspace.TrainPolicyWorkspace):
    """Use with BatchPairedCanonicalDataset and native task grouping enabled."""

    def run(self):
        expected = "tsbpp.cross_episode_batching.BatchPairedCanonicalDataset"
        if OmegaConf.select(self.cfg, "task.dataset._target_") != expected:
            raise ValueError(f"R1 shared-prompt workspace requires dataset _target_={expected}")
        if (not OmegaConf.select(self.cfg, "training.group_dataloader_by_task.enabled")
                or not OmegaConf.select(self.cfg, "task.shape_meta.use_prompting")
                or OmegaConf.select(self.cfg, "task.shape_meta.prompt_sample_mode") != "pair"):
            raise ValueError("R1 shared-prompt workspace requires native task grouping and pair prompting")
        with cross_episode_workspace_scope():
            return super().run()
