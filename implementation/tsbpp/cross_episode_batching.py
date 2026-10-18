"""R1 shared-prompt batches, reusing native BPP data loading and task balancing.

Choose one complete prompt first, then draw queries from other episode UIDs.
The prompt retains batch dimension one. This changes pairing, not image/action
preprocessing, task quotas, or the native balanced epoch-length calculation.
"""

from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from behavior_prompting.common.pytorch_util import add_batch_dim
from behavior_prompting.train_network.dataset.batched_dataset import BatchedByTaskDataset
from behavior_prompting.train_network.dataset.libero_replay_image_dataset import LiberoReplayImageDataset

from .canonical_libero_dataset import (PROMPT_ONLY_META, CanonicalLiberoDataset, EmptyCanonicalValidationDataset,
                                       prompt_choice_weights)


_shared_batch_scope = ContextVar("tsbpp_shared_prompt_batch_scope", default=False)
_query_batch_read = ContextVar("tsbpp_shared_prompt_query_read", default=False)


@contextmanager
def shared_prompt_batch_scope():
    """Authorize the explicit query-only view during the R1 workspace run.

    Standalone users use this scope to enable the query-only view before
    constructing CrossEpisodeBatchedByTaskDataset. That adapter controls the
    subsequent reads itself, including in spawned DataLoader workers. The
    native workspace and CanonicalLiberoDataset are not affected.
    """
    token = _shared_batch_scope.set(True)
    try:
        yield
    finally:
        _shared_batch_scope.reset(token)


class BatchPairedCanonicalDataset(CanonicalLiberoDataset):
    """Explicit R1 dataset for the shared-prompt workspace adapter.

    Main-view standalone/action-MSE pairs and validation remain strict. Only
    the named batch adapter may consume the query-only view. An only_prompt
    view enumerates eligible prompts without inventing an associated query.
    Use this class without the standalone strict_distinct_episode option.
    """

    def __init__(self, *, only_prompt=False, strict_distinct_episode=None, **kwargs):
        if strict_distinct_episode is not None:
            raise ValueError("BatchPairedCanonicalDataset manages both views; omit strict_distinct_episode")
        shape = kwargs["shape_meta"]
        if (not shape.get("use_prompting", False) or shape.get("prompt_sample_mode") != "pair"
                or kwargs.get("sample_type", "episode") != "task" or kwargs.get("only_goal_image", False)):
            raise ValueError("BatchPairedCanonicalDataset requires task sampling with pair prompting")
        super().__init__(only_prompt=only_prompt, strict_distinct_episode=not only_prompt, **kwargs)

    def get_validation_dataset(self):
        if self._constructor["expected_val_demos"] == 0:
            return EmptyCanonicalValidationDataset(self)
        arguments = dict(self._constructor)
        arguments.update(only_prompt=False, strict_distinct_episode=True)
        return CanonicalLiberoDataset(role="val", **arguments)

    def set_ignore_prompt(self, ignore_prompt: bool):
        if ignore_prompt:
            if self.only_prompt or not _shared_batch_scope.get():
                raise ValueError("Query-only reads require the explicit shared_prompt_batch_scope and batch adapter")
            # Deliberately bypass only the standalone dataset's prohibition:
            # CrossEpisodeBatchedByTaskDataset supplies and validates the pair.
            return LiberoReplayImageDataset.set_ignore_prompt(self, True)
        return super().set_ignore_prompt(False)

    def requires_epoch_shuffle(self):
        # The native workspace checks this on the main view after ignoring its
        # per-sample prompts. Keep it true so strict validation/action-MSE pairs
        # refresh and batch-index plans are recreated at each epoch.
        return not self.only_prompt

    def __getitem__(self, idx):
        if self.get_ignore_prompt() and not _query_batch_read.get():
            raise ValueError("Read query-only samples through CrossEpisodeBatchedByTaskDataset, not directly")
        return super().__getitem__(idx)


class CrossEpisodeBatchedByTaskDataset(BatchedByTaskDataset):
    """Native task balancing with prompt-first, different-episode queries.

    Randomness uses the same torch worker/global RNG as native prompt choice
    and the original DataLoader configuration. R1 consumes draws in the new
    prompt-first order; it does not claim identical random pairs to R0.

    KSP generated data (opt-in, see KSP_INTEGRATION.md): prompt-only segments
    are never query rows; with ``prompt_only_prompt_prob`` set on the datasets
    and both pools present for a task, the prompt is drawn with
    ``torch.multinomial`` over natural vs prompt-only pools instead of the
    uniform ``torch.randint`` (same torch RNG). Subclasses that override
    ``__getitem__`` must draw through ``_choose_prompt`` and set
    ``supports_weighted_prompt_choice = True`` to be used with weighting.
    """

    supports_weighted_prompt_choice = False

    def __init__(self, dataset, dataloader_config, shape_meta, balanced, prompt_dataset=None):
        if (not isinstance(dataset, BatchPairedCanonicalDataset) or dataset.only_prompt
                or not isinstance(prompt_dataset, BatchPairedCanonicalDataset) or not prompt_dataset.only_prompt):
            raise ValueError("R1 batching requires explicit main and only_prompt BatchPairedCanonicalDataset views")
        if dataset.replay_buffer is not prompt_dataset.replay_buffer or dataset.role != prompt_dataset.role:
            raise ValueError("Shared prompt/query views must reuse the same canonical role-filtered replay buffer")
        if not dataset.get_ignore_prompt():
            raise ValueError("Main dataset must ignore individual prompts inside shared_prompt_batch_scope")
        super().__init__(dataset, dataloader_config, shape_meta, balanced, prompt_dataset)
        self._query_indices = dataset.sampler.indices
        self._prompt_indices = prompt_dataset.sampler.prompt_indices
        self._plans = {}
        replay = dataset.replay_buffer
        roles = np.asarray(replay.meta["episode_roles"])
        task_uids = np.asarray(replay.meta["task_uids"])
        episode_uids = np.asarray(replay.meta["episode_uids"])
        task_to_episode = dataset.sampler.task_to_episode_idxs
        self._episode_uids = episode_uids
        self._task_to_episode = task_to_episode
        self._query_mask = dataset.sampler.mask.copy()
        self._prompt_mask = prompt_dataset.sampler.mask.copy()
        is_ec = replay.is_task_error_correction
        self._is_ec = None if is_ec is None else np.asarray(is_ec).copy()
        prompt_only = replay.meta.get(PROMPT_ONLY_META)
        self._is_prompt_only = None if prompt_only is None else np.asarray(prompt_only, dtype=np.bool_).copy()
        prompt_prob = getattr(dataset, "prompt_only_prompt_prob", None)
        if getattr(prompt_dataset, "prompt_only_prompt_prob", None) != prompt_prob:
            raise ValueError("Query and prompt views disagree on prompt_only_prompt_prob")
        self._prompt_weights = {}
        minimum = self.dataloader_config["batch_size"] if self.dataloader_config.get("drop_last", False) else 1
        for task_name, query_subset in self.datasets.items():
            query_indices = np.asarray(query_subset.indices, dtype=np.int64)
            rows = self._query_indices[query_indices]
            query_episodes, query_tasks = rows[:, 1].astype(np.int64), rows[:, 2].astype(np.int64)
            if (not self._query_mask[query_tasks].all() or not (roles[query_episodes] == dataset.role).all()
                    or not np.array_equal(task_to_episode[query_tasks], query_episodes)
                    or len(np.unique(task_uids[query_episodes])) != 1):
                raise ValueError(f"Task {task_name!r} has invalid query task/role/mask metadata")
            task_uid = task_uids[query_episodes[0]]
            if self._is_prompt_only is not None and self._is_prompt_only[query_tasks].any():
                raise ValueError(f"Task {task_uid!r} has prompt-only segments among its query rows")
            if task_name not in self.prompt_datasets:
                raise ValueError(f"Task {task_uid!r} has no prompt view in role {dataset.role!r}")
            prompt_indices = np.asarray(self.prompt_datasets[task_name].indices, dtype=np.int64)
            prompt_tasks = self._prompt_indices[prompt_indices]
            prompt_episodes = task_to_episode[prompt_tasks]
            allowed = (self._query_mask[prompt_tasks] & self._prompt_mask[prompt_tasks]
                       & (roles[prompt_episodes] == dataset.role) & (task_uids[prompt_episodes] == task_uid))
            if self._is_ec is not None:
                allowed &= ~self._is_ec[prompt_tasks].astype(bool)
            prompt_indices, prompt_episodes = prompt_indices[allowed], prompt_episodes[allowed]
            if not len(prompt_indices):
                raise ValueError(f"Task {task_uid!r}, role {dataset.role!r} has no complete non-EC prompt after masks")
            # Check every eligible prompt before consuming any RNG or samples.
            # No rejection sampling or fallback to the prompt's own episode.
            unique_episodes, counts = np.unique(query_episodes, return_counts=True)
            uid_counts = {}
            for episode, count in zip(unique_episodes, counts):
                uid = episode_uids[episode]
                uid_counts[uid] = uid_counts.get(uid, 0) + int(count)
            for episode in prompt_episodes:
                remaining = len(query_indices) - uid_counts.get(episode_uids[episode], 0)
                if remaining < minimum:
                    raise ValueError(
                        f"Task {task_uid!r}, role {dataset.role!r}, prompt {episode_uids[episode]!r}: "
                        f"only {remaining} different-UID query samples; need {minimum} "
                        f"with batch_size={self.dataloader_config['batch_size']} and "
                        f"drop_last={self.dataloader_config.get('drop_last', False)}"
                    )
            self._plans[task_name] = (query_indices, query_episodes, prompt_indices, prompt_episodes)
            if self._is_prompt_only is not None:
                weights = prompt_choice_weights(
                    self._is_prompt_only[self._prompt_indices[prompt_indices]], prompt_prob)
                if weights is not None:
                    self._prompt_weights[task_name] = torch.from_numpy(weights)
        if (self._prompt_weights and type(self).__getitem__ is not CrossEpisodeBatchedByTaskDataset.__getitem__
                and not type(self).supports_weighted_prompt_choice):
            raise ValueError(
                f"{type(self).__name__} overrides __getitem__ without weighted prompt support; draw the prompt "
                "with self._choose_prompt(task_name) and set supports_weighted_prompt_choice = True"
            )

    def _choose_prompt(self, task_name):
        """Index into the task's plan prompt arrays, drawn with the torch RNG.

        Uniform torch.randint (the unchanged R1 draw) unless weighted prompt
        choice applies to this task.
        """
        weights = self._prompt_weights.get(task_name)
        if weights is None:
            return torch.randint(0, len(self._plans[task_name][2]), (1,)).item()
        return torch.multinomial(weights, 1).item()

    def _check_snapshot(self):
        dataset, prompts = self.dataset, self.prompt_dataset
        is_ec = dataset.replay_buffer.is_task_error_correction
        ec_same = (is_ec is None and self._is_ec is None) or (
            is_ec is not None and self._is_ec is not None and np.array_equal(is_ec, self._is_ec))
        if (dataset.sampler.indices is not self._query_indices
                or prompts.sampler.prompt_indices is not self._prompt_indices
                or not np.array_equal(dataset.sampler.mask, self._query_mask)
                or not np.array_equal(prompts.sampler.mask, self._prompt_mask) or not ec_same):
            raise ValueError("Pairing indices/masks changed; recreate the batched dataset after epoch refresh")
        if not dataset.get_ignore_prompt():
            raise ValueError("Shared batch query view unexpectedly contains individual prompts")

    def __getitem__(self, idx):
        self._check_snapshot()
        task_name = self.dataset_index_to_task_name[idx]
        query_indices, query_episodes, prompt_indices, prompt_episodes = self._plans[task_name]
        choice = self._choose_prompt(task_name)
        prompt_episode = prompt_episodes[choice]
        prompt_uid = self._episode_uids[prompt_episode]
        # Compare UIDs once per episode, not long strings for every frame.
        same_uid = self._episode_uids == prompt_uid
        eligible_queries = query_indices[~same_uid[query_episodes]]
        prompt = self.prompt_dataset[int(prompt_indices[choice])]["obs"]["prompt"]
        query_subset = Subset(self.dataset, eligible_queries.tolist())
        # Parent configuration fixes this inner DataLoader to num_workers=0;
        # authorization is scoped to exactly the guarded query read.
        token = _query_batch_read.set(True)
        try:
            batch = next(iter(DataLoader(query_subset, **self.dataloader_config)))
        finally:
            _query_batch_read.reset(token)
        if "prompt" in batch["obs"]:
            raise ValueError("Shared batch received an unexpected per-sample prompt")
        batch["obs"]["prompt"] = add_batch_dim(prompt)
        batch["metadata"]["task_name"] = task_name
        return batch
