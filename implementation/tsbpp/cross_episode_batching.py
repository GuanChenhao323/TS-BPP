"""R1 shared-prompt batches, reusing native BPP data loading and task balancing.

Choose one complete prompt first, then draw queries from other episode UIDs.
The prompt retains batch dimension one. This changes pairing, not image/action
preprocessing, task quotas, or the native balanced epoch-length calculation.
"""

from contextlib import contextmanager
from contextvars import ContextVar

import json
import os

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from behavior_prompting.common.pytorch_util import add_batch_dim
from behavior_prompting.train_network.dataset.batched_dataset import BatchedByTaskDataset
from behavior_prompting.train_network.dataset.libero_replay_image_dataset import LiberoReplayImageDataset

from .aug_pool import aug_choice_weights, choose_query_rows, epoch_task_order, weighted_task_order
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

    def __init__(self, *, only_prompt=False, strict_distinct_episode=None,
                 normalizer_reference_path=None, normalizer_reference_sha256=None, **kwargs):
        if bool(normalizer_reference_path) != bool(normalizer_reference_sha256):
            raise ValueError('Pinned normalizer requires both a path and SHA-256')
        self.normalizer_reference_path = normalizer_reference_path
        self.normalizer_reference_sha256 = normalizer_reference_sha256
        if strict_distinct_episode is not None:
            raise ValueError("BatchPairedCanonicalDataset manages both views; omit strict_distinct_episode")
        shape = kwargs["shape_meta"]
        if (not shape.get("use_prompting", False) or shape.get("prompt_sample_mode") != "pair"
                or kwargs.get("sample_type", "episode") != "task" or kwargs.get("only_goal_image", False)):
            raise ValueError("BatchPairedCanonicalDataset requires task sampling with pair prompting")
        super().__init__(only_prompt=only_prompt, strict_distinct_episode=not only_prompt, **kwargs)

    def get_normalizer(self, **kwargs):
        if self.normalizer_reference_path is None:
            return super().get_normalizer(**kwargs)
        from .pinned_normalizer import load_pinned_normalizer
        return load_pinned_normalizer(self.normalizer_reference_path, self.normalizer_reference_sha256)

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

    Relocation-augmented episodes (opt-in, tsbpp.aug_pool; EXEC-FIX aug plumbing, Fable 2026-10-20 b): with
    ``aug_query_frac`` / ``aug_prompt_frac`` set on the datasets, per task with both pools the prompt is drawn with
    ``torch.multinomial`` over originals vs aug (``_choose_prompt``) and the query rows through
    ``_choose_queries`` (per row aug with probability aug_query_frac, uniform within the pool); with
    ``aug_epoch_rows='natural'`` the epoch length counts the natural query rows only. Subclasses overriding
    ``__getitem__`` must draw the rows through ``_choose_queries`` and set ``supports_aug_query_choice = True``.
    """

    supports_weighted_prompt_choice = False
    supports_aug_query_choice = False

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
        # EXEC-FIX aug plumbing (Fable 2026-10-20 b): None / {} without aug keys -> every aug branch below is skipped
        is_aug = getattr(dataset, "_is_task_aug", None)
        self._is_aug = None if is_aug is None else np.asarray(is_aug, dtype=np.bool_).copy()
        self._aug_query_frac = getattr(dataset, "aug_query_frac", None)
        aug_prompt_frac = getattr(dataset, "aug_prompt_frac", None)
        aug_epoch_rows = getattr(dataset, "aug_epoch_rows", None)
        prompt_keys = (getattr(prompt_dataset, "aug_query_frac", None), getattr(prompt_dataset, "aug_prompt_frac", None),
                       getattr(prompt_dataset, "aug_epoch_rows", None))
        if getattr(prompt_dataset, "aug_task_weight", None) != getattr(dataset, "aug_task_weight", None):
            raise ValueError("Query and prompt views disagree on aug_task_weight")
        prompt_is_aug = getattr(prompt_dataset, "_is_task_aug", None)
        if (prompt_keys != (self._aug_query_frac, aug_prompt_frac, aug_epoch_rows)
                or (self._is_aug is None) != (prompt_is_aug is None)
                or (self._is_aug is not None and not np.array_equal(self._is_aug, prompt_is_aug))):
            raise ValueError("Query and prompt views disagree on the aug pool / aug_* keys")
        self._query_aug = {}
        natural_rows = {}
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
            if self._is_aug is not None:   # EXEC-FIX aug plumbing (Fable 2026-10-20 b)
                query_aug = self._is_aug[query_tasks]
                natural_rows[task_name] = int((~query_aug).sum())
                if self._aug_query_frac is not None and query_aug.any() and not query_aug.all():
                    self._query_aug[task_name] = query_aug
                weights = aug_choice_weights(self._is_aug[self._prompt_indices[prompt_indices]], aug_prompt_frac)
                if weights is not None:
                    if task_name in self._prompt_weights:
                        raise NotImplementedError(f"Task {task_uid!r}: prompt-only and aug prompt weighting together")
                    self._prompt_weights[task_name] = torch.from_numpy(weights)
        if self._is_aug is not None and aug_epoch_rows == "natural":
            # the native epoch plan (BatchedByTaskDataset.__init__) from the NATURAL query rows: the same number of
            # batches per epoch as the run without aug episodes (cosine schedule / epochs unchanged)
            if set(natural_rows) != set(self.datasets) or min(natural_rows.values()) < 1:
                raise ValueError("aug_epoch_rows='natural' needs natural query rows in every task")
            self.dataset_index_to_task_name = epoch_task_order(
                natural_rows, self.dataloader_config["batch_size"], self.balanced)
            # Screen D amendment (Fable 2026-10-20 08:01): aug tasks drawn aug_task_weight x as often, same epoch length
            weight = getattr(dataset, "aug_task_weight", None)
            if weight is not None:
                aug_tasks = {t for t, rows in natural_rows.items() if t in self._query_aug}
                if not aug_tasks:
                    raise ValueError("aug_task_weight is set but no task has both pools")
                self.dataset_index_to_task_name = weighted_task_order(self.dataset_index_to_task_name, aug_tasks, weight)
            self.length = len(self.dataset_index_to_task_name)
        if (self._query_aug and type(self).__getitem__ is not CrossEpisodeBatchedByTaskDataset.__getitem__
                and not type(self).supports_aug_query_choice):
            raise ValueError(
                f"{type(self).__name__} overrides __getitem__ without aug query support; draw the query rows "
                "with self._choose_queries(task_name, keep) and set supports_aug_query_choice = True"
            )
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

    def _choose_queries(self, task_name, keep):
        """(dataset indices, inner DataLoader config) of one batch's query rows; keep = bool mask over the task's plan
        query rows (the prompt episode's rows excluded). Unchanged native draw (the eligible rows, the shuffling
        config) unless the task has both pools under aug_query_frac; then tsbpp.aug_pool.choose_query_rows with the
        torch RNG and an unshuffled loader over exactly those rows. EXEC-FIX aug plumbing (Fable 2026-10-20 b)"""
        eligible = self._plans[task_name][0][keep]
        flags = self._query_aug.get(task_name)
        if flags is None:
            return eligible, self.dataloader_config
        rows = choose_query_rows(eligible, flags[keep], self._aug_query_frac, self.dataloader_config["batch_size"],
                                 rand=lambda n: torch.rand(n).numpy(), randperm=lambda n: torch.randperm(n).numpy())
        if rows is None:
            return eligible, self.dataloader_config
        return rows, dict(self.dataloader_config, shuffle=False)

    def _log_aug_sample(self, task_name, prompt_dataset_index, rows):
        """Diagnostics only (runbook 8efa942: aug_query_frac_seen / aug_prompt_frac_seen): with $TSBPP_AUG_SAMPLING_LOG set
        (a directory), one json line per batch -> <dir>/aug_sampling.<pid>.jsonl. No RNG use, no effect on the batch.
        EXEC-FIX aug plumbing (Fable 2026-10-20 b)"""
        log_dir = os.environ.get("TSBPP_AUG_SAMPLING_LOG")
        if not log_dir or self._is_aug is None:
            return
        rows = np.asarray(rows, dtype=np.int64)
        q_aug = self._is_aug[self._query_indices[rows, 2].astype(np.int64)]
        p_aug = bool(self._is_aug[int(self._prompt_indices[int(prompt_dataset_index)])])
        rec = dict(task=str(task_name), both=bool(task_name in self._query_aug), n=int(len(rows)),
                   n_aug=int(q_aug.sum()), prompt_aug=p_aug, prompt_weighted=bool(task_name in self._prompt_weights))
        with open(os.path.join(log_dir, f"aug_sampling.{os.getpid()}.jsonl"), "a") as fh:
            fh.write(json.dumps(rec) + chr(10))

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
        eligible_queries, loader_config = self._choose_queries(task_name, ~same_uid[query_episodes])
        self._log_aug_sample(task_name, prompt_indices[choice], eligible_queries[:self.dataloader_config["batch_size"]]
                             if loader_config.get("shuffle") is False else eligible_queries)
        prompt = self.prompt_dataset[int(prompt_indices[choice])]["obs"]["prompt"]
        query_subset = Subset(self.dataset, eligible_queries.tolist())
        # Parent configuration fixes this inner DataLoader to num_workers=0;
        # authorization is scoped to exactly the guarded query read.
        token = _query_batch_read.set(True)
        try:
            batch = next(iter(DataLoader(query_subset, **loader_config)))
        finally:
            _query_batch_read.reset(token)
        if "prompt" in batch["obs"]:
            raise ValueError("Shared batch received an unexpected per-sample prompt")
        batch["obs"]["prompt"] = add_batch_dim(prompt)
        batch["metadata"]["task_name"] = task_name
        return batch
