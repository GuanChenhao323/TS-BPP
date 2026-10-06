"""Native BPP task quotas with prompt-first contiguous TS training batches.

This data entry point supplies all native task batches in an epoch. It does not
certify labels, calibration, workspace persistence, or benchmark readiness.
Prompt and query selection use torch RNG; outer distributed loaders own rank
sharding. Source readers do not encode or normalize inputs. The prepared-loader
resolver retains configured memory pinning and moves the completed batch.
"""
from dataclasses import dataclass
from concurrent.futures import Future, ProcessPoolExecutor
import multiprocessing

import numpy as np
import torch

from behavior_prompting.train_network.dataset.batched_dataset import BatchedByTaskDataset

from .canonical_joint_batch import CanonicalJointBatchAdapter, QueryStart


@dataclass(frozen=True)
class JointSourcePlan:
    task_name: str
    prompt_uid: str
    queries: tuple[QueryStart, ...]
    paired_prompt_uid: str | None
    third_prompt_uid: str | None
    selected_indices: tuple[int, ...]


@dataclass(frozen=True)
class JointMaterialization:
    payload: Future


_worker_source = None


def _initialize_source_worker(source, num_threads):
    global _worker_source
    if torch.cuda.is_initialized() or torch.distributed.is_initialized():
        raise RuntimeError('Source worker must remain CPU-only and outside NCCL')
    torch.set_num_threads(num_threads)
    _worker_source = source


def _materialize_worker_plan(plan):
    if _worker_source is None:
        raise RuntimeError('Source worker was not initialized')
    batch = _worker_source.materialize_plan(plan)
    if torch.cuda.is_initialized() or torch.distributed.is_initialized():
        raise RuntimeError('Source materialization initialized CUDA or NCCL')
    return batch


class JointMaterializationDataset(torch.utils.data.Dataset):
    """Keep parent planning/RNG; one spawned CPU worker reads fixed sources."""

    def __init__(self, source):
        if not isinstance(source, JointBatchedByTaskDataset):
            raise TypeError('Require the native causal task dataset')
        self.source = source
        self.executor = None

    def __len__(self):
        return len(self.source)

    def __getitem__(self, index):
        plan = self.source.plan_batch(index)
        if self.executor is None:
            self.executor = ProcessPoolExecutor(max_workers=1,
                mp_context=multiprocessing.get_context('spawn'),
                initializer=_initialize_source_worker,
                initargs=(self.source, torch.get_num_threads()))
        return JointMaterialization(self.executor.submit(_materialize_worker_plan, plan))

    def close(self):
        if self.executor is not None:
            self.executor.shutdown(wait=True)
            self.executor = None


class MaterializedJointLoader:
    """Resolve the prepared loader's own lookahead, without advancing its iterator."""

    def __init__(self, loader, source, device, *, pin_memory=False):
        self.loader, self.source, self.device = loader, source, device
        self.pin_memory = pin_memory

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        from accelerate.utils import send_to_device
        from torch.utils.data._utils.pin_memory import pin_memory
        try:
            for pending in self.loader:
                if not isinstance(pending, JointMaterialization):
                    raise TypeError('Prepared training loader must yield a fixed-source materialization')
                batch = pending.payload.result()
                if self.pin_memory:
                    batch = pin_memory(batch)
                yield send_to_device(batch, self.device, non_blocking=True)
        finally:
            self.source.close()


def take_single_joint_batch(items):
    """Picklable outer collator: each dataset item already contains one batch."""
    if len(items) != 1:
        raise ValueError('Outer TS loader must have batch_size=1')
    return items[0]


class JointBatchedByTaskDataset(BatchedByTaskDataset):
    """Preserve native balanced quotas and sample distinct-episode queries.

    Choose one complete prompt uniformly from eligible episodes of the task,
    then sample query starts without replacement from other episode UIDs. This
    has the same prompt-first distribution as the reviewed R1 baseline, not its
    exact RNG draw sequence. One query start produces a contiguous U-step unroll;
    the resulting action-target count must be included in the budget report.
    """

    def __init__(self, adapter, dataloader_config, *, balanced):
        if not isinstance(adapter, CanonicalJointBatchAdapter):
            raise TypeError('Require a canonical causal joint batch adapter')
        self.adapter = adapter
        dataset = adapter.dataset
        super().__init__(dataset, dataloader_config, dataset.shape_meta, balanced)
        self._indices = dataset.sampler.indices
        self._mask = np.asarray(dataset.sampler.mask).copy()
        self._task_to_episode = np.asarray(dataset.sampler.task_to_episode_idxs).copy()
        self._episode_uids = tuple(ref.episode_uid for ref in dataset.replay_buffer.episodes)
        self._ec = self._error_correction_mask().copy()
        if (self._indices.ndim != 2 or self._indices.shape[1] != 3
                or self._mask.dtype != np.bool_ or type(balanced) is not bool):
            raise ValueError('Native query indices, masks and task balancing are invalid')
        size = self.dataloader_config['batch_size']
        if type(size) is not int or size < 1:
            raise ValueError('Inner query batch_size must be a positive integer')
        self._plans = {}
        for task_name, subset in self.datasets.items():
            positions = np.asarray(subset.indices, dtype=np.int64)
            rows = self._indices[positions]
            episodes, tasks = rows[:, 1].astype(np.int64), rows[:, 2].astype(np.int64)
            if (not len(rows) or (rows[:, 0] < 0).any()
                    or not self._mask[tasks].all()
                    or not np.array_equal(self._task_to_episode[tasks], episodes)):
                raise ValueError('Native task subset contains invalid causal query indices')
            refs = dataset.replay_buffer.episodes
            task_uid = refs[int(episodes[0])].task_uid
            if any(refs[int(ep)].task_uid != task_uid or refs[int(ep)].role != dataset.role
                   for ep in episodes):
                raise ValueError('Task subset crosses task or dataset roles')
            prompts = [ep for ep, ref in enumerate(refs)
                       if ref.task_uid == task_uid and ref.role == dataset.role
                       and self._mask[ep] and not self._ec[ep]]
            if not prompts:
                raise ValueError('Task has no complete eligible prompt')
            minimum = size if self.dataloader_config.get('drop_last', False) else 1
            for prompt in prompts:
                available = sum(self._episode_uids[int(ep)] != self._episode_uids[prompt]
                                for ep in episodes)
                if available < minimum:
                    raise ValueError('Prompt has insufficient different-UID query rows')
                if adapter.pair_provider is not None:
                    prompt_uid = self._episode_uids[prompt]
                    allowed_prompt_uids = {self._episode_uids[ep] for ep in prompts if ep != prompt}
                    declared = tuple(uid for uid in adapter.pair_provider.candidate_prompt_uids(prompt_uid)
                                     if uid in allowed_prompt_uids)
                    chooser = getattr(adapter.pair_provider, 'choose_independent_prompt_uids', None)
                    chosen = (tuple(chooser(prompt_uid, declared, count=2))
                              if adapter.supervision_mode == 'weak_progress' and callable(chooser)
                              else declared[:1])
                    if not chosen:
                        raise ValueError('Reviewed paired training has no independent alternate prompt')
                    excluded = {prompt_uid, *chosen}
                    remaining = sum(self._episode_uids[int(ep)] not in excluded for ep in episodes)
                    if remaining < minimum:
                        raise ValueError('Reviewed prompt pair/triplet leaves insufficient native query rows')
            self._plans[task_name] = (positions, episodes, prompts)

    def _error_correction_mask(self):
        values = self.dataset.replay_buffer.is_task_error_correction
        return (np.zeros(len(self.dataset.replay_buffer.episodes), dtype=np.bool_)
                if values is None else np.asarray(values, dtype=np.bool_))

    def _check_snapshot(self):
        sampler = self.dataset.sampler
        if (sampler.indices is not self._indices
                or not np.array_equal(sampler.mask, self._mask)
                or not np.array_equal(sampler.task_to_episode_idxs, self._task_to_episode)
                or not np.array_equal(self._error_correction_mask(), self._ec)):
            raise ValueError('Native epoch selection changed; rebuild the joint task dataset')

    def plan_batch(self, index):
        self._check_snapshot()
        task_name = self.dataset_index_to_task_name[index]
        positions, episodes, prompts = self._plans[task_name]
        prompt_episode = prompts[int(torch.randint(len(prompts), (1,)))]
        prompt_uid = self._episode_uids[prompt_episode]
        alternate_uid, third_uid = None, None
        if self.adapter.pair_provider is not None:
            declared = tuple(self.adapter.pair_provider.candidate_prompt_uids(prompt_uid))
            alternatives = tuple(self._episode_uids[ep] for ep in prompts
                                 if ep != prompt_episode and self._episode_uids[ep] in declared)
            chooser = getattr(self.adapter.pair_provider, 'choose_independent_prompt_uids', None)
            if self.adapter.supervision_mode == 'weak_progress' and callable(chooser):
                chosen = tuple(chooser(prompt_uid, alternatives, count=2))
            else:
                chosen = (() if not alternatives else
                          (alternatives[int(torch.randint(len(alternatives), (1,)))],))
            alternate_uid = chosen[0] if chosen else None
            third_uid = chosen[1] if len(chosen) > 1 else None
        excluded = {uid for uid in (prompt_uid, alternate_uid, third_uid) if uid is not None}
        keep = np.array([self._episode_uids[int(ep)] not in excluded for ep in episodes], dtype=bool)
        eligible = positions[keep]
        size = min(self.dataloader_config['batch_size'], len(eligible))
        selected = eligible[torch.randperm(len(eligible))[:size].numpy()]
        queries = [QueryStart(self._episode_uids[int(row[1])], int(row[0]))
                   for row in self._indices[selected]]
        return JointSourcePlan(task_name, prompt_uid, tuple(queries), alternate_uid, third_uid,
                               tuple(int(position) for position in selected))

    def materialize_plan(self, plan):
        self._check_snapshot()
        if not isinstance(plan, JointSourcePlan) or plan.task_name not in self._plans:
            raise ValueError('Require a source plan from the current native task dataset')
        selected = np.asarray(plan.selected_indices, dtype=np.int64)
        positions = self._plans[plan.task_name][0]
        if (not len(selected) or len(np.unique(selected)) != len(selected)
                or not np.isin(selected, positions).all()):
            raise ValueError('Source plan query indices must belong to the selected native task')
        queries = tuple(QueryStart(self._episode_uids[int(row[1])], int(row[0]))
                        for row in self._indices[selected])
        if queries != plan.queries:
            raise ValueError('Source plan query identities disagree with the native source indices')
        prompt_uid, alternate_uid, third_uid = (plan.prompt_uid, plan.paired_prompt_uid,
                                               plan.third_prompt_uid)
        excluded = {uid for uid in (prompt_uid, alternate_uid, third_uid) if uid is not None}
        batch = self.adapter.build_batch(
            prompt_uid, queries, paired_prompt_uid=alternate_uid, third_prompt_uid=third_uid)
        batch['sampling'] = dict(task_name=plan.task_name, native_epoch_batches=len(self),
                                 native_query_indices=selected.tolist(),
                                 prompt_first=True, distinct_episode=True,
                                 paired_prompt_reserved=alternate_uid,
                                 third_progress_prompt_reserved=third_uid,
                                 prompt_uids_excluded_from_queries=sorted(excluded),
                                 contiguous_unroll_steps=self.adapter.unroll_steps,
                                 action_target_budget_multiplier_max=self.adapter.unroll_steps,
                                 valid_action_targets=sum(int(step['action_valid'].sum())
                                                          for step in batch['steps']))
        return batch

    def __getitem__(self, index):
        return self.materialize_plan(self.plan_batch(index))


class JointValidationDataset(torch.utils.data.Dataset):
    """Cover every native validation query exactly once with strict R1 pairs.

    Group the deterministic per-query prompt assignments only to share prompt
    encoding; grouping changes batch order, not query eligibility or pairing.
    Validation never uses the randomized training task-quota sampler.
    """
    def __init__(self, adapter, *, batch_size, seed, native_query_positions=None):
        from .canonical_libero_dataset import _distinct_episode_prompt_indices
        if (not isinstance(adapter, CanonicalJointBatchAdapter) or adapter.dataset.role != 'val'
                or type(batch_size) is not int or batch_size < 1 or type(seed) is not int):
            raise ValueError('Require a validation adapter, positive batch size and integer seed')
        self.adapter = adapter
        sampler = adapter.dataset.sampler
        self._indices = sampler.indices
        self._mask = sampler.mask.copy()
        self._ec = adapter.dataset.replay_buffer.is_task_error_correction
        self._ec = None if self._ec is None else np.asarray(self._ec).copy()
        self.prompt_indices = _distinct_episode_prompt_indices(sampler, role='val', seed=seed)
        positions = (np.arange(len(self._indices), dtype=np.int64) if native_query_positions is None
                     else np.asarray(native_query_positions))
        if (positions.ndim != 1 or not np.issubdtype(positions.dtype, np.integer)
                or len(np.unique(positions)) != len(positions)
                or (positions < 0).any() or (positions >= len(self._indices)).any()):
            raise ValueError('Native validation selection must contain unique in-range integer query positions')
        self.plans = []
        groups = {}
        refs = adapter.dataset.replay_buffer.episodes
        for position in positions:
            native, prompt_position = self._indices[position], self.prompt_indices[position]
            query = QueryStart(refs[int(native[1])].episode_uid, int(native[0]))
            if adapter.supervision_mode == 'weak_progress':
                chosen = adapter.progress_prompt_uids_for_query(
                    refs[int(prompt_position)].episode_uid, query, count=2)
                alternate = chosen[0] if chosen else None
                third = chosen[1] if len(chosen) > 1 else None
            else:
                alternate = adapter.paired_prompt_uid_for_query(
                    refs[int(prompt_position)].episode_uid, query)
                third = None
            groups.setdefault((int(prompt_position), alternate, third), []).append(position)
        for (prompt_position, alternate, third), positions in groups.items():
            for start in range(0, len(positions), batch_size):
                self.plans.append((prompt_position, np.asarray(positions[start:start + batch_size]),
                                   alternate, third))

    def __len__(self):
        return len(self.plans)

    def __getitem__(self, index):
        sampler = self.adapter.dataset.sampler
        current_ec = self.adapter.dataset.replay_buffer.is_task_error_correction
        if (sampler.indices is not self._indices or not np.array_equal(sampler.mask, self._mask)
                or not np.array_equal(current_ec, self._ec)):
            raise ValueError('Validation epoch selection changed; rebuild its joint batches')
        prompt_position, positions, alternate, third = self.plans[index]
        refs = self.adapter.dataset.replay_buffer.episodes
        queries = [QueryStart(refs[int(row[1])].episode_uid, int(row[0]))
                   for row in self._indices[positions]]
        batch = self.adapter.build_batch(
            refs[prompt_position].episode_uid, queries,
            paired_prompt_uid=alternate, third_prompt_uid=third)
        batch['sampling'] = dict(native_query_indices=positions.tolist(),
            validation_queries_exactly_once=True, deterministic_distinct_episode=True,
            valid_action_targets=sum(int(step['action_valid'].sum()) for step in batch['steps']))
        return batch
