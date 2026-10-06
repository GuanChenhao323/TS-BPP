"""Explicit canonical R1 sources -> one shared prompt and contiguous joint U=4.

Usage with an already constructed CanonicalLiberoDataset::

    adapter = CanonicalJointBatchAdapter(dataset, clock_provider=clocks.__getitem__,
                                        model_version="pinned-training-config")
    batch = adapter.build_batch(prompt_uid, [QueryStart(query_uid, 12)])
    loss = policy(batch)  # prepare_training_batch runs inside model forward

Clock providers receive an episode UID and return ReviewedEpisodeClock. Quality
providers receive ONLY a single query's observed history/current observation;
supervision providers receive a frozen identity/time request, never model output.
Their receipts must be verified by the caller's reviewed registry. This module
checks source binding, not the scientific validity of an arbitrary receipt.

Missing quality is a conservative unknown sentinel, not measured poor quality.
The adapter never certifies formal_ready: W quality, calibration, compatible
invariance pairs, training workspace and endpoint-matched baseline remain separate
contracts. No normalizer, weak label, success flag or cache is produced here.
"""
from dataclasses import dataclass
import re
from types import MappingProxyType

import h5py
import numpy as np
import torch

from .causal_history import build_causal_unroll, read_native_histories
from .hdf5_replay import _local_dataset, _native_lowdim_values
from .structured_batching import collate_causal_unroll


@dataclass(frozen=True)
class QueryStart:
    episode_uid: str
    start_query: int  # logical R1 query index, NOT the raw action index


@dataclass(frozen=True)
class ReviewedEpisodeClock:
    episode_uid: str
    time_contract_sha256: str
    source_manifest_sha256: str
    receipt_sha256: str
    obs_time: np.ndarray             # raw observation availability [T]
    action_time: np.ndarray          # raw command issue [T]
    action_end_time: np.ndarray      # raw execution completion [T]
    execution_valid: np.ndarray      # observed execution, not imitation quality
    imitation_valid: np.ndarray      # independently supplied target eligibility
    manual_reset: np.ndarray         # explicit control-plane record [T]


@dataclass(frozen=True)
class CausalQualityInput:
    episode_uid: str
    observation_index: int
    observation_time: float
    time_contract_sha256: str
    current_obs: dict
    history: dict


@dataclass(frozen=True)
class ReviewedQueryQuality:
    episode_uid: str
    observation_index: int
    time_contract_sha256: str
    receipt_sha256: str
    quality: float
    history_sufficient: bool


@dataclass(frozen=True)
class ScoredAttemptReference:
    """Loss-only identity of the observed anchor used by effect scoring.

    This is model-owned execution bookkeeping, never a supplied stage label.
    Capture it before the runtime consumes current scores or starts a new
    attempt. None in a request means no attempt anchor existed at scoring.
    """
    observation_index: int
    observation_time: float
    attempt_id: int

    def __post_init__(self):
        if (type(self.observation_index) is not int or self.observation_index < 0
                or type(self.attempt_id) is not int or self.attempt_id < 0
                or type(self.observation_time) is not float or not np.isfinite(self.observation_time)):
            raise ValueError("Scored attempt reference requires a real index, clock and attempt identity")


@dataclass(frozen=True)
class ObservedComparisonReference:
    """Actual past observation used by the training comparison readouts."""
    observation_index: int
    observation_time: float

    def __post_init__(self):
        if (type(self.observation_index) is not int or self.observation_index < 0
                or type(self.observation_time) is not float or not np.isfinite(self.observation_time)):
            raise ValueError('Comparison reference requires a real observation index and clock')


@dataclass(frozen=True)
class SupervisionRequest:
    prompt_uid: str
    query_uids: tuple
    role: str
    time_contract_sha256: str
    observation_indices: tuple
    query_windows: tuple
    attempt_references: tuple[ScoredAttemptReference | None, ...]
    comparison_references: tuple[ObservedComparisonReference | None, ...]
    task_uid: str | None = None
    prompt_source_sha256: str | None = None
    query_source_sha256: tuple[str, ...] = ()

    def __post_init__(self):
        if (len(self.attempt_references) != len(self.query_uids)
                or any(r is not None and not isinstance(r, ScoredAttemptReference)
                       for r in self.attempt_references)):
            raise ValueError("Loss request requires an explicit scored attempt reference for every row")
        if (len(self.comparison_references) != len(self.query_uids)
                or any(r is not None and not isinstance(r, ObservedComparisonReference)
                       for r in self.comparison_references)):
            raise ValueError('Loss request requires an explicit comparison reference for every row')
        if self.task_uid is not None and (not isinstance(self.task_uid, str) or not self.task_uid):
            raise ValueError('Optional supervision task UID must be nonempty text')
        if self.prompt_source_sha256 is not None and not _sha(self.prompt_source_sha256):
            raise ValueError('Optional prompt supervision source requires SHA256')
        if self.query_source_sha256:
            if (len(self.query_source_sha256) != len(self.query_uids)
                    or any(not _sha(value) for value in self.query_source_sha256)):
                raise ValueError('Optional query supervision sources require one SHA256 per row')


def _sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def build_canonical_prompt(replay, uid, clock, indices, *, rgb_keys, obs_keys):
    """One complete R1 behavior prompt for training or held-out evaluation.

    The caller validates the source role and its train/eval time contract.
    This function does not admit a demonstration into a loss or infer stages.
    """
    from behavior_prompting.train_network.dataset.libero_replay_image_dataset import _receding_rgb_numpy_thwc_to_float_chw
    positions = {ref.episode_uid: position for position, ref in enumerate(replay.episodes)}
    position = positions[uid]
    ref = replay.episodes[position]
    if clock['manual_reset'].any() or not clock['execution_valid'][indices.act_source_index].all():
        raise ValueError('Complete prompt cannot cross reset or contain unverified/unexecuted actions')
    n, ca = indices.logical_length, 20
    starts = np.arange(0, n, ca, dtype=np.int64)
    offset = 0 if position == 0 else int(replay.episode_ends[position - 1])
    terminal = replay.get_terminal_observation(uid)
    if terminal.obs_source_index != ref.length - 1 or terminal.action_source_index is not None:
        raise ValueError('Prompt endpoint must be the separate real terminal observation')
    observations = {}
    for key in obs_keys:
        values = np.concatenate((replay[key][offset + starts], terminal.obs[key][None]), axis=0)
        if key in rgb_keys:
            values = _receding_rgb_numpy_thwc_to_float_chw(values)
        observations[key] = torch.from_numpy(np.asarray(values).copy())
    actions = torch.zeros(len(starts), ca, 10)
    actions.view(-1, 10)[:n] = torch.from_numpy(replay['action'][offset:offset + n].copy())
    valid = torch.zeros(len(starts), ca, dtype=torch.bool)
    valid.view(-1)[:n] = True
    times = torch.full(valid.shape, float('nan'), dtype=torch.float64)
    times.view(-1)[:n] = torch.from_numpy(clock['action_time'][indices.act_source_index].copy())
    obs_times = torch.from_numpy(clock['obs_time'][indices.obs_source_index[starts]].copy())
    return dict(chunk_obs={key: value[:-1] for key, value in observations.items()}, actions=actions,
        action_valid=valid, chunk_valid=valid.any(-1),
        obs_times={key: obs_times.clone() for key in obs_keys}, action_times=times,
        terminal_obs={key: value[-1] for key, value in observations.items()},
        terminal_time=torch.tensor(clock['obs_time'][terminal.obs_source_index], dtype=torch.float64))


class CanonicalJointBatchAdapter:
    """Read explicit batch selections; do not invent a task sampling distribution.

    The caller selects one prompt FIRST, then query starts from other episodes
    of its task and role. All valid unroll starts must remain in the native
    sampler's allowed index set. Validation requires its own role='val' dataset.
    Initially supports the actual LIBERO delta-action, full-task, 20 Hz protocol
    and original 20-action prompt chunks. Other protocols fail explicitly.
    """
    def __init__(self, dataset, *, clock_provider, model_version,
                 quality_provider=None, supervision_provider=None, pair_provider=None,
                 unroll_steps=4, history_size=8, max_history_seconds=2.0,
                 query_stride=1, supervision_mode="weak_obs", visual_history='dense'):
        from .structured_supervision import SUPERVISION_MODES
        if supervision_mode not in SUPERVISION_MODES:
            raise ValueError("Require W or a separately approved P diagnostic mode")
        from .canonical_libero_dataset import CanonicalLiberoDataset
        if (not isinstance(dataset, CanonicalLiberoDataset) or dataset.role not in {"train", "val"}
                or dataset.time_protocol != "r1_post_action"):
            raise ValueError("Require an explicit train/val canonical R1 dataset")
        if not callable(clock_provider) or not isinstance(model_version, str) or not model_version:
            raise ValueError("Require a clock provider and explicit model version")
        if any(p is not None and not callable(p) for p in (quality_provider, supervision_provider, pair_provider)):
            raise ValueError("Optional providers must be callable")
        if supervision_mode == "weak_progress" and supervision_provider is not None:
            raise ValueError("Final W-CRPA forbids static/P supervision providers")
        if pair_provider is not None and any(not callable(getattr(pair_provider, name, None))
                                            for name in ('candidate_prompt_uids', 'choose_prompt_uid')):
            raise ValueError('Pair provider must declare reviewed candidate prompt identities for sampling')
        if any(type(v) is not int or v < 1 for v in (unroll_steps, history_size, query_stride)):
            raise ValueError("Unroll, history size and stride must be positive integers")
        shape, sampler, replay = dataset.shape_meta, dataset.sampler, dataset.replay_buffer
        if (shape["action"].get("rep") != "delta" or shape["action"].get("down_sample_steps", 1) != 1
                or shape["prompt_chunk_n_actions"] != 20 or sampler.sample_type != "task"
                or sampler.only_prompt or sampler.only_goal_image):
            raise ValueError("Require native delta/20Hz actions, 20-action prompt chunks and task query sampling")
        if (replay.n_tasks != replay.n_episodes or not np.array_equal(
                sampler.task_to_episode_idxs, np.arange(replay.n_episodes))):
            raise ValueError("This adapter supports only canonical full-episode task segments")
        self.rgb_keys = tuple(k for k in replay.rgb_keys if not shape["obs"][k].get("ignore_by_policy", False))
        self.lowdim_keys = tuple(k for k in replay.lowdim_keys if not shape["obs"][k].get("ignore_by_policy", False))
        self.obs_keys = self.rgb_keys + self.lowdim_keys
        if not self.rgb_keys or any(shape["obs"][k].get("horizon") != 2
                or shape["obs"][k].get("down_sample_steps", 1) != 1
                or shape["obs"][k].get("prompt_type") not in {"observation", "proprioception"}
                for k in self.obs_keys):
            raise ValueError("Require the shared native current/prompt RGB/proprio keys with horizon two")
        for key in self.obs_keys:
            if replay._options["field_paths"][key] != "obs/" + key:
                raise ValueError("Custom HDF5 field aliases need an explicit history-reader adapter")
        self.dataset, self.replay = dataset, replay
        self.clock_provider, self.quality_provider, self.supervision_provider = clock_provider, quality_provider, supervision_provider
        self.model_version, self.unroll_steps, self.history_size = model_version, unroll_steps, history_size
        self.max_history_seconds, self.query_stride = max_history_seconds, query_stride
        self.supervision_mode = supervision_mode
        self.pair_provider = pair_provider
        if visual_history not in ('dense', 'sparse_reference_current'):
            raise ValueError('Choose an explicit visual evidence protocol')
        if visual_history == 'sparse_reference_current' and (unroll_steps != 1 or history_size < 3):
            raise ValueError('Sparse main training requires U1 and at least three lowdim anchors')
        self.visual_history = visual_history
        self.action_horizon = int(shape["action"]["horizon"])
        self.refs = {r.episode_uid: r for r in replay.episodes}
        self.positions = {r.episode_uid: i for i, r in enumerate(replay.episodes)}

    def _allowed(self, prompt_uid, queries):
        if prompt_uid not in self.refs or not queries or any(not isinstance(q, QueryStart) for q in queries):
            raise ValueError("Select a permitted prompt UID and explicit nonempty QueryStart sequence")
        prompt = self.refs[prompt_uid]
        sampler = self.dataset.sampler
        mask = np.asarray(sampler.mask)
        if mask.dtype != np.bool_ or mask.shape != (self.replay.n_tasks,):
            raise ValueError("Native task mask changed or is invalid")
        if not mask[self.positions[prompt_uid]]:
            raise ValueError("Prompt is excluded by the native task mask")
        ec = self.replay.is_task_error_correction
        if ec is not None and bool(ec[self.positions[prompt_uid]]):
            raise ValueError("An error-correction segment cannot be the complete shared prompt")
        indices = np.asarray(sampler.indices)
        if indices.ndim != 2 or indices.shape[1] != 3:
            raise ValueError("Require the native query sampler index table")
        allowed = {}
        for q in queries:
            if q.episode_uid not in self.refs or q.episode_uid == prompt_uid:
                raise ValueError("Prompt/query must be different permitted episode UIDs")
            ref, position = self.refs[q.episode_uid], self.positions[q.episode_uid]
            if ref.task_uid != prompt.task_uid or ref.role != prompt.role or not mask[position]:
                raise ValueError("Prompt and all query rows must share the permitted task and role")
            if type(q.start_query) is not int or q.start_query < 0:
                raise ValueError("start_query must be a nonnegative logical integer")
            if q.episode_uid not in allowed:
                rows = indices[indices[:, 1] == position]
                if len(rows) and not (rows[:, 2] == position).all():
                    raise ValueError("Native query task/episode mapping is inconsistent")
                allowed[q.episode_uid] = set(rows[:, 0].astype(int))
            if q.start_query not in allowed[q.episode_uid]:
                raise ValueError("Query start is absent from the native sampler mask/padding selection")
        return allowed

    def _clock(self, uid):
        ref = self.refs[uid]
        record = self.replay.causal_contract.validate_episode(ref)
        clock = self.clock_provider(uid)
        if (not isinstance(clock, ReviewedEpisodeClock) or clock.episode_uid != uid
                or clock.time_contract_sha256 != self.replay.causal_contract.sha256
                or clock.source_manifest_sha256 != record.source["source_hash"] or not _sha(clock.receipt_sha256)):
            raise ValueError("Clock receipt does not bind the selected source and reviewed time contract")
        arrays = {}
        for name in ("obs_time", "action_time", "action_end_time", "execution_valid", "imitation_valid", "manual_reset"):
            value = np.asarray(getattr(clock, name))
            boolean = name in {"execution_valid", "imitation_valid", "manual_reset"}
            if value.shape != (ref.length,) or (value.dtype != np.bool_ if boolean else value.dtype.kind != "f"):
                raise ValueError("Clock/mask shape or dtype disagrees with physical episode length")
            arrays[name] = value.copy()
        with h5py.File(ref.path, "r") as handle:
            states = _local_dataset(handle, f"data/{ref.demo_key}/states")
            if states.ndim != 2 or states.shape[0] != ref.length or states.shape[1] < 1:
                raise ValueError("Require the actual source control clock column")
            raw_time = states[:, 0]
        t, obs, end = arrays["action_time"], arrays["obs_time"], arrays["action_end_time"]
        if (not np.isfinite(raw_time).all() or not np.isfinite(t).all() or not np.isfinite(obs).all()
                or not np.isfinite(end).all() or not np.allclose(t, raw_time, atol=1e-8, rtol=0)
                or not np.allclose(np.diff(t), .05, atol=1e-8, rtol=0)
                or not np.allclose(end, t + .05, atol=1e-8, rtol=0)
                or not np.allclose(obs, end, atol=1e-8, rtol=0)
                or (arrays["imitation_valid"] & ~arrays["execution_valid"]).any()):
            raise ValueError("Reviewed macro clocks must match saved 20Hz post-action observations and executed targets")
        return clock, arrays, record

    def _prompt(self, uid, clock, indices):
        return build_canonical_prompt(self.replay, uid, clock, indices,
                                      rgb_keys=self.rgb_keys, obs_keys=self.obs_keys)

    def _actions(self, ref, plan, clock):
        from behavior_prompting.train_network.model.common.rotation_transformer import RotationTransformer
        u, h = self.unroll_steps, self.action_horizon
        source = plan.query_action_source_index[:, None] + np.arange(h)
        in_range = plan.query_valid[:, None] & (source >= 0) & (source < ref.length)
        source = np.where(in_range, source, -1)
        safe = np.maximum(source, 0)
        valid = in_range & clock["execution_valid"][safe] & clock["imitation_valid"][safe]
        resets = np.flatnonzero(clock["manual_reset"])
        following = resets[resets > plan.query_obs_source_index[0]]
        if len(following):
            valid &= clock["action_end_time"][safe] <= clock["obs_time"][following[0]]
        chosen = np.unique(source[valid])
        chunks = np.zeros((u, h, 10), dtype=np.float32)
        with h5py.File(ref.path, "r") as handle:
            raw = _local_dataset(handle, f"data/{ref.demo_key}/actions")
            if raw.shape != (ref.length, 7):
                raise ValueError("Require raw native LIBERO actions [T,7]")
            converted = _native_lowdim_values("action", raw[chosen], RotationTransformer(
                from_rep="axis_angle", to_rep="rotation_6d"))
        chunks[valid] = converted[np.searchsorted(chosen, source[valid])]
        return torch.from_numpy(chunks), torch.from_numpy(valid), torch.from_numpy(source)

    def _comparison_reference(self, queries, loaded):
        from .training_reference import sample_past_reference
        histories, indices, times, present, plans, episode_refs = [], [], [], [], [], []
        for query in queries:
            _, clock, source = loaded[query.episode_uid]
            current = int(source.obs_source_index[query.start_query])
            chosen = sample_past_reference(query.episode_uid, current, clock['obs_time'],
                clock['manual_reset'], short_seconds=self.max_history_seconds)
            valid = chosen is not None
            logical = int(np.searchsorted(source.obs_source_index, chosen)) if valid else query.start_query
            plan = build_causal_unroll(query.episode_uid, obs_time=clock['obs_time'],
                action_end_time=clock['action_end_time'], action_valid=clock['execution_valid'],
                manual_reset=clock['manual_reset'], query_obs_index=source.obs_source_index,
                query_action_index=source.act_source_index, start_query=logical, unroll=1,
                history_size=1, max_history_seconds=self.max_history_seconds)
            plans.append(plan)
            episode_refs.append(self.refs[query.episode_uid])
            indices.append(chosen if valid else -1)
            times.append(float(clock['obs_time'][chosen]) if valid else 0.)
            present.append(valid)
        samples = read_native_histories(episode_refs, plans,
            rgb_keys=(() if self.visual_history == 'sparse_reference_current' else self.rgb_keys),
            lowdim_keys=self.lowdim_keys)
        for sample, valid in zip(samples, present):
            history = {name: sample[name][0] for name in ('history_obs', 'history_pair_valid',
                'history_offsets', 'history_action_exec', 'history_action_valid', 'history_action_offsets')
                if name != 'history_obs'}
            history['history_obs'] = {key: value[0] for key, value in sample['history_obs'].items()}
            history['history_obs_source_index'] = sample['history_obs_source_index'][0]
            if not valid:
                history['history_pair_valid'] = torch.zeros_like(history['history_pair_valid'])
                history['history_action_valid'] = torch.zeros_like(history['history_action_valid'])
                history['history_action_exec'] = torch.zeros_like(history['history_action_exec'])
                history['history_obs'] = {key: torch.zeros_like(value) for key, value in history['history_obs'].items()}
            histories.append(history)
        keys = histories[0].keys()
        history = {key: ({name: torch.stack([item[key][name] for item in histories])
            for name in histories[0][key]} if isinstance(histories[0][key], dict) else
            torch.stack([item[key] for item in histories])) for key in keys}
        return dict(history=history, observation_index=torch.tensor(indices, dtype=torch.long),
            observation_time=torch.tensor(times, dtype=torch.float64), valid=torch.tensor(present),
            identities=tuple(ObservedComparisonReference(int(index), float(time)) if valid else None
                for index,time,valid in zip(indices,times,present)),
            source_uids=tuple(query.episode_uid for query in queries))

    def build_batch(self, prompt_uid, queries, *, paired_prompt_uid=None, third_prompt_uid=None):
        queries = tuple(queries)
        if third_prompt_uid is not None and (paired_prompt_uid is None
                or third_prompt_uid in {prompt_uid, paired_prompt_uid}
                or any(q.episode_uid == third_prompt_uid for q in queries)):
            raise ValueError('Third CRPA prompt must be distinct from primary, pair and queries')
        allowed = self._allowed(prompt_uid, queries)
        loaded = {uid: self._clock(uid) for uid in dict.fromkeys([prompt_uid, *(q.episode_uid for q in queries)])}
        comparison = self._comparison_reference(queries, loaded)
        plans, episode_refs, targets, valid, ids, clocks = [], [], [], [], [], {}
        for q in queries:
            _, clock, indices = loaded[q.episode_uid]
            clocks[q.episode_uid] = dict(obs_time=clock["obs_time"], action_end_time=clock["action_end_time"],
                action_valid=clock["execution_valid"], manual_reset=clock["manual_reset"])
            plan = build_causal_unroll(q.episode_uid, **clocks[q.episode_uid],
                query_obs_index=indices.obs_source_index, query_action_index=indices.act_source_index,
                start_query=q.start_query, unroll=self.unroll_steps, history_size=self.history_size,
                max_history_seconds=self.max_history_seconds, query_stride=self.query_stride)
            if self.visual_history == 'sparse_reference_current':
                from .sparse_visual_data import interval_plan
                plan = interval_plan(plan, clock, int(comparison['observation_index'][len(plans)]))
            if any(int(i) not in allowed[q.episode_uid] for i in plan.query_obs_source_index[plan.query_valid]):
                raise ValueError("A continuous unroll would leave the native sampler's allowed query indices")
            ref = self.refs[q.episode_uid]
            plans.append(plan)
            episode_refs.append(ref)
            chunk, mask, index = self._actions(ref, plan, clock)
            targets.append(chunk); valid.append(mask); ids.append(index)
        samples = read_native_histories(episode_refs, plans,
            rgb_keys=(() if self.visual_history == 'sparse_reference_current' else self.rgb_keys),
            lowdim_keys=self.lowdim_keys)
        batch = collate_causal_unroll(samples, action_chunks=torch.stack(targets), action_valid=torch.stack(valid),
            action_source_indices=torch.stack(ids), action_uids=[q.episode_uid for q in queries], clocks_by_uid=clocks,
            query_stride=self.query_stride, expected_unroll=self.unroll_steps, action_horizon=self.action_horizon)
        _, prompt_clock, prompt_indices = loaded[prompt_uid]
        batch.update(prompt=self._prompt(prompt_uid, prompt_clock, prompt_indices), prompt_uid=prompt_uid,
                     model_version=self.model_version,
                     comparison_reference=comparison)
        self._providers(batch)
        for uid in loaded:
            self.replay.causal_contract.validate_episode(self.refs[uid])  # source stat stable throughout reads
        batch["adapter_diagnostics"].update(clock_receipts={uid: item[0].receipt_sha256 for uid, item in loaded.items()},
            time_contract_sha256=self.replay.causal_contract.sha256, role=self.dataset.role,
            task_uid=self.refs[prompt_uid].task_uid, prompt_raw_obs_indices=prompt_indices.obs_source_index[::20].tolist(),
            prompt_terminal_raw_obs_index=prompt_indices.terminal_obs_source_index,
            endpoint_input_difference="TS includes independent real terminal; shared BPP endpoint control remains required")
        if self.visual_history == 'sparse_reference_current':
            from .sparse_visual_data import attach_sparse_frame_pool
            attach_sparse_frame_pool(batch, self.refs, self.rgb_keys)
        if self.pair_provider is not None:
            from .prompt_pair_supervision import (
                PromptPairRequest, TrustedPromptPair, EquivalentPromptPair,
            )
            mask = self.dataset.sampler.mask
            ec = self.replay.is_task_error_correction
            eligible = tuple(uid for uid, ref in self.refs.items()
                if ref.role == self.dataset.role and ref.task_uid == self.refs[prompt_uid].task_uid
                and uid != prompt_uid and uid not in batch['query_uids']
                and mask[self.positions[uid]] and (ec is None or not ec[self.positions[uid]])
                and (paired_prompt_uid is None or uid == paired_prompt_uid))
            source_hashes = {uid: record.source['canonical_sha256_recorded']
                             for uid, record in self.replay.causal_contract.episodes.items()}
            request = PromptPairRequest(prompt_uid, batch['query_uids'], eligible, MappingProxyType(dict(source_hashes)),
                tuple(tuple(step['meta']['observation_index'].tolist()) for step in batch['steps']),
                tuple(tuple(step['meta']['observation_time'].tolist()) for step in batch['steps']),
                self.replay.causal_contract.sha256, {'train': 'train', 'val': 'validation'}[self.dataset.role],
                ({'weak_obs': 'weak_obs', 'weak_progress': 'weak_progress',
                  'privileged_diagnostic': 'privileged_offline'}[self.supervision_mode]))
            pair = self.pair_provider(request)
            if pair is not None:
                if not isinstance(pair, (TrustedPromptPair, EquivalentPromptPair)):
                    raise TypeError('Pair provider must return a typed prompt-pair contract or None')
                alternate = pair.provenance.prompt_uids[1]
                if alternate not in eligible:
                    raise ValueError('Reviewed alternate prompt is not an eligible distinct full source')
                _, clock, indices = self._clock(alternate)
                batch.update(paired_prompt_uid=alternate,
                    paired_prompt=self._prompt(alternate, clock, indices), pair_supervision=pair)
                batch['adapter_diagnostics'].update(prompt_source_sha256=source_hashes[prompt_uid],
                    paired_prompt_source_sha256=source_hashes[alternate],
                    paired_prompt_visual_sources=dict(prompt_raw_obs_indices=indices.obs_source_index[::20].tolist(),
                        prompt_terminal_raw_obs_index=indices.terminal_obs_source_index),
                    query_source_sha256=tuple(source_hashes[uid] for uid in batch['query_uids']),
                    pair_manifest_sha256=pair.provenance.manifest_sha256)
                self.replay.causal_contract.validate_episode(self.refs[alternate])
        elif paired_prompt_uid is not None:
            raise ValueError('Alternate sampling requires a reviewed pair provider')

        if third_prompt_uid is not None:
            if self.pair_provider is None:
                raise ValueError('Third CRPA prompt requires the reviewed equivalent-pair provider')
            from .prompt_pair_supervision import PromptPairRequest, EquivalentPromptPair
            mask = self.dataset.sampler.mask
            ec = self.replay.is_task_error_correction
            if (third_prompt_uid not in self.refs
                    or self.refs[third_prompt_uid].task_uid != self.refs[prompt_uid].task_uid
                    or self.refs[third_prompt_uid].role != self.dataset.role
                    or not mask[self.positions[third_prompt_uid]]
                    or (ec is not None and ec[self.positions[third_prompt_uid]])):
                raise ValueError('Third CRPA prompt is not an eligible same-task successful source')
            source_hashes = {uid: record.source['canonical_sha256_recorded']
                             for uid, record in self.replay.causal_contract.episodes.items()}
            request = PromptPairRequest(
                prompt_uid, batch['query_uids'], (third_prompt_uid,),
                MappingProxyType(dict(source_hashes)),
                tuple(tuple(step['meta']['observation_index'].tolist()) for step in batch['steps']),
                tuple(tuple(step['meta']['observation_time'].tolist()) for step in batch['steps']),
                self.replay.causal_contract.sha256,
                {'train': 'train', 'val': 'validation'}[self.dataset.role],
                {'weak_obs': 'weak_obs', 'weak_progress': 'weak_progress',
                 'privileged_diagnostic': 'privileged_offline'}[self.supervision_mode])
            third_pair = self.pair_provider(request)
            if (not isinstance(third_pair, EquivalentPromptPair)
                    or third_pair.provenance.prompt_uids != (prompt_uid, third_prompt_uid)):
                raise ValueError('Third CRPA prompt must be backed by an equivalent successful-prompt pair')
            _, third_clock, third_indices = self._clock(third_prompt_uid)
            batch.update(
                third_prompt_uid=third_prompt_uid,
                third_prompt=self._prompt(third_prompt_uid, third_clock, third_indices),
                third_pair_supervision=third_pair)
            batch['adapter_diagnostics'].update(
                third_prompt_source_sha256=source_hashes[third_prompt_uid],
                third_prompt_visual_sources=dict(
                    prompt_raw_obs_indices=third_indices.obs_source_index[::20].tolist(),
                    prompt_terminal_raw_obs_index=third_indices.terminal_obs_source_index))
            self.replay.causal_contract.validate_episode(self.refs[third_prompt_uid])
        return batch

    def progress_prompt_uids_for_query(self, prompt_uid, query, *, count=2):
        """Metadata-only deterministic CRPA pair/triplet reservation for validation."""
        if self.pair_provider is None:
            return ()
        self._allowed(prompt_uid, (query,))
        mask, ec = self.dataset.sampler.mask, self.replay.is_task_error_correction
        eligible = tuple(uid for uid, ref in self.refs.items()
            if ref.role == self.dataset.role and ref.task_uid == self.refs[prompt_uid].task_uid
            and uid not in {prompt_uid, query.episode_uid} and mask[self.positions[uid]]
            and (ec is None or not ec[self.positions[uid]]))
        chooser = getattr(self.pair_provider, 'choose_independent_prompt_uids', None)
        if not callable(chooser):
            chosen = self.pair_provider.choose_prompt_uid(prompt_uid, (), eligible)
            return () if chosen is None else (chosen,)
        selected = tuple(chooser(prompt_uid, eligible, count=count))
        if len(set(selected)) != len(selected) or any(uid not in eligible for uid in selected):
            raise ValueError('Progress prompt reservation returned ineligible/duplicate sources')
        return selected

    def paired_prompt_uid_for_query(self, prompt_uid, query):
        """Metadata-only reservation; fixed per-query pairing precedes VAL batching."""
        if self.pair_provider is None:
            return None
        self._allowed(prompt_uid, (query,))
        mask, ec = self.dataset.sampler.mask, self.replay.is_task_error_correction
        eligible = tuple(uid for uid, ref in self.refs.items()
            if ref.role == self.dataset.role and ref.task_uid == self.refs[prompt_uid].task_uid
            and uid not in {prompt_uid, query.episode_uid} and mask[self.positions[uid]]
            and (ec is None or not ec[self.positions[uid]]))
        source = self.replay.causal_contract.episodes[query.episode_uid]
        indices = tuple((query.episode_uid, int(source.obs_source_index[index]))
            for index in range(query.start_query, query.start_query + self.unroll_steps * self.query_stride,
                               self.query_stride) if index < source.logical_length)
        chosen = self.pair_provider.choose_prompt_uid(prompt_uid, indices, eligible)
        if chosen is not None and chosen not in eligible:
            raise ValueError('Validation pair selection returned an ineligible prompt')
        return chosen

    def _providers(self, batch):
        from .structured_supervision import (TrustedWindowSupervision,
            WeakObservationProvenance, PrivilegedObservationProvenance)
        from .condition_event_supervision import PredicateConditionEventSupervisionV2
        u, b = self.unroll_steps, len(batch["query_uids"])
        quality, sufficient = torch.zeros(u, b), torch.zeros(u, b, dtype=torch.bool)
        known = torch.zeros(u, b, dtype=torch.bool)
        receipts, supervision = [], []
        digest = self.replay.causal_contract.sha256
        for step_index, step in enumerate(batch["steps"]):
            meta = step["meta"]
            for row, uid in enumerate(batch["query_uids"]):
                if not bool(meta["query_valid"][row]) or self.quality_provider is None:
                    continue
                history = {k: ({key: tensor[row].clone() for key, tensor in v.items()} if isinstance(v, dict)
                               else v[row].clone()) for k, v in step["history"].items()}
                request = CausalQualityInput(uid, int(meta["observation_index"][row]),
                    float(meta["observation_time"][row]), digest,
                    {key: v[row].clone() for key, v in step["obs"].items()}, history)
                result = self.quality_provider(request)
                if result is None:
                    continue
                if (not isinstance(result, ReviewedQueryQuality) or result.episode_uid != uid
                        or result.observation_index != request.observation_index
                        or result.time_contract_sha256 != digest or not _sha(result.receipt_sha256)
                        or type(result.history_sufficient) is not bool or isinstance(result.quality, bool)
                        or not np.isfinite(result.quality) or not 0 <= result.quality <= 1):
                    raise ValueError("Quality provider must return bound reviewed current-query evidence")
                quality[step_index, row], sufficient[step_index, row] = result.quality, result.history_sufficient
                known[step_index, row] = True
                receipts.append(dict(step=step_index, row=row, receipt_sha256=result.receipt_sha256))
            offsets = step["history"]["history_offsets"]
            present = step["history"]["history_valid"]
            first = offsets.masked_fill(~present, torch.inf).min(-1).values.double()
            first = torch.where(torch.isfinite(first), first, torch.zeros_like(first))
            times = meta["observation_time"]
            prompt_source = self.replay.causal_contract.episodes[batch["prompt_uid"]].source
            query_sources = tuple(self.replay.causal_contract.episodes[uid].source
                                  for uid in batch["query_uids"])
            request = SupervisionRequest(batch["prompt_uid"], batch["query_uids"], self.dataset.role, digest,
                tuple(meta["observation_index"].tolist()), tuple(zip((times + first).tolist(), times.tolist())),
                attempt_references=(None,) * len(batch["query_uids"]),
                comparison_references=batch['comparison_reference']['identities'],
                task_uid=self.refs[batch["prompt_uid"]].task_uid,
                prompt_source_sha256=prompt_source["source_hash"],
                query_source_sha256=tuple(source["source_hash"] for source in query_sources))
            value = None if self.supervision_provider is None else self.supervision_provider(request)
            if self.supervision_mode == "weak_progress" and value is not None:
                raise ValueError("W-CRPA cannot consume fixed window/privileged targets")
            if value is not None:
                if not isinstance(value, (TrustedWindowSupervision, PredicateConditionEventSupervisionV2)):
                    raise ValueError("Supervision provider must return sourced supervision or None")
                p = value.provenance
                provenance_type = (WeakObservationProvenance if self.supervision_mode == "weak_obs"
                                   else PrivilegedObservationProvenance)
                source = "weak_obs" if self.supervision_mode == "weak_obs" else "privileged_offline"
                if (p.prompt_uid != request.prompt_uid or p.query_uids != request.query_uids
                        or p.time_audit_sha256 != digest or p.split != {"train": "train", "val": "validation"}[self.dataset.role]
                        or not isinstance(p, provenance_type) or p.label_source != source):
                    raise ValueError("Supervision source/task role/time binding mismatch")
            supervision.append(value)
        batch.update(observation_quality=quality, history_sufficient=sufficient, supervision=supervision,
            adapter_diagnostics=dict(formal_ready=False, quality_known=known, quality_receipts=receipts,
                supervision_mode=self.supervision_mode,
                missing_supervision_steps=[i for i, s in enumerate(supervision) if s is None],
                unknown_quality_semantics="zero/false are conservative sentinels; inspect quality_known",
                readiness_scope="Engineering batch only; W quality/calibration/workspace/endpoint comparison unverified"))
