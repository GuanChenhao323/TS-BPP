"""Explicit-clock, single-episode history and contiguous causal unrolls.

Observation times mean availability; action times mean execution completion,
not command issue time. Callers supply reviewed raw-index mappings and clocks:
this module cannot establish physical alignment from array length or labels.
Manual reset is control-plane metadata, never an actor observation or stage.
"""
from dataclasses import dataclass, fields

import numpy as np


@dataclass(frozen=True)
class CausalUnrollPlan:
    episode_uid: str
    obs_count: int
    action_count: int
    query_obs_source_index: np.ndarray          # [U], invalid=-1
    query_action_source_index: np.ndarray       # [U], invalid=-1
    query_valid: np.ndarray                     # [U]
    query_action_valid: np.ndarray              # [U], execution availability only
    current_obs_source_index: np.ndarray        # [U,2], safe past-only padding
    current_obs_valid: np.ndarray               # [U,2]
    history_obs_source_index: np.ndarray        # [U,W,2]
    history_pair_valid: np.ndarray              # [U,W,2]
    history_pair_offsets: np.ndarray            # [U,W,2], real relative seconds
    history_valid: np.ndarray                   # [U,W], unique anchor existence
    history_offsets: np.ndarray                 # [U,W], anchor time minus query time
    history_action_source_index: np.ndarray     # [U,W], invalid=-1
    history_action_valid: np.ndarray            # [U,W]
    history_action_offsets: np.ndarray          # [U,W], actual completion time


def _integer(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(name + ' must be a positive integer')
    return int(value)


def _indices(values, count, name):
    array = np.asarray(values)
    if array.ndim != 1 or not len(array) or array.dtype.kind not in 'iu':
        raise ValueError(name + ' must contain explicit integer source indices')
    if (array < 0).any() or (array >= count).any() or (np.diff(array.astype(np.int64)) != 1).any():
        raise ValueError(name + ' must be contiguous, ordered and in range')
    return array.astype(np.int64, copy=True)


def build_causal_unroll(episode_uid, *, obs_time, action_end_time, action_valid,
                       query_obs_index, query_action_index, start_query,
                       manual_reset, unroll=4, history_size=8,
                       max_history_seconds=2.0, query_stride=1):
    """Create U ordered inference points, with W past observation anchors each.

    Archived R1 supplies obs=k-1/action=k; a new T+1 record supplies obs=k/action=k.
    Mappings must be explicitly supplied, dense and ordered. query_stride is an
    explicit control/inference interval, not a selection of unrelated samples.
    The unroll ends before the next manual reset; subsequent slots are masked.
    At a manual reset observation, all actions completed at/before that reset
    are discarded. Without such a reset, archived action[0] may be known executed
    even though its pre-observation is absent; no effect tuple is invented.
    """
    if not isinstance(episode_uid, str) or not episode_uid:
        raise ValueError('One explicit episode UID is required')
    u, w, stride = (_integer(unroll, 'unroll'), _integer(history_size, 'history_size'),
                    _integer(query_stride, 'query_stride'))
    if isinstance(max_history_seconds, (bool, np.bool_)) or not np.isfinite(max_history_seconds) or max_history_seconds <= 0:
        raise ValueError('History duration must be positive finite seconds')
    ot, at = np.asarray(obs_time, dtype=np.float64), np.asarray(action_end_time, dtype=np.float64)
    av, reset = np.asarray(action_valid), np.asarray(manual_reset)
    if ot.ndim != 1 or not len(ot) or not np.isfinite(ot).all() or (np.diff(ot) <= 0).any():
        raise ValueError('Observation availability times must be finite and strictly increasing')
    if (at.ndim != 1 or not len(at) or av.dtype != np.bool_ or av.shape != at.shape
            or not np.isfinite(at[av]).all() or (np.diff(at[av]) <= 0).any()):
        raise ValueError('Valid executed-action completion times must be finite and increasing')
    if reset.dtype != np.bool_ or reset.shape != ot.shape:
        raise ValueError('manual_reset must be an explicit bool mask over observations')
    qo = _indices(query_obs_index, len(ot), 'query_obs_index')
    qa = _indices(query_action_index, len(at), 'query_action_index')
    if qo.shape != qa.shape:
        raise ValueError('Query observation/action mappings must have equal lengths')
    # Validate the supplied mapping; never generate an alignment from length.
    if not ((len(ot) == len(at) and np.array_equal(qa, qo + 1))
            or (len(ot) == len(at) + 1 and np.array_equal(qa, qo))):
        raise ValueError('Require explicit reviewed R1 archived or T+1 pre-action mapping')
    if np.any(av[qa] & (at[qa] <= ot[qo])):
        raise ValueError('A supervised query action must complete after its observation')
    if (isinstance(start_query, (bool, np.bool_)) or not isinstance(start_query, (int, np.integer))
            or not 0 <= start_query < len(qo)):
        raise ValueError('start_query must identify an actual query in this episode')

    arrays = dict(query_obs_source_index=np.full(u, -1, dtype=np.int64),
        query_action_source_index=np.full(u, -1, dtype=np.int64),
        query_valid=np.zeros(u, dtype=bool), query_action_valid=np.zeros(u, dtype=bool),
        current_obs_source_index=np.zeros((u, 2), dtype=np.int64), current_obs_valid=np.zeros((u, 2), dtype=bool),
        history_obs_source_index=np.zeros((u, w, 2), dtype=np.int64), history_pair_valid=np.zeros((u, w, 2), dtype=bool),
        history_pair_offsets=np.zeros((u, w, 2), dtype=np.float64), history_valid=np.zeros((u, w), dtype=bool),
        history_offsets=np.zeros((u, w), dtype=np.float64), history_action_source_index=np.full((u, w), -1, dtype=np.int64),
        history_action_valid=np.zeros((u, w), dtype=bool), history_action_offsets=np.zeros((u, w), dtype=np.float64))
    reset_points = np.flatnonzero(reset)
    before = reset_points[reset_points <= qo[start_query]]
    segment_start = int(before[-1]) if len(before) else 0
    reset_time = ot[segment_start] if len(before) else -np.inf
    after = reset_points[reset_points > qo[start_query]]
    segment_end = int(after[0]) if len(after) else len(ot)
    action_ids = np.arange(len(at))
    last_obs = int(qo[start_query])
    for step in range(u):
        row = int(start_query + step * stride)
        if row >= len(qo) or qo[row] >= segment_end:
            # Safe real observation indices, but no valid tokens/targets. Never
            # interpret the sentinel query/action -1 as Python's final frame.
            arrays['current_obs_source_index'][step] = last_obs
            arrays['history_obs_source_index'][step] = last_obs
            continue
        obs_idx, act_idx = int(qo[row]), int(qa[row])
        last_obs, time = obs_idx, ot[obs_idx]
        arrays['query_obs_source_index'][step] = obs_idx
        arrays['query_action_source_index'][step] = act_idx
        arrays['query_valid'][step] = True
        arrays['query_action_valid'][step] = av[act_idx]
        previous = max(segment_start, obs_idx - 1)
        arrays['current_obs_source_index'][step] = [previous, obs_idx]
        arrays['current_obs_valid'][step] = [previous != obs_idx, True]
        window_start = time - max_history_seconds
        candidates = np.arange(segment_start, obs_idx + 1, dtype=np.int64)
        candidates = candidates[ot[candidates] >= window_start]
        if len(candidates) > w:
            # Fixed-duration sampling on actual clocks, never episode progress.
            grid = np.linspace(ot[candidates[0]], time, w)
            chosen = np.searchsorted(ot[candidates], grid, side='right') - 1
            candidates = np.unique(candidates[chosen])
            if candidates[-1] != obs_idx:
                candidates[-1] = obs_idx
        anchors = np.full(w, candidates[0], dtype=np.int64)
        valid = np.zeros(w, dtype=bool)
        anchors[-len(candidates):], valid[-len(candidates):] = candidates, True
        pairs = np.stack((np.maximum(anchors - 1, segment_start), anchors), axis=-1)
        first_valid = (pairs[:, 0] < anchors) & (ot[pairs[:, 0]] >= window_start)
        pairs[~first_valid, 0] = anchors[~first_valid]
        pair_valid = np.stack((first_valid & valid, valid), axis=-1)
        arrays['history_obs_source_index'][step] = pairs
        arrays['history_pair_valid'][step] = pair_valid
        arrays['history_pair_offsets'][step] = ot[pairs] - time
        arrays['history_valid'][step] = valid
        arrays['history_offsets'][step] = ot[anchors] - time
        eligible = av & (action_ids < act_idx) & (at > reset_time) & (at >= window_start)
        for slot in np.flatnonzero(valid):
            executed = np.flatnonzero(eligible & (at <= ot[anchors[slot]]))
            if len(executed):
                index = int(executed[-1])
                arrays['history_action_source_index'][step, slot] = index
                arrays['history_action_valid'][step, slot] = True
                arrays['history_action_offsets'][step, slot] = at[index] - time
    for value in arrays.values():
        value.setflags(write=False)
    return CausalUnrollPlan(episode_uid, len(ot), len(at), **arrays)


def _read_requested_rows(source, indices):
    """Read exactly sorted requested rows as contiguous HDF5 hyperslabs."""
    output = np.empty((len(indices), *source.shape[1:]), dtype=source.dtype)
    starts = np.r_[0, np.flatnonzero(np.diff(indices) != 1) + 1]
    ends = np.r_[starts[1:], len(indices)]
    for start, end in zip(starts, ends):
        source.read_direct(output, source_sel=np.s_[int(indices[start]):int(indices[end - 1]) + 1],
                           dest_sel=np.s_[int(start):int(end)])
    return output


def read_native_history(episode_ref, plan, *, rgb_keys=('agentview_rgb', 'eye_in_hand_rgb'),
                        lowdim_keys=('ee_pos', 'ee_ori', 'gripper_states'), include_query_actions=False):
    """Read one explicit source plan through the native grouped reader."""
    return read_native_histories((episode_ref,), (plan,), rgb_keys=rgb_keys,
        lowdim_keys=lowdim_keys, include_query_actions=include_query_actions)[0]


def read_native_histories(episode_refs, plans, *, rgb_keys=('agentview_rgb', 'eye_in_hand_rgb'),
                         lowdim_keys=('ee_pos', 'ee_ori', 'gripper_states'), include_query_actions=False):
    """Read each requested physical frame once per source episode.

    RGB: native vertical flip, resize224, float CHW. Actions: raw delta7 ->10;
    ee_ori: axis-angle ->rotation6D. No normalizer or augmentation is applied
    here: the joint policy applies its shared native normalizer exactly once.
    The union contains only indices requested by explicit causal plans. Results
    retain input order and each plan's own indices, masks and executed actions;
    a later query's observations never become an earlier query's inputs.
    """
    episode_refs, plans = tuple(episode_refs), tuple(plans)
    if not plans or len(episode_refs) != len(plans):
        raise ValueError('Require nonempty aligned source episodes and history plans')
    groups = {}
    for index, (episode_ref, plan) in enumerate(zip(episode_refs, plans)):
        if episode_ref.role not in {'train', 'val'}:
            raise ValueError('Training history must not read TEST episodes')
        if (not isinstance(plan, CausalUnrollPlan) or episode_ref.episode_uid != plan.episode_uid
                or episode_ref.length != plan.action_count):
            raise ValueError('History plan differs from the explicit source episode')
        group = groups.setdefault(plan.episode_uid, (episode_ref, []))
        if group[0] != episode_ref:
            raise ValueError('One episode UID cannot name different physical sources')
        group[1].append((index, plan))
    if isinstance(rgb_keys, str) or isinstance(lowdim_keys, str) or type(include_query_actions) is not bool:
        raise ValueError('Use explicit observation key sequences and a bool target-read flag')
    rgb_keys, lowdim_keys = tuple(rgb_keys), tuple(lowdim_keys)
    if (not set(rgb_keys) <= {'agentview_rgb', 'eye_in_hand_rgb'}
            or not set(lowdim_keys) <= {'ee_pos', 'ee_ori', 'gripper_states', 'joint_states'}
            or len(set(rgb_keys + lowdim_keys)) != len(rgb_keys + lowdim_keys)):
        raise ValueError('Only declared RGB/proprio observation keys may enter history')
    import h5py
    import torch
    from tsbpp.hdf5_replay import _local_dataset, _native_lowdim_values
    from behavior_prompting.train_network.model.common.rotation_transformer import RotationTransformer
    from behavior_prompting.train_network.dataset.libero_replay_image_dataset import _receding_rgb_numpy_thwc_to_float_chw

    transform = RotationTransformer(from_rep='axis_angle', to_rep='rotation_6d')
    results = [None] * len(plans)
    for episode_ref, members in groups.values():
        if len({plan.obs_count for _, plan in members}) != 1:
            raise ValueError('One physical source requires one observation count')
        all_obs = np.unique(np.concatenate([np.r_[plan.current_obs_source_index.ravel(),
            plan.history_obs_source_index.ravel()] for _, plan in members]))
        action_ids = [plan.history_action_source_index[plan.history_action_valid] for _, plan in members]
        if include_query_actions:
            action_ids.extend(plan.query_action_source_index[plan.query_action_valid] for _, plan in members)
        selected = np.unique(np.concatenate(action_ids))
        base = f'data/{episode_ref.demo_key}/'
        observations = {}
        with h5py.File(episode_ref.path, 'r') as handle:
            for key in rgb_keys + lowdim_keys:
                source = _local_dataset(handle, base + 'obs/' + key)
                if not source.shape or source.shape[0] != members[0][1].obs_count:
                    raise ValueError('Source observation length differs from the explicit clock')
                if key in lowdim_keys and (source.ndim != 2 or source.shape[1] != {
                        'ee_pos': 3, 'ee_ori': 3, 'gripper_states': 2, 'joint_states': 7}[key]):
                    raise ValueError('LIBERO proprio dimensions differ from native observation inputs')
                values = _read_requested_rows(source, all_obs)
                if key in rgb_keys:
                    if values.ndim != 4 or values.dtype != np.uint8 or values.shape[-1] != 3:
                        raise ValueError('Native RGB requires THWC uint8 data')
                    values = _receding_rgb_numpy_thwc_to_float_chw(values)
                else:
                    values = _native_lowdim_values(key, values, transform)
                if not np.isfinite(values).all():
                    raise ValueError('Nonfinite observed history input')
                observations[key] = values
            actions = _local_dataset(handle, base + 'actions')
            if actions.shape != (episode_ref.length, 7):
                raise ValueError('Require raw LIBERO delta actions [T,7]')
            converted = (_native_lowdim_values('action', _read_requested_rows(actions, selected), transform)
                         if len(selected) else np.empty((0, 10), dtype=np.float32))
            if not np.isfinite(converted).all():
                raise ValueError('Nonfinite valid executed/target action')
        for index, plan in members:
            current = {key: torch.from_numpy(values[np.searchsorted(all_obs,
                plan.current_obs_source_index)].copy()) for key, values in observations.items()}
            history = {key: torch.from_numpy(values[np.searchsorted(all_obs,
                plan.history_obs_source_index)].copy()) for key, values in observations.items()}
            hist_ids = plan.history_action_source_index[plan.history_action_valid]
            history_exec = np.zeros((*plan.history_action_source_index.shape, 10), dtype=np.float32)
            history_exec[plan.history_action_valid] = converted[np.searchsorted(selected, hist_ids)]
            result = {'source_uid': plan.episode_uid, 'current_obs': current, 'history_obs': history,
                      'history_action_exec': torch.from_numpy(history_exec)}
            for field in fields(plan):
                value = getattr(plan, field.name)
                if isinstance(value, np.ndarray):
                    result[field.name] = torch.from_numpy(value.astype(np.float32)
                        if value.dtype.kind == 'f' else value.copy())
            if include_query_actions:
                query_ids = plan.query_action_source_index[plan.query_action_valid]
                target = np.zeros((len(plan.query_valid), 10), dtype=np.float32)
                target[plan.query_action_valid] = converted[np.searchsorted(selected, query_ids)]
                result['query_action'] = torch.from_numpy(target)
            results[index] = result
    return results
