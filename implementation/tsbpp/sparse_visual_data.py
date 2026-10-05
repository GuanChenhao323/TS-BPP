"""Sparse causal RGB pool and independent low-dimensional interval anchors.

Physical frame identities are deduplicated on CPU before RGB decoding, expansion
or device transfer. The pool is local to a logical batch; features remain live.
"""
from dataclasses import replace

import h5py
import numpy as np
import torch

from behavior_prompting.train_network.dataset.libero_replay_image_dataset import (
    _receding_rgb_numpy_thwc_to_float_chw,
)
from .causal_history import _read_requested_rows
from .hdf5_replay import _local_dataset


def interval_plan(plan, clock, reference_index):
    """Keep native current/target indices; sample lowdim from real r through t."""
    if len(plan.query_valid) != 1 or not plan.query_valid[0]:
        raise ValueError('Sparse actor batches require one real native query')
    current = int(plan.query_obs_source_index[0])
    first = current if reference_index < 0 else int(reference_index)
    if first > current:
        raise ValueError('A comparison reference cannot be in the future')
    times = clock['obs_time']
    width = plan.history_valid.shape[-1]
    previous = int(plan.current_obs_source_index[0, 0])
    start = min(first, previous)
    grid = np.linspace(times[start], times[current], max(width - 2, 1))
    chosen = np.searchsorted(times, grid, side='right') - 1
    anchors = np.unique(np.r_[chosen, previous, current]).clip(start, current)
    anchors = np.unique(anchors)
    if len(anchors) > width:
        raise ValueError('Lowdim interval needs space for native current anchors')
    slots = np.full(width, anchors[0], dtype=np.int64)
    valid = np.zeros(width, dtype=bool)
    slots[-len(anchors):], valid[-len(anchors):] = anchors, True
    # Each anchor has one available observation. Current horizon2 is separate.
    pairs = np.stack((slots, slots), -1)[None]
    pair_valid = np.stack((np.zeros_like(valid), valid), -1)[None]
    action_ids = np.full((1, width), -1, dtype=np.int64)
    action_valid = np.zeros((1, width), dtype=bool)
    action_offsets = np.zeros((1, width), dtype=np.float64)
    resets = np.flatnonzero(clock['manual_reset'][:current + 1])
    reset_time = times[resets[-1]] if len(resets) else -np.inf
    eligible = (clock['execution_valid'] & (np.arange(len(clock['action_end_time']))
        < plan.query_action_source_index[0]) & (clock['action_end_time'] > reset_time)
        & (clock['action_end_time'] >= times[start]))
    for slot in np.flatnonzero(valid):
        past = np.flatnonzero(eligible & (clock['action_end_time'] <= times[slots[slot]]))
        if len(past):
            index = int(past[-1])
            action_ids[0, slot], action_valid[0, slot] = index, True
            action_offsets[0, slot] = clock['action_end_time'][index] - times[current]
    values = dict(history_obs_source_index=pairs, history_pair_valid=pair_valid,
        history_pair_offsets=(times[pairs] - times[current]), history_valid=valid[None],
        history_offsets=(times[slots] - times[current])[None],
        history_action_source_index=action_ids, history_action_valid=action_valid,
        history_action_offsets=action_offsets)
    for value in values.values():
        value.setflags(write=False)
    return replace(plan, **values)


def attach_sparse_frame_pool(batch, refs, rgb_keys):
    """Decode union(current previous/current, comparison reference), never H RGB."""
    if len(batch['steps']) != 1:
        raise ValueError('Sparse main training is single-query, not actor unroll')
    raw, reference = batch['steps'][0], batch['comparison_reference']
    uids = tuple(batch['query_uids'])
    keys = []
    for row, uid in enumerate(uids):
        keys.extend((uid, int(index)) for index in raw['meta']['current_obs_source_index'][row])
        if reference['valid'][row]:
            keys.append((uid, int(reference['observation_index'][row])))
    unique = tuple(dict.fromkeys(keys))
    positions = {key: index for index, key in enumerate(unique)}
    groups = {}
    for uid, index in unique:
        groups.setdefault(uid, []).append(index)
    banks = {camera: [] for camera in rgb_keys}
    row_positions = []
    for uid, indices in groups.items():
        selected = np.sort(indices)
        ref = refs[uid]
        with h5py.File(ref.path, 'r') as handle:
            for camera in rgb_keys:
                source = _local_dataset(handle, f'data/{ref.demo_key}/obs/{camera}')
                values = _read_requested_rows(source, selected)
                if values.dtype != np.uint8 or values.ndim != 4 or values.shape[-1] != 3:
                    raise ValueError('Sparse frame pool requires native THWC uint8 RGB')
                banks[camera].append(torch.from_numpy(_receding_rgb_numpy_thwc_to_float_chw(values)))
        row_positions.extend(positions[(uid, int(index))] for index in selected)
    order = torch.argsort(torch.tensor(row_positions))
    batch['frame_pool'] = dict(images={camera: torch.cat(values)[order] for camera, values in banks.items()},
        source_uids=tuple(uid for uid, _ in unique), source_indices=tuple(index for _, index in unique))
    current_ids = torch.tensor([[positions[(uid, int(index))] for index in indices]
        for uid, indices in zip(uids, raw['meta']['current_obs_source_index'])])
    raw['frame_pool_indices'] = current_ids
    history_ids = torch.full_like(raw['history']['history_obs_source_index'][..., -1], -1)
    for row, uid in enumerate(uids):
        current = set(raw['meta']['current_obs_source_index'][row].tolist())
        for slot, index in enumerate(raw['history']['history_obs_source_index'][row, :, -1].tolist()):
            if raw['history']['history_pair_valid'][row, slot, -1] and index in current:
                history_ids[row, slot] = positions[(uid, index)]
    raw['history']['frame_pool_indices'] = history_ids
    raw['history']['history_rgb_valid'] = history_ids >= 0
    ref_ids = torch.tensor([[positions[(uid, int(index))] if valid else -1]
        for uid, index, valid in zip(uids, reference['observation_index'], reference['valid'])])
    reference['history']['frame_pool_indices'] = ref_ids
    reference['history']['history_rgb_valid'] = ref_ids >= 0
    batch['adapter_diagnostics']['visual_evidence'] = 'causal_reference_native_current2'
    batch['adapter_diagnostics']['query_unique_physical_frames'] = len(unique)
    batch['adapter_diagnostics']['query_unique_camera_images'] = len(unique) * len(rgb_keys)
    return batch
