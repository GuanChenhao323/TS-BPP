"""canonical_256 image source (results/data256_report.md): the canonical HDF5 files re-rendered at 256 px under a
parallel root with the same relative paths; RGB in obs/<key>_256, robot masks in obs/<camera>_robot_mask. Actions,
low-dim obs and the R1 causal indices are identical to the canonical files, so only the RGB arrays of the replay view
are re-pointed. Pure python (h5py / tsbpp imported lazily).
"""

from __future__ import annotations

from typing import Optional

import numpy as np


def image_root_maps(cfg9: dict):
    """The data config's image root map(s): cfg9['image_root_map'] unchanged (dict or None), or - with
    cfg9['aug_image_root_map'] (tools/ksp11/train_ksp11.py --aug-root) - the list [image_root_map, aug_image_root_map].
    EXEC-FIX aug plumbing (Fable 2026-10-20 b)"""
    aug = cfg9.get('aug_image_root_map')
    if not aug:
        return cfg9.get('image_root_map')
    if not cfg9.get('image_root_map'):
        raise ValueError('aug_image_root_map needs image_root_map (the 256 root of the originals)')
    return [dict(cfg9['image_root_map']), dict(aug)]


def root_map_for(path: str, root_maps):
    """The map of a list whose 'to' (already mapped) or else 'from' root contains `path`; ValueError when none does.
    EXEC-FIX aug plumbing (Fable 2026-10-20 b)"""
    from pathlib import Path
    p = Path(path).resolve()
    for key in ('to', 'from'):
        for m in root_maps:
            if p.is_relative_to(Path(m[key]).resolve()):
                return m
    raise ValueError(f'{p} is under none of the image roots {[m["from"] for m in root_maps]}')


def map_path(path: str, root_map) -> str:
    """canonical file path -> the same relative path under root_map['to'] (identity when root_map is None). A list of
    maps (originals + relocation-aug, image_root_maps) applies the one whose root contains the file (root_map_for)."""
    if not root_map:
        return str(path)
    if isinstance(root_map, (list, tuple)):   # EXEC-FIX aug plumbing (Fable 2026-10-20 b)
        root_map = root_map_for(path, root_map)
    from pathlib import Path
    src, dst = Path(root_map['from']).resolve(), Path(root_map['to'])
    p = Path(path).resolve()
    if p.is_relative_to(dst.resolve()):   # already mapped: BPP rebuilds the batched dataset (and re-runs the swap) every
        return str(p)                     # epoch on the same replay buffer, which already points at canonical_256
    return str(dst / p.relative_to(src))


def swap_rgb_source(replay, holders, root_map: dict, suffix: str = '_256', keys=None) -> dict:
    """Point the RGB arrays of an Hdf5ReplayView at the canonical_256 files (obs/<key><suffix>, same stored frame
    indices) and replace every reference to the old arrays inside `holders` (e.g. the samplers' prepared buffers).
    Returns {key: (old shape, new shape)}.                                         # engineering (data256 layout)"""
    import h5py
    from dataclasses import replace as dc_replace
    from tsbpp.hdf5_replay import _EpisodeArray
    data = replay.data if hasattr(replay, 'data') else replay.root['data']
    keys = list(keys or getattr(replay, 'rgb_keys', ()))
    out = {}
    for key in keys:
        old = data[key]
        if not isinstance(old, _EpisodeArray):
            raise TypeError(f'{key} is not an HDF5 episode array')
        eps = tuple(dc_replace(e, path=map_path(e.path, root_map)) for e in old.episodes)
        with h5py.File(eps[0].path, 'r') as f:
            ds = f[f'data/{eps[0].demo_key}/obs/{key}{suffix}']
            tail, dtype = ds.shape[1:], ds.dtype
        new = _EpisodeArray(eps, f'obs/{key}{suffix}', tail, dtype, old.pool, old.source_indices)
        data[key] = new
        n = sum(_replace_refs(h, old, new) for h in holders)
        for h in holders:                     # the samplers read RGB through prepared_replay_buffer[key]
            prb = getattr(h, 'prepared_replay_buffer', None)
            if prb is not None:
                try:
                    got = prb[key]
                except (KeyError, TypeError):
                    continue
                if got is not new:
                    raise RuntimeError(f'{key}: the sampler still reads the 128 px array after the canonical_256 swap')
        out[key] = (tuple(old.shape), tuple(new.shape), int(n))
    return out


def _replace_refs(obj, old, new, depth: int = 3, seen=None) -> int:
    """Replace every reference to `old` by `new` inside obj's attributes / dicts, up to `depth` levels."""
    seen = set() if seen is None else seen
    if depth < 0 or id(obj) in seen:
        return 0
    seen.add(id(obj))
    n = 0
    items = obj.items() if isinstance(obj, dict) else (vars(obj).items() if hasattr(obj, '__dict__') else ())
    for k, v in list(items):
        if v is old:
            if isinstance(obj, dict):
                obj[k] = new
            else:
                setattr(obj, k, new)
            n += 1
        elif isinstance(v, dict) or (hasattr(v, '__dict__') and not isinstance(v, type) and not callable(v)):
            n += _replace_refs(v, old, new, depth - 1, seen)
    return n


# ------------------------------------------------------------------------------------------------ frame-index probe
class IndexCodedFrames:
    """Stand-in for an RGB replay array (Phase-0 query-frame check, spec §14.5): global replay frame g is a CONSTANT
    image whose (R, G, B) = base-256 digits of g + 1 (0 never occurs). Any flip / crop / resize / 0-1 scaling the
    dataset applies keeps a constant image constant, so the frame index can be decoded from the dataset's own output."""

    def __init__(self, like):
        self.shape = tuple(like.shape)
        self.dtype = np.dtype(np.uint8)
        self.ndim = len(self.shape)

    def __len__(self):
        return self.shape[0]

    def __array__(self, dtype=None, copy=None):
        raise TypeError('index-coded frames are read by explicit indices only')

    def __getitem__(self, index):
        scalar = isinstance(index, (int, np.integer)) and not isinstance(index, (bool, np.bool_))
        if scalar:
            idx = np.asarray([index])
        elif isinstance(index, slice):
            idx = np.arange(*index.indices(len(self)))
        else:
            idx = np.asarray(index)
            if idx.dtype == np.bool_:
                idx = np.flatnonzero(idx)
        idx = idx.astype(np.int64)
        idx[idx < 0] += len(self)
        v = idx + 1
        out = np.empty((len(idx),) + self.shape[1:], np.uint8)
        out[..., 0] = (v % 256)[(...,) + (None,) * (out.ndim - 2)]
        out[..., 1] = ((v // 256) % 256)[(...,) + (None,) * (out.ndim - 2)]
        out[..., 2] = (v // 65536)[(...,) + (None,) * (out.ndim - 2)]
        return out[0] if scalar else out


def decode_index_image(img, channel_axis: int = 0, scale: float = 255.0) -> int:
    """Inverse of IndexCodedFrames for one image as the dataset returns it (CHW float in [0, 1] by default):
    the per-channel median -> base-256 digits -> global frame index."""
    x = np.moveaxis(np.asarray(img, np.float64), channel_axis, -1).reshape(-1, 3)
    d = np.rint(np.median(x, axis=0) * scale).astype(np.int64)
    return int(d[0] + 256 * d[1] + 65536 * d[2]) - 1


def swap_array(replay, holders, key: str, new):
    """Replace replay.data[key] (and every reference to it inside `holders`) by `new`; returns the old array."""
    data = replay.data if hasattr(replay, 'data') else replay.root['data']
    old = data[key]
    data[key] = new
    for h in holders:
        _replace_refs(h, old, new)
    return old


__all__ = ['image_root_maps', 'root_map_for', 'map_path', 'swap_rgb_source', 'IndexCodedFrames', 'decode_index_image', 'swap_array']
