"""canonical_256 image source (results/data256_report.md): the canonical HDF5 files re-rendered at 256 px under a
parallel root with the same relative paths; RGB in obs/<key>_256, robot masks in obs/<camera>_robot_mask. Actions,
low-dim obs and the R1 causal indices are identical to the canonical files, so only the RGB arrays of the replay view
are re-pointed. Pure python (h5py / tsbpp imported lazily).
"""

from __future__ import annotations

from typing import Optional


def map_path(path: str, root_map: Optional[dict]) -> str:
    """canonical file path -> the same relative path under root_map['to'] (identity when root_map is None)."""
    if not root_map:
        return str(path)
    from pathlib import Path
    src, dst = Path(root_map['from']).resolve(), Path(root_map['to'])
    return str(dst / Path(path).resolve().relative_to(src))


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


__all__ = ['map_path', 'swap_rgb_source']
