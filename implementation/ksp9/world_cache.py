"""Precomputed world-feature cache (spec §15.13 item 4; v9.4 world branch = frozen, deterministic measurement).

The world branch is a frozen ViT copy + a fixed head + the deterministic eval transform, so its outputs are a pure
function of the robot-invisible frame: they can be computed once per frame and read back instead of running the ViT.
Per stored frame of every demo of a canonical_256 task file the cache holds
    W   (T, d_w)     float16   the world vector (fixed head: [mean-pool ; layout] -> d_w = 768 + 256)
    Wp  (T, P, r)    float16   per-patch features in the PROJECTED patch space (patch_space: proj): R^T LN(patch),
                               R = the localiser's seeded projection (r = 16)
(~ 2 KB + 6.3 KB per frame). File layout mirrors the dataset: <cache_root>/<path relative to the canonical_256
root>, group data/<demo>/{W, Wp}, frame-indexed by the STORED observation index (the same index the image readers
use). File attributes carry the signature (world_vit_hash, head / projection settings, transform, dtype); a cache is
used only when its signature equals the model's (`signature`), otherwise the data path falls back to the online
world branch with a loud warning. manifest.json lists every file with its frame count and sha256.

Pure helpers (numpy; h5py imported lazily) - unit tested on CPU where h5py exists; the builder is
tools/ksp9/cache_world_features.py, the reader ksp9.data.WorldCacheReader.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Dict, Iterable, Optional

import numpy as np

CACHE_VERSION = 1
SIG_KEYS = ('version', 'world_vit_hash', 'world_proj', 'fixed_layout_dim', 'fixed_seed', 'patch_space',
            'localizer_proj_dim', 'localizer_proj_seed', 'transform', 'image_key')


def signature(world_vit_hash: Optional[str], cfg: Dict, image_key: str = 'agentview_world_256') -> Dict:
    """Everything the cached values depend on. Two caches / a cache and a model are interchangeable iff equal."""
    return dict(version=CACHE_VERSION, world_vit_hash=str(world_vit_hash), world_proj=str(cfg.get('world_proj')),
                fixed_layout_dim=int(cfg.get('fixed_layout_dim', 256)), fixed_seed=int(cfg.get('fixed_seed', 0)),
                patch_space=str(cfg.get('patch_space', 'full')),
                localizer_proj_dim=int(cfg.get('localizer_proj_dim', 16)),
                localizer_proj_seed=int(cfg.get('localizer_proj_seed', 0)), transform='eval', image_key=image_key)


def signature_mismatch(a: Dict, b: Dict) -> Dict:
    """{key: (a, b)} of the differing signature entries (empty = compatible)."""
    return {k: (a.get(k), b.get(k)) for k in SIG_KEYS if str(a.get(k)) != str(b.get(k))}


def cache_path(src_file: str, root_256: str, cache_root: str) -> Path:
    """canonical_256 task file -> its cache file (same relative path)."""
    rel = Path(src_file).resolve().relative_to(Path(root_256).resolve()) if Path(src_file).is_absolute() else \
        Path(src_file)
    return Path(cache_root) / rel


def file_sha256(path, block: int = 8 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(block), b''):
            h.update(chunk)
    return h.hexdigest()


def write_file(path, demos: Dict[str, Dict[str, np.ndarray]], sig: Dict) -> int:
    """Write one cache file atomically: demos {demo_key: dict(W (T, d), Wp (T, P, r))} -> frames written."""
    import h5py
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.tmp{os.getpid()}')
    n = 0
    with h5py.File(tmp, 'w') as f:
        for k, v in sig.items():
            f.attrs[k] = v
        g = f.create_group('data')
        for dk, arr in sorted(demos.items()):
            gd = g.create_group(dk)
            W = np.asarray(arr['W'], np.float16)
            Wp = np.asarray(arr['Wp'], np.float16)
            if len(W) != len(Wp):
                raise ValueError(f'{dk}: W has {len(W)} frames, Wp {len(Wp)}')
            gd.create_dataset('W', data=W, chunks=(min(64, len(W)), W.shape[1]))
            gd.create_dataset('Wp', data=Wp, chunks=(min(16, len(Wp)),) + Wp.shape[1:])
            gd.attrs['frames'] = len(W)
            n += len(W)
        f.attrs['complete'] = True
        f.attrs['frames'] = n
    os.replace(tmp, path)
    return n


def read_signature(path) -> Optional[Dict]:
    import h5py
    try:
        with h5py.File(path, 'r') as f:
            if not f.attrs.get('complete', False):
                return None
            return {k: (f.attrs[k].item() if hasattr(f.attrs[k], 'item') else f.attrs[k]) for k in SIG_KEYS
                    if k in f.attrs}
    except (OSError, KeyError):
        return None


def is_complete(path, sig: Optional[Dict] = None) -> bool:
    s = read_signature(path) if Path(path).exists() else None
    return s is not None and (sig is None or not signature_mismatch(s, sig))


def read_frames(h5file, demo_key: str, stored_idx: Iterable[int]):
    """(W (F, d), Wp (F, P, r)) float16 at stored frame indices (order and duplicates preserved)."""
    idx = np.asarray(list(stored_idx), np.int64)
    g = h5file[f'data/{demo_key}']
    uniq, inv = np.unique(idx, return_inverse=True)
    return np.asarray(g['W'][uniq])[inv], np.asarray(g['Wp'][uniq])[inv]


def write_manifest(cache_root, files: Iterable, sig: Dict) -> Dict:
    """manifest.json: signature + per file {frames, sha256} of every complete cache file."""
    import h5py
    out = dict(signature=sig, files={})
    for p in sorted(Path(x) for x in files):
        with h5py.File(p, 'r') as f:
            frames = int(f.attrs.get('frames', 0))
        out['files'][str(p.relative_to(cache_root))] = dict(frames=frames, sha256=file_sha256(p))
    out['total_frames'] = int(sum(v['frames'] for v in out['files'].values()))
    (Path(cache_root) / 'manifest.json').write_text(json.dumps(out, indent=1))
    return out


def shard(items, index: int, count: int):
    """Deterministic round-robin shard of a sorted list (multi-GPU builds by file)."""
    items = sorted(items)
    return [x for i, x in enumerate(items) if i % int(count) == int(index)]


__all__ = ['CACHE_VERSION', 'SIG_KEYS', 'signature', 'signature_mismatch', 'cache_path', 'file_sha256', 'write_file',
           'read_signature', 'is_complete', 'read_frames', 'write_manifest', 'shard']
