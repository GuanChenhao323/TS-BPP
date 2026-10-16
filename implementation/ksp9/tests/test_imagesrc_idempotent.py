"""swap_rgb_source runs again at every epoch (BPP rebuilds BatchedByTaskDataset per epoch): map_path must accept a path
that already lies under the canonical_256 root (crash at the M0_tempo epoch-2 start, 2026-10-15)."""
from pathlib import Path

import numpy as np
import pytest

from ksp9.imagesrc import map_path, swap_rgb_source


def test_map_path_idempotent(tmp_path):
    src, dst = tmp_path / 'canonical', tmp_path / 'canonical_256'
    (src / 'a').mkdir(parents=True)
    (dst / 'a').mkdir(parents=True)
    rm = {'from': str(src), 'to': str(dst)}
    once = map_path(str(src / 'a' / 'x.hdf5'), rm)
    assert Path(once) == dst / 'a' / 'x.hdf5'
    assert Path(map_path(once, rm)).resolve() == Path(once).resolve()
    with pytest.raises(ValueError):           # unrelated paths still fail loudly
        map_path(str(tmp_path / 'other' / 'x.hdf5'), rm)


def test_swap_twice(tmp_path):
    h5py = pytest.importorskip('h5py')
    hr = pytest.importorskip('tsbpp.hdf5_replay')
    src, dst = tmp_path / 'canonical', tmp_path / 'canonical_256'
    for root, key, size in ((src, 'agentview_rgb', 8), (dst, 'agentview_rgb_256', 16)):
        root.mkdir()
        with h5py.File(root / 'd.hdf5', 'w') as f:
            f[f'data/demo_0/obs/{key}'] = np.full((3, size, size, 3), size, np.uint8)
    role = sorted(hr.ROLES)[0]
    ep = hr.EpisodeRef(str((src / 'd.hdf5').resolve()), 't', 'demo_0', 'e', role, 3)
    pool = hr._FilePool(4)

    class Replay:
        rgb_keys = ('agentview_rgb',)
        data = {'agentview_rgb': hr._EpisodeArray((ep,), 'obs/agentview_rgb', (8, 8, 3), np.uint8, pool)}

    rm = {'from': str(src), 'to': str(dst)}
    r = Replay()
    swap_rgb_source(r, [], rm)
    first = r.data['agentview_rgb']
    swap_rgb_source(r, [], rm)                # second epoch
    assert r.data['agentview_rgb'].shape[1:] == (16, 16, 3)
    assert r.data['agentview_rgb'].episodes[0].path == first.episodes[0].path
