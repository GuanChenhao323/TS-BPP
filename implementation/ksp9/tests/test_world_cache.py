"""§15.13.4 world-feature cache: signature, paths, sharding (CPU); file round trip (needs h5py)."""
from pathlib import Path

import numpy as np
import pytest

from ksp9 import config as C
from ksp9 import world_cache as WC


def test_signature_and_mismatch():
    cfg = dict(C.resolve({'patch_space': 'proj'}))
    a = WC.signature('ab' * 32, cfg)
    assert set(a) == set(WC.SIG_KEYS) and a['patch_space'] == 'proj' and a['transform'] == 'eval'
    assert WC.signature_mismatch(a, dict(a)) == {}
    b = WC.signature('cd' * 32, cfg)
    assert set(WC.signature_mismatch(a, b)) == {'world_vit_hash'}
    c = WC.signature('ab' * 32, dict(cfg, patch_space='full'))
    assert set(WC.signature_mismatch(a, c)) == {'patch_space'}


def test_paths_and_shards(tmp_path):
    root = tmp_path / 'canonical_256'
    src = root / 'suite' / 'task_demo.hdf5'
    assert WC.cache_path(str(src), str(root), str(tmp_path / 'cache')) == tmp_path / 'cache' / 'suite' / 'task_demo.hdf5'
    files = [f'f{i}' for i in range(7)]
    parts = [WC.shard(files, i, 3) for i in range(3)]
    assert sorted(sum(parts, [])) == sorted(files) and all(len(p) in (2, 3) for p in parts)


def test_file_round_trip(tmp_path):
    pytest.importorskip('h5py')
    import h5py
    sig = WC.signature('ab' * 32, dict(C.resolve({'patch_space': 'proj'})))
    rng = np.random.default_rng(0)
    demos = {'demo_0': dict(W=rng.normal(size=(30, 1024)), Wp=rng.normal(size=(30, 196, 16))),
             'demo_1': dict(W=rng.normal(size=(12, 1024)), Wp=rng.normal(size=(12, 196, 16)))}
    path = tmp_path / 'cache' / 'a' / 'x.hdf5'
    assert WC.write_file(path, demos, sig) == 42 and WC.is_complete(path, sig)
    assert not WC.is_complete(path, dict(sig, world_vit_hash='cd' * 32))
    with h5py.File(path, 'r') as f:
        W, Wp = WC.read_frames(f, 'demo_0', [5, 0, 5])
    assert W.dtype == np.float16 and W.shape == (3, 1024) and Wp.shape == (3, 196, 16)
    assert np.allclose(W[0], demos['demo_0']['W'][5], atol=1e-2) and np.array_equal(W[0], W[2])
    m = WC.write_manifest(tmp_path / 'cache', [path], sig)
    assert m['total_frames'] == 42 and len(m['files']['a/x.hdf5']['sha256']) == 64
    assert (Path(tmp_path) / 'cache' / 'manifest.json').exists()
