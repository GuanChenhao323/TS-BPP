"""Stored canonical_256 masks are raw (upside-down) like the stored rgb; BPP's loader flips images upright, so MaskReader
must return vertically flipped masks (Phase-0 check m found the masks mirrored below the arm)."""
from types import SimpleNamespace

import numpy as np
import pytest

h5py = pytest.importorskip('h5py')

from ksp9.data import MaskReader, mask_to_image_orientation  # noqa: E402


def test_mask_orientation_helper():
    m = np.zeros((2, 4, 3), np.uint8); m[:, 0, 1] = 1                     # top row in the raw frame
    out = mask_to_image_orientation(m)
    assert out[:, -1, 1].all() and out[:, 0].sum() == 0                  # -> bottom row upright


def test_mask_reader_flips(tmp_path):
    p = tmp_path / 'demo.hdf5'
    raw = np.zeros((3, 8, 8), np.uint8); raw[:, :2, :] = 1                # arm at the top of the raw (upside-down) frame
    with h5py.File(p, 'w') as f:
        f.create_dataset('data/demo_0/obs/agentview_robot_mask', data=raw)
    ep = SimpleNamespace(episode_uid='u', path=str(p), demo_key='demo_0')
    replay = SimpleNamespace(episodes=[ep])                               # no get_causal_indices -> identity frames
    m = MaskReader(replay, 'agentview_robot_mask').read('u', [0, 2])
    assert m.shape == (2, 8, 8)
    assert m[:, -2:, :].all() and m[:, :-2, :].sum() == 0
