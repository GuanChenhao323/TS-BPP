"""§16.2 reviewer batch on CPU: static de-duplication baseline, non-privileged plate view, p_t controls, recovery
curve, configs."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from ksp9 import baselines as BL
from ksp9 import config as C
from ksp9 import plate as PL
from ksp9.eval import p_at_step

REPO = Path(__file__).resolve().parents[3]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------------------------------------ static dedup
def _actions_with_pause():
    from ksp.eval import prompt_transforms as pt
    a = np.zeros((200, 10)); a[:, 0] = 0.05; a[:, 3:9] = [1, 0, 0, 0, 1, 0]; a[:, 9] = -1; a[100:, 9] = 1
    from ksp.data import timewarp as tw
    spec = tw.WarpSpec(boundaries=[0, 200], speeds=[1.0], pauses=[(60, 60)], offset=0)   # 3 inserted chunks
    return pt.warp_prompt(a, spec, 'pause_test', 20)


def test_static_dedup_robot_and_pixel():
    cp = _actions_with_pause()
    st = BL.static_chunks_robot(cp.actions)
    assert st.sum() == 3 and not st[0]                                    # the 3 inserted pause chunks
    keep = BL.dedup_keep(st)
    assert (~keep).sum() == 2                                             # at most one chunk per static run kept
    out = BL.dedup_static(cp, 'robot')
    assert out.n_chunks == cp.n_chunks - 2 and out.meta['static_dedup_dropped'] == 2
    imgs = np.random.default_rng(0).uniform(size=(cp.n_chunks, 3, 8, 8))
    for i in np.flatnonzero(st):
        imgs[i] = imgs[i - 1]                                             # repeated frames
    assert np.array_equal(BL.static_chunks_pixel(imgs), st)
    assert BL.dedup_static(cp, 'pixel', images=imgs).n_chunks == out.n_chunks
    assert BL.dedup_keep(np.zeros(4, bool)).all()
    with pytest.raises(ValueError):
        BL.dedup_static(cp, 'pixel')


# ------------------------------------------------------------------------------------------------ plate view
def test_background_plate_last_seen_and_frozen_under_mask():
    T, H, W = 4, 12, 12
    frames = np.zeros((T, H, W, 3), np.uint8)
    frames[:, :, :] = 50                                                  # background
    masks = np.zeros((T, H, W), bool)
    frames[0, 2:4, 2:4] = 200; masks[0, 2:4, 2:4] = True                  # robot at frame 0 (seen in the plate)
    frames[1, 6:8, 6:8] = 200; masks[1, 6:8, 6:8] = True                  # robot moved away
    frames[2, 6:8, 6:8] = 200; masks[2, 6:8, 6:8] = True
    frames[2, 0, 0] = 120                                                 # a world change outside the mask
    out = PL.plate_sequence(frames, masks, dilate_px=1)
    assert (out[0] == frames[0]).all()                                    # initialised from the first frame
    assert (out[1, 2:4, 2:4] == 50).all()                                 # robot left -> background seen again
    assert (out[1, 6:8, 6:8] == 50).all() and (out[2, 6:8, 6:8] == 50).all()   # frozen under the (dilated) mask
    assert out[2, 0, 0, 0] == 120                                         # world changes pass through
    chw = PL.update_plate(frames[0].transpose(2, 0, 1), frames[1].transpose(2, 0, 1), masks[1], 1)
    assert chw.shape == (3, H, W) and (chw[:, 6:8, 6:8] == 50).all()      # CHW: masked pixels come from the plate
    assert (chw[:, 2:4, 2:4] == 50).all()                                  # unmasked pixels from the new frame
    d = PL.dilate(masks[1], 1)
    assert d[5:9, 5:9].all() and d.sum() == 16


def test_world_image_modes():
    assert C.resolve(dict(world_image='masked_plate'))['world_image'] == 'masked_plate'
    assert C.world_from_images(dict(world_image='masked_plate')) and not C.world_from_images(dict(world_image='masked'))
    with pytest.raises(ValueError):
        C.resolve(dict(world_image='sam'))


# ------------------------------------------------------------------------------------------------ p_t controls
def test_noise_split_and_oracle_progress():
    rng = np.random.default_rng(0)
    p = np.array([0.0, 1.5, 2.0])
    assert np.array_equal(BL.noisy_p(p, 0.0, 3, rng), p)
    q = BL.noisy_p(np.full(1000, 1.0), 0.3, 3, rng)
    assert q.min() >= 0 and q.max() <= 2 and abs(q.std() - 0.3) < 0.05
    k, r = BL.split_p(np.array([0.0, 1.25, 2.0]))
    assert k.tolist() == [0, 1, 2] and np.allclose(r, [0, 0.25, 0])
    X = np.array([[0, 0], [1, 0], [2, 0]], float)                         # prompt object path, p = 0, 0.5, 1
    pp = BL.oracle_progress(np.array([[1.5, 0.1], [0.0, 0.0]]), X, np.array([0.0, 0.5, 1.0]))
    assert np.allclose(pp, [0.75, 0.0])
    assert BL.object_vectors(np.zeros((2, 3, 3)), np.ones((2, 1))).shape == (2, 10)


def test_p_at_step():
    arr = dict(t=np.array([0, 8, 16, 24]), p_t=np.array([0.0, 0.2, 0.9, 1.1]))
    assert p_at_step(arr, 17) == pytest.approx(0.9) and p_at_step(arr, 0) == 0.0 and p_at_step(dict(t=[]), 3) is None


# ------------------------------------------------------------------------------------------------ recovery curve
def test_recovery_curve_bins():
    rc = _load('k9_recovery_t', REPO / 'tools/ksp9/k9_recovery_curve.py')
    metas = [dict(perturbation=dict(triggered=True, trigger_step=s, kind='P2'), success=ok,
                  prompt_oracle=dict(n_chunks=10), ksp9_p_at_perturbation=p, ksp9_K=3)
             for s, ok, p in ((20, True, 0.2), (100, False, 1.0), (180, True, 1.9))]
    metas.append(dict(perturbation=dict(triggered=False), success=True))
    pts = [x for x in (rc.trial_points(m) for m in metas) if x is not None]
    assert len(pts) == 3 and pts[1]['progress'] == pytest.approx(0.5) and pts[0]['time_frac'] == pytest.approx(0.1)
    cv = rc.curve(pts, 'progress', 5)
    assert [b['n'] for b in cv] == [1, 0, 1, 0, 1] and cv[2]['rate'] == 0.0
    lo, hi = rc.wilson(5, 10)
    assert lo < 0.5 < hi


# ------------------------------------------------------------------------------------------------ configs
def test_reviewer_batch_configs():
    import yaml
    base = REPO / 'implementation/ksp9/configs'
    for mode in ('pixel', 'robot'):
        c = yaml.safe_load((base / f'bpp_static_dedup_{mode}.yaml').read_text())
        assert C.is_bpp_degenerate(C.resolve(c['encoder'])) and c['data']['static_dedup'] == mode
        assert not c['data'].get('partner') and not c['data'].get('masks')
    pl = yaml.safe_load((base / 'ksp9_chain_smoke_v96_plate.yaml').read_text())
    assert pl['encoder']['world_image'] == 'masked_plate' and pl['data']['world_image'] == 'masked_plate'
    s0 = yaml.safe_load((base / 'ksp9_stage0_plate.yaml').read_text())
    assert s0['encoder']['world_image'] == 'masked_plate' and s0['data']['world_source'] == 'online'
