import numpy as np
import pytest

from ksp.data import timewarp as tw
from ksp.eval import prompt_transforms as pt


def assert_raises(exc, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc:
        return
    raise AssertionError(f"{exc.__name__} not raised")


def random_actions(T, seed=0):
    rng = np.random.default_rng(seed)
    a = np.zeros((T, 10))
    a[:, :3] = rng.normal(0, 0.01, (T, 3))
    a[:, 3:9] = tw.matrix_to_rot6d(tw.axis_angle_to_matrix(rng.normal(0, 0.05, (T, 3))))
    a[:, 9] = np.where((np.arange(T) > T // 3) & (np.arange(T) < 2 * T // 3), 1.0, -1.0)
    return a.astype(np.float32)


def native_pair_chunker(obs, actions, chunk=20):
    """Numpy copy of BPP sampler pair-prompt path + PromptActionChunker(obs_predownsampled=True, zeros)."""
    T = len(actions)
    obs_ds = {k: v[0:T:chunk] for k, v in obs.items()}  # sample_prompting_data(downsample_obs_by_chunk)
    B_act = actions[None]
    downsampled_length = T // chunk
    less = downsampled_length == 0
    if less:
        downsampled_length = 1
    partial = (T % chunk) != 0
    if partial and not less:
        downsampled_length += 1
    trimmed_T = downsampled_length * chunk
    out_obs = {k: v[:downsampled_length] for k, v in obs_ds.items()}
    tr = B_act[:, :trimmed_T]
    if tr.shape[1] < trimmed_T:
        tr = np.concatenate([tr, np.zeros((1, trimmed_T - tr.shape[1], 10), tr.dtype)], axis=1)
    return out_obs, tr.reshape(1, downsampled_length, chunk, 10)[0]


@pytest.mark.parametrize("T", [7, 20, 40, 137, 301])
def test_identity_matches_native_chunker(T):
    a = random_actions(T, T)
    obs = {"ee_pos": np.arange(T * 3, dtype=np.float32).reshape(T, 3),
           "agentview_rgb": np.arange(T, dtype=np.uint8)[:, None, None, None] * np.ones((1, 2, 2, 3), np.uint8)}
    native_obs, native_act = native_pair_chunker(obs, a)
    cp = pt.apply_transform("identity", a, seed=0)
    np.testing.assert_array_equal(cp.actions, native_act)
    got = pt.materialize(cp, [pt.array_accessor(obs)])
    for k in obs:
        np.testing.assert_array_equal(got[k], native_obs[k])
    assert cp.meta["transform"] == "identity" and cp.keep_mask is None


@pytest.mark.parametrize("name", ["speed_0.25", "speed_0.5", "speed_2", "speed_4"])
def test_global_speed_chunk_counts_and_displacement(name):
    a = random_actions(200, 1)
    cp = pt.apply_transform(name, a, seed=3)
    s = float(name.split("_")[1])
    expected_steps = 200 * int(np.ceil(1 / s)) if s < 1 else int(np.ceil(200 / s))
    assert abs(cp.n_chunks - int(np.ceil(expected_steps / 20))) <= 1
    flat = cp.actions.reshape(-1, 10)
    np.testing.assert_allclose(flat[:, :3].sum(0), a[:, :3].sum(0), atol=1e-4)
    assert np.all(np.diff(cp.frames) >= 0)
    np.testing.assert_array_equal(cp.source_chunks, cp.frames // 20)


def test_piecewise_deterministic_and_in_range():
    a = random_actions(300, 2)
    c1 = pt.apply_transform("piecewise_in", a, seed=11)
    c2 = pt.apply_transform("piecewise_in", a, seed=11)
    c3 = pt.apply_transform("piecewise_in", a, seed=12)
    np.testing.assert_array_equal(c1.actions, c2.actions)
    assert c1.meta["warp"] == c2.meta["warp"]
    assert c1.meta["warp"] != c3.meta["warp"]
    w = c1.meta["warp"]
    assert 2 <= len(w["speeds"]) <= 5 and all(0.5 <= s <= 2.5 for s in w["speeds"])
    assert w["pauses"] == [] and w["offset"] == 0
    o = pt.apply_transform("piecewise_out", a, seed=11).meta["warp"]
    assert 6 <= len(o["speeds"]) <= 8 and all(0.25 <= s <= 4.0 for s in o["speeds"])


def test_pauses_short_long_avoid_events():
    a = random_actions(400, 3)
    events = [100, 250]
    cp = pt.apply_transform("pause_short", a, seed=5, event_steps=events)
    pauses = cp.meta["warp"]["pauses"]
    assert len(pauses) == 2 and all(n == 30 for _, n in pauses)
    assert all(min(abs(t - e) for e in events) > 20 for t, _ in pauses)
    assert cp.meta["n_warped_steps"] == 460
    cl = pt.apply_transform("pause_long", a, seed=5)
    assert all(100 <= n <= 160 for _, n in cl.meta["warp"]["pauses"])
    # pause steps are zero motion with held gripper
    flat = cp.actions.reshape(-1, 10)[:cp.meta["n_warped_steps"]]
    zero_motion = np.all(np.abs(flat[:, :3]) == 0, axis=1)
    assert zero_motion.sum() >= 60


def test_delete_transit_event_equal_counts_and_reindex():
    a = random_actions(400, 4)  # 20 chunks
    events = [65, 205, 330]  # chunks 3, 10, 16 -> +-1 => 9 event chunks
    ct = pt.apply_transform("delete_transit", a, seed=9, event_steps=events)
    ce = pt.apply_transform("delete_event", a, seed=9, event_steps=events)
    assert ct.meta["n_deleted"] == ce.meta["n_deleted"] == 6  # round(0.3*20)
    assert ct.n_chunks == ce.n_chunks == 14
    ev = set(ct.meta["event_chunks"])
    assert len(ev) == 9
    assert not set(ct.meta["deleted_chunks"]) & ev
    assert set(ce.meta["deleted_chunks"]) <= ev
    base = pt.chunk_identity(a)
    np.testing.assert_array_equal(ct.actions, base.actions[ct.meta["kept_chunks"]])
    np.testing.assert_array_equal(ct.frames, np.asarray(ct.meta["kept_chunks"]) * 20)
    assert_raises(pt.TransformNotApplicable, pt.apply_transform, "delete_event", a, seed=9, event_steps=[])


@pytest.mark.parametrize("method", list(pt.KEEP_METHODS))
def test_keep_masks_exact_counts(method):
    n = 23
    scores = np.random.default_rng(0).random(n)
    for frac in pt.KEEP_FRACTIONS:
        m, info = pt.keep_mask(n, frac, method, seed=4, event_chunks=[2, 11, 19], scores=scores)
        assert m.dtype == np.bool_ and m.sum() == pt.keep_count(n, frac) == info["k"]
        m2, _ = pt.keep_mask(n, frac, method, seed=4, event_chunks=[2, 11, 19], scores=scores)
        np.testing.assert_array_equal(m, m2)
    assert pt.keep_count(23, 1.0) == 23 and pt.keep_count(23, 0.1) == 2 and pt.keep_count(3, 0.1) == 1


def test_keep_methods_semantics():
    n = 20
    m, _ = pt.keep_mask(n, 0.2, "uniform")
    np.testing.assert_array_equal(np.flatnonzero(m), np.round(np.linspace(0, 19, 4)).astype(int))
    m, _ = pt.keep_mask(n, 0.15, "gripper_event", seed=1, event_chunks=[5, 12, 18])
    np.testing.assert_array_equal(np.flatnonzero(m), [5, 12, 18])
    m, _ = pt.keep_mask(n, 0.3, "gripper_event", seed=1, event_chunks=[5, 12, 18])
    kept = np.flatnonzero(m)
    assert {5, 12, 18} <= set(kept) and all(min(abs(k - e) for e in (5, 12, 18)) <= 1 for k in kept)
    s = np.arange(n, dtype=float)
    m, _ = pt.keep_mask(n, 0.1, "bpp_attention", scores=s)
    np.testing.assert_array_equal(np.flatnonzero(m), [18, 19])
    assert_raises(pt.TransformNotApplicable, pt.keep_mask, n, 0.1, "bpp_attention", scores=np.ones(5))


def test_apply_keep_delete_vs_override():
    a = random_actions(250, 5)  # 13 chunks
    d = pt.apply_transform("keep", a, seed=2, params=dict(method="random", fraction=0.3))
    o = pt.apply_transform("keep", a, seed=2, params=dict(method="random", fraction=0.3, application="override"))
    assert o.n_chunks == 13 and o.keep_mask.sum() == 4 and d.n_chunks == 4
    np.testing.assert_array_equal(np.flatnonzero(o.keep_mask), d.meta["kept_chunks"])
    np.testing.assert_array_equal(d.actions, o.actions[o.keep_mask])
    rec = pt.transform_record(o)
    assert rec["keep_mask"].count(1) == 4


def test_segment_structure_and_surgery():
    groups, transits = pt.segment_structure(np.array([0, 1, 1, 0, 0, 1, 0], bool))
    assert [g.tolist() for g in groups] == [[1, 2], [5]]
    assert [t.tolist() for t in transits] == [[0], [3, 4], [6]]
    groups, transits = pt.segment_structure(np.array([1, 1, 0], bool))
    assert [t.tolist() for t in transits] == [[], [2]]

    a = random_actions(200, 6)   # 10 chunks
    b = random_actions(300, 7)   # 15 chunks
    ka = np.zeros(10, bool); ka[[2, 3, 7]] = True
    kb = np.zeros(15, bool); kb[[4, 10, 11]] = True
    st = pt.apply_transform("swap_transit", a, seed=0, other_actions=b, key_mask=ka, other_key_mask=kb)
    # A keys (2,3),(7) kept; B transits [0..3],[5..9],[12..14]
    roles = st.meta["roles"]
    assert st.n_chunks == 3 + 4 + 5 + 3
    np.testing.assert_array_equal(st.sources[np.asarray(roles) == "key"], [0, 0, 0])
    np.testing.assert_array_equal(st.source_chunks[np.asarray(roles) == "key"], [2, 3, 7])
    np.testing.assert_array_equal(st.source_chunks[:4], [0, 1, 2, 3])
    assert (st.sources[:4] == 1).all()
    bi = pt.chunk_identity(b)
    np.testing.assert_array_equal(st.actions[0], bi.actions[0])
    sk = pt.apply_transform("swap_keys", a, seed=0, other_actions=b, key_mask=ka, other_key_mask=kb)
    assert sk.n_chunks == 10 - 3 + 3
    np.testing.assert_array_equal(sk.sources[np.asarray(sk.meta["roles"]) == "key"], [1, 1, 1])
    np.testing.assert_array_equal(sk.source_chunks[np.asarray(sk.meta["roles"]) == "key"], [4, 10, 11])
    np.testing.assert_array_equal(sk.frames[np.asarray(sk.meta["roles"]) == "key"], [80, 200, 220])
    kb2 = np.zeros(15, bool); kb2[[4]] = True
    assert_raises(pt.TransformNotApplicable, pt.apply_transform, "swap_keys", a, seed=0, other_actions=b,
                  key_mask=ka, other_key_mask=kb2)


def test_materialize_multi_source_and_event_mapping():
    a = random_actions(100, 8)
    b = random_actions(100, 9)
    obs_a = {"x": np.arange(100) * 1.0}
    obs_b = {"x": 1000 + np.arange(100) * 1.0}
    ka = np.array([0, 1, 0, 0, 1], bool)
    kb = np.array([1, 0, 0, 1, 0], bool)
    sk = pt.apply_transform("swap_keys", a, seed=0, other_actions=b, key_mask=ka, other_key_mask=kb)
    x = pt.materialize(sk, [pt.array_accessor(obs_a), pt.array_accessor(obs_b)])["x"]
    np.testing.assert_array_equal(x, [0, 1000, 40, 60, 1060])
    ev = pt.output_event_mask(sk, [ka, kb])
    np.testing.assert_array_equal(ev, [False, True, False, False, True])
    w = pt.apply_transform("speed_0.5", a, seed=0)
    em = pt.output_event_mask(w, [np.array([0, 0, 1, 0, 0], bool)])
    assert em.sum() == 2  # chunk 2 of the original spans two chunks at half speed


def test_transform_seed_stable():
    assert pt.transform_seed(0, "task", "ep") == pt.transform_seed(0, "task", "ep")
    assert pt.transform_seed(0, "task", "ep") != pt.transform_seed(1, "task", "ep")
