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
    ca = pt.chunk_identity(random_actions(n * 20 - 7, 3)).actions
    assert ca.shape[0] == n
    for frac in pt.KEEP_FRACTIONS:
        m, info = pt.keep_mask(n, frac, method, seed=4, event_chunks=[2, 11, 19], scores=scores, chunk_actions=ca)
        assert m.dtype == np.bool_ and m.sum() == pt.keep_count(n, frac) == info["k"]
        m2, _ = pt.keep_mask(n, frac, method, seed=4, event_chunks=[2, 11, 19], scores=scores, chunk_actions=ca)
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


# ---------------------------------------------------------------- v5: heuristic keeps, fair tempo resampling


@pytest.mark.parametrize("method", list(pt.HEURISTIC_KEEP_METHODS))
def test_heuristic_keep_exact_count_first_last_and_matches_heuristics(method):
    from ksp.heuristics import heuristic_keep
    a = random_actions(437, 21)   # 22 chunks, zero-padded last chunk
    base = pt.chunk_identity(a)
    n = base.n_chunks
    for frac in (0.05, 0.1, 0.2, 0.3, 0.5, 1.0):
        k = pt.keep_count(n, frac)
        d = pt.apply_transform("keep", a, seed=5, params=dict(method=method, fraction=frac))
        o = pt.apply_transform("keep", a, seed=5, params=dict(method=method, fraction=frac, application="override"))
        kept = np.asarray(d.meta["kept_chunks"])
        assert d.n_chunks == k == len(kept) and o.keep_mask.sum() == k and o.n_chunks == n
        np.testing.assert_array_equal(np.flatnonzero(o.keep_mask), kept)
        np.testing.assert_array_equal(kept, heuristic_keep(method, base.actions, k))
        np.testing.assert_array_equal(d.actions, base.actions[kept])
        assert np.all(np.diff(kept) > 0)
        if k >= 2:
            assert kept[0] == 0 and kept[-1] == n - 1
        assert d.meta["method"] == method and d.meta["k"] == k
    # deterministic, seed-independent (purely action-driven)
    m1, _ = pt.keep_mask(n, 0.3, method, seed=1, chunk_actions=base.actions)
    m2, _ = pt.keep_mask(n, 0.3, method, seed=99, chunk_actions=base.actions)
    np.testing.assert_array_equal(m1, m2)
    assert_raises(pt.TransformNotApplicable, pt.keep_mask, n, 0.3, method)
    assert_raises(pt.TransformNotApplicable, pt.keep_mask, n, 0.3, method, chunk_actions=base.actions[:-1])


def test_arclength_keep_follows_motion_and_changepoint_finds_gripper_switch():
    # motion only in chunks 10..14 (5 of 20): arc-length keeps concentrate there
    a = np.zeros((400, 10), np.float32)
    a[:, 3:9] = [1, 0, 0, 0, 1, 0]
    a[:, 9] = -1.0
    a[200:300, 0] = 0.01
    m, _ = pt.keep_mask(20, 0.3, "arclength", chunk_actions=pt.chunk_identity(a).actions)
    kept = np.flatnonzero(m)
    assert kept[0] == 0 and kept[-1] == 19 and np.sum((kept >= 10) & (kept <= 14)) >= 3
    # a gripper close at step 205 (chunk 10) in otherwise steady motion -> changepoint keeps chunk 10
    b = np.zeros((400, 10), np.float32)
    b[:, 3:9] = [1, 0, 0, 0, 1, 0]
    b[:, 0] = 0.01
    b[:, 9] = np.where(np.arange(400) >= 205, 1.0, -1.0)
    m, _ = pt.keep_mask(20, 0.15, "changepoint", chunk_actions=pt.chunk_identity(b).actions)
    assert 10 in set(np.flatnonzero(m).tolist())


def test_resample_overlength_exact_max_and_meta():
    a = random_actions(300, 11)                       # 15 chunks
    cp = pt.apply_transform("speed_0.25", a, seed=0)  # ~60 chunks
    n = cp.n_chunks
    assert n > 50
    r = pt.resample_chunks(cp, 50)
    idx = np.round(np.linspace(0, n - 1, 50)).astype(int)
    assert r.n_chunks == 50 and r.meta["resampled"] is True
    assert r.meta["n_original_chunks"] == n == r.meta["n_chunks_before_resample"] and r.meta["n_chunks"] == 50
    np.testing.assert_array_equal(r.meta["resample_kept_chunks"], idx)
    np.testing.assert_array_equal(r.actions, cp.actions[idx])
    np.testing.assert_array_equal(r.frames, cp.frames[idx])
    np.testing.assert_array_equal(r.source_chunks, cp.source_chunks[idx])
    assert r.meta["warp"] == cp.meta["warp"] and r.meta["transform"] == "speed_0.25"
    assert np.all(np.diff(r.frames) >= 0) and r.frames[0] == cp.frames[0] and r.frames[-1] == cp.frames[-1]
    assert pt.resample_chunks(cp, n) is cp                     # not overlength: unchanged
    small = pt.resample_chunks(pt.chunk_identity(random_actions(60, 1)), 50)
    assert "resampled" not in small.meta
    for m in (1, 2, 49):
        assert pt.resample_chunks(cp, m).n_chunks == m
    # an earlier transform's n_original_chunks (keep/delete bookkeeping) is preserved
    kd = pt.apply_transform("keep", random_actions(1400, 2), seed=1, params=dict(method="uniform", fraction=0.5))
    assert kd.n_chunks == 35 and kd.meta["n_original_chunks"] == 70
    kr = pt.resample_chunks(kd, 20)
    assert kr.meta["n_original_chunks"] == 70 and kr.meta["n_chunks_before_resample"] == 35


def test_handle_overlength_modes():
    cp = pt.apply_transform("speed_0.25", random_actions(300, 12), seed=0)
    n = cp.n_chunks
    out, reason = pt.handle_overlength(cp, 50, "skip")
    assert out is None and reason == f"overlength {n} > 50"
    out, reason = pt.handle_overlength(cp, 50, "truncate")
    assert reason is None and out.n_chunks == 50 and out.meta["truncated_from"] == n
    np.testing.assert_array_equal(out.frames, cp.frames[:50])
    out, reason = pt.handle_overlength(cp, 50, "resample")
    assert reason is None and out.n_chunks == 50 and out.meta["resampled"]
    assert_raises(ValueError, pt.handle_overlength, cp, 50, "error")
    assert_raises(ValueError, pt.handle_overlength, cp, 50, "bogus")
    ok, reason = pt.handle_overlength(cp, n, "error")
    assert ok is cp and reason is None
    rec = pt.transform_record(pt.handle_overlength(cp, 50, "resample")[0])
    assert rec["n_chunks"] == 50 and len(rec["source_chunks"]) == 50 and rec["resampled"]


# ------------------------------------------------------------------------------ v8 Protocol R (retry / mixed)
def test_retry_backs_off_and_reapproaches_with_zero_net_motion():
    a = random_actions(150, seed=3)
    acts, frames, spans = pt.retry_sequence(a, which="first", retry_seconds=1.5)
    (s, e), = spans
    assert 0 <= s < e and e == 51
    assert np.allclose(acts[:, :3].sum(0), a[:, :3].sum(0), atol=1e-6)     # back + forth cancels
    assert len(acts) == len(a) + 2 * (e - s)
    assert (acts[:e, 9] < 0).all() or (acts[s:e, 9] < 0).all()             # retreat with the gripper open
    back = frames[e:e + (e - s)]
    assert back[0] == e and back[-1] == s + 1 and (np.diff(back) == -1).all()
    cp = pt.apply_transform("retry", a, seed=0)
    assert cp.n_chunks > pt.chunk_identity(a).n_chunks and cp.meta["retry_spans"] == [[int(s), int(e)]]


def test_inverse_delta_rotation_and_mixed_composes_frames():
    a = random_actions(150, seed=4)
    inv = pt._inverse_delta(a[7])
    assert np.allclose(tw.rot6d_to_matrix(inv[3:9]) @ tw.rot6d_to_matrix(a[7, 3:9]), np.eye(3), atol=1e-6)
    cp = pt.apply_transform("mixed", a, seed=5)
    cp.validate()
    assert cp.meta["retry_spans"] and cp.n_chunks >= pt.chunk_identity(a).n_chunks
    assert (cp.frames >= 0).all() and (cp.frames < len(a)).all()
    assert_raises(pt.TransformNotApplicable, pt.apply_transform, "retry", np.where(np.arange(10)[:, None] >= 0, a[:10], a[:10]) * np.r_[np.ones(9), 0.0] - np.r_[np.zeros(9), 1.0], seed=0)
