"""KSP v5 pure-numpy tests: label-free alignment, inference filter, matched-K heuristics."""

import numpy as np
import pytest

from ksp.data import belief_align as ba
from ksp.data import timewarp as tw
from ksp.heuristics import arclength_keep, changepoint_keep, changepoint_scores, heuristic_keep
from ksp.model.key_belief import KeyBeliefFilter, belief_bias, transition_matrix


def pick_place(T=200, seed=0, speed=1.0):
    """approach (open) -> grasp (close) -> transport (closed) -> release (open)."""
    rng = np.random.default_rng(seed)
    a = np.zeros((T, 10))
    a[:, :3] = rng.normal(0, 0.002, (T, 3)) + np.array([0.01, 0.0, 0.0]) * speed
    a[:, 3:9] = tw.matrix_to_rot6d(np.repeat(np.eye(3)[None], T, 0))
    g = -np.ones(T)
    g[int(0.4 * T):int(0.8 * T)] = 1.0
    a[:, 9] = g
    return a


# ------------------------------------------------------------------ alignment
def test_anchors_and_arc():
    a = pick_place(200)
    an = ba.anchors(a)
    assert an.tolist() == [80, 160]
    s = ba.cum_arc(a)
    assert len(s) == 201 and s[0] == 0 and np.all(np.diff(s) >= 0)


def test_anchor_sign_fill_ignores_small_commands():
    a = pick_place(100)
    a[50:53, 9] = 0.0           # near-zero commands inherit the previous sign
    assert ba.anchors(a).tolist() == [40, 80]


def test_identity_alignment_returns_current_chunk():
    a = pick_place(200)
    n = 10
    for t in range(0, 200, 7):
        c, rule = ba.align_chunk(a, t, a, n, chunk=20)
        assert rule == 'segment'
        assert c == t // 20, (t, c)


def test_speed_warp_alignment_same_source_frame():
    a = pick_place(200, seed=1)
    warped, frames = tw.warp_actions(a, tw.global_speed_spec(len(a), 2.0))
    n_w = int(np.ceil(len(warped) / 20))
    for t in range(5, 200, 13):
        t_star, rule = ba.align_step(a, t, warped)
        assert rule == 'segment'
        assert abs(int(frames[t_star]) - t) <= 20, (t, t_star, frames[t_star])
        c, _ = ba.align_chunk(a, t, warped, n_w)
        assert 0 <= c < n_w


def test_anchor_mismatch_uses_global_rule():
    q = pick_place(200)
    p = pick_place(200, seed=3)
    p[:, 9] = -1.0                    # prompt without gripper events
    t_star, rule = ba.align_step(q, 100, p)
    assert rule == 'global'
    s = ba.cum_arc(q)
    sp = ba.cum_arc(p)
    assert abs(sp[t_star] / sp[-1] - s[100] / s[-1]) < 0.02


def test_history_fraction_is_ahead_after_regression():
    """EC: drop during transport, re-grasp. History arc fraction maps ahead of the clean
    alignment of the post-failure state (which corresponds to 'before grasp')."""
    prompt = pick_place(200)
    ec = np.concatenate([pick_place(200)[:120], pick_place(200)[30:200]])   # back to approach after step 120
    ec[120:200, 9] = np.where(np.arange(120, 200) < 150, -1.0, 1.0)
    start = 121
    frac = ba.history_arc_fraction(ec, start, len(ec))
    t_hist, rule = ba.align_step(ec[start:], 0, prompt, hist_frac=float(frac[0]))
    assert rule == 'history'
    t_state = 30                       # state right after the failure ~ approach phase of the prompt
    assert t_hist > t_state + 40


def test_corruption_mix():
    rng = np.random.default_rng(0)
    draws = [ba.sample_corruption(rng) for _ in range(20000)]
    modes = np.bincount([m for m, _ in draws], minlength=4) / len(draws)
    np.testing.assert_allclose(modes, ba.DEFAULT_MIX, atol=0.015)
    assert all((d == 0) == (m in (0, 1)) for m, d in draws)
    assert set(d for m, d in draws if m >= 2) == {1, 2}
    only_clean = [ba.sample_corruption(rng, (1, 0, 0, 0)) for _ in range(100)]
    assert all(m == 0 and d == 0 for m, d in only_clean)


# ------------------------------------------------------------------ filter
def test_transition_rows_and_eps_zero_monotone():
    A = transition_matrix(6, 0.6, 0.3, 0.05, 0.0)
    np.testing.assert_allclose(A.sum(1), 1.0)
    assert np.allclose(np.tril(A, -1), 0.0)
    A2 = transition_matrix(6, 0.6, 0.3, 0.05, 0.05)
    assert A2[3, :3].sum() > 0


def test_kappa_zero_is_pure_prediction():
    f = KeyBeliefFilter(5, dict(kappa=0.0))
    f.reset(1)
    rng = np.random.default_rng(0)
    for t in range(1, 6):
        f.step(rng.random((1, 5)))
        expected = np.linalg.matrix_power(f.A.T, t) @ np.eye(5)[0]
        np.testing.assert_allclose(f.b[0], expected, atol=1e-9)


def test_uniform_likelihood_equals_prediction():
    f = KeyBeliefFilter(4)
    f.reset(1)
    f.step(np.array([[0.1, 0.6, 0.2, 0.1]]))
    prev = f.b.copy()
    f.step(np.full((1, 4), 0.25))
    np.testing.assert_allclose(f.b, prev @ f.A, atol=1e-12)


def test_regression_allowed_only_with_eps():
    for eps, moves_back in ((0.05, True), (0.0, False)):
        f = KeyBeliefFilter(5, dict(eps=eps))
        f.reset(1)
        f.b = np.eye(5)[[2]]
        q = np.full((1, 5), 1e-3)
        q[0, 0] = 1.0
        f.step(q)
        assert (f.b[0, 0] > 0.5) == moves_back, (eps, f.b)


def test_belief_bias_clip_and_peak():
    lb = belief_bias(np.array([[0.7, 0.2, 1e-9]]))
    assert lb[0, 0] == 0.0 and -3.0 <= lb.min() and lb[0, 2] == -3.0


def test_filter_tracks_progress_with_noisy_readout():
    K = 6
    f = KeyBeliefFilter(K)
    f.reset(1)
    rng = np.random.default_rng(1)
    true = 0
    hits = 0
    for t in range(60):
        if t and t % 10 == 0:
            true = min(true + 1, K - 1)
        q = rng.random(K) * 0.3
        q[true] += 1.0
        b = f.step(q[None])[0]
        hits += int(np.argmax(b) == true)
    assert hits >= 50


# ------------------------------------------------------------------ heuristics
def chunked(a, chunk=20):
    n = len(a) // chunk
    return a[: n * chunk].reshape(n, chunk, -1)


@pytest.mark.parametrize('k', [1, 2, 3, 5, 10])
def test_heuristics_exact_k_sorted(k):
    c = chunked(pick_place(200))
    for method in ('arclength', 'changepoint'):
        idx = heuristic_keep(method, c, k)
        assert len(idx) == k and np.all(np.diff(idx) > 0) and idx.min() >= 0 and idx.max() < 10
        if k >= 2:
            assert idx[0] == 0 and idx[-1] == 9


def test_arclength_follows_motion_not_time():
    a = pick_place(400)
    a[:200, :3] *= 0.1                 # slow first half
    idx = arclength_keep(chunked(a), 6)
    assert (idx >= 10).sum() >= 4


def test_changepoint_finds_gripper_and_pause():
    a = pick_place(200)
    a[100:140, :3] = 0.0               # pause
    s = changepoint_scores(chunked(a))
    finite = np.where(np.isfinite(s), s, -1)
    top = set(np.argsort(-finite)[:4].tolist())
    assert {4, 8} & top                # gripper boundaries at steps 80 / 160 -> chunks 4 / 8
    assert {5, 7} & top                # pause onset (chunk 5) / offset (chunk 7)
    idx = changepoint_keep(chunked(a), 4)
    assert len(idx) == 4
