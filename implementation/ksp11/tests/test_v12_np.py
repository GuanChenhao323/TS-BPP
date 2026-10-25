"""v12 (brief M6) numpy twins (CPU, no torch): the soft slot selection (Part B) and its tau -> 0 limit, the gate target /
loss on a toy prompt, the servo features phi (Part D) and the epsilon-coefficient identity (the implied x0 moves by exactly
W phi), the trace / train-log plumbing of the new keys. The torch modules are checked against these twins in
tests/test_ksp11_server.py (server)."""

import numpy as np
import pytest

from ksp11 import keyframes as KF
from ksp11 import trace as TR

G, R_, TS, TE, RND, FIRST = (KF.type_index(k) for k in ('grasp', 'release', 'transit_start', 'transit_end', 'random',
                                                        'first'))


def toy(seed=0, B=3, D=4):
    rng = np.random.default_rng(seed)
    kinds = np.array([G, TS, TE, G, RND, TE, RND, FIRST])                 # two grasps, two transit_ends, no release
    C = len(kinds)
    kappa = rng.uniform(0.05, 0.9, size=(B, C))
    g = rng.uniform(0.05, 0.95, size=C)
    r = rng.normal(size=(B, C, D))
    return kinds, kappa, g, r


def test_soft_selection_tends_to_the_v11_argmax_and_scales_by_g():
    kinds, kappa, g, r = toy()
    s11, v11, c11 = KF.select_explicit_np(kinds, kappa, g, r)
    s, v, c, W = KF.select_explicit_soft_np(kinds, kappa, g, r, tau=1e-4)
    assert np.array_equal(v, v11) and np.array_equal(c, c11)              # chosen / valid: the v11 rule
    B = kappa.shape[0]
    for j in range(4):
        if c11[0, j] < 0:                                                 # release absent: zero slot, zero weights
            assert not v[:, j].any() and np.all(s[:, j] == 0) and np.all(W[:, j] == 0)
            continue
        gb = g[c11[:, j]][:, None]
        assert np.allclose(s[:, j], gb * s11[:, j], atol=1e-6)            # tau -> 0: g_best r_best
        assert np.allclose(W[:, j], KF.selection_weights_np(c11, len(kinds))[:, j], atol=1e-6)
    assert np.allclose(s[:, -1], s11[:, -1])                              # the random summary slot unchanged
    assert np.allclose(W.sum(-1)[:, [0, 2, 3]], 1.0) and np.all(W.sum(-1)[:, 1] == 0)
    # weights live on the kind's own candidates only
    for j, name in enumerate(KF.EXPLICIT_KINDS):
        other = kinds != KF.type_index(name)
        assert np.all(W[:, j][:, other] == 0)
    # large tau: uniform over the kind's candidates
    _, _, _, Wu = KF.select_explicit_soft_np(kinds, kappa, g, r, tau=1e6)
    assert np.allclose(Wu[:, 0, [0, 3]], 0.5, atol=1e-5) and np.allclose(Wu[:, 3, [2, 5]], 0.5, atol=1e-5)
    assert np.allclose(Wu[:, 2, 1], 1.0)
    assert Wu.shape == (B, 4, len(kinds))


def test_soft_selection_at_tau_0_1_is_peaked_and_differentiable_in_g():
    kinds = np.array([G, G])
    kappa = np.array([[0.8, 0.2]])
    r = np.array([[[1.0], [3.0]]])
    # kappa g in [0, 1], tau 0.1: a 0.6 score gap -> weight ratio e^6
    _, _, _, W = KF.select_explicit_soft_np(kinds, kappa, np.array([1.0, 1.0]), r, tau=0.1)
    assert np.isclose(W[0, 0, 0] / W[0, 0, 1], np.exp(6.0))
    # finite difference in g: the slot moves with g (g is on R's graph; the v11 slot does not move)
    def slot(g0):
        return KF.select_explicit_soft_np(kinds, kappa, np.array([g0, 0.5]), r, tau=0.1)[0][0, 0, 0]
    assert abs(slot(0.6) - slot(0.5)) > 1e-3
    s11a = KF.select_explicit_np(kinds, kappa, np.array([0.6, 0.5]), r)[0]
    s11b = KF.select_explicit_np(kinds, kappa, np.array([0.5, 0.5]), r)[0]
    assert np.array_equal(s11a, s11b)


def test_gate_target_on_a_toy_prompt():
    """Candidates at world coordinates 2, 5, 9 (+ a random control at 4.8: not an explicit kind, outside the loss);
    p_t 4.6 -> only the candidate at 5 is active (radius 0.5); a second row at 8.7 -> only 9."""
    kinds = np.array([G, TS, R_, RND])
    p_c = np.array([2.0, 5.0, 9.0, 4.8])
    y, ex = KF.gate_targets_np(kinds, p_c, [4.6, 8.7])
    assert ex.tolist() == [True, True, True, False]
    assert y[0, :3].tolist() == [0.0, 1.0, 0.0] and y[1, :3].tolist() == [0.0, 0.0, 1.0]
    assert KF.gate_targets_np(kinds, p_c, [4.5])[0][0, :3].tolist() == [0.0, 1.0, 0.0]       # |5 - 4.5| = 0.5: inclusive
    assert KF.gate_targets_np(kinds, p_c, [4.0])[0][0, :3].tolist() == [0.0, 0.0, 0.0]       # radius 0.5: 5 is not active at 4.0
    assert KF.gate_targets_np(kinds, p_c, [4.0], radius=1.0)[0][0, :3].tolist() == [0.0, 1.0, 0.0]
    g = np.array([0.1, 0.7, 0.2, 0.9])
    l, act, ina = KF.gate_loss_np(g, kinds, p_c, [4.6, 8.7])
    yy = y[:, :3]
    gg = np.broadcast_to(g[:3], yy.shape)
    want = -(yy * np.log(gg) + (1 - yy) * np.log(1 - gg)).mean()
    assert np.isclose(l, want)
    assert np.isclose(act, (0.7 + 0.2) / 2) and np.isclose(ina, (0.1 + 0.2 + 0.1 + 0.7) / 4)
    assert KF.gate_loss_np(g[3:], kinds[3:], p_c[3:], [4.6]) == (0.0, None, None)          # no explicit candidate


def test_servo_features_by_hand():
    B = 2
    sel = np.zeros((B, 4, 3))
    sel[:, 0, 0] = 1.0                                                     # grasp -> candidate 0
    sel[:, 2, 1], sel[:, 2, 2] = 0.25, 0.75                                # transit_start: soft over 1, 2
    kappa = np.array([[0.4, 0.2, 0.6], [0.1, 0.3, 0.5]])
    m = np.array([[[0.5, 0.5], [0.0, 0.0], [1.0, 0.4]], [[0.2, 0.9], [0.4, 0.4], [0.8, 0.0]]])
    e = np.array([[0.25, 0.5], [np.nan, 0.1]])
    phi = KF.servo_features_np(sel, kappa, m, e, None, p_t=[2.3, 1.0])
    assert phi.shape == (B, KF.SERVO_PHI_DIM) == (2, 22)
    blk = phi[:, :20].reshape(B, 4, 5)
    assert np.allclose(blk[0, 0], [0.25, 0.0, 0.25, 0.4, 1.0])
    mk = 0.25 * m[0, 1] + 0.75 * m[0, 2]
    d = mk - e[0]
    assert np.allclose(blk[0, 2], [d[0], d[1], np.linalg.norm(d), 0.25 * 0.2 + 0.75 * 0.6, 1.0])
    assert np.all(blk[0, [1, 3]] == 0)                                     # release / transit_end absent
    assert np.all(blk[1] == 0)                                             # row 1: e invalid (NaN) -> every kind 0
    assert np.allclose(phi[:, 20], [0.3, 0.0]) and phi[:, 21].tolist() == [1.0, 0.0]
    z = KF.servo_features_np(sel, kappa, m)                                # no end effector at all
    assert np.all(z[:, :20] == 0) and np.all(z[:, 20:] == 0)
    v = KF.servo_features_np(sel, kappa, m, np.array([[0.25, 0.5], [0.3, 0.1]]), [True, False], p_t=None)
    assert v[0, 4] == 1.0 and np.all(v[1] == 0)
    empty = KF.servo_features_np(np.zeros((B, 4, 0)), np.zeros((B, 0)), np.zeros((B, 0, 2)), e, None, [0.5, 0.5])
    assert np.all(empty[:, :20] == 0) and empty[:, 21].tolist() == [1.0, 0.0] and np.allclose(empty[:, 20], 0.5)


@pytest.mark.parametrize('schedule', ['linear', 'squaredcos'])
def test_epsilon_coefficient_shifts_the_implied_x0_by_exactly_the_servo_term(schedule):
    T = 100
    if schedule == 'linear':
        betas = np.linspace(1e-4, 0.02, T)
    else:                                                                  # diffusers squaredcos_cap_v2
        f = lambda t: np.cos((t + 0.008) / 1.008 * np.pi / 2) ** 2          # noqa: E731
        betas = np.minimum(1 - f(np.arange(1, T + 1) / T) / f(np.arange(T) / T), 0.999)
    abar = np.cumprod(1.0 - betas)
    rng = np.random.default_rng(3)
    t = np.array([0, 1, 37, 98, 99])
    x_t = rng.normal(size=(5, 16, 7))
    eps = rng.normal(size=(5, 16, 7))
    s = rng.normal(size=(5, 7)) * 0.1
    coef = KF.servo_coef_np(abar, t)
    a = abar[t][:, None, None]

    def x0(e):
        return (x_t - np.sqrt(1 - a) * e) / np.sqrt(a)
    shifted = eps - coef[:, None, None] * s[:, None, :]
    assert np.allclose(x0(shifted) - x0(eps), np.broadcast_to(s[:, None, :], x_t.shape), atol=1e-9)
    assert np.all(np.isfinite(coef)) and coef[0] > coef[-1] >= 0


def test_trace_and_train_log_carry_the_v12_keys():
    rows = []
    for c in range(3):
        rows.append(dict(ksp11_gates=np.ones(2), ksp11_kind=np.array([G]), ksp11_chunk=np.array([0]),
                         ksp11_g=np.array([0.2]), ksp11_budget=False, ksp11_n_transit=1,
                         ksp11_servo_shift=np.full((2, 7), 0.1 * (c + 1)), ksp11_servo_phi=np.zeros((2, 22))))
    arr = TR.summarize_trace11([0, 1, 2], rows, 1)
    assert arr['servo_shift'].shape == (3, 7) and arr['servo_phi'].shape == (3, 22)
    summ = TR.trace_summary11(arr)
    assert np.isclose(summ['servo_shift_rms'], np.sqrt(np.mean([0.01, 0.04, 0.09])), atol=1e-6)
    assert len(summ['servo_shift_mean']) == 7
    assert 'servo_shift_rms' not in TR.trace_summary11(TR.summarize_trace11([0], [dict(rows[0], ksp11_servo_shift=None)],
                                                                            0))
    cols = TR.train_log_rows([dict(l_gate=0.5, g_active_mean=0.3, servo_W_norm=0.0, loss=1.0, ksp11_a_1=0.0),
                              dict(l_gate=0.4, g_active_mean=None, servo_shift_rms=1e-3)])
    assert cols['l_gate'] == [0.5, 0.4] and cols['g_active_mean'] == [0.3] and 'loss' not in cols
    assert cols['servo_W_norm'] == [0.0] and cols['servo_shift_rms'] == [1e-3]
