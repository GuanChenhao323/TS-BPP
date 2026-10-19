"""v11.1 explicit correspondence, numpy twins (ksp11.keyframes; the torch module ksp11.matcher.Correspondence is checked
against them in the server tests): candidate order, omega, the dual softmax readout q / kappa / m / H / heat, the
auxiliary loss, the candidates' object indices for the labels."""
import math

import numpy as np
import pytest

from ksp11 import keyframes as KF
from ksp11.tests.test_keyframes import EVENTS, chain_layout


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def test_corr_order_is_the_explicit_kinds_and_the_random_controls_in_time_order():
    phase, kk, rho = chain_layout()
    c = KF.candidates(20, 20, phase, kk, rho, EVENTS, None, np.random.default_rng(0), 2)
    order = KF.corr_order(c)
    assert KF.CORR_KINDS == ('grasp', 'release', 'transit_start', 'transit_end', 'random')
    assert [c[j]['kind'] for j in order].count('random') == 2 and len(order) == 10       # 12 - first - last
    assert all(c[j]['kind'] not in ('first', 'last') for j in order) and list(order) == sorted(order)
    assert KF.corr_order(c, ('grasp',)).tolist() == [j for j, x in enumerate(c) if x['kind'] == 'grasp']
    assert KF.corr_order([]).shape == (0,)


def test_omega_soft_hard_uniform():
    Fh = np.zeros((3, 49))
    Fh[0, 5] = 1.0
    Fh[1] = 1.0                                                  # a uniform footprint: F^ = 1 everywhere
    Fh[2, [1, 2]] = [0.3, 0.2]
    s = KF.omega_np(Fh, 49, 8.0)
    assert np.allclose(s.sum(1), 1.0) and np.isclose(s[0, 5] / s[0, 6], math.exp(8.0)) and np.allclose(s[1], 1 / 49)
    assert np.allclose(KF.omega_np(Fh, 49, 0.0), 1 / 49)
    h = KF.omega_np(Fh, 49, 8.0, 'hard', 0.25)
    assert h[0, 5] == 1.0 and np.allclose(h[1], 1 / 49) and h[2, 1] == 1.0 and h[2].sum() == 1.0
    assert np.allclose(KF.omega_np(np.zeros((2, 49)), 49, 8.0, 'hard', 0.25), 1 / 49)       # empty mask -> uniform
    assert KF.omega_np(None, 49, 8.0, C=4).shape == (4, 49) and np.allclose(KF.omega_np(None, 49, 8.0, C=4), 1 / 49)
    with pytest.raises(ValueError):
        KF.omega_np(Fh, 49, 8.0, 'mask')


def test_dual_softmax_exact_match_lands_on_u_star_with_kappa_one():
    g = np.random.default_rng(0)
    B, C, N, d = 2, 3, 196, 64
    Xc = g.normal(size=(B, N, d))
    Xk = g.normal(size=(C, N, d))
    u_star, v_star = 5 * 14 + 11, 9 * 14 + 2                     # different positions: no positional shortcut
    Xk[1, v_star] = Xc[0, u_star]                                # key patch v* of candidate 1 = current patch u* of row 0
    om = KF.omega_np(None, N, 0.0, C=C)
    om[1] = 0.0
    om[1, v_star] = 1.0                                          # omega one-hot at v*
    q = KF.dual_softmax_q_np(Xc, Xk, om, 0.01)
    st = KF.corr_stats_np(q)
    assert q.shape == (B, C, N) and int(q[0, 1].argmax()) == u_star and st['kappa'][0, 1] > 0.99
    assert np.allclose(st['m_hard'][0, 1], KF.patch_centres(14)[u_star]) and st['H'][0, 1] < 0.02
    assert np.allclose(st['m_soft'][0, 1], KF.patch_centres(14)[u_star], atol=1e-3)
    # at the default tau 0.05 the exact match keeps kappa ~1 while row 1 (no match) falls; at tau 0.01 a random row can
    # reach kappa ~0.95 through a chance mutual nearest neighbour (the D3 effect), so the separation is checked at 0.05
    s5 = KF.corr_stats_np(KF.dual_softmax_q_np(Xc, Xk, om, 0.05))
    assert s5['kappa'][0, 1] > 0.99 and s5['kappa'][1, 1] < 0.5
    # bounds on random inputs (P <= the row softmax, omega sums to 1): kappa in [0, 1], H in [0, 1], heat sums to 1
    q2 = KF.dual_softmax_q_np(Xc, Xk, KF.omega_np(g.random((C, N)), N, 8.0), 0.05)
    s2 = KF.corr_stats_np(q2)
    assert (s2['kappa'] >= 0).all() and (s2['kappa'] <= 1 + 1e-9).all()
    assert (s2['H'] >= 0).all() and (s2['H'] <= 1 + 1e-9).all() and np.allclose(s2['heat'].sum(-1), 1.0)
    assert np.allclose(KF.dual_softmax_q_np(Xc * 3.0, Xk * 0.5, om, 0.01), q)      # L2-normalised inside


def test_corr_stats_known_maps():
    N = 28 * 28
    q = np.zeros((1, 2, N))
    q[0, 0, 3 * 28 + 7] = 0.4                                     # all the mass on one patch
    q[0, 1] = 0.3 / N                                             # uniform
    st = KF.corr_stats_np(q)
    x = KF.patch_centres(28)
    assert np.allclose(st['kappa'], [[0.4, 0.3]]) and np.allclose(st['p'].sum(-1), 1.0)
    assert np.allclose(st['m_soft'][0, 0], x[3 * 28 + 7]) and np.allclose(st['m_hard'][0, 0], x[3 * 28 + 7])
    assert np.isclose(st['H'][0, 0], 0.0) and np.isclose(st['H'][0, 1], 1.0)
    assert np.allclose(st['m_soft'][0, 1], [0.5, 0.5]) and np.allclose(st['heat'][0, 1], 1 / 49)
    heat = st['heat'][0, 0].reshape(7, 7)                         # 28 -> 7: 4 x 4 blocks; patch (3, 7) -> cell (0, 1)
    assert heat[0, 1] == 1.0 and heat.sum() == 1.0
    with pytest.raises(ValueError):
        KF.corr_stats_np(np.ones((1, 1, 100)))                    # 10 x 10 is not divisible into 7 x 7


def test_aux_loss_np():
    q = np.zeros((2, 2, 49))
    q[0, 0, 4], q[0, 0, 9] = 0.2, 0.2                             # p_4 = 0.5
    q[1, 1, 0] = 0.1                                              # p_0 = 1
    q[0, 1] = q[1, 0] = 1 / 49
    t = np.array([[4, -1], [-1, 0]])
    want = (-math.log(0.5 + 1e-6) - math.log(1.0 + 1e-6)) / 2
    assert np.isclose(KF.aux_loss_np(q, t), want)
    assert KF.aux_loss_np(q, np.full((2, 2), -1)) == 0.0


def test_transit_object_and_candidate_objects():
    phase, kk, rho = chain_layout()                               # runs 4..7 and 12..15 (n = 20)
    n = 20
    P = np.zeros((n, 3, 3))
    P[:, 0] = [0.1, 0.0, 0.8]
    P[:, 1] = [0.3, 0.2, 0.8]
    P[:, 2] = [0.5, -0.2, 0.8]
    P[5:, 1, 0] += 0.12                                           # object 1 carried during run 0 (frames 4 -> 8)
    P[13:, 2, 1] += 0.09                                          # object 2 carried during run 1 (frames 12 -> 16)
    EE = np.tile([0.5, -0.18, 0.9], (n, 1))
    assert KF.transit_object(P, EE, 4, 7, n) == 1 and KF.transit_object(P, EE, 12, 15, n) == 2
    still = np.repeat(P[:1], n, 0)                                # nothing moves -> the object nearest the EE
    assert KF.transit_object(still, EE, 4, 7, n) == 2 and KF.transit_object(still, None, 4, 7, n) == -1
    nan = P.copy()
    nan[:, 1] = np.nan                                            # NaN positions are ignored
    assert KF.transit_object(nan, EE, 4, 7, n) in (0, 2)
    assert KF.transit_object(P, EE, 4, 7, n, n_obj=1) == 0       # only object 0 exists -> it (nearest / largest)
    with pytest.raises(ValueError):
        KF.transit_object(P[:5], EE, 4, 7, n)
    c = KF.candidates(n, 20, phase, kk, rho, EVENTS, None, np.random.default_rng(0), 2)
    sel = KF.corr_order(c)
    obj = KF.candidate_objects(c, sel, phase, event_obj=np.array([1, 1, 2, -1]), obj_pos=P, ee_pos=EE)
    by = [(c[j]['kind'], c[j]['chunk'], int(o)) for j, o in zip(sel, obj)]
    want = {('grasp', 3): 1, ('release', 8): 1, ('grasp', 11): 2, ('release', 16): -1, ('transit_start', 4): 1,
            ('transit_end', 8): 1, ('transit_start', 12): 2, ('transit_end', 16): 2}
    for kind, chunk, o in by:
        assert o == (-1 if kind == 'random' else want[(kind, chunk)]), (kind, chunk, o)
    no_pos = KF.candidate_objects(c, sel, phase, event_obj=np.array([1, 1, 2, -1]))
    assert all(o == -1 for (k, _, _), o in zip(by, no_pos) if k.startswith('transit'))
    assert (KF.candidate_objects(c, sel, phase, event_obj=np.array([1, 1, 2, -1]), obj_pos=P, ee_pos=EE,
                                 n_obj=2) <= 1).all()
    assert (KF.candidate_objects(c, sel, phase) == -1).all()
