"""v9 event extractor (ksp9.events) on synthetic world-vector paths: gate forcing, membership, rho, L_rec, L_gate."""
import numpy as np

from ksp9 import events as E
from ksp9.tests.synth import CFG, D, basis, gate_logits_for, path, two_event_demo


def test_gate_forcing_K_at_least_two_even_when_all_gates_closed():
    rng = np.random.default_rng(0)
    for N in (2, 3, 7, 30):
        la = np.full(N - 1, -20.0)
        for stochastic in (True, False):
            ev = E.extract(np.random.default_rng(1).normal(size=(N, D)), la, stochastic=stochastic, cfg=CFG, rng=rng)
            assert ev['K_hard'] >= 2
            assert float(ev['K_soft']) >= 2.0 - 1e-9
            assert ev['g'][-1] == 1.0                      # the last pair gate is forced open
            assert ev['k'][0] == 0 and ev['k'][-1] == ev['K_hard'] - 1
    # every gate open: K = N (upper bound)
    ev = E.extract(np.zeros((6, D)), np.full(5, 20.0), stochastic=False, cfg=CFG)
    assert ev['K_hard'] == 6


def test_soft_count_and_hard_event_index():
    g = np.array([0.0, 1.0, 0.0, 0.0, 1.0])
    c = E.soft_count(g)
    assert c.tolist() == [0, 0, 1, 1, 1, 2]
    W = np.random.default_rng(0).normal(size=(6, D))
    ev = E.extract(W, gate_logits_for([2], 6), stochastic=False, cfg=CFG)
    assert ev['k'].tolist() == [0, 0, 1, 1, 1, 2]       # boundary at chunk 2 + forced terminal event
    assert E.boundaries(ev).tolist() == [2]             # forced terminal boundary excluded


def test_membership_sums_to_one_soft_and_hard():
    rng = np.random.default_rng(3)
    for _ in range(20):
        N = int(rng.integers(3, 25))
        la = rng.normal(0, 3, N - 1)
        for stochastic in (True, False):
            ev = E.extract(rng.normal(size=(N, D)), la, stochastic=stochastic, cfg=CFG, rng=rng)
            assert np.allclose(ev['m'].sum(1), 1.0)
            assert (ev['m'] >= 0).all()
    m, _ = E.membership(np.array([0.0, 0.0, 1.0, 2.0]), 3, hard=True)
    assert np.allclose(m, np.eye(3)[[0, 0, 1, 2]])


def test_rho_in_unit_interval_and_monotone_on_straight_path():
    W = path([np.zeros(D), basis(0)], [12])            # one straight event (13 chunks) + forced terminal event
    ev = E.extract(W, np.full(len(W) - 1, -20.0), stochastic=False, cfg=CFG)
    rho = ev['rho']
    assert (rho >= 0).all() and (rho <= 1).all()
    main = rho[ev['k'] == 0]
    assert (np.diff(main) >= -1e-9).all()               # non-decreasing along the path
    assert main[-1] > 0.9 and main[0] < 0.1


def test_rho_constant_on_pause_and_reverts_on_retry():
    # pause: repeated world vector -> same rho
    W = path([np.zeros(D), basis(0)], [10])
    Wp = np.concatenate([W[:5], np.repeat(W[5:6], 4, 0), W[5:]], 0)
    ev = E.extract(Wp, np.full(len(Wp) - 1, -20.0), stochastic=False, cfg=CFG)
    assert np.allclose(ev['rho'][5:9], ev['rho'][5])
    # retry: the world goes back (object released / pushed back) -> rho goes back
    seq = [np.zeros(D), 0.6 * basis(0), 0.2 * basis(0), basis(0)]
    Wr = path(seq, [6, 4, 8])
    ev = E.extract(Wr, np.full(len(Wr) - 1, -20.0), stochastic=False, cfg=CFG)
    rho = ev['rho']
    peak, trough = 6, 10
    assert rho[trough] < rho[peak] - 0.2
    assert rho[-2] > rho[peak]


def test_rec_loss_increases_when_two_events_are_forced_into_one_segment():
    W = two_event_demo(5, 5)                             # corner at chunk 5
    N = len(W)
    for normalize in ('variance', 'none'):
        def L(bounds):
            ev = E.extract(W, gate_logits_for(bounds, N), stochastic=False, hard=False, cfg=CFG)
            return E.recon_loss(W, ev['m'], ev['rho_ik'], ev['pre'], ev['post'], normalize)
        two, one = L([6]), L([])
        assert one > 3 * two, (one, two)


def test_rec_loss_zero_for_exact_hard_segments():
    W = two_event_demo(5, 5)
    ev = E.extract(W, gate_logits_for([6], len(W)), stochastic=False, cfg=dict(CFG, tau_s=1e-3))
    assert E.recon_loss(W, ev['m'], ev['rho_ik'], ev['pre'], ev['post'], 'none') < 1e-10


def test_gate_loss_counts_only_learned_gates():
    la = np.full(9, 3.0)
    ev = E.extract(np.zeros((10, D)), la, stochastic=False, cfg=CFG)
    expect = 0.01 * float(E.expected_l0_any(la[:8], CFG['gate_beta'], CFG['gate_gamma'], CFG['gate_zeta']).sum())
    assert abs(float(ev['l_gate']) - expect) < 1e-12
    assert len(ev['free_logits']) == 8


def test_gate_features_have_no_time_input_and_shift_invariant():
    rng = np.random.default_rng(0)
    W = rng.normal(size=(8, D))
    Wp = rng.normal(size=(8, 4, 3))
    f = E.gate_features(W, Wp, topk=3)
    assert f.shape == (7, 3 * D + 1 + 3)
    # prepending chunks does not change the features of a pair (no absolute index enters)
    W2 = np.concatenate([rng.normal(size=(3, D)), W]); Wp2 = np.concatenate([rng.normal(size=(3, 4, 3)), Wp])
    assert np.allclose(E.gate_features(W2, Wp2, topk=3)[3:], f)


def test_reg_centroid_locates_the_changed_patch():
    N, P, dp = 4, 16, 3
    Wp = np.zeros((N, P, dp))
    Wp[2:, 5] = 1.0                                       # patch 5 = row 1, col 1 changes in event 0
    W = Wp.mean(1)
    ev = E.extract(W, np.full(N - 1, -20.0), stochastic=False, cfg=dict(CFG, tau_s=1e-3), Wp=Wp)
    xy = E.patch_coords(4)[5]
    assert np.allclose(ev['reg'][0], xy, atol=1e-3)


def test_hard_concrete_np_matches_reference_formula():
    la = np.linspace(-3, 3, 7)
    det = E.hard_concrete_np(la, 2 / 3, -0.1, 1.1, False)
    s = 1 / (1 + np.exp(-la))
    assert np.allclose(det, np.clip(s * 1.2 - 0.1, 0, 1))
    z = E.hard_concrete_np(np.full(10000, 0.0), 2 / 3, -0.1, 1.1, True, np.random.default_rng(0))
    assert ((z == 0) | (z == 1)).mean() > 0.1 and (z >= 0).all() and (z <= 1).all()


def test_descriptor_rank_mode_keeps_pre_post_inside_the_event():
    """Evidence for the FABLE-REVIEW descriptor_mode: with sigma_m = 0.5 the literal softmax_i(log m -/+ i/tau_s)
    puts almost all of pre_1 on the START of event 0 once events are ~20 chunks long; rank mode stays inside."""
    W = two_event_demo(20, 20)
    def leak(mode):
        ev = E.extract(W, gate_logits_for([21], len(W)), stochastic=False, hard=False, cfg=dict(CFG, descriptor_mode=mode))
        return float(ev['U'][1][ev['k'] != 1].sum()), float(ev['V'][0][ev['k'] != 0].sum())
    assert max(leak('rank')) < 0.01
    assert min(leak('spec')) > 0.9
