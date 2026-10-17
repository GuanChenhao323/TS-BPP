"""v9 cross-demo matching (ksp9.match), localisation / comparator targets / bias (ksp9.locate), PE, curriculum."""
import numpy as np

from ksp9 import config as C
from ksp9 import events as E
from ksp9 import locate as L
from ksp9 import match as M
from ksp9 import pe as P
from ksp9.tests.synth import CFG, D, basis, gate_logits_for, path


def ev_from(deltas, regs, gates=None):
    deltas = np.asarray(deltas, float)
    K = len(deltas)
    pre = np.zeros((K, deltas.shape[1]))
    m = np.eye(K)
    g = np.ones(K - 1) if gates is None else np.asarray(gates, float)
    return dict(pre=pre, post=deltas, reg=np.asarray(regs, float), m=m, g=g, mass=np.ones(K))


def test_hungarian_matches_and_leaves_detour_unmatched():
    A, B, R = basis(0), basis(1), 3 * basis(2)
    ev_a = ev_from([A, B], [[0.2, 0.2], [0.8, 0.8]])
    ev_b = ev_from([A, R, B], [[0.2, 0.2], [0.5, 0.5], [0.8, 0.8]])
    out = M.inv_loss(ev_a, ev_b, dict(lambda_pos=1.0, mu=1.0, lambda_ord=0.1, inv_normalize='none'))
    assert out['pairs'] == [(0, 0), (1, 2)]
    assert out['unmatched_b'].tolist() == [False, True, False] and not out['unmatched_a'].any()
    assert out['n_inversions'] == 0
    assert abs(float(out["loss"]) - 1.0) < 1e-4          # matched costs 0 + mu * 1 unmatched (weight 1)
    assert M.partner_to_prompt(out['pairs'], 3).tolist() == [0, -1, 1]


def test_unmatched_penalty_weighted_by_soft_gate_mass():
    A, B, R = basis(0), basis(1), 3 * basis(2)
    ev_a = ev_from([A, B], [[0.2, 0.2], [0.8, 0.8]])
    ev_b = ev_from([A, R, B], [[0.2, 0.2], [0.5, 0.5], [0.8, 0.8]])
    ev_b['g'] = np.array([0.3, 1.0])                     # the detour's opening gate is only 30 % open
    out = M.inv_loss(ev_a, ev_b, dict(lambda_pos=1.0, mu=1.0, lambda_ord=0.1, inv_normalize='none'))
    assert abs(float(out["loss"]) - 0.3) < 1e-4
    w = M.event_weights(ev_b)
    assert np.allclose(w, [1.0, 0.3, 1.0])


def test_dummy_cost_caps_bad_matches():
    cost = np.array([[5.0, 0.1], [0.2, 5.0]])
    pairs, ua, ub = M.hungarian(cost, mu=1.0)
    assert pairs == [(0, 1), (1, 0)]
    pairs, ua, ub = M.hungarian(np.array([[5.0]]), mu=1.0)
    assert pairs == [] and ua.all() and ub.all()          # 2 mu < 5: both stay unmatched


def test_ordering_penalty_counts_inversions():
    A, B = basis(0), basis(1)
    ev_a = ev_from([A, B], [[0.2, 0.2], [0.8, 0.8]])
    ev_b = ev_from([B, A], [[0.8, 0.8], [0.2, 0.2]])
    out = M.inv_loss(ev_a, ev_b, dict(lambda_pos=1.0, mu=1.0, lambda_ord=0.1, inv_normalize='none'))
    assert out['pairs'] == [(0, 1), (1, 0)] and out['n_inversions'] == 1
    assert abs(float(out["loss"]) - 0.1) < 1e-4
    assert M.inversions([(0, 0), (1, 2), (2, 1)]) == [(1, 2)]


def test_inv_loss_on_extracted_events_prefers_true_K():
    """Two demos of the same two-event task; the second has a detour. Extracted with the true boundaries, the detour
    event is unmatched (penalised) - closing its gate lowers L_inv."""
    p0, p1, p2 = np.zeros(D), basis(0), basis(0) + basis(1)
    Wa = path([p0, p1, p2], [5, 5])
    det = basis(0) + 0.6 * basis(3)
    Wb = path([p0, p1, det, p1, p2], [5, 3, 3, 5])
    cfg = dict(CFG, tau_s=1e-3)
    ea = E.extract(Wa, gate_logits_for([6], len(Wa)), stochastic=False, cfg=cfg)
    eb = E.extract(Wb, gate_logits_for([6, 12], len(Wb)), stochastic=False, cfg=cfg)
    out = M.inv_loss(ea, eb, dict(lambda_pos=1.0, mu=1.0, lambda_ord=0.1, inv_normalize='none'), Wa, Wb)
    assert out['unmatched_b'].sum() >= 1


def test_first_unmet_posterior_and_localisation():
    s = np.array([[0.99, 0.99, 0.01, 0.01], [0.01, 0.01, 0.01, 0.01], [0.99, 0.99, 0.99, 0.99]])
    pi = L.first_unmet(s)
    assert np.allclose(pi.sum(1), 1.0)
    assert pi.argmax(1).tolist() == [2, 0, 3]             # last event absorbing
    pre = np.zeros((4, 2)); post = np.ones((4, 2))
    out = L.localize(np.array([[0.5, 0.5], [0.0, 0.0], [1.0, 1.0]]), s, pre, post)
    assert out['k_star'].tolist() == [2, 0, 3]
    assert np.allclose(out['rho_t'], [0.5, 0.0, 1.0])
    # stateless: re-localisation after a "perturbation" is immediate (no transition model)
    assert L.first_unmet(np.array([[0.01, 0.99, 0.99, 0.99]])).argmax() == 0


def test_comparator_targets_from_partner_and_self():
    k_rows = np.array([0, 1, 1, 2, 3])
    rho_rows = np.array([0.5, 0.0, 0.7, 0.4, 0.0])
    r2p = np.array([0, -1, 1, 2])                          # partner event 1 = detour (unmatched)
    tgt, mask, kh = L.comparator_targets(k_rows, rho_rows, r2p, K=3)
    assert mask.tolist() == [True, False, False, True, True]
    assert kh.tolist() == [0, -1, -1, 1, 2]
    assert np.allclose(tgt[0], [0.5, 0, 0]) and np.allclose(tgt[3], [1, 0.4, 0]) and np.allclose(tgt[4], [1, 1, 0])
    tgt, mask, kh = L.comparator_targets(np.array([0, 1]), np.array([0.2, 0.9]), None, K=2)
    assert mask.all() and np.allclose(tgt, [[0.2, 0.0], [1.0, 0.9]])
    s = np.clip(tgt, 0.01, 0.99)
    assert float(L.loc_loss(s, tgt, mask)) < float(L.loc_loss(1 - s, tgt, mask))
    met = L.localization_metrics(np.array([[0.9, 0.9, 0.1], [0.1, 0.1, 0.1]]), np.array([1, 1]), np.array([True, True]))
    assert met['overshoot'] == 0.5 and met['undershoot'] == 0.5 and met['acc'] == 0.0


def test_bias_reduces_to_bpp_at_beta_zero_and_distance_definition():
    k_i = np.array([0, 0, 1, 1, 2]); rho_i = np.array([0.1, 0.9, 0.2, 0.8, 0.0])
    d = L.task_distance(k_i, rho_i, np.array([1]), np.array([0.5]), a=1.0, b=0.5, mode='split')   # §2b.5 ablation
    assert np.allclose(d, [[1, 1, 0.15, 0.15, 1]])
    dc = L.task_distance(k_i, rho_i, np.array([1]), np.array([0.5]))                              # §15.9 default
    assert np.allclose(dc, [[1.4, 0.6, 0.3, 0.3, 0.5]])
    assert np.all(L.attention_bias(d, 0.0) == 0.0)
    assert np.allclose(L.attention_bias(d, 2.0), -2 * d)


def test_ema_three_step():
    ema = L.EffectEMA(3)
    a = ema(np.array([1.0])); b = ema(np.array([0.0])); c = ema(np.array([0.0]))
    assert a[0] == 1.0 and b[0] == 0.5 and c[0] == 0.25
    ema.reset()
    assert ema(np.array([0.3]))[0] == 0.3


def test_task_pe_features():
    f = P.task_features(np.array([0.5, 1.0]), np.array([0.0, 1.0]), 8, 8)
    assert f.shape == (2, 32)
    m = np.array([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
    assert np.allclose(P.normalized_event_index(m, 2), [0.5, 1.0, 1.0])


def test_curriculum_schedule_values():
    s0 = C.curriculum(0, 0.5)
    assert s0['w_diff'] == 0.0 and not s0['diffusion'] and s0['vit_frozen'] and s0['beta_frozen']
    on = dict(stage1_event_losses='on')                               # v9.4 Stage 1 (P2 ablation): w_diff ramp
    vals = {p: C.curriculum(1, p, on) for p in (0.0, 0.05, 0.1, 0.2, 0.5, 1.0)}
    assert abs(vals[0.0]['w_diff'] - 0.1) < 1e-12 and abs(vals[0.1]['w_diff'] - 0.55) < 1e-12
    assert vals[0.2]['w_diff'] == 1.0 and vals[1.0]['w_diff'] == 1.0
    assert vals[0.05]['beta_frozen'] and not vals[0.1]['beta_frozen'] and not vals[0.5]['beta_frozen']
    assert not vals[0.0]['vit_frozen'] and vals[0.0]['diffusion']
    v95 = {p: C.curriculum(1, p) for p in (0.0, 0.05, 0.5)}           # §15.15: L_diff alone, w_diff 1 from the start
    assert all(v['w_diff'] == 1.0 for v in v95.values()) and v95[0.05]['beta_frozen'] and not v95[0.5]['beta_frozen']


def test_switches_and_bpp_degenerate_config():
    cfg = C.resolve(dict(C.BPP_SWITCHES))
    assert C.is_bpp_degenerate(cfg) and not C.events_enabled(cfg)
    assert C.events_enabled(C.resolve({})) and not C.is_bpp_degenerate(C.resolve({}))
    try:
        C.resolve(dict(bias='maybe'))
        raise AssertionError('invalid switch accepted')
    except ValueError:
        pass
    assert abs(np.log1p(np.exp(C.softplus_inverse(0.05))) - 0.05) < 1e-9
