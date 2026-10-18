"""v9.2 plateau extractor (ksp9.plateau), geometric localiser (ksp9.locate), L_static labels (ksp9.augment)."""
import itertools

import numpy as np
import pytest

from ksp9 import augment as A
from ksp9 import locate as L
from ksp9 import match as M
from ksp9 import plateau as Pl
from ksp9 import config as C

D = 5


def brute(eP, eT, lpt, ltp):
    la, l1a = -np.logaddexp(0, -lpt), -np.logaddexp(0, lpt)
    lb, l1b = -np.logaddexp(0, -ltp), -np.logaddexp(0, ltp)
    tr = {(0, 0): l1a, (0, 1): la, (1, 1): l1b, (1, 0): lb}
    n = len(eP)
    paths = []
    for lab in itertools.product([0, 1], repeat=n):
        if lab[0] or lab[-1] or 1 not in lab:
            continue
        s = eP[0] + sum((eP[i] if lab[i] == 0 else eT[i]) + tr[(lab[i - 1], lab[i])] for i in range(1, n))
        paths.append((s, lab))
    logZ = np.logaddexp.reduce([s for s, _ in paths])
    qP = sum(np.exp(s - logZ) * (np.array(lab) == 0) for s, lab in paths)
    K = sum(np.exp(s - logZ) * (1 + sum(lab[i - 1] == 1 and lab[i] == 0 for i in range(1, n))) for s, lab in paths)
    kpost = np.zeros((n, (n + 1) // 2))
    for s, lab in paths:
        k = 0
        for i in range(n):
            if i and lab[i - 1] == 1 and lab[i] == 0:
                k += 1
            if lab[i] == 0:
                kpost[i, k] += np.exp(s - logZ)
    return logZ, qP, K, max(paths)[1], kpost


def test_forward_backward_and_viterbi_equal_brute_force():
    rng = np.random.default_rng(0)
    for n in range(3, 9):
        for _ in range(3):
            eP, eT = rng.normal(size=n) * 2, rng.normal(size=n) * 2
            lpt, ltp = rng.normal(), rng.normal()
            post = Pl.posteriors(eP, eT, lpt, ltp)
            logZ, qP, K, lab, kpost = brute(eP, eT, lpt, ltp)
            assert abs(post['logZ'] - logZ) < 1e-8
            assert np.allclose(post['qP'], qP) and abs(post['K_soft'] - K) < 1e-8
            assert np.allclose(post['gP'], kpost, atol=1e-10)                  # plateau-index posterior
            phase, kk, Kh = Pl.viterbi(eP, eT, lpt, ltp)
            assert list(phase) == list(lab) and Kh == 1 + sum(lab[i - 1] == 1 and lab[i] == 0 for i in range(1, n))
            E = post['E']
            assert E[0] == pytest.approx(1.0) and E[1] == pytest.approx(1.0) and (np.diff(E) <= 1e-12).all()


def flat_ramp(levels=(0.0, 1.0, 2.5), plateau=(4, 5, 4), ramp=(3, 4), noise=0.0, seed=0):
    """Piecewise world path: flat, ramp, flat, ramp, flat along a 2-d direction (+ tiny noise)."""
    rng = np.random.default_rng(seed)
    pts, phase = [], []
    for j, lv in enumerate(levels):
        for _ in range(plateau[j]):
            pts.append([lv, 0.0]); phase.append(0)
        if j < len(ramp):
            nxt = levels[j + 1]
            for t in range(1, ramp[j] + 1):
                pts.append([lv + (nxt - lv) * t / (ramp[j] + 1), 0.3 * np.sin(np.pi * t / (ramp[j] + 1))])
                phase.append(1)
    W = np.concatenate([np.asarray(pts), np.zeros((len(pts), D - 2))], 1) + rng.normal(0, noise, (len(pts), D))
    return W, np.asarray(phase)


def gaussian_ev(W, log_sig_s=0.0, log_ratio=np.log(4.0), lpt=np.log(0.2 / 0.8), ltp=np.log(0.3 / 0.7)):
    f = Pl.window_features(W, None, topk=0)
    eP, eT = Pl.gaussian_emissions(f['adj'], log_sig_s, log_sig_s + log_ratio)
    return Pl.extract(W, dict(eP=eP, eT=eT), lpt, ltp), f


def test_viterbi_recovers_plateau_edges_and_K_on_flat_ramp_signal():
    W, truth = flat_ramp(noise=1e-3)
    ev, f = gaussian_ev(W)
    assert ev['K_hard'] == 3
    true_edges = Pl.edges_from_path(truth)
    assert len(ev['edges']) == len(true_edges)
    assert np.all(np.abs(ev['edges'] - true_edges) <= 1)                 # plateau edges within +-1 chunk (G-a)
    assert (ev['phase'] == truth).all()                                  # min-of-adjacent statistic: exact here
    assert abs(float(ev['K_soft']) - 3.0) < 0.5
    S = ev['pre']
    assert np.allclose(S[:, 0], [0.0, 1.0, 2.5], atol=0.15)              # plateau states = the flat levels
    assert np.allclose(ev['post'][-1], ev['pre'][-1])                    # last plateau: no outgoing transit


def test_sigma0_floor_handles_exactly_static_renders():
    W, _ = flat_ramp(noise=0.0)                                          # robot-invisible: exact zero change
    f = Pl.window_features(W, None, topk=0)
    assert f['sigma0'] > 0 and np.isfinite(f['x']).all()
    ev, _ = gaussian_ev(W)
    assert ev['K_hard'] == 3
    slow = np.repeat(W, 2, axis=0)[:-1]                                  # half speed ~ every change halved / doubled
    slow = 0.5 * (slow + np.roll(slow, -1, 0)); slow[-1] = W[-1]
    ev2, f2 = gaussian_ev(slow)
    assert ev2['K_hard'] == 3 and f2['sigma0'] < f['sigma0']             # floor follows the demo's own change scale


def test_rho_monotone_in_transits_and_invariant_to_pauses_and_resampling():
    W, phase = flat_ramp(noise=0.0)
    kk = np.cumsum(np.r_[0, (phase[1:] == 0) & (phase[:-1] == 1)])
    rho = Pl.transit_rho(W, phase, kk)
    assert (rho[phase == 0] == 0).all() and (rho[phase == 1] > 0).all() and (rho <= 1).all()
    for k in np.unique(kk[phase == 1]):
        r = rho[(phase == 1) & (kk == k)]
        assert (np.diff(r) > 0).all()
    # pause inside a transit: duplicate a transit chunk -> the duplicate has the same rho, the others are unchanged
    i = int(np.flatnonzero(phase == 1)[1])
    W2 = np.insert(W, i, W[i], axis=0)
    ph2, kk2 = np.insert(phase, i, 1), np.insert(kk, i, kk[i])
    rho2 = Pl.transit_rho(W2, ph2, kk2)
    assert rho2[i] == pytest.approx(rho2[i + 1]) and np.allclose(np.delete(rho2, i), rho)
    # speed: resample the same transit path 3x denser -> rho at the original points is unchanged
    s = int(np.flatnonzero(phase == 1)[0]) - 1
    e = s + 4                                                            # plateau end, 3 transit chunks, next start
    seg = W[s:e + 1]
    t = np.linspace(0, len(seg) - 1, 3 * (len(seg) - 1) + 1)
    dense = np.stack([np.interp(t, np.arange(len(seg)), seg[:, c]) for c in range(D)], 1)
    phd = np.r_[0, np.ones(len(dense) - 2, int), 0]
    rd = Pl.transit_rho(dense, phd, np.zeros(len(dense), int))
    assert np.allclose(rd[3::3][:3], rho[s + 1:s + 4], atol=1e-9)


def test_static_indices_only_cover_inserted_pause_chunks():
    a = np.zeros((200, 10)); a[:, 3:9] = [1, 0, 0, 0, 1, 0]; a[:, 9] = -1; a[80:150, 9] = 1; a[:, 0] = 0.01
    cp = A.augment(a, 'pause', np.random.default_rng(3), dict(pause_chunks=(2, 2)))
    idx = A.static_chunk_indices(cp)
    assert 1 <= len(idx) <= 3 and set(idx) <= set(np.flatnonzero(A.inserted_chunk_mask(cp)))
    cr = A.augment(a, 'retry', np.random.default_rng(1))
    assert len(A.static_chunk_indices(cr)) == 0 and A.inserted_chunk_mask(cr).any()   # retry: not a static label
    q = np.array([0.9, 0.1, 0.5])
    assert float(Pl.static_loss(q, np.array([True, False, True]))) == pytest.approx(-(np.log(0.9) + np.log(0.5)) / 2)
    assert float(Pl.static_loss(q, np.zeros(3, bool))) == 0.0


def test_geometric_localiser_nearest_point_on_the_path():
    """§15.9.3: threshold-free; plateau vertices p = k, transit vertices p = k + rho_i, linear in between."""
    W, phase = flat_ramp(noise=0.0)
    ev, f = gaussian_ev(W)
    S = ev['pre']
    lines = L.transit_polylines(W, ev['phase'], ev['k'], S)
    pv = L.transit_polyline_p(ev['phase'], ev['k'], ev['rho'], ev['K_hard'])
    assert len(lines) == ev['K_hard'] - 1 and all(len(a) == len(b) for a, b in zip(lines, pv))
    assert np.allclose(ev['p'], ev['k'] + ev['rho'])
    assert (np.diff(ev['p']) >= -1e-12).all()                              # p monotone along the demonstration
    assert np.all(ev['p'][ev['phase'] == 0] == ev['k'][ev['phase'] == 0])  # plateau chunks: p = k exactly
    tr = ev['phase'] == 1
    assert np.all((ev['p'][tr] > ev['k'][tr]) & (ev['p'][tr] < ev['k'][tr] + 1))
    # rows: plateau interior (+ settling offset), last transit chunk of transit 0 (end of transit), the first
    # chunk of plateau 1 shifted towards the transit (object still settling), mid transit 1, every prompt chunk itself
    i_last0 = int(np.flatnonzero(tr & (ev['k'] == 0))[-1])
    i_mid1 = int(np.flatnonzero(tr & (ev['k'] == 1))[1])
    settle = S[1] + 0.03 * (W[i_last0] - S[1])
    pts = np.stack([S[0] + np.r_[0.0, 0.0, 0.01, 0, 0], W[i_last0], settle, W[i_mid1]])   # off-path noise
    geo = L.geometric_localize(pts, S, lines, pv)
    assert geo['p_t'][0] == 0.0 and geo['k_star'][0] == 0 and geo['rho_t'][0] == 0.0
    assert geo['p_t'][1] == pytest.approx(ev['p'][i_last0]) and 0.5 < geo['p_t'][1] < 1.0
    assert 0.97 < geo['p_t'][2] < 1.0 and geo['k_star'][2] == 0          # settling row: p = k+1 - eps (not k, rho~0)
    assert geo['p_t'][3] == pytest.approx(ev['p'][i_mid1]) and geo['k_star'][3] == 1
    assert geo['rho_t'][3] == pytest.approx(ev['rho'][i_mid1])
    own = L.geometric_localize(W, S, lines, pv)                          # the prompt's own chunks map onto their p
    assert np.allclose(own['p_t'][tr], ev['p'][tr], atol=1e-9)           # transit vertices exactly
    assert np.allclose(own['p_t'], ev['p'], atol=0.01)                   # plateau chunks: S_k is a posterior mean
    feats = L.geometric_features(geo, 1.0)
    assert feats.shape == (4, 3, 4) and np.allclose(feats[:, :, 3], geo['p_t'][:, None] - np.arange(3))
    assert np.allclose(feats[:, -1, 1], geo['d_vertex'][:, -1]) and (feats[:, -1, 2] == 0).all()
    again = L.geometric_localize(pts[::-1], S, lines, pv)                # stateless
    assert np.allclose(again['p_t'], geo['p_t'][::-1])
    one = L.geometric_localize(pts, S[:1], [], [])                       # a single plateau: p = 0
    assert (one['p_t'] == 0).all() and one['d_poly'].shape == (4, 0)


def test_continuous_distance_is_continuous_across_a_plateau_edge():
    """End of transit k (p = k + 0.98) and the start of plateau k + 1 (p = k + 1) are neighbours under |dp|; the
    split distance put them a whole event apart."""
    k_i = np.array([0, 0, 1, 1]); rho_i = np.array([0.0, 0.98, 0.0, 0.5])
    d = L.task_distance(k_i, rho_i, np.array([1, 0]), np.array([0.0, 0.98]))
    assert np.allclose(d, [[1.0, 0.02, 0.0, 0.5], [0.98, 0.0, 0.02, 0.52]])
    ds = L.task_distance(k_i, rho_i, np.array([1]), np.array([0.0]), mode='split')
    assert ds[0, 1] == 1.0
    eps = np.linspace(-0.05, 0.05, 11)                                   # moving p_t across the edge p = 1
    vals = [float(L.task_distance(np.array([1]), np.array([0.0]), np.array([int(np.floor(1 + e))]),
                                  np.array([1 + e - np.floor(1 + e)]))[0, 0]) for e in eps]
    assert np.allclose(vals, np.abs(eps))
    with pytest.raises(ValueError):
        L.task_distance(k_i, rho_i, np.array([0]), np.array([0.0]), mode='hop')


def test_plateau_matching_uses_existence_and_state_term():
    W, _ = flat_ramp(noise=1e-3)
    ea, _ = gaussian_ev(W)
    Wb, _ = flat_ramp(plateau=(6, 3, 5), ramp=(2, 5), noise=1e-3, seed=1)     # other demo: other dwell / speed
    eb, _ = gaussian_ev(Wb)
    cfg = dict(C.DEFAULT_TRAIN9, inv_normalize='rms', lambda_state=1.0)
    out = M.inv_loss(ea, eb, cfg, W, Wb, mode='hungarian_adaptive')
    assert out['pairs'] == [(0, 0), (1, 1), (2, 2)] and out['n_unmatched'] == 0
    assert np.allclose(M.event_weights(ea), ea['exist'])


def test_config_defaults_v92():
    c = C.resolve({})
    assert c['extractor'] == 'plateau' and c['world_image'] == 'invisible'
    with pytest.raises(ValueError):
        C.resolve(dict(extractor='hmm'))


def test_torch_plateau_matches_numpy_and_has_gradients():
    torch = pytest.importorskip('torch')
    W, _ = flat_ramp(noise=1e-3)
    f = Pl.window_features(W, None, topk=0)
    em = Pl.PlateauEmission(3, hidden=8)
    ft = {k: torch.as_tensor(v) if isinstance(v, np.ndarray) else v for k, v in f.items()}
    e = em(ft)
    ev = Pl.extract(torch.as_tensor(W), e, em.logit_pt, em.logit_tp)
    ls, lc = em.sigmas()
    ref, _ = gaussian_ev(W, float(ls), float(lc - ls), float(em.logit_pt), float(em.logit_tp))
    assert abs(float(ev['logZ']) - float(ref['logZ'])) < 1e-4 and ev['K_hard'] == ref['K_hard']
    (-ev['logZ']).backward()
    assert em.log_sig_s.grad is not None and em.logit_pt.grad is not None and torch.isfinite(em.u.grad)


# ------------------------------------------------------------------------------------------------ v9.2 §15.6
def mid_transit_pause(W, phase, n=3):
    """Pause inside the second transit: the chunk is repeated n times (the world is still in mid air)."""
    i = int(np.flatnonzero(phase == 1)[5])
    Wp = np.insert(W, [i + 1] * n, W[i], axis=0)
    static = np.zeros(len(Wp), bool)
    static[i + 1:i + 1 + n] = True
    src = np.r_[np.arange(i + 1), np.full(n, i), np.arange(i + 1, len(W))]
    return Wp, static, src


def test_pause_in_transit_plateau_is_exempt_from_unmatched_penalty_and_bridged():
    W, phase = flat_ramp(noise=1e-3)
    Wa, static, _ = mid_transit_pause(W, phase)
    ea, _ = gaussian_ev(Wa)
    assert ea['K_hard'] == 4                                     # the pause in mid air is a genuine still state
    ex = Pl.pause_plateaus(ea['phase'], ea['k'], static, ea['K_hard'])
    assert ex.tolist() == [False, False, True, False]
    Wb, _ = flat_ramp(plateau=(6, 3, 5), ramp=(2, 5), noise=1e-3, seed=1)
    eb, _ = gaussian_ev(Wb)
    cfg = dict(C.DEFAULT_TRAIN9, inv_normalize='rms', lambda_state=1.0)
    plain = M.inv_loss(ea, eb, cfg, Wa, Wb, mode='hungarian_adaptive')
    out = M.inv_loss(dict(ea, unmatched_exempt=ex), eb, cfg, Wa, Wb, mode='hungarian_adaptive')
    assert out['pairs'] == [(0, 0), (1, 1), (3, 2)] and out['n_unmatched'] == 0 and out['n_exempt'] == 1
    assert plain['n_unmatched'] >= 1 or plain['pairs'] != out['pairs']
    assert float(out['loss']) < float(plain['loss'])
    assert Pl.pause_plateaus(ea['phase'], ea['k'], None, ea['K_hard']).sum() == 0


def test_pause_excluded_jaccard_ignores_edges_of_the_pause_itself():
    from ksp9 import diagnostics as G
    W, phase = flat_ramp(noise=1e-3)
    clean, _ = gaussian_ev(W)
    Wa, static, src = mid_transit_pause(W, phase)
    aug, _ = gaussian_ev(Wa)
    raw = G.boundary_jaccard(clean['edges'].tolist(), G.map_boundaries(aug['edges'], src))
    exc = G.pause_excluded_jaccard(clean['edges'].tolist(), aug['edges'].tolist(), static, src)
    assert raw < 1.0 and exc == 1.0


def test_sigma0_definition_is_configurable():
    W, _ = flat_ramp(noise=0.0)
    d = Pl.chunk_changes(W)
    f = Pl.window_features(W, None, topk=0)
    assert f['sigma0'] == pytest.approx(0.02 * np.percentile(d, 90))      # static |dw| = 0 -> the floor term
    f2 = Pl.window_features(W, None, topk=0, floor_rel=0.05)
    assert f2['sigma0'] == pytest.approx(0.05 * np.percentile(d, 90))
    Wn, _ = flat_ramp(noise=0.05)
    dn = Pl.chunk_changes(Wn)
    fn = Pl.window_features(Wn, None, topk=0)
    # P1c: calibrated from the FIRST 2 chunks only (the last interval is usually still changing)
    assert fn['sigma0'] == pytest.approx(max(np.median(dn[:2]), 0.02 * np.percentile(dn, 90)))
    c = C.resolve({})
    assert c['plateau_sigma0_ends'] == 2 and c['plateau_sigma0_floor_rel'] == 0.02 and c['plateau_pause_frac'] == 0.5


# ------------------------------------------------------------------------------------------------ §15.11
def test_phase_aware_localiser():
    W, phase = flat_ramp(noise=0.0)
    ev, _ = gaussian_ev(W)
    S = ev['pre']
    lines = L.transit_polylines(W, ev['phase'], ev['k'], S)
    pv = L.transit_polyline_p(ev['phase'], ev['k'], ev['rho'], ev['K_hard'])
    tr = ev['phase'] == 1
    i_last0 = int(np.flatnonzero(tr & (ev['k'] == 0))[-1])
    i_mid1 = int(np.flatnonzero(tr & (ev['k'] == 1))[1])
    settle = S[1] + 0.2 * (W[i_last0] - S[1])                         # just after plateau 1 starts, still settling
    near = S[0] + 0.3 * (W[i_last0 - 2] - S[0])                       # plateau-0 interior row pulled towards the transit
    pts = np.stack([settle, near, W[i_mid1]])
    off = L.geometric_localize(pts, S, lines, pv)
    assert off['p_t'][0] < 1.0 and off['p_t'][1] > 0.0                # unconstrained: both pulled onto transits
    on = L.geometric_localize(pts, S, lines, pv, static=np.array([True, True, False]))
    assert on['p_t'][0] == 1.0 and on['k_star'][0] == 1 and on['rho_t'][0] == 0.0      # snaps to S_{k+1}
    assert on['p_t'][1] == 0.0                                                       # vertex S_0
    assert on['p_t'][2] == pytest.approx(ev['p'][i_mid1]) and on['rho_t'][2] == pytest.approx(ev['rho'][i_mid1])
    none = L.geometric_localize(pts, S, lines, pv, static=None)                       # localizer_phase: off
    assert np.array_equal(none['p_t'], off['p_t']) and none['static'] is None
    with pytest.raises(ValueError):
        L.geometric_localize(pts, S, lines, pv, static=np.ones(2, bool))


def test_online_phase_from_flat_and_ramping_streams():
    W, phase = flat_ramp(noise=1e-3)
    f = Pl.window_features(W, None, topk=0)
    st = Pl.online_static_gaussian(W[1:], W[:-1], f['sigma0'], 0.0, np.log(4.0))
    # row j vs row j-1: still exactly where both chunks lie in the same plateau, changing inside every transit
    same_plateau = (phase[1:] == 0) & (phase[:-1] == 0)
    moving = phase[1:] == 1
    assert st[same_plateau].all() and not st[moving].any()
    feats = Pl.online_features(W[1:], W[:-1], f['sigma0'], topk=4)
    assert feats['x'].shape == (len(W) - 1, 7) and np.allclose(feats['x'][:, 0], feats['x'][:, 2])
    assert np.allclose(feats['adj'][:, 0], feats['x'][:, 1]) and (feats['x'][:, 3:] == 0).all()
    c = C.resolve({})
    assert c['localizer_phase'] == 'static_only' and c['localizer_phase_stride_steps'] == 20
    with pytest.raises(ValueError):
        C.resolve(dict(localizer_phase='maybe'))


# ------------------------------------------------------------------------------------------------ §15.12
def test_v93_config_defaults():
    c = C.resolve({})
    assert c['world_augment'] == 'off' and c['localizer_metric'] == 'task_weighted'
    assert c['localizer_phase'] == 'static_only' and c['localizer_proj_dim'] == 16
    for bad in (dict(world_augment='sometimes'), dict(localizer_metric='cosine'), dict(localizer_phase='both')):
        with pytest.raises(ValueError):
            C.resolve(bad)


def test_static_only_phase_constraint():
    W, phase = flat_ramp(noise=0.0)
    ev, _ = gaussian_ev(W)
    S = ev['pre']
    lines = L.transit_polylines(W, ev['phase'], ev['k'], S)
    pv = L.transit_polyline_p(ev['phase'], ev['k'], ev['rho'], ev['K_hard'])
    tr = ev['phase'] == 1
    i_last0 = int(np.flatnonzero(tr & (ev['k'] == 0))[-1])
    settle = S[1] + 0.2 * (W[i_last0] - S[1])
    pts = np.stack([settle, settle, W[int(np.flatnonzero(tr)[1])]])
    st = np.array([True, False, False])
    off = L.geometric_localize(pts, S, lines, pv)
    so = L.geometric_localize(pts, S, lines, pv, static=st, phase_mode='static_only')
    on = L.geometric_localize(pts, S, lines, pv, static=st, phase_mode='on')
    assert so['p_t'][0] == 1.0                                          # static row: vertex (P1g behaviour)
    assert np.array_equal(so['p_t'][1:], off['p_t'][1:])                # changing rows: unconstrained
    assert np.array_equal(on['p_t'], so['p_t'])                         # polylines end at the vertices (K >= 2)
    assert np.array_equal(L.geometric_localize(pts, S, lines, pv, static=st, phase_mode='off')['p_t'], off['p_t'])


def test_task_weighted_metric_separates_plateaus_that_differ_in_a_small_region():
    """Two plateaus differ only in patch 3 (1 of 16); the partner's row sits at plateau B but its 15 background
    patches are shifted so that its POOLED vector equals plateau A's. Pooled -> A, task-weighted -> B."""
    rng = np.random.default_rng(0)
    P, c = 16, 8
    a, b = rng.normal(size=c), rng.normal(size=c)
    Wp = np.zeros((7, P, c))
    Wp[0:3, 3] = a
    Wp[3, 3] = (a + b) / 2
    Wp[4:7, 3] = b
    phase = np.array([0, 0, 0, 1, 0, 0, 0]); kk = np.array([0, 0, 0, 0, 1, 1, 1])
    rho = Pl.transit_rho(Wp.reshape(7, -1), phase, kk)
    pv = L.transit_polyline_p(phase, kk, rho, 2)
    q = np.zeros((1, P, c))
    q[0, 3] = b
    q[0, np.arange(P) != 3] = (a - b) / (P - 1)                        # background drift: pooled(q) = pooled(A)

    def localise(E_, Eq):
        S = np.stack([E_[0:3].mean(0), E_[4:7].mean(0)])
        return L.geometric_localize(Eq, S, L.transit_polylines(E_, phase, kk, S), pv)['p_t'][0]
    pooled = Wp.mean(1)
    assert np.allclose(q.mean(1), pooled[0]) and localise(pooled, q.mean(1)) == pytest.approx(0.0, abs=1e-9)
    w = L.patch_change_weights(Wp)
    assert w[3] == pytest.approx(1.0) and np.allclose(np.delete(w, 3), 0.1 / P)
    R = L.loc_projection(c, 16, 0)
    assert np.array_equal(R, L.loc_projection(c, 16, 0))                # seeded, fixed
    E_ = L.task_weighted_embed(Wp, R, w)
    assert E_.shape == (7, P * 16)
    assert localise(E_, L.task_weighted_embed(q, R, w)) == pytest.approx(1.0, abs=1e-9)
