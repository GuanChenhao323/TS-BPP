"""v9.1 Stage 0 fixes (spec §14): forced monotone matching, adaptive mu, fixed world head, detached L_rec target,
gates initialised open. Pure numpy; the torch checks run where torch is installed (server)."""
import itertools

import numpy as np
import pytest

from ksp9 import config as C
from ksp9 import events as E
from ksp9 import match as M
from ksp9 import world as Wd
from ksp9.tests.synth import CFG


def brute_monotone(c):
    K, K2 = c.shape
    best, arg = np.inf, None
    if K <= K2:
        for cols in itertools.combinations(range(K2), K):
            v = sum(c[i, j] for i, j in enumerate(cols))
            if v < best - 1e-12:
                best, arg = v, [(i, j) for i, j in enumerate(cols)]
    else:
        for rows in itertools.combinations(range(K), K2):
            v = sum(c[i, j] for j, i in enumerate(rows))
            if v < best - 1e-12:
                best, arg = v, [(i, j) for j, i in enumerate(rows)]
    return best, arg


def test_forced_monotone_dp_is_optimal_ordered_and_one_to_one():
    rng = np.random.default_rng(0)
    for _ in range(200):
        K, K2 = rng.integers(1, 6, size=2)
        c = rng.uniform(0, 3, size=(K, K2))
        pairs = M.monotone_dp(c, tie_eps=0.0)
        assert len(pairs) == min(K, K2)
        rows, cols = [p[0] for p in pairs], [p[1] for p in pairs]
        assert rows == sorted(set(rows)) and cols == sorted(set(cols))     # strictly increasing: order kept
        best, _ = brute_monotone(c)
        assert abs(sum(c[i, j] for i, j in pairs) - best) < 1e-9


def test_forced_monotone_never_drops_and_penalises_surplus_with_mu_high():
    # demo A: events (x, y, terminal); demo B: (x, retry r, y, terminal). Diagonal-ish costs: the retry is surplus.
    def ev(deltas, gates):
        d = np.asarray(deltas, float)
        return dict(pre=np.zeros_like(d), post=d, reg=np.full((len(d), 2), 0.5), m=np.eye(len(d)),
                    g=np.asarray(gates, float), mass=np.ones(len(d)))
    x, y, r, t = [3, 0, 0], [0, 3, 0], [0, 0, 2], [0, 0, 0]
    ea, eb = ev([x, y, t], [1, 1]), ev([x, r, y, t], [0.5, 1, 1])     # gate 0 opens the retry event
    cfg = dict(C.DEFAULT_TRAIN9, inv_normalize='none')
    out = M.inv_loss(ea, eb, cfg, mode='forced_monotone')
    assert out['pairs'] == [(0, 0), (1, 2), (2, 3)] and out['n_inversions'] == 0
    assert out['unmatched_b'].tolist() == [False, True, False, False] and out['n_unmatched'] == 1
    med = out['matched_cost_median']
    assert med == pytest.approx(0.05)                     # matched costs ~0 -> floor
    assert out['mu_eff'] == pytest.approx(10 * med)
    # loss = matched (~0) + mu_high x gate mass of the surplus event (its opening gate 0 is 0.5 open)
    assert float(out['loss']) == pytest.approx(10 * med * 0.5, abs=1e-4)


def test_adaptive_mu_exceeds_every_matched_cost_when_events_correspond():
    """The collapse diagnosis (spec §14.1): large, corresponding but noisy event deltas. Fixed mu = 1 drops them
    (both sides unmatched); adaptive mu = 2 x median keeps every correspondence."""
    rng = np.random.default_rng(1)
    K, d = 5, 16
    base = rng.normal(size=(K, d)) * 2.0
    base[-1] = 0.0                                          # terminal event
    def ev(delta):
        return dict(pre=np.zeros_like(delta), post=delta, reg=np.full((K, 2), 0.5), m=np.eye(K), g=np.ones(K - 1),
                    mass=np.ones(K))
    noise = rng.normal(size=(K, d)) * 0.8                   # |noise| ~ 3.2 > 2 mu: v9.0 drops the pair
    noise[-1] = 0.0
    ea, eb = ev(base), ev(base + noise)
    cfg = dict(C.DEFAULT_TRAIN9, inv_normalize='none')
    fixed = M.inv_loss(ea, eb, dict(cfg, mu=1.0), mode='hungarian_fixed')
    assert fixed['n_unmatched'] >= 2                       # v9.0 behaviour: real correspondences dropped
    ad = M.inv_loss(ea, eb, cfg, mode='hungarian_adaptive')
    Cn = np.asarray(ad['cost'])
    matched = [Cn[r, q] for r, q in ad['pairs']]
    assert ad['n_unmatched'] == 0 and ad['pairs'] == [(k, k) for k in range(K)]
    assert all(ad['mu_eff'] > c for c in matched)
    assert ad['mu_eff'] == pytest.approx(2.0 * ad['matched_cost_median'])


def test_match_curriculum():
    c = dict(C.DEFAULT_TRAIN9)
    assert C.match_mode_at(0, 0.0, c) == 'forced_monotone' and C.match_mode_at(0, 0.29, c) == 'forced_monotone'
    assert C.match_mode_at(0, 0.3, c) == 'hungarian_adaptive' and C.match_mode_at(1, 0.0, c) == 'hungarian_adaptive'
    assert C.match_mode_at(0, 0.0, dict(c, match_mode='hungarian_fixed')) == 'hungarian_fixed'
    assert C.curriculum(0, 0.1)['match_mode'] == 'forced_monotone'
    assert C.DEFAULT_TRAIN9['lambda_g'] == 0.0 and C.DEFAULT_KSP9['gate_bias_init'] == 1.0


def test_fixed_world_head_is_deterministic_and_unit_norm():
    A1, B1 = Wd.fixed_world_mats(64, 196, 32, seed=0)
    A2, B2 = Wd.fixed_world_mats(64, 196, 32, seed=0)
    A3, _ = Wd.fixed_world_mats(64, 196, 32, seed=1)
    assert np.array_equal(A1, A2) and np.array_equal(B1, B2) and not np.array_equal(A1, A3)
    assert A1.shape == (8, 64) and B1.shape == (32, 8 * 196)
    tok = np.random.default_rng(0).normal(size=(3, 196, 64))
    w = Wd.fixed_world_np(tok, A1, B1)
    assert w.shape == (3, 96) and np.allclose(np.linalg.norm(w, axis=-1), 1.0)
    assert np.allclose(w, Wd.fixed_world_np(tok, A2, B2))
    # the layout half sees WHERE things change: moving content between patches changes it, the mean half does not
    perm = tok[:, np.random.default_rng(1).permutation(196)]
    w2 = Wd.fixed_world_np(perm, A1, B1)
    assert np.allclose(w[:, :64], w2[:, :64]) and not np.allclose(w[:, 64:], w2[:, 64:])


def test_gates_initialised_open_start_far_from_the_collapse():
    """gate_bias_init = +1 (sigma = 0.73): at step 0 the stochastic K is ~0.7 N (>= N/2), the hard K is N."""
    rng = np.random.default_rng(0)
    N = 40
    la = 1.0 + rng.normal(0, 0.3, N - 1)
    Ks = [float(E.extract(np.zeros((N, 4)), la, stochastic=True, cfg=CFG, rng=rng)['K_soft']) for _ in range(200)]
    assert N / 2 <= np.mean(Ks) <= 0.85 * N
    assert E.extract(np.zeros((N, 4)), la, stochastic=False, cfg=CFG)['K_hard'] == N


def test_rec_loss_target_argument():
    W = np.random.default_rng(0).normal(size=(8, 4))
    ev = E.extract(W, np.full(7, -5.0), stochastic=False, hard=False, cfg=CFG)
    a = E.recon_loss(W, ev['m'], ev['rho_ik'], ev['pre'], ev['post'])
    b = E.recon_loss(W, ev['m'], ev['rho_ik'], ev['pre'], ev['post'], target=W.copy())
    assert a == pytest.approx(b)


def test_rec_loss_detached_target_has_no_gradient_path_torch():
    torch = pytest.importorskip('torch')
    torch.manual_seed(0)
    W = torch.randn(10, 6, requires_grad=True)
    la = torch.full((9,), -5.0)
    ev = E.extract(W, la, stochastic=False, hard=False, cfg=CFG)
    # gradient of the target term alone: d/dW |W - R|^2 with R held fixed would be 2 (W - R) / N; with the target
    # detached the gradient must equal the one through the reconstruction only
    l_det = E.recon_loss(W, ev['m'], ev['rho_ik'], ev['pre'], ev['post'], 'none', target=W.detach())
    g_det, = torch.autograd.grad(l_det, W, retain_graph=True)
    R = E.reconstruction(ev['m'], ev['rho_ik'], ev['pre'], ev['post'])
    l_rec_only = ((W.detach() - R) ** 2).sum(-1).mean()
    g_ref, = torch.autograd.grad(l_rec_only, W, retain_graph=True)
    assert torch.allclose(g_det, g_ref, atol=1e-6)
    l_full = E.recon_loss(W, ev['m'], ev['rho_ik'], ev['pre'], ev['post'], 'none')
    g_full, = torch.autograd.grad(l_full, W)
    assert not torch.allclose(g_full, g_det, atol=1e-6)          # the target path exists without detach


def test_world_features_torch_matches_numpy_and_trainable_starts_equal():
    torch = pytest.importorskip('torch')
    tok = np.random.default_rng(2).normal(size=(3, 196, 32)).astype(np.float32)
    ref = Wd.fixed_world_np(tok, *Wd.fixed_world_mats(32, 196, 16, seed=0))
    fixed = Wd.WorldFeatures(32, 196, 16, seed=0, trainable=False)
    rel = Wd.WorldFeatures(32, 196, 16, seed=0, trainable=True)
    assert not list(fixed.parameters()) and not fixed.state_dict()
    a = fixed(torch.as_tensor(tok)).detach().numpy()
    b = rel(torch.as_tensor(tok)).detach().numpy()
    assert np.allclose(a, ref, atol=1e-5) and np.allclose(b, ref, atol=1e-5)


def test_index_coded_frames_roundtrip_through_dataset_like_transforms():
    from ksp9.imagesrc import IndexCodedFrames, decode_index_image, swap_array

    class Like:
        shape = (300000, 8, 8, 3)
    arr = IndexCodedFrames(Like())
    idx = np.array([0, 1, 255, 256, 70000, 299999])
    frames = arr[idx]                                          # (n, H, W, 3) uint8, THWC like the replay
    assert frames.shape == (6, 8, 8, 3) and frames.dtype == np.uint8
    for g, f in zip(idx, frames):
        chw = f[::-1].transpose(2, 0, 1).astype(np.float64) / 255.0     # loader: flip upright, CHW, [0, 1]
        assert decode_index_image(chw) == g
    assert decode_index_image(arr[5].transpose(2, 0, 1), scale=1.0) == 5
    assert arr[-1][0, 0].tolist() == arr[299999][0, 0].tolist()

    class Replay:
        pass
    class Holder:
        pass
    rep = Replay(); rep.data = {'agentview_rgb': 'old'}
    h = Holder(); h.prepared_replay_buffer = {'agentview_rgb': 'old'}
    old = swap_array(rep, [h], 'agentview_rgb', arr)
    assert old == 'old' and rep.data['agentview_rgb'] is arr and h.prepared_replay_buffer['agentview_rgb'] is arr
    swap_array(rep, [h], 'agentview_rgb', old)
    assert h.prepared_replay_buffer['agentview_rgb'] == 'old'
