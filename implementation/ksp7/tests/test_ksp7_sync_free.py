"""Equivalence tests for the host-sync reductions in KSP v7.3 (perf: no per-step CPU-GPU syncs in the training forward).
Each rewritten piece is checked against the previous implementation, kept here as the reference: bit-identical forward
where the arithmetic is unchanged, and within float rounding where a reduction is regrouped (masked sums).

Run: cd $CODE/implementation && PYTHONPATH=.:$BPP_ROOT python -m pytest -q ksp7/tests/test_ksp7_sync_free.py
"""

import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('timm')
pytest.importorskip('behavior_prompting')

import torch.nn.functional as F  # noqa: E402

from ksp7.encoder import LEGACY_PRE_V77, KSP7ObsEncoder  # noqa: E402
from ksp7.geometry import _design, fit_similarity_irls, grid_coords, similarity_apply  # noqa: E402
from ksp7.modules import window_weights  # noqa: E402
from ksp7.policy import KSP7Policy  # noqa: E402
from ksp7.tests.test_ksp7_server import _bare_policy, build_encoder, make_obs, make_prompt  # noqa: E402

DEVICES = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])


# ----------------------------------------------------------------------------------------------- references
def _shifted_window_loop(w, ranks, z, valid, shift, fallback=None):
    """Previous implementation: one window_weights call per unique shift on boolean row masks."""
    B = w.shape[0]
    r, zz, vv = ranks.expand(B, -1), z.expand(B, -1), valid.expand(B, -1)
    out = []
    for s in torch.unique(shift).tolist():
        rows = (shift[:, 0] == s)
        o = window_weights(w[rows], r[rows], zz[rows], vv[rows], shift=float(s),
                           fallback=None if fallback is None else fallback[rows])
        out.append((rows, o))
    res = torch.zeros_like(w, dtype=torch.float32)
    for rows, o in out:
        res[rows] = o
    return res


def _fit_solve(mu, w0, coords, lam, sigma, steps):
    """Previous implementation of geometry._fit (torch.linalg.solve, identity built from a Python list)."""
    coords = coords.to(mu)
    r1, r2, xtx = _design(coords)
    eye = torch.eye(4, device=mu.device, dtype=mu.dtype)
    theta_i = torch.tensor([1.0, 0.0, 0.0, 0.0], device=mu.device, dtype=mu.dtype)
    xtm = r1 * mu[..., 0:1] + r2 * mu[..., 1:2]
    w = w0
    theta = None
    for _ in range(steps + 1):
        A = torch.einsum('...n,nij->...ij', w, xtx) + lam * eye
        rhs = (w.unsqueeze(-1) * xtm).sum(-2) + lam * theta_i
        theta = torch.linalg.solve(A, rhs.unsqueeze(-1)).squeeze(-1)
        res = (similarity_apply(theta, coords) - mu).norm(dim=-1)
        w = w0 / (1.0 + (res / sigma.float().clamp_min(1e-4)) ** 2)
    return theta, w


def _last_kept_ref(valid0):
    idx = valid0.nonzero(as_tuple=False)
    return int(idx.max()) if idx.numel() else int(valid0.numel() - 1)


def _monotone_ref(er, ep, t, chunk):
    pair = (ep[:, None] == ep[None, :]) & (t[:, None] < t[None, :])
    if not pair.any():
        z = er.sum() * 0.0
        return z, z
    di = er[:, None] - er[None, :]
    mono = F.relu(di)[pair].mean()
    cap = (t[None, :] - t[:, None]) / chunk + 1.0
    rate = F.relu(-di - cap)[pair].mean()
    return mono, rate


def _flat_start_ref(pol, q, p, ranks, valid0, t, T, progress):
    c = pol.ksp7_train_cfg
    K = ranks[valid0].max() if valid0.any() else ranks.max()
    rho = 1.0 + (t / T.clamp_min(1.0)).clamp(0.0, 1.0) * (K - 1.0)
    sig = max(1.0, 0.3 * float(K)) * max(0.0, 1.0 - progress / float(c['flat_end'])) + 0.5
    r_all = torch.cat([ranks.float(), (K + 1.0).reshape(1)])
    logit = -(r_all.unsqueeze(0) - rho.unsqueeze(1)) ** 2 / (2.0 * sig ** 2)
    ok = torch.cat([valid0, valid0.new_ones(1)]).unsqueeze(0)
    logit = logit.masked_fill(~ok, -1e4)
    log_pi = torch.log_softmax(logit, dim=1)

    def kl(a):
        a = a.float().clamp_min(1e-8)
        return (a * (a.log() - log_pi)).sum(1).mean()
    return kl(q) + float(c['flat_prior_weight']) * kl(p)


def _window_case(device, B=24, n=9, seed=0):
    g = torch.Generator().manual_seed(seed)
    z = (torch.rand(1, n, generator=g) > 0.3).float()
    z[0, 0] = 1.0
    valid = z.bool()
    ranks = torch.cumsum(z, dim=1)
    w = torch.rand(B, n + 1, generator=g).softmax(1)
    shift = torch.tensor([-1.0, 0.0, 1.0])[torch.randint(0, 3, (B, 1), generator=g)]
    return [t.to(device) for t in (w, ranks, z, valid, shift)]


# ----------------------------------------------------------------------------------------------- window
@pytest.mark.parametrize('device', DEVICES)
def test_batched_shifted_window_equals_unique_shift_loop(device):
    for seed in range(5):
        w, ranks, z, valid, shift = _window_case(device, seed=seed)
        w_new, w_ref = w.clone().requires_grad_(True), w.clone().requires_grad_(True)
        base_new = KSP7ObsEncoder._shifted_window(w_new, ranks, z, valid, torch.zeros_like(shift))
        base_ref = _shifted_window_loop(w_ref, ranks, z, valid, torch.zeros_like(shift))
        new = KSP7ObsEncoder._shifted_window(w_new, ranks, z, valid, shift, fallback=base_new)
        ref = _shifted_window_loop(w_ref, ranks, z, valid, shift, fallback=base_ref)
        nxt = KSP7ObsEncoder._shifted_window(w_new, ranks, z, valid, shift + 1.0)
        nxt_ref = _shifted_window_loop(w_ref, ranks, z, valid, shift + 1.0)
        assert new.dtype == ref.dtype == torch.float32
        assert torch.equal(new, ref) and torch.equal(base_new, base_ref) and torch.equal(nxt, nxt_ref)
        coef = torch.randn_like(new)
        ((new * coef).sum() + (nxt * coef).sum()).backward()
        ((ref * coef).sum() + (nxt_ref * coef).sum()).backward()
        assert torch.allclose(w_new.grad, w_ref.grad, rtol=1e-6, atol=1e-7), (w_new.grad - w_ref.grad).abs().max()


def test_window_weights_float_shift_unchanged():
    w, ranks, z, valid, _ = _window_case('cpu', B=4)
    for s in (-1.0, 0.0, 1.0, 2.0):
        col = torch.full((4, 1), s)
        assert torch.equal(window_weights(w, ranks.expand(4, -1), z.expand(4, -1), valid.expand(4, -1), s),
                           window_weights(w, ranks.expand(4, -1), z.expand(4, -1), valid.expand(4, -1), col))


# ----------------------------------------------------------------------------------------------- IRLS fit
@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('lam', [0.5, 2.0])
def test_fit_solve_ex_equals_solve(device, lam):
    g = torch.Generator().manual_seed(0)
    coords = grid_coords(7).to(device)
    mu = (coords + 0.1 * torch.randn(3, 5, 49, 2, generator=g).to(device)).requires_grad_(True)
    w0 = torch.rand(3, 5, 49, generator=g).to(device).requires_grad_(True)
    sigma = torch.tensor(0.15, device=device, requires_grad=True)
    th_new, w_new = fit_similarity_irls(mu, w0, coords, lam, sigma, 3)
    grads_new = torch.autograd.grad((th_new.sum() + w_new.sum()), (mu, w0, sigma))
    th_ref, w_ref = _fit_solve(mu.float(), w0.float(), coords.float(), lam, sigma.float(), 3)
    grads_ref = torch.autograd.grad((th_ref.sum() + w_ref.sum()), (mu, w0, sigma))
    assert torch.equal(th_new, th_ref) and torch.equal(w_new, w_ref)
    for a, b in zip(grads_new, grads_ref):
        assert torch.equal(a, b)


# ----------------------------------------------------------------------------------------------- encoder pieces
def test_fast_vision_norm_equals_torchvision_normalize():
    enc = build_encoder(2)
    assert enc._fast_norm and enc.img_mean.shape == (3, 1, 1)
    img = torch.rand(4, 3, 224, 224)
    fast = img.sub(enc.img_mean.to(img.dtype)).div(enc.img_std.to(img.dtype))
    assert torch.equal(fast, enc.vit.model_normalization_transform(img))
    assert not any(k in enc.state_dict() for k in ('img_mean', 'img_std', 'i6', 'theta_i', 'theta_i2'))


@pytest.mark.parametrize('device', DEVICES)
def test_last_kept_index_matches_nonzero_reference(device):
    g = torch.Generator().manual_seed(0)
    cases = [torch.rand(9, generator=g) > 0.5 for _ in range(20)]
    cases += [torch.zeros(9, dtype=torch.bool), torch.ones(9, dtype=torch.bool), torch.tensor([True] + [False] * 8)]
    for v in cases:
        v = v.to(device)
        last = KSP7ObsEncoder._last_kept(v)
        assert last.shape == (1,) and last.dtype == torch.long and int(last) == _last_kept_ref(v)


def test_training_keep_fallback_is_the_argmax_chunk():
    # pre-v7.7 hard-concrete gate (legacy rebuild of runs prepared before v7.7): a uniform bias drops every chunk
    # and the keep falls back to the argmax chunk. v7.7's centred gate has no free bias (spec item 10).
    enc = build_encoder(2, **LEGACY_PRE_V77)
    enc.train()
    enc.progress = 0.8                                   # hard phase: deterministic keep
    with torch.no_grad():
        enc.scorer.head.bias.fill_(-100.0)               # every chunk dropped by the gate
    prompt, n = make_prompt()
    comp = enc.compile_prompt(prompt)
    expect = torch.zeros(n, dtype=torch.bool)
    expect[int(comp['log_alpha'].argmax())] = True
    assert torch.equal(comp['keep'], expect)
    enc.eval()
    with torch.no_grad():
        comp_e = enc.compile_prompt(prompt)
    assert int(comp_e['keep'].sum()) == 1 and bool(comp_e['keep'][int(comp_e['log_alpha'].argmax())])


def test_window_path_has_no_host_sync():
    if not torch.cuda.is_available():
        pytest.skip('CUDA only')
    enc = build_encoder(2).cuda()
    enc.train()
    enc.progress = 0.5
    p = torch.rand(6, 8, device='cuda').softmax(1)
    q = torch.rand(6, 8, device='cuda').softmax(1)
    ranks = torch.arange(1, 8, device='cuda', dtype=torch.float32).unsqueeze(0)
    z = torch.ones(1, 7, device='cuda')
    valid = torch.ones(1, 7, dtype=torch.bool, device='cuda')
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode('error')
    try:
        enc._window_source(p, q, 'train', ranks, z, valid)
        KSP7ObsEncoder._last_kept(valid[0])
    finally:
        torch.cuda.set_sync_debug_mode(0)


# ----------------------------------------------------------------------------------------------- policy pieces
@pytest.mark.parametrize('device', DEVICES)
def test_max_kept_rank_matches_boolean_index(device):
    g = torch.Generator().manual_seed(1)
    for _ in range(20):
        ranks = torch.cumsum(torch.rand(9, generator=g), 0).to(device)
        valid = (torch.rand(9, generator=g) > 0.6).to(device)
        ref = ranks[valid].max() if valid.any() else ranks.max()
        assert torch.equal(KSP7Policy._max_kept_rank(ranks, valid), ref)
    ranks = torch.arange(1, 6, dtype=torch.float32, device=device)
    assert torch.equal(KSP7Policy._max_kept_rank(ranks, torch.zeros(5, dtype=torch.bool, device=device)), ranks.max())


@pytest.mark.parametrize('device', DEVICES)
def test_monotone_masked_mean_matches_boolean_reference(device):
    g = torch.Generator().manual_seed(2)
    for trial in range(10):
        B = 12
        er = (torch.rand(B, generator=g) * 8).to(device).requires_grad_(True)
        ep = torch.randint(0, 3, (B,), generator=g).to(device)
        t = (torch.rand(B, generator=g) * 200).round().to(device)
        if trial == 0:
            ep = torch.arange(B, device=device)             # no pairs at all
        new = KSP7Policy._monotone(er, ep, t, 20.0)
        g_new = torch.autograd.grad(new[0] + 2 * new[1], er)[0]
        ref = _monotone_ref(er, ep, t, 20.0)
        g_ref = torch.autograd.grad(ref[0] + 2 * ref[1], er)[0]
        for a, b in zip(new, ref):
            assert torch.allclose(a, b, rtol=1e-6, atol=1e-7), (float(a), float(b))
        assert torch.allclose(g_new, g_ref, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize('progress', [0.0, 0.05, 0.2])
def test_flat_start_tensor_sigma_matches_reference(progress):
    pol = _bare_policy()
    g = torch.Generator().manual_seed(3)
    for n_valid in (1, 3, 5, 9):
        ranks = torch.cumsum(torch.ones(9), 0)
        valid = torch.zeros(9, dtype=torch.bool)
        valid[:n_valid] = True
        q = torch.rand(4, 10, generator=g).softmax(1).requires_grad_(True)
        p = torch.rand(4, 10, generator=g).softmax(1).requires_grad_(True)
        t = torch.tensor([0.0, 30.0, 60.0, 100.0])
        T = torch.full((4,), 100.0)
        new = pol._flat_start(q, p, ranks, valid, t, T, progress)
        ref = _flat_start_ref(pol, q, p, ranks, valid, t, T, progress)
        assert torch.allclose(new, ref, rtol=1e-6, atol=1e-7), (float(new), float(ref))
        gn = torch.autograd.grad(new, (q, p))
        gr = torch.autograd.grad(ref, (q, p))
        for a, b in zip(gn, gr):
            assert torch.allclose(a, b, rtol=1e-5, atol=1e-7)


def test_policy_host_step_tracks_buffer_and_resets_on_load():
    pol = object.__new__(KSP7Policy)
    torch.nn.Module.__init__(pol)
    pol.register_buffer('ksp_step', torch.zeros((), dtype=torch.long))
    pol.ksp_total_train_steps = 10
    assert pol.ksp_progress() == 0.0
    pol.load_state_dict({'ksp_step': torch.tensor(5)})
    assert pol._ksp_step_host is None and pol.ksp_progress() == 0.5
    with torch.no_grad():
        pol.ksp_step += 1                                # compute_loss increments both copies
    pol._ksp_step_host += 1
    assert pol.ksp_progress() == 0.6 == float(pol.ksp_step.item()) / 10


def test_encoder_end_to_end_runs_on_both_stages():
    for stage in (1, 2):
        enc = build_encoder(stage)
        enc.train()
        enc.progress = 0.5
        prompt, n = make_prompt()
        comp = enc.compile_prompt(prompt)
        cond, aux = enc.read(make_obs(), comp, actions=torch.randn(3, 16, 10), mode='train')
        assert torch.isfinite(cond).all() and torch.allclose(aux['wt'].sum(1), torch.ones(3), atol=1e-5)
