"""Event extractor (v9 spec §3): boundary gates -> soft count -> membership -> (pre, post, reg) descriptors ->
projection rho -> L_rec, L_gate. Backend-agnostic (numpy for the CPU tests, torch with autograd on the server).

Conventions (0-based in code, the spec is 1-based):
    * N prompt chunks with world vectors W (N, d). One gate g_j per ADJACENT pair (chunk j, chunk j+1), j = 0..N-2.
    * soft count c_i = sum_{j<i} g_j ("number of gates before chunk i"); event index of chunk i = c_i (0-based).
    * The demo start and end are event boundaries by construction (event 0 starts at chunk 0, the last event ends at
      chunk N-1). K >= 2 by construction: the last gate g_{N-2} is forced open, i.e. the final chunk (the demo's end
      state) is its own terminal event.                                    # FABLE-REVIEW (spec §3.1 index reading)
      K = 1 + sum_j g_j.
    * membership m (N, Kmax) = softmax_k(-(c_i - k)^2 / sigma_m^2); hard (inference) = one-hot(c_i).
    * pre_k / post_k: membership-weighted averages biased to the earliest / latest members (softmax over i of
      log m_k(i) -/+ i / tau_s), reg_k = centroid of |post_k - pre_k| on the patch grid.
    * rho_ik = clip(<w_i - pre_k, post_k - pre_k> / |post_k - pre_k|^2, 0, 1); rho_i = sum_k m_k(i) rho_ik.
Inputs are world vectors only (no time index, proprioception, actions or simulator state): the chunk ORDER is the only
positional information, as the spec requires (gates see adjacent pairs; pre/post use the order within an event).
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from . import xp

EPS = 1e-8


# ------------------------------------------------------------------------------------------------ gates
def hard_concrete_np(log_alpha, beta, gamma, zeta, stochastic, rng=None):
    """numpy mirror of ksp.model.key_state_encoder.hard_concrete (that module imports torch + BPP)."""
    la = np.asarray(log_alpha, dtype=np.float64)
    if stochastic:
        rng = np.random.default_rng() if rng is None else rng
        u = np.clip(rng.random(la.shape), 1e-6, 1.0 - 1e-6)
        s = 1.0 / (1.0 + np.exp(-(np.log(u) - np.log1p(-u) + la) / beta))
    else:
        s = 1.0 / (1.0 + np.exp(-la))
    return np.clip(s * (zeta - gamma) + gamma, 0.0, 1.0)


def expected_l0_any(log_alpha, beta, gamma, zeta):
    """P(gate != 0) of the hard-concrete gate (same formula as ksp.model.key_state_encoder.expected_l0)."""
    return xp.sigmoid(log_alpha - beta * math.log(-gamma / zeta))


def gate_values(log_alpha, *, stochastic: bool, beta: float, gamma: float, zeta: float, rng=None):
    """Training: stochastic hard-concrete samples in [0, 1]. Inference: 1[sigma(l) > 0.5] (spec §3.1)."""
    if xp.is_torch(log_alpha):
        if stochastic:
            from ksp.model.key_state_encoder import hard_concrete    # reuse (server: torch + BPP present)
            return hard_concrete(log_alpha, beta, gamma, zeta, stochastic=True)
        return (log_alpha > 0).to(log_alpha.dtype)
    if stochastic:
        return hard_concrete_np(log_alpha, beta, gamma, zeta, True, rng)
    return (np.asarray(log_alpha) > 0).astype(np.float64)


def force_gates(g, force_last: bool = True):
    """Force the last pair gate open (K >= 2). g: (N-1,). Returns a new array (graph-safe for torch)."""
    n = g.shape[0]
    if not force_last or n == 0:
        return g
    one = xp.ones_like_shape((1,), g)
    return xp.concat([g[:n - 1], one])


def soft_count(g):
    """c (N,) with c_0 = 0, c_i = sum_{j<i} g_j."""
    zero = xp.zeros_like_shape((1,), g)
    return xp.concat([zero, xp.cumsum(g, 0)])


def membership(c, kmax: int, sigma_m: float = 0.5, hard: bool = False):
    """-> (m (N, kmax), log m). hard: one-hot of round(c) (inference with 0/1 gates)."""
    k = xp.arange_like(kmax, c)
    if hard:
        if xp.is_torch(c):
            idx = xp.torch.floor(c.detach() + 0.5).clamp(0, kmax - 1).long()
            m = xp.torch.nn.functional.one_hot(idx, kmax).to(c.dtype)
        else:
            m = np.eye(kmax)[np.clip(np.floor(np.asarray(c) + 0.5), 0, kmax - 1).astype(np.int64)]
        logm = xp.log(xp.clip(m, 1e-30, 1.0))
        return m, logm
    logits = -((c[:, None] - k[None, :]) ** 2) / (sigma_m ** 2)
    logm = xp.log_softmax(logits, 1)
    return xp.exp(logm), logm


def kmax_for(c, hard: bool = False) -> int:
    """Number of event slots: round(c_{N-1}) + 1 (= K of the rounded structure), bounded by N. Soft memberships of
    a further slot are < 0.5 of a chunk by construction and are dropped (the slot set must equal the hard K that the
    matching / localisation targets use)."""
    n = int(c.shape[0])
    last = float(xp.to_numpy(c)[-1]) if n else 0.0
    return max(1, min(n, int(math.floor(last + 0.5)) + 1))


# ------------------------------------------------------------------------------------------------ descriptors
def boundary_weights(logm, tau_s: float, mode: str = 'rank'):
    """U, V (K, N): weights of the earliest / latest members of event k (pre_k = U W, post_k = V W).

    mode 'spec' (literal §3.2): softmax_i(log m_k(i) -/+ i / tau_s).
    mode 'rank' (default)                                                                        # FABLE-REVIEW
        softmax_i(2 log m_k(i) - r_k(i) / tau_s), r_k(i) = sum_{j<i} m_k(j) (event-k members BEFORE i; for V the
        members after i). Reason: with sigma_m = 0.5 every chunk of an adjacent event keeps membership ~0.018, and
        the absolute index term e^{+-i/tau_s} grows without bound across it, so in 'spec' mode pre_k is dominated by
        the START of event k-1 once that event is longer than ~8 chunks (and post_k by the END of event k+1).
        Counting rank inside the event and squaring the membership keeps the weights on event k (leakage < 1 %)
        and equals 'spec' for hard memberships of a single segment."""
    lt = xp.transpose(logm)                                           # (K, N)
    if mode == 'spec':
        n = logm.shape[0]
        i = xp.arange_like(n, logm)
        return xp.softmax(lt - i[None, :] / tau_s, 1), xp.softmax(lt + i[None, :] / tau_s, 1)
    if mode != 'rank':
        raise ValueError(f'unknown descriptor mode {mode}')
    m = xp.exp(lt)
    before = xp.cumsum(m, 1) - m                                      # members strictly before i
    after = xp.xsum(m, 1, keepdims=True) - xp.cumsum(m, 1)            # members strictly after i
    U = xp.softmax(2.0 * lt - before / tau_s, 1)
    V = xp.softmax(2.0 * lt - after / tau_s, 1)
    return U, V


def patch_coords(grid: int, like=None):
    """(grid*grid, 2) patch-centre coordinates in [0, 1]^2 (x = column, y = row), row-major."""
    r, cidx = np.meshgrid(np.arange(grid), np.arange(grid), indexing='ij')
    xy = np.stack([(cidx.reshape(-1) + 0.5) / grid, (r.reshape(-1) + 0.5) / grid], axis=1)
    return xy if like is None else xp.asarray_like(xy, like)


def centroid(mag, coords, eps: float = 1e-6):
    """mag (K, P) >= 0, coords (P, 2) -> (K, 2) magnitude-weighted centroid; (0.5, 0.5) when mag ~ 0."""
    num = mag @ coords + eps * 0.5
    den = xp.xsum(mag, 1, keepdims=True) + eps
    return num / den


def descriptors(W, logm, tau_s: float = 2.0, Wp=None, coords=None, mode: str = 'rank'):
    """W (N, d), logm (N, K) -> dict(pre (K, d), post (K, d), reg (K, 2), mass (K,), U, V).
    Wp (N, P, dp) patch-level world features for reg_k (centroid of |post^patch - pre^patch|); without Wp reg = 0.5."""
    U, V = boundary_weights(logm, tau_s, mode)
    pre, post = U @ W, V @ W
    mass = xp.xsum(xp.exp(logm), 0)
    if Wp is not None:
        prep = xp.einsum('kn,npd->kpd', U, Wp)
        postp = xp.einsum('kn,npd->kpd', V, Wp)
        mag = xp.sqrt(xp.xsum((postp - prep) ** 2, -1) + 1e-12)        # (K, P)
        if coords is None:
            g = int(round(math.sqrt(Wp.shape[1])))
            coords = patch_coords(g, W)
        reg = centroid(mag, coords)
    else:
        reg = xp.zeros_like_shape((pre.shape[0], 2), W) + 0.5
    return dict(pre=pre, post=post, reg=reg, mass=mass, U=U, V=V)


def projection(W, pre, post, eps: float = EPS):
    """rho_ik (N, K) = clip(<w_i - pre_k, post_k - pre_k> / |post_k - pre_k|^2, 0, 1). A zero-length event (pre =
    post, e.g. the single-chunk terminal event) has rho = 0 by the formula (numerator 0)."""
    delta = post - pre                                                 # (K, d)
    num = xp.xsum((W[:, None, :] - pre[None, :, :]) * delta[None, :, :], -1)
    den = xp.xsum(delta * delta, -1) + eps
    return xp.clip(num / den[None, :], 0.0, 1.0)


def reconstruction(m, rho_ik, pre, post):
    """sum_k m_k(i) [(1 - rho_ik) pre_k + rho_ik post_k] -> (N, d)."""
    return (m * (1.0 - rho_ik)) @ pre + (m * rho_ik) @ post


def recon_loss(W, m, rho_ik, pre, post, normalize: str = 'variance', target=None):
    """L_rec = (1/N) sum_i |w_i - recon_i|^2; 'variance' divides by the prompt's (detached) mean squared deviation
    from its mean, so the loss is scale-free (1 - R^2 of the event model).               # FABLE-REVIEW
    target: the reconstruction target (default W). v9.1 passes W.detach(): the target cannot be reshaped by its own
    gradient; the reconstruction (pre / post / rho, built from W) keeps its gradient."""
    tgt = W if target is None else target
    err = xp.xmean(xp.xsum((tgt - reconstruction(m, rho_ik, pre, post)) ** 2, -1))
    if normalize == 'variance':
        var = xp.detach(xp.xmean(xp.xsum((W - xp.xmean(W, 0, keepdims=True)) ** 2, -1)))
        return err / (var + 1e-6)
    if normalize in (None, 'none'):
        return err
    raise ValueError(f'unknown rec_normalize {normalize}')


def gate_loss(log_alpha_free, lambda_g: float, beta: float, gamma: float, zeta: float):
    """L_gate = lambda_g sum_i E[L0](l_i) over the LEARNED gates (forced gates excluded)."""
    if log_alpha_free.shape[0] == 0:
        return xp.xsum(log_alpha_free) * 0.0
    return lambda_g * xp.xsum(expected_l0_any(log_alpha_free, beta, gamma, zeta))


# ------------------------------------------------------------------------------------------------ gate inputs
def gate_features(W, Wp=None, topk: int = 8):
    """Per adjacent pair (i, i+1): [w_i, w_{i+1}, w_{i+1} - w_i, |w_{i+1} - w_i|, top-k |patch change|] (spec §3.1).
    -> (N-1, 3d + 1 + topk). No time index, actions or proprioception."""
    a, b = W[:-1], W[1:]
    d = b - a
    nd = xp.sqrt(xp.xsum(d * d, -1, keepdims=True) + 1e-12)
    parts = [a, b, d, nd]
    if topk:
        if Wp is None:
            parts.append(xp.zeros_like_shape((a.shape[0], topk), W))
        else:
            ch = xp.sqrt(xp.xsum((Wp[1:] - Wp[:-1]) ** 2, -1) + 1e-12)          # (N-1, P)
            tk = xp.topk_values(ch, topk, -1)
            if tk.shape[-1] < topk:
                tk = xp.concat([tk, xp.zeros_like_shape((tk.shape[0], topk - tk.shape[-1]), W)], -1)
            parts.append(tk)
    return xp.concat(parts, -1)


# ------------------------------------------------------------------------------------------------ extractor
def extract(W, log_alpha, *, stochastic: bool, cfg: dict, Wp=None, coords=None, rng=None, hard: Optional[bool] = None):
    """Full extractor on one prompt. W (N, d), log_alpha (N-1,) gate logits.
    hard: one-hot membership (default: not stochastic, i.e. inference). Returns a dict with g (N-1,), c (N,),
    m (N, K), logm, pre, post, reg, mass (K,), rho_ik (N, K), rho (N,), k (N,) hard event index, K_soft, K_hard,
    l_gate (on the learned gates), kmax."""
    n = int(W.shape[0])
    beta, gamma, zeta = float(cfg['gate_beta']), float(cfg['gate_gamma']), float(cfg['gate_zeta'])
    if hard is None:
        hard = not stochastic
    if n >= 2:
        g = gate_values(log_alpha, stochastic=stochastic, beta=beta, gamma=gamma, zeta=zeta, rng=rng)
        g = force_gates(g, bool(cfg.get('force_last_gate', True)))
        free = log_alpha[:n - 2] if cfg.get('force_last_gate', True) else log_alpha
    else:
        g = log_alpha[:0] if log_alpha is not None else xp.zeros_like_shape((0,), W)
        free = g
    c = soft_count(g)
    kmax = kmax_for(c)
    m, logm = membership(c, kmax, float(cfg.get('sigma_m', 0.5)), hard=hard)
    if not hard:
        # renormalise over the kept slots (softmax already sums to 1 over 0..kmax-1; kept for clarity / safety)
        logm = logm - xp.logsumexp(logm, 1, keepdims=True)
        m = xp.exp(logm)
    desc = descriptors(W, logm, float(cfg.get('tau_s', 2.0)), Wp=Wp, coords=coords,
                       mode=str(cfg.get('descriptor_mode', 'rank')))
    rho_ik = projection(W, desc['pre'], desc['post'])
    rho = xp.xsum(m * rho_ik, 1)
    k_hard = np.clip(np.floor(xp.to_numpy(c) + 0.5), 0, kmax - 1).astype(np.int64)
    K_hard = kmax if n else 0
    K_soft = 1.0 + xp.xsum(g)
    out = dict(g=g, c=c, m=m, logm=logm, rho_ik=rho_ik, rho=rho, k=k_hard, K_hard=K_hard, K_soft=K_soft, kmax=kmax,
               l_gate=gate_loss(free, float(cfg.get('lambda_g', 0.01)), beta, gamma, zeta), free_logits=free)
    out.update(desc)
    return out


def active_events(ev, threshold: float = 0.05) -> np.ndarray:
    """Indices of event slots with membership mass > threshold (detached)."""
    return np.flatnonzero(xp.to_numpy(ev['mass']) > threshold)


def existence(ev):
    """Soft existence weight of every event slot: clip(mass, 0, 1) (differentiable through the gates)."""
    return xp.clip(ev['mass'], 0.0, 1.0)


def boundaries(ev, exclude_forced: bool = True) -> np.ndarray:
    """Start chunks of events 1..K-1 (chunk indices i + 1 of open gates i); the forced terminal boundary is excluded
    by default (it is not a discovered event)."""
    g = xp.to_numpy(ev['g'])
    idx = np.flatnonzero(g > 0.5) + 1
    if exclude_forced and len(g):
        idx = idx[idx != len(g)]
    return idx


__all__ = ['hard_concrete_np', 'expected_l0_any', 'gate_values', 'force_gates', 'soft_count', 'membership',
           'kmax_for', 'boundary_weights', 'patch_coords', 'centroid', 'descriptors', 'projection', 'reconstruction',
           'recon_loss', 'gate_loss', 'gate_features', 'extract', 'active_events', 'existence', 'boundaries']
