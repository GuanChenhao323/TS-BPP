"""v9.2 plateau extractor (spec §15.2-15.4): the world trajectory of a demonstration is P_1, T_1, P_2, ..., T_{K-1}, P_K
(P = plateau: the world is still; T = transit: the world changes along a path). Backend-agnostic (numpy for the CPU
tests, torch with autograd on the server), like ksp9.events.

Model: a two-regime chain over chunks with alternating phases, durations >= 1 chunk, the first and the last chunk in a
plateau and at least one transit (K >= 2; spec §1). Per-chunk switch probabilities a = P(P -> T), b = P(T -> P) are
learnable (geometric durations = a hidden semi-Markov chain with geometric duration laws). To get the plateau-INDEX
posterior the chain is run on the expanded left-to-right state space (k, phase), k = 0..Kmax-1:
    P_k -> P_k (1 - a), P_k -> T_k (a), T_k -> T_k (1 - b), T_k -> P_{k+1} (b);   start P_0;   end P_k with k >= 1.
Emissions (no time index / action / proprio): per chunk i the scaled change window
    x_i = [|dw_{i-1}|, |dw_i|, |dw_{i+1}|] / sigma0 (dw_i = w_{i+1} - w_i, ends edge-padded) and the patch-level top-k
    change of dw_i (scaled by its own sigma0),
    e_i^R = log HalfNormal(m_i; sigma_R) + (+/-) r_i / 2,   m_i = min(x_{i-1}, x_i)                 # FABLE-REVIEW
    (a chunk is still if the world did not change on at least one side of it: the first and the last chunk of a
    plateau have one moving neighbour, every transit chunk has two; summing both sides instead shrinks every plateau
    by one chunk at each end and erases 1-2 chunk plateaus),
    sigma_s < sigma_c learnable (log sigma_c = log sigma_s + softplus(u)), r_i = r_max tanh(MLP(x_i)) a BOUNDED
    likelihood-ratio correction initialised to 0 (keeps L_seq = -log p a bounded, proper objective).    # FABLE-REVIEW
sigma0 = median |dw| over the first 2 and last 2 chunk differences (still by definition; detached), floored at
    0.02 x the 90th percentile change of the demo (robot-invisible renders give EXACTLY zero static change, sigma0 = 0);
    scaled changes are soft-saturated x -> x_max tanh(x / x_max), x_max = 30, so that one chunk can never outweigh
    the structural constraints of the chain (NEG).                                                   # FABLE-REVIEW
Outputs: log Z (marginal likelihood), posteriors gamma_i(P_k), gamma_i(T_k), phase posterior q_i(P), plateau existence
E_k = P(K > k), K_soft = E[K], Viterbi path (K_hard), plateau states S_k (posterior means), patch-level S for reg_k,
per-chunk task coordinates tau_i = (k, rho_i) with rho = cumulative arc length inside the transit / its total arc length.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np

from . import xp
from .events import centroid, patch_coords

NEG = -1e9                       # finite "log 0" (torch logaddexp(-inf, -inf) has a NaN gradient); must dominate
                                 # N x the per-chunk emission range (<= 2 x_max^2 / (2 sigma_min^2) + r_max ~ 3.6e5)
X_MAX = 30.0                     # soft saturation of the scaled changes                            # FABLE-REVIEW
EPS = 1e-8


# ------------------------------------------------------------------------------------------------ features
def chunk_changes(W):
    """|w_{i+1} - w_i| for i = 0..N-2 -> (N-1,)."""
    d = W[1:] - W[:-1]
    return xp.sqrt(xp.xsum(d * d, -1) + 1e-12)


def sigma0_of(d, ends: int = 2, floor_rel: float = 0.02, floor_abs: float = 1e-6) -> float:
    """Static scale: median of the first `ends` chunk changes (detached; the demo starts with a static world), floored at floor_rel x the
    90th-percentile change of the demo (robot-invisible renders have EXACTLY zero change on plateaus; the floor makes
    the scaled transit changes ~1 / floor_rel whatever the demo speed).                               # FABLE-REVIEW"""
    dn = np.asarray(xp.to_numpy(d), np.float64).reshape(-1)
    if dn.size == 0:
        return 1.0
    # P1c (results/K9_P1c_plateau_diag.md): the LAST interval is a changing one in 78-97 % of the demos (the demo ends
    # while the released object is still settling), so only the FIRST `ends` chunks calibrate the static scale
    # (the world is static before the arm reaches anything).                                 # Fable 2026-10-15
    sel = dn[:ends] if dn.size > ends else dn
    return float(max(np.median(sel), floor_rel * float(np.percentile(dn, 90)), floor_abs))


def saturate(x, x_max: float = X_MAX):
    """Soft clip x_max tanh(x / x_max): identity for small x, bounded by x_max."""
    return x_max * xp.tanh(x / x_max)


def _window_index(n: int, offset: int) -> np.ndarray:
    """Index into the (n-1,) change array of dw_{i+offset} for chunks i = 0..n-1, edge-padded."""
    return np.clip(np.arange(n) + offset, 0, max(n - 2, 0))


def window_features(W, Wp=None, topk: int = 8, sigma0: Optional[float] = None, ends: int = 2,
                    floor_rel: float = 0.02, x_max: float = X_MAX):
    """-> dict(x (N, 3 [+ topk]) scaled features, adj (N, 1) min of the two adjacent scaled changes, d (N-1,), sigma0).
    sigma0 = max(median |dw| of the first / last `ends` chunks, floor_rel x p90 |dw|) (spec §15.6.2)."""
    n = int(W.shape[0])
    if n < 2:                                                                  # one chunk: no change at all
        return dict(x=xp.zeros_like_shape((n, 3 + (topk or 0)), W), adj=xp.zeros_like_shape((n, 1), W),
                    d=xp.zeros_like_shape((0,), W), sigma0=1.0)
    d = chunk_changes(W)
    s0 = sigma0_of(d, ends, floor_rel) if sigma0 is None else float(sigma0)
    ds = saturate(d / s0, x_max)
    cols = [ds[_window_index(n, o)] for o in (-1, 0, 1)]
    x = xp.stack(cols, -1)
    adj = xp.where(cols[0] < cols[1], cols[0], cols[1])[:, None]            # (N, 1) min of the adjacent changes
    s1 = None
    if topk and Wp is not None:
        pc = xp.sqrt(xp.xsum((Wp[1:] - Wp[:-1]) ** 2, -1) + 1e-12)            # (N-1, P)
        tk = xp.topk_values(pc, topk, -1)
        s1 = sigma0_of(xp.xmean(tk, -1), ends, floor_rel)
        x = xp.concat([x, saturate(tk[_window_index(n, 0)] / s1, x_max)], -1)
    elif topk:
        x = xp.concat([x, xp.zeros_like_shape((n, topk), W)], -1)
    return dict(x=x, adj=adj, d=d, sigma0=s0, sigma1=s1)


def online_features(w_t, w_prev, sigma0: float, Wp_t=None, Wp_prev=None, sigma1: Optional[float] = None,
                    topk: int = 8, x_max: float = X_MAX):
    """Spec §15.11 online phase: the emission features of a CURRENT row from its last-chunk change only,
    d = |w_t - w_{t - 1 chunk}| / sigma0 (sigma0 = the prompt's), the missing neighbours padded with the same value
    (x = [d, d, d], adjacent statistic d), plus the patch top-k change scaled by the prompt's sigma1.
    w_t, w_prev (B, d); Wp_t, Wp_prev (B, P, c) or None. -> dict(x (B, 3 [+ topk]), adj (B, 1))."""
    d = xp.sqrt(xp.xsum((w_t - w_prev) ** 2, -1) + 1e-12)
    ds = saturate(d / float(sigma0), x_max)
    x = xp.stack([ds, ds, ds], -1)
    if topk:
        if Wp_t is not None and Wp_prev is not None and sigma1:
            pc = xp.sqrt(xp.xsum((Wp_t - Wp_prev) ** 2, -1) + 1e-12)
            x = xp.concat([x, saturate(xp.topk_values(pc, topk, -1) / float(sigma1), x_max)], -1)
        else:
            x = xp.concat([x, xp.zeros_like_shape((int(ds.shape[0]), topk), ds)], -1)
    return dict(x=x, adj=ds[:, None])


def online_static_gaussian(w_t, w_prev, sigma0: float, log_sig_s: float, log_sig_c: float) -> np.ndarray:
    """Online phase with the Gaussian emission only (no residual MLP; numpy reference / tests): static iff
    e^P > e^T on the last-chunk change."""
    f = online_features(np.asarray(w_t, np.float64), np.asarray(w_prev, np.float64), sigma0, topk=0)
    eP, eT = gaussian_emissions(f['adj'], log_sig_s, log_sig_c)
    return np.asarray(eP > eT)


def gaussian_emissions(adj, log_sig_s, log_sig_c):
    """Half-normal log-densities of the adjacent-change statistic (N, m) under each regime -> (eP (N,), eT (N,))."""
    c = 0.5 * math.log(2.0 / math.pi)
    eP = xp.xsum(c - log_sig_s - adj ** 2 / (2.0 * xp.exp(2.0 * log_sig_s)), -1)
    eT = xp.xsum(c - log_sig_c - adj ** 2 / (2.0 * xp.exp(2.0 * log_sig_c)), -1)
    return eP, eT


# ------------------------------------------------------------------------------------------------ chain
def kmax_for(n: int) -> int:
    """Plateaus need >= 1 chunk each and transits >= 1 chunk: at most ceil(N / 2) plateaus."""
    return max(1, (int(n) + 1) // 2)


def _switch(logit_pt, logit_tp):
    return (xp.log_sigmoid(logit_pt), xp.log_sigmoid(-logit_pt), xp.log_sigmoid(logit_tp), xp.log_sigmoid(-logit_tp))


def _shift_right(v, fill):
    """[fill, v_0, ..., v_{K-2}]."""
    return xp.concat([fill, v[:-1]])


def forward(eP, eT, logit_pt, logit_tp, min_plateaus: int = 2):
    """Forward pass on the expanded chain. -> dict(aP (N, K), aT (N, K), logZ, final (K,) log P(end in P_k))."""
    n = int(eP.shape[0])
    K = kmax_for(n)
    la, l1a, lb, l1b = _switch(logit_pt, logit_tp)
    neg = xp.zeros_like_shape((K,), eP) + NEG
    negs = neg[:1]
    aP = [xp.concat([eP[:1], neg[1:]])]
    aT = [neg]
    for i in range(1, n):
        p_prev, t_prev = aP[-1], aT[-1]
        aP.append(eP[i] + xp.logaddexp(p_prev + l1a, _shift_right(t_prev, negs) + lb))
        aT.append(eT[i] + xp.logaddexp(t_prev + l1b, p_prev + la))
    AP, AT = xp.stack(aP, 0), xp.stack(aT, 0)
    okmask = xp.asarray_like(np.where(np.arange(K) >= (min_plateaus - 1), 0.0, NEG), AP[-1])
    final = AP[-1] + okmask
    logZ = xp.logsumexp(final, 0)
    return dict(aP=AP, aT=AT, logZ=logZ, final=final, K=K)


def backward(eP, eT, logit_pt, logit_tp, min_plateaus: int = 2):
    n = int(eP.shape[0])
    K = kmax_for(n)
    la, l1a, lb, l1b = _switch(logit_pt, logit_tp)
    neg = xp.zeros_like_shape((K,), eP) + NEG
    ok = xp.asarray_like((np.arange(K) >= (min_plateaus - 1)).astype(np.float64), eP)
    bP = [ok * 0.0 + (1.0 - ok) * NEG]
    bT = [neg]
    for i in range(n - 2, -1, -1):
        p_next, t_next = bP[-1], bT[-1]
        p_next_shift = xp.concat([p_next[1:], neg[:1]])                         # P_{k+1}
        bP.append(xp.logaddexp(l1a + eP[i + 1] + p_next, la + eT[i + 1] + t_next))
        bT.append(xp.logaddexp(l1b + eT[i + 1] + t_next, lb + eP[i + 1] + p_next_shift))
    return dict(bP=xp.stack(bP[::-1], 0), bT=xp.stack(bT[::-1], 0))


def posteriors(eP, eT, logit_pt, logit_tp, min_plateaus: int = 2) -> Dict:
    """Forward-backward: gamma_P (N, K), gamma_T (N, K), q_P (N,), existence E (K,) = P(K > k), K_soft, logZ."""
    f = forward(eP, eT, logit_pt, logit_tp, min_plateaus)
    b = backward(eP, eT, logit_pt, logit_tp, min_plateaus)
    gP = xp.exp(f['aP'] + b['bP'] - f['logZ'])
    gT = xp.exp(f['aT'] + b['bT'] - f['logZ'])
    pend = xp.exp(f['final'] - f['logZ'])                                     # P(end in P_k)
    E = xp.xsum(pend) - xp.cumsum(pend, 0) + pend                             # E_k = sum_{k' >= k} P(end in P_k')
    return dict(gP=gP, gT=gT, qP=xp.xsum(gP, 1), E=E, K_soft=xp.xsum(E), logZ=f['logZ'], pend=pend, K=f['K'])


def viterbi(eP, eT, logit_pt, logit_tp, min_plateaus: int = 2):
    """Most likely path -> (phase (N,) 0 = P / 1 = T, k (N,) plateau index of the segment, K_hard)."""
    eP, eT = np.asarray(xp.to_numpy(eP), np.float64), np.asarray(xp.to_numpy(eT), np.float64)
    la, l1a, lb, l1b = (float(np.asarray(xp.to_numpy(v))) for v in _switch(
        np.asarray(xp.to_numpy(logit_pt), np.float64), np.asarray(xp.to_numpy(logit_tp), np.float64)))
    n = len(eP)
    K = kmax_for(n)
    vP = np.full((n, K), NEG)
    vT = np.full((n, K), NEG)
    bpP = np.zeros((n, K), np.int8)        # 0: from P_k, 1: from T_{k-1}
    bpT = np.zeros((n, K), np.int8)        # 0: from T_k, 1: from P_k
    vP[0, 0] = eP[0]
    for i in range(1, n):
        stay = vP[i - 1] + l1a
        enter = np.concatenate([[NEG], vT[i - 1, :-1]]) + lb
        bpP[i] = enter > stay
        vP[i] = eP[i] + np.maximum(stay, enter)
        stay_t = vT[i - 1] + l1b
        leave = vP[i - 1] + la
        bpT[i] = leave > stay_t
        vT[i] = eT[i] + np.maximum(stay_t, leave)
    last = vP[-1].copy()
    last[:max(0, min_plateaus - 1)] = -np.inf
    k = int(np.argmax(last))
    phase = np.zeros(n, np.int64)
    kk = np.zeros(n, np.int64)
    ph = 0
    for i in range(n - 1, -1, -1):
        phase[i], kk[i] = ph, k
        if i == 0:
            break
        if ph == 0:
            if bpP[i, k]:
                ph, k = 1, k - 1
        else:
            if bpT[i, k]:
                ph = 0
    return phase, kk, int(kk[-1]) + 1


# ------------------------------------------------------------------------------------------------ descriptors
def plateau_states(W, gP, Wp=None, eps: float = EPS):
    """S (K, d) = posterior-weighted means of the plateau chunks; Sp (K, P, dp) the same on patch features."""
    w = gP / (xp.xsum(gP, 0, keepdims=True) + eps)                           # (N, K)
    if xp.is_torch(W):                      # posteriors come from the float32 emission MLP; W may be float64
        w = w.to(W.dtype)
    S = xp.transpose(w) @ W
    if Wp is not None and xp.is_torch(Wp):
        Sp = xp.einsum('nk,npd->kpd', w.to(Wp.dtype), Wp)
    else:
        Sp = xp.einsum('nk,npd->kpd', w, Wp) if Wp is not None else None
    return S, Sp


def edges_from_path(phase: np.ndarray) -> np.ndarray:
    """Chunk indices where the phase changes (the first chunk of every new segment): plateau ends (P -> T) and
    plateau starts (T -> P)."""
    ph = np.asarray(phase)
    return (np.flatnonzero(ph[1:] != ph[:-1]) + 1).astype(np.int64)


def transit_rho(W, phase: np.ndarray, kk: np.ndarray) -> np.ndarray:
    """rho_i = arc length from the end of the previous plateau to chunk i / total arc length of the transit (to the
    first chunk of the next plateau); plateau chunks 0. Arc length on |w_{j+1} - w_j| (pass detached / fixed features).
    Duplicated chunks (pauses) add zero length; resampling along the same path keeps the fraction."""
    Wn = np.asarray(xp.to_numpy(W), np.float64)
    d = np.linalg.norm(Wn[1:] - Wn[:-1], axis=-1)
    n = len(Wn)
    rho = np.zeros(n)
    ph = np.asarray(phase)
    i = 0
    while i < n:
        if ph[i] == 1:
            s = i
            while i < n and ph[i] == 1:
                i += 1
            e = i - 1                                                     # transit chunks s..e, next plateau at e + 1
            lo, hi = max(s - 1, 0), min(e + 1, n - 1)
            total = d[lo:hi].sum()
            for j in range(s, e + 1):
                cum = d[lo:j].sum()
                rho[j] = cum / total if total > 0 else (j - s + 1) / (e - s + 2)
        else:
            i += 1
    return rho


def extract(W, emissions: Dict, logit_pt, logit_tp, *, Wp=None, coords=None, Wfix=None, min_plateaus: int = 2,
            descriptor_slots: str = 'viterbi') -> Dict:
    """Full plateau extraction on one prompt. emissions = dict(eP, eT) (N,). Wfix: features for the arc length
    (default W, detached). Returns an event dict compatible with the policy / matching (events.extract keys):
        k (N,) hard segment index (plateau k and its outgoing transit share k), rho (N,), K_hard, K_soft,
        m (N, Kd) soft membership gamma_P + gamma_T, pre (Kd, d) = S_k, post = S_{k+1} (last: S_K), reg (Kd, 2),
        exist (Kd,) = P(K > k), qP (N,), phase (N,), edges, logZ, sigma0-independent;
        p (N,) = k + rho, the continuous task coordinate (numpy; spec §15.9.1).
    Kd = K_hard slots (Viterbi), the slot set used by matching and localisation."""
    eP, eT = emissions['eP'], emissions['eT']
    min_plateaus = min(int(min_plateaus), kmax_for(int(eP.shape[0])))       # 1-2 chunk prompts: a single plateau
    post = posteriors(eP, eT, logit_pt, logit_tp, min_plateaus)
    phase, kk, K_hard = viterbi(eP, eT, logit_pt, logit_tp, min_plateaus)
    Kd = K_hard
    gP, gT = post['gP'][:, :Kd], post['gT'][:, :Kd]
    S, Sp = plateau_states(W, gP, Wp)
    if Kd > 1:
        S_next = xp.concat([S[1:], S[-1:]])
    else:
        S_next = S
    if Sp is not None:
        Sp_next = xp.concat([Sp[1:], Sp[-1:]]) if Kd > 1 else Sp
        mag = xp.sqrt(xp.xsum((Sp_next - Sp) ** 2, -1) + 1e-12)
        if coords is None:
            coords = patch_coords(int(round(math.sqrt(Wp.shape[1]))), W)
        reg = centroid(mag, coords)
    else:
        reg = xp.zeros_like_shape((Kd, 2), W) + 0.5
    rho_np = transit_rho(xp.detach(W) if Wfix is None else Wfix, phase, kk)
    m = gP + gT
    m = m / (xp.xsum(m, 1, keepdims=True) + EPS)
    return dict(k=kk, phase=phase, rho=xp.asarray_like(rho_np, W), p=(kk + rho_np).astype(np.float64),
                K_hard=K_hard, K_soft=post['K_soft'], m=m,
                pre=S, post=S_next, reg=reg, exist=post['E'][:Kd], qP=post['qP'], logZ=post['logZ'],
                edges=edges_from_path(phase), kmax=Kd, gP=gP, gT=gT)


def pause_plateaus(phase, kk, static_mask, K: int, frac: float = 0.5) -> np.ndarray:
    """(K,) bool: Viterbi plateaus whose chunks are >= frac inserted pause chunks (spec §15.6.1: no unmatched
    penalty in L_inv - a pause in mid transit is a genuine still state without a counterpart in D')."""
    ph, k = np.asarray(phase), np.asarray(kk)
    st = np.asarray(xp.to_numpy(static_mask)).astype(bool).reshape(-1) if static_mask is not None else None
    out = np.zeros(int(K), bool)
    if st is None or not st.any() or len(st) != len(ph):
        return out
    for j in range(int(K)):
        sel = (ph == 0) & (k == j)
        if sel.any():
            out[j] = st[sel].mean() >= frac
    return out


def static_loss(qP, static_mask) -> object:
    """L_static = mean BCE(q_i(P), 1) over the chunks the pause augmentation inserted (0 when there are none)."""
    msk = np.asarray(xp.to_numpy(static_mask)).astype(bool).reshape(-1)
    if not msk.any():
        return xp.xsum(qP) * 0.0
    idx = np.flatnonzero(msk)
    q = qP[idx] if not xp.is_torch(qP) else qP[xp.torch.as_tensor(idx, device=qP.device)]
    return xp.xmean(-xp.log(xp.clip(q, 1e-6, 1.0)))


# ------------------------------------------------------------------------------------------------ torch module
try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover
    torch = None


if torch is not None:

    class PlateauEmission(nn.Module):
        """Learnable part of the plateau model: sigma_s < sigma_c, the two switch logits and the bounded residual
        likelihood-ratio MLP (zero-initialised)."""

        def __init__(self, n_features: int, hidden: int = 64, log_sig_s: float = 0.0, log_ratio: float = math.log(4.0),
                     p_pt: float = 0.2, p_tp: float = 0.3, r_max: float = 2.0, log_sig_min: float = math.log(0.05)):
            super().__init__()
            self.log_sig_s = nn.Parameter(torch.tensor(float(log_sig_s)))
            # log sigma_c = log sigma_s + softplus(u), softplus(u) = log_ratio at init
            self.u = nn.Parameter(torch.tensor(float(math.log(math.expm1(log_ratio)))))
            self.logit_pt = nn.Parameter(torch.tensor(float(math.log(p_pt / (1 - p_pt)))))
            self.logit_tp = nn.Parameter(torch.tensor(float(math.log(p_tp / (1 - p_tp)))))
            self.mlp = nn.Sequential(nn.Linear(n_features, hidden), nn.GELU(), nn.Linear(hidden, 1))
            with torch.no_grad():
                self.mlp[-1].weight.zero_()
                self.mlp[-1].bias.zero_()
            self.r_max, self.log_sig_min = float(r_max), float(log_sig_min)

        def sigmas(self):
            ls = self.log_sig_s.clamp_min(self.log_sig_min)
            return ls, ls + torch.nn.functional.softplus(self.u)

        def forward(self, feats: Dict):
            ls, lc = self.sigmas()
            eP, eT = gaussian_emissions(feats['adj'].float(), ls, lc)
            r = self.r_max * torch.tanh(self.mlp(feats['x'].float().to(self.mlp[0].weight.dtype)).squeeze(-1).float())
            return dict(eP=eP + 0.5 * r, eT=eT - 0.5 * r)


__all__ = ['NEG', 'X_MAX', 'chunk_changes', 'sigma0_of', 'saturate', 'window_features', 'gaussian_emissions', 'kmax_for', 'forward',
           'backward', 'posteriors', 'viterbi', 'plateau_states', 'edges_from_path', 'transit_rho', 'extract',
           'static_loss', 'pause_plateaus', 'online_features', 'online_static_gaussian', 'PlateauEmission']
