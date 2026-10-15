"""Stateless localisation (v9 spec §2b.3-5, §4, §6): effect comparator s_k = f(w_t, e_k), first-unmet-event posterior
pi_t, k* = argmax, rho_t = projection of w_t on e_k*, test-time EMA(3) of s_k, task-coordinate distance d(tau_i, tau_t)
and the logit bias -beta d; comparator targets for L_loc. Backend-agnostic except the torch modules at the bottom.

The comparator sees ONLY the current world vector and the event descriptors (no time index, history or proprio).

pi_t(k) = prod_{j<k} s_j (1 - s_k) for k < K-1 and pi_t(K-1) = prod_{j<K-1} s_j: the last event is absorbing (it is the
demo's terminal state, forced by construction), so pi sums to exactly 1.                       # FABLE-REVIEW
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from . import xp
from .config import ema_alpha
from .events import projection


# ------------------------------------------------------------------------------------------------ localisation
def first_unmet(s):
    """s (B, K) in [0, 1] -> pi (B, K), sums to 1 (absorbing last event)."""
    B, K = s.shape
    one = xp.ones_like_shape((B, 1), s)
    prev = xp.concat([one, xp.cumprod(s[:, :-1], 1)], 1) if K > 1 else one       # prod_{j<k} s_j
    if K == 1:
        return one
    pi_head = prev[:, :-1] * (1.0 - s[:, :-1])
    return xp.concat([pi_head, prev[:, -1:]], 1)


def localize(w_t, s, pre, post):
    """w_t (B, d), s (B, K), pre/post (K, d) -> dict(pi (B, K), k_star (B,) int, rho_t (B,))."""
    pi = first_unmet(s)
    k_star = xp.to_numpy(xp.argmax(pi, 1)).astype(np.int64)
    rho_all = projection(w_t, pre, post)                                         # (B, K)
    idx = np.arange(len(k_star))
    if xp.is_torch(rho_all):
        kk = xp.torch.as_tensor(k_star, device=rho_all.device)
        rho_t = rho_all[xp.torch.as_tensor(idx, device=rho_all.device), kk]
    else:
        rho_t = rho_all[idx, k_star]
    return dict(pi=pi, k_star=k_star, rho_t=rho_t, rho_all=rho_all)


class EffectEMA:
    """Test-time smoothing of s_k over control cycles: s <- alpha s_new + (1 - alpha) s (alpha = 2 / (span + 1)).
    Reset per episode (and whenever the prompt / K changes). No other memory."""

    def __init__(self, span: int = 3):
        self.alpha = ema_alpha(span)
        self.state = None

    def reset(self):
        self.state = None

    def __call__(self, s):
        if self.state is None or tuple(self.state.shape) != tuple(s.shape):
            self.state = s
        else:
            self.state = self.alpha * s + (1.0 - self.alpha) * self.state
        return self.state


# ------------------------------------------------------------------------------------------------ distance / bias
def task_distance(k_i, rho_i, k_star, rho_t, a: float = 1.0, b: float = 0.5):
    """d(tau_i, tau_t) = a |k(i) - k*| + b |rho_i - rho_t| 1[k(i) = k*]. k_i (N,), rho_i (N,), k_star (B,), rho_t (B,)
    -> (B, N)."""
    k_i = xp.asarray_like(xp.to_numpy(k_i), rho_i)
    ks = xp.asarray_like(np.asarray(k_star), rho_i)
    dk = xp.xabs(k_i[None, :] - ks[:, None])
    same = (dk < 0.5)
    same = same.to(rho_i.dtype) if xp.is_torch(same) else same.astype(np.float64)
    return a * dk + b * xp.xabs(rho_i[None, :] - rho_t[:, None]) * same


def attention_bias(d, beta):
    """-beta d (B, N); beta = 0 -> exactly zero (BPP)."""
    return -beta * d


# ------------------------------------------------------------------------------------------------ v9.2 geometric
def transit_polylines(W, phase, kk, S) -> List[np.ndarray]:
    """Polyline of transit k -> k+1: [S_k, w of the transit chunks ..., S_{k+1}] (numpy, detached); one per k < K-1."""
    Wn = np.asarray(xp.to_numpy(W), np.float64)
    Sn = np.asarray(xp.to_numpy(S), np.float64)
    K = len(Sn)
    ph, kk = np.asarray(phase), np.asarray(kk)
    out = []
    for k in range(K - 1):
        idx = np.flatnonzero((ph == 1) & (kk == k))
        out.append(np.concatenate([Sn[k:k + 1], Wn[idx], Sn[k + 1:k + 2]], 0))
    return out


def _nearest_on_polyline(p: np.ndarray, line: np.ndarray):
    """-> (distance (B,), arc-length fraction of the nearest point (B,)) for points p (B, d) (or (d,)) and a polyline
    (m, d); vectorised over points and segments (first segment wins ties)."""
    single = np.ndim(p) == 1
    P = np.atleast_2d(np.asarray(p, np.float64))
    a, v = line[:-1], line[1:] - line[:-1]                                       # (S, d)
    L = np.linalg.norm(v, axis=-1)                                               # (S,)
    total = L.sum()
    if len(a) == 0:                                                              # degenerate one-point polyline
        d = np.linalg.norm(P - line[:1], axis=-1)
        return (d[0], 0.0) if single else (d, np.zeros(len(P)))
    den = np.where(L > 0, L * L, 1.0)
    t = np.clip(np.einsum('bsd,sd->bs', P[:, None, :] - a[None], v) / den, 0.0, 1.0) * (L > 0)
    dist = np.linalg.norm(P[:, None, :] - (a[None] + t[..., None] * v[None]), axis=-1)       # (B, S)
    j = dist.argmin(1)
    rows = np.arange(len(P))
    cum = np.concatenate([[0.0], np.cumsum(L)[:-1]])
    frac = (cum[j] + t[rows, j] * L[j]) / total if total > 0 else np.zeros(len(P))
    d = dist[rows, j]
    return (float(d[0]), float(frac[0])) if single else (d, frac)


def geometric_localize(w_t, S, polylines: List[np.ndarray], band: float) -> Dict:
    """Parameter-free stateless localisation (spec §15.3.6). w_t (B, d); S (K, d) plateau states; polylines (K-1)
    transit paths; band = c sigma_s (in w units). At plateau k if min_k |w_t - S_k| <= band (tau_t = (k, 0)), else on
    the nearest transit polyline k -> k+1 with rho_t = arc-length fraction of the nearest point (tau_t = (k, rho_t)).
    -> dict(k_star (B,), rho_t (B,), in_plateau (B,), d_plateau (B, K), d_transit (B, K), rho_transit (B, K))
    (transit columns: index k = transit k -> k+1; the last column repeats the last plateau)."""
    w = np.asarray(xp.to_numpy(w_t), np.float64)
    Sn = np.asarray(xp.to_numpy(S), np.float64)
    B, K = len(w), len(Sn)
    dP = np.linalg.norm(w[:, None, :] - Sn[None], axis=-1)
    dT = dP.copy()
    rT = np.zeros((B, K))
    for k, line in enumerate(polylines):
        dT[:, k], rT[:, k] = _nearest_on_polyline(w, np.asarray(line, np.float64))
    kP = dP.argmin(1)
    inP = dP[np.arange(B), kP] <= band
    kT = dT[:, :max(K - 1, 1)].argmin(1) if K > 1 else np.zeros(B, np.int64)
    k_star = np.where(inP, kP, kT)
    rho = np.where(inP, 0.0, rT[np.arange(B), kT])
    return dict(k_star=k_star.astype(np.int64), rho_t=rho, in_plateau=inP, d_plateau=dP, d_transit=dT,
                rho_transit=rT)


def geometric_features(geo: Dict, band: float) -> np.ndarray:
    """(B, K, 4) comparator refinement inputs (Stage 1): [d_plateau / band, d_transit / band, rho_transit, in_band]."""
    s = max(float(band), 1e-8)
    inb = (geo['d_plateau'] <= band).astype(np.float64)
    return np.stack([geo['d_plateau'] / s, geo['d_transit'] / s, geo['rho_transit'], inb], -1)


# ------------------------------------------------------------------------------------------------ L_loc targets
def comparator_targets(k_rows, rho_rows, row_to_prompt: Optional[np.ndarray], K: int):
    """Targets for s_k on rows (chunks of D' or of D itself).
    k_rows (R,) hard event index of each row in ITS OWN demo, rho_rows (R,) its completion, row_to_prompt (K_own,)
    maps own events to prompt events (-1 = unmatched; None = identity, the self term). Row r with prompt event kh:
    s_k = 1 (k < kh), rho_r (k = kh), 0 (k > kh). Rows in unmatched events are masked out.     # FABLE-REVIEW
    -> (tgt (R, K) float, mask (R,) bool, k_hat (R,) int)."""
    k_rows = np.asarray(k_rows, np.int64)
    rho_rows = np.asarray(xp.to_numpy(rho_rows), np.float64)
    R = len(k_rows)
    if row_to_prompt is None:
        k_hat = k_rows.copy()
    else:
        r2p = np.asarray(row_to_prompt, np.int64)
        k_hat = np.where((k_rows >= 0) & (k_rows < len(r2p)), r2p[np.clip(k_rows, 0, max(0, len(r2p) - 1))], -1)
    mask = (k_hat >= 0) & (k_hat < K)
    tgt = np.zeros((R, K))
    for r in np.flatnonzero(mask):
        kh = int(k_hat[r])
        tgt[r, :kh] = 1.0
        tgt[r, kh] = rho_rows[r]
    return tgt, mask, k_hat


def loc_loss(s, tgt, mask):
    """Mean BCE over valid rows and all K events (0 when no row is valid). s (R, K) probabilities."""
    t = xp.asarray_like(tgt, s)
    mk = xp.asarray_like(np.asarray(mask, np.float64)[:, None] * np.ones((1, s.shape[1])), s)
    num = xp.xsum(xp.bce(s, t) * mk)
    den = max(1.0, float(np.asarray(mask).sum() * s.shape[1]))
    return num / den


def localization_metrics(s, k_hat, mask) -> dict:
    """k* = argmax first_unmet(s) vs the target event k_hat: accuracy, overshoot (k* > k_hat), undershoot, mean
    signed error, over valid rows."""
    pi = xp.to_numpy(first_unmet(s))
    ks = pi.argmax(1)
    m = np.asarray(mask, bool)
    if not m.any():
        return dict(n=0, acc=None, overshoot=None, undershoot=None, mean_error=None)
    e = ks[m] - np.asarray(k_hat)[m]
    return dict(n=int(m.sum()), acc=float((e == 0).mean()), overshoot=float((e > 0).mean()),
                undershoot=float((e < 0).mean()), mean_error=float(e.mean()))


# ------------------------------------------------------------------------------------------------ torch modules
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None


if torch is not None:

    def comparator_inputs(w_t, pre, post, reg):
        """w_t (B, d), pre/post (K, d), reg (K, 2) -> (B, K, 6d... ) [w_t, pre, post, reg, w_t - post, w_t - pre]."""
        B, d = w_t.shape
        K = pre.shape[0]
        wt = w_t[:, None, :].expand(B, K, d)
        pr = pre[None].expand(B, K, d)
        po = post[None].expand(B, K, d)
        rg = reg[None].expand(B, K, reg.shape[-1])
        return torch.cat([wt, pr, po, rg, wt - po, wt - pr], dim=-1)

    class EffectComparator(nn.Module):
        """f(w_t, e_k) -> s_k = sigmoid(MLP([w_t, pre_k, post_k, reg_k, w_t - post_k, w_t - pre_k] [; geo_k])).
        v9.2 (plateau extractor): geo_k (n_extra = 4) = the geometric localiser's distances / rho (refinement)."""

        def __init__(self, d_w: int = 256, hidden: int = 256, n_extra: int = 0):
            super().__init__()
            self.n_extra = int(n_extra)
            self.net = nn.Sequential(nn.Linear(5 * d_w + 2 + self.n_extra, hidden), nn.GELU(), nn.Linear(hidden, hidden),
                                     nn.GELU(), nn.Linear(hidden, 1))

        def forward(self, w_t, pre, post, reg, extra=None):
            x = comparator_inputs(w_t.float(), pre.float(), post.float(), reg.float())
            if self.n_extra:
                if extra is None:
                    raise ValueError('this comparator needs the geometric features')
                x = torch.cat([x, torch.as_tensor(extra, dtype=x.dtype, device=x.device)], -1)
            return torch.sigmoid(self.net(x.to(self.net[0].weight.dtype)).squeeze(-1).float())

    class BetaBias(nn.Module):
        """beta = softplus(theta) >= 0 (spec §2b.5); `frozen` forces beta = 0 exactly (Stage 0, first 10 % of Stage 1)."""

        def __init__(self, init: float = 0.05):
            super().__init__()
            from .config import softplus_inverse
            self.theta = nn.Parameter(torch.tensor(softplus_inverse(float(init))))
            self.frozen = False

        def beta(self):
            if self.frozen:
                return self.theta * 0.0          # 0 exactly, theta kept in the graph (DDP)
            return F.softplus(self.theta)

        def value(self) -> float:
            return 0.0 if self.frozen else float(F.softplus(self.theta.detach()))


__all__ = ['first_unmet', 'localize', 'EffectEMA', 'task_distance', 'attention_bias', 'comparator_targets',
           'loc_loss', 'localization_metrics', 'transit_polylines', 'geometric_localize', 'geometric_features',
           'EffectComparator', 'BetaBias', 'comparator_inputs']
