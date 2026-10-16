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
DISTANCES = ('continuous', 'split')


def task_distance(k_i, rho_i, k_star, rho_t, a: float = 1.0, b: float = 0.5, mode: str = 'continuous'):
    """Distance between the prompt chunks' task coordinates tau_i = (k_i, rho_i) and the current tau_t = (k*, rho_t)
    -> (B, N). k_i (N,), rho_i (N,), k_star (B,), rho_t (B,).
      continuous (spec §15.9, default): |p_i - p_t| with p = k + rho (different plateaus are >= 1 apart, inside a
                 transit the rho difference; the end of transit k and the start of plateau k+1 are neighbours)
      split      (§2b.5, ablation): a |k(i) - k*| + b |rho_i - rho_t| 1[k(i) = k*]."""
    if mode not in DISTANCES:
        raise ValueError(f'distance {mode!r} not in {DISTANCES}')
    k_i = xp.asarray_like(xp.to_numpy(k_i), rho_i)
    ks = xp.asarray_like(np.asarray(xp.to_numpy(k_star), np.float64), rho_i)
    rt = rho_t if xp.is_torch(rho_i) == xp.is_torch(rho_t) else xp.asarray_like(xp.to_numpy(rho_t), rho_i)
    if mode == 'continuous':
        return xp.xabs((k_i + rho_i)[None, :] - (ks + rt)[:, None])
    dk = xp.xabs(k_i[None, :] - ks[:, None])
    same = (dk < 0.5)
    same = same.to(rho_i.dtype) if xp.is_torch(same) else same.astype(np.float64)
    return a * dk + b * xp.xabs(rho_i[None, :] - rt[:, None]) * same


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


def transit_polyline_p(phase, kk, rho, K: int) -> List[np.ndarray]:
    """Task progress p = k + rho at the vertices of every transit polyline k -> k+1 (transit_polylines order):
    [k, k + rho_i of the transit chunks ..., k + 1]."""
    ph, kk = np.asarray(phase), np.asarray(kk)
    r = np.asarray(xp.to_numpy(rho), np.float64)
    out = []
    for k in range(int(K) - 1):
        idx = np.flatnonzero((ph == 1) & (kk == k))
        out.append(np.concatenate([[float(k)], k + r[idx], [float(k + 1)]]))
    return out


def _nearest_on_polyline(p: np.ndarray, line: np.ndarray, pv: Optional[np.ndarray] = None):
    """Nearest point of a polyline (m, d) to points p (B, d) (or (d,)), vectorised over points and segments (first
    segment wins ties). pv (m,) = a value at every vertex, interpolated linearly along the nearest segment (default:
    the arc-length fraction of the vertex). -> (distance (B,), value (B,))."""
    single = np.ndim(p) == 1
    P = np.atleast_2d(np.asarray(p, np.float64))
    a, v = line[:-1], line[1:] - line[:-1]                                       # (S, d)
    L = np.linalg.norm(v, axis=-1)                                               # (S,)
    if pv is None:
        total = L.sum()
        pv = np.concatenate([[0.0], np.cumsum(L)]) / total if total > 0 else np.zeros(len(line))
    pv = np.asarray(pv, np.float64)
    if len(a) == 0:                                                              # degenerate one-point polyline
        d = np.linalg.norm(P - line[:1], axis=-1)
        val = np.full(len(P), pv[0])
        return (float(d[0]), float(val[0])) if single else (d, val)
    den = np.where(L > 0, L * L, 1.0)
    t = np.clip(np.einsum('bsd,sd->bs', P[:, None, :] - a[None], v) / den, 0.0, 1.0) * (L > 0)
    dist = np.linalg.norm(P[:, None, :] - (a[None] + t[..., None] * v[None]), axis=-1)       # (B, S)
    j = dist.argmin(1)
    rows = np.arange(len(P))
    tj = t[rows, j]
    val = np.where(tj >= 1.0, pv[j + 1], pv[j] + tj * (pv[j + 1] - pv[j]))
    d = dist[rows, j]
    return (float(d[0]), float(val[0])) if single else (d, val)


PHASE_MODES = ('static_only', 'on', 'off')
METRICS = ('task_weighted', 'pooled')


def loc_projection(c: int, r: int = 16, seed: int = 0) -> np.ndarray:
    """Fixed seeded random projection (c, r) of every patch token for the task-weighted metric (spec §15.12.B)."""
    return np.random.default_rng(int(seed)).normal(size=(int(c), int(r))) / np.sqrt(float(c))


def patch_change_weights(Wp, floor_rel: float = 0.1) -> np.ndarray:
    """The PROMPT's patch weights (P,): m_p = sum_i |Wp_{i+1,p} - Wp_{i,p}| normalised to sum 1, w_p = sqrt(m_p),
    floored at floor_rel / P (spec §15.12.B: the task's metric is where the demonstration changes the world)."""
    X = np.asarray(xp.to_numpy(Wp), np.float64)
    P = X.shape[1]
    m = np.linalg.norm(np.diff(X, axis=0), axis=-1).sum(0) if len(X) > 1 else np.ones(P)
    m = m / m.sum() if m.sum() > 0 else np.full(P, 1.0 / P)
    return np.maximum(np.sqrt(m), float(floor_rel) / P)


def task_weighted_embed(Wp, R: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """(N, P, c) patch tokens -> (N, P r) = concat_p(w_p R^T x_p) (numpy, detached)."""
    X = np.asarray(xp.to_numpy(Wp), np.float64)
    return (np.einsum('npc,cr->npr', X, R) * weights[None, :, None]).reshape(len(X), -1)


def geometric_localize(w_t, S, polylines: List[np.ndarray], polyline_p: Optional[List[np.ndarray]] = None,
                       static=None, phase_mode: str = 'static_only') -> Dict:
    """Parameter-free, threshold-free, stateless localisation (spec §15.9.3): the nearest point of w_t on the prompt's
    whole path - plateau vertices S_k (p = k) joined by the transit polylines through the prompt's own world vectors
    (p = k + rho_i at each vertex, linear in between) - gives p_t; k* = floor(p_t), rho_t = p_t - k*.
    w_t (B, d); S (K, d); polylines (K-1) of transit_polylines; polyline_p (K-1) of transit_polyline_p (default: the
    polyline's own arc-length fraction). -> dict(p_t (B,), k_star (B,), rho_t (B,), d_vertex (B, K) |w_t - S_k|,
    d_poly (B, K-1) distance to polyline k -> k+1, p_poly (B, K-1) p of the nearest point on it, rho_poly (B, K-1)
    = p_poly - k).
    static (B,) bool (spec §15.11 / §15.12.C; None = unconstrained, `localizer_phase: off`): a STILL row snaps to the
    nearest plateau vertex (p_t = k, rho_t = 0); a CHANGING row is unconstrained (phase_mode 'static_only', default)
    or restricted to the transit polylines ('on'; the polylines END at the vertices, so for K >= 2 both give the
    same point - 'on' only differs for K = 1, where a changing row has no polyline)."""
    w = np.asarray(xp.to_numpy(w_t), np.float64)
    Sn = np.asarray(xp.to_numpy(S), np.float64)
    B, K = len(w), len(Sn)
    dV = np.linalg.norm(w[:, None, :] - Sn[None], axis=-1)
    nT = max(K - 1, 0)
    dT, pT = np.zeros((B, nT)), np.zeros((B, nT))
    for k, line in enumerate(polylines[:nT]):
        pv = None if polyline_p is None else polyline_p[k]
        dT[:, k], v = _nearest_on_polyline(w, np.asarray(line, np.float64), pv)
        pT[:, k] = v if polyline_p is not None else k + v
    if nT:
        best = dT.argmin(1)
        p_t = pT[np.arange(B), best]
    else:
        p_t = np.zeros(B)
    if static is not None:
        st = np.asarray(xp.to_numpy(static), bool).reshape(-1)
        if len(st) != B:
            raise ValueError(f'static has {len(st)} rows, w_t has {B}')
        if phase_mode not in PHASE_MODES:
            raise ValueError(f'phase_mode {phase_mode!r} not in {PHASE_MODES}')
        if phase_mode != 'off':
            p_t = np.where(st, dV.argmin(1).astype(np.float64) if K else 0.0, p_t)
    k_star = np.clip(np.floor(p_t + 1e-9), 0, max(K - 1, 0)).astype(np.int64)
    rho_t = np.clip(p_t - k_star, 0.0, 1.0)
    return dict(p_t=p_t, k_star=k_star, rho_t=rho_t, d_vertex=dV, d_poly=dT, p_poly=pT,
                rho_poly=np.clip(pT - np.arange(nT)[None], 0.0, 1.0),
                static=None if static is None else np.asarray(xp.to_numpy(static), bool).reshape(-1))


def geometric_features(geo: Dict, scale: float = 1.0) -> np.ndarray:
    """(B, K, 4) Stage 1 comparator inputs per event k (spec §15.9.3, no in-band flag): [|w_t - S_k| / scale,
    distance to polyline k -> k+1 / scale (last event: its vertex), rho on that polyline (last: 0), p_t - k].
    scale = the prompt's RMS world-vector spread (match.prompt_scale), not sigma_s.               # FABLE-REVIEW"""
    s = max(float(scale), 1e-8)
    dV, dT, rT = geo['d_vertex'], geo['d_poly'], geo['rho_poly']
    B, K = dV.shape
    dT_full = np.concatenate([dT, dV[:, -1:]], 1) if K else dT
    rT_full = np.concatenate([rT, np.zeros((B, 1))], 1) if K else rT
    rel = geo['p_t'][:, None] - np.arange(K)[None]
    return np.stack([dV / s, dT_full[:, :K] / s, rT_full[:, :K], rel], -1)


# ------------------------------------------------------------------------------------------------ L_loc targets
def comparator_targets(k_rows, rho_rows, row_to_prompt: Optional[np.ndarray], K: int):  # §15.9: unchanged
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
        v9.2 (plateau extractor): geo_k (n_extra = 4) = geometric_features (distances to vertex / polyline k, rho on
        polyline k, p_t - k; spec §15.9.3)."""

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
           'loc_loss', 'localization_metrics', 'transit_polylines', 'transit_polyline_p', 'geometric_localize',
           'geometric_features', 'DISTANCES', 'PHASE_MODES', 'METRICS', 'loc_projection', 'patch_change_weights',
           'task_weighted_embed',
           'EffectComparator', 'BetaBias', 'comparator_inputs']
