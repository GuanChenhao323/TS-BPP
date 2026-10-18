"""Cross-demonstration event matching (v9 spec §3.3 L_inv): Hungarian on DETACHED costs with dummy rows/columns,
L_inv = sum of matched costs + mu * (unmatched events, weighted by their soft gate mass) + lambda_ord * (inverted
matched pairs). Backend-agnostic (numpy / torch); the assignment itself always runs in numpy (scipy).

cost(k, k') = |(post_k - pre_k) - (post'_k' - pre'_k')|_2 + lambda_pos |reg_k - reg'_k'|_2
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import xp

BIG = 1e9


def event_weights(ev):
    """Soft gate mass of every event slot (K,): event 0 exists by construction (weight 1, no gradient); event k >= 1
    exists because the gate that STARTS it is open: w_k = sum_j g_j m_k(j + 1) (= 1 for hard gates; differentiable
    in the gate values, so an unmatched event pushes its own opening gate closed).          # FABLE-REVIEW"""
    if 'exist' in ev:                   # v9.2 plateau extractor: P(K > k), differentiable in emissions / switches
        return ev['exist']
    g, m = ev['g'], ev['m']
    K = m.shape[1]
    if g.shape[0] == 0:
        return xp.ones_like_shape((K,), m)
    w = g @ m[1:]                                                       # (K,)
    one = xp.ones_like_shape((1,), m)
    return xp.concat([one, w[1:]]) if K > 1 else one


def prompt_scale(W):
    """RMS deviation of a prompt's world vectors from their mean (detached scalar)."""
    W = xp.detach(W)
    return xp.sqrt(xp.xmean(xp.xsum((W - xp.xmean(W, 0, keepdims=True)) ** 2, -1)) + 1e-12)


def cost_matrix(ev_a, ev_b, lambda_pos: float = 1.0, scale=1.0, lambda_state: float = 0.0):
    """(K, K') differentiable cost. `scale` divides the event deltas (inv_normalize='rms': the joint prompt RMS).
    v9.2 plateaus: pre = S_k, post = S_{k+1} (transit delta), reg = where the next change happens; lambda_state > 0
    adds |S_k - S'_k'| / scale (the plateau state itself).                                     # FABLE-REVIEW"""
    da = (ev_a['post'] - ev_a['pre']) / scale
    db = (ev_b['post'] - ev_b['pre']) / scale
    c = xp.pairwise_dist(da, db) + lambda_pos * xp.pairwise_dist(ev_a['reg'], ev_b['reg'])
    if lambda_state:
        c = c + lambda_state * xp.pairwise_dist(ev_a['pre'] / scale, ev_b['pre'] / scale)
    return c


def hungarian(cost: np.ndarray, mu: float) -> Tuple[List[Tuple[int, int]], np.ndarray, np.ndarray]:
    """Optimal partial matching with unmatched cost mu per event (dummy rows / columns).
    -> (pairs [(k, k')] sorted by k, unmatched_a (K,) bool, unmatched_b (K',) bool)."""
    c = np.asarray(cost, dtype=np.float64)
    K, K2 = c.shape
    M = np.full((K + K2, K2 + K), BIG)
    M[:K, :K2] = c
    M[:K, K2:] = np.where(np.eye(K, dtype=bool), mu, BIG)
    M[K:, :K2] = np.where(np.eye(K2, dtype=bool), mu, BIG)
    M[K:, K2:] = 0.0
    rows, cols = linear_sum_assignment(M)
    pairs = sorted((int(r), int(q)) for r, q in zip(rows, cols) if r < K and q < K2)
    ua = np.ones(K, bool)
    ub = np.ones(K2, bool)
    for r, q in pairs:
        ua[r] = False
        ub[q] = False
    return pairs, ua, ub


def inversions(pairs: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Index pairs (p, q) of matched pairs that are out of order (k_p < k_q but k'_p > k'_q)."""
    out = []
    for p in range(len(pairs)):
        for q in range(p + 1, len(pairs)):
            (a1, b1), (a2, b2) = pairs[p], pairs[q]
            if (a1 - a2) * (b1 - b2) < 0:
                out.append((p, q))
    return out


MATCH_MODES = ('forced_monotone', 'hungarian_adaptive', 'hungarian_fixed')


def monotone_dp(cost: np.ndarray, tie_eps: float = 1e-6) -> List[Tuple[int, int]]:
    """v9.1 forced monotone matching (spec §14.3.1): exactly min(K, K') pairs, strictly increasing in both indices
    (order preserved, each event used at most once), minimum total cost. Standard monotone-alignment DP over the
    (detached) cost; ties broken toward proportional positions k/K ~ k'/K' (tie_eps x |k/K - k'/K'|)."""
    c = np.asarray(cost, dtype=np.float64)
    K, K2 = c.shape
    if K == 0 or K2 == 0:
        return []
    if K > K2:
        return [(r, q) for q, r in monotone_dp(c.T, tie_eps)]
    ri = (np.arange(K)[:, None] + 0.5) / K
    qi = (np.arange(K2)[None, :] + 0.5) / K2
    c = c + tie_eps * np.abs(ri - qi)
    D = np.full((K + 1, K2 + 1), np.inf)
    D[0, :] = 0.0
    for i in range(1, K + 1):
        for j in range(i, K2 + 1):
            D[i, j] = min(D[i, j - 1], D[i - 1, j - 1] + c[i - 1, j - 1])
    pairs, i, j = [], K, K2
    while i > 0:
        if j > i and D[i, j] == D[i, j - 1] and D[i, j - 1] < D[i - 1, j - 1] + c[i - 1, j - 1]:
            j -= 1
        elif D[i, j] == D[i - 1, j - 1] + c[i - 1, j - 1]:
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        else:
            j -= 1
    return sorted(pairs)


def matched_cost_median(cost: np.ndarray, pairs: List[Tuple[int, int]], floor: float = 0.05) -> float:
    """Median of the matched costs, the forced terminal pair (last event <-> last event: single-chunk events with
    pre = post, cost ~ 0 by construction) excluded when other pairs exist; floored.             # FABLE-REVIEW"""
    c = np.asarray(cost, dtype=np.float64)
    K, K2 = c.shape
    vals = [c[r, q] for r, q in pairs if not (r == K - 1 and q == K2 - 1)]
    if not vals:
        vals = [c[r, q] for r, q in pairs]
    return max(float(np.median(vals)) if vals else 0.0, float(floor))


def inv_loss(ev_a, ev_b, cfg: dict, W_a=None, W_b=None, mode: Optional[str] = None) -> Dict:
    """L_inv between two same-task demonstrations (detached assignment; gradients through the matched costs and the
    gate masses of unmatched / surplus / inverted events).

    mode (cfg['match_mode'] unless given; v9.1 spec §14.3.1):
      forced_monotone    no dropping: monotone DP pairs min(K, K') events; surplus events of the longer demo cost
                         mu_high = mu_high_factor (10) x median matched cost, times their gate mass; no inversions.
      hungarian_adaptive Hungarian with drop, mu = mu_factor (2) x median matched cost of the FORCED monotone matching
                         of the same pair (detached) -> dropping is always dearer than a typical match.
      hungarian_fixed    v9.0: Hungarian with drop at the constant cfg['mu'] (ablation)."""
    mode = mode or cfg.get('match_mode', 'hungarian_fixed')
    if mode not in MATCH_MODES:
        raise ValueError(f'match mode {mode!r} not in {MATCH_MODES} (resolve curriculum first)')
    ex_a, ex_b = _exempt(ev_a), _exempt(ev_b)
    if ex_a.any() or ex_b.any():
        return _inv_loss_exempt(ev_a, ev_b, cfg, W_a, W_b, mode, ex_a, ex_b)
    scale = 1.0
    if cfg.get('inv_normalize', 'rms') == 'rms' and W_a is not None and W_b is not None:
        scale = xp.sqrt((prompt_scale(W_a) ** 2 + prompt_scale(W_b) ** 2) / 2.0)
    C = cost_matrix(ev_a, ev_b, float(cfg.get('lambda_pos', 1.0)), scale, float(cfg.get('lambda_state', 0.0)))
    Cn = xp.to_numpy(C)
    floor = float(cfg.get('mu_floor', 0.05))
    median = None
    if mode == 'hungarian_fixed':
        mu = float(cfg.get('mu', 1.0))
    else:
        forced = monotone_dp(Cn)
        median = matched_cost_median(Cn, forced, floor)
        if mode == 'forced_monotone':
            mu = float(cfg.get('mu_high_factor', 10.0)) * median
            pairs = forced
            K, K2 = Cn.shape
            used_a, used_b = {r for r, _ in pairs}, {q for _, q in pairs}
            ua = np.asarray([k not in used_a for k in range(K)])
            ub = np.asarray([k not in used_b for k in range(K2)])
        else:
            mu = float(cfg.get('mu_factor', 2.0)) * median
    if mode != 'forced_monotone':
        pairs, ua, ub = hungarian(Cn, mu)
    wa, wb = event_weights(ev_a), event_weights(ev_b)
    zero = xp.xsum(C) * 0.0
    matched = zero
    for r, q in pairs:
        matched = matched + C[r, q]
    unmatched = zero
    for k in np.flatnonzero(ua):
        unmatched = unmatched + mu * wa[int(k)]
    for k in np.flatnonzero(ub):
        unmatched = unmatched + mu * wb[int(k)]
    inv = inversions(pairs)
    order = zero
    for p, q in inv:
        (a1, b1), (a2, b2) = pairs[p], pairs[q]
        # FABLE-REVIEW: the inversion COUNT has no gradient; each inverted pair is weighted by the gate masses of
        # its four events, so the penalty value equals the count for hard gates and pushes those gates closed
        order = order + wa[a1] * wa[a2] * wb[b1] * wb[b2]
    loss = matched + unmatched + float(cfg.get('lambda_ord', 0.1)) * order
    return dict(loss=loss, pairs=pairs, unmatched_a=ua, unmatched_b=ub, n_inversions=len(inv),
                matched_cost=float(xp.to_numpy(matched)), cost=C, mode=mode, mu_eff=float(mu),
                matched_cost_median=median, n_unmatched=int(np.sum(ua) + np.sum(ub)))


def _exempt(ev) -> np.ndarray:
    """(K,) bool: events without an unmatched penalty (v9.2 §15.6.1: plateaus made mostly of inserted pause chunks)."""
    K = int(ev['pre'].shape[0])
    ex = ev.get('unmatched_exempt')
    return np.zeros(K, bool) if ex is None else np.asarray(ex, bool).reshape(-1)[:K]


def _inv_loss_exempt(ev_a, ev_b, cfg, W_a, W_b, mode, ex_a, ex_b) -> Dict:
    """Exempt events take no part in the assignment (a pause-in-transit plateau has no counterpart by construction)
    and cost nothing when unmatched; the rest is the ordinary L_inv on the remaining events, whose transit deltas
    bridge over the removed plateaus (post of a kept plateau = state of the NEXT KEPT plateau; reg unchanged).
                                                                                                # FABLE-REVIEW"""
    keep_a, keep_b = np.flatnonzero(~ex_a), np.flatnonzero(~ex_b)

    def sub(ev, keep):
        out = dict(ev)
        torch_ = xp.is_torch(ev['pre'])
        idx = keep if not torch_ else xp.torch.as_tensor(keep, device=ev['pre'].device)
        for key in ('pre', 'post', 'reg'):
            out[key] = ev[key][idx]
        if len(keep) > 1:                                   # bridge: S_k -> S_{next kept}
            nxt = keep[1:] if not torch_ else xp.torch.as_tensor(keep[1:], device=ev['pre'].device)
            out['post'] = xp.concat([ev['pre'][nxt], out['post'][-1:]], 0)
        w = event_weights(ev)
        out['exist'] = w[idx]
        out.pop('unmatched_exempt', None)
        return out
    if len(keep_a) == 0 or len(keep_b) == 0:
        zero = xp.xsum(ev_a['pre']) * 0.0 + xp.xsum(ev_b['pre']) * 0.0
        return dict(loss=zero, pairs=[], unmatched_a=np.ones(len(ex_a), bool), unmatched_b=np.ones(len(ex_b), bool),
                    n_inversions=0, matched_cost=0.0, cost=None, mode=mode, mu_eff=0.0, matched_cost_median=None,
                    n_unmatched=0, n_exempt=int(ex_a.sum() + ex_b.sum()))
    out = inv_loss(sub(ev_a, keep_a), sub(ev_b, keep_b), cfg, W_a, W_b, mode)
    out['pairs'] = [(int(keep_a[r]), int(keep_b[q])) for r, q in out['pairs']]
    ua, ub = np.ones(len(ex_a), bool), np.ones(len(ex_b), bool)
    ua[keep_a], ub[keep_b] = out['unmatched_a'], out['unmatched_b']
    out.update(unmatched_a=ua, unmatched_b=ub, n_exempt=int(ex_a.sum() + ex_b.sum()))
    return out


def partner_to_prompt(pairs: List[Tuple[int, int]], K_b: int) -> np.ndarray:
    """(K',) index of the matched prompt event for every partner event, -1 if unmatched."""
    out = np.full(K_b, -1, np.int64)
    for r, q in pairs:
        out[q] = r
    return out


__all__ = ['MATCH_MODES', 'event_weights', 'prompt_scale', 'cost_matrix', 'hungarian', 'monotone_dp',
           'matched_cost_median', 'inversions', 'inv_loss', 'partner_to_prompt']
