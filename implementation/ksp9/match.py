"""Cross-demonstration event matching (v9 spec §3.3 L_inv): Hungarian on DETACHED costs with dummy rows/columns,
L_inv = sum of matched costs + mu * (unmatched events, weighted by their soft gate mass) + lambda_ord * (inverted
matched pairs). Backend-agnostic (numpy / torch); the assignment itself always runs in numpy (scipy).

cost(k, k') = |(post_k - pre_k) - (post'_k' - pre'_k')|_2 + lambda_pos |reg_k - reg'_k'|_2
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from . import xp

BIG = 1e9


def event_weights(ev):
    """Soft gate mass of every event slot (K,): event 0 exists by construction (weight 1, no gradient); event k >= 1
    exists because the gate that STARTS it is open: w_k = sum_j g_j m_k(j + 1) (= 1 for hard gates; differentiable
    in the gate values, so an unmatched event pushes its own opening gate closed).          # FABLE-REVIEW"""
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


def cost_matrix(ev_a, ev_b, lambda_pos: float = 1.0, scale=1.0):
    """(K, K') differentiable cost. `scale` divides the event deltas (inv_normalize='rms': the joint prompt RMS)."""
    da = (ev_a['post'] - ev_a['pre']) / scale
    db = (ev_b['post'] - ev_b['pre']) / scale
    return xp.pairwise_dist(da, db) + lambda_pos * xp.pairwise_dist(ev_a['reg'], ev_b['reg'])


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


def inv_loss(ev_a, ev_b, cfg: dict, W_a=None, W_b=None) -> Dict:
    """L_inv between two same-task demonstrations. cfg: lambda_pos, mu, lambda_ord, inv_normalize.
    The assignment uses detached costs; gradients flow through the matched costs (descriptors) and through the gate
    masses of unmatched / inverted events (pushes their gates closed: K decreases)."""
    scale = 1.0
    if cfg.get('inv_normalize', 'rms') == 'rms' and W_a is not None and W_b is not None:
        scale = xp.sqrt((prompt_scale(W_a) ** 2 + prompt_scale(W_b) ** 2) / 2.0)
    C = cost_matrix(ev_a, ev_b, float(cfg.get('lambda_pos', 1.0)), scale)
    mu = float(cfg.get('mu', 1.0))
    pairs, ua, ub = hungarian(xp.to_numpy(C), mu)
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
                matched_cost=float(xp.to_numpy(matched)), cost=C)


def partner_to_prompt(pairs: List[Tuple[int, int]], K_b: int) -> np.ndarray:
    """(K',) index of the matched prompt event for every partner event, -1 if unmatched."""
    out = np.full(K_b, -1, np.int64)
    for r, q in pairs:
        out[q] = r
    return out


__all__ = ['event_weights', 'prompt_scale', 'cost_matrix', 'hungarian', 'inversions', 'inv_loss', 'partner_to_prompt']
