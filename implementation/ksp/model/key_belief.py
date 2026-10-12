"""Inference-time key-belief forward filter (KSP v5 §2.3), numpy only (K is small).

Per control cycle:  b_bar = b_{t-1} A ;  b_t ∝ b_bar ⊙ (q0_t)^kappa ;  injected bias
clamp(log(b_t / max b_t), -3, 0) on kept-key columns, scaled by the learned per-layer w_l.
A(k->k)=p_stay, A(k->k+1)=p_1, A(k->k+2)=p_2, A(k->k'<k)=eps/k spread uniformly over
earlier keys; rows renormalised (end-of-prompt mass stays on the last key).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

DEFAULT_FILTER = dict(p_stay=0.6, p_1=0.3, p_2=0.05, eps=0.05, kappa=1.0, q_floor=1e-3, clip=3.0)


def transition_matrix(K: int, p_stay: float, p_1: float, p_2: float, eps: float) -> np.ndarray:
    if K < 1:
        raise ValueError('need K >= 1')
    A = np.zeros((K, K))
    for k in range(K):
        A[k, k] += p_stay
        A[k, min(k + 1, K - 1)] += p_1
        A[k, min(k + 2, K - 1)] += p_2
        if k > 0 and eps > 0:
            A[k, :k] += eps / k
    A /= A.sum(axis=1, keepdims=True)
    return A


def belief_bias(b: np.ndarray, clip: float = 3.0) -> np.ndarray:
    b = np.asarray(b, dtype=np.float64)
    m = b.max(axis=-1, keepdims=True)
    with np.errstate(divide='ignore'):
        lb = np.log(np.maximum(b, 1e-300) / np.maximum(m, 1e-300))
    return np.clip(lb, -clip, 0.0)


@dataclass
class KeyBeliefFilter:
    K: int
    params: dict = field(default_factory=lambda: dict(DEFAULT_FILTER))
    b: Optional[np.ndarray] = None          # (B, K)
    steps: int = 0

    def __post_init__(self):
        p = dict(DEFAULT_FILTER)
        p.update(self.params or {})
        self.params = p
        self.A = transition_matrix(self.K, p['p_stay'], p['p_1'], p['p_2'], p['eps'])

    def reset(self, batch: int = 1) -> None:
        self.b = np.zeros((batch, self.K))
        self.b[:, 0] = 1.0
        self.steps = 0

    def step(self, q0: np.ndarray) -> np.ndarray:
        """q0: (B, K) prior-free readout over kept keys. Returns the new belief (B, K)."""
        q0 = np.asarray(q0, dtype=np.float64)
        if q0.ndim != 2 or q0.shape[1] != self.K:
            raise ValueError(f'q0 shape {q0.shape} != (B, {self.K})')
        if self.b is None or self.b.shape[0] != q0.shape[0]:
            self.reset(q0.shape[0])
        p = self.params
        q = np.maximum(q0, 0.0)
        q = q / np.maximum(q.sum(axis=1, keepdims=True), 1e-12)
        q = np.maximum(q, p['q_floor'])
        q = q / q.sum(axis=1, keepdims=True)
        prior = self.b @ self.A
        post = prior * np.power(q, p['kappa'])
        post = post / np.maximum(post.sum(axis=1, keepdims=True), 1e-300)
        self.b = post
        self.steps += 1
        return post

    def bias(self) -> np.ndarray:
        if self.b is None:
            raise RuntimeError('filter not started')
        return belief_bias(self.b, self.params['clip'])
