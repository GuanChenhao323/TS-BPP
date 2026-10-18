"""Task-coordinate positional encoding (v9 spec §2a.4): PE(tau_i) = Linear([sinusoid(k/K) ; Fourier(rho, 8 freqs)]),
replacing BPP's absolute nn.Parameter(1, 50, 768) slots (config prompt_pe: absolute | task).

k(i) is the (soft, during training) event index of chunk i, normalised to (k + 1) / K in (0, 1] (1-based, so the last
event is 1)                                                                                     # FABLE-REVIEW
rho_i in [0, 1] is its completion. Fourier features: sin / cos(2^f pi x), f = 0..n-1.
"""

from __future__ import annotations

import math

from . import xp


def fourier(x, n_freqs: int):
    """x (...,) -> (..., 2 n_freqs) [sin(2^f pi x), cos(2^f pi x)]."""
    f = xp.asarray_like([(2.0 ** i) * math.pi for i in range(int(n_freqs))], x)
    ang = x[..., None] * f
    return xp.concat([xp.sin(ang), xp.cos(ang)], -1)


def task_features(k_norm, rho, n_k: int = 8, n_rho: int = 8):
    """k_norm (N,) in (0, 1], rho (N,) in [0, 1] -> (N, 2 n_k + 2 n_rho)."""
    return xp.concat([fourier(k_norm, n_k), fourier(rho, n_rho)], -1)


def task_progress(k, rho):
    """Continuous task coordinate p = k + rho (spec §15.9.1): plateau k chunks p = k exactly, transit k -> k+1 chunks
    k < p < k + 1 by their arc-length rho; monotone along a demonstration. PE(tau) itself still uses (k, rho)."""
    return k + rho


def normalized_event_index(m, K: int):
    """Soft 1-based event index / K from memberships m (N, Kslots): (sum_k m_k(i) k + 1) / K."""
    k = xp.arange_like(m.shape[1], m)
    return (m @ k + 1.0) / float(max(1, K))


try:
    import torch.nn as nn
except ImportError:  # pragma: no cover
    nn = None


if nn is not None:

    class TaskPE(nn.Module):
        def __init__(self, d: int, n_k: int = 8, n_rho: int = 8, scale: float = 1.0):
            super().__init__()
            self.n_k, self.n_rho, self.scale = int(n_k), int(n_rho), float(scale)
            self.proj = nn.Linear(2 * (self.n_k + self.n_rho), d)

        def forward(self, k_norm, rho):
            feats = task_features(k_norm.float(), rho.float(), self.n_k, self.n_rho)
            return self.scale * self.proj(feats.to(self.proj.weight.dtype))


__all__ = ['fourier', 'task_features', 'task_progress', 'normalized_event_index', 'TaskPE']
