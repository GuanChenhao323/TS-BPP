"""Action/event-conditioned pairwise interaction of frozen DINO patch features.

Both directions read the original pair. Only raw prompt patches and the detached
L2 semantic context may be cached across observations; adapted patches may not.
"""
from __future__ import annotations

import torch
from torch import nn


class ActionConditionedCrossImage(nn.Module):
    def __init__(self, dim: int, semantic_dim: int, n_kinds: int, heads: int = 8):
        super().__init__()
        if dim % heads:
            raise ValueError('cross-image width must be divisible by heads')
        self.event = nn.Embedding(n_kinds, dim)
        self.view = nn.Embedding(2, dim)
        self.context = nn.Sequential(nn.Linear(semantic_dim + 2 * dim, dim), nn.GELU(),
                                     nn.Linear(dim, dim))
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=0.0, batch_first=True)
        self.norm_f = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))
        # Identity start without an additional zero multiplicative gate.
        for layer in (self.attn.out_proj, self.ffn[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def make_context(self, semantic, kinds, view: int):
        if semantic.ndim != 2 or kinds.shape != semantic.shape[:1] or view not in (0, 1):
            raise ValueError('semantic context needs [candidates,D], aligned event IDs and one camera')
        value = torch.cat([semantic.detach(), self.event(kinds),
                           self.view.weight[view].expand(len(kinds), -1)], dim=-1)
        return self.context(value.to(self.context[0].weight.dtype))

    def _direction(self, query, other, context):
        q = self.norm_q(query) + context[:, None]
        value = self.norm_kv(other)
        key = value + context[:, None]
        updated = query + self.attn(q, key, value, need_weights=False)[0]
        return updated + self.ffn(self.norm_f(updated))

    def forward(self, current, key, context):
        """One candidate, [B,N,D] current/key and [B,D] context; shared directions."""
        if current.shape != key.shape or context.shape != current.shape[::2]:
            raise ValueError('cross-image inputs must have matching [B,N,D] and [B,D] shapes')
        return (self._direction(current, key, context),
                self._direction(key, current, context))
