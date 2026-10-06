"""Local payload / contextual selector split, and hard-concrete gates."""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from .vendor.vggt_layers.block import Block


class AlternatingChunkGlobalEncoder(nn.Module):
    """VGGT Block reuse, with ragged per-prompt sequences and no image-only API.

    The global path can only determine selection/boundaries. The returned local
    payload never includes contextual/global outputs (method M5.3).
    LayerScale is enabled as required by M5.4, initialized to the pinned VGGT
    Aggregator's 0.01 (not Block's disabled default). No VGGT weights are loaded.
    """
    def __init__(self, dim=768, heads=8, local_layers=2,
                 alternating_pairs=3, gradient_checkpointing=False):
        super().__init__()
        self.dim = dim
        self.gradient_checkpointing = gradient_checkpointing
        def block():
            return Block(dim, heads, mlp_ratio=4, drop=0, attn_drop=0,
                         init_values=0.01, drop_path=0, qk_norm=False,
                         fused_attn=True, rope=None)
        self.local = nn.ModuleList([block() for _ in range(local_layers)])
        self.chunk = nn.ModuleList([block() for _ in range(alternating_pairs)])
        self.global_blocks = nn.ModuleList([block() for _ in range(alternating_pairs)])

    def _apply_block(self, block, tokens):
        if self.training and self.gradient_checkpointing:
            return checkpoint(block, tokens, use_reentrant=False)
        return block(tokens)

    def _encode_independent_chunks(self, chunks, blocks):
        groups = {}
        for index, chunk in enumerate(chunks):
            groups.setdefault(len(chunk), []).append(index)
        outputs = [None] * len(chunks)
        for indices in groups.values():
            encoded = torch.stack([chunks[index] for index in indices])
            for block in blocks:
                encoded = self._apply_block(block, encoded)
            for index, value in zip(indices, encoded.unbind(0)):
                outputs[index] = value
        return outputs

    def forward(self, chunks: list[Tensor]):
        if not chunks or any(x.ndim != 2 or x.shape[1] != self.dim or len(x) == 0 for x in chunks):
            raise ValueError("Supply nonempty, unpadded [Pj,D] chunks for one prompt")
        payload = self._encode_independent_chunks(chunks, self.local)
        contextual = payload
        lengths = [len(x) for x in payload]
        for local_block, global_block in zip(self.chunk, self.global_blocks):
            contextual = self._encode_independent_chunks(contextual, (local_block,))
            joined = self._apply_block(global_block, torch.cat(contextual).unsqueeze(0))[0]
            contextual = list(joined.split(lengths))
        return torch.cat(payload), torch.cat(contextual)


def hard_concrete(log_alpha: Tensor, *, training: bool, temperature=2 / 3,
                  gamma=-0.1, zeta=1.1, generator=None):
    if not temperature > 0 or not gamma < 0 < 1 < zeta:
        raise ValueError("Invalid hard-concrete parameters")
    probability = torch.sigmoid(log_alpha - temperature * math.log(-gamma / zeta))
    if training:
        uniform = torch.rand(log_alpha.shape, dtype=log_alpha.dtype,
                             device=log_alpha.device, generator=generator)
        eps = torch.finfo(log_alpha.dtype).eps
        uniform = uniform.clamp(eps, 1 - eps)
        relaxed = torch.sigmoid((torch.logit(uniform) + log_alpha) / temperature)
    else:
        relaxed = torch.sigmoid(log_alpha)
    gate = (relaxed * (zeta - gamma) + gamma).clamp(0, 1)
    return gate, probability


class ContextEvidenceSelector(nn.Module):
    def __init__(self, dim=768, hidden=256, temperature=2 / 3, gamma=-0.1, zeta=1.1):
        super().__init__()
        self.log_alpha = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden),
                                       nn.GELU(), nn.Linear(hidden, 1))
        self.temperature, self.gamma, self.zeta = temperature, gamma, zeta

    def forward(self, context: Tensor, *, generator=None):
        logits = self.log_alpha(context).squeeze(-1)
        gate, probability = hard_concrete(
            logits, training=self.training, temperature=self.temperature,
            gamma=self.gamma, zeta=self.zeta, generator=generator,
        )
        return {"gate": gate, "expected_nonzero": probability, "log_alpha": logits}


def selection_loss(probability: Tensor, modality_ids: Tensor,
                   windows: list[Tensor], min_coverage=1.0, coverage_weight=1.0):
    """Equal weight per modality, with explicit state/interaction coverage masks."""
    if probability.ndim != 1 or modality_ids.shape != probability.shape:
        raise ValueError("Expected flat token probabilities and modality IDs")
    rates = [probability[modality_ids == group].mean() for group in modality_ids.unique()]
    if not rates:
        return probability.sum() * 0
    budget = torch.stack(rates).mean()
    coverage = []
    for window in windows:
        if window.shape != probability.shape or window.dtype != torch.bool:
            raise ValueError("Coverage window must be a token-aligned boolean mask")
        if window.any():
            coverage.append((min_coverage - probability[window].sum()).clamp_min(0).square())
    return budget + coverage_weight * (torch.stack(coverage).mean() if coverage else budget * 0)
