"""Learned cross-realization task-progress alignment for final W supervision.

This module is deliberately independent of simulator predicates and task-stage
labels.  It consumes state-only prompt/current embeddings whose upstream
contract forbids episode-progress indices/timestamps and action tokens.

The aligner is a differentiable monotone pair-HMM with three moves:
match(i,j), drop-left(i), drop-right(j).  Forward/backward computes edge
posteriors over *all* monotone paths; no argmax path is treated as ground truth.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass(frozen=True)
class SoftAlignment:
    match_posterior: Tensor          # [Na,Nb]
    left_drop_posterior: Tensor      # [Na]
    right_drop_posterior: Tensor     # [Nb]
    log_partition: Tensor            # scalar
    pair_scores: Tensor              # [Na,Nb]

    @property
    def left_match_mass(self):
        return self.match_posterior.sum(-1)

    @property
    def right_match_mass(self):
        return self.match_posterior.sum(-2)


class ProgressStateEncoder(nn.Module):
    """Shared content readout for prompt chunks and current observation tokens.

    Inputs must already be projected to the TS/BPP embedding width.  This module
    never receives source times, chunk IDs, task IDs or action payloads.
    """
    def __init__(self, dim=768, progress_dim=256, heads=4, hidden_dim=None):
        super().__init__()
        if (dim < 1 or progress_dim < 1 or heads < 1 or dim % heads
                or isinstance(dim, bool) or isinstance(progress_dim, bool)):
            raise ValueError("Invalid progress encoder dimensions")
        hidden_dim = dim if hidden_dim is None else hidden_dim
        if hidden_dim < 1:
            raise ValueError("hidden_dim must be positive")
        self.dim = dim
        self.progress_dim = progress_dim
        self.token_norm = nn.LayerNorm(dim)
        self.query = nn.Parameter(torch.randn(1, 1, dim) * .02)
        self.attention = nn.MultiheadAttention(dim, heads, dropout=0, batch_first=True)
        self.out_norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, progress_dim))
        self.progress_norm = nn.LayerNorm(progress_dim)

    def _pool(self, tokens: Tensor, padding_mask: Tensor | None = None) -> Tensor:
        if tokens.ndim != 3 or tokens.shape[-1] != self.dim or not tokens.is_floating_point():
            raise ValueError("Progress tokens must be floating [B,N,D]")
        if not torch.isfinite(tokens).all() or tokens.shape[1] < 1:
            raise ValueError("Progress tokens must be finite and nonempty")
        if padding_mask is not None:
            if padding_mask.shape != tokens.shape[:2] or padding_mask.dtype != torch.bool:
                raise ValueError("Progress padding mask must be bool [B,N]")
            if padding_mask.all(-1).any():
                raise ValueError("Each progress row needs at least one real token")
        query = self.query.expand(tokens.shape[0], -1, -1).to(tokens.dtype)
        value, _ = self.attention(
            query, self.token_norm(tokens), self.token_norm(tokens),
            key_padding_mask=padding_mask, need_weights=False)
        pooled = self.out_norm(query + value)[:, 0]
        encoded = self.progress_norm(self.mlp(pooled))
        return F.normalize(encoded, dim=-1, eps=1e-8)

    def encode_chunks(self, chunks: list[Tensor]) -> Tensor:
        if not chunks:
            raise ValueError("Progress prompt needs nonempty chunks")
        rows = []
        for chunk in chunks:
            if chunk.ndim != 2:
                raise ValueError("Each progress chunk must be [N,D]")
            rows.append(self._pool(chunk.unsqueeze(0))[0])
        return torch.stack(rows)

    def encode_current(self, current_tokens: Tensor) -> Tensor:
        return self._pool(current_tokens)


class SoftMonotoneAligner(nn.Module):
    """Differentiable pair-HMM over match/drop monotone paths."""
    def __init__(self, temperature=.1, drop_score=-1.0):
        super().__init__()
        if (not math.isfinite(temperature) or temperature <= 0
                or not math.isfinite(drop_score)):
            raise ValueError("Require positive finite temperature and finite drop score")
        self.temperature = float(temperature)
        self.drop_score = float(drop_score)

    @staticmethod
    def _logsumexp(values):
        return torch.logsumexp(torch.stack(values), dim=0)

    def forward(self, left: Tensor, right: Tensor) -> SoftAlignment:
        if (left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[1]
                or left.shape[0] < 1 or right.shape[0] < 1
                or not left.is_floating_point() or not right.is_floating_point()
                or left.device != right.device):
            raise ValueError("Aligner needs nonempty floating [N,D]/[M,D] on one device")
        if not torch.isfinite(left).all() or not torch.isfinite(right).all():
            raise ValueError("Progress embeddings must be finite")
        left_n = F.normalize(left, dim=-1, eps=1e-8)
        right_n = F.normalize(right, dim=-1, eps=1e-8)
        scores = left_n @ right_n.transpose(0, 1) / self.temperature
        n, m = scores.shape
        drop = scores.new_tensor(self.drop_score)

        # Forward log partition at lattice vertices.
        alpha = [[None for _ in range(m + 1)] for _ in range(n + 1)]
        alpha[0][0] = scores.new_zeros(())
        for i in range(1, n + 1):
            alpha[i][0] = alpha[i - 1][0] + drop
        for j in range(1, m + 1):
            alpha[0][j] = alpha[0][j - 1] + drop
        for i in range(1, n + 1):
            for j in range(1, m + 1):
                alpha[i][j] = self._logsumexp((
                    alpha[i - 1][j] + drop,
                    alpha[i][j - 1] + drop,
                    alpha[i - 1][j - 1] + scores[i - 1, j - 1],
                ))
        log_z = alpha[n][m]

        # Backward suffix partition from lattice vertices.
        beta = [[None for _ in range(m + 1)] for _ in range(n + 1)]
        beta[n][m] = scores.new_zeros(())
        for i in range(n - 1, -1, -1):
            beta[i][m] = beta[i + 1][m] + drop
        for j in range(m - 1, -1, -1):
            beta[n][j] = beta[n][j + 1] + drop
        for i in range(n - 1, -1, -1):
            for j in range(m - 1, -1, -1):
                beta[i][j] = self._logsumexp((
                    drop + beta[i + 1][j],
                    drop + beta[i][j + 1],
                    scores[i, j] + beta[i + 1][j + 1],
                ))

        matches = []
        for i in range(n):
            row = []
            for j in range(m):
                value = alpha[i][j] + scores[i, j] + beta[i + 1][j + 1] - log_z
                row.append(value.exp())
            matches.append(torch.stack(row))
        match = torch.stack(matches)

        left_drop = torch.stack([
            torch.stack([
                (alpha[i][j] + drop + beta[i + 1][j] - log_z).exp()
                for j in range(m + 1)
            ]).sum()
            for i in range(n)
        ])
        right_drop = torch.stack([
            torch.stack([
                (alpha[i][j] + drop + beta[i][j + 1] - log_z).exp()
                for i in range(n + 1)
            ]).sum()
            for j in range(m)
        ])
        return SoftAlignment(match, left_drop, right_drop, log_z, scores)


def row_normalize(matrix: Tensor, eps=1e-8):
    if matrix.ndim != 2 or (matrix < 0).any() or not torch.isfinite(matrix).all():
        raise ValueError("Expected finite nonnegative matrix")
    mass = matrix.sum(-1, keepdim=True)
    return matrix / mass.clamp_min(eps), mass[:, 0]


def alignment_weighted_infonce(left: Tensor, right: Tensor, alignment: SoftAlignment,
                               *, temperature=.1, eps=1e-8):
    """Symmetric soft-target InfoNCE; target coupling is detached."""
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Contrastive temperature must be positive")
    target_lr, mass_l = row_normalize(alignment.match_posterior.detach(), eps)
    target_rl, mass_r = row_normalize(alignment.match_posterior.detach().transpose(0, 1), eps)
    logits = F.normalize(left, dim=-1, eps=eps) @ F.normalize(right, dim=-1, eps=eps).transpose(0, 1)
    logits = logits / temperature
    left_loss = -(target_lr * F.log_softmax(logits, dim=-1)).sum(-1)
    right_loss = -(target_rl * F.log_softmax(logits.transpose(0, 1), dim=-1)).sum(-1)
    loss_l = (left_loss * mass_l).sum() / mass_l.sum().clamp_min(eps)
    loss_r = (right_loss * mass_r).sum() / mass_r.sum().clamp_min(eps)
    return .5 * (loss_l + loss_r)


def match_mass_loss(alignment: SoftAlignment, min_match_mass=.4):
    if not 0 <= min_match_mass <= 1:
        raise ValueError("min_match_mass must be in [0,1]")
    left = alignment.left_match_mass.mean()
    right = alignment.right_match_mass.mean()
    floor = left.new_tensor(float(min_match_mass))
    return .5 * ((floor - left).clamp_min(0).square()
                 + (floor - right).clamp_min(0).square())


def terminal_alignment_loss(left: Tensor, right: Tensor):
    return 1 - F.cosine_similarity(left[-1:], right[-1:], dim=-1).mean()


def _distribution_ce(pred: Tensor, target: Tensor, eps=1e-8):
    pred = pred / pred.sum(-1, keepdim=True).clamp_min(eps)
    target = target / target.sum(-1, keepdim=True).clamp_min(eps)
    weight = (target.sum(-1) > 0).to(pred.dtype)
    value = -(target * pred.clamp_min(eps).log()).sum(-1)
    return (value * weight).sum() / weight.sum().clamp_min(1)


def cycle_consistency_loss(ab: SoftAlignment, bc: SoftAlignment, ac: SoftAlignment, eps=1e-8):
    """A->B->C should agree with direct A->C, with gradients to both routes."""
    pab, _ = row_normalize(ab.match_posterior, eps)
    pbc, _ = row_normalize(bc.match_posterior, eps)
    pac, _ = row_normalize(ac.match_posterior, eps)
    composed = pab @ pbc
    # Symmetric stop-target construction avoids a single branch acting as a
    # permanently privileged teacher while preventing both sides chasing each
    # other within the same cross-entropy term.
    return .5 * (
        _distribution_ce(composed, pac.detach(), eps)
        + _distribution_ce(pac, composed.detach(), eps)
    )


def pair_progress_loss(left: Tensor, right: Tensor, alignment: SoftAlignment, *,
                       contrastive_temperature=.1, min_match_mass=.4,
                       nce_weight=1.0, mass_weight=1.0, terminal_weight=1.0):
    if any(not math.isfinite(v) or v < 0 for v in
           (nce_weight, mass_weight, terminal_weight)):
        raise ValueError("Progress loss weights must be finite nonnegative")
    parts = {
        "nce": alignment_weighted_infonce(
            left, right, alignment, temperature=contrastive_temperature),
        "mass": match_mass_loss(alignment, min_match_mass=min_match_mass),
        "terminal": terminal_alignment_loss(left, right),
    }
    total = (nce_weight * parts["nce"] + mass_weight * parts["mass"]
             + terminal_weight * parts["terminal"])
    return total, parts


def shared_transition_score(alignment: SoftAlignment):
    """Posterior support that adjacent left states map to adjacent right states."""
    posterior = alignment.match_posterior
    if posterior.shape[0] < 2 or posterior.shape[1] < 2:
        return posterior.new_zeros(max(posterior.shape[0] - 1, 0))
    return (posterior[:-1, :-1] * posterior[1:, 1:]).sum(-1)


def normalized_entropy(distribution: Tensor, eps=1e-8):
    if distribution.ndim < 1 or distribution.shape[-1] < 1:
        raise ValueError("Distribution must have a nonempty class axis")
    p = distribution / distribution.sum(-1, keepdim=True).clamp_min(eps)
    entropy = -(p * p.clamp_min(eps).log()).sum(-1)
    denom = math.log(distribution.shape[-1]) if distribution.shape[-1] > 1 else 1.0
    return entropy / denom


def project_current_to_states(current: Tensor, prompt_chunks: Tensor,
                              state_chunk_support: Tensor, *, temperature=.1, eps=1e-8):
    """CRPA current->prompt chunk posterior projected onto predicted s_i support."""
    if (current.ndim != 2 or prompt_chunks.ndim != 2
            or current.shape[-1] != prompt_chunks.shape[-1]
            or state_chunk_support.ndim != 2
            or state_chunk_support.shape[1] != prompt_chunks.shape[0]):
        raise ValueError("Current/prompt/support shapes are incompatible")
    if (state_chunk_support < 0).any() or not torch.isfinite(state_chunk_support).all():
        raise ValueError("State chunk support must be finite nonnegative")
    q = F.normalize(current, dim=-1, eps=eps) @ F.normalize(
        prompt_chunks, dim=-1, eps=eps).transpose(0, 1)
    q = F.softmax(q / temperature, dim=-1)
    state_mass = q @ state_chunk_support.transpose(0, 1)
    state = state_mass / state_mass.sum(-1, keepdim=True).clamp_min(eps)
    confidence = 1 - normalized_entropy(state, eps)
    valid = state_mass.sum(-1) > eps
    return {"chunk_posterior": q, "state_posterior": state,
            "confidence": confidence, "valid": valid}


def effect_crossing_target(reference_state: Tensor, current_state: Tensor):
    """Soft P(reference<=i,current>=i+1) for each ordered transition."""
    if (reference_state.shape != current_state.shape or reference_state.ndim != 2
            or reference_state.shape[1] < 2):
        raise ValueError("Need matching [B,J+1] state distributions")
    before = reference_state.cumsum(-1)[:, :-1]
    after = current_state.flip(-1).cumsum(-1).flip(-1)[:, 1:]
    return (before * after).clamp(0, 1)
