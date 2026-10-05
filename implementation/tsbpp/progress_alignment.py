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
class ProgressAlignmentConfig:
    temperature: float = .1
    drop_score: float = -1.0
    contrastive_temperature: float = .1
    min_match_mass: float = .4
    nce_weight: float = 1.0
    mass_weight: float = 1.0
    terminal_weight: float = .25
    cycle_weight: float = 1.0
    target_temperature: float = .1
    content_anchor_weight: float = .1
    score_mode: str = "dual_softmax"

    def __post_init__(self):
        positive = (self.temperature, self.contrastive_temperature,
                    self.target_temperature)
        nonnegative = (self.nce_weight, self.mass_weight,
                       self.terminal_weight, self.cycle_weight,
                       self.content_anchor_weight)
        if (any(not math.isfinite(v) or v <= 0 for v in positive)
                or not math.isfinite(self.drop_score)
                or not 0 <= self.min_match_mass <= 1
                or any(not math.isfinite(v) or v < 0 for v in nonnegative)
                or self.score_mode not in {"dual_softmax", "raw_cosine"}):
            raise ValueError("Invalid CRPA alignment configuration")


@dataclass(frozen=True)
class SoftAlignment:
    match_posterior: Tensor          # [Na,Nb]
    left_drop_posterior: Tensor      # [Na]
    right_drop_posterior: Tensor     # [Nb]
    log_partition: Tensor            # scalar
    pair_scores: Tensor              # [Na,Nb]
    left_transition_posterior: Tensor | None = None  # [Na-1,Nb,Nb], exact j<k joint posterior
    right_transition_posterior: Tensor | None = None # [Nb-1,Na,Na], exact i<k joint posterior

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
        # Cheap anti-collapse content anchor.  It reconstructs only a detached
        # state-content summary from z; no time/index/action/GT signal enters.
        self.content_decoder = nn.Sequential(
            nn.Linear(progress_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, dim))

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
        # Keep progress geometry and the global DP in fp32 under native bf16
        # training. The cast remains differentiable to the shared encoder.
        return F.normalize(encoded.float(), dim=-1, eps=1e-8)

    def encode_chunks(self, chunks: list[Tensor]) -> Tensor:
        if not chunks:
            raise ValueError("Progress prompt needs nonempty chunks")
        rows = []
        for chunk in chunks:
            if chunk.ndim != 2:
                raise ValueError("Each progress chunk must be [N,D]")
            rows.append(self._pool(chunk.unsqueeze(0))[0])
        return torch.stack(rows)

    def encode_current(self, current_tokens: Tensor, padding_mask: Tensor | None = None) -> Tensor:
        return self._pool(current_tokens, padding_mask=padding_mask)

    def content_targets(self, chunks: list[Tensor]) -> Tensor:
        """Detached per-chunk state-content summaries for anti-collapse anchoring."""
        if not chunks:
            raise ValueError("Progress prompt needs nonempty chunks")
        targets = []
        for chunk in chunks:
            if (chunk.ndim != 2 or chunk.shape[-1] != self.dim
                    or not chunk.is_floating_point() or not torch.isfinite(chunk).all()
                    or len(chunk) < 1):
                raise ValueError("Progress content target chunks must be finite [N,D]")
            # Functional LN keeps the reconstruction target independent of the
            # trainable pooling LayerNorm parameters; target-side gradients are
            # stopped below, including to the shared visual backbone.
            summary = F.layer_norm(chunk, (self.dim,)).mean(0)
            targets.append(F.normalize(summary, dim=-1, eps=1e-8))
        return torch.stack(targets).detach()

    def content_anchor_loss(self, progress: Tensor, targets: Tensor) -> Tensor:
        """Prevent a constant progress code without imposing a time/stage label."""
        if (progress.ndim != 2 or targets.ndim != 2
                or progress.shape[0] != targets.shape[0]
                or progress.shape[1] != self.progress_dim
                or targets.shape[1] != self.dim
                or not torch.isfinite(progress).all()
                or not torch.isfinite(targets).all()):
            raise ValueError("Progress/content anchor shapes are incompatible")
        prediction = F.normalize(self.content_decoder(progress), dim=-1, eps=1e-8)
        return (1 - F.cosine_similarity(prediction, targets.detach(), dim=-1)).mean()


class SoftMonotoneAligner(nn.Module):
    """Differentiable pair-HMM over match/drop monotone paths."""
    def __init__(self, temperature=.1, drop_score=-1.0, score_mode="dual_softmax"):
        super().__init__()
        if (not math.isfinite(temperature) or temperature <= 0
                or not math.isfinite(drop_score)
                or score_mode not in {"dual_softmax", "raw_cosine"}):
            raise ValueError("Require valid temperature, drop score and match-score mode")
        self.temperature = float(temperature)
        self.drop_score = float(drop_score)
        self.score_mode = score_mode

    @staticmethod
    def _logsumexp(values):
        return torch.logsumexp(torch.stack(values), dim=0)

    def forward(self, left: Tensor, right: Tensor) -> SoftAlignment:
        # Explicitly disable surrounding AMP: casting inputs alone cannot stop
        # an autocast matmul from turning the whole lattice into BF16.
        with torch.autocast(device_type=left.device.type, enabled=False):
            return self._forward_fp32(left, right)

    def _forward_fp32(self, left: Tensor, right: Tensor) -> SoftAlignment:
        if (left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[1]
                or left.shape[0] < 1 or right.shape[0] < 1
                or not left.is_floating_point() or not right.is_floating_point()
                or left.device != right.device):
            raise ValueError("Aligner needs nonempty floating [N,D]/[M,D] on one device")
        if not torch.isfinite(left).all() or not torch.isfinite(right).all():
            raise ValueError("Progress embeddings must be finite")
        # CRPA alignment is a numerically sensitive global dynamic program.
        # Keep it in fp32 even when the surrounding BPP run uses bf16. Casts
        # remain differentiable back to the shared encoder.
        left_n = F.normalize(left.float(), dim=-1, eps=1e-8)
        right_n = F.normalize(right.float(), dim=-1, eps=1e-8)
        similarity = left_n @ right_n.transpose(0, 1) / self.temperature
        if self.score_mode == "dual_softmax":
            # Raw cosine + a fixed drop penalty forces a near-diagonal match even
            # for unrelated/constant sequences. Bidirectional distinctiveness
            # instead rewards a match only when it is preferred from both axes.
            scores = (F.log_softmax(similarity, dim=-1)
                      + F.log_softmax(similarity, dim=-2))
        else:
            # Retained only as an explicit ablation / backward diagnostic.
            scores = similarity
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

        # Exact joint posterior for two consecutive chunks on one axis both
        # being matched, while any number of chunks on the other axis may be
        # dropped between their matched endpoints.
        left_transition = scores.new_zeros(max(n - 1, 0), m, m)
        for i in range(n - 1):
            for j in range(m - 1):
                for k in range(j + 1, m):
                    log_p = (alpha[i][j] + scores[i, j]
                             + (k - j - 1) * drop + scores[i + 1, k]
                             + beta[i + 2][k + 1] - log_z)
                    left_transition[i, j, k] = log_p.exp()
        right_transition = scores.new_zeros(max(m - 1, 0), n, n)
        for j in range(m - 1):
            for i in range(n - 1):
                for k in range(i + 1, n):
                    log_p = (alpha[i][j] + scores[i, j]
                             + (k - i - 1) * drop + scores[k, j + 1]
                             + beta[k + 1][j + 2] - log_z)
                    right_transition[j, i, k] = log_p.exp()
        return SoftAlignment(match, left_drop, right_drop, log_z, scores,
                             left_transition, right_transition)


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


def _directional_alignment_distribution(alignment: SoftAlignment, reverse=False, eps=1e-8):
    """Row-stochastic match + explicit DROP distribution for one direction."""
    match = alignment.match_posterior.transpose(0, 1) if reverse else alignment.match_posterior
    drop = alignment.right_drop_posterior if reverse else alignment.left_drop_posterior
    total = match.sum(-1) + drop
    if not torch.isfinite(total).all() or (total <= 0).any():
        raise ValueError("Alignment posterior does not define a directional distribution")
    match = match / total[:, None].clamp_min(eps)
    drop = drop / total.clamp_min(eps)
    return match, drop


def _directional_cycle(first_match, first_drop, second_match, second_drop,
                       direct_match, direct_drop, eps=1e-8):
    if first_match.shape[1] != second_match.shape[0]:
        raise ValueError("Cycle alignment axes do not compose")
    composed_match = first_match @ second_match
    composed_drop = first_drop + first_match @ second_drop
    composed = torch.cat((composed_match, composed_drop[:, None]), dim=-1)
    direct = torch.cat((direct_match, direct_drop[:, None]), dim=-1)
    # Both are already row stochastic (up to fp error). Symmetric stop-target
    # CE lets both paths learn without declaring either a permanent teacher.
    return .5 * (
        _distribution_ce(composed, direct.detach(), eps)
        + _distribution_ce(direct, composed.detach(), eps)
    )


def cycle_consistency_loss(ab: SoftAlignment, bc: SoftAlignment, ac: SoftAlignment, eps=1e-8):
    """Drop-aware A/B/C transitivity in all three directions.

    Row-normalizing only the match matrix makes a nearly-all-drop alignment look
    confidently cyclic.  We preserve the explicit DROP outcome while composing:
    A dropped in A->B stays dropped; A matched to a B that drops in B->C also
    becomes dropped in A->C.
    """
    ab_f, ab_d = _directional_alignment_distribution(ab, False, eps)
    ab_r, ba_d = _directional_alignment_distribution(ab, True, eps)
    bc_f, bc_d = _directional_alignment_distribution(bc, False, eps)
    bc_r, cb_d = _directional_alignment_distribution(bc, True, eps)
    ac_f, ac_d = _directional_alignment_distribution(ac, False, eps)
    ac_r, ca_d = _directional_alignment_distribution(ac, True, eps)
    losses = (
        _directional_cycle(ab_f, ab_d, bc_f, bc_d, ac_f, ac_d, eps),  # A->B->C vs A->C
        _directional_cycle(ab_r, ba_d, ac_f, ac_d, bc_f, bc_d, eps),  # B->A->C vs B->C
        _directional_cycle(ac_r, ca_d, ab_f, ab_d, bc_r, cb_d, eps),  # C->A->B vs C->B
    )
    return torch.stack(losses).mean()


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


def _change_magnitude(sequence: Tensor, start: Tensor, stop: Tensor, eps=1e-8):
    """Unit-bounded state-content displacement between indexed endpoints."""
    normalized = F.normalize(sequence.float(), dim=-1, eps=eps)
    delta = normalized[stop] - normalized[start]
    return (delta.norm(dim=-1) / 2).clamp(0, 1)


def shared_transition_scores(alignment: SoftAlignment, left: Tensor, right: Tensor):
    """Cross-realization shared-change salience for both prompt axes.

    Mere monotone correspondence is NOT a boundary target.  For source
    transition i->i+1, use the exact probability that both endpoints are
    matched in one pair-HMM path, allow arbitrary dropped chunks in the other
    realization, and weight each possible matched interval by geometric mean
    state-content displacement.  Long mutually alignable but nearly unchanged
    stretches therefore remain low-boundary evidence.
    """
    n, m = alignment.match_posterior.shape
    if alignment.left_transition_posterior is None or alignment.right_transition_posterior is None:
        raise ValueError("Shared boundary targets require exact transition joint posteriors")
    if (left.ndim != 2 or right.ndim != 2
            or left.shape[0] != n or right.shape[0] != m
            or left.shape[1] != right.shape[1]
            or left.device != right.device):
        raise ValueError("Shared transition scoring requires aligned [N,D]/[M,D] embeddings")
    left_local = (_change_magnitude(
        left, torch.arange(n - 1, device=left.device),
        torch.arange(1, n, device=left.device)) if n > 1 else left.new_zeros(0))
    right_local = (_change_magnitude(
        right, torch.arange(m - 1, device=right.device),
        torch.arange(1, m, device=right.device)) if m > 1 else right.new_zeros(0))

    left_score = left.new_zeros(max(n - 1, 0), dtype=torch.float32)
    for i in range(n - 1):
        joint = alignment.left_transition_posterior[i]
        jk = (joint > 0).nonzero(as_tuple=False)
        if len(jk):
            other = _change_magnitude(right, jk[:, 0], jk[:, 1])
            left_score[i] = (joint[jk[:, 0], jk[:, 1]]
                             * torch.sqrt(left_local[i] * other)).sum()
    right_score = right.new_zeros(max(m - 1, 0), dtype=torch.float32)
    for j in range(m - 1):
        joint = alignment.right_transition_posterior[j]
        ik = (joint > 0).nonzero(as_tuple=False)
        if len(ik):
            other = _change_magnitude(left, ik[:, 0], ik[:, 1])
            right_score[j] = (joint[ik[:, 0], ik[:, 1]]
                              * torch.sqrt(right_local[j] * other)).sum()
    return left_score.clamp(0, 1), right_score.clamp(0, 1)


def shared_transition_weights(alignment: SoftAlignment):
    """Confidence that both endpoints of a source transition are match-supported.

    Exact joint endpoint-match mass is the observability/confidence weight;
    salience above says whether a shared state change actually occurred.
    """
    if alignment.left_transition_posterior is None or alignment.right_transition_posterior is None:
        raise ValueError("Shared boundary weights require exact transition joint posteriors")
    left = alignment.left_transition_posterior.sum(dim=(-1, -2)).detach().clamp(0, 1)
    right = alignment.right_transition_posterior.sum(dim=(-1, -2)).detach().clamp(0, 1)
    return left, right


def shared_transition_score(alignment: SoftAlignment, left: Tensor, right: Tensor):
    """Backward-compatible left-axis shorthand."""
    return shared_transition_scores(alignment, left, right)[0]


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
    # .float() alone does not disable autocast for matmul. Weak targets must
    # use the documented FP32 geometry even inside BF16 policy execution.
    with torch.autocast(device_type=current.device.type, enabled=False):
        q = F.normalize(current.float(), dim=-1, eps=eps) @ F.normalize(
            prompt_chunks.float(), dim=-1, eps=eps).transpose(0, 1)
        q = F.softmax(q / temperature, dim=-1)
        state_mass = q @ state_chunk_support.float().transpose(0, 1)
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


def requirement_consistency_loss(states_a: Tensor, states_b: Tensor,
                                 transitions_a: Tensor, transitions_b: Tensor,
                                 state_support_a: Tensor, state_support_b: Tensor,
                                 transition_support_a: Tensor, transition_support_b: Tensor,
                                 alignment: SoftAlignment, eps=1e-8):
    """Align final s/g content through detached CRPA chunk correspondence.

    Supports are model-predicted expected selector mass, not labels.  CRPA
    posterior is detached here so this objective shapes the requirement
    representation rather than letting s/g choose easier progress targets.
    """
    if (states_a.ndim != 2 or states_b.ndim != 2
            or transitions_a.ndim != 3 or transitions_b.ndim != 3
            or state_support_a.shape != (states_a.shape[0], alignment.match_posterior.shape[0])
            or state_support_b.shape != (states_b.shape[0], alignment.match_posterior.shape[1])
            or transition_support_a.shape != (transitions_a.shape[0], alignment.match_posterior.shape[0])
            or transition_support_b.shape != (transitions_b.shape[0], alignment.match_posterior.shape[1])):
        raise ValueError("Requirement tensors/supports do not match CRPA chunk axes")
    posterior = alignment.match_posterior.detach()

    def weighted_cosine(left, right, support_left, support_right):
        affinity = (support_left.float() @ posterior.float()
                    @ support_right.float().transpose(0, 1))
        if left.ndim == 3:
            left = left.mean(1)
            right = right.mean(1)
        similarity = F.normalize(left, dim=-1, eps=eps) @ F.normalize(
            right, dim=-1, eps=eps).transpose(0, 1)
        weight = affinity.detach()
        denominator = weight.sum()
        if not bool(denominator > eps):
            return similarity.reshape(-1)[:0].sum(), 0.
        return ((1 - similarity) * weight).sum() / denominator, float(denominator.detach())

    state_loss, state_mass = weighted_cosine(
        states_a, states_b, state_support_a, state_support_b)
    transition_loss, transition_mass = weighted_cosine(
        transitions_a, transitions_b, transition_support_a, transition_support_b)
    total_mass = state_mass + transition_mass
    if total_mass <= 0:
        return state_loss + transition_loss, {
            "state_mass": state_mass, "transition_mass": transition_mass}
    total = (state_loss * state_mass + transition_loss * transition_mass) / total_mass
    return total, {"state_mass": state_mass, "transition_mass": transition_mass}


def progress_boundary_loss(boundary_logits: Tensor, chunk_action_masks: Tensor,
                           shared_transition: Tensor, *, target_weight: Tensor | None = None,
                           eps=1e-6):
    """Interval-level W boundary objective from shared progress transitions.

    A CRPA transition only says that a shared progress change occurred between
    two prompt observations.  It does not invent an exact 20Hz event frame.
    For each nonterminal source chunk, supervise the probability that *at least
    one* predicted boundary occurs in that real action interval.
    """
    if (boundary_logits.ndim != 1 or chunk_action_masks.ndim != 2
            or chunk_action_masks.shape[1] != len(boundary_logits)
            or chunk_action_masks.dtype != torch.bool
            or shared_transition.ndim != 1
            or len(shared_transition) != chunk_action_masks.shape[0] - 1):
        raise ValueError("Boundary logits/chunk intervals/shared transitions disagree")
    target = shared_transition.detach().float().clamp(0, 1)
    if target_weight is None:
        target_weight = torch.ones_like(target)
    else:
        if (target_weight.shape != target.shape or not torch.isfinite(target_weight).all()
                or (target_weight < 0).any()):
            raise ValueError("Boundary target weights must be finite nonnegative [N-1]")
        target_weight = target_weight.detach().float().clamp(max=1)
    # Probability BCE is unsafe in CUDA autocast. Keep the entire interval
    # objective in FP32, including aggregation, without detaching the logits.
    with torch.autocast(device_type=boundary_logits.device.type, enabled=False):
        boundary_logits_fp32 = boundary_logits.float()
        predictions, observable = [], []
        for index in range(len(target)):
            logits = boundary_logits_fp32[chunk_action_masks[index]]
            if not len(logits):
                predictions.append(boundary_logits_fp32.new_zeros(()))
                observable.append(False)
                continue
            # Stable noisy-OR in log space: p(any)=1-prod(1-sigmoid(l)).
            log_none = F.logsigmoid(-logits).sum()
            predictions.append((1 - log_none.exp()).clamp(eps, 1 - eps))
            observable.append(True)
        prediction = torch.stack(predictions)
        observable = torch.tensor(observable, dtype=torch.bool, device=prediction.device)
        weight = target_weight.to(prediction.device) * observable.to(target_weight.dtype)
        if not bool((weight > 0).any()):
            return boundary_logits_fp32[:0].sum(), 0.
        per_interval = F.binary_cross_entropy(
            prediction, target.to(prediction.device), reduction="none")
        denominator = weight.sum()
        loss = (per_interval * weight).sum() / denominator.clamp_min(eps)
        return loss, float(denominator.detach())


def weak_progress_targets(current_progress: Tensor, prompt_progress: Tensor,
                          state_chunk_support: Tensor, *, temperature=.1,
                          reference_progress: Tensor | None = None,
                          reference_valid: Tensor | None = None,
                          state_support_weight: Tensor | None = None,
                          transition_support_weight: Tensor | None = None,
                          eps=1e-8):
    """Detached W state/effect targets plus continuous uncertainty weights."""
    current = project_current_to_states(
        current_progress, prompt_progress, state_chunk_support,
        temperature=temperature, eps=eps)
    locator_weight = current["confidence"] * current["valid"].to(
        current["confidence"].dtype)
    if state_support_weight is not None:
        if (state_support_weight.ndim != 1
                or len(state_support_weight) != current["state_posterior"].shape[-1]
                or not torch.isfinite(state_support_weight).all()
                or (state_support_weight < 0).any()):
            raise ValueError("State support weight must be finite nonnegative [J+1]")
        support = state_support_weight.float().clamp(max=1)
        locator_weight = locator_weight * (
            current["state_posterior"].float() * support[None]).sum(-1)
    result = {
        "locator_target": current["state_posterior"].detach(),
        "locator_weight": locator_weight.detach(),
        "current_chunk_posterior": current["chunk_posterior"].detach(),
    }
    if reference_progress is None:
        return result
    if (reference_valid is None or reference_valid.shape != current["valid"].shape
            or reference_valid.dtype != torch.bool
            or reference_valid.device != current_progress.device):
        raise ValueError("Reference progress requires explicit row validity")
    reference = project_current_to_states(
        reference_progress, prompt_progress, state_chunk_support,
        temperature=temperature, eps=eps)
    crossing = effect_crossing_target(
        reference["state_posterior"], current["state_posterior"])
    confidence = reference["confidence"] * current["confidence"]
    effect_valid = reference["valid"] & current["valid"] & reference_valid
    # Row confidence applies to every candidate transition; the producer
    # always emits [B,J], including when optional transition support is absent.
    effect_weight = (confidence[:, None]
                     * effect_valid[:, None].to(confidence.dtype)).expand_as(crossing)
    if transition_support_weight is not None:
        if (transition_support_weight.ndim != 1
                or len(transition_support_weight) != crossing.shape[-1]
                or not torch.isfinite(transition_support_weight).all()
                or (transition_support_weight < 0).any()):
            raise ValueError("Transition support weight must be finite nonnegative [J]")
        effect_weight = effect_weight * transition_support_weight.float().clamp(max=1)[None]
    result.update(
        reference_state_posterior=reference["state_posterior"].detach(),
        effect_target=crossing.detach(),
        effect_weight=effect_weight.detach())
    return result


def weak_locator_effect_loss(locator_logits: Tensor, effect_logits: Tensor,
                             targets: dict, *, locator_valid: Tensor,
                             effect_valid: Tensor, eps=1e-8):
    """Consume detached W targets on actual support, without 0 * -inf.

    No valid state / no retained target mass means unknown, not a negative
    example and not a row in the normalization denominator. Masked logit slots
    are never unmasked to obtain a finite loss. FP16/BF16 loss reductions run in
    FP32; FP64 is retained for numerical reference tests.
    """
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("eps must be finite and positive")
    target = targets["locator_target"].detach()
    weight = targets["locator_weight"].detach()
    if (locator_logits.ndim != 2 or not locator_logits.is_floating_point()
            or locator_logits.shape != target.shape
            or locator_valid.shape != target.shape
            or locator_valid.dtype != torch.bool or weight.shape != target.shape[:1]
            or target.device != locator_logits.device
            or weight.device != locator_logits.device
            or locator_valid.device != locator_logits.device):
        raise ValueError("Locator W target/validity shapes or devices disagree")
    if not torch.isfinite(weight).all() or (weight < 0).any():
        raise ValueError("Locator W weights must be finite and nonnegative")
    dtype = torch.float64 if locator_logits.dtype == torch.float64 else torch.float32
    # Do not multiply unknown/invalid placeholders by zero. Eliminate them
    # before arithmetic, and validate only labels on requested real support.
    requested = locator_valid & (weight > 0)[:, None]
    admitted_target = target[requested]
    if (not torch.isfinite(admitted_target).all()
            or (admitted_target < 0).any()):
        raise ValueError("Supported Locator W targets must be finite and nonnegative")
    retained = target.to(dtype).masked_fill(~requested, 0)
    retained_mass = retained.sum(-1)
    locator_rows = (weight > 0) & locator_valid.any(-1) & (retained_mass > eps)
    if bool(locator_rows.any()):
        valid = locator_valid[locator_rows]
        logits = locator_logits[locator_rows].to(dtype)
        if not torch.isfinite(logits[valid]).all():
            raise ValueError("Supported Locator logits must be finite")
        logp = F.log_softmax(logits.masked_fill(~valid, float("-inf")), dim=-1)
        # Zero invalid log-probabilities *after* masked normalization. This
        # keeps their probability exactly zero and their gradient zero.
        logp = logp.masked_fill(~valid, 0)
        ptarget = retained[locator_rows] / retained_mass[locator_rows, None]
        row_weight = weight[locator_rows].to(dtype)
        denominator = row_weight.sum()
        locator = (-(ptarget * logp).sum(-1) * row_weight).sum() / denominator.clamp_min(eps)
        locator_den = float(denominator.detach())
    else:
        locator = locator_logits.reshape(-1)[:0].sum()
        locator_den = 0.

    if "effect_target" not in targets:
        return {"locator": locator, "match": effect_logits.reshape(-1)[:0].sum()}, {
            "locator": locator_den, "match": 0.}
    y, w = targets["effect_target"].detach(), targets["effect_weight"].detach()
    if (effect_logits.ndim != 2 or not effect_logits.is_floating_point()
            or effect_logits.shape != y.shape or effect_valid.shape != y.shape
            or effect_valid.dtype != torch.bool or w.shape != y.shape
            or y.device != effect_logits.device or w.device != effect_logits.device
            or effect_valid.device != effect_logits.device):
        raise ValueError("Effect W target/validity shapes or devices disagree")
    if not torch.isfinite(w).all() or (w < 0).any():
        raise ValueError("Effect W weights must be finite and nonnegative")
    active = effect_valid & (w > 0)
    if bool(active.any()):
        if (not torch.isfinite(y[active]).all()
                or ((y[active] < 0) | (y[active] > 1)).any()
                or not torch.isfinite(effect_logits[active]).all()):
            raise ValueError("Supported effect logits/soft targets must be finite and targets in [0,1]")
        dtype = torch.float64 if effect_logits.dtype == torch.float64 else torch.float32
        per = F.binary_cross_entropy_with_logits(
            effect_logits[active].to(dtype), y[active].to(dtype), reduction="none")
        active_weight = w[active].to(dtype)
        denominator = active_weight.sum()
        match = (per * active_weight).sum() / denominator.clamp_min(eps)
        match_den = float(denominator.detach())
    else:
        match = effect_logits.reshape(-1)[:0].sum()
        match_den = 0.
    return {"locator": locator, "match": match}, {
        "locator": locator_den, "match": match_den}
