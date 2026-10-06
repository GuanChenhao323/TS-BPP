"""Equivalent execution kernels for the existing match/drop CRPA objective.

No score, topology, target, loss coefficient or gradient stop is changed here.
The lattice is evaluated a whole anti-diagonal at a time. Exact endpoint joints
are computed in blocks, NOT approximated by marginal products. Joint outputs
still have cubic total size O(N*M*(N+M)); this module does not claim otherwise.
"""
from __future__ import annotations

import torch
from torch import Tensor
from torch.nn.utils.rnn import pad_sequence


def pack_progress_chunks(chunks: list[Tensor], dim: int) -> tuple[Tensor, Tensor | None]:
    """Batch independent content readouts; padding never becomes a real token."""
    if not chunks:
        raise ValueError("Progress prompt needs nonempty chunks")
    first = chunks[0]
    if not isinstance(first, Tensor):
        raise ValueError("Progress chunks must be tensors")
    for chunk in chunks:
        if (not isinstance(chunk, Tensor) or chunk.ndim != 2
                or chunk.shape[-1] != dim or len(chunk) < 1
                or not chunk.is_floating_point()
                or chunk.device != first.device or chunk.dtype != first.dtype):
            raise ValueError("Progress chunks must be nonempty floating [N,D] on one device/dtype")
    lengths = [len(chunk) for chunk in chunks]
    if len(set(lengths)) == 1:
        return torch.stack(chunks), None
    tokens = pad_sequence(chunks, batch_first=True, padding_value=0.)
    lengths_t = torch.tensor(lengths, device=tokens.device)
    padding = torch.arange(tokens.shape[1], device=tokens.device)[None] >= lengths_t[:, None]
    return tokens, padding


def _forward_lattice(scores: Tensor, drop: Tensor) -> Tensor:
    """Inclusive (N+1)x(M+1) forward log partitions, with live autograd."""
    n, m = scores.shape
    # Bands store vertices at i+j=d, ordered by i. Every vertex in a band
    # depends only on the two preceding bands. No tensor is mutated in-place.
    bands = [scores.new_zeros(1)]
    starts = [0]
    offsets = [0]
    for diagonal in range(1, n + m + 1):
        start, stop = max(0, diagonal - m), min(n, diagonal)
        i = torch.arange(start, stop + 1, device=scores.device)
        j = diagonal - i
        previous = bands[-1]
        previous_start = starts[-1]
        left_index = (i - 1 - previous_start).clamp(0, len(previous) - 1)
        right_index = (i - previous_start).clamp(0, len(previous) - 1)
        left = (previous[left_index] + drop).masked_fill(i == 0, -torch.inf)
        right = (previous[right_index] + drop).masked_fill(j == 0, -torch.inf)
        if diagonal >= 2:
            prior = bands[-2]
            match_index = (i - 1 - starts[-2]).clamp(0, len(prior) - 1)
            match = (prior[match_index] + scores[(i - 1).clamp(0, n - 1),
                                                   (j - 1).clamp(0, m - 1)])
            match = match.masked_fill((i == 0) | (j == 0), -torch.inf)
        else:
            match = scores.new_full(i.shape, -torch.inf)
        value = torch.logsumexp(torch.stack((left, right, match)), dim=0)
        offsets.append(offsets[-1] + len(previous))
        starts.append(start)
        bands.append(value)
    # Reassemble without a Python operation per cell or a CopySlices chain.
    i = torch.arange(n + 1, device=scores.device)[:, None]
    j = torch.arange(m + 1, device=scores.device)[None, :]
    diagonal = i + j
    base = torch.tensor(offsets, device=scores.device)[diagonal]
    start = torch.tensor(starts, device=scores.device)[diagonal]
    index = base + i - start
    return torch.cat(bands)[index]


def _left_endpoint_joints(scores: Tensor, alpha: Tensor, beta: Tensor,
                          drop: Tensor, log_z: Tensor, block_rows: int = 16) -> Tensor:
    """Exact P((i,j) matched AND (i+1,k) matched), allowing right drops."""
    n, m = scores.shape
    if n < 2 or m < 2:
        return scores.new_zeros(max(n - 1, 0), m, m)
    j = torch.arange(m, device=scores.device)[:, None]
    k = torch.arange(m, device=scores.device)[None, :]
    upper = j < k
    gaps = (k - j - 1) * drop
    pieces = []
    for lo in range(0, n - 1, block_rows):
        hi = min(lo + block_rows, n - 1)
        # Keep the original order of the scalar log-probability additions.
        log_p = alpha[lo:hi, :m, None] + scores[lo:hi, :, None]
        log_p = log_p + gaps[None]
        log_p = log_p + scores[lo + 1:hi + 1, None, :]
        log_p = log_p + beta[lo + 2:hi + 2, None, 1:m + 1] - log_z
        pieces.append(log_p.masked_fill(~upper[None], -torch.inf).exp())
    return torch.cat(pieces, dim=0)


def exact_alignment_posteriors(scores: Tensor, drop: Tensor):
    """Same pair-HMM posterior tensors as the scalar implementation.

    Called inside the aligner's existing disabled-autocast FP32 scope. No
    precision promotion or detach is introduced by the execution optimization.
    """
    if (scores.ndim != 2 or min(scores.shape) < 1 or not scores.is_floating_point()
            or drop.ndim != 0 or scores.device != drop.device or scores.dtype != drop.dtype):
        raise ValueError("Expected nonempty pair scores and a same-dtype scalar drop score")
    alpha = _forward_lattice(scores, drop)
    beta = _forward_lattice(scores.flip((0, 1)), drop).flip((0, 1))
    log_z = alpha[-1, -1]
    match = (alpha[:-1, :-1] + scores + beta[1:, 1:] - log_z).exp()
    left_drop = (alpha[:-1, :] + drop + beta[1:, :] - log_z).exp().sum(-1)
    right_drop = (alpha[:, :-1] + drop + beta[:, 1:] - log_z).exp().sum(0)
    left_joint = _left_endpoint_joints(scores, alpha, beta, drop, log_z)
    right_joint = _left_endpoint_joints(scores.T, alpha.T, beta.T, drop, log_z)
    return match, left_drop, right_drop, log_z, left_joint, right_joint
