"""Finite observed state candidates for a sparse prompt (M6.4 candidate protocol).

This is timestamp selection, not an observability/completion label or a gate.
Inputs contain only predicted boundaries and already supplied token metadata.
No timestamps, boundaries, or missing observations are inferred or repaired.
"""

from dataclasses import dataclass
from enum import IntEnum
import math

import torch
from torch import Tensor


TIME_TOLERANCE_SECONDS = 1e-9  # float64 clock accumulation only, never a frame interval
VISION, PROPRIO, ACTION = 0, 1, 2


class WindowSupport(IntEnum):
    NONE = 0
    PRE_ONLY = 1
    POST_ONLY = 2
    BOTH = 3
    EXACT = 4


@dataclass
class StateEvidenceWindows:
    candidate_mask: Tensor   # bool [S,N]; before_mask | after_mask
    before_mask: Tensor      # bool [S,N]
    after_mask: Tensor       # bool [S,N]; includes exact observations
    diagnostics: dict[str, Tensor]


def _support_codes(before: Tensor, after: Tensor, exact: Tensor) -> Tensor:
    result = before.long() + 2 * after.long()
    return result.masked_fill(exact, int(WindowSupport.EXACT))


@torch.no_grad()
def select_state_evidence_windows(
    boundaries: Tensor, token_times: Tensor, modality_ids: Tensor,
    source_ids: Tensor, terminal_mask: Tensor, *, max_distance_seconds: float = 1.0,
) -> StateEvidenceWindows:
    """Choose up to one pre/post observed timestamp per state and source.

    S=J+1 >= 2, N may be zero. Source IDs identify individual cameras/proprio
    keys, must be nonnegative for observations and -1 for actions, and may be
    noncontiguous. A source cannot mix modalities. Multiple region tokens with
    the exact same source and timestamp are all retained; source IDs must not
    collapse distinct cameras. This identity is the caller's audited contract.

    Every state independently retrieves one nearest pre and one nearest post
    timestamp per actual source within the finite radius. Candidate sets can
    overlap. Terminal states include the real endpoint and preceding evidence;
    an earlier source retains its own timestamp, never the endpoint's label.

    Range and distance comparisons use float64 and a fixed 1e-9 second
    tolerance; this does not restore precision already lost in float32 input.
    Values within that tolerance of a boundary are classified exact/post, not
    also pre. Frame identity uses exact source/time equality, not this tolerance.
    Shared source frames are explicitly counted, including their region tokens.

    Diagnostics: source_ids[K], bounds[S,2], support_codes[S] and
    source_support_codes[S,K]; selected times/offsets/distances[S,K,2] have NaN
    for missing pre/post, first token indices[S,K,2] use -1. EXACT takes priority
    over BOTH. Aggregate BOTH may span different sources; paired_source_count
    reports sources with an actual pre/post pair. All results are detached.
    """
    values = (boundaries, token_times, modality_ids, source_ids, terminal_mask)
    if not all(isinstance(value, Tensor) for value in values):
        raise TypeError("Boundaries and token metadata must be tensors")
    if boundaries.ndim != 1 or boundaries.numel() < 2 or token_times.ndim != 1:
        raise ValueError("Expected boundaries[S>=2] and token_times[N]")
    if boundaries.dtype not in (torch.float32, torch.float64) or token_times.dtype not in (torch.float32, torch.float64):
        raise TypeError("Clock tensors must be float32 or float64; comparisons use float64")
    if any(value.shape != token_times.shape for value in (modality_ids, source_ids, terminal_mask)):
        raise ValueError("Token metadata must share shape [N]")
    if any(value.device != boundaries.device for value in values):
        raise ValueError("All metadata must share one device")
    if any(value.dtype not in (torch.int32, torch.int64) for value in (modality_ids, source_ids)):
        raise TypeError("Modality and source IDs must be integer tensors")
    if terminal_mask.dtype != torch.bool:
        raise TypeError("terminal_mask must be boolean")
    if isinstance(max_distance_seconds, bool) or not math.isfinite(max_distance_seconds) or max_distance_seconds < 0:
        raise ValueError("max_distance_seconds must be finite and nonnegative")
    b, t = boundaries.detach().double(), token_times.detach().double()
    if not torch.isfinite(b).all() or not torch.isfinite(t).all() or not (b[1:] > b[:-1]).all():
        raise ValueError("Times must be finite and boundaries strictly increasing")
    if ((modality_ids < VISION) | (modality_ids > ACTION)).any():
        raise ValueError("Unknown token modality")
    observed = modality_ids != ACTION
    if (source_ids[observed] < 0).any() or (source_ids[~observed] != -1).any():
        raise ValueError("Observation sources must be nonnegative; action sources must be -1")
    if (terminal_mask & ~observed).any():
        raise ValueError("Actions cannot be terminal observations")
    tol = TIME_TOLERANCE_SECONDS
    if ((t[terminal_mask] - b[-1]).abs() > tol).any():
        raise ValueError("Real terminal observation times must equal the final boundary")
    sources = source_ids[observed].unique(sorted=True).long()
    for source in sources:
        if modality_ids[source_ids == source].unique().numel() != 1:
            raise ValueError("One source ID cannot mix camera and proprio modalities")

    bounds = torch.stack((torch.maximum(b[:1], b - max_distance_seconds),
                          torch.minimum(b[-1:], b + max_distance_seconds)), -1)
    delta = t.unsqueeze(0) - b.unsqueeze(1)
    in_range = (t.unsqueeze(0) >= bounds[:, :1] - tol) & (t.unsqueeze(0) <= bounds[:, 1:] + tol)
    available = in_range & observed.unsqueeze(0)
    if not terminal_mask.any():
        available[-1] = False  # A terminal prototype still requires the real endpoint observation.
    pre_candidates = available & (delta < -tol)
    post_candidates = available & (delta >= -tol)
    pre_candidates[0] = False
    before = torch.zeros_like(available)
    after = torch.zeros_like(available)
    s_count, n_tokens, n_sources = len(b), len(t), len(sources)
    selected_times = t.new_full((s_count, n_sources, 2), float("nan"))
    first_indices = torch.full((s_count, n_sources, 2), -1, dtype=torch.long, device=b.device)
    token_counts = torch.zeros_like(first_indices)
    indices = torch.arange(n_tokens, device=b.device)
    for source_index, source in enumerate(sources):
        source_mask = source_ids == source
        pre = pre_candidates & source_mask.unsqueeze(0)
        post = post_candidates & source_mask.unsqueeze(0)
        nearest_pre = t.unsqueeze(0).expand_as(pre).masked_fill(~pre, -torch.inf).max(-1).values
        nearest_post = t.unsqueeze(0).expand_as(post).masked_fill(~post, torch.inf).min(-1).values
        for side, candidates, nearest in ((0, pre, nearest_pre), (1, post, nearest_post)):
            selected = candidates & (t.unsqueeze(0) == nearest.unsqueeze(1))
            if side == 0:
                before |= selected
            else:
                after |= selected
            present = selected.any(-1)
            selected_times[:, source_index, side] = nearest.masked_fill(~present, float("nan"))
            first = indices.unsqueeze(0).expand_as(selected).masked_fill(~selected, n_tokens).min(-1).values
            first_indices[:, source_index, side] = first.masked_fill(~present, -1)
            token_counts[:, source_index, side] = selected.sum(-1)
    candidate = before | after
    offsets = selected_times - b[:, None, None]
    present = first_indices >= 0
    source_exact = ((offsets.abs() <= tol) & present).any(-1)
    support = _support_codes(present[..., 0].any(-1), present[..., 1].any(-1), source_exact.any(-1))
    source_support = _support_codes(present[..., 0], present[..., 1], source_exact)
    token_reuse = candidate.sum(0)
    frame_reuse = torch.zeros_like(first_indices)
    if n_tokens:
        frame_reuse = token_reuse[first_indices.clamp_min(0)].masked_fill(~present, 0)
    diagnostics = {
        "source_ids": sources, "bounds": bounds,
        "support_codes": support, "source_support_codes": source_support,
        "selected_times": selected_times, "selected_time_offsets": offsets,
        "selected_distances": offsets.abs(), "selected_first_token_indices": first_indices,
        "selected_token_counts": token_counts, "token_reuse_counts": token_reuse,
        "selected_frame_state_counts": frame_reuse,
        "paired_source_count": (present[..., 0] & present[..., 1]).sum(-1),
        "max_distance_seconds": b.new_tensor(max_distance_seconds),
        "time_tolerance_seconds": b.new_tensor(tol),
    }
    return StateEvidenceWindows(candidate, before, after, diagnostics)
