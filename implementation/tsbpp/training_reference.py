"""Observed past references shared by training state/effect/action readouts.

Sampling uses source clocks and reset boundaries only, with no stage annotations,
physical predicates, future frames or model predictions. Online references stay
owned by the model's actual execution attempts.
"""
from dataclasses import dataclass, replace
import hashlib

import numpy as np
import torch
from torch import Tensor

from .canonical_joint_batch import ObservedComparisonReference


def sample_past_reference(uid, observation_index, obs_time, manual_reset, *, short_seconds=2.):
    """Reproducible balanced short/long candidates strictly before the query."""
    times, reset = np.asarray(obs_time), np.asarray(manual_reset)
    if (type(observation_index) is not int or times.ndim != 1
            or not 0 <= observation_index < len(times) or reset.shape != times.shape
            or reset.dtype != np.bool_ or not np.isfinite(times).all() or (np.diff(times) <= 0).any()
            or not np.isfinite(short_seconds) or short_seconds <= 0):
        raise ValueError('Require actual ordered source clocks and an explicit reset mask')
    boundaries = np.flatnonzero(reset[:observation_index + 1])
    first = int(boundaries[-1]) if len(boundaries) else 0
    candidates = np.arange(first, observation_index, dtype=np.int64)
    if not len(candidates):
        return None
    short = times[observation_index] - times[candidates] <= short_seconds
    pools = (candidates[short], candidates[~short])
    number = int.from_bytes(hashlib.sha256(f'{uid}:{observation_index}'.encode('utf8')).digest(), 'big')
    pool = pools[number % 2]
    if not len(pool):
        pool = candidates
    return int(pool[(number // 2) % len(pool)])


@dataclass(frozen=True)
class ObservedTrainingReference:
    identities: tuple[ObservedComparisonReference | None, ...]
    tokens: Tensor
    valid: Tensor

    def rows(self, rows):
        return replace(self, identities=tuple(self.identities[row] for row in rows),
                       tokens=self.tokens[rows], valid=self.valid[rows])


def validate_reference_support(reference, *, observation_index, observation_time):
    """Require identity presence to agree with real observation-token support."""
    size = len(observation_index)
    if (len(reference.identities) != size or reference.tokens.ndim != 3
            or reference.valid.dtype != torch.bool
            or reference.valid.shape != reference.tokens.shape[:2]
            or reference.valid.shape[0] != size or observation_time.shape != (size,)):
        raise ValueError('Comparison reference rows and observation-token masks disagree')
    present = torch.tensor([identity is not None for identity in reference.identities],
        dtype=torch.bool, device=reference.valid.device)
    mismatch = present != reference.valid.any(-1)
    if bool(mismatch.any()):
        details = []
        for row in mismatch.nonzero(as_tuple=True)[0].tolist():
            identity = reference.identities[row]
            details.append(dict(row=row, observation_index=int(observation_index[row]),
                observation_time=float(observation_time[row]),
                reference_identity=None if identity is None else vars(identity),
                reference_token_valid=reference.valid[row].detach().cpu().tolist()))
        raise ValueError('Comparison reference identity/token support mismatch: ' + str(details))
    return present


def training_reference_context(step, context):
    """Retain one actual past reference with a live gradient for all readouts."""
    reference = step.comparison_reference
    size = len(step.query_valid)
    context = replace(context, history_valid=context.history_valid & step.query_valid[:, None, None],
        active_mask=context.active_mask & step.query_valid,
        reference_mask=torch.zeros_like(context.history_offsets, dtype=torch.bool))
    if reference is None:
        return context, (None,) * size, step.query_valid.new_zeros(size)
    if (len(reference.identities) != size or reference.tokens.shape != context.history_tokens[:, 0].shape
            or reference.valid.shape != context.history_valid[:, 0].shape):
        raise ValueError('Observed references must cover every batch row and modality')
    identities = reference.identities
    present_identity = validate_reference_support(reference,
        observation_index=step.observation_index, observation_time=step.observation_time) & step.query_valid
    indices = torch.tensor([identity.observation_index if identity is not None else -1
        for identity in identities], device=step.observation_index.device)
    clocks = step.observation_time.new_tensor([identity.observation_time if identity is not None else 0.
        for identity in identities])
    if (((indices >= step.observation_index) | (clocks >= step.observation_time)) & present_identity).any():
        raise ValueError('Comparison reference must be strictly past, never current or future')
    if (present_identity & ~reference.valid.any(-1)).any():
        raise ValueError('An observed reference requires real valid tokens')
    offsets = clocks - step.observation_time
    matches = (torch.isclose(context.history_offsets.double(), offsets[:, None].double(), atol=1e-7, rtol=0)
        & (context.history_valid == reference.valid[:, None]).all(-1) & present_identity[:, None])
    if (matches.sum(-1) > 1).any():
        raise ValueError('Reference has ambiguous observed source slots')
    tokens = torch.where(matches[..., None, None], reference.tokens[:, None], context.history_tokens)
    extra_valid = reference.valid & (present_identity & ~matches.any(-1))[:, None]
    extra = reference.tokens.masked_fill(~extra_valid[..., None], 0)[:, None]
    return replace(context, history_tokens=torch.cat((tokens, extra), 1),
        history_offsets=torch.cat((context.history_offsets, offsets.masked_fill(~extra_valid.any(-1), 0)[:, None]), 1),
        history_valid=torch.cat((context.history_valid, extra_valid[:, None]), 1),
        reference_mask=torch.cat((matches, extra_valid.any(-1)[:, None]), 1)), identities, present_identity
