"""Pure-python helpers of the v10 Stage 0 -> Stage 1 warm start (no torch / omegaconf: CPU-testable).

Key policy (spec / brief): new v10 modules (`obs_encoder.ksp10_*`) may be missing from the Stage 0 checkpoint; the fixed
world head (`obs_encoder.ksp9_world.*`) has no weights; only U-Net (`model.*`) tensors may change shape (the global cond
grew from 20 x D to 22 x D) and then keep their fresh init; anything else missing / unexpected / reshaped is an error.
Non-tensor state entries (BPP stores `_extra_training_split_info`, a dict of demo keys, in the policy state dict) are
never shape-compared and load exactly as in ksp9 (executor issue K10_P0_issue_warm_start.md).
"""

from __future__ import annotations

NEW_PREFIX = 'obs_encoder.ksp10_'
WORLD_HEAD_PREFIX = 'obs_encoder.ksp9_world.'


def _shape_of(v):
    """Shape of a tensor / array, None for anything else (BPP stores `_extra_training_split_info`, a dict of demo keys,
    in the policy state dict; such entries are never shape-compared and load exactly as in ksp9)."""
    return tuple(v.shape) if hasattr(v, 'shape') else None


def split_warm_start_keys(state: dict, model_state: dict):
    """-> (state to load, reshaped keys). Only U-Net (`model.`) tensors may change shape; non-tensor entries pass through."""
    reshaped = sorted(k for k, v in state.items()
                      if k in model_state and _shape_of(v) is not None and _shape_of(model_state[k]) is not None
                      and _shape_of(v) != _shape_of(model_state[k]))
    bad = [k for k in reshaped if not k.startswith('model.')]
    if bad:
        raise ValueError(f'Stage 0 checkpoint tensors with a different shape outside the U-Net: {bad[:10]}')
    return {k: v for k, v in state.items() if k not in reshaped}, reshaped


def check_ksp10_keys(missing, unexpected, reshaped, source_world_proj: str) -> None:
    if unexpected:
        raise ValueError(f'Stage 0 checkpoint has unexpected keys: {sorted(unexpected)[:10]}')
    ok = set(reshaped)
    for k in missing:
        if k.startswith(NEW_PREFIX) or (source_world_proj == 'fixed' and k.startswith(WORLD_HEAD_PREFIX)):
            ok.add(k)
    bad = sorted(set(missing) - ok)
    if bad:
        raise ValueError(f'Stage 0 checkpoint lacks keys that are not new v10 modules: {bad[:10]}')



__all__ = ['NEW_PREFIX', 'WORLD_HEAD_PREFIX', '_shape_of', 'split_warm_start_keys', 'check_ksp10_keys']
