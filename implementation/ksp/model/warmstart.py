"""Warm start a KSP policy from a BPP checkpoint (author or our own).

Loads `state_dicts['model']` (the weights BPP evaluates) with strict=False, requires
that every missing key is a KSP-only parameter and that nothing is unexpected, then
re-initializes the ordinal PE table / LN_pen from the loaded BPP weights so that open
gates reproduce BPP. Optionally keeps the checkpoint's normalizer (recommended for
fine-tuning: the actor was trained with it) by making later set_normalizer a no-op.
"""

from __future__ import annotations

import hashlib
import types
from pathlib import Path
from typing import Dict

import dill
import torch


def _sha256(path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def warm_start_from_bpp(policy, checkpoint, keep_checkpoint_normalizer: bool = True) -> Dict:
    payload = torch.load(str(checkpoint), map_location='cpu', pickle_module=dill, weights_only=False)
    state = payload['state_dicts']['model']
    encoder = policy.obs_encoder
    names_fn = getattr(encoder, 'ksp_parameter_names', None)
    ksp_names = set('obs_encoder.' + n for n in names_fn()) if names_fn is not None else set()
    result = policy.load_state_dict(state, strict=False)
    missing = set(result.missing_keys)
    unexpected = set(result.unexpected_keys)
    allowed_missing = ksp_names | {'ksp_step'}
    if unexpected:
        raise ValueError(f'Unexpected checkpoint keys (architecture mismatch): {sorted(unexpected)[:20]}')
    if not missing <= allowed_missing:
        raise ValueError(f'Non-KSP parameters missing from checkpoint: {sorted(missing - allowed_missing)[:20]}')
    if hasattr(encoder, 'reinit_from_pretrained'):
        encoder.reinit_from_pretrained()
    if keep_checkpoint_normalizer:
        def keep_normalizer(self, normalizer):  # noqa: ARG001 - dataset normalizer intentionally ignored
            return None
        policy.set_normalizer = types.MethodType(keep_normalizer, policy)
    return dict(checkpoint=str(checkpoint), checkpoint_sha256=_sha256(checkpoint),
                missing_ksp_keys=sorted(missing), kept_checkpoint_normalizer=keep_checkpoint_normalizer)
