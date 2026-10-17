"""KSP v10 workspace (server only): the ksp9 workspace (R1 shared-prompt batches, prompt tempo augmentation, world
images, per-rank step count, per-epoch EMA checkpoints, profiler cleanup) with the v10 Stage 0 -> Stage 1 warm start.

Warm start (init: stage0, `ksp9_init.checkpoint`): the v92c Stage 0 checkpoint provides the content ViTs (CLIP init,
frozen in Stage 0), the world ViT copy (or its frozen content ViT, ksp9 load hook), the fitted HSMM, the comparator
(frozen, unused) and the never-trained decoder / U-Net / pools. Allowed differences, every one recorded in
warm_start.json:
    missing    obs_encoder.ksp10_*  - the new v10 modules (fresh init)
               obs_encoder.ksp9_world.*  - the fixed world head has no weights (as ksp9)
    dropped    obs_encoder.ksp9_pe.*  - the v9 task PE (v10 never builds it; ksp9.workspace.drop_unused_task_pe)
    reshaped   model.* (U-Net) tensors whose shape changed because the global cond grew from 20 x D to 22 x D
               (the extra query tokens): they keep their fresh init (they were untrained in Stage 0)  # FABLE-REVIEW
Anything else missing / unexpected / reshaped is an error.
"""

from __future__ import annotations

from omegaconf import OmegaConf

from tsbpp.resumable_workspace import ResumableCrossEpisodeTrainPolicyWorkspace

from ksp9 import workspace as W9
from ksp9.workspace import KSP9TrainPolicyWorkspace

NEW_PREFIX = 'obs_encoder.ksp10_'
WORLD_HEAD_PREFIX = 'obs_encoder.ksp9_world.'


def split_warm_start_keys(state: dict, model_state: dict):
    """-> (state to load, reshaped keys). Only U-Net (`model.`) tensors may change shape."""
    reshaped = sorted(k for k, v in state.items()
                      if k in model_state and tuple(v.shape) != tuple(model_state[k].shape))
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


def warm_start_ksp10(policy, checkpoint) -> dict:
    import hashlib
    from pathlib import Path

    import dill
    import torch
    payload = torch.load(str(checkpoint), map_location='cpu', pickle_module=dill, weights_only=False)
    state = W9.stage1_init_state(payload['state_dicts']['model'])
    model_state = policy.state_dict()
    state, dropped_pe = W9.drop_unused_task_pe(state, set(model_state.keys()))
    state, reshaped = split_warm_start_keys(state, model_state)
    source_proj = OmegaConf.select(payload['cfg'], 'model.obs_encoder.ksp9.world_proj', default='learned_v90')
    keys = policy.load_state_dict(state, strict=False)
    check_ksp10_keys(keys.missing_keys, keys.unexpected_keys, reshaped, source_proj)
    policy._ksp_step_host = None
    for name, p in policy.named_parameters():
        p.requires_grad_(W9.stage1_trainable(name))
    policy.obs_encoder.set_stage(1)                      # HSMM, comparator, world ViT copy frozen again
    h = hashlib.sha256()
    with Path(checkpoint).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    new = sorted(k for k in keys.missing_keys if k.startswith(NEW_PREFIX))
    return dict(checkpoint=str(checkpoint), checkpoint_sha256=h.hexdigest(), source_world_proj=source_proj,
                dropped_task_pe=dropped_pe, reshaped_reinitialised=reshaped, new_ksp10_keys=len(new),
                world_vit_source=getattr(policy.obs_encoder, 'world_vit_source', None),
                world_vit_hash=getattr(policy.obs_encoder, 'world_vit_hash', None),
                missing=list(keys.missing_keys), unexpected=list(keys.unexpected_keys),
                source_stage=OmegaConf.select(payload['cfg'], 'model.ksp9_train.stage', default=None))


class KSP10TrainPolicyWorkspace(KSP9TrainPolicyWorkspace):
    ksp_warm_start_report = None

    def __init__(self, cfg, output_dir=None):
        # the ksp9 __init__ would warm-start with the strict v9 key rules: skip it, keep everything else
        ResumableCrossEpisodeTrainPolicyWorkspace.__init__(self, cfg, output_dir=output_dir)
        init = OmegaConf.select(cfg, 'ksp9_init.checkpoint', default=None)
        if init and not OmegaConf.select(cfg, 'training_state.from_state'):
            self.ksp_warm_start_report = warm_start_ksp10(self.model, init)


__all__ = ['KSP10TrainPolicyWorkspace', 'warm_start_ksp10', 'split_warm_start_keys', 'check_ksp10_keys']
