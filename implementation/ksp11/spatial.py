"""KSP v11 frozen spatial backbone Phi (spec §1.2, §3.3; brief §3). Server only (torch, timm).

FrozenSpatialBackbone   DINOv3 ViT-B/16 (timm `vit_base_patch16_dinov3.lvd1689m`, input 224 -> 14 x 14 patches) or the
                        fallback DINOv2 ViT-B/14 (timm `vit_base_patch14_dinov2.lvd142m`, img_size 196, position
                        embedding resampled at load -> 14 x 14 patches). Weights from a LOCAL file (timm
                        `pretrained_cfg_overlay=dict(file=...)`); never fine-tuned, never back-propagated through:
                        requires_grad False, always eval (train() is overridden), no_grad + bf16 autocast inside.
                        forward(img (B, 3, H, W) in [0, 1] after BPP's crop) -> (B, 196, C) float32 patch tokens
                        (resize to the input size, ImageNet normalisation, forward_features, CLS + register tokens
                        dropped by num_prefix_tokens, parameter-free LayerNorm per token). A checkpoint carries the backbone weights (eval needs no weights
                        file); a backbone that was neither loaded from a file nor from a checkpoint refuses to run.
prepare                 BPP's per-camera train / eval transform of the content tokenizer (RandomCrop 0.95 + ColorJitter /
                        CenterCrop 0.95), the SAME objects the content ViT uses: one code path for prompt key frames and
                        current frames.
grid_pool / patch_centres / sinusoidal_2d    2 x 2 average pooling 14 x 14 -> 7 x 7; patch centres in [0, 1]^2; the
                        fixed 2-D sine-cosine embedding (numpy twins in ksp11.keyframes).
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config as C
from . import keyframes as KF

TIMM_NAMES = dict(dinov3_b16='vit_base_patch16_dinov3.lvd1689m', dinov2_b14='vit_base_patch14_dinov2.lvd142m')
TIMM_DINOV3_MIN = '1.0.20'          # DINOv3 ViTs entered timm on 2025-09-17 (release 1.0.20, 2025-09-21)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
WEIGHTS_ENV = 'KSP11_SPATIAL_WEIGHTS'
WEIGHT_FILES = ('model.safetensors', 'pytorch_model.bin', 'open_clip_pytorch_model.bin')


def _weights_file(p: str) -> Optional[str]:
    q = Path(p).expanduser()
    if q.is_dir():
        for name in WEIGHT_FILES:
            if (q / name).exists():
                return str(q / name)
        return None
    return str(q) if q.exists() else None


def resolve_weights(path: Optional[str]) -> Optional[str]:
    """The local weights file: the config path, else $KSP11_SPATIAL_WEIGHTS (a directory -> its model.safetensors /
    pytorch_model.bin). None when neither names an existing file - then the backbone is built UNLOADED (a loud
    warning) and must be filled from a ksp11 checkpoint: evaluation on another server needs no weights file, a
    training run without weights fails at the first forward (FrozenSpatialBackbone.forward).        # FABLE-REVIEW"""
    tried = []
    for p in ((path or '').strip(), os.environ.get(WEIGHTS_ENV, '').strip()):
        if not p:
            continue
        tried.append(p)
        f = _weights_file(p)
        if f is not None:
            return f
    if tried:
        import warnings
        warnings.warn(f'ksp11 spatial weights not found at {tried}: the frozen backbone is built without weights '
                      '(a checkpoint must provide them)')
    return None


def _timm_has(arch: str) -> bool:
    import timm
    try:
        return bool(timm.models.is_model(arch))
    except AttributeError:                                  # very old timm
        return bool(timm.list_models(arch))


def build_timm_model(name: str, weights: Optional[str], input_size: int) -> nn.Module:
    """timm model for config name `name` (dinov3_b16 | dinov2_b14) at `input_size` (224 | 196), loaded from the local
    `weights` file (or randomly initialised when weights is None: only for a model that a checkpoint will fill).
    Module-level so the server tests can substitute a tiny model."""
    import timm
    full = TIMM_NAMES[name]
    arch = full.split('.')[0]
    if not _timm_has(arch):
        raise RuntimeError(
            f"timm {timm.__version__} has no '{arch}'. DINOv3 ViTs need timm >= {TIMM_DINOV3_MIN} (BPP's "
            "environment.yml pins timm==1.0.20). Upgrade timm on the server, or set spatial_backbone: dinov2_b14 "
            "explicitly (the spec's fallback). A transformers path exists (transformers >= 4.56, AutoModel "
            "'facebook/dinov3-vitb16-pretrain-lvd1689m', last_hidden_state[:, 1 + 4:] = the 196 patch tokens at "
            "224 px) but is NOT implemented here: no model is substituted silently.")
    kw = dict(num_classes=0, img_size=int(input_size), dynamic_img_size=True)
    load = (dict(pretrained=False) if weights is None else
            dict(pretrained=True, pretrained_cfg_overlay=dict(file=str(weights))))
    try:
        return timm.create_model(full, **load, **kw)
    except TypeError as exc:                 # a model class without dynamic_img_size: the fixed input size suffices
        if 'dynamic_img_size' not in str(exc):
            raise
        kw.pop('dynamic_img_size')
        return timm.create_model(full, **load, **kw)


class FrozenSpatialBackbone(nn.Module):
    """Frozen Phi (spec §1.2): patch tokens of a 14 x 14 grid, never trained."""

    def __init__(self, name: str = 'dinov3_b16', weights_path: str = '', input_size: Optional[int] = None):
        super().__init__()
        if name not in TIMM_NAMES:
            raise ValueError(f'spatial backbone {name!r} not in {sorted(TIMM_NAMES)}')
        self.name = name
        self.input_size = int(C.SPATIAL_INPUT[name] if input_size is None else input_size)
        if self.input_size != C.SPATIAL_INPUT[name]:
            raise ValueError(f'{name} needs input {C.SPATIAL_INPUT[name]} px for a 14 x 14 grid, got {self.input_size}')
        weights = resolve_weights(weights_path)
        self.model = build_timm_model(name, weights, self.input_size)
        self.weights_file = weights
        self.weights_loaded = weights is not None           # True after a file or a checkpoint filled the weights
        self.prefix = int(getattr(self.model, 'num_prefix_tokens', 1))
        self.dim = int(getattr(self.model, 'num_features', getattr(self.model, 'embed_dim', 768)))
        cfg = dict(getattr(self.model, 'pretrained_cfg', None) or {})
        mean, std = cfg.get('mean', IMAGENET_MEAN), cfg.get('std', IMAGENET_STD)
        self.register_buffer('mean', torch.as_tensor(mean, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)
        self.register_buffer('std', torch.as_tensor(std, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)
        self.n_patches = C.SPATIAL_GRID ** 2
        # timm builds some ViTs with global_pool 'avg' as norm = Identity + fc_norm = the trained final LayerNorm (applied
        # only after pooling): then forward_features returns un-normed tokens and the final norm is applied here
        norm, fc = getattr(self.model, 'norm', None), getattr(self.model, 'fc_norm', None)
        self.apply_fc_norm = isinstance(norm, nn.Identity) and isinstance(fc, nn.LayerNorm)          # FABLE-REVIEW
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.model.eval()
        self._register_load_state_dict_pre_hook(self._mark_loaded)

    def _mark_loaded(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        if any(k.startswith(prefix + 'model.') for k in state_dict):
            self.weights_loaded = True

    def train(self, mode: bool = True):
        """Always eval (spec §2.7: Phi is a frozen measurement)."""
        super().train(False)
        return self

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        """img (B, 3, H, W) in [0, 1] (after BPP's crop + resize) -> (B, 196, dim) float32."""
        if not self.weights_loaded:
            raise RuntimeError(f'FrozenSpatialBackbone({self.name}) has no weights: set spatial_weights / '
                               f'${WEIGHTS_ENV} (training) or load a ksp11 checkpoint (evaluation)')
        if img.dim() != 4 or img.shape[1] != 3:
            raise ValueError(f'expected (B, 3, H, W) images, got {tuple(img.shape)}')
        if img.shape[0] == 0:
            return img.new_zeros(0, self.n_patches, self.dim, dtype=torch.float32)
        dev = img.device
        with torch.no_grad():
            x = img.float()
            s = self.input_size
            if tuple(x.shape[-2:]) != (s, s):
                x = F.interpolate(x, size=(s, s), mode='bilinear', align_corners=False, antialias=True)
            x = (x - self.mean.to(dev)) / self.std.to(dev)
            with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=dev.type == 'cuda'):
                out = self.model.forward_features(x)
            if self.apply_fc_norm:
                out = self.model.fc_norm(out)
            out = out.float()
            if out.dim() != 3:
                raise ValueError(f'{self.name}: forward_features returned {tuple(out.shape)}, expected (B, T, C)')
            tok = out[:, self.prefix:]
            if tok.shape[1] != self.n_patches:
                raise ValueError(f'{self.name}: {tok.shape[1]} patch tokens after dropping {self.prefix} prefix '
                                 f'tokens, expected {self.n_patches} (input {s} px)')
            # parameter-free per-token standardisation: the same scale whether or not the timm model applies its
            # final norm inside forward_features (fc_norm configurations)                            # FABLE-REVIEW
            tok = F.layer_norm(tok, (tok.shape[-1],))
        return tok


def prepare(img: torch.Tensor, key: str, encoder, training: bool, is_prompt: bool = True) -> torch.Tensor:
    """BPP's transform of camera `key` (the content tokenizer's key_train_transform_map / key_eval_transform_map - the
    objects KSP10ObsEncoder's content ViT uses) applied BEFORE Phi, exactly as BPP's TransformerObsEncoder orders them:
    training current frames (is_prompt False) first get key_non_prompt_train_image_transform_map (Identity in the LIBERO
    configs). img (N, 3, H, W) policy-normalised (identity image normaliser: [0, 1]); one random draw per call (BPP's
    transforms draw once per batch)."""
    vit = encoder.obs_encoder.prompt_obs_encoder
    if img.shape[0] == 0:
        return img
    if not training:
        return vit.key_eval_transform_map[key](img)
    if not is_prompt:
        npt = getattr(vit, 'key_non_prompt_train_image_transform_map', None)
        if npt is not None and key in npt:
            img = npt[key](img)
    return vit.key_train_transform_map[key](img)


def grid_pool(tokens: torch.Tensor, grid: int = KF.GRID_POOL) -> torch.Tensor:
    """(B, G^2, C) square grid -> (B, grid^2, C) by average pooling of the (G / grid) x (G / grid) blocks."""
    B, P, Cc = tokens.shape
    s = int(round(math.sqrt(P)))
    if s * s != P or s % int(grid):
        raise ValueError(f'{P} tokens are not a square grid divisible into {grid} x {grid}')
    if s == int(grid):
        return tokens
    k = s // int(grid)
    g = tokens.transpose(1, 2).reshape(B, Cc, s, s)
    g = F.avg_pool2d(g.float(), kernel_size=k, stride=k).to(tokens.dtype)
    return g.reshape(B, Cc, -1).transpose(1, 2)


def patch_centres(grid: int, device=None) -> torch.Tensor:
    return torch.as_tensor(KF.patch_centres(int(grid)), dtype=torch.float32, device=device)


def sinusoidal_2d(grid: int, dim: int, device=None) -> torch.Tensor:
    return torch.as_tensor(KF.sinusoidal_2d_np(int(grid), int(dim)), dtype=torch.float32, device=device)


__all__ = ['TIMM_NAMES', 'TIMM_DINOV3_MIN', 'WEIGHTS_ENV', 'WEIGHT_FILES', 'resolve_weights', 'build_timm_model',
           'FrozenSpatialBackbone', 'prepare', 'grid_pool', 'patch_centres', 'sinusoidal_2d']
