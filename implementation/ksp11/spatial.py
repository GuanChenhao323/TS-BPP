"""KSP v11 frozen spatial backbone Phi (spec §1.2, §3.3, §2.9; brief §3) and the explicit path's image geometry.

FrozenSpatialBackbone   DINOv3 ViT-B/16 (timm `vit_base_patch16_dinov3.lvd1689m`, input 224 -> 14 x 14 patches) or the
                        fallback DINOv2 ViT-B/14 (timm `vit_base_patch14_dinov2.lvd142m`, img_size 196, position
                        embedding resampled at load -> 14 x 14 patches). Weights from a LOCAL file (timm
                        `pretrained_cfg_overlay=dict(file=...)`); never fine-tuned, never back-propagated through:
                        requires_grad False, always eval (train() is overridden), no_grad + bf16 autocast inside.
                        forward(img (B, 3, H, W) in [0, 1] after BPP's crop) -> (B, 196, C) float32 patch tokens
                        (resize to the input size, ImageNet normalisation, forward_features, CLS + register tokens
                        dropped by num_prefix_tokens, parameter-free LayerNorm per token). A checkpoint carries the backbone weights (eval needs no weights
                        file); a backbone that was neither loaded from a file nor from a checkpoint refuses to run.
                        v11.1 (spec §2.9): forward(img, size=448) runs the SAME frozen model at the explicit path's
                        input side (28 x 28 = 784 tokens; DINOv2: 392 px) through timm's dynamic_img_size (DINOv3 =
                        RoPE without an absolute position embedding: the grid is recomputed per input; DINOv2: the
                        14 x 14 position embedding is resampled to 28 x 28). size None = the 224 path, unchanged.
prepare                 BPP's per-camera train / eval transform of the content tokenizer (RandomCrop 0.95 + ColorJitter /
                        CenterCrop 0.95), the SAME objects the content ViT uses: one code path for prompt key frames and
                        current frames.
prepare_corr            the explicit path's frames: the DETERMINISTIC eval transform (CenterCrop 0.95 -> back to 224) in
                        training too, then a bilinear resize to the corr input side.
grid_pool / patch_centres / sinusoidal_2d    2 x 2 average pooling 14 x 14 -> 7 x 7; patch centres in [0, 1]^2; the
                        fixed 2-D sine-cosine embedding (numpy twins in ksp11.keyframes).
Pure geometry (numpy, importable WITHOUT torch: the label side uses it too): center_crop_box, corr_coords_of_pixel /
pixel_of_corr_coords (exact inverse), patch_of_pixel / pixel_of_patch, corr_targets (+ corr_targets_dst, v11.1b: the
destination kinds' targets from the next-rest rows). Coordinates are continuous EDGE
coordinates (pixel column j covers u in [j, j + 1), centre j + 0.5; origin top-left; u = column, v = row) in the
upright 256 label frame (runbook: the sidecar's agentview projection, flipped like the dataset's agentview_rgb), the
convention of robosuite's intrinsics (principal point W / 2) and of torch's align_corners=False resizes. The chain:
256 -> 224 (the dataset's full-frame bilinear resize) -> CenterCrop(int(224 x 0.95) = 212 px at offset
round((224 - 212) / 2) = 6, torchvision's rule) -> resize back to 224 -> resize to the corr input -> patch
floor(x_n G) on the G x G corr grid (G = 28 at 448, 14 at 224), x_n = (u 224 / 256 - 6) / 212. Outside the crop -> no
patch (-1).                                                                                      # FABLE-REVIEW
v11.2 (spec §2.10 (a), brief M3 Part A; pure numpy): load_camera (the CONSTANT agentview calibration corr_camera: an .npz
with cam_agentview (4, 4) [+ image_size]), project_ee ((u, v) = (x / z, y / z) of P [p, 1], already the upright frame;
NaN behind the camera) and ee_coords (a pixel -> the normalised corr coordinates x_n in [0, 1)^2 of the centre-cropped
corr frame = the frame of the readout's m, + the inside-the-crop flag).
v14 (brief M10; pure numpy): corr_to_px (the exact inverse of ee_coords: m -> the camera frame's pixel) and
backproject_plane (a pixel -> the world point on the horizontal plane Z = z, keyframes.backproject_np).
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

try:                                    # server: torch (+ timm when a backbone is built)
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _Module = nn.Module
    _TORCH_ERROR = None
except ImportError as _exc:             # CPU: the pure geometry helpers below stay importable
    torch = nn = F = None
    _TORCH_ERROR = f'{type(_exc).__name__}: {_exc}'

    class _Module:                      # placeholder base class: the torch classes refuse to construct
        def __init__(self, *args, **kwargs):
            raise ImportError(f'ksp11.spatial: this class needs torch ({_TORCH_ERROR})')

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


def input_sizes(name: str) -> Tuple[int, ...]:
    """Input sides a backbone accepts: its 14 x 14 grid (224 / 196) and the v11.1 28 x 28 grid (448 / 392)."""
    return tuple(sorted({C.corr_pixels(name, ci) for ci in C.CORR_GRID}))


class FrozenSpatialBackbone(_Module):
    """Frozen Phi (spec §1.2): patch tokens of a 14 x 14 grid (or 28 x 28: v11.1 explicit path), never trained."""

    def __init__(self, name: str = 'dinov3_b16', weights_path: str = '', input_size: Optional[int] = None):
        super().__init__()
        if name not in TIMM_NAMES:
            raise ValueError(f'spatial backbone {name!r} not in {sorted(TIMM_NAMES)}')
        self.name = name
        self.input_size = int(C.SPATIAL_INPUT[name] if input_size is None else input_size)
        if self.input_size not in input_sizes(name):
            raise ValueError(f'{name} needs an input side in {input_sizes(name)} px (a 14 x 14 or 28 x 28 grid), got '
                             f'{self.input_size}')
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
        ps = getattr(getattr(self.model, 'patch_embed', None), 'patch_size', None)
        self.patch = int(ps[0] if isinstance(ps, (tuple, list)) else (ps or C.PATCH_PX[name]))
        # another input side at forward time needs timm's dynamic_img_size (build_timm_model asks for it; a model class
        # without it serves its creation size only): the 448 path is the SAME frozen instance        # FABLE-REVIEW
        self.dynamic = bool(getattr(self.model, 'dynamic_img_size', False))
        self.n_patches = self.tokens_at(self.input_size)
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

    def tokens_at(self, size: int) -> int:
        """Patch tokens at input side `size` ((size / patch)^2: 224 -> 196, 448 -> 784)."""
        if int(size) % self.patch:
            raise ValueError(f'{self.name}: input side {size} is not a multiple of the {self.patch}-px patch')
        return (int(size) // self.patch) ** 2

    def forward(self, img: torch.Tensor, size: Optional[int] = None) -> torch.Tensor:
        """img (B, 3, H, W) in [0, 1] (after BPP's crop + resize) -> (B, N, dim) float32, N = 196 at the backbone's
        input side (size None, the v11.0 path) or (size / patch)^2 at another side (v11.1: size 448 -> 784)."""
        s = self.input_size if size is None else int(size)
        n_p = self.n_patches if s == self.input_size else self.tokens_at(s)
        if s != self.input_size and not self.dynamic:
            raise ValueError(f'FrozenSpatialBackbone({self.name}) was built for {self.input_size} px without timm '
                             f'dynamic_img_size: it cannot run at {s} px')
        if not self.weights_loaded:
            raise RuntimeError(f'FrozenSpatialBackbone({self.name}) has no weights: set spatial_weights / '
                               f'${WEIGHTS_ENV} (training) or load a ksp11 checkpoint (evaluation)')
        if img.dim() != 4 or img.shape[1] != 3:
            raise ValueError(f'expected (B, 3, H, W) images, got {tuple(img.shape)}')
        if img.shape[0] == 0:
            return img.new_zeros(0, n_p, self.dim, dtype=torch.float32)
        dev = img.device
        with torch.no_grad():
            x = img.float()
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
            if tok.shape[1] != n_p:
                raise ValueError(f'{self.name}: {tok.shape[1]} patch tokens after dropping {self.prefix} prefix '
                                 f'tokens, expected {n_p} (input {s} px)')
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


def prepare_corr(img: torch.Tensor, key: str, encoder, size: int) -> torch.Tensor:
    """The explicit path's frames (spec §2.9): BPP's DETERMINISTIC eval transform of camera `key` (CenterCrop 0.95 ->
    Resize back to the model size, key_eval_transform_map) in training as well - the explicit path is a frozen
    measurement: no RandomCrop / ColorJitter, so a label pixel maps to exactly one patch (patch_of_pixel) - then a bilinear
    resize (align_corners False, antialias; the op FrozenSpatialBackbone.forward would apply) to the corr input side
    `size` (448 / 224; DINOv2 392 / 196). img (N, 3, H, W) policy-normalised. No random number is drawn."""
    if img.shape[0] == 0:
        return img.new_zeros((0, int(img.shape[1]), int(size), int(size))).float()
    vit = encoder.obs_encoder.prompt_obs_encoder
    x = vit.key_eval_transform_map[key](img)                 # eval transform also while training   # FABLE-REVIEW
    if tuple(x.shape[-2:]) != (int(size), int(size)):        # Phi's own resize op, done here       # FABLE-REVIEW
        x = F.interpolate(x.float(), size=(int(size), int(size)), mode='bilinear', align_corners=False, antialias=True)
    return x


def eval_crop_size(encoder, key: str) -> Optional[int]:
    """Side (px) of the CenterCrop inside camera `key`'s eval transform (BPP: CenterCrop(int(224 x 0.95)) = 212), read
    from the transform object (torchvision CenterCrop.size); None when there is none (e.g. nn.Identity: prepare_corr
    then crops nothing, and the encoder maps labels onto the full frame)."""
    try:
        tf = encoder.obs_encoder.prompt_obs_encoder.key_eval_transform_map[key]
    except (AttributeError, KeyError, TypeError):
        return None
    mods = list(tf.modules()) if hasattr(tf, 'modules') else [tf]
    for m in mods:
        if type(m).__name__ == 'CenterCrop':
            s = getattr(m, 'size', None)
            s = s[0] if isinstance(s, (tuple, list)) else s
            return None if s is None else int(s)
    return None


# ------------------------------------------------------------------------------------------------ geometry (pure)
LABEL_FRAME = 256                       # the upright label frame (runbook: canonical 256 renders, dataset flip applied)
MODEL_FRAME = 224                       # BPP's image side (shape_meta; the dataset decode resizes 256 -> 224)
CROP_RATIO = 0.95                       # BPP's eval CenterCrop ratio


def _as_np(x, dtype=np.float64) -> np.ndarray:
    """numpy view of an array-like or a torch tensor (any device; duck-typed, no torch import)."""
    if hasattr(x, 'detach'):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype)


def center_crop_box(model: int = MODEL_FRAME, crop_ratio: float = CROP_RATIO,
                    crop_size: Optional[int] = None) -> Tuple[int, int]:
    """(crop side, offset) of BPP's eval CenterCrop on a `model`-px image: side int(model x ratio) (BPP's
    augmentation.ImageAugmentation) or crop_size; offset int(round((model - side) / 2)) (torchvision's CenterCrop, Python
    rounding) -> (212, 6) for 224 / 0.95."""
    side = int(int(model) * float(crop_ratio)) if crop_size is None else int(crop_size)
    if not 0 < side <= int(model):
        raise ValueError(f'crop side {side} for a {model}-px image')
    return side, int(round((int(model) - side) / 2.0))


def _norm_coords(px, src, model, crop_ratio, crop_size):
    """px (..., 2) label-frame edge coordinates -> (x_n (..., 2) in [0, 1)^2 inside the crop, inside (...,) bool)."""
    p = _as_np(px)
    if p.shape[-1] != 2:
        raise ValueError(f'pixels must be (..., 2) (u column, v row), got {p.shape}')
    side, off = center_crop_box(model, crop_ratio, crop_size)
    xn = (p * (float(model) / float(src)) - off) / float(side)
    with np.errstate(invalid='ignore'):
        inside = np.isfinite(xn).all(-1) & (xn >= 0.0).all(-1) & (xn < 1.0).all(-1)
    return xn, inside


def corr_coords_of_pixel(px, corr_input: int = 448, crop_ratio: float = CROP_RATIO, *, crop_size: Optional[int] = None,
                         src: int = LABEL_FRAME, model: int = MODEL_FRAME, corr_px: Optional[int] = None):
    """Label pixel (u, v) (..., 2) in the upright `src` frame -> (model-input coordinates (..., 2) in the corr input's
    edge-coordinate pixels after the src -> model resize, the centre crop, the resize back and the resize to corr_px
    (default corr_input), inside-the-crop flag (...,)). Points outside the crop keep their (out-of-range) coordinates."""
    xn, inside = _norm_coords(px, src, model, crop_ratio, crop_size)
    return xn * float(corr_input if corr_px is None else corr_px), inside


def pixel_of_corr_coords(xy, corr_input: int = 448, crop_ratio: float = CROP_RATIO, *, crop_size: Optional[int] = None,
                         src: int = LABEL_FRAME, model: int = MODEL_FRAME, corr_px: Optional[int] = None) -> np.ndarray:
    """Exact inverse of corr_coords_of_pixel (drawing): corr-input coordinates (..., 2) -> label-frame pixels (..., 2)."""
    side, off = center_crop_box(model, crop_ratio, crop_size)
    xn = _as_np(xy) / float(corr_input if corr_px is None else corr_px)
    return (xn * float(side) + off) * (float(src) / float(model))


def patch_of_pixel(px_256, corr_input: int = 448, crop_ratio: float = CROP_RATIO, *, crop_size: Optional[int] = None,
                   src: int = LABEL_FRAME, model: int = MODEL_FRAME):
    """Label pixel (u, v) (..., 2) in the upright 256 frame -> (patch index (...,) int64 on the G x G corr grid
    (row-major, row = v; G = config.corr_grid(corr_input)), -1 outside the crop / NaN; inside (...,) bool). The grid is
    the same for every backbone (DINOv2 runs 392 px for G = 28), so the index needs no backbone."""
    G = C.corr_grid(corr_input)
    xn, inside = _norm_coords(px_256, src, model, crop_ratio, crop_size)
    with np.errstate(invalid='ignore'):
        cr = np.clip(np.floor(np.nan_to_num(xn, nan=0.0, posinf=0.0, neginf=0.0) * G), 0, G - 1).astype(np.int64)
    idx = cr[..., 1] * G + cr[..., 0]
    return np.where(inside, idx, -1).astype(np.int64), inside


def pixel_of_patch(idx, corr_input: int = 448, crop_ratio: float = CROP_RATIO, *, crop_size: Optional[int] = None,
                   src: int = LABEL_FRAME, model: int = MODEL_FRAME, at: Tuple[float, float] = (0.5, 0.5)) -> np.ndarray:
    """Inverse of patch_of_pixel for drawing: patch index (...,) -> label-frame pixel (..., 2) of the point `at` inside
    the patch ((0.5, 0.5) = centre, (0, 0) / (1, 1) = its top-left / bottom-right corner). Negative indices -> NaN."""
    G = C.corr_grid(corr_input)
    i = _as_np(idx, np.int64)
    cr = np.stack([i % G, i // G], -1).astype(np.float64)                  # (col, row)
    xn = (cr + np.asarray(at, np.float64)) / G
    side, off = center_crop_box(model, crop_ratio, crop_size)
    out = (xn * float(side) + off) * (float(src) / float(model))
    return np.where((i >= 0)[..., None], out, np.nan)


def corr_targets(obj_of_cand, px, vis, corr_input: int = 448, crop_ratio: float = CROP_RATIO, *,
                 crop_size: Optional[int] = None, n_obj: Optional[int] = None, src: int = LABEL_FRAME,
                 model: int = MODEL_FRAME) -> np.ndarray:
    """Auxiliary-loss targets (spec §2.9): obj_of_cand (C,) object index of each explicit candidate (-1 = none), px
    (B, n_obj, 2) label pixels of every object in each row's current agentview frame (NaN = missing), vis (B, n_obj)
    bool -> (B, C) int64 corr-grid patch u* of the candidate's object in each row, -1 = no label (no object, object index
    >= n_obj, not visible, NaN, or outside the centre crop)."""
    obj = _as_np(obj_of_cand, np.int64).reshape(-1)
    p = _as_np(px)
    v = _as_np(vis, bool)
    if p.ndim != 3 or p.shape[-1] != 2 or v.shape != p.shape[:2]:
        raise ValueError(f'corr labels must be px (B, n_obj, 2) and vis (B, n_obj), got {p.shape} / {v.shape}')
    B = int(p.shape[0])
    n = int(p.shape[1]) if n_obj is None else min(int(n_obj), int(p.shape[1]))
    idx, inside = patch_of_pixel(p, corr_input, crop_ratio, crop_size=crop_size, src=src, model=model)
    out = np.full((B, len(obj)), -1, np.int64)
    for c, o in enumerate(obj):
        if 0 <= o < n:
            ok = v[:, o] & inside[:, o]
            out[ok, c] = idx[ok, o]
    return out


def corr_targets_dst(obj_of_cand, dst, px, vis, px_dst=None, vis_dst=None, corr_input: int = 448,
                     crop_ratio: float = CROP_RATIO, *, crop_size: Optional[int] = None, n_obj: Optional[int] = None,
                     src: int = LABEL_FRAME, model: int = MODEL_FRAME) -> np.ndarray:
    """v11.1b aux-loss targets by candidate kind (corr_dst_target next_rest): the columns with dst True (the destination
    kinds keyframes.DST_KINDS = release / transit_end) from the rows' next-rest pixels (px_dst, vis_dst: the object
    where it will be put down), the other columns from the current pixels (px, vis) - corr_targets twice, merged by the
    column mask. dst None (corr_dst_target current) or all False -> corr_targets(obj, px, vis) exactly. (B, C) int64."""
    kw = dict(crop_size=crop_size, n_obj=n_obj, src=src, model=model)
    tgt = corr_targets(obj_of_cand, px, vis, corr_input, crop_ratio, **kw)
    if dst is None:
        return tgt
    m = _as_np(dst, bool).reshape(-1)
    if len(m) != tgt.shape[1]:
        raise ValueError(f'dst mask of {len(m)} candidates for {tgt.shape[1]} targets')
    if not m.any():
        return tgt
    if px_dst is None or vis_dst is None:
        raise ValueError('destination candidates need the next-rest rows px_dst / vis_dst (corr_dst_target next_rest)')
    return np.where(m[None], corr_targets(obj_of_cand, px_dst, vis_dst, corr_input, crop_ratio, **kw), tgt)


# ------------------------------------------------------------------------------------------------ v11.2 end effector
CAMERA_FIELD = 'cam_agentview'          # the label files' / tools/ksp11/labels.py camera's world -> pixel matrix


def load_camera(path) -> Tuple[np.ndarray, int]:
    """corr_camera (v11.2): the .npz written by `tools/ksp11/labels.py camera` -> (P (4, 4) float64 world -> homogeneous
    pixel of the upright `image_size` frame, image_size (default LABEL_FRAME = 256)). A relative path is taken against
    the current directory (the launcher pins an absolute one). FileNotFoundError without a file there, ValueError for a
    file without a finite cam_agentview (4, 4) or with an image_size <= 0."""
    p = Path(str(path)).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f'ksp11 corr_camera {str(path)!r}: no such file ({p.resolve()}; tools/ksp11/labels.py '
                                f'camera --root LABELS --out FILE writes it)')
    with np.load(p, allow_pickle=False) as z:
        if CAMERA_FIELD not in z.files:
            raise ValueError(f'ksp11 corr_camera {p}: no {CAMERA_FIELD!r} (fields {sorted(z.files)})')
        P = np.asarray(z[CAMERA_FIELD], np.float64)
        size = int(np.asarray(z['image_size']).reshape(-1)[0]) if 'image_size' in z.files else LABEL_FRAME
    if P.shape != (4, 4) or not np.isfinite(P).all():
        raise ValueError(f'ksp11 corr_camera {p}: {CAMERA_FIELD} must be a finite (4, 4) matrix, got {P.shape}')
    if size <= 0:
        raise ValueError(f'ksp11 corr_camera {p}: image_size must be > 0, got {size}')
    return P, size


def project_ee(ee_pos, P) -> np.ndarray:
    """End-effector positions (..., 3) (the frame P maps from: LIBERO world = the proprioceptive ee_pos = the labels'
    ee_pos) -> (..., 2) float64 pixels (u col, v row) = (x / z, y / z) of P [p, 1] (P (4, 4) or (3, 4); robosuite's
    get_camera_transform_matrix rows are already the upright frame: tools/ksp11/gen_k11_labels.project). A point behind
    the camera (z <= 0) or a non-finite one -> NaN."""
    p = _as_np(ee_pos)
    if p.shape[-1] != 3:
        raise ValueError(f'end-effector positions must be (..., 3), got {p.shape}')
    M = _as_np(P)
    if M.shape not in ((4, 4), (3, 4)):
        raise ValueError(f'camera matrix must be (4, 4) or (3, 4), got {M.shape}')
    h = np.concatenate([p, np.ones(p.shape[:-1] + (1,))], -1) @ M.T
    z = h[..., 2]
    with np.errstate(divide='ignore', invalid='ignore'):
        uv = h[..., :2] / z[..., None]
        ok = np.isfinite(uv).all(-1) & (z > 0)
    return np.where(ok[..., None], uv, np.nan)


def ee_coords(px, corr_input: int = 224, crop_ratio: float = CROP_RATIO, *, crop_size: Optional[int] = None,
              src: int = LABEL_FRAME, model: int = MODEL_FRAME):
    """A pixel (..., 2) of the upright `src` frame (the end effector's: label rows ksp11_ee_px or project_ee) -> (x_n
    (..., 2) float64 normalised corr coordinates = the frame of the readout's m (patch centres (j + 0.5) / G of the
    centre-cropped corr input; corr_coords_of_pixel with corr_px 1), inside-the-crop flag (...,)). Points outside the
    crop keep their out-of-range coordinates, NaN pixels stay NaN (inside False). corr_input only names the corr grid
    (the normalised coordinates are the same for 224 and 448)."""
    C.corr_grid(corr_input)                                  # an unknown corr input is an error here as well
    return corr_coords_of_pixel(px, corr_input, crop_ratio, crop_size=crop_size, src=src, model=model, corr_px=1)


# ------------------------------------------------------------------------------------------------ v14 (brief M10)
def corr_to_px(m, corr_input: int = 224, crop_ratio: float = CROP_RATIO, *, crop_size: Optional[int] = None,
               src: int = LABEL_FRAME, model: int = MODEL_FRAME) -> np.ndarray:
    """v14: the EXACT inverse of ee_coords - normalised corr coordinates m (..., 2) (the readout's m_soft: x_n of the
    centre-cropped corr frame) -> the pixel (..., 2) float64 (u col, v row) of the upright `src` frame (the encoder passes
    src = corr_camera's image_size, crop_size = its corr_crop, model = BPP's image side: the camera's frame, ready for
    backproject_plane). px = (m side + offset) src / model with (side, offset) = center_crop_box(model, crop_ratio,
    crop_size); ee_coords(corr_to_px(m)) = m. corr_input only names the corr grid (as in ee_coords)."""
    C.corr_grid(corr_input)
    return pixel_of_corr_coords(m, corr_input, crop_ratio, crop_size=crop_size, src=src, model=model, corr_px=1)


def backproject_plane(px, z, P, *, ref=None, max_dist: float = KF.SERVO14_MAX_DIST, det_eps: float = KF.SERVO14_DET_EPS,
                      with_reason: bool = False):
    """v14: a pixel (..., 2) of the camera P's upright frame -> the world point (..., 3) float64 on the horizontal plane
    Z = z with that projection, and its validity (= keyframes.backproject_np, the numpy twin of matcher.backproject_plane:
    the 2 x 2 linear system in float64; invalid = non-finite input, |det| < det_eps, behind the camera, or farther than
    max_dist from ref when given; NaN there). project_ee(backproject_plane(px, z, P)[0], P) = px."""
    return KF.backproject_np(px, z, P, ref, max_dist=max_dist, det_eps=det_eps, with_reason=with_reason)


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
           'input_sizes', 'FrozenSpatialBackbone', 'prepare', 'prepare_corr', 'eval_crop_size', 'grid_pool',
           'patch_centres', 'sinusoidal_2d', 'LABEL_FRAME', 'MODEL_FRAME', 'CROP_RATIO', 'center_crop_box',
           'corr_coords_of_pixel', 'pixel_of_corr_coords', 'patch_of_pixel', 'pixel_of_patch', 'corr_targets',
           'corr_targets_dst', 'CAMERA_FIELD', 'load_camera', 'project_ee', 'ee_coords', 'corr_to_px', 'backproject_plane']
