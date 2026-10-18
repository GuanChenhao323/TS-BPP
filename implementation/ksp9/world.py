"""World images and world vectors (v9 spec §1, §2a.2).

* world image I~: the agentview image with the robot-arm mask (all links + gripper + fingers), dilated by 7 px at 256 px,
  filled with the image's mean colour. Pure numpy (dataset-side tools, tests) and torch (policy, both training and
  evaluation, so one code path computes the world image everywhere).
* world description w_i = ViT patch tokens of I~ (shared agentview ViT, P = 196, d = 768 for ViT-B/16 @ 224).
* chunk vector w_bar_i in R^{d_w}: [Linear(LayerNorm(mean-pool patches)) (d_w/2) ; Conv(14x14 grid -> d_w/2)].
* patch change magnitudes |w_{i+1} - w_i| on the patch grid feed the gate (top-k) and reg_k (centroid).
The torch module is defined only when torch is importable (CPU tests here run without torch).
"""

from __future__ import annotations

import math

import numpy as np

from . import xp


# ------------------------------------------------------------------------------------------------ masks (numpy)
def dilation_radius(height: int, dilate_px: float = 7.0, ref_px: int = 256) -> int:
    """7 px at 256 px, scaled with the image height (224 px -> 6)."""
    return max(0, int(round(float(dilate_px) * float(height) / float(ref_px))))


def dilate_np(mask: np.ndarray, radius: int) -> np.ndarray:
    """Square (Chebyshev) dilation of a bool mask (..., H, W) by `radius` px (same as a (2r+1)^2 max-pool)."""
    m = np.asarray(mask, bool)
    if radius <= 0:
        return m.copy()
    out = m.copy()
    H, W = m.shape[-2:]
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dy == 0 and dx == 0:
                continue
            src = m[..., max(0, -dy):H - max(0, dy), max(0, -dx):W - max(0, dx)]
            out[..., max(0, dy):H - max(0, -dy), max(0, dx):W - max(0, -dx)] |= src
    return out


def resize_mask_np(mask: np.ndarray, size) -> np.ndarray:
    """Nearest-neighbour resize of (..., h, w) to (..., H, W) (pixel centres, as torch 'nearest')."""
    m = np.asarray(mask)
    h, w = m.shape[-2:]
    H, W = size
    if (h, w) == (H, W):
        return m.astype(bool)
    ri = np.minimum((np.arange(H) * h / H).astype(np.int64), h - 1)
    ci = np.minimum((np.arange(W) * w / W).astype(np.int64), w - 1)
    return m[..., ri[:, None], ci[None, :]].astype(bool)


def fill_masked_np(img: np.ndarray, mask: np.ndarray, *, dilate_px: float = 7.0, ref_px: int = 256,
                   fill: str = 'unmasked_mean') -> np.ndarray:
    """img (..., 3, H, W) float, mask (..., h, w) (nonzero = robot) -> world image (same shape/dtype).
    fill 'unmasked_mean': per-image per-channel mean of the pixels OUTSIDE the dilated mask   # FABLE-REVIEW
    ('image_mean' = the spec's literal "该图均值颜色", which includes the arm's own colour)."""
    x = np.asarray(img, dtype=np.float64)
    H, W = x.shape[-2:]
    m = dilate_np(resize_mask_np(mask, (H, W)), dilation_radius(H, dilate_px, ref_px))
    m3 = np.broadcast_to(m[..., None, :, :], x.shape)
    if fill == 'unmasked_mean':
        keep = ~m3
        cnt = keep.sum(axis=(-2, -1), keepdims=True)
        mean = np.where(cnt > 0, (x * keep).sum(axis=(-2, -1), keepdims=True) / np.maximum(cnt, 1),
                        x.mean(axis=(-2, -1), keepdims=True))
    elif fill == 'image_mean':
        mean = x.mean(axis=(-2, -1), keepdims=True)
    else:
        raise ValueError(f'unknown fill {fill}')
    return np.where(m3, np.broadcast_to(mean, x.shape), x).astype(np.asarray(img).dtype)


# ------------------------------------------------------------------------------------------------ fixed head (v9.1)
LAYOUT_CHANNELS = 8


def fixed_world_mats(dv: int, n_patches: int, layout_dim: int = 256, seed: int = 0,
                     layout_channels: int = LAYOUT_CHANNELS):
    """Seeded random matrices of the v9.1 fixed world head (numpy PCG64: identical on every machine / torch version).
    A (ch, dv): per-patch projection (= a fixed 1x1 conv); B (layout_dim, ch * P): grid -> layout vector."""
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), int(dv), int(n_patches), int(layout_dim)]))
    A = rng.standard_normal((layout_channels, dv)) / np.sqrt(dv)
    B = rng.standard_normal((layout_dim, layout_channels * n_patches)) / np.sqrt(layout_channels * n_patches)
    return A.astype(np.float32), B.astype(np.float32)


def fixed_world_np(tokens: np.ndarray, A: np.ndarray, B: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """numpy reference of the fixed world vector: tokens (N, P, dv) frozen-ViT patch tokens ->
    [mean_P / |.| ; B flat(A tokens) / |.|] / sqrt(2) (N, dv + layout_dim), unit norm (layout_dim 0: mean only)."""
    x = np.asarray(tokens, np.float64)
    content = x.mean(1)
    content = content / (np.linalg.norm(content, axis=-1, keepdims=True) + eps)
    if B.shape[0] == 0:
        return content
    lay = np.einsum('npd,cd->npc', x, A).reshape(len(x), -1) @ B.T
    lay = lay / (np.linalg.norm(lay, axis=-1, keepdims=True) + eps)
    return np.concatenate([content, lay], -1) / np.sqrt(2.0)


def patch_change(Wp_a, Wp_b):
    """|Wp_b - Wp_a| per patch: (..., P, d) -> (..., P)."""
    return xp.sqrt(xp.xsum((Wp_b - Wp_a) ** 2, -1) + 1e-12)


# ------------------------------------------------------------------------------------------------ torch side
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - CPU test container without torch
    torch = None


if torch is not None:

    def fill_masked(img: 'torch.Tensor', mask: 'torch.Tensor', *, dilate_px: float = 7.0, ref_px: int = 256,
                    fill: str = 'unmasked_mean') -> 'torch.Tensor':
        """torch twin of fill_masked_np: img (N, 3, H, W), mask (N, h, w) or (N, 1, h, w) -> (N, 3, H, W).
        The mask carries no gradient; the fill colour is computed from the (augmentation-free) input image."""
        if mask.dim() == 4:
            mask = mask[:, 0]
        H, W = img.shape[-2:]
        m = mask.to(device=img.device, dtype=torch.float32)[:, None]
        if m.shape[-2:] != (H, W):
            m = F.interpolate(m, size=(H, W), mode='nearest')
        r = dilation_radius(H, dilate_px, ref_px)
        if r > 0:
            m = F.max_pool2d(m, kernel_size=2 * r + 1, stride=1, padding=r)
        m = (m > 0.5).to(img.dtype)                                           # (N, 1, H, W)
        if fill == 'unmasked_mean':
            keep = 1.0 - m
            cnt = keep.sum(dim=(-2, -1), keepdim=True)
            mean = (img * keep).sum(dim=(-2, -1), keepdim=True) / cnt.clamp_min(1.0)
            mean = torch.where(cnt > 0, mean, img.mean(dim=(-2, -1), keepdim=True))
        elif fill == 'image_mean':
            mean = img.mean(dim=(-2, -1), keepdim=True)
        else:
            raise ValueError(f'unknown fill {fill}')
        return img * (1.0 - m) + mean * m

    def grid_pool(patches: 'torch.Tensor', grid: int) -> 'torch.Tensor':
        """(N, P, C) square patch grid -> (N, grid*grid, C) (adaptive average pooling if the crop changed P)."""
        N, P, dv = patches.shape
        s = int(round(math.sqrt(P)))
        if s * s != P:
            raise ValueError(f'world patch tokens ({P}) are not a square grid')
        if s == grid:
            return patches
        g = patches.transpose(1, 2).reshape(N, dv, s, s)
        g = F.adaptive_avg_pool2d(g.float(), grid).to(patches.dtype)
        return g.reshape(N, dv, -1).transpose(1, 2)

    class WorldFeatures(nn.Module):
        """v9.1 world head (spec §14.3.2). trainable=False: every matrix is a non-persistent buffer regenerated from
        the seed (Stage 0 checkpoints carry no head weights; ksp9.world.fixed_world_np is the numpy twin).
        trainable=True: the same head with parameters (content: Linear(dv, dv) = identity, layout: A, B) initialised
        to the fixed values, so at the start of Stage 1 it reproduces the Stage 0 features exactly."""

        def __init__(self, dv: int, n_patches: int = 196, layout_dim: int = 256, seed: int = 0,
                     trainable: bool = False, layout_channels: int = LAYOUT_CHANNELS):
            super().__init__()
            self.grid = int(round(math.sqrt(n_patches)))
            if self.grid * self.grid != n_patches:
                raise ValueError('patch tokens must lie on a square grid')
            self.dv, self.layout_dim, self.trainable = int(dv), int(layout_dim), bool(trainable)
            self.d_out = self.dv + self.layout_dim
            A, B = fixed_world_mats(dv, n_patches, layout_dim, seed, layout_channels)
            A, B = torch.as_tensor(A), torch.as_tensor(B)
            if self.trainable:
                self.content = nn.Linear(dv, dv)
                with torch.no_grad():
                    self.content.weight.copy_(torch.eye(dv))
                    self.content.bias.zero_()
                self.A = nn.Parameter(A)
                self.B = nn.Parameter(B)
            else:
                self.content = None
                self.register_buffer('A', A, persistent=False)
                self.register_buffer('B', B, persistent=False)

        def to_grid(self, patches):
            return grid_pool(patches, self.grid)

        def forward(self, patches: 'torch.Tensor') -> 'torch.Tensor':
            x = self.to_grid(patches).float()
            N = x.shape[0]
            content = x.mean(1)
            if self.content is not None:
                content = self.content(content)
            content = F.normalize(content, dim=-1, eps=1e-8)
            if self.layout_dim == 0:
                return content
            lay = torch.einsum('npd,cd->npc', x, self.A.float()).reshape(N, -1) @ self.B.float().t()
            lay = F.normalize(lay, dim=-1, eps=1e-8)
            return torch.cat([content, lay], dim=-1) / math.sqrt(2.0)

    class WorldProjector(nn.Module):
        """patch tokens (N, P, dv) -> w_bar (N, d_w) = [Linear(LN(mean_P)) ; Linear(flatten(Conv1x1(grid)))]."""

        def __init__(self, dv: int, d_w: int = 256, n_patches: int = 196, layout_channels: int = 8):
            super().__init__()
            if d_w % 2:
                raise ValueError('d_w must be even')
            self.grid = int(round(math.sqrt(n_patches)))
            if self.grid * self.grid != n_patches:
                raise ValueError('patch tokens must lie on a square grid')
            self.ln = nn.LayerNorm(dv)
            self.content = nn.Linear(dv, d_w // 2)
            self.layout_conv = nn.Conv2d(dv, layout_channels, kernel_size=1)
            self.layout = nn.Linear(layout_channels * n_patches, d_w // 2)
            self.d_w = d_w

        def to_grid(self, patches: 'torch.Tensor') -> 'torch.Tensor':
            """(N, P, C) square patch grid -> (N, grid*grid, C) (adaptive average pooling if the crop changed P)."""
            N, P, dv = patches.shape
            s = int(round(math.sqrt(P)))
            if s * s != P:
                raise ValueError(f'world patch tokens ({P}) are not a square grid')
            if s == self.grid:
                return patches
            g = patches.transpose(1, 2).reshape(N, dv, s, s)
            g = F.adaptive_avg_pool2d(g.float(), self.grid).to(patches.dtype)
            return g.reshape(N, dv, -1).transpose(1, 2)

        def forward(self, patches: 'torch.Tensor') -> 'torch.Tensor':
            x = self.to_grid(patches).to(self.ln.weight.dtype)
            N, P, dv = x.shape
            content = self.content(self.ln(x.mean(dim=1)))
            g = x.transpose(1, 2).reshape(N, dv, self.grid, self.grid)
            layout = self.layout(self.layout_conv(g).reshape(N, -1))
            return torch.cat([content, layout], dim=-1)


__all__ = ['dilation_radius', 'dilate_np', 'resize_mask_np', 'fill_masked_np', 'patch_change', 'fill_masked',
           'WorldProjector', 'WorldFeatures', 'grid_pool', 'fixed_world_mats', 'fixed_world_np', 'LAYOUT_CHANNELS']
