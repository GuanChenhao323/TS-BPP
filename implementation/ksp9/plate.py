"""Non-privileged world view (spec §16.1.2 / §16.2.4): `world_image: masked_plate`.

The robot is removed WITHOUT a privileged robot-invisible render: the robot mask (simulator segmentation here, SAM2 on
the real robot) is dilated (shadows / anti-aliasing) and the masked pixels are pasted back from a background plate =
the LAST-SEEN-UNMASKED value of every pixel, initialised from the first frame and frozen while the pixel stays under
the mask:
    plate_0 = frame_0;   plate_t = where(mask_t, plate_{t-1}, frame_t);   world_t = plate_t
(the first frame's own robot pixels stay in the plate until the robot moves away - the honest non-privileged limit).
Offline: tools/ksp9/make_plate_world.py writes obs/agentview_plate_256 next to the renders; online (eval env): one
plate per env worker, updated every policy call, reset with the episode (ksp9.eval).
"""

from __future__ import annotations

import numpy as np

DEFAULT_DILATE_PX = 7


def dilate(mask: np.ndarray, r: int) -> np.ndarray:
    """Binary dilation of (..., H, W) masks with a (2r+1)^2 square (separable max filter, edge-clamped)."""
    m = np.asarray(mask, bool)
    if r <= 0:
        return m.copy()
    out = m.copy()
    for axis in (-2, -1):
        acc = out.copy()
        n = out.shape[axis]
        for d in range(1, r + 1):
            if d >= n:
                break
            lo = [slice(None)] * out.ndim
            hi = [slice(None)] * out.ndim
            lo[axis], hi[axis] = slice(d, None), slice(None, -d)
            acc[tuple(lo)] |= out[tuple(hi)]
            acc[tuple(hi)] |= out[tuple(lo)]
        out = acc
    return out


def update_plate(plate, frame, mask, dilate_px: int = DEFAULT_DILATE_PX):
    """One step: frame (H, W, C) or (C, H, W) - mask (H, W) True = robot. plate None = first frame."""
    f = np.asarray(frame)
    if plate is None:
        return f.copy()
    m = dilate(mask, int(dilate_px))
    m = m[..., None] if f.ndim == 3 and f.shape[-1] in (1, 3) and m.shape == f.shape[:2] else m[None]
    return np.where(m, plate, f)


def plate_sequence(frames, masks, dilate_px: int = DEFAULT_DILATE_PX) -> np.ndarray:
    """(T, H, W, C) frames + (T, H, W) masks -> (T, H, W, C) world images (plate after each frame)."""
    out = np.empty_like(np.asarray(frames))
    plate = None
    for t in range(len(out)):
        plate = update_plate(plate, frames[t], masks[t], dilate_px)
        out[t] = plate
    return out


__all__ = ['DEFAULT_DILATE_PX', 'dilate', 'update_plate', 'plate_sequence']
