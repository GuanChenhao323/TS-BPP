"""Reviewer-required baselines and eval-time controls (spec §16.2; numpy, unit tested on CPU).

static_dedup (§16.2.1 "BPP + static-chunk de-duplication"): BPP R1@256 whose prompt keeps at most ONE chunk of every
run of static chunks - so pause invariance is "free by construction" for this baseline, the strong control for the
task-coordinate claim. Two static detectors:
    pixel - mean |agentview_i - agentview_{i-1}| (images in [0, 1]) below `thr` (a repeated frame gives exactly 0)
    robot - commanded end-effector motion of the chunk below `thr` (mean |delta pos| per step) AND the gripper
            command unchanged within the chunk and w.r.t. the previous chunk (a pause chunk: zero motion, held grip)
Chunk 0 is never static. Applied to the FINAL prompt (after any tempo transform) in training and evaluation.

p_t controls (§16.2.3): oracle p_t from the object-state reference and Gaussian noise on p_t, to plot success vs
localisation error on one checkpoint.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

DEDUP_MODES = ('pixel', 'robot')
DEFAULT_THR = dict(pixel=0.004, robot=1e-3)          # FABLE-REVIEW: pixel mean-abs in [0, 1]; robot |dpos| / step


def static_chunks_pixel(images, thr: float = DEFAULT_THR['pixel']) -> np.ndarray:
    """images (n, C, H, W) or (n, H, W, C), float in [0, 1] (uint8 is rescaled) -> (n,) bool static flags."""
    x = np.asarray(images)
    x = x.astype(np.float32) / 255.0 if x.dtype == np.uint8 else x.astype(np.float32)
    st = np.zeros(len(x), bool)
    if len(x) > 1:
        st[1:] = np.abs(x[1:] - x[:-1]).reshape(len(x) - 1, -1).mean(1) < float(thr)
    return st


def static_chunks_robot(actions, thr: float = DEFAULT_THR['robot'], grip_index: int = 9) -> np.ndarray:
    """actions (n, chunk, 10) delta actions [dpos(3), rot6d(6), gripper] -> (n,) bool static flags."""
    a = np.asarray(actions, np.float64)
    speed = np.linalg.norm(a[..., :3], axis=-1).mean(1)                        # mean commanded |dpos| per step
    g = np.sign(a[..., grip_index])
    held = (g == g[:, :1]).all(1)
    same = np.r_[False, g[1:, 0] == g[:-1, -1]]
    st = (speed < float(thr)) & held & same
    st[0] = False
    return st


def dedup_keep(static) -> np.ndarray:
    """Keep every non-static chunk and the FIRST chunk of every run of static chunks (at most one per run)."""
    st = np.asarray(static, bool)
    keep = ~st
    keep[1:] |= st[1:] & ~st[:-1]
    keep[0] = True
    return keep


def dedup_static(cp, mode: str, *, images=None, thr: Optional[float] = None):
    """De-duplicated ChunkedPrompt (ksp.eval.prompt_transforms.select_chunks); meta records the dropped chunks."""
    from ksp.eval import prompt_transforms as pt
    if mode not in DEDUP_MODES:
        raise ValueError(f'static_dedup mode {mode!r} not in {DEDUP_MODES}')
    t = DEFAULT_THR[mode] if thr is None else float(thr)
    if mode == 'pixel':
        if images is None:
            raise ValueError('static_dedup pixel needs the prompt chunk images')
        st = static_chunks_pixel(images, t)
    else:
        st = static_chunks_robot(cp.actions, t)
    keep = dedup_keep(st)
    if keep.all():
        return cp
    return pt.select_chunks(cp, np.flatnonzero(keep), dict(static_dedup=mode, static_dedup_thr=t,
                                                           static_dedup_dropped=int((~keep).sum()),
                                                           n_before_dedup=int(cp.n_chunks)))


def noisy_p(p_t, sigma: float, K: int, rng: np.random.Generator) -> np.ndarray:
    """p_t + N(0, sigma^2), clipped to the prompt's task range [0, K - 1]."""
    p = np.asarray(p_t, np.float64)
    if sigma <= 0:
        return p.copy()
    return np.clip(p + rng.normal(0.0, float(sigma), size=p.shape), 0.0, max(float(K) - 1.0, 0.0))


def object_vectors(obj_pos, joints=None) -> np.ndarray:
    """(F, O, 3) object positions [+ (F, J) joints] -> (F, 3 O [+ J]) object-state vectors."""
    x = np.asarray(obj_pos, np.float64).reshape(len(obj_pos), -1)
    if joints is not None and np.asarray(joints).size:
        x = np.concatenate([x, np.asarray(joints, np.float64).reshape(len(obj_pos), -1)], 1)
    return x


def oracle_progress(x_cur, X_prompt, p_prompt) -> np.ndarray:
    """§16.2.3 oracle p_t (validation only): nearest point of the current object state(s) x_cur (B, D) on the prompt's
    object-state path X_prompt (n, D) with progress p_prompt (n,) at its vertices (linear in between)."""
    from .locate import _nearest_on_polyline
    X = np.asarray(X_prompt, np.float64)
    P = np.asarray(p_prompt, np.float64)
    ok = np.isfinite(P)
    _, p = _nearest_on_polyline(np.atleast_2d(np.asarray(x_cur, np.float64)), X[ok], P[ok])
    return np.asarray(p, np.float64).reshape(-1)


def split_p(p) -> tuple:
    """p -> (k* = floor(p), rho_t = p - k*)."""
    p = np.asarray(p, np.float64)
    k = np.floor(p + 1e-9).astype(np.int64)
    return k, np.clip(p - k, 0.0, 1.0)


__all__ = ['DEDUP_MODES', 'DEFAULT_THR', 'static_chunks_pixel', 'static_chunks_robot', 'dedup_keep', 'dedup_static',
           'noisy_p', 'split_p', 'object_vectors', 'oracle_progress']
