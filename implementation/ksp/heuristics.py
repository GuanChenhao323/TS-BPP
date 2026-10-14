"""Token-matched heuristic chunk selections (numpy; shared by training controls and eval).

All functions take RAW (un-normalized) chunked prompt actions of shape (n, chunk, 10) =
[dpos(3), rot6d(6), gripper(1)] for the n VALID chunks and return a sorted index array of
exactly k kept chunks (first and last chunk always kept when k >= 2).

* arclength: chunks at equal end-effector arc-length spacing (speed-adaptive subsampling,
  the strongest "how far did the hand move" heuristic).
* changepoint: PACE-style action-change boundaries (our re-implementation of the cue set
  in PACE 2610.07917 Sec. IV-C: motion direction, speed, pauses, jerk proxy, gripper),
  ranked with +-1 chunk non-maximum suppression.
"""

from __future__ import annotations

import numpy as np

GRIPPER_INDEX = 9


def _finish(n: int, k: int, chosen, fill_order) -> np.ndarray:
    out = []
    for c in list(chosen):
        c = int(c)
        if 0 <= c < n and c not in out:
            out.append(c)
    for c in fill_order:
        if len(out) >= k:
            break
        c = int(c)
        if c not in out:
            out.append(c)
    out = np.sort(np.asarray(out[:k], dtype=np.int64))
    if len(out) != k:
        raise AssertionError(f'heuristic selected {len(out)} != {k}')
    return out


def _check(chunk_actions: np.ndarray, k: int):
    a = np.asarray(chunk_actions, dtype=np.float64)
    if a.ndim != 3 or a.shape[-1] < GRIPPER_INDEX + 1:
        raise ValueError(f'expected (n, chunk, 10) raw actions, got {a.shape}')
    n = a.shape[0]
    if n == 0:
        raise ValueError('empty prompt')
    k = int(min(max(int(k), 1), n))
    return a, n, k


def arclength_keep(chunk_actions: np.ndarray, k: int) -> np.ndarray:
    a, n, k = _check(chunk_actions, k)
    arc = np.linalg.norm(a[..., :3], axis=-1).sum(-1)          # (n,)
    if k == 1:
        return np.array([0], dtype=np.int64)
    end = np.cumsum(arc)
    total = float(end[-1])
    if total <= 1e-12:
        idx = np.round(np.linspace(0, n - 1, k)).astype(np.int64)
        return _finish(n, k, idx, range(n))
    targets = np.linspace(0.0, total, k)
    idx = np.searchsorted(end, targets, side='left')
    idx = np.clip(idx, 0, n - 1)
    idx[0], idx[-1] = 0, n - 1
    fill = np.argsort(-arc, kind='stable')                    # most motion first
    return _finish(n, k, idx, fill)


def changepoint_scores(chunk_actions: np.ndarray) -> np.ndarray:
    """Per-chunk boundary score (score[c] compares chunk c with chunk c-1); first/last = inf."""
    a = np.asarray(chunk_actions, dtype=np.float64)
    n = a.shape[0]
    score = np.zeros(n)
    if n <= 2:
        score[:] = np.inf
        return score
    dpos = a[..., :3]
    step_speed = np.linalg.norm(dpos, axis=-1)                 # (n, chunk)
    speed = step_speed.mean(-1)
    vel = dpos.mean(1)
    med = float(np.median(speed[speed > 0])) if np.any(speed > 0) else 1.0
    med = max(med, 1e-9)
    moving = speed > 0.1 * med
    # direction change (only when both chunks move)
    nv = np.linalg.norm(vel, axis=-1)
    unit = vel / np.maximum(nv, 1e-12)[:, None]
    cos = (unit[1:] * unit[:-1]).sum(-1)
    direction = np.where(moving[1:] & moving[:-1], 1.0 - cos, 0.0)
    speed_change = np.abs(speed[1:] - speed[:-1]) / med
    pause = (moving[1:] != moving[:-1]).astype(float)
    # jerk proxy: change of within-chunk speed profile slope
    slope = (step_speed[:, -1] - step_speed[:, 0]) / med
    jerk = np.abs(slope[1:] - slope[:-1])
    g = a[..., GRIPPER_INDEX]
    gs = np.sign(np.where(np.abs(g) > 0.5, g, 0.0))
    first_sign = np.array([row[np.nonzero(row)[0][0]] if np.any(row) else 0.0 for row in gs])
    last_sign = np.array([row[np.nonzero(row)[0][-1]] if np.any(row) else 0.0 for row in gs])
    within = np.array([np.any((row[1:] != row[:-1]) & (row[1:] != 0) & (row[:-1] != 0)) for row in gs])
    grip = ((last_sign[:-1] != first_sign[1:]) & (last_sign[:-1] != 0) & (first_sign[1:] != 0)) | within[1:]
    score[1:] = direction + speed_change + pause + 0.25 * jerk + 2.0 * grip.astype(float)
    if within[0]:
        score[0] += 2.0
    score[0] = score[-1] = np.inf
    return score


def changepoint_keep(chunk_actions: np.ndarray, k: int) -> np.ndarray:
    a, n, k = _check(chunk_actions, k)
    s = changepoint_scores(a)
    finite = np.where(np.isfinite(s), s, 0.0)
    # +-1 chunk non-maximum suppression (peak filtering), then fill by raw score
    peak = np.ones(n, dtype=bool)
    peak[1:] &= finite[1:] >= finite[:-1]
    peak[:-1] &= finite[:-1] >= finite[1:]
    primary = [c for c in np.argsort(-np.where(np.isinf(s), np.inf, np.where(peak, finite, -1.0)), kind='stable')]
    order = list(np.argsort(-np.where(np.isinf(s), np.inf, finite), kind='stable'))
    chosen = [c for c in primary if np.isinf(s[c]) or peak[c]][:k]
    return _finish(n, k, chosen, order)


def heuristic_keep(method: str, chunk_actions: np.ndarray, k: int) -> np.ndarray:
    if method == 'arclength':
        return arclength_keep(chunk_actions, k)
    if method == 'changepoint':
        return changepoint_keep(chunk_actions, k)
    raise ValueError(f'unknown heuristic {method}')
