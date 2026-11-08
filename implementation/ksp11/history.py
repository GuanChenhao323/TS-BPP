"""Causal, fixed-duration observation sampling shared by training and rollout."""
from __future__ import annotations

import numpy as np
from collections import deque

HISTORY_KEY = 'ksp11_history'
HISTORY_OBS_KEYS = ('agentview_rgb', 'eye_in_hand_rgb', 'ee_pos', 'ee_ori', 'gripper_states')


def sample_history(times, frames: int, seconds: float):
    """Indices, validity and actual offsets for a window ending at times[-1].

    Targets are evenly spaced in physical time. Keep the latest occurrence of
    a repeated source frame, so the current observation is always valid.
    Invalid indices are safe placeholders, never invented observations.
    """
    times = np.asarray(times, dtype=np.float64).reshape(-1)
    if not len(times) or not np.isfinite(times).all() or (np.diff(times) <= 0).any():
        raise ValueError('history requires finite, strictly increasing observation times')
    if int(frames) != frames or frames < 1 or not np.isfinite(seconds) or seconds <= 0:
        raise ValueError('history needs a positive frame count and duration')
    now = float(times[-1])
    targets = now + (np.linspace(-float(seconds), 0.0, int(frames))
                     if frames > 1 else np.zeros(1))
    # Floating point conversion of an exact control tick must not lose that tick.
    tol = 8 * np.finfo(np.float64).eps * max(1.0, abs(now), float(seconds))
    indices = np.searchsorted(times, targets + tol, side='right') - 1
    valid = indices >= 0
    indices = np.maximum(indices, 0)
    valid &= times[indices] >= now - float(seconds) - tol
    seen = set()
    for j in range(len(indices) - 1, -1, -1):
        if not valid[j] or int(indices[j]) in seen:
            valid[j] = False
        else:
            seen.add(int(indices[j]))
    offsets = np.where(valid, times[indices] - now, 0.0).astype(np.float32)
    return indices.astype(np.int64), valid, offsets


def history_steps(current: int, frames: int, seconds: float, dt: float):
    """Logical replay indices, mask and offsets at a fixed control rate."""
    if current < 0 or not np.isfinite(dt) or dt <= 0:
        raise ValueError('history needs a non-negative current step and positive control dt')
    start = max(0, int(current) - int(np.ceil(float(seconds) / float(dt))) - 1)
    available = np.arange(start, int(current) + 1, dtype=np.int64)
    indices, valid, offsets = sample_history(available * float(dt), frames, seconds)
    return available[indices], valid, offsets


class ObservationHistory:
    """Small per-control-step raw-observation ring, owned by one environment."""
    def __init__(self, frames: int, seconds: float, dt: float, keys):
        self.frames, self.seconds, self.dt = int(frames), float(seconds), float(dt)
        self.keys = tuple(keys)
        self.rows = deque(maxlen=int(np.ceil(self.seconds / self.dt)) + 2)

    def reset(self, obs=None):
        self.rows.clear()
        if obs is not None:
            self.append(0, obs)

    def append(self, step: int, obs):
        time = int(step) * self.dt
        if self.rows and time <= self.rows[-1][0]:
            raise ValueError('history control steps must increase within an episode')
        self.rows.append((time, {k: np.array(obs[k], copy=True) for k in self.keys}))

    def sample(self):
        if not self.rows:
            raise ValueError('history has no observation; begin the policy phase first')
        times = [row[0] for row in self.rows]
        indices, valid, offsets = sample_history(times, self.frames, self.seconds)
        rows = list(self.rows)
        obs = {k: np.stack([rows[int(i)][1][k] if ok else np.zeros_like(rows[-1][1][k])
                            for i, ok in zip(indices, valid)]) for k in self.keys}
        return dict(obs=obs, valid=valid, offsets=offsets)


__all__ = ['HISTORY_KEY', 'HISTORY_OBS_KEYS', 'sample_history', 'history_steps', 'ObservationHistory']
