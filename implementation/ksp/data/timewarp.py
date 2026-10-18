"""Counterfactual time-warping of behavior prompts (KSP v4, section d / B1).

Pure numpy. Shared by training-time prompt augmentation and evaluation-time
prompt perturbations (E0.2 / out-of-range tests), so both use one definition.

Action convention (BPP LIBERO): raw 10-d delta actions
    [dpos (3), drot as rotation_6d (6), gripper (1)]
where rotation_6d follows pytorch3d: the first two ROWS of the rotation matrix.
Warping happens in this raw (un-normalized) space, before the policy normalizer.

A warp maps the original full-rate sequence (length T) to a warped sequence of
length T'. For every warped step we return
    * the warped action (10,)
    * the source frame index whose observation represents that step
One fractional-coverage rule handles every speed s: warped step j covers original
time [j s, (j+1) s); positions are overlap-weighted sums, rotations are overlap-scaled
(axis-angle) and composed in time order, gripper = last covered value. Pauses repeat a
frame with zero motion and held gripper.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Sequence, Tuple

import numpy as np

# ----------------------------------------------------------------------------
# rotation helpers (numpy re-implementation of pytorch3d conventions)
# ----------------------------------------------------------------------------


def rot6d_to_matrix(d6: np.ndarray) -> np.ndarray:
    d6 = np.asarray(d6, dtype=np.float64)
    a1, a2 = d6[..., :3], d6[..., 3:]
    b1 = a1 / np.clip(np.linalg.norm(a1, axis=-1, keepdims=True), 1e-12, None)
    b2 = a2 - np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    b2 = b2 / np.clip(np.linalg.norm(b2, axis=-1, keepdims=True), 1e-12, None)
    b3 = np.cross(b1, b2)
    return np.stack([b1, b2, b3], axis=-2)


def matrix_to_rot6d(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m)
    return m[..., :2, :].reshape(m.shape[:-2] + (6,))


def matrix_to_axis_angle(m: np.ndarray) -> np.ndarray:
    """Rotation matrix (..., 3, 3) -> axis-angle (..., 3). Robust near 0 and pi."""
    m = np.asarray(m, dtype=np.float64)
    tr = np.trace(m, axis1=-2, axis2=-1)
    cos = np.clip((tr - 1.0) / 2.0, -1.0, 1.0)
    angle = np.arccos(cos)
    vee = np.stack([m[..., 2, 1] - m[..., 1, 2],
                    m[..., 0, 2] - m[..., 2, 0],
                    m[..., 1, 0] - m[..., 0, 1]], axis=-1)
    sin = np.sin(angle)
    out = np.zeros(m.shape[:-2] + (3,))
    small = angle < 1e-6
    near_pi = angle > np.pi - 1e-4
    regular = ~(small | near_pi)
    if np.any(regular):
        out[regular] = vee[regular] / (2.0 * sin[regular, None]) * angle[regular, None]
    if np.any(small):
        out[small] = vee[small] / 2.0  # first-order
    if np.any(near_pi):
        mp = m[near_pi]
        diag = np.clip((np.diagonal(mp, axis1=-2, axis2=-1) + 1.0) / 2.0, 0.0, None)
        axis = np.sqrt(diag)
        # fix signs using off-diagonal terms relative to the largest component
        for row, (mat, ax) in enumerate(zip(mp, axis)):
            k = int(np.argmax(ax))
            for j in range(3):
                if j != k:
                    ax[j] = np.copysign(ax[j], mat[k, j] + mat[j, k])
            axis[row] = ax / max(np.linalg.norm(ax), 1e-12)
        out[near_pi] = axis * angle[near_pi, None]
    return out


def axis_angle_to_matrix(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    angle = np.linalg.norm(v, axis=-1, keepdims=True)
    axis = v / np.clip(angle, 1e-12, None)
    x, y, z = axis[..., 0], axis[..., 1], axis[..., 2]
    zero = np.zeros_like(x)
    k = np.stack([np.stack([zero, -z, y], -1), np.stack([z, zero, -x], -1), np.stack([-y, x, zero], -1)], -2)
    a = angle[..., None]
    eye = np.broadcast_to(np.eye(3), k.shape)
    r = eye + np.sin(a) * k + (1 - np.cos(a)) * (k @ k)
    small = (angle[..., 0] < 1e-12)
    if np.any(small):
        r = np.where(small[..., None, None], np.broadcast_to(np.eye(3), r.shape), r)
    return r


# ----------------------------------------------------------------------------
# warp specification
# ----------------------------------------------------------------------------


@dataclass
class WarpSpec:
    """Piecewise-constant speed profile over the ORIGINAL timeline plus pauses.

    boundaries: increasing original-step indices [0, b1, ..., T] delimiting segments.
    speeds: one speed factor per segment (>1 faster, <1 slower).
    pauses: list of (original_step_index, n_pause_steps) inserted BEFORE that step.
    offset: number of warped steps dropped at the start before chunking (grid offset phi).
    """

    boundaries: List[int]
    speeds: List[float]
    pauses: List[Tuple[int, int]] = field(default_factory=list)
    offset: int = 0

    def validate(self, T: int) -> None:
        if self.boundaries[0] != 0 or self.boundaries[-1] != T:
            raise ValueError("boundaries must start at 0 and end at T")
        if any(b1 <= b0 for b0, b1 in zip(self.boundaries[:-1], self.boundaries[1:])):
            raise ValueError("boundaries must be strictly increasing")
        if len(self.speeds) != len(self.boundaries) - 1:
            raise ValueError("one speed per segment")
        if any(s <= 0 for s in self.speeds):
            raise ValueError("speeds must be positive")
        if self.offset < 0:
            raise ValueError("offset must be >= 0")
        for t, n in self.pauses:
            if not (0 <= t <= T) or n < 0:
                raise ValueError("invalid pause")


def identity_spec(T: int) -> WarpSpec:
    return WarpSpec(boundaries=[0, T], speeds=[1.0])


def global_speed_spec(T: int, speed: float) -> WarpSpec:
    return WarpSpec(boundaries=[0, T], speeds=[float(speed)])


def sample_warp_spec(T: int, rng: np.random.Generator, *, n_segments: Tuple[int, int] = (2, 5),
                     speed_range: Tuple[float, float] = (0.5, 2.5), pause_prob: float = 0.5,
                     n_pauses: Tuple[int, int] = (1, 3), pause_seconds: Tuple[float, float] = (0.5, 3.0),
                     control_hz: int = 20, offset_max: int = 19) -> WarpSpec:
    """Training distribution of v4 section d (B1). Speeds ~ LogUniform(speed_range)."""
    k = int(rng.integers(n_segments[0], n_segments[1] + 1))
    k = max(1, min(k, T))
    cuts = np.sort(rng.choice(np.arange(1, T), size=k - 1, replace=False)) if k > 1 and T > 1 else np.array([], int)
    boundaries = [0] + [int(c) for c in cuts] + [T]
    lo, hi = np.log(speed_range[0]), np.log(speed_range[1])
    speeds = [float(np.exp(rng.uniform(lo, hi))) for _ in range(len(boundaries) - 1)]
    pauses: List[Tuple[int, int]] = []
    if rng.random() < pause_prob:
        for _ in range(int(rng.integers(n_pauses[0], n_pauses[1] + 1))):
            t = int(rng.integers(0, T))
            n = int(round(rng.uniform(*pause_seconds) * control_hz))
            pauses.append((t, n))
    offset = int(rng.integers(0, offset_max + 1)) if offset_max > 0 else 0
    return WarpSpec(boundaries=boundaries, speeds=speeds, pauses=sorted(pauses), offset=offset)


# ----------------------------------------------------------------------------
# core warp
# ----------------------------------------------------------------------------


def _compose_rot6d(rot6d_seq: np.ndarray) -> np.ndarray:
    """Compose delta rotations applied in time order: R = R_k ... R_2 R_1."""
    mats = rot6d_to_matrix(rot6d_seq)
    total = np.eye(3)
    for m in mats:
        total = m @ total
    return matrix_to_rot6d(total)


def _root_rot6d(rot6d: np.ndarray, m: int) -> np.ndarray:
    aa = matrix_to_axis_angle(rot6d_to_matrix(rot6d))
    return matrix_to_rot6d(axis_angle_to_matrix(aa / m))


def _zero_action_like(action: np.ndarray) -> np.ndarray:
    z = np.zeros_like(action)
    z[3:9] = matrix_to_rot6d(np.eye(3))
    z[9] = action[9]
    return z


def _scaled_rot(rot6d: np.ndarray, frac: float) -> np.ndarray:
    """Rotation matrix of a delta rotation scaled by `frac` (axis-angle * frac)."""
    if frac >= 1.0 - 1e-12:
        return rot6d_to_matrix(rot6d)
    return axis_angle_to_matrix(matrix_to_axis_angle(rot6d_to_matrix(rot6d)) * frac)


def warp_actions(actions: np.ndarray, spec: WarpSpec) -> Tuple[np.ndarray, np.ndarray]:
    """Warp a full-rate action sequence with a piecewise-constant speed profile.

    Unified fractional-coverage rule (same code for speed-up and slow-down): inside a
    segment [a, b) with speed s, warped step j covers original time [a + j s, a + (j+1) s).
    Its action is the overlap-weighted sum of the covered original deltas (positions summed
    with weights, rotations scaled by their overlap in axis-angle and composed in time
    order), the gripper is the value of the last covered original step, and the shown
    observation is the first covered original frame. s = 1 reproduces the input exactly;
    total displacement and total rotation are preserved for every s.

    Returns (warped_actions (T', 10), source_frame (T',)), monotone source frames,
    after dropping the first `offset` warped steps.
    """
    actions = np.asarray(actions, dtype=np.float64)
    T = actions.shape[0]
    if actions.ndim != 2 or actions.shape[1] != 10:
        raise ValueError("expected (T, 10) actions [pos3, rot6d, gripper]")
    spec.validate(T)
    pending = sorted((int(t), int(n)) for t, n in spec.pauses if n > 0)
    pi = 0

    out_actions: List[np.ndarray] = []
    out_frames: List[int] = []

    def emit_pauses(upto: int, frame: int, ref_action: np.ndarray) -> None:
        nonlocal pi
        while pi < len(pending) and pending[pi][0] < upto:
            for _ in range(pending[pi][1]):
                out_actions.append(_zero_action_like(ref_action))
                out_frames.append(frame)
            pi += 1

    for seg, speed in enumerate(spec.speeds):
        a, b = spec.boundaries[seg], spec.boundaries[seg + 1]
        length = b - a
        n_steps = max(1, int(np.ceil(length / speed - 1e-9)))
        for j in range(n_steps):
            u0 = a + j * speed
            u1 = min(float(b), a + (j + 1) * speed)
            if u0 >= b - 1e-12:
                break
            t0 = int(np.floor(u0 + 1e-9))
            t1 = int(np.ceil(u1 - 1e-9))
            t1 = max(t1, t0 + 1)
            emit_pauses(t1, t0, actions[t0])
            act = np.zeros(10)
            total_rot = np.eye(3)
            for t in range(t0, min(t1, b)):
                frac = min(u1, t + 1) - max(u0, t)
                if frac <= 1e-12:
                    continue
                act[:3] += frac * actions[t, :3]
                total_rot = _scaled_rot(actions[t, 3:9], frac) @ total_rot
            act[3:9] = matrix_to_rot6d(total_rot)
            act[9] = actions[min(t1, b) - 1, 9]
            out_actions.append(act)
            out_frames.append(t0)
    emit_pauses(T + 1, T - 1, actions[-1])

    warped = np.stack(out_actions).astype(np.float32)
    frames = np.asarray(out_frames, dtype=np.int64)
    if spec.offset:
        warped, frames = warped[spec.offset:], frames[spec.offset:]
    if len(warped) == 0:  # never return an empty prompt
        warped, frames = np.asarray(actions[:1], np.float32), np.zeros(1, np.int64)
    return warped, frames


def chunk_warped(warped_actions: np.ndarray, frames: np.ndarray, chunk: int = 20,
                 pad: str = "zeros") -> Tuple[np.ndarray, np.ndarray]:
    """Chunk a warped sequence BPP-style.

    Returns (chunk_actions (n, chunk, 10), chunk_frames (n,)): chunk k shows the
    observation of source frame frames[k*chunk] and the following `chunk` warped actions.
    A trailing partial chunk is kept and zero-padded (BPP pad_end_prompt_actions=zeros).
    """
    Tw = len(warped_actions)
    n = int(np.ceil(Tw / chunk))
    padded = np.zeros((n * chunk, warped_actions.shape[1]), dtype=warped_actions.dtype)
    padded[:Tw] = warped_actions
    if pad != "zeros":
        raise ValueError("only zero padding is supported (BPP LIBERO setting)")
    return padded.reshape(n, chunk, -1), frames[np.arange(n) * chunk]


def integrate_positions(actions: np.ndarray) -> np.ndarray:
    """Cumulative EEF displacement implied by delta positions (for tests/diagnostics)."""
    return np.cumsum(np.asarray(actions)[:, :3], axis=0)


def compose_all_rotations(actions: np.ndarray) -> np.ndarray:
    return rot6d_to_matrix(_compose_rot6d(np.asarray(actions)[:, 3:9]))


# ----------------------------------------------------------------------------
# chunk-level prompt surgery used by diagnostics (E0.2 delete conditions)
# ----------------------------------------------------------------------------


def delete_chunks(n_chunks: int, delete: Sequence[int]) -> np.ndarray:
    """Indices of chunks kept after deleting `delete` (order preserved)."""
    delete = set(int(i) for i in delete)
    return np.asarray([i for i in range(n_chunks) if i not in delete], dtype=np.int64)
