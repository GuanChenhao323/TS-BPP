"""Prompt planning for KSP v7.2 (numpy only; shared by training batches and evaluation).

Given the full-rate RAW actions of a (possibly time-warped) demonstration, decide per 1 Hz chunk
  * the first frame (as BPP),
  * an EVENT frame inside the chunk (gripper command sign change, else a dwell = minimum-speed step when the speed
    drops below `dwell_ratio` x the episode median speed, else none),
  * the POST frame = event frame if present, else the first frame of the next chunk (last chunk: last step),
  * a standardised action-changepoint score (ksp.heuristics.changepoint_scores) used as a scorer INPUT feature.
All indices are in the step domain of the given action sequence; the caller maps them to source frames (time-warp).
Spec §2.1, §2.4.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

GRIPPER_INDEX = 9


@dataclass
class PromptPlan:
    n: int                      # number of chunks
    first_steps: np.ndarray     # (n,) step index of the first frame of each chunk
    event_steps: np.ndarray     # (n,) step index of the event frame or -1
    post_steps: np.ndarray      # (n,) step index of the post-configuration frame
    frame_steps: np.ndarray     # (F,) unique frames to load: first frames, then new event frames (chunk order)
    post_index: np.ndarray      # (n,) index into frame_steps of each chunk's post frame
    event_index: np.ndarray     # (n,) index into frame_steps of each chunk's event frame or -1 (may be < n)
    changepoint: np.ndarray     # (n,) standardised changepoint score
    chunk_actions: np.ndarray   # (n, chunk, 10) raw actions, zero-padded

    def as_metadata(self) -> Dict[str, np.ndarray]:
        return dict(ksp7_n=np.array([self.n], dtype=np.int64),
                    ksp7_post_index=self.post_index.astype(np.int64),
                    ksp7_event_index=self.event_index.astype(np.int64),
                    ksp7_changepoint=self.changepoint.astype(np.float32))


def _gripper_signs(actions: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    g = actions[:, GRIPPER_INDEX]
    s = np.where(g > threshold, 1.0, np.where(g < -threshold, -1.0, 0.0))
    nz = np.nonzero(s)[0]
    if nz.size == 0:
        return s
    s[: nz[0]] = s[nz[0]]
    for t in range(1, len(s)):
        if s[t] == 0:
            s[t] = s[t - 1]
    return s


def event_steps_per_chunk(actions: np.ndarray, chunk: int = 20, gripper_threshold: float = 0.5,
                          dwell_ratio: float = 0.1, event_offset: int = 0) -> np.ndarray:
    """(n,) event step per chunk or -1. `event_offset` shifts a gripper event later (fingers need a few steps to
    close/open); the shifted step is clipped to the sequence, not to the chunk. A dwell is never selected inside the
    span already covered by an earlier gripper event (up to its event frame + event_offset)."""
    a = np.asarray(actions, dtype=np.float64)
    T = len(a)
    n = int(np.ceil(T / chunk))
    signs = _gripper_signs(a, gripper_threshold)
    change = np.zeros(T, dtype=bool)
    if T > 1:
        change[1:] = (signs[1:] != signs[:-1]) & (signs[1:] != 0) & (signs[:-1] != 0)
    speed = np.linalg.norm(a[:, :3], axis=1)
    moving = speed[speed > 0]
    med = float(np.median(moving)) if moving.size else 0.0
    out = np.full(n, -1, dtype=np.int64)
    covered = -1        # last step belonging to an earlier gripper event (actuation pause + offset frame)
    for i in range(n):
        lo, hi = i * chunk, min((i + 1) * chunk, T)
        idx = np.nonzero(change[lo:hi])[0]
        if idx.size:
            out[i] = min(lo + int(idx[0]) + int(event_offset), T - 1)
            # the arm pauses while the fingers move: a dwell in [change, event frame + offset] is the SAME physical
            # event, so later chunks must not re-select it (P0 finding 2026-10-12: duplicate key frames)
            covered = max(covered, min(int(out[i]) + int(event_offset), T - 1))
            continue
        if med > 0:
            lo_d = max(lo, covered + 1)
            if covered >= 0 and lo_d == covered + 1:
                # ... including the rest of a pause that is contiguous with that event
                while lo_d < hi and speed[lo_d] < dwell_ratio * med:
                    lo_d += 1
            if lo_d >= hi:
                continue
            seg = speed[lo_d:hi]
            j = int(np.argmin(seg))
            if seg[j] < dwell_ratio * med:
                out[i] = lo_d + j
    return out


def standardised_changepoint(chunk_actions: np.ndarray) -> np.ndarray:
    from ksp.heuristics import changepoint_scores
    s = changepoint_scores(chunk_actions)
    finite = s[np.isfinite(s)]
    top = float(finite.max()) + 1.0 if finite.size else 1.0
    s = np.where(np.isfinite(s), s, top)
    sd = float(s.std())
    return ((s - s.mean()) / sd) if sd > 1e-8 else np.zeros_like(s)


def plan_prompt(actions: np.ndarray, chunk: int = 20, gripper_threshold: float = 0.5, dwell_ratio: float = 0.1,
                event_offset: int = 0, use_events: bool = True) -> PromptPlan:
    a = np.asarray(actions, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] < GRIPPER_INDEX + 1 or len(a) == 0:
        raise ValueError(f'expected raw (T, 10) actions, got {a.shape}')
    T = len(a)
    n = int(np.ceil(T / chunk))
    first = np.arange(n, dtype=np.int64) * chunk
    if use_events:
        events = event_steps_per_chunk(a, chunk, gripper_threshold, dwell_ratio, event_offset)
    else:
        events = np.full(n, -1, dtype=np.int64)
    post = np.empty(n, dtype=np.int64)
    for i in range(n):
        if events[i] >= 0:
            post[i] = events[i]
        elif i + 1 < n:
            post[i] = first[i + 1]
        else:
            post[i] = T - 1
    # unique frames: an event step that coincides with an already-listed frame (e.g. a shifted gripper event landing
    # on the next chunk's first frame) reuses that frame instead of loading the same image twice
    steps: List[int] = [int(x) for x in first]
    event_index = np.full(n, -1, dtype=np.int64)
    for i in range(n):
        if events[i] >= 0:
            e = int(events[i])
            if e in steps:
                event_index[i] = steps.index(e)
            else:
                steps.append(e)
                event_index[i] = len(steps) - 1
    frame_steps = np.asarray(steps, dtype=np.int64)
    post_index = np.empty(n, dtype=np.int64)
    for i in range(n):
        if events[i] >= 0:
            post_index[i] = event_index[i]
        elif i + 1 < n:
            post_index[i] = i + 1
        else:
            # last chunk without an event: its post frame is the last step; reuse an existing frame if equal
            hits = np.nonzero(frame_steps == T - 1)[0]
            if hits.size:
                post_index[i] = int(hits[0])
            else:
                frame_steps = np.concatenate([frame_steps, np.array([T - 1], dtype=np.int64)])
                post_index[i] = len(frame_steps) - 1
    padded = np.zeros((n * chunk, a.shape[1]))
    padded[:T] = a
    chunk_actions = padded.reshape(n, chunk, a.shape[1])
    cp = standardised_changepoint(chunk_actions) if n > 0 else np.zeros(0)
    return PromptPlan(n=n, first_steps=first, event_steps=events, post_steps=post, frame_steps=frame_steps,
                      post_index=post_index, event_index=event_index, changepoint=cp.astype(np.float32),
                      chunk_actions=chunk_actions.astype(np.float32))


def bend_mask(chunk_actions: np.ndarray, angle_deg: float = 30.0, slow_ratio: float = 0.1) -> np.ndarray:
    """v7.7 round 5 read-out (Fable §9.2): chunks where the path BENDS (AWE-style waypoints). chunk_actions (n, chunk, >=3)
    raw actions; chunk j is a bend if the mean translation direction changes by more than `angle_deg` to chunk j+1 or
    its mean speed is below `slow_ratio` x the median chunk speed (a pause). The last chunk is never a bend."""
    a = np.asarray(chunk_actions, dtype=np.float64)
    n = a.shape[0]
    out = np.zeros(n, dtype=bool)
    if n < 2:
        return out
    v = a[..., :3].mean(axis=1)                                            # (n, 3)
    sp = np.linalg.norm(v, axis=1)
    med = float(np.median(sp)) if np.any(sp > 0) else 0.0
    cos_thr = np.cos(np.radians(angle_deg))
    for j in range(n - 1):
        if sp[j] < slow_ratio * med:
            out[j] = True
            continue
        if sp[j] > 0 and sp[j + 1] > 0:
            c = float(v[j] @ v[j + 1] / (sp[j] * sp[j + 1]))
            out[j] = c < cos_thr
    return out


def subset_mask(rule: str, n: int, events: np.ndarray, k: int, rng: np.random.Generator,
                greedy: Optional[Sequence[int]] = None) -> np.ndarray:
    """Fixed key subsets of size k (the last chunk always included) for the round-5 probes (T6) and oracle (T5).
    rule: 'uniform' | 'random' | 'events_first' | 'nonevents_first' | 'greedy' (indices given)."""
    k = max(1, min(n, int(k)))
    keep = np.zeros(n, dtype=bool)
    keep[n - 1] = True
    rest = k - 1
    if rule == 'greedy':
        if greedy is None:
            raise ValueError("subset 'greedy' needs the selected indices")
        for i in list(greedy):
            if keep.sum() >= k:
                break
            keep[int(i)] = True
        return keep
    if rule == 'uniform':
        cand = [int(i) for i in np.unique(np.round(np.linspace(0, n - 2, max(rest, 0))).astype(int))] if rest > 0 else []
        keep[cand[:rest]] = True
        return keep
    if rule == 'random':
        if rest > 0:
            keep[rng.choice(n - 1, size=min(rest, n - 1), replace=False)] = True
        return keep
    ev = np.asarray(events, dtype=bool).copy()
    ev[n - 1] = False
    first = np.flatnonzero(ev) if rule == 'events_first' else np.flatnonzero(~ev[:n - 1])
    other = np.flatnonzero(~ev[:n - 1]) if rule == 'events_first' else np.flatnonzero(ev)
    for pool in (first, other):
        if rest <= 0:
            break
        take = min(rest, len(pool))
        if take > 0:
            idx = pool[np.unique(np.round(np.linspace(0, len(pool) - 1, take)).astype(int))]
            keep[idx] = True
            rest -= len(idx)
    return keep
