"""Label-free synthetic key beliefs for training (KSP v5 §2.2) — numpy only.

A training belief is the prompt chunk c* that the query's realised history aligns to:
  * anchors = steps where the raw gripper command changes sign (|g| > 0.5 counts as a sign;
    near-zero commands inherit the previous sign), plus 0 and T;
  * arc length s(t) = sum_{tau < t} ||dpos_tau|| (pauses add 0; time-warps preserve it);
  * equal anchor counts -> same segment j, equal in-segment arc fraction;
    otherwise -> equal global arc fraction s_B(t) / s_B(T);
  * EC episodes use their full realised history (prefix before the canonical recovery
    span included), given as a per-step global arc fraction by the publisher
    (`ksp_hist_arc_frac`), so the belief is where HISTORY says the robot is.
No simulator predicate and no model output is used. The belief is a model INPUT; the
loss is unchanged. Corruption (per sample): clean / flat / stale -d / ahead +d.

The prompt side is aligned in the prompt's own (possibly time-warped) step domain: the
warp preserves arc length and gripper sign changes, so c* = t* // chunk directly.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np

GRIPPER_INDEX = 9
MODE_CLEAN, MODE_FLAT, MODE_STALE, MODE_AHEAD = 0, 1, 2, 3
DEFAULT_MIX = (0.40, 0.30, 0.15, 0.15)     # clean, flat, stale, ahead


def gripper_signs(actions: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    g = np.asarray(actions, dtype=np.float64)[:, GRIPPER_INDEX]
    s = np.where(g > threshold, 1.0, np.where(g < -threshold, -1.0, 0.0))
    nz = np.nonzero(s)[0]
    if nz.size == 0:
        return np.zeros_like(s)
    s[: nz[0]] = s[nz[0]]
    for t in range(1, len(s)):        # forward fill
        if s[t] == 0:
            s[t] = s[t - 1]
    return s


def anchors(actions: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """Sorted steps t >= 1 where the (filled) gripper sign differs from step t-1."""
    s = gripper_signs(actions, threshold)
    if len(s) < 2:
        return np.zeros(0, dtype=np.int64)
    return (np.nonzero(s[1:] != s[:-1])[0] + 1).astype(np.int64)


def cum_arc(actions: np.ndarray) -> np.ndarray:
    """s with s[t] = arc length before step t; len T + 1."""
    d = np.linalg.norm(np.asarray(actions, dtype=np.float64)[:, :3], axis=1)
    return np.concatenate([[0.0], np.cumsum(d)])


def _inverse(s: np.ndarray, lo: int, hi: int, frac: float) -> int:
    """First step u in [lo, hi) whose arc s[u]-s[lo] reaches frac of the segment arc
    (time fraction when the segment has no motion)."""
    hi = max(hi, lo + 1)
    span = s[hi] - s[lo]
    frac = float(np.clip(frac, 0.0, 1.0))
    if span <= 1e-12:
        return int(min(hi - 1, lo + int(np.floor(frac * (hi - lo)))))
    target = s[lo] + frac * span
    u = int(np.searchsorted(s[lo:hi + 1], target - 1e-12, side='left')) + lo
    return int(np.clip(u, lo, hi - 1))


class ArcProfile:
    """Precomputed arc length and gripper anchors of one action sequence."""

    __slots__ = ('T', 's', 'anchors')

    def __init__(self, actions: np.ndarray):
        a = np.asarray(actions)
        self.T = int(len(a))
        self.s = cum_arc(a)
        self.anchors = anchors(a)


def align_profiles(q: ArcProfile, t: int, p: ArcProfile, hist_frac: Optional[float] = None) -> Tuple[int, str]:
    """Prompt step t* aligned to query step t. Returns (t*, rule in {'segment','global','history'})."""
    if p.T == 0:
        raise ValueError('empty prompt')
    if hist_frac is not None:
        return _inverse(p.s, 0, p.T, float(hist_frac)), 'history'
    t = int(np.clip(t, 0, max(q.T - 1, 0)))
    aq, ap = q.anchors, p.anchors
    if len(aq) == len(ap):
        bq = np.concatenate([[0], aq, [q.T]])
        bp = np.concatenate([[0], ap, [p.T]])
        j = int(np.searchsorted(aq, t, side='right'))           # segment index
        lo, hi = int(bq[j]), int(bq[j + 1])
        span = q.s[hi] - q.s[lo]
        f = (q.s[t] - q.s[lo]) / span if span > 1e-12 else (t - lo) / max(hi - lo, 1)
        return _inverse(p.s, int(bp[j]), int(bp[j + 1]), f), 'segment'
    total = q.s[q.T]
    f = q.s[t] / total if total > 1e-12 else t / max(q.T, 1)
    return _inverse(p.s, 0, p.T, f), 'global'


def align_step(query_actions: np.ndarray, t: int, prompt_actions: np.ndarray,
               hist_frac: Optional[float] = None) -> Tuple[int, str]:
    """Prompt step t* aligned to query step t. Returns (t*, rule)."""
    return align_profiles(ArcProfile(query_actions), t, ArcProfile(prompt_actions), hist_frac)


def align_chunk(query_actions: np.ndarray, t: int, prompt_actions: np.ndarray, n_valid_chunks: int,
                chunk: int = 20, hist_frac: Optional[float] = None) -> Tuple[int, str]:
    t_star, rule = align_step(query_actions, t, prompt_actions, hist_frac)
    return int(min(t_star // chunk, max(n_valid_chunks - 1, 0))), rule


def history_arc_fraction(raw_actions: np.ndarray, start: int, stop: int) -> np.ndarray:
    """Per-step global arc fraction of the FULL raw episode for canonical steps [start, stop)
    (written by the EC publisher as `ksp_hist_arc_frac`)."""
    s = cum_arc(raw_actions)
    total = s[-1]
    idx = np.arange(int(start), int(stop))
    if total <= 1e-12:
        return idx / max(len(raw_actions), 1)
    return s[idx] / total


def sample_corruption(rng: np.random.Generator, mix: Sequence[float] = DEFAULT_MIX,
                      max_shift: int = 2) -> Tuple[int, int]:
    """(mode, shift d >= 0). d is in rank (key) units; 0 for clean / flat."""
    mix = np.asarray(mix, dtype=np.float64)
    if mix.shape != (4,) or (mix < 0).any() or mix.sum() <= 0:
        raise ValueError(f'bad corruption mix {mix}')
    mode = int(rng.choice(4, p=mix / mix.sum()))
    d = int(rng.integers(1, max_shift + 1)) if mode in (MODE_STALE, MODE_AHEAD) else 0
    return mode, d
