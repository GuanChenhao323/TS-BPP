"""Prompt transforms for E0.2 / E0.4 / R-D curves / prompt surgery (pure numpy).

Input: one raw prompt demonstration given as
    * raw full-rate 10-d actions (T, 10) = [dpos3, rot6d6, gripper1] (BPP LIBERO, un-normalized,
      i.e. exactly ``sampler.prepared_replay_buffer['action']`` for that episode), and
    * a frame accessor ``frames -> {obs_key: array[len(frames), ...]}`` (or full-rate obs arrays),
      used only by :func:`materialize`.
Output: a :class:`ChunkedPrompt` = BPP chunked prompt description:
    * ``actions`` (n, 20, 10) float32, trailing partial chunk zero padded
      (identical to ``PromptActionChunker(pad_end_prompt_actions='zeros')`` on pair prompts),
    * ``frames`` (n,) source frame index whose observation is shown for chunk k,
    * ``sources`` (n,) which source demo the chunk comes from (0 = primary prompt; surgery uses 1 too),
    * ``source_chunks`` (n,) identity-chunk index of that frame in its source demo (frames // 20),
    * ``keep_mask`` optional (n,) bool, only for keep-mask transforms applied by *override*
      (KSP encoder ``set_keep_override``); deletion transforms drop chunks instead,
    * ``step_frames`` optional (n, 20) int64 source frame of EVERY step slot of every chunk (-1 = zero-padded
      slot): the full-rate (warped) frame map that KSP v7.2 prompts need (event frames inside chunks); carried
      through warps, deletions, resampling and surgery (sources per slot = ``sources`` of the chunk),
    * ``meta`` JSON-serializable transform record.

Every transform is deterministic given (name, params, seed). Use :func:`transform_seed` to derive
per-prompt seeds from (global seed, task uid, episode uid) so that the same prompt receives the same
transform in every paired condition, independent of rollout batching.

Chunk deletion (delete_* and keep-mask application 'delete') removes chunks from the chunk sequence;
the remaining chunks are re-indexed 0..n'-1, i.e. BPP sees a shorter prompt whose absolute position
embeddings are those of the new indices (exactly what BPP would see if the prompt had been shorter).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from ksp import heuristics as hk
from ksp.data import timewarp as tw

CHUNK = 20
CONTROL_HZ = 20

GLOBAL_SPEEDS = (0.25, 0.5, 2.0, 4.0)
KEEP_METHODS = ("uniform", "random", "gripper_event", "bpp_attention", "arclength", "changepoint")
HEURISTIC_KEEP_METHODS = ("arclength", "changepoint")   # ksp.heuristics on the raw chunked actions
OVERLENGTH_MODES = ("skip", "truncate", "resample", "error")
KEEP_FRACTIONS = (0.1, 0.2, 0.3, 0.5, 1.0)

TRANSFORM_NAMES = (
    "identity",
    "speed_0.25", "speed_0.5", "speed_2", "speed_4",
    "piecewise_in", "piecewise_out",
    "pause_short", "pause_long",
    "delete_transit", "delete_event",
    "keep",
    "swap_transit", "swap_keys",
    "retry", "retry_all", "mixed",
)


class TransformNotApplicable(ValueError):
    """Raised when a transform is undefined for a prompt (e.g. no events, mismatched key groups)."""


@dataclass
class ChunkedPrompt:
    actions: np.ndarray
    frames: np.ndarray
    sources: np.ndarray
    source_chunks: np.ndarray
    meta: dict = field(default_factory=dict)
    keep_mask: Optional[np.ndarray] = None
    step_frames: Optional[np.ndarray] = None

    @property
    def n_chunks(self) -> int:
        return int(len(self.frames))

    def validate(self, chunk: int = CHUNK) -> None:
        n = self.n_chunks
        if n < 1:
            raise ValueError("empty prompt")
        if self.actions.shape != (n, chunk, 10):
            raise ValueError(f"actions shape {self.actions.shape} != {(n, chunk, 10)}")
        for name in ("frames", "sources", "source_chunks"):
            if getattr(self, name).shape != (n,):
                raise ValueError(f"{name} must have shape ({n},)")
        if self.keep_mask is not None and (self.keep_mask.shape != (n,) or self.keep_mask.dtype != np.bool_):
            raise ValueError("keep_mask must be bool (n,)")
        if self.keep_mask is not None and not self.keep_mask.any():
            raise ValueError("keep_mask must keep at least one chunk")
        if self.step_frames is not None:
            sf = self.step_frames
            if sf.shape != (n, chunk) or not np.issubdtype(sf.dtype, np.integer):
                raise ValueError(f"step_frames must be int ({n}, {chunk})")
            if (sf[:, 0] != self.frames).any():
                raise ValueError("step_frames[:, 0] must equal the chunk frames")


# ----------------------------------------------------------------------------
# seeds
# ----------------------------------------------------------------------------


def stable_hash(*parts) -> int:
    text = "\x1f".join(str(p) for p in parts).encode("utf8")
    return int.from_bytes(hashlib.sha256(text).digest()[:8], "big")


def transform_seed(global_seed: int, *identity) -> int:
    """Deterministic 63-bit seed from a global seed and identity strings (task uid, episode uid, ...)."""
    return stable_hash(int(global_seed), *identity) & ((1 << 63) - 1)


def _rng(seed: int, name: str) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([int(seed) & ((1 << 63) - 1), stable_hash(name) & ((1 << 63) - 1)]))


# ----------------------------------------------------------------------------
# basic chunking
# ----------------------------------------------------------------------------


def _check_actions(actions: np.ndarray) -> np.ndarray:
    actions = np.asarray(actions)
    if actions.ndim != 2 or actions.shape[1] != 10 or len(actions) < 1:
        raise ValueError("expected raw (T, 10) actions [pos3, rot6d, gripper]")
    if not np.isfinite(actions).all():
        raise ValueError("non-finite prompt actions")
    return actions


def _from_warp(warped: np.ndarray, frames: np.ndarray, chunk: int, meta: dict) -> ChunkedPrompt:
    frames = np.asarray(frames, np.int64)
    ca, cf = tw.chunk_warped(np.asarray(warped, np.float32), frames, chunk)
    sf = np.full(len(cf) * chunk, -1, np.int64)
    sf[:len(frames)] = frames
    cp = ChunkedPrompt(actions=ca.astype(np.float32), frames=cf.astype(np.int64),
                       sources=np.zeros(len(cf), np.int64), source_chunks=(cf // chunk).astype(np.int64),
                       meta=meta, step_frames=sf.reshape(len(cf), chunk))
    cp.validate(chunk)
    return cp


def chunk_identity(actions: np.ndarray, chunk: int = CHUNK) -> ChunkedPrompt:
    """BPP's own chunking of an untouched prompt (pad_end_prompt_actions = zeros)."""
    actions = _check_actions(actions)
    T = len(actions)
    return _from_warp(actions.astype(np.float32), np.arange(T, dtype=np.int64), chunk,
                      dict(name="identity", n_frames=T, chunk=chunk))


def select_chunks(cp: ChunkedPrompt, indices: Sequence[int], meta_update: Optional[dict] = None) -> ChunkedPrompt:
    """Keep chunks `indices` (in the given order); re-indexed as a shorter prompt."""
    idx = np.asarray(indices, dtype=np.int64)
    if idx.size == 0:
        raise TransformNotApplicable("deletion would leave an empty prompt")
    meta = dict(cp.meta)
    meta.update(meta_update or {})
    out = ChunkedPrompt(actions=cp.actions[idx].copy(), frames=cp.frames[idx].copy(),
                        sources=cp.sources[idx].copy(), source_chunks=cp.source_chunks[idx].copy(), meta=meta,
                        keep_mask=None if cp.keep_mask is None else cp.keep_mask[idx].copy(),
                        step_frames=None if cp.step_frames is None else cp.step_frames[idx].copy())
    return out


# ----------------------------------------------------------------------------
# event helpers (chunk-level)
# ----------------------------------------------------------------------------


def event_chunks_from_steps(event_steps: Sequence[int], n_chunks: int, chunk: int = CHUNK) -> np.ndarray:
    """Identity-chunk index of each event step (clipped to the prompt), sorted unique."""
    steps = np.asarray(list(event_steps), dtype=np.int64)
    if steps.size == 0:
        return np.zeros(0, np.int64)
    return np.unique(np.clip(steps // chunk, 0, n_chunks - 1))


def dilate_mask(chunks: Sequence[int], n_chunks: int, tol: int = 1) -> np.ndarray:
    mask = np.zeros(n_chunks, dtype=bool)
    for c in np.asarray(list(chunks), dtype=np.int64):
        mask[max(0, c - tol):min(n_chunks, c + tol + 1)] = True
    return mask


def event_chunk_mask(event_steps: Sequence[int], n_chunks: int, chunk: int = CHUNK, tol: int = 1) -> np.ndarray:
    """Chunks within +-tol chunks of an event (oracle 'event chunks')."""
    return dilate_mask(event_chunks_from_steps(event_steps, n_chunks, chunk), n_chunks, tol)


def _transit_pause_positions(T: int, n: int, rng: np.random.Generator, event_steps: Optional[Sequence[int]],
                             margin: int) -> List[int]:
    candidates = np.arange(1, max(T, 2))
    if event_steps is not None and len(event_steps):
        ev = np.asarray(list(event_steps), dtype=np.int64)
        far = np.min(np.abs(candidates[:, None] - ev[None, :]), axis=1) > margin
        if far.any():
            candidates = candidates[far]
    replace = len(candidates) < n
    return sorted(int(x) for x in rng.choice(candidates, size=n, replace=replace))


# ----------------------------------------------------------------------------
# warping transforms
# ----------------------------------------------------------------------------


def _spec_meta(spec: tw.WarpSpec) -> dict:
    return dict(boundaries=[int(b) for b in spec.boundaries], speeds=[float(s) for s in spec.speeds],
                pauses=[[int(t), int(n)] for t, n in spec.pauses], offset=int(spec.offset))


def warp_prompt(actions: np.ndarray, spec: tw.WarpSpec, name: str, chunk: int = CHUNK, **meta) -> ChunkedPrompt:
    actions = _check_actions(actions)
    warped, frames = tw.warp_actions(np.asarray(actions, np.float64), spec)
    info = dict(name=name, n_frames=int(len(actions)), n_warped_steps=int(len(warped)), chunk=chunk,
                warp=_spec_meta(spec))
    info.update(meta)
    return _from_warp(warped, frames, chunk, info)


def global_speed(actions, speed: float, chunk: int = CHUNK) -> ChunkedPrompt:
    T = len(_check_actions(actions))
    return warp_prompt(actions, tw.global_speed_spec(T, speed), f"speed_{speed:g}", chunk, speed=float(speed))


def piecewise_speeds(actions, seed: int, *, out_of_range: bool = False, chunk: int = CHUNK) -> ChunkedPrompt:
    """In-range: 2-5 segments, s ~ LogUniform(0.5, 2.5). Out-of-range: 6-8 segments, LogUniform(0.25, 4)."""
    T = len(_check_actions(actions))
    name = "piecewise_out" if out_of_range else "piecewise_in"
    segs, rng_s = ((6, 8), (0.25, 4.0)) if out_of_range else ((2, 5), (0.5, 2.5))
    spec = tw.sample_warp_spec(T, _rng(seed, name), n_segments=segs, speed_range=rng_s,
                               pause_prob=0.0, offset_max=0)
    return warp_prompt(actions, spec, name, chunk, seed=int(seed), n_segments_range=list(segs),
                       speed_range=list(rng_s))


def pauses(actions, seed: int, *, long: bool = False, n_pauses: int = 2, event_steps=None,
           control_hz: int = CONTROL_HZ, chunk: int = CHUNK) -> ChunkedPrompt:
    """Short: n x 1.5 s; long: n x U(5, 8) s. Inserted at random transit steps (>1 s from oracle events
    when events are supplied). A pause repeats the frame with zero motion and the held gripper."""
    T = len(_check_actions(actions))
    name = "pause_long" if long else "pause_short"
    rng = _rng(seed, name)
    where = _transit_pause_positions(T, n_pauses, rng, event_steps, margin=control_hz)
    if long:
        lengths = [int(round(rng.uniform(5.0, 8.0) * control_hz)) for _ in where]
    else:
        lengths = [int(round(1.5 * control_hz)) for _ in where]
    spec = tw.WarpSpec(boundaries=[0, T], speeds=[1.0], pauses=list(zip(where, lengths)), offset=0)
    return warp_prompt(actions, spec, name, chunk, seed=int(seed), events_used=event_steps is not None)


# ----------------------------------------------------------------------------
# v8 Protocol R: retry surgery and the mixed "UMI-like" prompt
# ----------------------------------------------------------------------------


def _inverse_delta(action: np.ndarray) -> np.ndarray:
    """Inverse of one delta action [dpos, rot6d, gripper]: -dpos, R^T, gripper held."""
    out = np.array(action, dtype=np.float64, copy=True)
    out[:3] = -out[:3]
    out[3:9] = tw.matrix_to_rot6d(tw.rot6d_to_matrix(out[3:9]).T)
    return out


def _close_events(g: np.ndarray) -> List[int]:
    """Steps where the gripper command switches open (< 0) -> closed (>= 0)."""
    return [t for t in range(1, len(g)) if g[t - 1] < 0 <= g[t]]


def retry_sequence(actions, *, which: str = "first", retry_seconds: float = 1.5, n_retries: int = 1,
                   control_hz: int = CONTROL_HZ) -> Tuple[np.ndarray, np.ndarray, List[List[int]]]:
    """Image-consistent retry: before a grasp at step e the demonstrator approaches, backs off along the same path
    (real frames e..s shown in reverse with inverted delta actions, gripper open) and approaches again (s..e).
    The retreat never crosses the previous gripper opening, so no carried object moves. Returns the full-rate
    (actions (T', 10), source frames (T',), [[s, e], ...])."""
    a = _check_actions(actions).astype(np.float64)
    T = len(a)
    g = a[:, 9]
    closes = _close_events(g)
    if not closes:
        raise TransformNotApplicable("retry needs a gripper closing in the prompt")
    targets = closes[:1] if which == "first" else closes
    L = max(1, int(round(float(retry_seconds) * control_hz)))
    acts: List[np.ndarray] = []
    frames: List[int] = []
    spans: List[List[int]] = []
    prev = 0
    for e in targets:
        opens = [t for t in range(prev + 1, e) if g[t - 1] >= 0 > g[t]]
        floor = max(prev, opens[-1] if opens else prev)
        s = max(floor, e - L)
        for t in range(prev, e):
            acts.append(a[t])
            frames.append(t)
        if e - s >= 2:
            for _ in range(max(1, int(n_retries))):
                for t in range(e - 1, s - 1, -1):          # back off: frame t+1 -> t
                    acts.append(_inverse_delta(a[t]))
                    frames.append(t + 1)
                for t in range(s, e):                      # approach again
                    acts.append(a[t])
                    frames.append(t)
            spans.append([int(s), int(e)])
        prev = e
    for t in range(prev, T):
        acts.append(a[t])
        frames.append(t)
    if not spans:
        raise TransformNotApplicable("retry: no approach segment of >= 2 steps before a grasp")
    return np.asarray(acts), np.asarray(frames, np.int64), spans


def retry(actions, seed: int, *, which: str = "first", retry_seconds: float = 1.5, n_retries: int = 1,
          chunk: int = CHUNK) -> ChunkedPrompt:
    """R3: approach -> retreat -> approach before the first (or every) grasp; no persistent effect is added."""
    T = len(_check_actions(actions))
    acts, frames, spans = retry_sequence(actions, which=which, retry_seconds=retry_seconds, n_retries=n_retries)
    name = "retry" if which == "first" else "retry_all"
    return _from_warp(acts.astype(np.float32), frames, chunk,
                      dict(name=name, n_frames=T, n_warped_steps=int(len(acts)), chunk=chunk, seed=int(seed),
                           retry_spans=spans, retry_seconds=float(retry_seconds), n_retries=int(n_retries)))


def mixed(actions, seed: int, *, event_steps=None, chunk: int = CHUNK) -> ChunkedPrompt:
    """R5 'UMI-like': retry before the first grasp, then two short pauses and an in-range piecewise tempo
    (LogUniform(0.5, 2.5), 2-5 segments) applied on top; frames are composed through both maps."""
    T = len(_check_actions(actions))
    a1, f1, spans = retry_sequence(actions, which="first")
    rng = _rng(seed, "mixed")
    T1 = len(a1)
    where = _transit_pause_positions(T1, 2, rng, None, margin=CONTROL_HZ)
    spec = tw.sample_warp_spec(T1, rng, n_segments=(2, 5), speed_range=(0.5, 2.5), pause_prob=0.0, offset_max=0)
    spec = tw.WarpSpec(boundaries=spec.boundaries, speeds=spec.speeds,
                       pauses=[(int(t), int(round(1.5 * CONTROL_HZ))) for t in where], offset=0)
    warped, idx = tw.warp_actions(a1, spec)
    frames = f1[np.asarray(idx, np.int64)]
    info = dict(name="mixed", n_frames=T, n_warped_steps=int(len(warped)), chunk=chunk, seed=int(seed),
                retry_spans=spans, warp=_spec_meta(spec))
    return _from_warp(warped, frames, chunk, info)


# ----------------------------------------------------------------------------
# deletion: transit vs event (equal counts)
# ----------------------------------------------------------------------------


def delete_transit_or_event(actions, event_steps: Sequence[int], *, which: str, seed: int,
                            fraction: float = 0.3, tol: int = 1, chunk: int = CHUNK) -> ChunkedPrompt:
    """Delete k chunks from the transit set or the event set; k is identical for both variants:
    k = min(round(fraction * n), |event chunks|, |transit chunks|). Event chunks = chunks within +-tol
    of an oracle event. Chunks are removed and the remainder re-indexed (shorter prompt)."""
    if which not in ("transit", "event"):
        raise ValueError("which must be transit or event")
    base = chunk_identity(actions, chunk)
    n = base.n_chunks
    ev = event_chunk_mask(event_steps, n, chunk, tol)
    k = min(int(np.floor(fraction * n + 0.5)), int(ev.sum()), int((~ev).sum()))
    if k < 1:
        raise TransformNotApplicable(f"cannot delete equal transit/event counts (n={n}, events={int(ev.sum())})")
    pool = np.flatnonzero(ev if which == "event" else ~ev)
    # the rng name is shared by both variants so the draw depends only on the pool
    deleted = np.sort(_rng(seed, "delete_chunks").choice(pool, size=k, replace=False))
    kept = tw.delete_chunks(n, deleted)
    return select_chunks(base, kept, dict(name=f"delete_{which}", seed=int(seed), fraction=float(fraction),
                                          tol=int(tol), n_original_chunks=n, n_deleted=int(k),
                                          deleted_chunks=deleted.tolist(), kept_chunks=kept.tolist(),
                                          event_chunks=np.flatnonzero(ev).tolist()))


# ----------------------------------------------------------------------------
# keep-mask pruning
# ----------------------------------------------------------------------------


def keep_count(n: int, fraction: float) -> int:
    """Number of kept chunks for a keep fraction: round-half-up(fraction * n), clipped to [1, n]."""
    if not 0 < fraction <= 1:
        raise ValueError("keep fraction must be in (0, 1]")
    return int(min(n, max(1, np.floor(fraction * n + 0.5))))


def keep_mask(n: int, fraction: float, method: str, *, seed: int = 0, event_chunks: Optional[Sequence[int]] = None,
              scores: Optional[np.ndarray] = None, chunk_actions: Optional[np.ndarray] = None) -> Tuple[np.ndarray, dict]:
    """Keep mask (n,) bool with exactly keep_count(n, fraction) True entries.

    uniform: evenly spaced indices round(linspace(0, n-1, k)).
    random: k indices without replacement.
    gripper_event: rank chunks by chunk distance to the nearest event chunk, ties broken by a seeded
        random permutation (events themselves first, then +-1 neighbours, ...).
    bpp_attention: top-k of the supplied per-chunk attention scores (stable ties by index).
    arclength / changepoint: ksp.heuristics.heuristic_keep on the RAW identity-chunked actions
        ``chunk_actions`` (n, chunk, 10) (zero-padded last chunk included, exactly what the KSP encoder's
        fixed_keep_method sees for the valid chunks); first and last chunk kept when k >= 2.
    """
    k = keep_count(n, fraction)
    info = dict(method=method, fraction=float(fraction), n=int(n), k=int(k))
    rng = _rng(seed, "keep_" + method)
    if method == "uniform":
        idx = np.unique(np.round(np.linspace(0, n - 1, k)).astype(np.int64))
        if len(idx) < k:  # only possible for k > n which keep_count excludes; keep for safety
            rest = np.setdiff1d(np.arange(n), idx)[: k - len(idx)]
            idx = np.sort(np.concatenate([idx, rest]))
    elif method == "random":
        idx = np.sort(rng.choice(n, size=k, replace=False))
    elif method == "gripper_event":
        ev = np.asarray([] if event_chunks is None else list(event_chunks), dtype=np.int64)
        tiebreak = rng.permutation(n)
        if ev.size == 0:
            info["fallback"] = "no_events_random"
            dist = np.zeros(n)
        else:
            dist = np.min(np.abs(np.arange(n)[:, None] - ev[None, :]), axis=1).astype(float)
        order = np.lexsort((tiebreak, dist))
        idx = np.sort(order[:k])
    elif method == "bpp_attention":
        if scores is None:
            raise TransformNotApplicable("bpp_attention keep needs per-chunk attention scores")
        s = np.asarray(scores, dtype=np.float64)
        if s.shape != (n,):
            raise TransformNotApplicable(f"attention scores length {s.shape} != n_chunks {n}")
        if not np.isfinite(s).all():
            raise TransformNotApplicable("non-finite attention scores")
        idx = np.sort(np.argsort(-s, kind="stable")[:k])
    elif method in HEURISTIC_KEEP_METHODS:
        if chunk_actions is None:
            raise TransformNotApplicable(f"{method} keep needs the raw chunked prompt actions")
        ca = np.asarray(chunk_actions)
        if ca.ndim != 3 or ca.shape[0] != n:
            raise TransformNotApplicable(f"chunk actions shape {ca.shape} does not match n_chunks {n}")
        idx = np.asarray(hk.heuristic_keep(method, ca, k), dtype=np.int64)
    else:
        raise ValueError(f"unknown keep method {method}")
    mask = np.zeros(n, dtype=bool)
    mask[idx] = True
    assert mask.sum() == k
    info["kept_chunks"] = idx.tolist()
    return mask, info


def apply_keep(actions, *, method: str, fraction: float, seed: int, application: str = "delete",
               event_steps: Optional[Sequence[int]] = None, scores: Optional[np.ndarray] = None,
               chunk: int = CHUNK) -> ChunkedPrompt:
    """Keep-mask pruning of an identity-chunked prompt.

    application='delete': non-kept chunks removed (BPP sees a shorter, re-indexed prompt).
    application='override': all chunks returned, ``keep_mask`` set (KSP set_keep_override; KSP's
        ordinal PE then counts kept keys)."""
    base = chunk_identity(actions, chunk)
    n = base.n_chunks
    ev = None if event_steps is None else event_chunks_from_steps(event_steps, n, chunk)
    mask, info = keep_mask(n, fraction, method, seed=seed, event_chunks=ev, scores=scores, chunk_actions=base.actions)
    meta = dict(name="keep", seed=int(seed), application=application, n_original_chunks=n, **info)
    if application == "delete":
        return select_chunks(base, np.flatnonzero(mask), meta)
    if application == "override":
        base.meta = {**base.meta, **meta}
        base.keep_mask = mask
        base.validate(chunk)
        return base
    raise ValueError("application must be delete or override")


# ----------------------------------------------------------------------------
# prompt surgery
# ----------------------------------------------------------------------------


def segment_structure(key_mask: np.ndarray) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Split chunk indices into key groups (maximal runs of True) and transit segments.

    Returns (key_groups[G], transit_segments[G+1]); transit_segments[j] precedes key_groups[j],
    transit_segments[G] follows the last group. Segments may be empty."""
    m = np.asarray(key_mask, dtype=bool)
    groups: List[np.ndarray] = []
    transits: List[np.ndarray] = []
    current: List[int] = []
    i, n = 0, len(m)
    while i < n:
        if m[i]:
            transits.append(np.asarray(current, np.int64))
            current = []
            j = i
            while j < n and m[j]:
                j += 1
            groups.append(np.arange(i, j, dtype=np.int64))
            i = j
        else:
            current.append(i)
            i += 1
    transits.append(np.asarray(current, np.int64))
    return groups, transits


def key_mask_from_events(event_steps: Sequence[int], n_chunks: int, chunk: int = CHUNK, tol: int = 1) -> np.ndarray:
    return event_chunk_mask(event_steps, n_chunks, chunk, tol)


def prompt_surgery(actions_a, actions_b, *, mode: str, key_mask_a: np.ndarray, key_mask_b: np.ndarray,
                   chunk: int = CHUNK) -> ChunkedPrompt:
    """Two same-task demos A (primary, source 0) and B (source 1), both identity-chunked.

    mode='swap_transit': A's key groups kept, every transit segment j replaced by B's segment j.
    mode='swap_keys':    A's transit segments kept, every key group j replaced by B's group j.
    Requires equal numbers of key groups (>= 1); otherwise TransformNotApplicable."""
    if mode not in ("swap_transit", "swap_keys"):
        raise ValueError("mode must be swap_transit or swap_keys")
    a, b = chunk_identity(actions_a, chunk), chunk_identity(actions_b, chunk)
    ka, kb = np.asarray(key_mask_a, bool), np.asarray(key_mask_b, bool)
    if ka.shape != (a.n_chunks,) or kb.shape != (b.n_chunks,):
        raise ValueError("key masks must match the identity chunk counts")
    ga, ta = segment_structure(ka)
    gb, tb = segment_structure(kb)
    if len(ga) != len(gb) or len(ga) == 0:
        raise TransformNotApplicable(f"key group counts differ or are zero (A={len(ga)}, B={len(gb)})")
    pieces: List[Tuple[int, np.ndarray, str]] = []
    for j in range(len(ga) + 1):
        tr = (1, tb[j]) if mode == "swap_transit" else (0, ta[j])
        pieces.append((tr[0], tr[1], "transit"))
        if j < len(ga):
            key = (0, ga[j]) if mode == "swap_transit" else (1, gb[j])
            pieces.append((key[0], key[1], "key"))
    srcs, idxs, roles = [], [], []
    for src, idx, role in pieces:
        srcs.extend([src] * len(idx))
        idxs.extend(idx.tolist())
        roles.extend([role] * len(idx))
    if not idxs:
        raise TransformNotApplicable("surgery produced an empty prompt")
    srcs_a = np.asarray(srcs, np.int64)
    idx_a = np.asarray(idxs, np.int64)
    acts = np.stack([(a if s == 0 else b).actions[i] for s, i in zip(srcs_a, idx_a)])
    frames = np.where(srcs_a == 0, a.frames[np.clip(idx_a, 0, a.n_chunks - 1)], b.frames[np.clip(idx_a, 0, b.n_chunks - 1)])
    step_frames = np.stack([(a if s == 0 else b).step_frames[i] for s, i in zip(srcs_a, idx_a)])
    cp = ChunkedPrompt(actions=acts.astype(np.float32), frames=frames.astype(np.int64), sources=srcs_a,
                       source_chunks=idx_a, meta=dict(name=mode, chunk=chunk, n_chunks_a=a.n_chunks,
                                                      n_chunks_b=b.n_chunks, n_key_groups=len(ga),
                                                      roles=roles, n_from_b=int((srcs_a == 1).sum())),
                       step_frames=step_frames.astype(np.int64))
    cp.validate(chunk)
    return cp


# ----------------------------------------------------------------------------
# overlength handling (prompts longer than the policy's position table)
# ----------------------------------------------------------------------------


def resample_chunks(cp: ChunkedPrompt, max_chunks: int) -> ChunkedPrompt:
    """Fair tempo baseline: uniformly subsample an overlength prompt to exactly ``max_chunks`` chunks,
    indices round(linspace(0, n-1, max_chunks)) (first and last chunk kept; distinct because n > max_chunks).
    A prompt with n <= max_chunks is returned unchanged. Records ``resampled``, the pre-resampling chunk
    count (``n_chunks_before_resample``, and ``n_original_chunks`` unless an earlier transform already set it)
    and the kept output-chunk indices (``resample_kept_chunks``)."""
    max_chunks = int(max_chunks)
    if max_chunks < 1:
        raise ValueError("max_chunks must be >= 1")
    n = cp.n_chunks
    if n <= max_chunks:
        return cp
    idx = np.round(np.linspace(0, n - 1, max_chunks)).astype(np.int64)
    if len(np.unique(idx)) != max_chunks:  # cannot happen for n > max_chunks; guard anyway
        raise AssertionError("resampling produced duplicate chunks")
    meta = dict(resampled=True, n_chunks_before_resample=int(n), resample_kept_chunks=idx.tolist(),
                resample_max_chunks=max_chunks)
    out = select_chunks(cp, idx, meta)
    out.meta.setdefault("n_original_chunks", int(n))
    if out.keep_mask is not None and not out.keep_mask.any():
        raise TransformNotApplicable("resampling removed every chunk of the keep mask")
    out.meta["n_chunks"] = out.n_chunks
    out.validate(out.actions.shape[1])
    return out


def handle_overlength(cp: ChunkedPrompt, max_chunks: int, mode: str) -> Tuple[Optional[ChunkedPrompt], Optional[str]]:
    """Apply the --overlength policy. Returns (prompt, None) when usable, (None, reason) when the trial is
    not applicable (mode 'skip'); raises ValueError for mode 'error'.
    truncate: first max_chunks chunks; resample: :func:`resample_chunks` (fair tempo baseline)."""
    if mode not in OVERLENGTH_MODES:
        raise ValueError(f"unknown overlength mode {mode}")
    n = cp.n_chunks
    if n <= max_chunks:
        return cp, None
    if mode == "error":
        raise ValueError(f"prompt has {n} chunks > {max_chunks}")
    if mode == "skip":
        return None, f"overlength {n} > {max_chunks}"
    if mode == "truncate":
        out = select_chunks(cp, np.arange(max_chunks), dict(truncated_from=n))
        out.meta["n_chunks"] = out.n_chunks
        return out, None
    return resample_chunks(cp, max_chunks), None


# ----------------------------------------------------------------------------
# dispatcher
# ----------------------------------------------------------------------------


def apply_transform(name: str, actions: np.ndarray, *, seed: int, params: Optional[Mapping] = None,
                    event_steps: Optional[Sequence[int]] = None, other_actions: Optional[np.ndarray] = None,
                    other_event_steps: Optional[Sequence[int]] = None, key_mask: Optional[np.ndarray] = None,
                    other_key_mask: Optional[np.ndarray] = None, keep_scores: Optional[np.ndarray] = None,
                    chunk: int = CHUNK) -> ChunkedPrompt:
    """Single entry point used by tools/ksp/eval_run.py. ``params`` (all optional):
        delete_*: fraction (0.3), tol (1)
        keep: method (KEEP_METHODS), fraction, application ('delete'|'override')
        pause_*: n_pauses (2)
        swap_*: tol (1) when key masks are derived from events
    """
    p = dict(params or {})
    if name == "identity":
        cp = chunk_identity(actions, chunk)
    elif name.startswith("speed_"):
        cp = global_speed(actions, float(name.split("_", 1)[1]), chunk)
    elif name in ("piecewise_in", "piecewise_out"):
        cp = piecewise_speeds(actions, seed, out_of_range=name.endswith("out"), chunk=chunk)
    elif name in ("pause_short", "pause_long"):
        cp = pauses(actions, seed, long=name.endswith("long"), n_pauses=int(p.get("n_pauses", 2)),
                    event_steps=event_steps, chunk=chunk)
    elif name in ("delete_transit", "delete_event"):
        if event_steps is None:
            raise TransformNotApplicable(f"{name} needs oracle event steps")
        cp = delete_transit_or_event(actions, event_steps, which=name.split("_")[1], seed=seed,
                                     fraction=float(p.get("fraction", 0.3)), tol=int(p.get("tol", 1)), chunk=chunk)
    elif name == "keep":
        method = p.get("method")
        if method == "gripper_event" and event_steps is None:
            raise TransformNotApplicable("gripper_event keep needs oracle gripper event steps")
        cp = apply_keep(actions, method=method, fraction=float(p.get("fraction")), seed=seed,
                        application=p.get("application", "delete"), event_steps=event_steps,
                        scores=keep_scores, chunk=chunk)
    elif name in ("retry", "retry_all"):
        cp = retry(actions, seed, which="first" if name == "retry" else "all",
                   retry_seconds=float(p.get("retry_seconds", 1.5)), n_retries=int(p.get("n_retries", 1)), chunk=chunk)
    elif name == "mixed":
        cp = mixed(actions, seed, event_steps=event_steps, chunk=chunk)
    elif name in ("swap_transit", "swap_keys"):
        if other_actions is None:
            raise TransformNotApplicable(f"{name} needs a second same-task demo")
        tol = int(p.get("tol", 1))
        na, nb = chunk_identity(actions, chunk).n_chunks, chunk_identity(other_actions, chunk).n_chunks
        if key_mask is None:
            if event_steps is None:
                raise TransformNotApplicable(f"{name} needs key masks or oracle events")
            key_mask = key_mask_from_events(event_steps, na, chunk, tol)
        if other_key_mask is None:
            if other_event_steps is None:
                raise TransformNotApplicable(f"{name} needs key masks or oracle events for demo B")
            other_key_mask = key_mask_from_events(other_event_steps, nb, chunk, tol)
        cp = prompt_surgery(actions, other_actions, mode=name, key_mask_a=key_mask, key_mask_b=other_key_mask,
                            chunk=chunk)
    else:
        raise ValueError(f"unknown transform {name}; known: {TRANSFORM_NAMES}")
    cp.meta.setdefault("name", name)
    cp.meta["transform"] = name
    cp.meta["seed"] = int(seed)
    cp.meta["params"] = {k: (v if isinstance(v, (int, float, str, bool)) or v is None else str(v)) for k, v in p.items()}
    cp.meta["n_chunks"] = cp.n_chunks
    cp.validate(chunk)
    return cp


# ----------------------------------------------------------------------------
# materialization and label mapping
# ----------------------------------------------------------------------------


FrameAccessor = Callable[[np.ndarray], Dict[str, np.ndarray]]


def array_accessor(obs: Mapping[str, np.ndarray]) -> FrameAccessor:
    """Frame accessor over full-rate per-step obs arrays {key: (T, ...)}."""
    def get(frames: np.ndarray) -> Dict[str, np.ndarray]:
        return {k: np.asarray(v)[np.asarray(frames, np.int64)] for k, v in obs.items()}
    return get


def materialize(cp: ChunkedPrompt, accessors: Sequence[FrameAccessor]) -> Dict[str, np.ndarray]:
    """Gather chunk-start observations {key: (n, ...)} from per-source accessors, preserving order."""
    out: Dict[str, np.ndarray] = {}
    order_parts: Dict[int, np.ndarray] = {}
    for src in np.unique(cp.sources):
        pos = np.flatnonzero(cp.sources == src)
        order_parts[int(src)] = pos
        data = accessors[int(src)](cp.frames[pos])
        for key, value in data.items():
            value = np.asarray(value)
            if key not in out:
                out[key] = np.empty((cp.n_chunks,) + value.shape[1:], dtype=value.dtype)
            out[key][pos] = value
    return out


def output_event_mask(cp: ChunkedPrompt, source_event_masks: Sequence[np.ndarray]) -> np.ndarray:
    """Event label of each output chunk = label of the identity chunk its observation frame comes from."""
    out = np.zeros(cp.n_chunks, dtype=bool)
    for j, (src, c) in enumerate(zip(cp.sources, cp.source_chunks)):
        m = source_event_masks[int(src)]
        out[j] = bool(m[min(int(c), len(m) - 1)]) if len(m) else False
    return out


def transform_record(cp: ChunkedPrompt) -> dict:
    """JSON-serializable transform record for per-trial logs."""
    rec = dict(cp.meta)
    rec.update(frames=cp.frames.tolist(), sources=cp.sources.tolist(), source_chunks=cp.source_chunks.tolist(),
               n_chunks=cp.n_chunks)
    if cp.keep_mask is not None:
        rec["keep_mask"] = cp.keep_mask.astype(int).tolist()
    return rec
