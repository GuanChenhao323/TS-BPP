"""Training-time prompt tempo augmentation (v9 spec §5.2), pure numpy. Only the prompt D is changed (never the target
trajectory, never the partner D'). Reuses ksp.eval.prompt_transforms (retry surgery, chunking) and ksp.data.timewarp.

kinds (one per augmented prompt, p_aug = 0.5 overall):
    pause  - 1-4 inserted pause chunks (20 steps each, zero motion, held gripper, repeated frame) at a random step
             (E0 pause implementation = a WarpSpec pause); eval pause_long uses 2 x U(5, 8) s (longer).
    speed  - ksp.data.timewarp.sample_warp_spec, speeds LogUniform(0.6, 1.8) (eval speed_0.5 lies strictly outside; Fable decision 2026-10-15), 2-5 segments, no pauses / offset.
    retry  - E0 retry surgery (approach -> back off -> approach before the first grasp) with retry_seconds
             U(0.5, 1.25) (eval: 1.5 s).                                                    # FABLE-REVIEW
    mixed  - retry (train params) + speed warp + one pause (train params) composed.
Returns a ksp.eval.prompt_transforms.ChunkedPrompt (chunked + zero-padded exactly like BPP's chunker, with the
source frame of every step), or raises TransformNotApplicable (caller falls back to the identity prompt).
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from ksp.data import timewarp as tw
from ksp.eval import prompt_transforms as pt

KINDS = ('pause', 'speed', 'retry', 'mixed')

DEFAULT_AUG = dict(
    p_aug=0.5,
    kinds=KINDS, weights=(1.0, 1.0, 1.0, 1.0),
    pause_chunks=(1, 4), chunk=20,
    speed_range=(0.6, 1.8), n_segments=(2, 5),
    retry_seconds=(0.5, 1.25),
    max_steps=1000,                  # BPP max_sequence_length (50 chunks): needed for prompt_pe='absolute' (M0_tempo)
    max_attempts=8,
)


def _pause_spec(T: int, rng: np.random.Generator, cfg: dict) -> tw.WarpSpec:
    lo, hi = cfg['pause_chunks']
    n = int(rng.integers(int(lo), int(hi) + 1)) * int(cfg['chunk'])
    t = int(rng.integers(1, max(2, T)))
    return tw.WarpSpec(boundaries=[0, T], speeds=[1.0], pauses=[(t, n)], offset=0)


def _speed_spec(T: int, rng: np.random.Generator, cfg: dict) -> tw.WarpSpec:
    return tw.sample_warp_spec(T, rng, n_segments=tuple(cfg['n_segments']), speed_range=tuple(cfg['speed_range']),
                               pause_prob=0.0, offset_max=0)


def _retry(actions: np.ndarray, rng: np.random.Generator, cfg: dict):
    secs = float(rng.uniform(*cfg['retry_seconds']))
    return pt.retry_sequence(actions, which='first', retry_seconds=secs), secs


def augment(actions: np.ndarray, kind: str, rng: np.random.Generator, cfg: Optional[dict] = None) -> pt.ChunkedPrompt:
    c = dict(DEFAULT_AUG)
    c.update(cfg or {})
    a = np.asarray(actions, np.float64)
    T = len(a)
    chunk = int(c['chunk'])
    if kind == 'pause':
        spec = _pause_spec(T, rng, c)
        return pt.warp_prompt(a, spec, 'train_pause', chunk)
    if kind == 'speed':
        return pt.warp_prompt(a, _speed_spec(T, rng, c), 'train_speed', chunk)
    if kind == 'retry':
        (acts, frames, spans), secs = _retry(a, rng, c)
        return pt._from_warp(acts.astype(np.float32), frames, chunk,
                             dict(name='train_retry', retry_spans=spans, retry_seconds=secs))
    if kind == 'mixed':
        (a1, f1, spans), secs = _retry(a, rng, c)
        T1 = len(a1)
        sp = _speed_spec(T1, rng, c)
        pa = _pause_spec(T1, rng, c)
        spec = tw.WarpSpec(boundaries=sp.boundaries, speeds=sp.speeds, pauses=pa.pauses, offset=0)
        warped, idx = tw.warp_actions(a1, spec)
        frames = f1[np.asarray(idx, np.int64)]
        return pt._from_warp(warped, frames, chunk, dict(name='train_mixed', retry_spans=spans, retry_seconds=secs))
    raise ValueError(f'unknown augmentation {kind}')


def sample(actions: np.ndarray, rng: np.random.Generator, cfg: Optional[dict] = None):
    """-> (ChunkedPrompt or None (= identity / native prompt), record dict). Tries up to max_attempts draws whose
    length fits max_steps; a non-applicable kind (e.g. retry without a grasp) falls back to identity."""
    c = dict(DEFAULT_AUG)
    c.update(cfg or {})
    if float(c['p_aug']) <= 0 or rng.random() >= float(c['p_aug']):
        return None, dict(kind='none')
    w = np.asarray(c['weights'], np.float64)
    kind = str(np.asarray(c['kinds'])[rng.choice(len(w), p=w / w.sum())])
    for attempt in range(1, int(c['max_attempts']) + 1):
        try:
            cp = augment(actions, kind, rng, c)
        except pt.TransformNotApplicable as exc:
            return None, dict(kind='none', requested=kind, reason=str(exc))
        if c['max_steps'] is None or cp.n_chunks * int(c['chunk']) <= int(c['max_steps']):
            return cp, dict(kind=kind, attempts=attempt, n_chunks=cp.n_chunks)
    return None, dict(kind='none', requested=kind, reason='over max_steps')


def inserted_step_mask(cp: pt.ChunkedPrompt, eps: float = 1e-9) -> np.ndarray:
    """(n, chunk) bool: step slots that are INSERTED redundancy, i.e. a pause step (zero motion and the same source
    frame as the previous step) or a retry revisit (source frame below the running maximum). Slow-motion steps
    (repeated frame WITH motion) and the demo's own dwells (advancing frames) are not inserted. Padding = False."""
    sf = np.asarray(cp.step_frames, np.int64)
    acts = np.asarray(cp.actions, np.float64)
    n, ch = sf.shape
    flat_f = sf.reshape(-1)
    flat_a = acts.reshape(-1, acts.shape[-1])
    eye6 = np.array([1, 0, 0, 0, 1, 0], np.float64)
    still = (np.abs(flat_a[:, :3]).sum(1) < eps) & (np.abs(flat_a[:, 3:9] - eye6).sum(1) < 1e-6)
    out = np.zeros(n * ch, bool)
    run_max = -1
    prev = None
    for j, f in enumerate(flat_f):
        if f < 0:
            continue
        if prev is not None and ((f == prev and still[j]) or f < run_max):
            out[j] = True
        run_max = max(run_max, f)
        prev = f
    return out.reshape(n, ch)


def pause_step_mask(cp: pt.ChunkedPrompt, eps: float = 1e-9) -> np.ndarray:
    """(n, chunk) bool: inserted PAUSE steps only (zero motion, held gripper, the same source frame as the previous
    step). Retry revisits are excluded (the world need not be still there)."""
    sf = np.asarray(cp.step_frames, np.int64)
    acts = np.asarray(cp.actions, np.float64)
    n, ch = sf.shape
    flat_f, flat_a = sf.reshape(-1), acts.reshape(-1, acts.shape[-1])
    eye6 = np.array([1, 0, 0, 0, 1, 0], np.float64)
    still = (np.abs(flat_a[:, :3]).sum(1) < eps) & (np.abs(flat_a[:, 3:9] - eye6).sum(1) < 1e-6)
    out = np.zeros(n * ch, bool)
    prev = None
    for j, f in enumerate(flat_f):
        if f < 0:
            continue
        out[j] = prev is not None and f == prev and still[j]
        prev = f
    return out.reshape(n, ch)


def static_chunk_indices(cp: pt.ChunkedPrompt, frac: float = 0.5) -> np.ndarray:
    """Chunks known to be STILL because the pause augmentation inserted them (> frac of their real steps are pause
    steps): the free labels of L_static (spec §15.3.5)."""
    ins = pause_step_mask(cp)
    real = np.asarray(cp.step_frames) >= 0
    return np.flatnonzero(ins.sum(1) / np.maximum(real.sum(1), 1) > frac).astype(np.int64)


def inserted_chunk_mask(cp: pt.ChunkedPrompt, frac: float = 0.5) -> np.ndarray:
    """(n,) bool: chunks whose real step slots are more than `frac` inserted redundancy."""
    ins = inserted_step_mask(cp)
    real = np.asarray(cp.step_frames) >= 0
    cnt = np.maximum(real.sum(1), 1)
    return (ins.sum(1) / cnt) > frac


def chunk_source_chunks(cp: pt.ChunkedPrompt, chunk: int = 20) -> np.ndarray:
    """Original (un-augmented) chunk index of every augmented chunk's shown frame (for boundary Jaccard)."""
    return (np.asarray(cp.frames, np.int64) // int(chunk)).astype(np.int64)


__all__ = ['KINDS', 'DEFAULT_AUG', 'augment', 'sample', 'inserted_step_mask', 'inserted_chunk_mask',
           'pause_step_mask', 'static_chunk_indices', 'chunk_source_chunks']
