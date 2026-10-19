"""KSP v11 key-frame bookkeeping without torch (spec §1.2, §2.1, §2.4, §2.6, §3.2; brief §2).

Candidates C (one list per prompt, deterministic given the rng):
    grasp / release   gripper close / open onset steps of the SOURCE demo (ksp.eval.oracle_events, hysteresis delta,
                      onset back-tracking); the native 20 Hz frame of the source demo is read (is_native).
    transit_start / transit_end   per maximal Stage 0 transit run s..e of the (augmented) prompt: chunk s and chunk
                      e + 1 (e at the very end); the prompt's own 1 Hz frame of that chunk.
    first / last      chunk 0 / chunk n - 1 (1 Hz frames).
    random            kf_random chunks drawn uniformly from the chunks no other candidate uses (1 Hz frames); the rng
                      is the dataset rng at training and sha256(prompt uid) at evaluation (seed bytes in the
                      ksp11_kf block, rng_from_seed).
    Dedup by FRAME identity (native step or 1 Hz chunk frame), priority grasp/release > transit > first/last > random:
    a native event frame and the 1 Hz frame of the same chunk are different frames and both stay.
Candidate record: dict(kind, step (source-demo step of a native frame, else None), chunk (prompt chunk), p (world
coordinate k + rho of that chunk; a transit end takes the next plateau's integer), transit (run index or None),
is_native, event (index into the event list or None)).
Footprints F (C, P): transit candidates = sum over the transit of the per-patch world change |Ep_{i+1} - Ep_i|
(floored at 0.1 x max, normalised to sum 1); every other candidate uniform 1 / P.
Budget: every frame of a prompt is pooled 14 x 14 -> 7 x 7 when the total key-frame token count (agentview + wrist)
exceeds patch_budget (all-or-nothing per prompt).
Also: the numpy twins of the 2-D sinusoidal PE, the patch centres, the explicit-slot selection rule, and the fixed-size
ksp11_kf event block shared by the training dataset and the evaluation accessor.
"""

from __future__ import annotations

import hashlib
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ksp.eval import oracle_events as OE

KINDS = ('grasp', 'release', 'transit_start', 'transit_end', 'first', 'last', 'random', 'query')
KIND_INDEX = {k: i for i, k in enumerate(KINDS)}
EXPLICIT_KINDS = ('grasp', 'release', 'transit_start', 'transit_end')     # one explicit slot each (+ random summary)
NATIVE_KINDS = ('grasp', 'release')
PRIORITY = dict(grasp=0, release=0, transit_start=1, transit_end=1, first=2, last=2, random=3)
EVENT_KIND = dict(close='grasp', open='release')
N_KF_MAX = 8                       # brief §6: gripper events per prompt in the ksp11_kf block (padded, valid mask)
GRID_FULL, GRID_POOL = 14, 7


def type_index(kind: str) -> int:
    return KIND_INDEX[kind]


# ------------------------------------------------------------------------------------------------ gripper events
def gripper_event_steps(width, delta: float = 0.01) -> List[Tuple[int, str]]:
    """Full-rate gripper opening width (T,) of the SOURCE demo -> [(onset step, 'grasp' | 'release')] (thin wrapper of
    ksp.eval.oracle_events.gripper_events_from_width: zig-zag hysteresis close_delta = open_delta = delta, onset
    back-tracking, no open event before the first close)."""
    evs = OE.gripper_events_from_width(np.asarray(width, np.float64).reshape(-1), close_delta=float(delta),
                                       open_delta=float(delta))
    return [(int(e['step']), EVENT_KIND[e['kind']]) for e in evs]


def gripper_width(qpos) -> np.ndarray:
    """gripper_states (T, 2) finger positions -> opening width (oracle_events.gripper_width)."""
    return OE.gripper_width(qpos)


# ------------------------------------------------------------------------------------------------ candidates
def transit_runs(phase) -> List[Tuple[int, int]]:
    """Maximal runs (s, e) (inclusive) of transit chunks (phase == 1), in time order."""
    ph = np.asarray(phase, np.int64).reshape(-1)
    out, i, n = [], 0, len(ph)
    while i < n:
        if ph[i] == 1:
            s = i
            while i < n and ph[i] == 1:
                i += 1
            out.append((s, i - 1))
        else:
            i += 1
    return out


def _identity(c: dict):
    return ('native', int(c['step'])) if c['is_native'] else ('chunk', int(c['chunk']))


def candidates(n_chunks: int, chunk_n: int, phase, kk, rho, grip_events_src_steps, src_chunk_map, rng, kf_random: int
               ) -> List[dict]:
    """Candidate list of one prompt (spec §2.1, brief §2). phase / kk / rho (n,) of the prompt's Stage 0 segmentation;
    grip_events_src_steps [(source step, 'grasp' | 'release')]; src_chunk_map (n,) source chunk of every prompt chunk
    (ksp9_src_chunk; None = identity); rng: numpy Generator for the random controls (None only with kf_random 0).
    An event whose source chunk is absent from the augmented prompt is skipped (brief §2).        # FABLE-REVIEW
    Random controls avoid every chunk another candidate uses (its 1 Hz frame and its native event frame, which lies
    within one second of it); fewer free chunks than kf_random -> as many as there are.          # FABLE-REVIEW
    Returned in time order: (chunk, priority, native step)."""
    n = int(n_chunks)
    ph = np.asarray(phase, np.int64).reshape(-1)
    k = np.asarray(kk, np.int64).reshape(-1)
    r = np.asarray(rho, np.float64).reshape(-1)
    if not (len(ph) == len(k) == len(r) == n) or n < 1:
        raise ValueError(f'phase / k / rho must have the prompt length {n}')
    p = k.astype(np.float64) + r
    src = np.arange(n, dtype=np.int64) if src_chunk_map is None else np.asarray(src_chunk_map, np.int64).reshape(-1)
    if len(src) != n:
        raise ValueError(f'src_chunk_map has {len(src)} entries for {n} chunks')
    cands: List[dict] = []
    for e, (s, kind) in enumerate(grip_events_src_steps or []):
        if kind not in NATIVE_KINDS:
            raise ValueError(f'gripper event kind {kind!r}')
        hit = np.flatnonzero(src == int(s) // int(chunk_n))
        if not len(hit):
            continue
        i = int(hit[0])
        cands.append(dict(kind=kind, step=int(s), chunk=i, p=float(p[i]), transit=None, is_native=True, event=e))
    for t, (s, e) in enumerate(transit_runs(ph)):
        cands.append(dict(kind='transit_start', step=None, chunk=int(s), p=float(k[s] + r[s]), transit=t,
                          is_native=False, event=None))
        end = e + 1 if e + 1 < n else e
        cands.append(dict(kind='transit_end', step=None, chunk=int(end), p=float(k[e] + 1), transit=t,
                          is_native=False, event=None))
    cands.append(dict(kind='first', step=None, chunk=0, p=float(p[0]), transit=None, is_native=False, event=None))
    cands.append(dict(kind='last', step=None, chunk=n - 1, p=float(p[n - 1]), transit=None, is_native=False,
                      event=None))
    best: Dict[tuple, dict] = {}
    for c in cands:                                    # dedup by frame identity, the higher priority (lower rank) wins
        key = _identity(c)
        if key not in best or PRIORITY[c['kind']] < PRIORITY[best[key]['kind']]:
            best[key] = c
    kept = list(best.values())
    m = int(kf_random)
    if m > 0:
        used = {int(c['chunk']) for c in kept}
        free = np.asarray([i for i in range(n) if i not in used], np.int64)
        if len(free):
            if rng is None:
                raise ValueError('random control candidates need an rng (dataset rng / sha256(prompt uid))')
            pick = np.sort(rng.choice(free, size=min(m, len(free)), replace=False))
            for i in pick:
                kept.append(dict(kind='random', step=None, chunk=int(i), p=float(p[int(i)]), transit=None,
                                 is_native=False, event=None))
    kept.sort(key=lambda c: (int(c['chunk']), PRIORITY[c['kind']], -1 if c['step'] is None else int(c['step'])))
    return kept


def kinds_array(cands: Sequence[dict]) -> np.ndarray:
    return np.asarray([type_index(c['kind']) for c in cands], np.int64)


def count_kinds(cands: Sequence[dict]) -> Dict[str, int]:
    out = {k: 0 for k in KINDS[:-1]}
    for c in cands:
        out[c['kind']] += 1
    return out


# ------------------------------------------------------------------------------------------------ footprints
def patch_change_norms(Wp) -> np.ndarray:
    """(n, P, c) patch features of the world branch -> (n - 1, P) |Ep_{i+1} - Ep_i| per patch (numpy)."""
    X = np.asarray(Wp, np.float64)
    if len(X) < 2:
        return np.zeros((0, X.shape[1]))
    return np.linalg.norm(X[1:] - X[:-1], axis=-1)


def footprints(Wp_change, cands: Sequence[dict], phase, floor_rel: float = 0.1, n_patches: int = 196) -> np.ndarray:
    """(C, P) float32 world-change footprints (spec §1.2): a transit candidate (start or end of run s..e) gets
    m_p = sum_{i = s-1..e} |Ep_{i+1} - Ep_i|_p (the changes whose both frames lie in [s - 1, e + 1], i.e. the last
    plateau frame before the transit to the first frame after it), floored at floor_rel x max_p m_p, normalised to sum
    1; every other candidate - and a transit without any change - uniform 1 / P. Wp_change (n - 1, P) or None (no world
    patches: all uniform).                                                                          # FABLE-REVIEW"""
    P = int(n_patches) if Wp_change is None else int(np.asarray(Wp_change).shape[1])
    C = len(cands)
    F = np.full((C, P), 1.0 / P)
    if Wp_change is None or C == 0:
        return F.astype(np.float32)
    D = np.asarray(Wp_change, np.float64)
    runs = transit_runs(phase)
    n1 = len(D)
    for j, c in enumerate(cands):
        if c['kind'] not in ('transit_start', 'transit_end') or n1 == 0:
            continue
        s, e = runs[int(c['transit'])]
        lo, hi = max(s - 1, 0), min(e, n1 - 1)
        if hi < lo:
            continue
        m = D[lo:hi + 1].sum(0)
        top = float(m.max())
        if not top > 0:
            continue
        m = np.maximum(m, float(floor_rel) * top)
        F[j] = m / m.sum()
    return F.astype(np.float32)


def pool_footprints(F, grid_full: int = GRID_FULL, grid_pool: int = GRID_POOL) -> np.ndarray:
    """(C, grid_full^2) -> (C, grid_pool^2) by summing the s x s blocks (s = grid_full / grid_pool): a sum-normalised
    footprint stays sum-normalised (uniform 1 / 196 -> uniform 1 / 49)."""
    F = np.asarray(F, np.float64)
    s = int(grid_full) // int(grid_pool)
    if s * int(grid_pool) != int(grid_full):
        raise ValueError('grid_pool must divide grid_full')
    C = F.shape[0]
    g = F.reshape(C, int(grid_pool), s, int(grid_pool), s).sum((2, 4))
    return g.reshape(C, -1).astype(np.float32)


# ------------------------------------------------------------------------------------------------ budget
def budget(n_tokens_per_frame_list, patch_budget: int, grid_full: int = GRID_FULL, grid_pool: int = GRID_POOL) -> bool:
    """Pool every key frame of the prompt to grid_pool x grid_pool iff the total full-resolution key-frame token count
    (agentview + wrist frames; a list of per-frame counts, or an int number of frames at grid_full^2) exceeds
    patch_budget (spec §2.6; all-or-nothing per prompt, so shapes are uniform within a prompt)."""
    if isinstance(n_tokens_per_frame_list, (int, np.integer)):
        total = int(n_tokens_per_frame_list) * int(grid_full) ** 2
    else:
        total = int(sum(int(x) for x in n_tokens_per_frame_list))
    return bool(total > int(patch_budget))


def tokens_after_budget(n_frames: int, pool: bool, grid_full: int = GRID_FULL, grid_pool: int = GRID_POOL) -> int:
    return int(n_frames) * (int(grid_pool) ** 2 if pool else int(grid_full) ** 2)


# ------------------------------------------------------------------------------------------------ geometry
def patch_centres(grid: int) -> np.ndarray:
    """(grid^2, 2) patch centres in [0, 1]^2, (x = column, y = row), row-major (= ksp9.events.patch_coords)."""
    r, c = np.meshgrid(np.arange(grid), np.arange(grid), indexing='ij')
    return np.stack([(c.reshape(-1) + 0.5) / grid, (r.reshape(-1) + 0.5) / grid], axis=1)


def sinusoidal_2d_np(grid: int, dim: int, ref_grid: int = GRID_FULL, temperature: float = 10000.0) -> np.ndarray:
    """(grid^2, dim) fixed 2-D sine-cosine embedding (MAE / ViT convention: half the channels encode y, half x;
    [sin, cos] of position x omega_k, omega_k = 1 / temperature^(k / (dim / 4))). The position is the patch centre in
    units of the REFERENCE grid (centre x ref_grid - 0.5): the pooled 7 x 7 grid gets the embedding of the physical
    centres of its 2 x 2 blocks, so pooled and full key frames share one coordinate frame.          # FABLE-REVIEW"""
    if dim % 4:
        raise ValueError('sinusoidal_2d needs dim divisible by 4')
    xy = patch_centres(int(grid)) * float(ref_grid) - 0.5                 # (G, 2): full grid -> 0..13
    q = dim // 4
    omega = 1.0 / float(temperature) ** (np.arange(q, dtype=np.float64) / q)

    def enc(v):
        a = v[:, None] * omega[None]
        return np.concatenate([np.sin(a), np.cos(a)], 1)
    return np.concatenate([enc(xy[:, 1]), enc(xy[:, 0])], 1).astype(np.float32)        # [y-half ; x-half]


def frac(p) -> np.ndarray:
    p = np.asarray(p, np.float64)
    return p - np.floor(p)


# ------------------------------------------------------------------------------------------------ explicit slots
def select_explicit_np(kinds, kappa, g, r, eps: float = 1e-8):
    """Numpy twin of matcher.select_explicit (spec §2.4): per row b, for each kind in EXPLICIT_KINDS the candidate with
    the largest kappa * g (absent kind -> zero slot, valid False), plus one `random` slot = the kappa-weighted mean of the
    random candidates' readouts. kinds (C,), kappa (B, C), g (C,), r (B, C, D) -> (slots (B, 5, D), valid (B, 5),
    chosen (B, 4) candidate index or -1)."""
    kinds = np.asarray(kinds, np.int64).reshape(-1)
    kappa = np.asarray(kappa, np.float64)
    g = np.asarray(g, np.float64).reshape(-1)
    r = np.asarray(r, np.float64)
    B, C = kappa.shape
    D = r.shape[-1]
    slots = np.zeros((B, len(EXPLICIT_KINDS) + 1, D))
    valid = np.zeros((B, len(EXPLICIT_KINDS) + 1), bool)
    chosen = np.full((B, len(EXPLICIT_KINDS)), -1, np.int64)
    score = kappa * g[None]
    for j, name in enumerate(EXPLICIT_KINDS):
        idx = np.flatnonzero(kinds == type_index(name))
        if not len(idx):
            continue
        best = idx[np.argmax(score[:, idx], axis=1)]
        chosen[:, j] = best
        slots[:, j] = r[np.arange(B), best]
        valid[:, j] = True
    idx = np.flatnonzero(kinds == type_index('random'))
    if len(idx):
        w = kappa[:, idx]
        slots[:, -1] = (w[..., None] * r[:, idx]).sum(1) / (w.sum(1, keepdims=True) + eps)
        valid[:, -1] = True
    return slots, valid, chosen


# ------------------------------------------------------------------------------------------------ the ksp11_kf block
def seed_from_uid(prompt_uid: str) -> np.ndarray:
    """Evaluation seed bytes of the random controls: sha256(prompt uid)[:8] (brief §0)."""
    return np.frombuffer(hashlib.sha256(str(prompt_uid).encode()).digest()[:8], np.uint8).copy()


def rng_from_seed(seed_bytes) -> np.random.Generator:
    """np.random.default_rng(int.from_bytes(seed_bytes[:8], 'little')): with seed_from_uid this is exactly the brief's
    np.random.default_rng(int.from_bytes(hashlib.sha256(prompt_uid.encode()).digest()[:8], 'little'))."""
    b = bytes(np.asarray(seed_bytes, np.uint8).reshape(-1)[:8].tolist())
    return np.random.default_rng(int.from_bytes(b, 'little'))


def pack_events(events: Sequence[Tuple[int, str]], agentview, wrist, *, seed, src_map=None, chunk_n: int = 20,
                n_max: int = N_KF_MAX, n_detected: Optional[int] = None, world=None, has_world=None, obj_idx=None,
                obj_pos_chunks=None, ee_pos_chunks=None, n_obj: Optional[int] = None) -> dict:
    """Fixed-size event block of one prompt (brief §6), numpy: steps / src_chunk / kind (n_max,) int64 (-1 = padding),
    valid (n_max,) bool, agentview / wrist (n_max, 3, H, W) float32 (the native frames of the first n_max events,
    decoded like the 1 Hz prompt frames, NO image transform; zeros = padding), seed (8,) uint8 (random controls),
    src_map (n,) int64 source chunk of every prompt chunk (or absent), n_events (1,) int64 = events detected (before
    truncation to n_max).                                                                           # FABLE-REVIEW
    v11.1 optional fields (spec §2.9; each absent unless given - blocks of older callers are unchanged):
      agentview_world (n_max, 3, H, W) float32 [0, 1]  the robot-free world view at each native event step, upright and
                                     at the agentview frame size like the 1 Hz prompt frames; zeros where has_world
                                     is False / padding. Given with `world` (rows aligned with `events`) and / or
                                     `has_world` (default: every given row True); a block that has one has both.
      has_world (n_max,) bool        a world-view frame exists for the event (False = padding / no world view)
      obj_idx (n_max,) int64         the manipulated object of each event (the object nearest the end effector at the
                                     event step, simulator labels) as an index into the TASK's obj_names order; -1 =
                                     unknown / padding. TRAINING ONLY (no simulator label reaches the policy at eval)
      obj_pos_chunks (n, n_obj, 3) float32, ee_pos_chunks (n, 3) float32   object / end-effector positions at the
                                     prompt's chunk frames (n = len(src_map)); NaN = unknown (chunk of another demo)
      n_obj (1,) int64               objects of the task (obj_names stay out of the block: dataset attribute / eval
                                     trial record)                                                  # FABLE-REVIEW"""
    events = list(events)[:int(n_max)]
    E = len(events)
    av = np.asarray(agentview, np.float32)
    wr = np.asarray(wrist, np.float32)
    if E and (len(av) < E or len(wr) < E):
        raise ValueError(f'{E} events but {len(av)} agentview / {len(wr)} wrist frames')
    shape = av.shape[1:] if E else (wr.shape[1:] if len(wr) else (3, 224, 224))
    out = dict(steps=np.full(n_max, -1, np.int64), src_chunk=np.full(n_max, -1, np.int64),
               kind=np.full(n_max, -1, np.int64), valid=np.zeros(n_max, bool),
               agentview=np.zeros((n_max,) + tuple(shape), np.float32),
               wrist=np.zeros((n_max,) + tuple(shape), np.float32),
               seed=np.asarray(seed, np.uint8).reshape(-1)[:8].copy(),
               n_events=np.asarray([len(events) if n_detected is None else int(n_detected)], np.int64))
    for j, (s, kind) in enumerate(events):
        out['steps'][j] = int(s)
        out['src_chunk'][j] = int(s) // int(chunk_n)
        out['kind'][j] = type_index(kind)
        out['valid'][j] = True
        out['agentview'][j] = av[j]
        out['wrist'][j] = wr[j]
    if src_map is not None:
        out['src_map'] = np.asarray(src_map, np.int64).reshape(-1)
    if world is not None or has_world is not None:
        hw = np.zeros(n_max, bool)
        if has_world is not None:
            h = np.asarray(has_world, bool).reshape(-1)[:E]
            if len(h) < E:
                raise ValueError(f'has_world has {len(h)} entries for {E} events')
            hw[:E] = h
        elif world is not None:
            hw[:E] = True
        aw = np.zeros((n_max,) + tuple(shape), np.float32)
        if hw.any():
            wv = None if world is None else np.asarray(world, np.float32)
            if wv is None or len(wv) < E:
                raise ValueError(f'{int(hw.sum())} events have a world view but {0 if wv is None else len(wv)} '
                                 'world frames were given')
            if tuple(wv.shape[1:]) != tuple(shape):
                # the policy crops key frames with BPP's fixed-size camera transform: same size as agentview
                raise ValueError(f'world frames {tuple(wv.shape[1:])} must have the agentview frame shape {shape}')
            aw[:E][hw[:E]] = wv[:E][hw[:E]]
        out['agentview_world'], out['has_world'] = aw, hw
    if obj_idx is not None:
        oi = np.full(n_max, -1, np.int64)
        o = np.asarray(obj_idx, np.int64).reshape(-1)[:E]
        if len(o) < E:
            raise ValueError(f'obj_idx has {len(o)} entries for {E} events')
        oi[:E] = o
        out['obj_idx'] = oi
    n_ch = None if src_map is None else len(out['src_map'])
    for name, arr, tail in (('obj_pos_chunks', obj_pos_chunks, 2), ('ee_pos_chunks', ee_pos_chunks, 1)):
        if arr is None:
            continue
        a = np.asarray(arr, np.float32)
        if a.ndim != tail + 1 or a.shape[-1] != 3 or (n_ch is not None and len(a) != n_ch):
            raise ValueError(f'{name} shape {a.shape} (expected ({n_ch}{", n_obj" if tail == 2 else ""}, 3))')
        out[name] = a
    if n_obj is not None:
        out['n_obj'] = np.asarray([int(n_obj)], np.int64)
        if 'obj_pos_chunks' in out and out['obj_pos_chunks'].shape[1] != int(n_obj):
            raise ValueError(f"obj_pos_chunks has {out['obj_pos_chunks'].shape[1]} objects, n_obj = {n_obj}")
    return out


def unpack_events(block: dict, detail: bool = False) -> List:
    """[(step, kind)] of the valid entries of a (numpy) ksp11_kf block, in block order. detail True: one dict per
    valid event instead - step, kind, row (its block slot), has_world (None when the block has no world view field),
    obj_idx (None when the block carries no labels; -1 = unknown)."""
    steps = np.asarray(block['steps']).reshape(-1)
    kind = np.asarray(block['kind']).reshape(-1)
    valid = np.asarray(block['valid']).reshape(-1).astype(bool)
    if not detail:
        return [(int(s), KINDS[int(k)]) for s, k, v in zip(steps, kind, valid) if v]
    hw = block.get('has_world')
    hw = None if hw is None else np.asarray(hw).reshape(-1).astype(bool)
    oi = block.get('obj_idx')
    oi = None if oi is None else np.asarray(oi).reshape(-1).astype(np.int64)
    return [dict(step=int(steps[j]), kind=KINDS[int(kind[j])], row=int(j),
                 has_world=None if hw is None else bool(hw[j]), obj_idx=None if oi is None else int(oi[j]))
            for j in np.flatnonzero(valid)]


__all__ = ['KINDS', 'KIND_INDEX', 'EXPLICIT_KINDS', 'NATIVE_KINDS', 'PRIORITY', 'N_KF_MAX', 'GRID_FULL', 'GRID_POOL',
           'type_index', 'gripper_event_steps', 'gripper_width', 'transit_runs', 'candidates', 'kinds_array',
           'count_kinds', 'patch_change_norms', 'footprints', 'pool_footprints', 'budget', 'tokens_after_budget',
           'patch_centres', 'sinusoidal_2d_np', 'frac', 'select_explicit_np', 'seed_from_uid', 'rng_from_seed',
           'pack_events', 'unpack_events']
