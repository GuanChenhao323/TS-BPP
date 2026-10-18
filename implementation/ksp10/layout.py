"""KSP v10 bookkeeping without torch (spec §4.3-§4.6, §5.3): robot-static chunks, the segment-local ordinal u_i,
duplicate counts n_dup(i), the event layout (which chunks feed w_pre / w_post, p_e = k - 0.5), the memory entry layout
(4 sinks + n chunks + (K - 1) events, padded per batch), RoPE / Fourier frequency tables and numpy twins of the
rotation and the features (the torch modules use the same tables), attention mass per entry type.

Conventions: phase (n,) 0 = plateau (still world), 1 = transit (ksp9.plateau.viterbi); k (n,) the plateau index of a
chunk's segment (a transit k -> k + 1 has k); rho (n,) transit arc-length fraction (0 on plateaus).
Coordinate schemes (config `coord_scheme`): 'world' (v10): p = k + rho, events at k - 0.5, p in [0, K - 1].
'ego_world' (v10.1, spec §15.1): eta (n,) = the pause-collapsed arc-length fraction of the frozen wrist-camera features
along each plateau's own chunks (0 on transit chunks); plateau chunk p = 2 k + eta, transit chunk p = 2 k + 1 + rho,
event of boundary k - 1 -> k at 2 k - 0.5, p in [0, 2 K - 1] (continuous at the boundaries).
Everything here reads the PROMPT only (its world features' segmentation and its own actions); nothing reads the
current observation, a time index or execution history (brief §2).
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import numpy as np

SINK, CHUNK, EVENT, PAD = 0, 1, 2, -1
ENTRY_TYPES = ('sink', 'chunk', 'event')
TYPE_STATE, TYPE_MOTION, TYPE_EVENT = 0, 1, 2         # rows of E_type (§4.4)


# ------------------------------------------------------------------------------------------------ frequency tables
def geometric(lo: float, hi: float, n: int) -> np.ndarray:
    """n values geometric in [lo, hi] (both ends included)."""
    if n <= 0:
        return np.zeros(0)
    if n == 1:
        return np.asarray([float(lo)])
    return float(lo) * (float(hi) / float(lo)) ** (np.arange(n) / (n - 1.0))


def rope_omegas(d_rope: int = 32, period_min: float = 0.5, period_max: float = 16.0) -> np.ndarray:
    """§5.3: d_rope / 2 frequency pairs, periods lambda_j geometric in [period_min, period_max], omega_j = 2 pi / lambda_j
    (theta_j(p) = omega_j p). Sorted from the shortest period (fastest) to the longest."""
    if int(d_rope) % 2:
        raise ValueError('d_rope must be even')
    return 2.0 * math.pi / geometric(period_min, period_max, int(d_rope) // 2)


def rope_rotate_np(x: np.ndarray, angles: np.ndarray, d_rope: int) -> np.ndarray:
    """Partial rotary embedding (half-split pairs): x (..., d_h); the first d_rope dims are rotated as pairs
    (x_j, x_{j + d_rope/2}) by angles (..., d_rope/2); the remaining d_h - d_rope dims are untouched."""
    half = int(d_rope) // 2
    x = np.asarray(x, np.float64)
    a = np.asarray(angles, np.float64)
    x1, x2, rest = x[..., :half], x[..., half:2 * half], x[..., 2 * half:]
    c, s = np.cos(a), np.sin(a)
    return np.concatenate([x1 * c - x2 * s, x1 * s + x2 * c, rest], -1)


def fourier_freqs(n: int = 8, f_min: float = 0.5, f_max: float = 8.0) -> np.ndarray:
    """§4.4 Fourier(u): f_j geometric in [0.5, 8] (j = 1..8)."""
    return geometric(f_min, f_max, n)


def coord_freqs(n: int = 8, period_min: float = 0.5, period_max: float = 16.0) -> np.ndarray:
    """§5.1 Fourier_p(p_t): 8 frequencies geometric in [1/16, 2] (= periods in [0.5, 16]); 16 features."""
    return np.sort(1.0 / geometric(period_min, period_max, n))


def fourier_np(x, freqs) -> np.ndarray:
    """x (...,) -> (..., 2 F) [sin(2 pi f_j x) ; cos(2 pi f_j x)] (the torch twin is memory.fourier)."""
    ang = 2.0 * math.pi * np.asarray(x, np.float64)[..., None] * np.asarray(freqs, np.float64)
    return np.concatenate([np.sin(ang), np.cos(ang)], -1)


# ------------------------------------------------------------------------------------------------ robot-static
def robot_static_chunks(actions, pos_tol_m: float = 1e-3, grip_tol: float = 0.005, chunk: int = 20,
                        pos_slice=slice(0, 3), grip_index: int = 9) -> np.ndarray:
    """§4.4 / §4.5 robot-static chunk: max over the chunk's 20 steps of |dpos_s| < pos_tol_m AND |dgripper| < grip_tol,
    from the prompt's OWN un-normalised delta actions (n, 20, 10) or (n * 20, 10) [dpos 3, rot6d 6, gripper 1].
    |dpos_s| = Euclidean norm of the commanded per-step position delta (metres per step, the convention of
    ksp9.baselines.static_chunks_robot); |dgripper| = largest change of the gripper command between consecutive steps
    of the chunk (an inserted pause holds it; a grasp / release flips it).                          # FABLE-REVIEW
    Returns (n,) bool."""
    a = np.asarray(actions, np.float64)
    if a.ndim == 2:
        a = a.reshape(-1, int(chunk), a.shape[-1])
    if a.ndim != 3:
        raise ValueError(f'actions must be (n, chunk, A) or (n * chunk, A), got {a.shape}')
    if a.shape[0] == 0:
        return np.zeros(0, bool)
    pos = np.linalg.norm(a[..., pos_slice], axis=-1).max(1)
    g = a[..., grip_index]
    dg = np.abs(np.diff(g, axis=1)).max(1) if g.shape[1] > 1 else np.zeros(len(g))
    return (pos < float(pos_tol_m)) & (dg < float(grip_tol))


# ------------------------------------------------------------------------------------------------ u and n_dup
def segment_ordinals(phase, k, rho, robot_static) -> Dict[str, np.ndarray]:
    """§4.4 segment-local ordinal u_i in [0, 1] and §4.5 duplicate counts n_dup(i).

    transit chunk: u_i = rho_i, n_dup = 1.
    plateau chunk: the chunks of plateau k in time order; every maximal run of consecutive robot-static chunks is
        collapsed into ONE rank (all its chunks share the rank of the run's first chunk), every other chunk is its own
        rank; r_i in {0..n_distinct - 1}, u_i = r_i / max(1, n_distinct - 1). n_dup(i) = length of the robot-static run
        containing i (1 for a chunk that is not robot-static).
    Runs never cross a plateau boundary (they are 'inside a plateau'). Returns dict(u, n_dup, rank, run_id)."""
    ph = np.asarray(phase, np.int64).reshape(-1)
    kk = np.asarray(k, np.int64).reshape(-1)
    rh = np.asarray(rho, np.float64).reshape(-1)
    st = np.asarray(robot_static, bool).reshape(-1)
    n = len(ph)
    if not (len(kk) == len(rh) == len(st) == n):
        raise ValueError('phase, k, rho, robot_static must have the same length')
    u = np.zeros(n)
    n_dup = np.ones(n, np.int64)
    rank = np.zeros(n, np.int64)
    run_id = np.full(n, -1, np.int64)
    trans = ph == 1
    u[trans] = np.clip(rh[trans], 0.0, 1.0)
    rid = 0
    i = 0
    while i < n:
        if ph[i] == 1:
            i += 1
            continue
        s = i                                          # plateau segment s..e (contiguous chunks of plateau kk[s])
        while i < n and ph[i] == 0 and kk[i] == kk[s]:
            i += 1
        e = i
        r = -1
        j = s
        while j < e:
            if st[j]:
                t = j
                while t < e and st[t]:
                    t += 1
                r += 1
                rank[j:t] = r
                n_dup[j:t] = t - j
                run_id[j:t] = rid
                rid += 1
                j = t
            else:
                r += 1
                rank[j] = r
                j += 1
        n_distinct = r + 1
        u[s:e] = rank[s:e] / max(1, n_distinct - 1)
    return dict(u=u, n_dup=n_dup, rank=rank, run_id=run_id)


def dup_logit_bias(n_dup, entry: str = 'chunk') -> np.ndarray:
    """§5.4: b_j = -log n_dup(j) for chunk entries (0 for events / sinks)."""
    return -np.log(np.maximum(np.asarray(n_dup, np.float64), 1.0))


# ------------------------------------------------------------------------------------------------ events
def event_layout(phase, k, K: int) -> List[dict]:
    """§4.3: for every boundary k - 1 -> k (k = 1..K - 1): pre = chunks of plateau k - 1 in the still phase, post = the
    still chunks of plateau k, p_e = k - 0.5. A plateau without still chunks (cannot happen with the Viterbi path:
    every plateau has >= 1 chunk) falls back to every chunk of its segment.                    # FABLE-REVIEW
    -> [dict(k, pre (idx), post (idx), p)] of length max(K - 1, 0)."""
    ph = np.asarray(phase, np.int64).reshape(-1)
    kk = np.asarray(k, np.int64).reshape(-1)

    def still(j):
        idx = np.flatnonzero((ph == 0) & (kk == j))
        return idx if len(idx) else np.flatnonzero(kk == j)
    return [dict(k=j, pre=still(j - 1), post=still(j), p=j - 0.5) for j in range(1, int(K))]


def event_inputs_np(Wpool, layout: Sequence[dict]) -> np.ndarray:
    """Numpy twin of the event-token input: [w_pre ; w_post ; w_post - w_pre] with w_pre / w_post the means of the
    pooled world vectors of the pre / post plateaus, each L2-normalised. Wpool (n, d) -> (E, 3 d)."""
    W = np.asarray(Wpool, np.float64)
    rows = []
    for ev in layout:
        a = W[ev['pre']].mean(0)
        b = W[ev['post']].mean(0)
        a = a / max(np.linalg.norm(a), 1e-8)
        b = b / max(np.linalg.norm(b), 1e-8)
        rows.append(np.concatenate([a, b, b - a]))
    return np.asarray(rows).reshape(len(rows), 3 * W.shape[-1])


# ------------------------------------------------------------------------------------------------ ego_world (v10.1)
def simplify_vertices(X, eps: float) -> np.ndarray:
    """Douglas-Peucker polyline simplification: indices (time order) of the kept vertices of (m, d) X - the first and
    the last vertex, and recursively every vertex whose perpendicular distance to the chord of its kept neighbours
    exceeds eps. eps <= 0 keeps every vertex. Measuring the arc length on the kept vertices makes it insensitive to
    the sampling density, to near-duplicate vertices and to sub-chunk feature roughness below eps (v10.1 §15.1,
    G-a(eta) rerun 2026-10-18)."""
    V = np.asarray(X, np.float64)
    if V.ndim == 1:
        V = V[:, None]
    m = len(V)
    if m <= 2 or not eps > 0:
        return np.arange(m)
    keep = {0, m - 1}
    stack = [(0, m - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        P, A = V[a + 1:b], V[a]
        u = V[b] - A
        L2 = float(u @ u)
        if L2 > 0:
            t = np.clip(((P - A) @ u) / L2, 0.0, 1.0)
            dist = np.linalg.norm(P - (A + t[:, None] * u), axis=-1)
        else:                                               # degenerate chord: distance to the point
            dist = np.linalg.norm(P - A, axis=-1)
        j = int(dist.argmax())
        if dist[j] > eps:
            k = a + 1 + j
            keep.add(k)
            stack += [(a, k), (k, b)]
    return np.asarray(sorted(keep), np.int64)


def arc_fraction(X, eps: float = 0.0) -> np.ndarray:
    """(m, d) vertices in time order -> (m,) cumulative arc length / total; total 0 -> zeros (m = 1 -> [0.]).
    Zero-length steps (pauses) add nothing; resampling along the same path keeps the fraction (same convention as
    ksp9.plateau.transit_rho and the default pv of ksp9.locate._nearest_on_polyline).
    eps > 0: the length is measured on the eps-simplified polyline (simplify_vertices); a dropped vertex gets the
    value interpolated along the kept segment it lies between (by its projection onto that chord, clipped), so pause
    duplicates share one value and the coordinate stays continuous. eps = 0 is exact."""
    V = np.asarray(X, np.float64)
    if V.ndim == 1:
        V = V[:, None]
    m = len(V)
    if m <= 1:
        return np.zeros(m)
    keep = simplify_vertices(V, eps)
    K_ = V[keep]
    d = np.linalg.norm(K_[1:] - K_[:-1], axis=-1)
    total = float(d.sum())
    if not total > 0:
        return np.zeros(m)
    vals = np.concatenate([[0.0], np.cumsum(d)]) / total
    vals[-1] = 1.0                                     # exact end despite rounding in the cumulative sum
    out = np.zeros(m)
    out[keep] = vals
    for a, b, va, vb in zip(keep[:-1], keep[1:], vals[:-1], vals[1:]):
        if b - a < 2:
            continue
        u = V[b] - V[a]
        L2 = float(u @ u)
        t = np.clip(((V[a + 1:b] - V[a]) @ u) / L2, 0.0, 1.0) if L2 > 0 else np.zeros(b - a - 1)
        out[a + 1:b] = va + t * (vb - va)
    return out


def plateau_chunk_sets(phase, k, K) -> List[np.ndarray]:
    """Index arrays (time order) of the PLATEAU chunks (phase == 0) of plateau j, j = 0..K-1."""
    ph = np.asarray(phase, np.int64).reshape(-1)
    kk = np.asarray(k, np.int64).reshape(-1)
    return [np.flatnonzero((ph == 0) & (kk == j)) for j in range(int(K))]


def ego_world_coords(phase, k, rho, eta) -> np.ndarray:
    """p_i = 2 k + eta_i on plateau chunks, 2 k + 1 + rho_i on transit chunks (k = the transit's start plateau)."""
    ph = np.asarray(phase, np.int64).reshape(-1)
    kk = np.asarray(k, np.float64).reshape(-1)
    rh = np.asarray(rho, np.float64).reshape(-1)
    et = np.asarray(eta, np.float64).reshape(-1)
    return np.where(ph == 0, 2.0 * kk + et, 2.0 * kk + 1.0 + rh)


def ego_world_event_p(K) -> np.ndarray:
    """(max(K-1, 0),): event of boundary k-1 -> k at 2 k - 0.5, k = 1..K-1 (event_layout order)."""
    return 2.0 * np.arange(1, max(int(K), 1), dtype=np.float64) - 0.5


def coord_max(K, scheme) -> float:
    """Largest coordinate: K - 1 ('world'), 2 K - 1 ('ego_world')."""
    if scheme == 'world':
        return float(max(int(K) - 1, 0))
    if scheme == 'ego_world':
        return float(max(2 * int(K) - 1, 0))
    raise ValueError(f'unknown coord_scheme {scheme!r}')


# ------------------------------------------------------------------------------------------------ entries
def entry_layout(n_chunks: Sequence[int], n_events: Sequence[int], n_sinks: int = 4) -> Dict[str, np.ndarray]:
    """§4.6 memory layout per prompt b: [sinks (n_sinks) | chunks (n_b) | events (E_b)], padded to
    M = max_b (n_sinks + n_b + E_b). -> dict(entry_type (B, M) int8 (SINK / CHUNK / EVENT / PAD),
    key_padding (B, M) bool (True = padded), chunk_col (B, M) int64 (chunk index or -1), event_col (B, M) int64,
    M_b (B,), M)."""
    n_chunks = [int(x) for x in n_chunks]
    n_events = [int(x) for x in n_events]
    if len(n_chunks) != len(n_events):
        raise ValueError('n_chunks and n_events differ in length')
    Mb = np.asarray([n_sinks + a + b for a, b in zip(n_chunks, n_events)], np.int64)
    M = int(Mb.max()) if len(Mb) else n_sinks
    B = len(n_chunks)
    et = np.full((B, M), PAD, np.int8)
    cc = np.full((B, M), -1, np.int64)
    ec = np.full((B, M), -1, np.int64)
    for b, (n, e) in enumerate(zip(n_chunks, n_events)):
        et[b, :n_sinks] = SINK
        et[b, n_sinks:n_sinks + n] = CHUNK
        cc[b, n_sinks:n_sinks + n] = np.arange(n)
        et[b, n_sinks + n:n_sinks + n + e] = EVENT
        ec[b, n_sinks + n:n_sinks + n + e] = np.arange(e)
    return dict(entry_type=et, key_padding=et == PAD, chunk_col=cc, event_col=ec, M_b=Mb, M=M)


def type_mass(weights, entry_type) -> np.ndarray:
    """Attention mass per entry type. weights (..., M) (rows over the memory, e.g. (L, M) head / query averaged),
    entry_type (M,) -> (..., 3) [sink, chunk, event]."""
    w = np.asarray(weights, np.float64)
    et = np.asarray(entry_type).reshape(-1)
    return np.stack([w[..., et == t].sum(-1) for t in (SINK, CHUNK, EVENT)], -1)


__all__ = ['SINK', 'CHUNK', 'EVENT', 'PAD', 'ENTRY_TYPES', 'TYPE_STATE', 'TYPE_MOTION', 'TYPE_EVENT', 'geometric',
           'rope_omegas', 'rope_rotate_np', 'fourier_freqs', 'coord_freqs', 'fourier_np', 'robot_static_chunks',
           'segment_ordinals', 'dup_logit_bias', 'event_layout', 'event_inputs_np', 'entry_layout', 'type_mass',
           'simplify_vertices', 'arc_fraction', 'plateau_chunk_sets', 'ego_world_coords', 'ego_world_event_p', 'coord_max']
