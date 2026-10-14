"""Reduction of prompt cross-attention weights to per-chunk summaries (pure numpy).

BPP (PairPromptObsEncoder, need_weights=True): metadata['prompt_with_obs_transfomer_attention_weights']
    = stack over decoder layers of the cross-attention weights with sink columns REMOVED:
      (layers, B, Q, L) when average_attn_weights=True, (layers, B, heads, Q, L) otherwise.
      Columns are prompt chunks (padded columns of shorter prompts carry ~0 weight because of the mask).
      Sink mass = 1 - sum over the remaining columns (softmax rows sum to 1 including sinks).
KSP (KeyStatePromptObsEncoder): same key, (layers, B, heads, 10, L_mem) without sinks, plus
    'ksp_memory_chunk_index' (L_mem,) = prompt chunk index of each memory column (base + detail columns of a
    kept key share the index) and 'ksp_readout_q' (B, K) over kept keys (order of compiled 'kept_indices').
We use the LAST decoder layer, mean over heads and over the first `n_query` (10 BPP current-obs) query rows.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np


def reduce_cross_attention(weights: np.ndarray, *, layer: int = -1, n_query: Optional[int] = 10) -> np.ndarray:
    """-> (B, L) per-column attention of one layer averaged over heads and query rows."""
    w = np.asarray(weights, dtype=np.float64)
    if w.ndim == 5:          # (layers, B, heads, Q, L)
        w = w[layer].mean(axis=1)
    elif w.ndim == 4:        # (layers, B, Q, L)
        w = w[layer]
    else:
        raise ValueError(f"unexpected attention weight shape {w.shape}")
    if n_query is not None:
        w = w[:, :n_query]
    return w.mean(axis=1)


def columns_to_chunks(per_col: np.ndarray, n_chunks: int, column_chunk_index: Optional[np.ndarray] = None) -> np.ndarray:
    """(B, L) -> (B, n_chunks). Identity mapping (column j = chunk j, extra padded columns dropped) unless a
    column -> chunk index map is given (KSP), in which case columns of the same chunk are summed."""
    pc = np.asarray(per_col, dtype=np.float64)
    B, L = pc.shape
    out = np.zeros((B, n_chunks))
    if column_chunk_index is None:
        m = min(L, n_chunks)
        out[:, :m] = pc[:, :m]
        return out
    idx = np.asarray(column_chunk_index, dtype=np.int64)
    if idx.shape != (L,):
        raise ValueError(f"column index shape {idx.shape} != ({L},)")
    valid = (idx >= 0) & (idx < n_chunks)
    for b in range(B):
        np.add.at(out[b], idx[valid], pc[b, valid])
    return out


def readout_to_chunks(q: np.ndarray, kept_indices: Sequence[int], n_chunks: int) -> np.ndarray:
    """KSP K-way readout (K,) -> (n_chunks,) with zeros on dropped chunks."""
    out = np.zeros(n_chunks)
    out[np.asarray(kept_indices, dtype=np.int64)] = np.asarray(q, dtype=np.float64)
    return out


def call_summary(chunk_attn: np.ndarray, *, sink_mass: Optional[float] = None, event_mask: Optional[np.ndarray] = None,
                 source_chunks: Optional[np.ndarray] = None) -> dict:
    """Summary of one control step's per-chunk attention (one env)."""
    a = np.asarray(chunk_attn, dtype=np.float64)
    tot = float(a.sum())
    p = a / tot if tot > 0 else np.full_like(a, 1.0 / max(len(a), 1))
    ent = float(-(p[p > 0] * np.log(p[p > 0])).sum())
    out = dict(argmax=int(np.argmax(a)) if len(a) else -1, max=float(a.max()) if len(a) else 0.0,
               prompt_mass=tot, entropy=ent)
    if sink_mass is not None:
        out["sink_mass"] = float(sink_mass)
    if event_mask is not None and len(event_mask) == len(a):
        out["event_mass_frac"] = float(p[np.asarray(event_mask, bool)].sum())
    if source_chunks is not None and len(a):
        out["argmax_source_chunk"] = int(np.asarray(source_chunks)[out["argmax"]])
    return out


def event_mass_fraction(chunk_attn: np.ndarray, event_mask: np.ndarray) -> np.ndarray:
    """(C, n) attention over chunks -> (C,) fraction of prompt (non-sink) mass on event chunks."""
    a = np.asarray(chunk_attn, dtype=np.float64)
    tot = a.sum(axis=1)
    ev = a[:, np.asarray(event_mask, bool)].sum(axis=1)
    return np.where(tot > 0, ev / np.where(tot > 0, tot, 1), np.nan)


def per_chunk_scores(chunk_attn_list: Sequence[np.ndarray]) -> np.ndarray:
    """BPP-attention top-K score: per-chunk attention mass averaged over all query frames.
    Each element (C_i, n) for one rollout/query set of the same prompt; mass normalized per frame to the
    prompt (non-sink) total before averaging, so frames with large sink mass do not dominate."""
    rows = []
    for a in chunk_attn_list:
        a = np.asarray(a, dtype=np.float64)
        tot = a.sum(axis=1, keepdims=True)
        rows.append(np.where(tot > 0, a / np.where(tot > 0, tot, 1), 0.0))
    if not rows:
        raise ValueError("no attention rows")
    return np.concatenate(rows, axis=0).mean(axis=0)


# ----------------------------------------------------------------------------
# KSP v5 key belief (encoder.belief_trace) -> compact per-call arrays
# ----------------------------------------------------------------------------


def _entropy(p: np.ndarray) -> float:
    p = np.asarray(p, dtype=np.float64)
    tot = p.sum()
    if not np.isfinite(tot) or tot <= 0:
        return float("nan")
    p = p / tot
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def summarize_belief_calls(t: Sequence[int], q0_rows: Sequence[np.ndarray], b_rows: Sequence[np.ndarray],
                           kept_indices: Optional[Sequence[int]], n_chunks: int) -> dict:
    """Belief log of ONE env over C policy calls.

    t: policy step of each call; q0_rows / b_rows: per call the (K,) prior-free readout q0 and filtered belief b
    over kept keys (encoder ``belief_trace`` row of this env). Key k maps to prompt chunk kept_indices[k]
    (compiled_info; None = identity when K == n_chunks). Returns compact arrays (npz-ready):
        t int32 (C,), K int16 (C,), b / q0 float16 (C, n_chunks) (0 on dropped chunks, NaN rows when the key
        count does not match kept_indices), argmax_key / q0_argmax_key int16 (C,), argmax_chunk / q0_argmax_chunk
        int16 (C,) (-1 when unmapped), entropy / q0_entropy float32 (C,) in nats over keys.
    """
    C = len(t)
    if len(q0_rows) != C or len(b_rows) != C:
        raise ValueError("t, q0_rows and b_rows must have equal lengths")
    kept = None if kept_indices is None else np.asarray(kept_indices, dtype=np.int64)
    out = dict(t=np.asarray(t, np.int32).reshape(C), K=np.zeros(C, np.int16),
               b=np.zeros((C, n_chunks), np.float16), q0=np.zeros((C, n_chunks), np.float16),
               argmax_key=np.full(C, -1, np.int16), argmax_chunk=np.full(C, -1, np.int16),
               q0_argmax_key=np.full(C, -1, np.int16), q0_argmax_chunk=np.full(C, -1, np.int16),
               entropy=np.full(C, np.nan, np.float32), q0_entropy=np.full(C, np.nan, np.float32))
    errors = []
    for c in range(C):
        b = np.asarray(b_rows[c], dtype=np.float64).reshape(-1)
        q = np.asarray(q0_rows[c], dtype=np.float64).reshape(-1)
        K = len(b)
        out["K"][c] = K
        if K == 0:
            errors.append(c)
            continue
        out["argmax_key"][c] = int(np.argmax(b))
        out["entropy"][c] = _entropy(b)
        if len(q) == K:
            out["q0_argmax_key"][c] = int(np.argmax(q))
            out["q0_entropy"][c] = _entropy(q)
        idx = kept if kept is not None else (np.arange(K) if K == n_chunks else None)
        if idx is None or len(idx) != K or len(q) != K or (K and (idx.min() < 0 or idx.max() >= n_chunks)):
            out["b"][c] = np.nan
            out["q0"][c] = np.nan
            errors.append(c)
            continue
        out["b"][c, idx] = b
        out["q0"][c, idx] = q
        out["argmax_chunk"][c] = int(idx[out["argmax_key"][c]])
        out["q0_argmax_chunk"][c] = int(idx[out["q0_argmax_key"][c]])
    if errors:
        out["mapping_error"] = f"{len(errors)} of {C} calls: key count != kept_indices (multi-prompt batch?)"
    return out


# ----------------------------------------------------------------------------
# KSP v7.2 trace (encoder.trace after every predict_action) -> compact per-call arrays
# ----------------------------------------------------------------------------

KSP7_DIST_KEYS = ("belief", "prior", "window")     # (K + 1,) distributions over kept keys + "done" (last state)


def expected_rank(dist: np.ndarray) -> float:
    """E[rank] of a (K + 1,) distribution over kept keys (rank k + 1) and the final done state (rank K + 1)."""
    p = np.asarray(dist, dtype=np.float64).reshape(-1)
    tot = p.sum()
    if len(p) == 0 or not np.isfinite(tot) or tot <= 0:
        return float("nan")
    return float((p / tot * np.arange(1, len(p) + 1)).sum())


def summarize_ksp7_calls(t: Sequence[int], rows: Sequence[dict], kept_indices: Optional[Sequence[int]],
                         n_chunks: int) -> dict:
    """KSP7 trace log of ONE env over C policy calls.

    rows[c]: this env's row of ``encoder.trace`` at call c: prior / belief / window (K + 1,) over the K kept keys
    plus the done state (last), optionally match (K,) and ego_fraction (K, 2) (stage 2). Key k maps to prompt chunk
    kept_indices[k]. Returns npz-ready arrays (stored as ``ksp7_<name>``):
        t int32 (C,), K int16 (C,);
        for d in belief / prior / window: d float16 (C, n_chunks) (0 on dropped chunks), d_done float16 (C,),
        d_argmax_key int16 (C,) over K + 1 (K = done), d_argmax_chunk int16 (C,) (-1 = done or unmapped);
        belief_/prior_entropy float32 (C,) nats over the K + 1 states, belief_/prior_erank float32 (C,) expected
        key rank (1..K, done = K + 1; the VOC input);
        match float16 (C, n_chunks), ego_fraction float16 (C, n_chunks, 2) (NaN on dropped chunks; stage 2 only).
    Calls whose key count does not match kept_indices get NaN rows and a ``mapping_error`` note."""
    C = len(t)
    if len(rows) != C:
        raise ValueError("t and rows must have equal lengths")
    kept = None if kept_indices is None else np.asarray(kept_indices, dtype=np.int64).reshape(-1)
    out = dict(t=np.asarray(t, np.int32).reshape(C), K=np.zeros(C, np.int16))
    for d in KSP7_DIST_KEYS:
        out[d] = np.zeros((C, n_chunks), np.float16)
        out[f"{d}_done"] = np.full(C, np.nan, np.float16)
        out[f"{d}_argmax_key"] = np.full(C, -1, np.int16)
        out[f"{d}_argmax_chunk"] = np.full(C, -1, np.int16)
    for d in ("belief", "prior"):
        out[f"{d}_entropy"] = np.full(C, np.nan, np.float32)
        out[f"{d}_erank"] = np.full(C, np.nan, np.float32)
    has_match = any(r.get("match") is not None for r in rows)
    has_ego = any(r.get("ego_fraction") is not None for r in rows)
    if has_match:
        out["match"] = np.full((C, n_chunks), np.nan, np.float16)
    if has_ego:
        out["ego_fraction"] = np.full((C, n_chunks, 2), np.nan, np.float16)
    errors = []
    for c, row in enumerate(rows):
        b = np.asarray(row["belief"], dtype=np.float64).reshape(-1)
        K = len(b) - 1
        out["K"][c] = max(K, 0)
        idx = kept if kept is not None else (np.arange(K) if K == n_chunks else None)
        ok = K >= 1 and idx is not None and len(idx) == K and idx.min() >= 0 and idx.max() < n_chunks
        for d in KSP7_DIST_KEYS:
            v = row.get(d)
            if v is None:
                continue
            v = np.asarray(v, dtype=np.float64).reshape(-1)
            if len(v) != K + 1 or not ok:
                out[d][c] = np.nan
                continue
            out[d][c, idx] = v[:K]
            out[f"{d}_done"][c] = v[K]
            am = int(np.argmax(v))
            out[f"{d}_argmax_key"][c] = am
            out[f"{d}_argmax_chunk"][c] = int(idx[am]) if am < K else -1
            if d in ("belief", "prior"):
                out[f"{d}_entropy"][c] = _entropy(v)
                out[f"{d}_erank"][c] = expected_rank(v)
        if not ok:
            errors.append(c)
            continue
        if has_match and row.get("match") is not None:
            m = np.asarray(row["match"], dtype=np.float64).reshape(-1)
            if len(m) == K:
                out["match"][c, idx] = m
        if has_ego and row.get("ego_fraction") is not None:
            e = np.asarray(row["ego_fraction"], dtype=np.float64).reshape(K, -1)
            if e.shape == (K, 2):
                out["ego_fraction"][c, idx] = e
    if errors:
        out["mapping_error"] = f"{len(errors)} of {C} calls: key count != kept_indices"
    return out
