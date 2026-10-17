"""KSP v10 evaluation integration for tools/ksp/eval_run.py (--policy-kind ksp10).

Everything of the v9 runner is reused unchanged (ksp9.eval: instrumented env, robot-invisible / plate world view per
control step, relocation, oracle / noisy p_t, P1-P4 perturbations, prompt transforms); KSP10ObsEncoder is a
KSP9ObsEncoder, so its per-call trace carries the v9 keys (k_star, rho_t, p_t, static, beta) plus
    ksp10_p_t, ksp10_static, ksp10_K, ksp10_attn_type (B, L, 3) attention mass per layer on sink / chunk / event
    entries (head and query averaged; only with --log-attention: the weights are computed on that path only).
Pure helpers (numpy; CPU tests): summarize_trace10, trace_summary10, inserted_mass, attention_figure_data.
Server: make_engine (the ksp9 engine + the ksp10 trace summary per trial).
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np

TYPE_NAMES = ('sink', 'chunk', 'event')


# ------------------------------------------------------------------------------------------------ traces (pure)
def summarize_trace10(t: Sequence[int], rows: Sequence[dict], b: int) -> Dict[str, np.ndarray]:
    """rows[c] = encoder.trace of call c (batched over envs) -> arrays of env b: t (C,), p_t (C,), static (C,),
    K (C,), attn_type (C, L, 3) when every call logged it."""
    out = dict(t=np.asarray(t, np.int32))
    if not rows:
        return out
    if rows[0].get('ksp10_p_t') is not None:
        out['p_t'] = np.asarray([float(np.asarray(r['ksp10_p_t']).reshape(-1)[b]) for r in rows], np.float32)
    if rows[0].get('ksp10_static') is not None:
        out['static'] = np.asarray([bool(np.asarray(r['ksp10_static']).reshape(-1)[b]) for r in rows], bool)
    out['K'] = np.asarray([int(r.get('ksp10_K', 0)) for r in rows], np.int16)
    if all(r.get('ksp10_attn_type') is not None for r in rows):
        out['attn_type'] = np.stack([np.asarray(r['ksp10_attn_type'])[b] for r in rows]).astype(np.float32)
    return out


def inserted_mass(attn_chunks, inserted) -> Optional[float]:
    """Fraction of the prompt-chunk attention mass on inserted chunks (pause transforms), averaged over calls
    (ksp9.diagnostics.inserted_attention_mass; None without inserted chunks / attention)."""
    if attn_chunks is None or inserted is None:
        return None
    a = np.asarray(attn_chunks, np.float64)
    m = np.asarray(inserted, bool)
    if a.ndim != 2 or not len(a) or not m.any() or a.shape[1] != len(m):
        return None
    from ksp9.diagnostics import inserted_attention_mass
    return float(inserted_attention_mass(a, m))


def trace_summary10(arr: Dict[str, np.ndarray], *, inserted=None, attn_chunks=None) -> dict:
    """JSON summary of one trial: K, static fraction, p_t path (+ backward steps > 0.25), attention mass per entry
    type (mean over calls; last layer and mean over layers), inserted-chunk mass."""
    p = arr.get('p_t')
    st = arr.get('static')
    K = arr.get('K')
    out = dict(calls=int(len(arr.get('t', []))), K=int(K[0]) if K is not None and len(K) else None,
               static_frac=float(np.mean(st)) if st is not None and len(st) else None,
               p_t=[round(float(x), 3) for x in p] if p is not None else None,
               p_t_back_steps=int((np.diff(p) < -0.25).sum()) if p is not None and len(p) > 1 else None,
               p_t_last=float(p[-1]) if p is not None and len(p) else None)
    at = arr.get('attn_type')
    if at is not None and len(at):
        m = np.asarray(at, np.float64).mean(0)                       # (L, 3)
        out['attn_mass_last'] = dict(zip(TYPE_NAMES, [round(float(x), 5) for x in m[-1]]))
        out['attn_mass_mean'] = dict(zip(TYPE_NAMES, [round(float(x), 5) for x in m.mean(0)]))
        out['attn_mass_per_layer'] = [[round(float(x), 5) for x in row] for row in m]
    out['inserted_mass'] = inserted_mass(attn_chunks, inserted)
    return out


def p_at_step(arr: Dict[str, np.ndarray], step: int):
    from ksp9.eval import p_at_step as _p
    return _p(arr, step)


def attention_figure_data(meta: dict, arrays: Dict[str, np.ndarray]) -> dict:
    """Attention vs time for one trial (tools/ksp10/k10_attention_fig.py): x = control step of each policy call,
    y = prompt chunk index, value = last-layer attention per chunk (eval_run --log-attention attn_chunks); the
    policy's task coordinate p_t (ksp10_p_t, else ksp9_p_t) mapped onto the chunk axis as the mean index of the
    prompt chunks whose p_i is nearest to p_t (BPP has none); plateau index and inserted flag per chunk."""
    if 'attn_chunks' not in arrays:
        raise ValueError('trial has no attention (run eval_run with --log-attention)')
    A = np.asarray(arrays['attn_chunks'], np.float64)
    t = np.asarray(arrays.get('attn_t', np.arange(len(A))), np.int64)
    comp = meta.get('ksp_compiled') or {}
    p_chunks = np.asarray(comp['p'], np.float64) if comp.get('p') is not None else None
    p_t = None
    for key in ('ksp10_p_t', 'ksp9_p_t'):
        if key in arrays:
            p_t = np.asarray(arrays[key], np.float64)
            pt_t = np.asarray(arrays.get(key.replace('p_t', 't'), t), np.int64)
            break
    y_pt = None
    if p_t is not None and p_chunks is not None and len(p_chunks):
        y_pt = []
        for x in p_t:
            d = np.abs(p_chunks - x)
            y_pt.append(float(np.flatnonzero(d <= d.min() + 1e-9).mean()))
    out = dict(trial_id=meta.get('trial_id'), policy_kind=meta.get('policy_kind'), success=meta.get('success'),
               condition=meta.get('condition'), t=t.tolist(), attn=A.T.round(5).tolist(), n_chunks=int(A.shape[1]),
               sink=np.asarray(arrays.get('attn_sink', []), np.float64).round(5).tolist(),
               p_t=None if p_t is None else p_t.round(4).tolist(),
               p_t_steps=None if p_t is None else pt_t.tolist(), p_t_on_chunk_axis=y_pt,
               chunk_p=None if p_chunks is None else p_chunks.round(4).tolist(),
               chunk_k=comp.get('k'), inserted=meta.get('prompt_inserted_chunks'),
               perturbation=(meta.get('perturbation') or {}).get('trigger_step'))
    return out


# ------------------------------------------------------------------------------------------------ server side
def make_engine(runner, policy, **kwargs):
    """The ksp9 rollout engine (world view per control step, v9 trace) + res['ksp10'] per trial."""
    from ksp9 import eval as k9e
    engine = k9e.make_engine(runner, policy, **kwargs)
    inner = engine.run_batch

    def run_batch(init_indices, prompt_batch, trial_cfgs, **kw):
        results = inner(init_indices, prompt_batch, trial_cfgs, **kw)
        rows = engine.recorder.__dict__.get('calls') or []
        H = runner.exec_action_horizon
        t = [i * H for i in range(len(rows))]
        for b, res in enumerate(results):
            if rows:
                res['ksp10'] = summarize_trace10(t, rows, b)
        return results
    engine.run_batch = run_batch
    return engine


__all__ = ['TYPE_NAMES', 'summarize_trace10', 'inserted_mass', 'trace_summary10', 'p_at_step',
           'attention_figure_data', 'make_engine']
