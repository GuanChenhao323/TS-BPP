"""Offline v9 diagnostics (spec §3.4, §4, §8): pure numpy. Simulator labels appear ONLY here (teacher boundaries from
ksp7.world, metrics only, never a loss).

    boundary_match / recall_precision   learned event boundaries vs teacher boundaries (+-1 chunk, one-to-one)
    boundary_jaccard                    boundaries of an augmented prompt mapped back to original chunks vs the clean
                                        prompt's boundaries (tolerant Jaccard, +-1 chunk)                # FABLE-REVIEW
    teacher_boundary_chunks             teacher event chunks of a demo from a ksp7.world WorldTrack
    k_histogram                         K distribution per suite
    inserted_attention_mass             attention mass on inserted (redundant) chunks
    gate_a / gate_b                     the spec §8 gates evaluated on collected numbers
    write_report                        JSON + markdown summary
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

GA = dict(jaccard=0.8, recall=0.8, k_acc=0.8, overshoot=0.15)
GA_PLATEAU = dict(GA, K_median_tol=0.5,     # v9.2 §15.4: K_detected median = K_teacher median (+-0.5: medians of
                                            # an even number of integers)                          # FABLE-REVIEW
                  dp_tol=0.25, dp_within=0.85,          # §15.9.4: frac(|dp| <= 0.25) >= 0.85
                  dp_wrong=0.75, dp_wrong_max=0.10,     #          wrong plateau frac(|dp| >= 0.75) < 0.10
                  dp_overshoot_max=0.15)                #          overshoot frac(dp > 0.25) < 0.15
GB = dict(clean_margin_pt=2.0, beta=0.1, inserted_mass=0.10, overshoot=0.20, step_time_ratio=1.25)


# ------------------------------------------------------------------------------------------------ boundaries
def boundary_match(pred: Sequence[int], ref: Sequence[int], tol: int = 1) -> List[tuple]:
    """One-to-one matching of boundary chunks within +-tol (nearest first)."""
    pred = [int(x) for x in pred]
    ref = [int(x) for x in ref]
    cand = sorted((abs(p - r), i, j) for i, p in enumerate(pred) for j, r in enumerate(ref) if abs(p - r) <= tol)
    used_p, used_r, out = set(), set(), []
    for d, i, j in cand:
        if i not in used_p and j not in used_r:
            used_p.add(i)
            used_r.add(j)
            out.append((i, j))
    return out


def recall_precision(pred: Sequence[int], ref: Sequence[int], tol: int = 1) -> Dict:
    m = boundary_match(pred, ref, tol)
    tp = len(m)
    return dict(tp=tp, n_pred=len(pred), n_ref=len(ref), recall=tp / len(ref) if len(ref) else 1.0,
                precision=tp / len(pred) if len(pred) else 1.0)


def boundary_jaccard(clean: Sequence[int], augmented_mapped: Sequence[int], tol: int = 1) -> float:
    """|matched| / (|A| + |B| - |matched|) with +-tol matching; 1.0 when both are empty."""
    a = sorted(set(int(x) for x in clean))
    b = sorted(set(int(x) for x in augmented_mapped))
    if not a and not b:
        return 1.0
    t = len(boundary_match(a, b, tol))
    return t / (len(a) + len(b) - t)


def map_boundaries(boundaries: Sequence[int], src_chunk: Sequence[int]) -> List[int]:
    """Boundaries (start chunks in the augmented prompt) -> original chunk index of the shown frame, deduplicated."""
    src = np.asarray(src_chunk, np.int64)
    return sorted(set(int(src[min(int(b), len(src) - 1)]) for b in boundaries))


def teacher_boundary_chunks(track, actions: np.ndarray, ee_pos: Optional[np.ndarray] = None, chunk: int = 20,
                            world_cfg: Optional[dict] = None) -> List[int]:
    """Teacher event boundaries of one demo (ksp7.world teacher keys, FINAL excluded): the chunk AFTER the key's
    post frame starts a new event (completion -> next event).                                     # FABLE-REVIEW"""
    from ksp7 import world as W
    cand = W.candidates(actions, world_cfg)
    lab = W.world_labels(track, cand, world_cfg, actions=actions if ee_pos is not None else None, ee_pos=ee_pos)
    out = []
    for k in lab['teacher_order']:
        if int(lab['teacher_kind'][k]) == W.KIND_FINAL:
            continue
        out.append(int(lab['post_steps'][k]) // int(chunk))
    n = int(np.ceil(len(actions) / chunk))
    return sorted(set(b for b in out if 0 < b < n))


# ------------------------------------------------------------------------------------------------ distributions
def k_histogram(Ks: Iterable[int], max_k: int = 12) -> Dict:
    Ks = np.asarray(list(Ks), np.int64)
    if not len(Ks):
        return dict(n=0, median=None, mean=None, hist={})
    hist = {str(k): int((np.minimum(Ks, max_k) == k).sum()) for k in range(1, max_k + 1) if (np.minimum(Ks, max_k) == k).any()}
    return dict(n=int(len(Ks)), median=float(np.median(Ks)), mean=float(Ks.mean()), hist=hist)


def inserted_attention_mass(attn_chunks: np.ndarray, inserted: np.ndarray) -> float:
    """attn_chunks (C, n) per-call attention per prompt chunk (sinks excluded, rows may sum < 1); fraction of the
    prompt-chunk mass on inserted chunks, averaged over calls."""
    a = np.asarray(attn_chunks, np.float64)
    m = np.asarray(inserted, bool)
    tot = a.sum(1)
    ok = tot > 0
    if not ok.any() or not m.any():
        return 0.0
    return float((a[ok][:, m].sum(1) / tot[ok]).mean())


# ------------------------------------------------------------------------------------------------ gates
def gate_a(stats: Dict) -> Dict:
    """stats: K_median_chain, K_median_combination, jaccard (min over pause/speed), recall, k_acc, overshoot."""
    checks = dict(
        K_chain_gt_combination=(stats.get('K_median_chain') is not None and stats.get('K_median_combination') is not None
                                and stats['K_median_chain'] > stats['K_median_combination']),
        jaccard=stats.get('jaccard') is not None and stats['jaccard'] >= GA['jaccard'],
        teacher_recall=stats.get('recall') is not None and stats['recall'] >= GA['recall'],
        k_star_accuracy=stats.get('k_acc') is not None and stats['k_acc'] >= GA['k_acc'],
        overshoot=stats.get('overshoot') is not None and stats['overshoot'] < GA['overshoot'])
    return dict(passed=all(checks.values()), checks=checks, thresholds=GA)


def pause_excluded_jaccard(clean: Sequence[int], aug_edges: Sequence[int], inserted: Sequence[bool],
                           src_chunk: Sequence[int], tol: int = 1) -> float:
    """v9.2 §15.6.1 G-a pause Jaccard: edges that fall inside the inserted chunks (dilated by `tol`: a pause in mid
    transit makes the last real chunk before it and the first after it the edges of a genuine still state) are
    excluded from the augmented prompt, and the original chunks they come from are excluded from the clean prompt;
    measures whether the pause disturbed the plateaus ELSEWHERE."""
    ins = np.asarray(inserted, bool)
    n = len(ins)
    win = ins.copy()
    for d in range(1, int(tol) + 1):
        win[d:] |= ins[:-d]
        win[:-d] |= ins[d:]
    src = np.asarray(src_chunk, np.int64)
    excluded = set(int(x) for x in src[win])
    aug_keep = [int(b) for b in aug_edges if not win[min(int(b), n - 1)]]
    clean_keep = [int(b) for b in clean if int(b) not in excluded]
    return boundary_jaccard(clean_keep, map_boundaries(aug_keep, src), tol)


def teacher_transit_frames(track, window: int = 5, eps_pos: float = 0.005, eps_rot_deg: float = 2.0,
                           eps_joint: float = 0.01) -> np.ndarray:
    """(T,) bool teacher phase from the object-state sidecar track (metrics only): TRANSIT while an object is held or
    the world (object poses, articulation joints) changes within +-window frames; PLATEAU otherwise.  # FABLE-REVIEW"""
    pos = np.asarray(track.obj_pos, np.float64)
    T = pos.shape[0]
    idx = np.arange(T)
    lo, hi = np.clip(idx - window, 0, T - 1), np.clip(idx + window, 0, T - 1)
    held = np.asarray(track.held, bool).reshape(T, -1).any(1)
    dp = np.linalg.norm(pos[hi] - pos[lo], axis=-1)
    q = np.asarray(track.obj_quat, np.float64)
    dr = np.degrees(2.0 * np.arccos(np.clip(np.abs(np.sum(q[hi] * q[lo], -1)), 0.0, 1.0)))
    moved = (dp > eps_pos).any(-1) | (dr > eps_rot_deg).any(-1)
    J = np.asarray(track.joints, np.float64).reshape(T, -1)
    if J.shape[1]:
        moved |= (np.abs(J[hi] - J[lo]) > eps_joint).any(-1)
    return held | moved


def classify_pauses(pauses: Sequence[Sequence[int]], transit: np.ndarray) -> List[str]:
    """pauses [[t, n], ...] (source step of every inserted pause, as in the prompt transform record) -> 'transit' /
    'plateau' per pause (teacher phase of the frame shown during the pause)."""
    tr = np.asarray(transit, bool)
    return ['transit' if tr[min(max(int(t), 0), len(tr) - 1)] else 'plateau' for t, _ in pauses]


def pause_trial_class(classes: Sequence[str]) -> str:
    c = set(classes)
    return 'none' if not c else (c.pop() if len(c) == 1 else 'mixed')


CLIP_NORMALISED_RANGE = (-1.85, 2.2)    # (0 - mean) / std and (1 - mean) / std of the CLIP mean / std, all channels


def check_vit_input(x, where: str = 'ViT input') -> Dict:
    """Fails LOUDLY unless x looks like a CLIP-normalised image batch (spec §15.6.3): raw [0, 1] images (min >= 0),
    uint8 ranges, or double normalisation (outside the single-normalisation bounds) raise ValueError."""
    lo, hi = float(x.min()), float(x.max())
    mean = float(x.float().mean()) if hasattr(x, 'float') else float(np.mean(x))
    stats = dict(min=lo, max=hi, mean=mean)
    a, b = CLIP_NORMALISED_RANGE
    if not (lo < -0.2 and lo >= a and hi <= b):
        raise ValueError(f'{where} is not CLIP-normalised: {stats}; expected min in [{a}, -0.2), max <= {b} '
                         f'(raw [0, 1] -> min >= 0; double normalisation -> outside the bounds)')
    return stats


def plateau_starts(phase: Sequence[int]) -> List[int]:
    """Chunks where a plateau starts after a transit (T -> P edges) of a Viterbi phase path (0 = P, 1 = T)."""
    ph = np.asarray(phase, np.int64)
    return (np.flatnonzero((ph[1:] == 0) & (ph[:-1] == 1)) + 1).astype(int).tolist()


def dp_metrics(dp) -> Dict:
    """Continuous localisation criteria (spec §15.9.4) on dp = p* - p_target (p_target = k_hat + rho' of the partner
    row mapped to the prompt): median |dp|, frac(|dp| <= 0.25), wrong plateau frac(|dp| >= 0.75), overshoot
    frac(dp > 0.25), undershoot frac(dp < -0.25), n."""
    d = np.asarray(dp, np.float64).reshape(-1)
    t = GA_PLATEAU
    if not len(d):
        return dict(dp_median=None, dp_within=None, dp_wrong=None, dp_overshoot=None, dp_undershoot=None, dp_n=0)
    a = np.abs(d)
    return dict(dp_median=float(np.median(a)), dp_within=float((a <= t['dp_tol']).mean()),
                dp_wrong=float((a >= t['dp_wrong']).mean()), dp_overshoot=float((d > t['dp_tol']).mean()),
                dp_undershoot=float((d < -t['dp_tol']).mean()), dp_n=int(len(d)))


def object_rho(track, frames: Sequence[int], phase: Sequence[int], kk: Sequence[int], joint_scale: float = 1.0,
               eps: float = 1e-6) -> np.ndarray:
    """Object-state progress reference rho_obj per chunk of a demo (spec §15.10, VALIDATION ONLY - simulator state,
    never a model input). For each Viterbi transit (chunks s..e, segment k) the window runs from the frame of chunk
    s-1 (last plateau chunk) to the frame of chunk e+1 (first chunk of the next plateau), like transit_rho; the mover is
    the object (position, m) or articulation joint (value x joint_scale; drawers: m) with the largest net
    displacement over the window; rho_obj(j) = its path length from the window start to the frame of chunk j / its
    total path length over the window. Plateau chunks 0; NaN when nothing moves in the window.     # FABLE-REVIEW
    track: WorldTrack-like (obj_pos (T, O, 3), joints (T, J)); frames (N,) logical frame of every chunk."""
    pos = np.asarray(track.obj_pos, np.float64)
    T = pos.shape[0]
    J = np.asarray(track.joints, np.float64).reshape(T, -1) * float(joint_scale)
    fr = np.clip(np.asarray(frames, np.int64), 0, T - 1)
    ph, k = np.asarray(phase), np.asarray(kk)
    n = len(ph)
    out = np.zeros(n)
    i = 0
    while i < n:
        if ph[i] != 1:
            i += 1
            continue
        s = i
        while i < n and ph[i] == 1:
            i += 1
        e = i - 1
        lo, hi = fr[max(s - 1, 0)], fr[min(e + 1, n - 1)]
        if hi <= lo:
            out[s:e + 1] = np.nan
            continue
        paths = [pos[lo:hi + 1, o] for o in range(pos.shape[1])] + [J[lo:hi + 1, q:q + 1] for q in range(J.shape[1])]
        disp = [float(np.linalg.norm(pth[-1] - pth[0])) for pth in paths]
        if not paths or max(disp) <= eps:
            out[s:e + 1] = np.nan
            continue
        pth = paths[int(np.argmax(disp))]
        cum = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pth, axis=0), axis=-1))])
        total = cum[-1]
        for j in range(s, e + 1):
            out[j] = np.clip(cum[min(max(fr[j] - lo, 0), len(cum) - 1)] / total, 0.0, 1.0) if total > eps else np.nan
    return out


def object_ref_metrics(p_star, p_self, p_obj, tol: float = 0.25) -> Dict:
    """Localiser vs the object-state reference (spec §15.10): frac(|p* - p_obj| <= tol), frac(|p_self - p_obj| <=
    tol), medians of both, sign of p* - p_obj (fractions beyond +-tol, signed median); rows with undefined p_obj are
    counted and excluded."""
    ps, pf, po = (np.asarray(x, np.float64).reshape(-1) for x in (p_star, p_self, p_obj))
    ok = np.isfinite(po)
    out = dict(obj_n=int(ok.sum()), obj_undefined=int((~ok).sum()))
    if not ok.any():
        return dict(out, obj_within_star=None, obj_within_self=None, obj_median_star=None, obj_median_self=None,
                    obj_over_star=None, obj_under_star=None, obj_signed_median_star=None)
    d_star, d_self = ps[ok] - po[ok], pf[ok] - po[ok]
    return dict(out, obj_within_star=float((np.abs(d_star) <= tol).mean()),
                obj_within_self=float((np.abs(d_self) <= tol).mean()),
                obj_median_star=float(np.median(np.abs(d_star))), obj_median_self=float(np.median(np.abs(d_self))),
                obj_over_star=float((d_star > tol).mean()), obj_under_star=float((d_star < -tol).mean()),
                obj_signed_median_star=float(np.median(d_star)))


DP_REFS = ('object', 'self')


def gate_a_plateau(stats: Dict) -> Dict:
    """v9.2 G-a (spec §15.4, localisation criteria §15.9.4). stats: K_median_{chain,combination}[_heldout],
    K_teacher_median_*, jaccard (min over pause / speed, training ranges), recall (plateau edges vs teacher boundaries,
    +-1), dp_within (min over suites / splits), dp_wrong and dp_overshoot (max), dp_median (reported). The integer
    k accuracy (k_acc) and jaccard_speed_0_5 are reported, not gated."""
    t = GA_PLATEAU

    def k_ok(suite):
        # spec §15.7: K = rest states (grasp/release pairs + 1); medians must agree on the training split AND on
        # the held-out split (Chain training demos are mostly single-skill, K = 2; held-out chains have K = 3)
        ok = True
        for sfx in ('', '_heldout'):
            a, b = stats.get(f'K_median_{suite}{sfx}'), stats.get(f'K_teacher_median_{suite}{sfx}')
            if a is None or b is None:
                continue
            ok = ok and abs(float(a) - float(b)) <= t['K_median_tol']
        return ok and stats.get(f'K_median_{suite}') is not None
    checks = dict(
        K_chain_eq_teacher=k_ok('chain'), K_combination_eq_teacher=k_ok('combination'),
        jaccard=stats.get('jaccard') is not None and stats['jaccard'] >= t['jaccard'],
        teacher_recall=stats.get('recall') is not None and stats['recall'] >= t['recall'],
        dp_within=stats.get('dp_within') is not None and stats['dp_within'] >= t['dp_within'],
        dp_wrong_plateau=stats.get('dp_wrong') is not None and stats['dp_wrong'] < t['dp_wrong_max'],
        dp_overshoot=stats.get('dp_overshoot') is not None and stats['dp_overshoot'] < t['dp_overshoot_max'])
    out = dict(passed=all(checks.values()), checks=checks, thresholds=t, dp_ref=stats.get('dp_ref', 'self'),
               reference=dict(k_acc=stats.get('k_acc'), overshoot_k=stats.get('overshoot'),
                              dp_median=stats.get('dp_median')))
    if stats.get('dp_ref') == 'object':
        out['note'] = 'dp_ref=object: simulator object-state reference, validation only (spec §15.10)'

    if stats.get('jaccard_speed_0_5') is not None:
        out['speed_0_5_jaccard'] = stats['jaccard_speed_0_5']
    return out


GA_PRIME = dict(steps=500, geo_dp_within=0.75)


def gate_a_prime(log_rows: Sequence[Dict], steps: int = GA_PRIME['steps'],
                 threshold: float = GA_PRIME['geo_dp_within']) -> Dict:
    """G-a' (spec §15.12, before Stage 1 continues): mean geo_dp_within of the training log rows of the first `steps`
    Stage 1 steps >= threshold (same transform as G-a, so the training/G-a gap must have closed). Also reports
    geo_dp_within_obj (object-state reference, logged when ksp9_data.object_sidecar is set)."""
    rows = [r for r in log_rows if r.get('step') is not None and int(r['step']) <= int(steps)]
    sel = [r for r in rows if r.get('geo_dp_within') is not None]
    wts = [float(r.get('geo_dp_within_n') or 1) for r in sel]          # §15.15: rows average sparse partner steps
    v = [float(r['geo_dp_within']) for r in sel]
    vo = [float(r['geo_dp_within_obj']) for r in rows if r.get('geo_dp_within_obj') is not None]
    val = float(np.average(v, weights=wts)) if v else None
    return dict(passed=val is not None and val >= threshold, geo_dp_within=val, n_rows=len(v),
                n_partner_steps=int(sum(wts)),
                geo_dp_within_obj=float(np.mean(vo)) if vo else None, steps=int(steps), threshold=float(threshold))


def gate_b(stats: Dict) -> Dict:
    """stats: clean, bpp_clean_2ep (percent), beta, inserted_mass, overshoot, step_time_ratio."""
    checks = dict(
        clean=(stats.get('clean') is not None and stats.get('bpp_clean_2ep') is not None
               and stats['clean'] >= stats['bpp_clean_2ep'] - GB['clean_margin_pt']),
        beta=stats.get('beta') is not None and stats['beta'] > GB['beta'],
        inserted_mass=stats.get('inserted_mass') is not None and stats['inserted_mass'] < GB['inserted_mass'],
        overshoot=stats.get('overshoot') is not None and stats['overshoot'] < GB['overshoot'],
        step_time=stats.get('step_time_ratio') is not None and stats['step_time_ratio'] <= GB['step_time_ratio'])
    out = dict(passed=all(checks.values()), checks=checks, thresholds=GB)
    if stats.get('beta') is not None and stats['beta'] <= GB['beta']:
        out['note'] = 'beta ~ 0: method-level failure (spec §8 G-b) - stop and diagnose (PE swamped by p_i? try PE scale)'
    return out


# ------------------------------------------------------------------------------------------------ report
def _fmt(x):
    if x is None:
        return 'n/a'
    if isinstance(x, float):
        return f'{x:.3f}'
    return str(x)


def write_report(out_dir, name: str, stats: Dict, gate: Optional[Dict] = None) -> Dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = dict(stats=stats, gate=gate)
    (out_dir / f'{name}.json').write_text(json.dumps(rec, indent=2, default=str) + '\n')
    lines = [f'# {name}', '', '| metric | value |', '|---|---|']
    for k, v in stats.items():
        if isinstance(v, (dict, list)):
            v = json.dumps(v, default=str)
        lines.append(f'| {k} | {_fmt(v)} |')
    if gate is not None:
        lines += ['', f"**gate passed: {gate['passed']}**", '', '| check | pass |', '|---|---|']
        lines += [f'| {k} | {v} |' for k, v in gate['checks'].items()]
        if gate.get('note'):
            lines += ['', gate['note']]
    (out_dir / f'{name}.md').write_text('\n'.join(lines) + '\n')
    return rec


__all__ = ['GA', 'GB', 'boundary_match', 'recall_precision', 'boundary_jaccard', 'map_boundaries',
           'teacher_boundary_chunks', 'k_histogram', 'inserted_attention_mass', 'gate_a', 'gate_b', 'write_report',
           'GA_PLATEAU', 'plateau_starts', 'gate_a_plateau', 'pause_excluded_jaccard', 'teacher_transit_frames',
           'classify_pauses', 'pause_trial_class', 'check_vit_input', 'CLIP_NORMALISED_RANGE', 'dp_metrics',
           'object_rho', 'object_ref_metrics', 'DP_REFS', 'GA_PRIME', 'gate_a_prime']
