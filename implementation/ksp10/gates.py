"""KSP v10 gate logic (numpy-free, pure): the per-run gate row and the Phase 1 ladder decision rule
(spec §8, runbook SSH_RUNBOOK_KSP10.md Phase 1). Thresholds are the runbook's; nothing is tuned here.

References (official 7-epoch schedule, ws6, epoch-2 EMA, held-out Chain clean, P2d): BPP R1@256 57.6 %, M0_tempo
60.0 % -> pass line 58.0 % (M0_tempo - 2), floor 55.6 % (BPP R1@256 - 2); best-case fallback 54.0 %.
"""

from __future__ import annotations

from typing import Dict, Optional

PASS_LINE = 58.0          # M0_tempo@2ep - 2
FLOOR = 55.6              # BPP R1@256@2ep - 2
FALLBACK = 54.0           # decision c / d boundary
TEMPO_TOL = 3.0           # pause_long / speed_0.5 within 3 points of clean
STEP_RATIO_MAX = 1.25     # inference step time vs BPP R1@256 (idle GPU)
STEP_RATIO_FLAG = 1.4     # > 1.4 = engineering flag (not a method failure)
LADDER = ('L1', 'L2', 'L3', 'L4')
MAIN_CANDIDATES = ('L3', 'L4')   # + every row not in LADDER (free names, e.g. H_rope / H_bias: hybrid, spec §14)


def is_main_candidate(name: str) -> bool:
    return name in MAIN_CANDIDATES or name not in LADDER


def tempo_ok(row: dict) -> Optional[bool]:
    c, p, s = row.get('clean'), row.get('pause_long'), row.get('speed_0.5')
    if c is None or p is None or s is None:
        return None
    return bool(c - p <= TEMPO_TOL and c - s <= TEMPO_TOL)


def gate_row(row: dict) -> dict:
    """row: clean / pause_long / speed_0.5 success (%), step_time_ratio -> checks."""
    c = row.get('clean')
    r = row.get('step_time_ratio')
    return dict(clean_ge_pass_line=None if c is None else bool(c >= PASS_LINE),
                clean_ge_floor=None if c is None else bool(c >= FLOOR),
                tempo_within_3=tempo_ok(row),
                step_time_ok=None if r is None else bool(r <= STEP_RATIO_MAX),
                step_time_engineering_flag=None if r is None else bool(r > STEP_RATIO_FLAG),
                thresholds=dict(pass_line=PASS_LINE, floor=FLOOR, tempo_tol=TEMPO_TOL, step_ratio_max=STEP_RATIO_MAX,
                                step_ratio_flag=STEP_RATIO_FLAG))


def ladder_decision(rows: Dict[str, dict]) -> dict:
    """rows {L1..L4 [+ any other name, e.g. H_rope / H_bias]: {clean, pause_long, speed_0.5, ...}}
    -> dict(rule a|b|c|d, main, best, start_phase2, reason). Rows outside L1-L4 are treated like L3 / L4.
    a: L3 / L4 / extra row clean >= 58.0 -> MAIN = the highest of those that pass; start Phase 2.
    b: only L2 >= 58.0 -> MAIN = L2; start Phase 2.
    c: none >= 58.0 (of the rules a / b), best >= 54.0 -> report, no Phase 2, Fable decides (tempo_ok reported).
    d: best < 54.0 -> STOP."""
    clean = {k: r.get('clean') for k, r in rows.items() if r.get('clean') is not None}
    if not clean:
        raise ValueError('no ladder results')
    best = max(clean, key=clean.get)
    passing34 = [k for k in clean if is_main_candidate(k) and clean[k] >= PASS_LINE]
    if passing34:
        main = max(passing34, key=clean.get)
        return dict(rule='a', main=main, best=best, start_phase2=True, tempo_ok=tempo_ok(rows[main]),
                    reason=f'{main} clean {clean[main]:.1f} >= {PASS_LINE}')
    if clean.get('L2') is not None and clean['L2'] >= PASS_LINE:
        return dict(rule='b', main='L2', best=best, start_phase2=True, tempo_ok=tempo_ok(rows['L2']),
                    reason=f'only L2 >= {PASS_LINE} ({clean["L2"]:.1f}); A becomes an ablation')
    if clean[best] >= FALLBACK:
        return dict(rule='c', main=None, best=best, start_phase2=False, tempo_ok=tempo_ok(rows[best]),
                    reason=f'none >= {PASS_LINE}; best {best} {clean[best]:.1f} >= {FALLBACK}: report, Fable decides')
    return dict(rule='d', main=None, best=best, start_phase2=False, tempo_ok=tempo_ok(rows[best]),
                reason=f'best {best} {clean[best]:.1f} < {FALLBACK}: STOP and report')


__all__ = ['PASS_LINE', 'FLOOR', 'FALLBACK', 'TEMPO_TOL', 'STEP_RATIO_MAX', 'STEP_RATIO_FLAG', 'LADDER',
           'MAIN_CANDIDATES', 'is_main_candidate', 'tempo_ok', 'gate_row', 'ladder_decision']
