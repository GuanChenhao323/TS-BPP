"""KSP v11 gate row (runbook SSH_RUNBOOK_KSP10.md Phase 1e: Phase 1 screen, Phase 2 main runs, Phase 3 ablations) from
collected eval_run artifacts: the ksp10 gate row (tools/ksp10/k10_gate_b.py `run`, reused through importlib; ksp10.gates
.gate_row) + the slow pathway.

`run` - one checkpoint:
  clean / P2 / pause_long / speed_0.5   success (%) + 95 % CI (eval_run summary.json, 500 episodes each). Only
                                        --clean-eval is required (Phase 1 has no speed_0.5 cell, Phase 3 is clean + P2);
                                        a missing cell is None and gate_row's tempo check is then None
  P2 recovery                           RSR + triggered / applied (summary.json `perturbation`)
  first_subtask, success_given_first, per_task, attn_mass_{last,mean} (ksp10_summary), inserted_mass (pause_long),
  step_time_ratio (--infer-eval / --bpp-infer-eval inference_times.json, same GPU)    exactly as k10_gate_b
  extra evals                           --extra-eval NAME=DIR (e.g. d2b_farthest, d2b_nearest): success + CI + slow
                                        pathway
  slow pathway (per eval; mean over the trial jsons' ksp11_summary = ksp11.trace.trace_summary11): calls, n_candidates,
      n_transit, n_events, budget_fraction (fraction of trials with 7 x 7 budget pooling), gates_first / gates_last /
      gates_mean (tanh a_1, tanh a_2), count / g / kappa / kappa_last / attention mass by kind (incl. random), event vs
      random summaries, wrist kappa, m statistics, inserted-candidate statistics (transformed prompts), the ksp11_kf
      block records (events detected / packed, src_map identity)
  train log (--train-run RUN: RUN/ksp11_train_log.rank0.jsonl, ksp11.policy diagnostics on logged steps): the first /
      last / every-10 %-of-steps values of a_1, a_2 (before tanh), gamma_1, gamma_2, g / kappa / attention mass by kind;
      per window (since the previous point) the budget fraction, step_seconds and the slow-path step-time split
  -> gate row (ksp10.gates.gate_row) + the runbook's Phase 1 reading and Phase 2 stop rule (`reading`).
  Writes OUT/k11_gate_b_<name>.json and OUT/k11_gate_b_<name>.md; prints the markdown block (gate row + slow pathway).
`table` - several run JSONs (k11_gate_b rows, or k10_gate_b rows) -> one markdown table (clean / P2 / pause / speed /
  extra evals / gates / g by kind / step ratio) + reference rows (--refs; default the 2-ep Chain references).

Usage:
  python tools/ksp11/k11_gate_b.py run --name V11 --out OUT --clean-eval DIR [--p2-eval DIR] [--pause-eval DIR] \
      [--speed-eval DIR] [--extra-eval NAME=DIR ...] [--infer-eval DIR --bpp-infer-eval DIR] [--train-run RUN]
  python tools/ksp11/k11_gate_b.py table [--out OUT] --row V11=OUT/k11_gate_b_V11.json \
      [--row L2=AUD/k10_P1/gate/k10_gate_b_L2.json ...] [--refs chain_ep2|chain_ep7|comb_ep13|none]
Pure numpy + json (no torch). Choices made by Opus (C2) are marked FABLE-REVIEW.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO / 'implementation') not in sys.path:
    sys.path.insert(0, str(REPO / 'implementation'))

from ksp11.trace import KIND_NAMES  # noqa: E402  (pure numpy: the 7 candidate kinds of trace_summary11)

EVENT_KINDS = ('grasp', 'release', 'transit_start', 'transit_end')     # FABLE-REVIEW: "event" kinds vs `random`
KIND_SHORT = dict(grasp='grasp', release='rel', transit_start='t_start', transit_end='t_end', first='first',
                  last='last', random='rand')
TRAIN_LOG = 'ksp11_train_log.rank0.jsonl'
TRAIN_POINTS = tuple(i / 10 for i in range(11))  # first, every 10 % of the logged step range, last
# FABLE-REVIEW: point value = the logged row nearest the point's step; window = rows after the previous point
TRAIN_POINT_KEYS = (('ksp11_a_1', 'ksp11_a_2', 'ksp11_gamma_1', 'ksp11_gamma_2', 'ksp11_C', 'ksp11_C_wrist',
                     'ksp11_tokens', 'ksp11_n_transit', 'ksp11_n_events', 'loss')
                    + tuple(f'ksp11_{q}_{k}' for q in ('g', 'kappa', 'attn') for k in KIND_NAMES))
TRAIN_WINDOW_KEYS = ('step_seconds', 't_fwd', 't_bwd_prev', 'ksp11_t_phi', 'ksp11_t_matcher', 'ksp11_t_readout')
CONDITIONS = (('clean', 'clean_eval'), ('P2', 'p2_eval'), ('pause_long', 'pause_eval'), ('speed_0.5', 'speed_eval'))
# runbook Phase 1e: Phase 1 reading (for the report, not a stop rule) and the Phase 2 stop rule
READING = dict(helps_clean=59.2, helps_p2=23.0, below=55.2, gate_on=0.2)
# Reference rows of `table` (success %, held-out Chain / Combination, 500 episodes each). chain_ep2: results/
# K10_P1_ladder.md + K10_P1b_recovery.md (ws6 x 100, epoch-2 EMA); chain_ep7 / comb_ep13: the runbook's full-schedule
# bars (Phase 1e: K10_P1d_spatial.md, K11_P0_comb_baseline.md)
REFERENCE_SETS = {
    'chain_ep2': [('L2 2 ep', {'clean': 61.2, 'P2': 20.6, 'pause_long': 61.0, 'speed_0.5': 59.8}),
                  # FABLE-REVIEW: M0_tempo / BPP pause_long + speed_0.5 from K10_P1_ladder.md (C2 brief: clean / P2)
                  ('M0_tempo 2 ep', {'clean': 60.0, 'P2': 18.6, 'pause_long': 58.6, 'speed_0.5': 59.4}),
                  ('BPP R1@256 2 ep', {'clean': 57.6, 'P2': 17.6, 'pause_long': 46.0, 'speed_0.5': 48.2})],
    'chain_ep7': [('L2 7 ep', {'clean': 81.6, 'P2': 22.2}), ('BPP R1@256 7 ep', {'clean': 81.8}),
                  ('M0_tempo 7 ep', {'clean': 79.4})],
    'comb_ep13': [('L2 13 ep (Comb)', {'clean': 66.4}), ('BPP R1@256 13 ep (Comb)', {'clean': 61.4}),
                  ('M0_tempo 13 ep (Comb)', {'clean': 73.0})],
    'none': [],
}


def _k10():
    """tools/ksp10/k10_gate_b.py as a module (its summary / trials / first_subtask / attention are reused)."""
    mod = sys.modules.get('k10_gate_b_for_k11')
    if mod is None:
        spec = importlib.util.spec_from_file_location('k10_gate_b_for_k11', REPO / 'tools' / 'ksp10' / 'k10_gate_b.py')
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sys.modules['k10_gate_b_for_k11'] = mod
    return mod


# ------------------------------------------------------------------------------------------------ helpers
def _num(x) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def _mean(values, nd: int = 5) -> Optional[float]:
    v = [x for x in (_num(y) for y in values) if x is not None]
    return round(float(np.mean(v)), nd) if v else None


def _median(values, nd: int = 5) -> Optional[float]:
    v = [x for x in (_num(y) for y in values) if x is not None]
    return round(float(np.median(v)), nd) if v else None


def _mean_by_kind(dicts) -> Dict[str, Optional[float]]:
    """[{kind: value or None}] -> {kind: mean over the trials that have that kind}."""
    dicts = [d for d in dicts if isinstance(d, dict)]
    return {k: _mean(d.get(k) for d in dicts) for k in KIND_NAMES}


def _group(by_kind: Optional[dict], kinds, how: str = 'mean') -> Optional[float]:
    if not by_kind:
        return None
    v = [_num(by_kind.get(k)) for k in kinds]
    v = [x for x in v if x is not None]
    if not v:
        return None
    return round(float(np.sum(v) if how == 'sum' else np.mean(v)), 5)


def eval_summary(eval_dir: Path) -> dict:
    """k10_gate_b.summary (overall mean / CI / n / per task) + the P2 recovery block when summary.json has it."""
    s = json.loads((eval_dir / 'summary.json').read_text())
    try:
        out = _k10().summary(eval_dir)
    except KeyError:
        # k10_gate_b.summary reads per_task[t]['mean'], but eval_run writes {'trials': 0} for a task without any
        # applicable trial (e.g. a prompt transform not applicable to its prompts): the same record, such tasks skipped
        o = s.get('overall', s)
        out = dict(mean=100.0 * float(o['mean']), lo=100.0 * float(o.get('lo', np.nan)),
                   hi=100.0 * float(o.get('hi', np.nan)), n=int(o.get('n', o.get('trials', 0))),
                   per_task={Path(k).name.replace('_demo.hdf5', ''): round(100.0 * float(v['mean']), 1)
                             for k, v in (s.get('per_task') or {}).items() if 'mean' in v})
    pert = s.get('perturbation')
    if pert:                                     # FABLE-REVIEW: RSR + triggered / applied reported with P2 (as K10_P1b)
        rsr = pert.get('RSR') or {}
        out['perturbation'] = dict(triggered=pert.get('triggered'), applied=pert.get('applied'),
                                   RSR=None if not rsr else 100.0 * float(rsr.get('mean', np.nan)),
                                   RSR_ci=None if not rsr else [100.0 * float(rsr.get('lo', np.nan)),
                                                                100.0 * float(rsr.get('hi', np.nan))])
    return out


# ------------------------------------------------------------------------------------------------ slow pathway
def slow_stats(eval_dir: Path) -> dict:
    """Means over the trial jsons' ksp11_summary (trials with at least one slow-path call) + the ksp11_kf records."""
    rows, kf = [], []
    for meta, _ in _k10().trials(eval_dir):
        s = meta.get('ksp11_summary')
        if isinstance(s, dict) and s.get('calls'):
            rows.append(s)
        if isinstance(meta.get('ksp11_kf'), dict):
            kf.append(meta['ksp11_kf'])
    out = dict(n_trials=len(rows))
    if kf:
        out['kf_block'] = dict(n_trials=len(kf), n_events=_mean(r.get('n_events') for r in kf),
                               n_packed=_mean(r.get('n_packed') for r in kf),
                               src_map_identity_fraction=_mean(r.get('src_map_identity') for r in kf
                                                               if r.get('src_map_identity') is not None))
    if not rows:
        return out
    gf = np.asarray([r['gates_first'] for r in rows], np.float64)
    gl = np.asarray([r['gates_last'] for r in rows], np.float64)
    out.update(calls=_mean(r.get('calls') for r in rows), n_candidates=_mean(r.get('n_candidates') for r in rows),
               n_transit=_mean(r.get('n_transit') for r in rows), n_events=_mean(r.get('n_events') for r in rows),
               budget_fraction=round(float(np.mean([bool(r.get('budget')) for r in rows])), 4),
               gates_first_mean=[round(float(x), 6) for x in gf.mean(0)],
               gates_last_mean=[round(float(x), 6) for x in gl.mean(0)],
               # FABLE-REVIEW: gates_mean = the mean over trials of the LAST call's (tanh a_1, tanh a_2); a checkpoint's
               # gates are constants at evaluation, gates_spread (max |last - first|) is the sanity check
               gates_mean=[round(float(x), 6) for x in gl.mean(0)],
               gates_spread=round(float(np.abs(gl - gf).max()), 6),
               count_by_kind=_mean_by_kind(r.get('count_by_kind') for r in rows),
               g_by_kind=_mean_by_kind(r.get('g_by_kind') for r in rows))
    for key in ('kappa_by_kind', 'kappa_last_by_kind', 'attn_mass_by_kind'):
        if any(r.get(key) for r in rows):
            out[key] = _mean_by_kind(r.get(key) for r in rows)
    for key in ('kappa_wrist_mean', 'm_std_over_calls', 'm_step_median'):
        if any(r.get(key) is not None for r in rows):
            out[key] = _mean(r.get(key) for r in rows)
    # event kinds vs the random controls (spec §4.5 figure 1): per trial the mean g / kappa over the event kinds present
    # (attention: the summed mass), then the mean over trials
    out['g_event'] = _mean(_group(r.get('g_by_kind'), EVENT_KINDS) for r in rows)
    out['g_random'] = _mean((r.get('g_by_kind') or {}).get('random') for r in rows)
    if 'kappa_by_kind' in out:
        out['kappa_event'] = _mean(_group(r.get('kappa_by_kind'), EVENT_KINDS) for r in rows)
        out['kappa_random'] = _mean((r.get('kappa_by_kind') or {}).get('random') for r in rows)
    if 'attn_mass_by_kind' in out:
        out['attn_event'] = _mean(_group(r.get('attn_mass_by_kind'), EVENT_KINDS, 'sum') for r in rows)
        out['attn_random'] = _mean((r.get('attn_mass_by_kind') or {}).get('random') for r in rows)
    ins = [r for r in rows if r.get('n_inserted_candidates') is not None]
    if ins:
        out['inserted'] = dict(n_trials=len(ins), n_inserted_candidates=_mean(r['n_inserted_candidates'] for r in ins),
                               g_inserted=_mean(r.get('g_inserted') for r in ins),
                               g_not_inserted=_mean(r.get('g_not_inserted') for r in ins),
                               kappa_inserted=_mean(r.get('kappa_inserted') for r in ins))
    return out


# ------------------------------------------------------------------------------------------------ train log
def train_log_rows(run_dir: Path) -> List[dict]:
    log = run_dir / TRAIN_LOG
    if not log.exists():
        return []
    rows = []
    for line in log.read_text().splitlines():
        line = line.strip()
        if line.startswith('{'):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    rows = [r for r in rows if r.get('step') is not None and r.get('ksp11_a_1') is not None]
    return sorted(rows, key=lambda r: int(r['step']))


def train_trajectory(run_dir: Path) -> dict:
    """First / every 10 % / last of the logged ksp11 rows (see the module docstring)."""
    rows = train_log_rows(run_dir)
    out = dict(path=str(run_dir / TRAIN_LOG), n_rows=len(rows))
    if not rows:
        return out
    steps = np.asarray([int(r['step']) for r in rows], np.int64)
    s0, s1 = int(steps[0]), int(steps[-1])
    points, prev = [], None
    for f in TRAIN_POINTS:
        target = s0 + f * (s1 - s0)
        j = int(np.argmin(np.abs(steps - target)))
        lo = -np.inf if prev is None else prev
        win = [r for r, s in zip(rows, steps) if lo < s <= target]
        p = dict(frac=f, step=int(steps[j]),
                 **{k: rows[j].get(k) for k in TRAIN_POINT_KEYS if rows[j].get(k) is not None},
                 n_window=len(win), budget_fraction=_mean(r.get('ksp11_budget') for r in win))
        for k in TRAIN_WINDOW_KEYS:
            v = _median(r.get(k) for r in win)
            if v is not None:
                p[f'{k}_median'] = v
        points.append(p)
        prev = target
    out.update(first_step=s0, last_step=s1, points=points,
               budget_fraction=_mean(r.get('ksp11_budget') for r in rows),
               **{f'{k}_median': _median(r.get(k) for r in rows) for k in TRAIN_WINDOW_KEYS})
    return out


# ------------------------------------------------------------------------------------------------ reading
def reading(stats: dict) -> dict:
    """Runbook Phase 1e: the Phase 1 reading (for the report, not a stop rule) and the Phase 2 stop rule (epoch-2
    clean < 55.2 AND both gates > 0.2 in magnitude: the path switched on and hurt).                   # FABLE-REVIEW"""
    c, p2, g = stats.get('clean'), stats.get('P2'), stats.get('gates')
    gates_on = None if not g else bool(all(abs(float(x)) > READING['gate_on'] for x in g))
    helps = None if c is None or p2 is None else bool(c >= READING['helps_clean'] and p2 >= READING['helps_p2'])
    return dict(helps=helps,
                neutral=None if c is None else bool(READING['below'] <= c < READING['helps_clean']),
                below=None if c is None else bool(c < READING['below']), gates_on=gates_on,
                phase2_stop=None if c is None or gates_on is None else bool(c < READING['below'] and gates_on),
                thresholds=dict(READING))


# ------------------------------------------------------------------------------------------------ run
def cmd_run(args) -> dict:
    k10 = _k10()
    from ksp10 import gates as G
    evals = {name: getattr(args, attr) for name, attr in CONDITIONS if getattr(args, attr) is not None}
    for item in args.extra_eval or []:
        name, path = item.split('=', 1)
        if name in evals:
            raise ValueError(f'--extra-eval {name} clashes with a standard condition')
        evals[name] = Path(path)
    stats = dict(name=args.name, evals={k: str(v) for k, v in evals.items()})
    for name, d in evals.items():
        s = eval_summary(d)
        stats[name] = s['mean']
        stats[f'{name}_ci'] = [s['lo'], s['hi']]
        stats[f'n_{name}'] = s['n']
        if name == 'clean':
            stats['per_task'] = s['per_task']
        if s.get('perturbation'):
            stats[f'{name}_perturbation'] = s['perturbation']
    for name, _ in CONDITIONS:                           # absent cells are None (gate_row / table read them)
        stats.setdefault(name, None)
    stats['extra_evals'] = [k for k in evals if k not in dict(CONDITIONS)]
    stats.update(k10.first_subtask(args.clean_eval))
    att = k10.attention(args.clean_eval)
    stats.update(attn_mass_last=att['attn_mass_last'], attn_mass_mean=att['attn_mass_mean'])
    if args.pause_eval is not None:
        pa = k10.attention(args.pause_eval)
        stats.update(inserted_mass=pa['inserted_mass'], pause_attn_mass_last=pa['attn_mass_last'])
    if args.infer_eval and args.bpp_infer_eval:
        inf, ref = (json.loads((d / 'inference_times.json').read_text())
                    for d in (args.infer_eval, args.bpp_infer_eval))
        same = inf.get('gpu') == ref.get('gpu')
        stats.update(step_time_ratio=float(inf['median_s'] / ref['median_s']) if same else None,
                     infer_median_s=inf['median_s'], infer_median_s_bpp=ref['median_s'], infer_gpu=inf.get('gpu'),
                     infer_gpu_bpp=ref.get('gpu'))
    stats.setdefault('step_time_ratio', None)
    slow = {name: slow_stats(d) for name, d in evals.items()}
    stats['slow_pathway'] = slow
    main = slow.get('clean') or {}
    stats.update(gates=main.get('gates_mean'), g_by_kind=main.get('g_by_kind'), kappa_by_kind=main.get('kappa_by_kind'),
                 attn_mass_by_kind=main.get('attn_mass_by_kind'), budget_fraction=main.get('budget_fraction'))
    if args.train_run:
        traj = train_trajectory(args.train_run)
        stats['train_log'] = traj
        stats['train_step_seconds_median_report_only'] = traj.get('step_seconds_median')
    stats['gate'] = G.gate_row(stats)
    stats['reading'] = reading(stats)
    md = run_markdown(stats)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f'k11_gate_b_{args.name}.json').write_text(json.dumps(stats, indent=2) + '\n')
    (args.out / f'k11_gate_b_{args.name}.md').write_text(md + '\n')
    print(md)
    print(f"\n(full record: {args.out / f'k11_gate_b_{args.name}.json'})")
    return stats


# ------------------------------------------------------------------------------------------------ markdown
def f(x, nd: int = 1) -> str:
    v = _num(x)
    return '–' if v is None else f'{v:.{nd}f}'


def yn(x) -> str:
    return '–' if x is None else ('yes' if x else 'no')


def pair(xs, nd: int = 4) -> str:
    return '–' if not xs else ' / '.join(f(x, nd) for x in xs)


def cell(row: dict, key: str) -> str:
    ci = row.get(f'{key}_ci')
    if row.get(key) is None:
        return '–'
    if ci and len(ci) == 2 and all(_num(c) is not None for c in ci):
        return f'{f(row[key])} [{f(ci[0])}, {f(ci[1])}]'
    return f(row[key])


def run_markdown(s: dict) -> str:
    gate, rd = s['gate'], s['reading']
    first = None if s.get('first_subtask') is None else 100 * s['first_subtask']
    lines = [f"### k11 gate row — {s['name']}",
             '| row | clean [95 % CI] | P2 | pause_long | speed_0.5 | first sub-task | success \\| first | '
             'step ratio |', '|---|---|---|---|---|---|---|---|',
             f"| {s['name']} | {cell(s, 'clean')} | {cell(s, 'P2')} | {f(s.get('pause_long'))} | "
             f"{f(s.get('speed_0.5'))} | {f(first)} | {f(s.get('success_given_first'), 2)} | "
             f"{f(s.get('step_time_ratio'), 2)} |", '']
    th = gate['thresholds']
    lines.append(f"gate (ksp10.gates.gate_row): clean ≥ {th['pass_line']}: {yn(gate['clean_ge_pass_line'])} · "
                 f"clean ≥ {th['floor']}: {yn(gate['clean_ge_floor'])} · pause / speed within {th['tempo_tol']}: "
                 f"{yn(gate['tempo_within_3'])} · step ratio ≤ {th['step_ratio_max']}: {yn(gate['step_time_ok'])} "
                 f"(> {th['step_ratio_flag']} flag: {yn(gate['step_time_engineering_flag'])})")
    t = rd['thresholds']
    lines.append(f"reading (runbook Phase 1e): helps (clean ≥ {t['helps_clean']} and P2 ≥ {t['helps_p2']}): "
                 f"{yn(rd['helps'])} · neutral [{t['below']}, {t['helps_clean']}): {yn(rd['neutral'])} · below "
                 f"{t['below']}: {yn(rd['below'])} · gates on (both |γ| > {t['gate_on']}): {yn(rd['gates_on'])} · "
                 f"Phase 2 stop rule: {yn(rd['phase2_stop'])}")
    for name in s.get('evals', {}):
        pert = s.get(f'{name}_perturbation')
        if pert:
            ci = pert.get('RSR_ci') or [None, None]
            lines.append(f"{name} recovery: RSR {f(pert.get('RSR'))} [{f(ci[0])}, {f(ci[1])}], triggered / applied "
                         f"{pert.get('triggered')} / {pert.get('applied')}")
    if s.get('extra_evals'):
        lines.append('extra evals: ' + ' · '.join(f"{k} {cell(s, k)}" for k in s['extra_evals']))
    if s.get('inserted_mass') is not None:
        lines.append(f"pause_long inserted-chunk attention mass (ksp10): {f(s['inserted_mass'], 4)}")
    slow = s.get('slow_pathway') or {}
    lines += ['', '#### slow pathway (mean over the trial jsons\' ksp11_summary)',
              '| eval | trials | calls | C | n_transit | n_events | budget frac | γ1 = tanh a_1 | γ2 = tanh a_2 | '
              'g event / random | κ event / random | attn event / random |',
              '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for name, st in slow.items():
        if not st.get('n_trials'):
            lines.append(f'| {name} | 0 | – | – | – | – | – | – | – | – | – | – |')
            continue
        g = st.get('gates_mean') or [None, None]
        lines.append(f"| {name} | {st['n_trials']} | {f(st.get('calls'))} | {f(st.get('n_candidates'))} | "
                     f"{f(st.get('n_transit'), 2)} | {f(st.get('n_events'), 2)} | {f(st.get('budget_fraction'), 3)} | "
                     f"{f(g[0], 4)} | {f(g[1], 4)} | {f(st.get('g_event'), 3)} / {f(st.get('g_random'), 3)} | "
                     f"{f(st.get('kappa_event'), 3)} / {f(st.get('kappa_random'), 3)} | "
                     f"{f(st.get('attn_event'), 3)} / {f(st.get('attn_random'), 3)} |")
    for name, st in slow.items():
        if not st.get('n_trials'):
            continue
        lines += ['', f'by kind ({name}): n / trial · g · κ · κ last call · attention mass',
                  '| kind | n / trial | g | κ | κ last | attn mass |', '|---|---|---|---|---|---|']
        fields = ('count_by_kind', 'g_by_kind', 'kappa_by_kind', 'kappa_last_by_kind', 'attn_mass_by_kind')
        for k in KIND_NAMES:
            by = {q: (st.get(q) or {}).get(k) for q in fields}
            lines.append(f"| {k} | {f(by['count_by_kind'], 2)} | {f(by['g_by_kind'], 4)} | "
                         f"{f(by['kappa_by_kind'], 4)} | {f(by['kappa_last_by_kind'], 4)} | "
                         f"{f(by['attn_mass_by_kind'], 4)} |")
        break                                                   # per-kind detail of the first eval (clean) only
    for name, st in slow.items():                               # transformed prompts (pause_long): inserted chunks
        ins = st.get('inserted')
        if ins:
            lines.append(f"inserted candidates ({name}): {f(ins.get('n_inserted_candidates'), 2)} / trial, g "
                         f"{f(ins.get('g_inserted'), 4)} vs {f(ins.get('g_not_inserted'), 4)} not inserted, κ "
                         f"{f(ins.get('kappa_inserted'), 4)}")
    tl = s.get('train_log')
    if tl is not None:
        lines += ['', f"#### train log ({tl['path']}; {tl['n_rows']} logged rows; point = nearest logged step, window "
                      '= since the previous point)']
        if tl.get('points'):
            lines += ['| point | step | a_1 | a_2 | γ1 | γ2 | g event / random | κ event / random | budget frac | '
                      'step s |', '|---|---|---|---|---|---|---|---|---|---|']
            for p in tl['points']:
                ge = _group({k: p.get(f'ksp11_g_{k}') for k in EVENT_KINDS}, EVENT_KINDS)
                ke = _group({k: p.get(f'ksp11_kappa_{k}') for k in EVENT_KINDS}, EVENT_KINDS)
                lab = 'first' if p['frac'] == 0 else ('last' if p['frac'] == 1 else f"{int(round(100 * p['frac']))} %")
                lines.append(f"| {lab} | {p['step']} | {f(p.get('ksp11_a_1'), 4)} | {f(p.get('ksp11_a_2'), 4)} | "
                             f"{f(p.get('ksp11_gamma_1'), 4)} | {f(p.get('ksp11_gamma_2'), 4)} | {f(ge, 3)} / "
                             f"{f(p.get('ksp11_g_random'), 3)} | {f(ke, 3)} / {f(p.get('ksp11_kappa_random'), 3)} | "
                             f"{f(p.get('budget_fraction'), 3)} | {f(p.get('step_seconds_median'), 3)} |")
    return '\n'.join(lines)


# ------------------------------------------------------------------------------------------------ table
def table_markdown(rows: Dict[str, dict], refs: str = 'chain_ep2') -> str:
    extras = []
    for r in rows.values():
        for k in r.get('extra_evals') or []:
            if k not in extras:
                extras.append(k)
    head = ['row', 'clean [95 % CI]', 'P2', 'pause_long', 'speed_0.5', *extras, 'γ1 / γ2',
            'g by kind (' + ' / '.join(KIND_SHORT[k] for k in KIND_NAMES) + ')', 'step ratio']
    out = ['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)]
    for name, r in rows.items():
        p2 = r.get('P2', r.get('p2'))
        g = r.get('g_by_kind')
        gk = '–' if not g else ' / '.join(f(g.get(k), 3) for k in KIND_NAMES)
        vals = [name, cell(r, 'clean'), f(p2), f(r.get('pause_long')), f(r.get('speed_0.5')),
                *[cell(r, k) for k in extras], pair(r.get('gates')), gk, f(r.get('step_time_ratio'), 2)]
        out.append('| ' + ' | '.join(vals) + ' |')
    for name, r in REFERENCE_SETS[refs]:
        vals = [f'ref: {name}', f(r.get('clean')), f(r.get('P2')), f(r.get('pause_long')), f(r.get('speed_0.5')),
                *['' for _ in extras], '', '', '']
        out.append('| ' + ' | '.join(vals) + ' |')
    return '\n'.join(out)


def cmd_table(args) -> str:
    rows = {}
    for item in args.row:
        name, path = item.split('=', 1)
        rows[name] = json.loads(Path(path).read_text())
    md = table_markdown(rows, args.refs)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / 'k11_gate_b_table.md').write_text(md + '\n')
        keep = ('clean', 'clean_ci', 'P2', 'P2_ci', 'pause_long', 'speed_0.5', 'gates', 'g_by_kind', 'kappa_by_kind',
                'budget_fraction', 'step_time_ratio', 'extra_evals')
        rec = dict(refs=args.refs, references=REFERENCE_SETS[args.refs], table=md,
                   rows={k: {kk: v.get(kk) for kk in keep + tuple(v.get('extra_evals') or ())}
                         for k, v in rows.items()})
        (args.out / 'k11_gate_b_table.json').write_text(json.dumps(rec, indent=2) + '\n')
    print(md)
    return md


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run', help='one checkpoint: the k10 gate row + the slow pathway')
    r.add_argument('--name', required=True)
    r.add_argument('--out', type=Path, required=True)
    r.add_argument('--clean-eval', type=Path, required=True)
    r.add_argument('--p2-eval', type=Path)
    r.add_argument('--pause-eval', type=Path)          # FABLE-REVIEW: optional (k10: required); Phase 3 = clean + P2
    r.add_argument('--speed-eval', type=Path)          # FABLE-REVIEW: optional (k10: required); none in Phase 1
    r.add_argument('--extra-eval', action='append',    # FABLE-REVIEW: spec §4.4 rows add D2b farthest
                   help='NAME=DIR (repeatable), e.g. d2b_farthest=EVAL_DIR')
    r.add_argument('--infer-eval', type=Path)
    r.add_argument('--bpp-infer-eval', type=Path)
    r.add_argument('--train-run', type=Path, help='the training run (RUN/ksp11_train_log.rank0.jsonl)')
    t = sub.add_parser('table', help='several run JSONs -> one markdown table + reference rows')
    t.add_argument('--out', type=Path)
    t.add_argument('--row', action='append', required=True, help='NAME=k11_gate_b_<name>.json (or a k10_gate_b row)')
    t.add_argument('--refs', choices=sorted(REFERENCE_SETS), default='chain_ep2')        # FABLE-REVIEW: 3 sets
    args = ap.parse_args(argv)
    for item in (getattr(args, 'extra_eval', None) or []) + (getattr(args, 'row', None) or []):
        if '=' not in item:
            ap.error(f'{item!r}: expected NAME=PATH')
    (cmd_run if args.cmd == 'run' else cmd_table)(args)


if __name__ == '__main__':
    main()
