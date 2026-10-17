"""KSP v10 Phase 1 gate (spec §8, runbook SSH_RUNBOOK_KSP10.md Phase 1) from collected eval_run artifacts.

`run` - one ladder / main checkpoint:
  clean / pause_long / speed_0.5  success (%) + 95 % CI (eval_run summary.json, held-out Chain, 500 episodes each)
  first_subtask                   fraction of trials whose first stage was reached (npz stage_values, phase 1)
  success_given_first             success rate among those trials
  per_task                        success per held-out task (clean)
  attn_mass_{last,mean}           attention mass by entry type (sink / chunk / event) from the ksp10 trace
                                  (eval_run --log-attention; mean over trials of ksp10_summary)
  inserted_mass                   prompt-chunk attention mass on inserted chunks (pause_long eval, --log-attention)
  step_time_ratio                 INFERENCE step time: median per-control-cycle forward of this checkpoint / of BPP
                                  R1@256 (eval_run --ksp9-time-inference, same runner, same idle GPU)
  -> gate row (ksp10.gates.gate_row): clean >= 58.0, >= 55.6, pause / speed within 3 points, ratio <= 1.25 (> 1.4
  = engineering flag). Writes OUT/k10_gate_b_<name>.json.
`ladder` - the decision rule a / b / c / d over the `run` JSONs (ksp10.gates.ladder_decision) ->
  OUT/k10_ladder.json + a markdown table (rows L1-L4 [+ any other row] + references). Row names are free text;
  rows other than L1-L4 (e.g. H_rope / H_bias, the hybrid of spec §14) are MAIN candidates like L3 / L4.

Usage:
  python tools/ksp10/k10_gate_b.py run --name L3 --out OUT --clean-eval DIR --pause-eval DIR --speed-eval DIR \
      [--infer-eval DIR --bpp-infer-eval DIR] [--train-run RUN]
  python tools/ksp10/k10_gate_b.py ladder --out OUT --row L1=OUT/k10_gate_b_L1.json ... --row L4=... \
      [--row H_rope=OUT/k10_gate_b_H_rope.json --row H_bias=OUT/k10_gate_b_H_bias.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'implementation'))

REFERENCES = {'v9.6 (ep2)': 50.0, 'BPP R1@256 ep2': 57.6, 'M0_tempo ep2': 60.0}


def summary(eval_dir: Path) -> dict:
    s = json.loads((eval_dir / 'summary.json').read_text())
    o = s.get('overall', s)
    return dict(mean=100.0 * float(o['mean']), lo=100.0 * float(o.get('lo', np.nan)),
                hi=100.0 * float(o.get('hi', np.nan)), n=int(o.get('n', o.get('trials', 0))),
                per_task={Path(k).name.replace('_demo.hdf5', ''): round(100.0 * float(v['mean']), 1)
                          for k, v in (s.get('per_task') or {}).items()})


def trials(eval_dir: Path):
    for js in sorted(eval_dir.glob('trials/*/init_*.json')):
        meta = json.loads(js.read_text())
        npz = js.with_suffix('.npz')
        yield meta, npz if npz.exists() else None


def first_subtask(eval_dir: Path) -> dict:
    """First stage reached (any control step of the policy phase) and success given it."""
    n = first = both = 0
    for meta, npz in trials(eval_dir):
        if npz is None or 'success' not in meta:
            continue
        with np.load(npz) as z:
            if 'stage_values' not in z.files or not len(z['stage_values']):
                continue
            sv = np.asarray(z['stage_values'], bool)
            ph = np.asarray(z['phase']) if 'phase' in z.files else np.ones(len(sv))
            sv = sv[ph == 1] if (ph == 1).any() else sv
        n += 1
        f = bool(sv[:, 0].any()) if sv.ndim == 2 and sv.shape[1] else False
        first += f
        both += f and bool(meta['success'])
    return dict(n=n, first_subtask=None if not n else first / n,
                success_given_first=None if not first else both / first)


def attention(eval_dir: Path) -> dict:
    last, mean, ins = [], [], []
    for meta, _ in trials(eval_dir):
        s = meta.get('ksp10_summary') or {}
        if s.get('attn_mass_last'):
            last.append([s['attn_mass_last'][k] for k in ('sink', 'chunk', 'event')])
            mean.append([s['attn_mass_mean'][k] for k in ('sink', 'chunk', 'event')])
        if s.get('inserted_mass') is not None:
            ins.append(float(s['inserted_mass']))
    f = lambda a: None if not a else dict(zip(('sink', 'chunk', 'event'), np.round(np.mean(a, 0), 5).tolist()))  # noqa: E731
    return dict(attn_mass_last=f(last), attn_mass_mean=f(mean), inserted_mass=float(np.mean(ins)) if ins else None,
                n_attn_trials=len(last))


def cmd_run(args):
    from ksp10 import gates as G
    clean, pause, speed = summary(args.clean_eval), summary(args.pause_eval), summary(args.speed_eval)
    stats = dict(name=args.name, clean=clean['mean'], clean_ci=[clean['lo'], clean['hi']], n_clean=clean['n'],
                 pause_long=pause['mean'], pause_long_ci=[pause['lo'], pause['hi']],
                 **{'speed_0.5': speed['mean'], 'speed_0.5_ci': [speed['lo'], speed['hi']]},
                 per_task=clean['per_task'], **first_subtask(args.clean_eval))
    att = attention(args.clean_eval)
    stats.update(attn_mass_last=att['attn_mass_last'], attn_mass_mean=att['attn_mass_mean'])
    pa = attention(args.pause_eval)
    stats.update(inserted_mass=pa['inserted_mass'], pause_attn_mass_last=pa['attn_mass_last'])
    if args.infer_eval and args.bpp_infer_eval:
        inf, ref = (json.loads((d / 'inference_times.json').read_text()) for d in (args.infer_eval, args.bpp_infer_eval))
        same = inf.get('gpu') == ref.get('gpu')
        stats.update(step_time_ratio=float(inf['median_s'] / ref['median_s']) if same else None,
                     infer_median_s=inf['median_s'], infer_median_s_bpp=ref['median_s'], infer_gpu=inf.get('gpu'),
                     infer_gpu_bpp=ref.get('gpu'))
    if args.train_run:
        log = args.train_run / 'ksp10_train_log.rank0.jsonl'
        if log.exists():
            rows = [json.loads(x) for x in log.read_text().splitlines() if x.strip().startswith('{')]
            st = [r['step_seconds'] for r in rows if r.get('step_seconds')]
            stats['train_step_seconds_median_report_only'] = float(np.median(st)) if st else None
    stats['gate'] = G.gate_row(stats)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f'k10_gate_b_{args.name}.json').write_text(json.dumps(stats, indent=2) + '\n')
    print(json.dumps(stats, indent=2))


def table(rows: dict) -> str:
    def f(x, nd=1):
        return '–' if x is None else f'{x:.{nd}f}'
    out = ['| row | clean | pause_long | speed_0.5 | first | success / first | step ratio |', '|---|---|---|---|---|---|---|']
    for k, r in rows.items():
        out.append(f"| {k} | {f(r.get('clean'))} [{f((r.get('clean_ci') or [None])[0])}, "
                   f"{f((r.get('clean_ci') or [None, None])[1])}] | {f(r.get('pause_long'))} | {f(r.get('speed_0.5'))} | "
                   f"{f(None if r.get('first_subtask') is None else 100 * r['first_subtask'])} | "
                   f"{f(r.get('success_given_first'), 2)} | {f(r.get('step_time_ratio'), 2)} |")
    for k, v in REFERENCES.items():
        out.append(f'| {k} | {v:.1f} | | | | | |')
    return '\n'.join(out)


def cmd_ladder(args):
    from ksp10 import gates as G
    rows = {}
    for item in args.row:
        name, path = item.split('=', 1)
        rows[name] = json.loads(Path(path).read_text())
    dec = G.ladder_decision(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    rec = dict(decision=dec, rows={k: {kk: v.get(kk) for kk in ('clean', 'clean_ci', 'pause_long', 'speed_0.5',
                                                                'first_subtask', 'success_given_first',
                                                                'step_time_ratio', 'inserted_mass', 'attn_mass_last')}
                                   for k, v in rows.items()}, table=table(rows))
    (args.out / 'k10_ladder.json').write_text(json.dumps(rec, indent=2) + '\n')
    print(rec['table'])
    print(json.dumps(dec, indent=2))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--name', required=True)
    r.add_argument('--out', type=Path, required=True)
    r.add_argument('--clean-eval', type=Path, required=True)
    r.add_argument('--pause-eval', type=Path, required=True)
    r.add_argument('--speed-eval', type=Path, required=True)
    r.add_argument('--infer-eval', type=Path)
    r.add_argument('--bpp-infer-eval', type=Path)
    r.add_argument('--train-run', type=Path)
    la = sub.add_parser('ladder')
    la.add_argument('--out', type=Path, required=True)
    la.add_argument('--row', action='append', required=True, help='NAME=k10_gate_b_<name>.json (L1..L4, or any name, e.g. H_rope / H_bias)')
    args = ap.parse_args(argv)
    (cmd_run if args.cmd == 'run' else cmd_ladder)(args)


if __name__ == '__main__':
    main()
