#!/usr/bin/env python3
"""Recovery rate vs progress at the perturbation (spec §16.2.5, paper figure 2) from P1-P4 perturbation evaluations.

For every trial whose perturbation TRIGGERED: x = progress at the perturbation and y = final success (recovered).
  v9 / v10 (ksp9 / ksp10 trials): x = p_t at the perturbation step / (K - 1) (eval_run meta ksp10_p_at_perturbation /
                    ksp10_K, else ksp9_p_at_perturbation / ksp9_K) - the
                    policy's own task coordinate, in [0, 1];
  BPP / any policy: x = time at the perturbation = trigger_step / prompt demo length (steps) - the time index BPP's
                    absolute PE uses.
Both are written for v9 trials (the time view lets the two curves share an axis). Rates per bin (default 5 bins)
with Wilson 95 % intervals, per perturbation kind and pooled.

usage: k9_recovery_curve.py --eval-dir NAME=DIR [--eval-dir ...] --out OUT [--bins 5] [--name recovery_curve]
Writes OUT/<name>.json (figure data) and prints a summary.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return None, None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(c - h), float(c + h)


def trial_points(meta: dict):
    """-> dict(kind, success, progress (v9) or None, time_frac) or None (not triggered)."""
    pert = meta.get('perturbation') or {}
    if not pert.get('triggered') or pert.get('trigger_step') is None:
        return None
    step = int(pert['trigger_step'])
    orc = meta.get('prompt_oracle') or {}
    tr = meta.get('transform') or {}
    n_steps = (int(orc['n_chunks']) * 20) if orc.get('n_chunks') else (int(tr.get('n_chunks', 0)) * 20 or None)
    # ksp10 trials carry ksp10_* keys (same meaning; the v9 keys are written too) - prefer them when present
    p = meta.get('ksp10_p_at_perturbation', meta.get('ksp9_p_at_perturbation'))
    K = meta.get('ksp10_K', meta.get('ksp9_K'))
    prog = None if p is None or not K else float(np.clip(p / max(float(K) - 1.0, 1.0), 0.0, 1.0))
    return dict(kind=pert.get('kind'), success=bool(meta.get('success')), progress=prog,
                time_frac=None if not n_steps else float(np.clip(step / n_steps, 0.0, 1.0)))


def curve(points, key: str, bins: int):
    xs = [(p[key], p['success']) for p in points if p.get(key) is not None]
    edges = np.linspace(0.0, 1.0, bins + 1)
    out = []
    for i in range(bins):
        sel = [s for x, s in xs if (edges[i] <= x < edges[i + 1]) or (i == bins - 1 and x == 1.0)]
        k, n = int(sum(sel)), len(sel)
        lo, hi = wilson(k, n)
        out.append(dict(bin=[float(edges[i]), float(edges[i + 1])], n=n, recovered=k,
                        rate=None if n == 0 else k / n, ci95=[lo, hi]))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--eval-dir', action='append', required=True, help='NAME=DIR of an eval_run output (P1-P4)')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--bins', type=int, default=5)
    ap.add_argument('--name', default='recovery_curve')
    args = ap.parse_args()
    fig = dict(bins=args.bins, models={})
    for item in args.eval_dir:
        name, d = item.split('=', 1)
        pts = []
        for js in sorted(Path(d).glob('trials/*/init_*.json')):
            p = trial_points(json.loads(js.read_text()))
            if p is not None:
                pts.append(p)
        model = dict(n_triggered=len(pts), by_progress={}, by_time={})
        for kind in sorted({p['kind'] for p in pts}) + ['all']:
            sel = pts if kind == 'all' else [p for p in pts if p['kind'] == kind]
            model['by_progress'][kind] = curve(sel, 'progress', args.bins)
            model['by_time'][kind] = curve(sel, 'time_frac', args.bins)
        fig['models'][name] = model
        print(json.dumps(dict(model=name, n_triggered=len(pts),
                              rate_by_progress=[b['rate'] for b in model['by_progress']['all']],
                              rate_by_time=[b['rate'] for b in model['by_time']['all']])))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f'{args.name}.json').write_text(json.dumps(fig, indent=1))


if __name__ == '__main__':
    main()
