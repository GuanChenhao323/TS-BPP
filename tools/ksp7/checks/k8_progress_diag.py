#!/usr/bin/env python3
"""v8 Chain diagnosis (after E2 Chain clean 15 % vs BPP 81 %): does the model's progress j follow the TRUE progress
on held-out tasks? CPU, reads eval runs only (trials with ksp8_t / ksp8_progress traces and per-step stage_values).

True progress at a policy call = next_unsatisfied(stage_achievement(stage_values)) = number of leading execution
stages achieved (grasp stages count while held, place / open / turn-on while their predicate holds). It is compared
with the model's pending key round(j) whenever the prompt's non-FINAL key count equals the number of execution stages
(one key per stage: grasp -> GRASP key, place -> RELEASE/PLACE key). Otherwise the trial is flagged 'key_stage_mismatch'
(e.g. a drawer / push stage without a rule key in S8).

Per trial: |round(j) - true| mean, lag share (round(j) < true), ahead share, and for every stage boundary (the first
call at which the true progress reaches k + 1) the advance latency of round(j) (steps until round(j) >= k + 1; None =
never). Aggregates: overall, success vs failure, per task, per boundary index.
usage: k8_progress_diag.py RUN [RUN ...] --out OUT.json [--labels A B]
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
if str(REPO / 'implementation') not in sys.path:
    sys.path.insert(0, str(REPO / 'implementation'))

KIND_FINAL = 2


def key_kinds(meta):
    eff = ((meta.get('ksp7_prompt') or {}).get('effect') or {}).get('kinds')
    if eff is not None:
        return [int(k) for k in eff]
    kc = (meta.get('ksp_compiled') or {}).get('key_kinds')
    return [int(k) for k in kc] if kc is not None else None


def trial_progress(meta, arrays):
    from ksp.eval import analysis as an
    from ksp.eval.oracle_events import next_unsatisfied, stage_achievement, transient_flags
    if arrays is None or 'ksp8_progress' not in arrays or 'stage_values' not in arrays:
        return None
    stages = meta.get('stages') or []
    kinds = key_kinds(meta)
    if not stages or kinds is None:
        return None
    rows = an.policy_rows(arrays)
    t = np.asarray(arrays['t'])[rows]
    nu = next_unsatisfied(stage_achievement(np.asarray(arrays['stage_values'])[rows], transient_flags(stages)))
    jt = np.asarray(arrays['ksp8_t'], np.int64)
    j = np.asarray(arrays['ksp8_progress'], np.float64).reshape(-1)
    pos = np.clip(np.searchsorted(t, jt, side='left') - 1, 0, len(t) - 1)
    true = nu[pos]
    n_eff = sum(1 for k in kinds if k != KIND_FINAL)
    out = dict(trial_id=meta.get('trial_id'), task_uid=meta.get('task_uid'), success=bool(meta.get('success')),
               n_stages=len(stages), n_keys=n_eff, kinds=kinds, stages=stages, n_calls=int(len(j)),
               true_max=int(true.max()) if len(true) else 0)
    if n_eff != len(stages):
        out['key_stage_mismatch'] = True
        return out
    k = np.clip(np.floor(j + 0.5).astype(np.int64), 0, len(stages))
    valid = true < len(stages)                                      # task not finished
    if valid.any():
        out.update(abs_err=float(np.abs(k - true)[valid].mean()), lag=float((k < true)[valid].mean()),
                   ahead=float((k > true)[valid].mean()))
    lat = []
    for b in range(1, len(stages) + 1):
        hit = np.flatnonzero(true >= b)
        if not len(hit):
            break
        c0 = hit[0]
        ok = np.flatnonzero(k[c0:] >= b)
        lat.append(dict(boundary=b, latency_steps=int(jt[c0 + ok[0]] - jt[c0]) if len(ok) else None,
                        j_at_boundary=float(j[c0])))
    out['boundaries'] = lat
    # stuck: the true progress passed a boundary and round(j) never followed
    out['stuck_boundary'] = next((d['boundary'] for d in lat if d['latency_steps'] is None), None)
    return out


def aggregate(rows):
    ok = [r for r in rows if not r.get('key_stage_mismatch') and 'abs_err' in r]
    res = dict(n_trials=len(rows), n_compared=len(ok), n_mismatch=sum(1 for r in rows if r.get('key_stage_mismatch')))
    if ok:
        for key in ('abs_err', 'lag', 'ahead'):
            res[key] = float(np.mean([r[key] for r in ok]))
        for flag, name in ((True, 'success'), (False, 'failure')):
            sel = [r for r in ok if r['success'] == flag]
            if sel:
                res[name] = dict(n=len(sel), abs_err=float(np.mean([r['abs_err'] for r in sel])),
                                 lag=float(np.mean([r['lag'] for r in sel])),
                                 stuck_share=float(np.mean([r['stuck_boundary'] is not None for r in sel])))
        byb = collections.defaultdict(list)
        for r in ok:
            for d in r.get('boundaries', []):
                byb[d['boundary']].append(d)
        res['boundaries'] = {b: dict(n=len(v), never=float(np.mean([d['latency_steps'] is None for d in v])),
                                     median_latency_steps=(float(np.median([d['latency_steps'] for d in v
                                                                           if d['latency_steps'] is not None]))
                                                           if any(d['latency_steps'] is not None for d in v) else None))
                             for b, v in sorted(byb.items())}
    tasks = sorted({r['task_uid'] for r in rows})
    res['per_task'] = {}
    for u in tasks:
        sel = [r for r in rows if r['task_uid'] == u]
        cmp_ = [r for r in sel if 'abs_err' in r]
        res['per_task'][u] = dict(n=len(sel), success=float(np.mean([r['success'] for r in sel])),
                                  mismatch=bool(any(r.get('key_stage_mismatch') for r in sel)),
                                  kinds=sel[0]['kinds'], stages=sel[0]['stages'],
                                  abs_err=float(np.mean([r['abs_err'] for r in cmp_])) if cmp_ else None,
                                  stuck_share=float(np.mean([r['stuck_boundary'] is not None for r in cmp_]))
                                  if cmp_ else None)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('runs', nargs='+', type=Path)
    ap.add_argument('--labels', nargs='*')
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    from ksp.eval import analysis as an
    labels = args.labels or [p.name for p in args.runs]
    out = {}
    for lab, run in zip(labels, args.runs):
        rows, missing = [], 0
        for meta, arrays in an.iter_run(run):
            if meta.get('status') != 'ok':
                continue
            r = trial_progress(meta, arrays)
            if r is None:
                missing += 1
                continue
            rows.append(r)
        res = aggregate(rows)
        res['trials_without_traces'] = missing
        out[lab] = res
        print(json.dumps({lab: {k: v for k, v in res.items() if k != 'per_task'}}, indent=1, default=float))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    main()
