#!/usr/bin/env python3
"""BPP-aug diagnostics (Fable e6f0f07): (a) held-out clean success split by primitive coverage in the 100 aug tasks;
(b) failure taxonomy of clean failures, BPP-aug vs BPP no-aug (eval_analyze failure_taxonomy)."""
import glob, json, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, "/home/guanchenhao/BPP_cvpr_k111E/src")
from ksp.eval import analysis as an  # noqa

K = '/data/guanchenhao/ts_bpp/k7/k11'
RUNS = dict(aug='/data/guanchenhao/ts_bpp/audit/k11G/k11G_bpp_aug7/clean',
            noaug='/data/guanchenhao/ts_bpp/audit/runs_evals_archive/k9_eval_bppr1_256_ep7_chain_clean50')
aug = [l.strip() for f in ('aug_tasks20.txt', 'aug_tasks_more.txt') for l in open(f'{K}/{f}') if l.strip()]
prims = {p for t in aug for p in t.split('_and_then_')}

def rows(d):
    out = defaultdict(list)
    for f in sorted(glob.glob(f'{d}/trials/*/init_*.json')):
        t = json.load(open(f))
        if t.get('status') != 'ok':
            continue
        out[t['task_uid'].split('/')[-1].replace('_demo.hdf5', '')].append(float(bool(t['success'])))
    return out

res = {}
for name, d in RUNS.items():
    r = rows(d)
    res[name] = {task: (np.mean(v), len(v)) for task, v in r.items()}
print('| task | p1 in aug | p2 in aug | BPP-aug | BPP no-aug | Δ |')
print('|---|---|---|---|---|---|')
grp = defaultdict(lambda: defaultdict(list))
for task in sorted(res['aug']):
    p1, p2 = task.split('_and_then_')
    c1, c2 = p1 in prims, p2 in prims
    g = 'both' if c1 and c2 else ('one' if c1 or c2 else 'none')
    a, b = res['aug'][task][0] * 100, res['noaug'].get(task, (np.nan,))[0] * 100
    grp[g]['aug'].append(a); grp[g]['noaug'].append(b)
    print(f'| {task} | {"y" if c1 else "n"} | {"y" if c2 else "n"} | {a:.0f} | {b:.0f} | {a - b:+.0f} |')
print()
print('| coverage | tasks | BPP-aug | BPP no-aug | Δ |')
print('|---|---|---|---|---|')
for g in ('both', 'one', 'none'):
    if g in grp:
        a, b = np.mean(grp[g]['aug']), np.mean(grp[g]['noaug'])
        print(f'| {g} | {len(grp[g]["aug"])} | {a:.1f} | {b:.1f} | {a - b:+.1f} |')
print()
tax = {name: an.failure_taxonomy(an.load_run(d)) for name, d in RUNS.items()}
json.dump(tax, open(sys.argv[1] if len(sys.argv) > 1 else '/tmp/bpp_aug_tax.json', 'w'), indent=1, default=str)
for name, t in tax.items():
    print(name, json.dumps({k: v for k, v in t.items() if k != 'per_trial'}, default=str)[:1500])
