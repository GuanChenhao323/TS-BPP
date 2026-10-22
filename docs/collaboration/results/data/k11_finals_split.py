#!/usr/bin/env python3
"""K11 7-ep aug finals: relocation cells split by displacement direction w.r.t. the robot base (generator rule: cos between
the displacement and the base -> object ray > 0.7071 = away, < -0.7071 = toward, else sideways; first relocated object), and
the per-task table (clean, reloc 5 cm ind, reloc 8 cm). Robot base (-0.66, 0) in every held-out Chain scene. Prints markdown
and writes OUT.json."""
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

A = '/data/guanchenhao/ts_bpp/audit/k11G'
RUNS = [('L2-aug w3', 'k11G_l2_aug7'), ('BPP-aug w3', 'k11G_bpp_aug7'), ('M0-aug w3', 'k11G_m0_aug7'),
        ('L2-aug w1', 'k11G_l2_aug7_w1')]
RELOC = ['reloc_0.03', 'reloc_0.05', 'reloc_0.08', 'reloc_0.03_rel', 'reloc_0.05_rel']
BASE = np.array([-0.66, 0.0])


def trials(run, cell):
    out = []
    for f in sorted(glob.glob(f'{A}/{run}/{cell}/trials/*/init_*.json')):
        d = json.load(open(f))
        out.append((os.path.basename(os.path.dirname(f)).replace('_demo', ''), d))
    return out


def direction(d):
    r = d.get('relocation') or {}
    objs = [o for o in r.get('objects', []) if o.get('applied', True)]
    if not objs:
        return None
    p0 = np.array(objs[0]['from_pos'][:2]); p1 = np.array(objs[0]['to_pos'][:2])
    ray = (p0 - BASE) / max(np.linalg.norm(p0 - BASE), 1e-9)
    dv = (p1 - p0) / max(np.linalg.norm(p1 - p0), 1e-9)
    c = float(dv @ ray)
    return 'away' if c > 0.7071 else ('toward' if c < -0.7071 else 'sideways')


res = {'direction': {}, 'per_task': {}}
print('### Relocation by direction (success % / n)\n')
print('| model | cell | sideways | toward | away | all |')
print('|---|---|---|---|---|---|')
for name, run in RUNS:
    for cell in RELOC:
        g = defaultdict(list)
        for _, d in trials(run, cell):
            k = direction(d)
            if k:
                g[k].append(bool(d.get('success')))
                g['all'].append(bool(d.get('success')))
        if not g:
            continue
        res['direction'][f'{run}/{cell}'] = {k: dict(n=len(v), success=round(100 * float(np.mean(v)), 1)) for k, v in g.items()}
        cellf = lambda k: f"{100 * np.mean(g[k]):.1f} / {len(g[k])}" if g[k] else '—'
        print(f'| {name} | {cell} | {cellf("sideways")} | {cellf("toward")} | {cellf("away")} | {cellf("all")} |')
print('\n### Per task (success %, 50 inits each)\n')
for cell in ('clean', 'reloc_0.05', 'reloc_0.08'):
    per = {}
    for name, run in RUNS:
        t = defaultdict(list)
        for task, d in trials(run, cell):
            t[task].append(bool(d.get('success')))
        per[name] = {k: round(100 * float(np.mean(v[:50])), 0) for k, v in t.items()}
    res['per_task'][cell] = per
    tasks = sorted(set().union(*[set(v) for v in per.values()]))
    print(f'**{cell}**\n')
    print('| task | ' + ' | '.join(n for n, _ in RUNS) + ' |')
    print('|---|' + '---|' * len(RUNS))
    for task in tasks:
        print(f'| {task[:70]} | ' + ' | '.join(f"{per[n].get(task, float('nan')):.0f}" for n, _ in RUNS) + ' |')
    print()
json.dump(res, open(sys.argv[1], 'w'), indent=1)
