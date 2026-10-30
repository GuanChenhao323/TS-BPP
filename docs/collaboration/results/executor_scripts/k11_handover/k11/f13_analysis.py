#!/usr/bin/env python3
"""Screen F13 analysis: cells (summary.json overall + CI), 8 cm direction split (k11_finals_split.py rule: cos(displacement, base->object
ray) > 0.7071 away, < -0.7071 toward, else sideways; first relocated object; base (-0.66, 0)), per-task table (clean / reloc 5 / 8 cm),
training-curve window means. Writes OUT.json, prints markdown."""
import glob, json, os, sys
from collections import defaultdict
import numpy as np
A = '/data/guanchenhao/ts_bpp/audit/k13F'; RUNS = '/data/guanchenhao/ts_bpp/runs'
RR = ['k13F_v13', 'k13F_l2']; BASE = np.array([-0.66, 0.0])
CELLS = ['clean', 'reloc_0.05', 'reloc_0.08', 'reloc_0.10', 'reloc_0.05_rel', 'reloc_0.08_rel', 'reloc_0.10_rel', 'P2', 'pause_long',
         'knockout_servo', 'knockout_R', 'knockout_servo_reloc_0.08']
def trials(run, cell):
    return [(os.path.basename(os.path.dirname(f)).replace('_demo', ''), json.load(open(f)))
            for f in sorted(glob.glob(f'{A}/{run}/{cell}/trials/*/init_*.json'))]
def direction(d):
    objs = [o for o in (d.get('relocation') or {}).get('objects', []) if o.get('applied', True)]
    if not objs: return None
    p0 = np.array(objs[0]['from_pos'][:2]); p1 = np.array(objs[0]['to_pos'][:2])
    ray = (p0 - BASE) / max(np.linalg.norm(p0 - BASE), 1e-9); dv = (p1 - p0) / max(np.linalg.norm(p1 - p0), 1e-9)
    c = float(dv @ ray); return 'away' if c > 0.7071 else ('toward' if c < -0.7071 else 'sideways')
res = {'cells': {}, 'direction': {}, 'per_task': {}, 'train': {}}
for r in RR:
    for c in CELLS:
        f = f'{A}/{r}/{c}/summary.json'
        if os.path.exists(f):
            o = json.load(open(f))['overall']; res['cells'][f'{r}/{c}'] = o
    for c in ('reloc_0.05', 'reloc_0.08', 'reloc_0.10', 'reloc_0.05_rel', 'reloc_0.08_rel', 'reloc_0.10_rel'):
        g = defaultdict(list)
        for _, d in trials(r, c):
            k = direction(d)
            if k: g[k].append(d['success']); g['all'].append(d['success'])
        res['direction'][f'{r}/{c}'] = {k: {'n': len(v), 'success': round(100 * float(np.mean(v)), 1)} for k, v in g.items()}
    for c in ('clean', 'reloc_0.05', 'reloc_0.08'):
        g = defaultdict(list)
        for t, d in trials(r, c): g[t].append(d['success'])
        res['per_task'][f'{r}/{c}'] = {t: round(100 * float(np.mean(v)), 1) for t, v in g.items()}
    rows = [json.loads(l) for l in open(f'{RUNS}/{r}/ksp11_train_log.rank0.jsonl') if l.strip()]
    rows = [x for x in rows if 'l_diff' in x]
    keys = ['l_diff', 'l_servo', 'l_servo_zero', 'l_servo_const', 'servo13_W_norm', 'servo_shift_rms', 'servo_gain', 'servo_closed_frac',
            'servo_closed_cmd_agree', 'servo_eps_rms']
    wins = [(0, 1000), (1000, 3000), (3000, 6531), (6531, 9800), (9800, 13062)]
    tw = {}
    for a, b in wins:
        w = [x for x in rows if a <= x['step'] < b]
        tw[f'{a}-{b}'] = {k: (round(float(np.mean([x[k] for x in w if isinstance(x.get(k), (int, float))])), 4)
                              if any(isinstance(x.get(k), (int, float)) for x in w) else None) for k in keys}
    res['train'][r] = tw
json.dump(res, open(sys.argv[1], 'w'), indent=1)
print('## cells'); 
for c in CELLS:
    v = [res['cells'].get(f'{r}/{c}') for r in RR]
    fmt = lambda o: f"{100*o['mean']:.1f} [{100*o['lo']:.1f}, {100*o['hi']:.1f}]" if o else '—'
    print(f'| {c} | {fmt(v[0])} | {fmt(v[1])} |')
print('## direction')
for k, v in res['direction'].items(): print(k, v)
print('## per task')
tasks = sorted(res['per_task']['k13F_v13/clean'])
for t in tasks: print('|', t, '|', ' | '.join(str(res['per_task'][f'{r}/{c}'].get(t)) for c in ('clean', 'reloc_0.05', 'reloc_0.08') for r in RR), '|')
print('## train'); 
for r in RR:
    for w, v in res['train'][r].items(): print(r, w, v)
