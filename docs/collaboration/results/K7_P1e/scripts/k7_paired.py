"""Paired success difference A - B over common trial ids (same task / init / seed), bootstrap over trials stratified by
task, plus per-task successes. Usage: k7_paired.py EVAL_A EVAL_B [EVAL_B2 ...]"""
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def load(d):
    out = {}
    for f in glob.glob(str(Path(d) / 'trials/*/init_*.json')):
        r = json.load(open(f))
        if r.get('status') == 'ok':
            out[r['trial_id']] = bool(r['success'])
    return out


A = load(sys.argv[1])
rng = np.random.default_rng(0)
for b in sys.argv[2:]:
    B = load(b)
    ids = sorted(set(A) & set(B))
    task = np.array([i.split('/')[0] for i in ids]); a = np.array([A[i] for i in ids], float); c = np.array([B[i] for i in ids], float)
    groups = [np.flatnonzero(task == t) for t in np.unique(task)]
    bs = []
    for _ in range(10000):
        idx = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups])
        bs.append(a[idx].mean() - c[idx].mean())
    lo, hi = np.quantile(bs, [0.025, 0.975])
    per = defaultdict(lambda: [0, 0, 0])
    for t, x, y in zip(task, a, c):
        per[t][0] += int(x); per[t][1] += int(y); per[t][2] += 1
    print(json.dumps(dict(A=sys.argv[1], B=b, n=len(ids), A_rate=round(a.mean(), 4), B_rate=round(c.mean(), 4),
                          diff=round(a.mean() - c.mean(), 4), ci=[round(lo, 4), round(hi, 4)],
                          both=int((a * c).sum()), only_A=int((a * (1 - c)).sum()), only_B=int(((1 - a) * c).sum()),
                          per_task={t[:70]: v for t, v in sorted(per.items())})))
