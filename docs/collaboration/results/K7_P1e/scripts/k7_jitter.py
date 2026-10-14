"""Rollout action jitter (v7.5 decision §6): mean |a_t - a_{t-1}| over executed 7-d actions, per trial then averaged
(translation 0:3, rotation 3:6, gripper 6 reported separately), plus success / timeout counts.
Usage: k7_jitter.py EVAL_DIR [EVAL_DIR ...]  (eval_run.py output dirs: trials/<task>/init_XXX.{json,npz})"""
import glob
import json
import sys
from pathlib import Path

import numpy as np

rng = np.random.default_rng(0)
for d in map(Path, sys.argv[1:]):
    per, ok, to, n = [], 0, 0, 0
    for f in sorted(glob.glob(str(d / 'trials/*/init_*.json'))):
        r = json.load(open(f))
        if r.get('status') != 'ok':
            continue
        n += 1; ok += bool(r.get('success')); to += bool(r.get('timeout'))
        a = np.load(f[:-5] + '.npz')['action'].astype(float)
        if len(a) < 2:
            continue
        da = np.abs(np.diff(a, axis=0))
        per.append([da[:, :3].mean(), da[:, 3:6].mean(), da[:, 6].mean(), da[:, :6].mean()])
    per = np.array(per)
    m = per.mean(0)
    bs = np.array([per[rng.integers(0, len(per), len(per))].mean(0) for _ in range(2000)])
    lo, hi = np.quantile(bs, [0.025, 0.975], axis=0)
    out = dict(dir=str(d), trials=n, success=ok, success_rate=round(ok / max(n, 1), 4), timeouts=to,
               fail_timeout_share=round(to / max(n - ok, 1), 4),
               jitter_trans=[round(m[0], 5), round(lo[0], 5), round(hi[0], 5)],
               jitter_rot=[round(m[1], 5), round(lo[1], 5), round(hi[1], 5)],
               jitter_grip=[round(m[2], 5), round(lo[2], 5), round(hi[2], 5)],
               jitter_arm6=[round(m[3], 5), round(lo[3], 5), round(hi[3], 5)])
    print(json.dumps(out))
