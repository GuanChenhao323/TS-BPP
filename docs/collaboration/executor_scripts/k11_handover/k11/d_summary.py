# Screen D per-cell success (10 tasks x 50, first 50 inits per task), task-stratified bootstrap 95 % CI (10 000 resamples)
import json, glob, os, sys
import numpy as np
R = "/data/guanchenhao/ts_bpp/audit/k11G"
CELLS = ['clean', 'reloc_0.03', 'reloc_0.03_rel', 'reloc_0.05', 'reloc_0.05_rel', 'reloc_0.08', 'knockout_R', 'pause_long', 'P2', 'd2b_farthest', 'd2b_nearest', 'speed_0.5', 'mixed', 'retry']
rng = np.random.default_rng(0)
res = {}
for run in sys.argv[1:]:
    for cell in CELLS:
        per = {}
        for f in sorted(glob.glob(f'{R}/{run}/{cell}/trials/*/init_*.json')):
            per.setdefault(os.path.basename(os.path.dirname(f)), []).append(bool(json.load(open(f)).get('success')))
        if not per:
            continue
        full = {t: v[:50] for t, v in per.items() if len(v) >= 50}
        n = sum(len(v) for v in per.values())
        if len(full) < 10:
            res[f'{run}/{cell}'] = dict(n=n, tasks_full=len(full)); print(run, cell, res[f'{run}/{cell}']); continue
        arr = np.array(list(full.values()), float)
        boot = [100 * arr[:, rng.integers(0, 50, 50)].mean() for _ in range(10000)]
        res[f'{run}/{cell}'] = dict(n=n, mean=round(100 * arr.mean(), 1), lo=round(float(np.percentile(boot, 2.5)), 1),
                                    hi=round(float(np.percentile(boot, 97.5)), 1))
        print(run, cell, res[f'{run}/{cell}'])
json.dump(res, open(f'{R}/summary.json', 'w'), indent=1)
