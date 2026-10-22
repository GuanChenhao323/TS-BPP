"""Merge the 8 Stage-0 consistency parts of an aug root ($R/_gen/stage0_parts/part*.json) into $R/_gen/stage0.json."""
import glob
import json
import os

import numpy as np

R = os.environ['R']
rows = [r for f in sorted(glob.glob(f'{R}/_gen/stage0_parts/part*.json')) for r in json.load(open(f))['rows']]
summ = dict(n=len(rows), frac_same_K=float(np.mean([r['same_K'] for r in rows])),
            mean_src_edge_recall_pm1=float(np.mean([r['src_edge_recall_pm1'] for r in rows if r['src_edge_recall_pm1'] is not None])))
json.dump(dict(summary=summ, rows=rows), open(f'{R}/_gen/stage0.json', 'w'), indent=1)
print(json.dumps(summ))
