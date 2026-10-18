"""Per-decile-of-run means of ksp7_train_log.rank0.jsonl (runbook Phase 1c item 6). Usage: k7_deciles.py RUN [OUT_JSON]
Deciles are over the logged steps of THIS run (a 2-epoch stop = 10 equal step bins), not over the full schedule."""
import json, sys
from pathlib import Path
import numpy as np

run = Path(sys.argv[1])
rows = [json.loads(l) for l in (run / 'ksp7_train_log.rank0.jsonl').read_text().splitlines() if l.strip()]
keys = ['l_diff', 'l_swap', 'swap_ratio', 'swap_ratio_low', 'swap_ratio_ll_hard', 'swap_ratio_ll_rand', 's_hard', 's_hard_step', 'use_s', 'use_unlock', 'nec_acc', 'nec_acc_hard', 'nec_acc_rand',
        'l_flat', 'l_mono', 'l_rate', 'rank_phase_corr', 'rank_phase_corr_p', 'H_q', 'H_p', 'agree', 'kl', 'kl_r',
        'composer_tau', 'scaffold_drop', 'hard_used', 'bank_mb', 'l_diff_pw', 'l_diff_qw', 'w_entropy', 'm_mean',
        'lam', 'beta_cf', 'beta_kl', 'beta_rev', 'compress', 'progress']
vec = ['e_att', 'e_ego', 'e_obj', 'ego_fraction', 'conf', 'static_map_wrist_bottom', 'static_map_agent_mean']
steps = np.array([r.get('step', 0) for r in rows])
edges = np.linspace(steps.min(), steps.max() + 1, 11)
out = dict(run=str(run), rows=len(rows), first=int(steps.min()), last=int(steps.max()),
           keys_present=sorted(set().union(*[r.keys() for r in rows])), deciles=[])
for d in range(10):
    sel = [r for r, s in zip(rows, steps) if edges[d] <= s < edges[d + 1]]
    if not sel:
        continue
    rec = dict(decile=d, steps=[int(sel[0]['step']), int(sel[-1]['step'])], n_rows=len(sel))
    for k in keys:
        v = [r[k] for r in sel if isinstance(r.get(k), (int, float)) and not isinstance(r.get(k), bool)]
        if v:
            rec[k] = round(float(np.mean(v)), 4)
    kn = [r['kept'] / r['n'] for r in sel if r.get('n')]
    if kn:
        rec['kept_frac'] = round(float(np.mean(kn)), 4)
    for k in vec + [k for k in sel[0] if k.startswith('static_map')]:
        v = [r[k] for r in sel if isinstance(r.get(k), list) and r[k] and all(isinstance(x, (int, float)) for x in r[k])]
        if v and len({len(x) for x in v}) == 1:
            rec[k] = [round(float(x), 4) for x in np.mean(np.array(v, float), axis=0)]
    out['deciles'].append(rec)
s = json.dumps(out, indent=1)
if len(sys.argv) > 2:
    Path(sys.argv[2]).write_text(s)
print('keys:', out['keys_present'])
for r in out['deciles']:
    print(json.dumps(r))
