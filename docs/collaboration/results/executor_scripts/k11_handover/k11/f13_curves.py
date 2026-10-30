import json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
R = '/data/guanchenhao/ts_bpp/runs'
def load(r):
    rows = [json.loads(l) for l in open(f'{R}/{r}/ksp11_train_log.rank0.jsonl') if l.strip()]
    rows = [x for x in rows if 'l_diff' in x]; rows.sort(key=lambda x: x['step'])
    d = {}
    for x in rows: d[x['step']] = x          # L2 resumed: keep the last entry per step (epoch 2 re-run)
    return [d[k] for k in sorted(d)]
def sm(v, w=50):
    v = np.array([np.nan if a is None else a for a in v], float); k = np.ones(w) / w
    return np.convolve(np.nan_to_num(v), k, 'valid')
v, l = load('k13F_v13'), load('k13F_l2')
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
s = [x['step'] for x in v]
for k, c in (('l_servo', 'C2'), ('l_servo_const', 'C1'), ('l_servo_zero', 'C7')):
    y = sm([x.get(k) for x in v]); ax[0].plot(s[len(s) - len(y):], y, c, label=k)
ax[0].set_title('v13 servo loss (50-log mean)'); ax[0].legend(); ax[0].set_xlabel('step')
for k, c in (('servo_gain', 'C0'), ('servo_shift_rms', 'C3'), ('servo13_W_norm', 'C4')):
    y = sm([x.get(k) for x in v]); ax[1].plot(s[len(s) - len(y):], y, c, label=k)
ax[1].set_title('v13 servo gain / shift rms / W norm'); ax[1].legend(); ax[1].set_xlabel('step')
for rr, c, n in ((v, 'C2', 'v13'), (l, 'C0', 'L2 twin')):
    ss = [x['step'] for x in rr]; y = sm([x['l_diff'] for x in rr]); ax[2].plot(ss[len(ss) - len(y):], y, c, label=n)
ax[2].set_yscale('log'); ax[2].set_title('l_diff'); ax[2].legend(); ax[2].set_xlabel('step')
fig.tight_layout(); fig.savefig('/data/guanchenhao/ts_bpp/audit/k13F/f13_train_curves.png', dpi=130); print('ok', len(v), len(l))
