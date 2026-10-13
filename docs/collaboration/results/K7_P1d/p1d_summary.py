"""K7 Phase 1d read-out summary (decision doc §3.3). Usage: p1d_summary.py [OUT_DIR]
Per smoke: P-a' / P-a deltas (late & low-t, same scene / other goal; max |same task other demo| over groups), paired true-loss
ratio vs BPP@2ep on late & low-t (same 200 batches + fixed noise; bootstrap over batches as in p1c/d3.py), P-b' early
argmin, P-c' theta scale / static_map, and train-log health per decile."""
import json
import sys
from pathlib import Path

import numpy as np

K = Path('/data/guanchenhao/ts_bpp/k7'); P = K / 'p1d'; RUNS = Path('/data/guanchenhao/ts_bpp/runs')
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else P / 'summary'
OUT.mkdir(parents=True, exist_ok=True)
IDS = [('V1', 'S2_fresh'), ('V2', 'S2'), ('V2b', 'S2'), ('V3', 'S2_veldrop'), ('V4', 'S2_gapdrop'), ('V5', 'S1_fresh'),
       ('V6', 'S1'), ('V7', 'S1_abspose'), ('V8', 'S2'), ('V9', 'S2_noaux'), ('V10', 'S2_gapmin'), ('V1s1', 'S2_fresh'),
       ('V6s1', 'S1')]
BPP = np.load(K / 'p1c/pa_bppref.npz')
rng = np.random.default_rng(0)


def jl(p):
    try:
        return json.load(open(p))
    except Exception:
        return None


def pa_read(d):
    if not d:
        return None
    ss = d['delta']['same_scene_other_goal']['late_low_t']
    st = d['delta']['same_task_other_demo']
    worst = max(st.values(), key=lambda g: abs(g['delta']))
    return dict(ss=ss['delta'], lo=ss['lo'], hi=ss['hi'], n=ss['n'], st_max_abs=abs(worst['delta']),
                st_late_low=st['late_low_t']['delta'], mode=d.get('probe_modes'))


def loss_ratio(npz):
    if not npz.exists():
        return None
    z = np.load(npz)
    for k in ('phase', 'ts', 'batch'):
        if not np.array_equal(z[k], BPP[k]):
            return dict(error=f'{k} differs from BPP@2ep npz (not paired)')
    out = {}
    m_ll = (BPP['phase'] >= 0.4) & (BPP['ts'] < 10)       # d3.py cells: early = phase < 0.4, low-t = ts < 10
    for cell, m in (('late_low', m_ll), ('all', np.ones_like(m_ll))):
        b = BPP['batch']; ids = np.unique(b[m])
        a_s = np.array([z['L_true'][m & (b == i)].sum() for i in ids]); c_s = np.array([BPP['L_true'][m & (b == i)].sum() for i in ids])
        cnt = np.array([(m & (b == i)).sum() for i in ids])
        bs = []
        for _ in range(2000):
            p = rng.integers(0, len(ids), len(ids))
            bs.append((a_s[p].sum() / cnt[p].sum()) / (c_s[p].sum() / cnt[p].sum()))
        lo, hi = np.quantile(bs, [0.025, 0.975])
        out[cell] = dict(ratio=round(float(a_s.sum() / c_s.sum()), 4), lo=round(float(lo), 4), hi=round(float(hi), 4),
                         n=int(m.sum()))
    return out


def logsum(run):
    f = run / 'ksp7_train_log.rank0.jsonl'
    rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    keys = ['l_diff', 'l_cf', 'swap_ratio', 's_hard', 's_hard_step', 'use_s', 'use_unlock', 'nec_acc', 'nec_acc_hard',
            'nec_acc_rand', 'rank_phase_corr', 'rank_phase_corr_p', 'H_q', 'H_p', 'agree', 'kept', 'n', 'kl', 'lam',
            'beta_cf', 'tau', 'composer_tau', 'scaffold_drop', 'hard_used', 'bank', 'bank_mb', 'l_flat', 'l_mono']
    dec = []
    for d in range(10):
        sel = [r for r in rows if d / 10 * 0.154 <= r.get('progress', 0) < (d + 1) / 10 * 0.154 or (d == 9 and r.get('progress', 0) >= 0.154)]
        if not sel:
            continue
        rec = dict(decile=d, rows=len(sel), steps=[sel[0]['step'], sel[-1]['step']])
        for k in keys:
            v = [r[k] for r in sel if isinstance(r.get(k), (int, float)) and np.isfinite(r[k])]
            if v:
                rec[k] = round(float(np.mean(v)), 4)
        kf = [r['kept'] / r['n'] for r in sel if r.get('n')]
        if kf:
            rec['kept_frac'] = round(float(np.mean(kf)), 4)
        sm = [r['static_map'] for r in sel if isinstance(r.get('static_map'), list)]
        if sm:
            a = np.array(sm[-1], dtype=float)           # EMA buffer: last value of the decile; [agentview, wrist], 7x7
            rec['static_av_mean'] = round(float(a[0].mean()), 3)
            rec['static_wrist_bottom2'] = round(float(a[1].reshape(7, 7)[-2:].mean()), 3)
        for k in ('ego_fraction', 'conf'):
            v = [r[k] for r in sel if isinstance(r.get(k), list)]
            if v:
                rec[k] = [round(float(x), 3) for x in np.mean(np.array(v, dtype=float), axis=0)]
        t = np.array([r['time'] for r in sel if 'time' in r]); s = np.array([r['step'] for r in sel if 'time' in r])
        if len(t) > 2:
            rec['s_per_step'] = round(float(np.median(np.diff(t) / np.maximum(np.diff(s), 1))), 3)
        dec.append(rec)
    nonfinite = [r.get('step') for r in rows if any(isinstance(v, float) and not np.isfinite(v) for v in r.values())]
    return dict(n_rows=len(rows), last_step=rows[-1].get('step'), nonfinite_steps=nonfinite[:20], deciles=dec)


table = []
for vid, suf in IDS:
    run = RUNS / f'k7_v74_{vid}_{suf}_ep2'
    if not run.exists():
        continue
    prog = jl(run / 'progress.rank0.json') or {}
    r = dict(id=vid, variant=suf, run=str(run), status=prog.get('status'), steps=prog.get('global_step'),
             peak_GB=round(prog.get('peak_cuda_allocated_bytes', 0) / 1e9, 1))
    sha = P / f'ckpt_{vid}.sha256'
    r['ckpt_sha256'] = sha.read_text().strip() if sha.exists() else None
    r['pa_prime'] = pa_read(jl(P / f'pa1_{vid}.json'))
    r['pa'] = pa_read(jl(P / f'pa_{vid}.json'))
    r['loss_pa_prime'] = loss_ratio(P / f'pa1_{vid}.npz')
    r['loss_pa'] = loss_ratio(P / f'pa_{vid}.npz')
    pb = jl(P / f'pbp_{vid}.json')
    r['pb_prime'] = pb and dict(early_key=pb['early_key'], spread_all=pb['spread']['all']['mean'],
                                spread_late_low=pb['spread'].get('late_low_t', {}).get('mean'))
    pc = jl(P / f'pc_{vid}.json')
    if pc:
        r['pc_prime'] = {c: dict(theta_scale=v['theta']['scale']['mean'], theta_p05=v['theta']['scale']['p05'],
                                 theta_p95=v['theta']['scale']['p95']) for c, v in pc['cameras'].items()}
        for c, v in pc['static_map'].items():
            r['pc_prime'][c].update(static_mean=v['mean'], static_bottom2=v['bottom_two_rows'])
    try:
        r['log'] = logsum(run)
    except Exception as e:
        r['log'] = dict(error=repr(e))
    pa1, lr = r['pa_prime'], r['loss_pa_prime']
    if pa1 and lr and 'late_low' in lr:
        r['PRIMARY'] = dict(delta_ok=pa1['ss'] >= 0.26, lo_ok=pa1['lo'] >= 0.15, st_ok=pa1['st_max_abs'] < 0.02,
                            loss_ok=lr['late_low']['ratio'] <= 1.05)
        r['PRIMARY']['pass'] = all(r['PRIMARY'].values())
    table.append(r)
    json.dump(r, open(OUT / f'{vid}.json', 'w'), indent=1)


def f(x, p=1):
    return '—' if x is None else f'{100 * x:+.{p}f}%'


print('| id | variant | status | P-a\' Δss late∧low (CI) | P-a\' max|Δst| | P-a Δss (CI) | loss/BPP late∧low (P-a\') | P-b\' early match | θ av / wrist | static av mean / wrist bot2 (log, last) | s_hard d9 | nec_hard d9 | rpc_p d9 | H_q d9 | kept d9 | hard_used d0 | s/step | PASS |')
for r in table:
    a1, a, lr, pb = r['pa_prime'], r['pa'], r['loss_pa_prime'], r['pb_prime']
    d = (r.get('log') or {}).get('deciles') or [{}]
    d9, d0 = d[-1], d[0]
    pc = r.get('pc_prime') or {}
    th = '/'.join(f"{pc[c]['theta_scale']:.3f}" for c in pc) or '—'
    print(f"| {r['id']} | {r['variant']} | {r['status']} | "
          + (f"{f(a1['ss'])} ({f(a1['lo'])}, {f(a1['hi'])})" if a1 else '—') + ' | '
          + (f"{100 * a1['st_max_abs']:.2f}%" if a1 else '—') + ' | '
          + (f"{f(a['ss'])} ({f(a['lo'])}, {f(a['hi'])})" if a else '—') + ' | '
          + (f"{lr['late_low']['ratio']:.3f} ({lr['late_low']['lo']:.3f}–{lr['late_low']['hi']:.3f})" if lr and 'late_low' in lr else str(lr)) + ' | '
          + (f"{pb['early_key']['match_rate']:.3f}" if pb else '—') + f' | {th} | '
          + f"{d9.get('static_av_mean')} / {d9.get('static_wrist_bottom2')} | {d9.get('s_hard')} | {d9.get('nec_acc_hard')} | "
          + f"{d9.get('rank_phase_corr_p')} | {d9.get('H_q')} | {d9.get('kept_frac')} | {d0.get('hard_used')} | {d9.get('s_per_step')} | "
          + f"{(r.get('PRIMARY') or {}).get('pass')} |")
json.dump(table, open(OUT / 'all.json', 'w'), indent=1)
