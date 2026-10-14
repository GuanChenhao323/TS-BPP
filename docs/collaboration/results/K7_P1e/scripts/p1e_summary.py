"""K7 Phase 1e read-out summary (design/v7_5_decision_fable.md §4.3 + §6). Usage: p1e_summary.py [OUT_DIR]
Per smoke / C0-full checkpoint: P-a'' posterior window (PRIMARY) and prior window, leak = L_prior/L_posterior - 1
(paired: same batches and fixed noise), cell loss vs BPP@2ep, P-b', P-c' theta / static_map (7x7 maps), and the train
log per decile (conf, static_map, S_hard, nec meter, H_q, agree, kept/n)."""
import json
import sys
from pathlib import Path

import numpy as np

K = Path('/data/guanchenhao/ts_bpp/k7'); P = K / 'p1e'; RUNS = Path('/data/guanchenhao/ts_bpp/runs')
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else P / 'summary'
OUT.mkdir(parents=True, exist_ok=True)
SMOKES = [('C0', 'S2'), ('C0s1', 'S2'), ('CB', 'C_B'), ('CI', 'C_I'), ('CH', 'C_H'), ('Cvel', 'C_vel'),
          ('Cveldrop', 'C_veldrop'), ('Cnec', 'C_nec'), ('CS1', 'S1')]
BPP = np.load(K / 'p1c/pa_bppref.npz')
rng = np.random.default_rng(0)
M_LL = (BPP['phase'] >= 0.4) & (BPP['ts'] < 10)          # p1c/d3.py cells: late = phase >= 0.4, low-t = ts < 10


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
                mode=d.get('probe_modes'))


def paired_ratio(a, c, m, b):
    ids = np.unique(b[m])
    a_s = np.array([a[m & (b == i)].sum() for i in ids]); c_s = np.array([c[m & (b == i)].sum() for i in ids])
    bs = []
    for _ in range(2000):
        p = rng.integers(0, len(ids), len(ids))
        bs.append(a_s[p].sum() / c_s[p].sum())
    lo, hi = np.quantile(bs, [0.025, 0.975])
    return dict(ratio=round(float(a_s.sum() / c_s.sum()), 4), lo=round(float(lo), 4), hi=round(float(hi), 4), n=int(m.sum()))


def npz(path):
    if not path.exists():
        return None
    z = np.load(path)
    for k in ('phase', 'ts', 'batch'):
        if not np.array_equal(z[k], BPP[k]):
            raise ValueError(f'{path}: {k} differs from the BPP@2ep npz (not paired)')
    return z


def logsum(run):
    rows = [json.loads(l) for l in (run / 'ksp7_train_log.rank0.jsonl').read_text().splitlines() if l.strip()]
    pmax = max(r.get('progress', 0) for r in rows)
    keys = ['l_diff', 'l_cf', 'swap_ratio', 's_hard', 'use_s', 'use_unlock', 'nec_acc', 'nec_acc_hard', 'nec_acc_rand',
            'rank_phase_corr_p', 'H_q', 'H_p', 'agree', 'kl', 'lam', 'beta_cf', 'tau', 'composer_tau', 'hard_used',
            'bank_mb', 'expected_keys']
    dec = []
    for d in range(10):
        lo_, hi_ = d / 10 * pmax, (d + 1) / 10 * pmax
        sel = [r for r in rows if lo_ <= r.get('progress', 0) < hi_ or (d == 9 and r.get('progress', 0) >= hi_)]
        if not sel:
            continue
        rec = dict(decile=d, steps=[sel[0]['step'], sel[-1]['step']], progress=round(sel[-1].get('progress', 0), 4))
        for k in keys:
            v = [r[k] for r in sel if isinstance(r.get(k), (int, float)) and np.isfinite(r[k])]
            if v:
                rec[k] = round(float(np.mean(v)), 4)
        kf = [r['kept'] / r['n'] for r in sel if r.get('n')]
        if kf:
            rec['kept_frac'] = round(float(np.mean(kf)), 4)
        for k in ('conf', 'ego_fraction', 'transition'):
            v = [r[k] for r in sel if isinstance(r.get(k), list) and all(isinstance(x, (int, float)) for x in r[k])]
            if v:
                rec[k] = [round(float(x), 3) for x in np.mean(np.array(v, dtype=float), axis=0)]
        sm = [r['static_map'] for r in sel if isinstance(r.get('static_map'), list)]
        if sm:
            a = np.array(sm[-1], dtype=float)                  # EMA buffer, last value; [agentview, wrist], 7 x 7
            rec['static_av_mean'] = round(float(a[0].mean()), 3)
            w = a[1].reshape(7, 7)
            rec['static_wrist_bottom_centre3'] = round(float(w[-1, 2:5].mean()), 3)
            rec['static_wrist_bottom2'] = round(float(w[-2:].mean()), 3)
        t = np.array([r['time'] for r in sel if 'time' in r]); s = np.array([r['step'] for r in sel if 'time' in r])
        if len(t) > 2:
            rec['s_per_step'] = round(float(np.median(np.diff(t) / np.maximum(np.diff(s), 1))), 3)
        dec.append(rec)
    last_sm = next((r['static_map'] for r in reversed(rows) if isinstance(r.get('static_map'), list)), None)
    nonfinite = [r.get('step') for r in rows if any(isinstance(v, float) and not np.isfinite(v) for v in r.values())]
    return dict(n_rows=len(rows), last_step=rows[-1].get('step'), progress_max=pmax, nonfinite_steps=nonfinite[:20],
                deciles=dec, static_map_last=last_sm)


def readout(rid, run, stage, tag):
    r = dict(id=rid, run=str(run), stage=stage)
    sha = P / f'ckpt_{tag}.sha256'
    r['ckpt_sha256'] = sha.read_text().strip() if sha.exists() else None
    r['paq'] = pa_read(jl(P / f'paq_{tag}.json'))
    r['pap'] = pa_read(jl(P / f'pap_{tag}.json'))
    zq, zp = npz(P / f'paq_{tag}.npz'), npz(P / f'pap_{tag}.npz')
    b = BPP['batch']
    if zq is not None:
        r['loss_q_vs_bpp'] = {c: paired_ratio(zq['L_true'], BPP['L_true'], m, b)
                              for c, m in (('late_low', M_LL), ('all', np.ones_like(M_LL)))}
    if zq is not None and zp is not None:
        r['leak'] = {c: paired_ratio(zp['L_true'], zq['L_true'], m, b)
                     for c, m in (('late_low', M_LL), ('all', np.ones_like(M_LL)))}   # ratio - 1 = leak
    pb = jl(P / f'pbp_{tag}.json')
    r['pb_prime'] = pb and dict(early_key=pb['early_key'], spread_all=pb['spread']['all']['mean'])
    pc = jl(P / f'pc_{tag}.json')
    if pc:
        r['pc_prime'] = {}
        for c, v in pc['cameras'].items():
            th = v['theta']['scale']
            r['pc_prime'][c] = dict(theta_scale=th['mean'], p05=th['p05'], p95=th['p95'], std=th['std'],
                                    theta_constant=bool(th['std'] < 1e-4 or abs(th['p95'] - th['p05']) < 1e-4))
        for c, v in pc['static_map'].items():
            m = np.array(v['map'], dtype=float)
            r['pc_prime'][c].update(static_mean=v['mean'], static_bottom2=v['bottom_two_rows'],
                                    static_bottom_centre3=round(float(m[-1, 2:5].mean()), 3),
                                    map=[[round(x, 2) for x in row] for row in m.tolist()])
    return r


def judge(r):
    d = (r.get('log') or {}).get('deciles') or [{}]
    d9 = d[-1]
    q, lq = r.get('paq'), r.get('loss_q_vs_bpp')
    out = {}
    if q and lq:
        out['primary'] = bool(q['ss'] >= 0.26 and q['lo'] >= 0.15 and q['st_max_abs'] < 0.02
                              and lq['late_low']['ratio'] <= 1.05)
    if r['stage'] == 'S2':
        conf = d9.get('conf') or [None, None]
        pc = r.get('pc_prime') or {}
        av, wr = pc.get('agentview_rgb', {}), pc.get('eye_in_hand_rgb', {})
        g = dict(av_conf=conf[0] is not None and conf[0] >= 0.2,
                 av_static=(d9.get('static_av_mean') or 0) >= 0.7,
                 av_theta=bool(av) and 0.93 <= av['theta_scale'] <= 1.03 and not av['theta_constant'],
                 wrist_theta_not_const=bool(wr) and not wr['theta_constant'],
                 wrist_conf=conf[1] is not None and conf[1] >= 0.15,
                 wrist_bottom_centre3=(d9.get('static_wrist_bottom_centre3') or 0) >= 0.6)
        out['geometry'] = g
        out['geometry_ok'] = all(g.values())
    sh = [x.get('s_hard') for x in d if x.get('s_hard') is not None]
    out['s_hard_ok'] = bool(sh) and sh[-1] >= 0.15 and sh[-1] > sh[0]
    if r.get('pap') and q:
        out['flag_prior_lt_half_q'] = r['pap']['ss'] < 0.5 * q['ss']
    if r.get('leak'):
        out['flag_leak_gt_10pct'] = r['leak']['late_low']['ratio'] - 1 > 0.10
    return out


table = []
for rid, var in SMOKES:
    run = RUNS / f'k7_v75_{rid}_ep2'
    if not run.exists():
        continue
    r = readout(rid, run, 'S1' if var == 'S1' else 'S2', rid)
    r['variant'] = var
    prog = jl(run / 'progress.rank0.json') or {}
    r.update(status=prog.get('status'), peak_GB=round((prog.get('peak_cuda_allocated_bytes') or 0) / 1e9, 1))
    r['log'] = logsum(run)
    r['judge'] = judge(r)
    table.append(r)
run = RUNS / 'k7_v75_C0full'
if run.exists():
    full_log = logsum(run)
    for N in (4, 6, 8, 13):
        tag = f'C0full_ep{N}'
        if not (P / f'paq_{tag}.json').exists():
            continue
        r = readout(tag, run, 'S2', tag)
        r['variant'] = 'S2 ws6'
        r['log'] = dict(deciles=[x for x in full_log['deciles'] if x['progress'] <= N / 13 + 1e-3][-1:] or full_log['deciles'][:1])
        r['judge'] = judge(r)
        table.append(r)
    json.dump(full_log, open(OUT / 'C0full_log.json', 'w'), indent=1)
for r in table:
    json.dump(r, open(OUT / f"{r['id']}.json", 'w'), indent=1, default=str)
json.dump(table, open(OUT / 'all.json', 'w'), indent=1, default=str)


def f(x):
    return '—' if x is None else f'{100 * x:+.1f}%'


print("| id | P-a'' q Δss (CI) | max|Δst| | prior Δss | leak late∧low | loss_q/BPP late∧low | θ av / wrist (const?) | "
      "conf av / wrist d9 | static av mean / wrist bc3 d9 | S_hard d0→d9 | nec_hard d9 | P-b' near | PRIMARY | geom |")
for r in table:
    q, p, lk, lq = r.get('paq'), r.get('pap'), r.get('leak'), r.get('loss_q_vs_bpp')
    d = r['log']['deciles'] or [{}]
    d0, d9 = d[0], d[-1]
    pc = r.get('pc_prime') or {}
    th = ' / '.join(f"{v['theta_scale']:.3f}{'(C)' if v['theta_constant'] else ''}" for v in pc.values()) or '—'
    conf = d9.get('conf') or ['—', '—']
    j = r['judge']
    print(f"| {r['id']} | " + (f"{f(q['ss'])} ({f(q['lo'])}, {f(q['hi'])})" if q else '—') + ' | '
          + (f"{100 * q['st_max_abs']:.2f}%" if q else '—') + f" | {f(p['ss']) if p else '—'} | "
          + (f"{f(lk['late_low']['ratio'] - 1)}" if lk else '—') + ' | '
          + (f"{lq['late_low']['ratio']:.3f}" if lq else '—') + f' | {th} | {conf[0]} / {conf[1]} | '
          + f"{d9.get('static_av_mean')} / {d9.get('static_wrist_bottom_centre3')} | {d0.get('s_hard')}→{d9.get('s_hard')} | "
          + f"{d9.get('nec_acc_hard')} | " + (f"{r['pb_prime']['early_key']['match_rate']:.3f}" if r.get('pb_prime') else '—')
          + f" | {j.get('primary')} | {j.get('geometry_ok')} |")
