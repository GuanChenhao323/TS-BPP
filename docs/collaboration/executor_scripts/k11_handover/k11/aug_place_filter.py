#!/usr/bin/env python3
"""Fable e00bd05 lever (1), prepare only: placement-quality filter for the kept aug episodes (count, nothing deleted).

Per kept episode and per place subtask (object -> target):
  rel_aug = final position of the placed object relative to its landmark object (fixture / region target: world frame, the
            fixture does not move), at the episode's last stored state; rel_src = the same in the source demo's last state;
  place_err = |rel_aug - rel_src| (3-D, m); the episode's place_err = max over its place subtasks.
Carry tracking error: |commanded EE target (abs_actions[:, :3]) - EE before the step (ee_pos[t-1])| over the steps where the
gripper command is closed (one closed interval per grasp); reported as mean and p95 per episode (max over carries).
Second variant (lag-free): |target - EE AFTER the step (ee_pos[t])| (the first one includes the one-step lead of the
target, ~ the per-step EE speed, so it is >= ~1 cm during any carry).
Survivors: place_err <= 1 cm AND carry tracking < 8 mm (both the mean and the p95 variant are counted).

usage: aug_place_filter.py --aug-root R --canon C --bpp-root B --tools T --out OUT.json [--workers 6]
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np


def closed_intervals(g):
    c = np.asarray(g) > 0
    iv, s = [], None
    for t, v in enumerate(c):
        if v and s is None:
            s = t
        if not v and s is not None:
            iv.append((s, t)); s = None
    if s is not None:
        iv.append((s, len(c)))
    return iv


def one_task(spec):
    sys.path[:0] = [spec['tools'] + p for p in ('', '/ksp7', '/ksp11', '/data256')] + [str(Path(spec['tools']).parent / 'implementation')]
    import h5py
    from gen_aug_demos import Env
    from gen_k8_world_sidecar import _libero_config
    from ksp.eval import libero_state as ls
    h5, src_h5 = spec['hdf5'], spec['src_hdf5']
    _libero_config(Path(spec['bpp_root']), Path(src_h5).parent.parent)
    bddl = (Path(spec['bpp_root']) / 'behavior_prompting/train_network/env/libero/bddl_files' / Path(h5).parent.name
            / Path(h5).name.replace('_demo.hdf5', '.bddl'))
    env = Env(spec['bpp_root'], bddl, ['/chiliocosm/assets/'])
    out, loaded, src_rel = [], None, {}
    with h5py.File(h5, 'r') as f, h5py.File(src_h5, 'r') as fs:
        keys = sorted(f['data'].keys(), key=lambda k: int(k[5:]))
        for key in keys:
            g = f[f'data/{key}']
            m = json.loads(g.attrs['aug_meta'])
            subs = [s for s in m['subtasks'] if s['obj'] and s['place_target']]
            xml = g.attrs['model_file']
            if loaded != m['src_demo']:            # one scene per source demo (same model_file for its children)
                env.load(xml, int(g.attrs.get('seed', 0)))
                loaded = m['src_demo']

            def rel(state):
                env.set_state(state)
                r = {}
                for s in subs:
                    p = ls.object_pose(env.inner, s['obj'])[0]
                    q = ls.object_pose(env.inner, s['landmark'])[0] if s['landmark'] else np.zeros(3)
                    r[s['k']] = np.asarray(p, float) - np.asarray(q, float)
                return r
            if m['src_demo'] not in src_rel:
                src_rel[m['src_demo']] = rel(np.asarray(fs[f"data/{m['src_demo']}/states"][-1]))
                env.load(xml, int(g.attrs.get('seed', 0)))
            ra = rel(np.asarray(g['states'][-1]))
            rs = src_rel[m['src_demo']]
            perr = {k: float(np.linalg.norm(ra[k] - rs[k])) for k in ra}
            tgt = np.asarray(g['abs_actions'][:, :3]); ee = np.asarray(g['obs/ee_pos'])
            tr = np.r_[np.nan, np.linalg.norm(tgt[1:] - ee[:-1], axis=1)]
            carries = [tr[a:b] for a, b in closed_intervals(g['actions'][:, 6]) if b - a >= 5]
            cm = max((float(np.nanmean(c)) for c in carries), default=np.nan)
            cp = max((float(np.nanpercentile(c, 95)) for c in carries), default=np.nan)
            tr2 = np.linalg.norm(tgt - ee, axis=1)          # lag-free: target vs EE AFTER the step
            c2 = [tr2[a:b] for a, b in closed_intervals(g['actions'][:, 6]) if b - a >= 5]
            cm2 = max((float(np.mean(c)) for c in c2), default=np.nan)
            cp2 = max((float(np.percentile(c, 95)) for c in c2), default=np.nan)
            out.append(dict(task=m['task'], key=key, src=m['src_demo'], mode=m['mode'], distance=m['distance'],
                            direction=m.get('direction'), place_err=max(perr.values()) if perr else np.nan,
                            place_err_per=perr, targets={s['k']: s['place_target'] for s in subs},
                            carry_mean=cm, carry_p95=cp, carry_post_mean=cm2, carry_post_p95=cp2, n_carry=len(carries)))
    env.env.close()
    return out


def main():
    ap = argparse.ArgumentParser()
    for a in ('--aug-root', '--canon', '--bpp-root', '--tools', '--out'):
        ap.add_argument(a, required=True)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()
    files = sorted(glob.glob(f'{a.aug_root}/libero_gen_goal_chain_hdf5/**/*_demo.hdf5', recursive=True))
    if a.limit:
        files = files[:a.limit]
    specs = [dict(hdf5=h, src_hdf5=h.replace(a.aug_root, a.canon), bpp_root=a.bpp_root, tools=a.tools) for h in files]
    import multiprocessing as mp
    rows = []
    with mp.get_context('spawn').Pool(a.workers) as pool:
        for r in pool.imap_unordered(one_task, specs):
            rows += r
            print(json.dumps(dict(task=r[0]['task'][:60] if r else None, n=len(r), done=len(rows))), flush=True)
    pe = np.array([r['place_err'] for r in rows]); cm = np.array([r['carry_mean'] for r in rows])
    cp = np.array([r['carry_p95'] for r in rows])
    cm2 = np.array([r['carry_post_mean'] for r in rows]); cp2 = np.array([r['carry_post_p95'] for r in rows])
    ok = pe <= 0.01
    summ = dict(n=len(rows),
                place_le_1cm=int((pe <= 0.01).sum()),
                carry_mean_lt_8mm=int((cm < 0.008).sum()), carry_p95_lt_8mm=int((cp < 0.008).sum()),
                survive_place_and_carry_mean=int(((pe <= 0.01) & (cm < 0.008)).sum()),
                survive_place_and_carry_p95=int(((pe <= 0.01) & (cp < 0.008)).sum()),
                carry_post_mean_lt_8mm=int((cm2 < 0.008).sum()), carry_post_p95_lt_8mm=int((cp2 < 0.008).sum()),
                survive_place_and_post_mean=int((ok & (cm2 < 0.008)).sum()),
                survive_place_and_post_p95=int((ok & (cp2 < 0.008)).sum()),
                carry_post_mean_pct={q: round(float(np.nanpercentile(cm2, q)) * 1000, 1) for q in (25, 50, 75, 90, 95)},
                carry_post_p95_pct={q: round(float(np.nanpercentile(cp2, q)) * 1000, 1) for q in (25, 50, 75, 90, 95)},
                place_err_pct={q: round(float(np.nanpercentile(pe, q)) * 1000, 1) for q in (25, 50, 75, 90, 95)},
                carry_mean_pct={q: round(float(np.nanpercentile(cm, q)) * 1000, 1) for q in (25, 50, 75, 90, 95)},
                carry_p95_pct={q: round(float(np.nanpercentile(cp, q)) * 1000, 1) for q in (25, 50, 75, 90, 95)})
    json.dump(dict(summary=summ, rows=rows), open(a.out, 'w'), default=float)
    print('SUMMARY', json.dumps(summ), flush=True)
    print('PLACE_FILTER_DONE', flush=True)


if __name__ == '__main__':
    main()
