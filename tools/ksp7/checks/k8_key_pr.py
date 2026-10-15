#!/usr/bin/env python3
"""v8.2 smoke gate (design/v8_insight_fable.md §M.8): keys the MODEL compiles from a prompt vs the teacher keys of the
world sidecar, and invariance of the compile under prompt transforms. GPU, eval only.

For every prompt demo of the given task manifests (roles), for every transform (identity, pause_long, speed_0.5, retry,
mixed): build the eval prompt exactly as eval_run does (ksp7.eval_prompt, world mode), let the policy compile it
(policy.prompt), map the compiled key steps to SOURCE frames, and compare
  * with the teacher keys (ksp7.world.world_labels on the stored demo + sidecar): precision / recall, same kind and
    |source-step difference| <= 20, per kind and per task;
  * with the keys compiled from the clean prompt: set Jaccard (invariance of the compile).
usage: k8_key_pr.py --ckpt CKPT --bpp-root BPP --sidecar DIR --manifest M1.json ... --roles test --out OUT.json
       [--max-demos 5] [--transforms identity pause_long speed_0.5 retry mixed]
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
for sub in ('implementation', 'tools'):
    if str(REPO / sub) not in sys.path:
        sys.path.insert(0, str(REPO / sub))


def jaccard(steps_a, kinds_a, steps_b, kinds_b, tol=20):
    from ksp7 import world as W
    m = W.align_keys(np.asarray(steps_a), np.asarray(kinds_a), np.asarray(steps_b), np.asarray(kinds_b), tol)
    tp = int((m >= 0).sum())
    den = len(steps_a) + len(steps_b) - tp
    return tp / den if den else 1.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ckpt', type=Path, required=True)
    ap.add_argument('--bpp-root', type=Path, required=True)
    ap.add_argument('--sidecar', type=Path, required=True)
    ap.add_argument('--manifest', type=Path, nargs='+', required=True)
    ap.add_argument('--roles', nargs='+', default=['test'])
    ap.add_argument('--max-demos', type=int, default=5)
    ap.add_argument('--transforms', nargs='+', default=['identity', 'pause_long', 'speed_0.5', 'retry', 'mixed'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    import torch
    from omegaconf import OmegaConf
    from ksp.eval import libero_rollout as lr
    from ksp.eval import prompt_transforms as pt
    from ksp7 import eval_prompt as ep
    from ksp7 import world as W

    policy, cfg, info = lr.load_policy('ksp7', args.ckpt, args.bpp_root, state_key='model')
    policy.eval().cuda()
    user_plan = OmegaConf.select(cfg, 'ksp_data.plan', default=None)
    plan_cfg = ep.resolve_plan_config(OmegaConf.to_container(user_plan, resolve=True) if user_plan is not None else None)
    if plan_cfg.get('mode') != 'world':
        raise SystemExit('checkpoint is not a v8.2 (plan mode world) model')
    wcfg = plan_cfg.get('world')
    side = W.WorldSidecar(args.sidecar)
    shape_meta = cfg.task.shape_meta
    rows, skipped = [], collections.Counter()
    cache_dir = Path(tempfile.mkdtemp(prefix='k8_key_pr_')) / 'cache'
    for mpath in args.manifest:
        record = json.loads(Path(mpath).read_text())
        psource = lr.PromptSource(record, shape_meta, roles=args.roles, cache_dir=cache_dir,
                                  time_protocol='r1_post_action')
        try:
            for pidx in range(min(psource.n_prompts, args.max_demos)):
                uid = psource.episode_uid(pidx)
                if uid not in side:
                    skipped['no_sidecar'] += 1
                    continue
                actions = psource.raw_actions(pidx)
                cand0 = W.candidates(actions, wcfg)
                w = side.track(uid, wcfg).truncate(len(actions))
                try:
                    w = W.kinematic_holding(w, actions, psource.raw_lowdim(pidx, 'ee_pos'), wcfg)
                except (KeyError, ValueError):
                    skipped['no_ee_pos_kinematic_holding'] += 1
                lab = W.world_labels(w, cand0, wcfg)
                tk = W.teacher_keys(lab)
                t_steps, t_kinds = cand0['steps'][tk['index']], tk['kinds']
                clean = None
                for tname in args.transforms:
                    try:
                        cp = pt.apply_transform(tname, actions, seed=pt.transform_seed(args.seed, record['task_uid'], uid))
                    except pt.TransformNotApplicable:
                        skipped[f'na_{tname}'] += 1
                        continue
                    prompt_np, _, pinfo = ep.build_ksp7_prompt(cp, [psource.accessor(pidx)], plan_cfg)
                    with torch.no_grad():
                        policy.prompt(lr.ksp7_prompt_to_torch(prompt_np, policy.device))
                    comp = policy.obs_encoder.compiled
                    _, frames, _, _ = ep.full_rate_sequence(cp)
                    k_src = np.asarray(frames)[np.asarray(comp['key_steps'], np.int64)]
                    k_kinds = np.asarray(comp['key_kinds'], np.int64)
                    m = W.align_keys(k_src, k_kinds, t_steps, t_kinds)
                    pr = W.precision_recall(m, len(k_src), len(t_steps))
                    per_kind = {}
                    for kd, name in enumerate(W.KIND_NAMES[:3]):
                        sel_p, sel_t = k_kinds == kd, t_kinds == kd
                        mk = W.align_keys(k_src[sel_p], k_kinds[sel_p], t_steps[sel_t], t_kinds[sel_t])
                        per_kind[name] = W.precision_recall(mk, int(sel_p.sum()), int(sel_t.sum()))
                    row = dict(task_uid=record['task_uid'], episode_uid=uid, transform=tname, n_candidates=pinfo['n'],
                               compiled=list(zip(k_src.tolist(), k_kinds.tolist())),
                               teacher=list(zip(t_steps.tolist(), t_kinds.tolist())), per_kind=per_kind, **pr)
                    if tname == 'identity':
                        clean = (k_src, k_kinds)
                    elif clean is not None:
                        row['jaccard_vs_clean'] = jaccard(k_src, k_kinds, clean[0], clean[1])
                    rows.append(row)
                    print(json.dumps({k: row[k] for k in ('task_uid', 'transform', 'precision', 'recall')}
                                     | ({'jaccard': row['jaccard_vs_clean']} if 'jaccard_vs_clean' in row else {})),
                          flush=True)
        finally:
            psource.close()

    def agg(sel):
        tp = sum(r['tp'] for r in sel)
        npred = sum(r['n_pred'] for r in sel)
        nref = sum(r['n_ref'] for r in sel)
        out = dict(n=len(sel), precision=tp / npred if npred else None, recall=tp / nref if nref else None)
        jac = [r['jaccard_vs_clean'] for r in sel if 'jaccard_vs_clean' in r]
        if jac:
            out['jaccard_vs_clean_mean'] = float(np.mean(jac))
        for name in W.KIND_NAMES[:3]:
            tpk = sum(r['per_kind'][name]['tp'] for r in sel)
            npk = sum(r['per_kind'][name]['n_pred'] for r in sel)
            nrk = sum(r['per_kind'][name]['n_ref'] for r in sel)
            out[name] = dict(precision=tpk / npk if npk else None, recall=tpk / nrk if nrk else None, n_ref=nrk)
        return out

    by_t = {t: agg([r for r in rows if r['transform'] == t]) for t in args.transforms}
    tasks = sorted({r['task_uid'] for r in rows})
    by_task = {u: agg([r for r in rows if r['task_uid'] == u and r['transform'] == 'identity']) for u in tasks}
    gate = by_t.get('identity', {})
    res = dict(ckpt=str(args.ckpt), roles=args.roles, by_transform=by_t, by_task_clean=by_task, skipped=dict(skipped),
               gate_clean_pr_ge_0_9=bool(gate.get('precision') is not None and gate['precision'] >= 0.9
                                         and gate.get('recall') is not None and gate['recall'] >= 0.9),
               gate_invariance_ge_0_95=all(v.get('jaccard_vs_clean_mean', 1.0) >= 0.95
                                           for t, v in by_t.items() if t != 'identity'),
               rows=rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: v for k, v in res.items() if k != 'rows'}, indent=1, default=float))


if __name__ == '__main__':
    main()
