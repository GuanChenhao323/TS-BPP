"""v8.2 day-1 check (CPU, no model): teacher keys from the world sidecar on every training demo of a run.

Per task: teacher-key kind sequences across its demos (query rows get targets only where the query demo has the same
sequence as the prompt), label-valid fraction (= share of ordered prompt/query demo pairs with identical sequences),
candidates per demo, change / persist rates, demos missing from the sidecar. Run before the v8.2 smoke; the
non-gripper tasks (push, drawer, knob) must now have keys.
usage: k8_world_stats.py --run RUN --sidecar DIR --out OUT.json"""
import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import k7_probes as P   # noqa: E402  (also puts implementation/ on sys.path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--sidecar', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    from omegaconf import OmegaConf
    from ksp7.data import segment_raw_lowdim
    from ksp7 import world as W
    cfg = OmegaConf.load(args.run / 'resolved_config.yaml')
    wcfg = OmegaConf.select(cfg, 'ksp_data.plan.world', default=None)
    wcfg = OmegaConf.to_container(wcfg, resolve=True) if wcfg is not None else None
    side = W.WorldSidecar(args.sidecar)
    env = P.build_ksp7(cfg, args.run)
    try:
        bd = env['batched']
        sampler = bd.dataset.sampler
        rows, per_task, missing = [], {}, collections.Counter()
        native_w = []                                   # §M.11: native window path length at gripper crossings
        hold_stats = {}                                 # §N.1 kinematic holds / drift mid-span
        for name, (qi, qe, pi, pe) in sorted(bd._plans.items()):
            seqs = []
            for e in sorted({int(x) for x in np.asarray(qe).tolist()}):
                uid = str(bd._episode_uids[e])
                tidx = [t for t, ep in enumerate(sampler.task_to_episode_idxs) if int(ep) == e]
                if not tidx:
                    continue
                if uid not in side:
                    missing[name] += 1
                    continue
                actions, low = segment_raw_lowdim(sampler, tidx[0])
                cand = W.candidates(actions, wcfg)
                native_w.extend(W.native_window_lengths(actions, cand, wcfg).tolist())
                w = side.track(uid, wcfg).truncate(len(actions))
                n_flag = int(w.held.any(axis=0).sum())
                if 'ee_pos' in low:
                    w = W.kinematic_holding(w, actions, low['ee_pos'], wcfg, stats=hold_stats)
                kin_added = int(w.held.any(axis=0).sum()) - n_flag
                lab = W.world_labels(w, cand, wcfg)
                order = lab['teacher_order']
                kinds = tuple(W.KIND_NAMES[int(lab['teacher_kind'][k])] for k in order)
                seqs.append(kinds)
                rows.append(dict(task=name, episode_uid=uid, T=int(cand['T']), n_cand=int(len(cand['steps'])),
                                 keys=[[int(cand['steps'][k]), W.KIND_NAMES[int(lab['teacher_kind'][k])]] for k in order],
                                 change_rate=float(lab['change'][lab['change_mask']].mean()) if lab['change_mask'].any() else 0.0,
                                 n_persist=int(lab['persist'].sum()), kinematic_held_objects_added=kin_added))
            cnt = collections.Counter(seqs)
            total = sum(cnt.values())
            same = sum(c * (c - 1) for c in cnt.values()) / max(1, total * (total - 1))
            per_task[name] = dict(demos=total, kinds=[[list(k), c] for k, c in cnt.most_common()],
                                  label_valid_fraction=same, missing=missing.get(name, 0))
        frac = [v['label_valid_fraction'] for v in per_task.values()]
        res = dict(run=str(args.run), sidecar=str(args.sidecar), tasks=len(per_task), demos=len(rows),
                   label_valid_fraction_mean=float(np.mean(frac)) if frac else None,
                   tasks_below_0_8=[k for k, v in per_task.items() if v['label_valid_fraction'] < 0.8],
                   tasks_without_effect_keys=[k for k, v in per_task.items()
                                              if v['kinds'] and all(len(s) <= 1 for s, _ in v['kinds'])],
                   n_keys_hist=dict(collections.Counter(len(r['keys']) for r in rows)),
                   n_cand_mean=float(np.mean([r['n_cand'] for r in rows])) if rows else None,
                   missing_total=int(sum(missing.values())), kinematic_hold_stats=hold_stats,
                   # §M.11: the frozen chunk window of this suite -> pass it to train_ksp7.py --arc-window-m
                   # median native-window path length (physical commanded set-point path, m); no clamp: the window
                   # only has to be the same constant at training and test
                   arc_window_m=float(np.median(native_w)) if native_w else None,
                   native_window_quantiles_m=[float(np.quantile(native_w, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)]
                   if native_w else None,
                   per_task=per_task, rows=rows)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=1))
        print(json.dumps({k: v for k, v in res.items() if k not in ('per_task', 'rows')}, indent=1))
    finally:
        env['stack'].close()


if __name__ == '__main__':
    main()
