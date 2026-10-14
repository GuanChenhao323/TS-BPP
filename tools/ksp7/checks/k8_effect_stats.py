"""v8 E1 CPU check: Tier-1 effect keys on every training demo of a run (no GPU, no model).

Reports per task: key-kind sequences across its demos (the self-supervision needs prompt and query demos of a task
to share them), key counts, rejected contact pairs and why, and the fraction of query/prompt pairs with identical
kinds (= the fraction of training rows that receive effect labels). Run before the v8 smoke.
usage: k8_effect_stats.py --run RUN --out OUT.json"""
import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import k7_probes as P   # noqa: E402  (also applies K7_IMPL to sys.path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    from omegaconf import OmegaConf
    from ksp7.data import segment_raw_lowdim
    from ksp7.effects import KIND_NAMES, effect_plan
    cfg = OmegaConf.load(args.run / 'resolved_config.yaml')
    eff_cfg = OmegaConf.select(cfg, 'ksp_data.plan.effect', default=None)
    eff_cfg = OmegaConf.to_container(eff_cfg, resolve=True) if eff_cfg is not None else None
    env = P.build_ksp7(cfg, args.run)
    try:
        bd = env['batched']
        sampler = bd.dataset.sampler
        rows, per_task = [], {}
        for name, (qi, qe, pi, pe) in sorted(bd._plans.items()):
            seqs = []
            # every demo of this task that appears as a query episode (prompt demos are a subset of the same pool)
            eps = sorted({int(e) for e in np.asarray(qe).tolist()})
            for e in eps:
                tidx = [t for t, ep in enumerate(sampler.task_to_episode_idxs) if int(ep) == e]
                if not tidx:
                    continue
                actions, low = segment_raw_lowdim(sampler, tidx[0])
                ep_plan = effect_plan(actions, low.get('ee_pos'), low.get('ee_ori'), eff_cfg)
                kinds = tuple(KIND_NAMES[k] for k in ep_plan.kinds)
                seqs.append(kinds)
                rows.append(dict(task=name, episode=e, T=int(ep_plan.T), n=int(ep_plan.n), kinds=list(kinds),
                                 events=ep_plan.event_steps.astype(int).tolist(),
                                 rejected=[p['reason'] for p in ep_plan.pairs if not p['effect']]))
            cnt = collections.Counter(seqs)
            total = sum(cnt.values())
            same_pairs = sum(c * (c - 1) for c in cnt.values()) / max(1, total * (total - 1))
            per_task[name] = dict(demos=total, kinds=[[list(k), c] for k, c in cnt.most_common()],
                                  label_valid_fraction=same_pairs)
        frac = [v['label_valid_fraction'] for v in per_task.values()]
        rej = collections.Counter(r for row in rows for r in row['rejected'])
        res = dict(run=str(args.run), tasks=len(per_task), demos=len(rows),
                   label_valid_fraction_mean=float(np.mean(frac)) if frac else None,
                   tasks_below_0_8=[k for k, v in per_task.items() if v['label_valid_fraction'] < 0.8],
                   n_keys_hist=dict(collections.Counter(r['n'] for r in rows)), rejected_reasons=dict(rej),
                   per_task=per_task, rows=rows)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=1))
        print(json.dumps({k: v for k, v in res.items() if k not in ('per_task', 'rows')}, indent=1))
    finally:
        env['stack'].close()


if __name__ == '__main__':
    main()
