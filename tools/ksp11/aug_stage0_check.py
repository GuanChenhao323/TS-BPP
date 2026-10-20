#!/usr/bin/env python3
"""Stage 0 segmentation of relocation-augmented demos (runbook Phase 1i item 3, point 5): the frozen Chain Stage 0
(enc.events on the demo's world view, exactly as tools/ksp9/k9_gate_a.py demo_world) on every aug demo and on its
source demo; per aug demo K_hard, plateau edges, and the comparison with its source (same K, edges within +-1 chunk).
usage: aug_stage0_check.py --bpp-root BPP --stage0 CKPT --aug-raw ROOT --aug-256 ROOT --manifest M [M ...] --out OUT.json"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bpp-root', required=True)
    ap.add_argument('--stage0', required=True)
    ap.add_argument('--aug-raw', required=True)
    ap.add_argument('--aug-256', required=True)
    ap.add_argument('--manifest', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--world-key', default='agentview_world_256')
    args = ap.parse_args()
    import torch
    from omegaconf import OmegaConf
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ksp9'))
    import k9_gate_a as GA
    from ksp.eval import libero_rollout as lr
    from ksp.eval import prompt_transforms as pt
    from ksp9.imagesrc import map_path, swap_rgb_source
    dev = 'cuda'
    policy, cfg, _ = lr.load_policy('ksp9', Path(args.stage0), args.bpp_root, state_key='auto')
    policy.eval().to(dev)
    enc = policy.obs_encoder
    plateau = getattr(enc, 'extractor', 'gates') == 'plateau'
    shape_meta = cfg.shape_meta
    base_map = OmegaConf.to_container(OmegaConf.select(cfg, 'ksp9_data.image_root_map'), resolve=True)
    rgb_suffix = OmegaConf.select(cfg, 'ksp9_data.rgb_suffix', default='_256')
    aug_map = {'from': args.aug_raw, 'to': args.aug_256}
    cache = Path(args.out).parent / 'cache_stage0'

    def evs_of(record, root_map, keys):
        ps = lr.PromptSource(record, shape_meta, roles=['train'], cache_dir=cache, time_protocol='r1_post_action')
        swap_rgb_source(ps.view, [ps.sampler], root_map, rgb_suffix)
        ps.mask_path = map_path(ps.hdf5_path, root_map)
        out = {}
        for i in range(ps.n_prompts):
            key = ps.demo_key(i)
            if keys is not None and key not in keys:
                continue
            cp = pt.chunk_identity(ps.raw_actions(i))
            with torch.no_grad():
                W, Wp = GA.demo_world(policy, ps, i, cp.frames, 'agentview_robot_mask', dev, args.world_key)
                ev = enc.events(W, Wp, stochastic=False)
            edges = [int(b) for b in (ev['edges'] if plateau else [])]
            out[key] = dict(K=int(ev['K_hard']), edges=edges, n_chunks=int(len(cp.frames)))
        return out

    rows = []
    for mf in args.manifest:
        aug = json.loads(Path(mf).read_text())
        src_m = json.loads(Path(aug['aug']['source_canonical'] + '.manifest.json').read_text())
        a = evs_of(aug, aug_map, None)
        srcs = sorted({e['aug_of'] for e in aug['episodes']})
        s = evs_of(src_m, base_map, set(srcs))
        for e in aug['episodes']:
            r, o = a[e['demo_key']], s.get(e['aug_of'])
            same_k = o is not None and r['K'] == o['K']
            match = None
            if o is not None and o['edges']:
                match = float(np.mean([min(abs(x - y) for y in r['edges']) <= 1 for x in o['edges']])) if r['edges'] else 0.0
            rows.append(dict(task=Path(aug['canonical_path']).name, demo=e['demo_key'], src=e['aug_of'], mode=e['aug_mode'],
                             distance=e['aug_distance'], K=r['K'], K_src=None if o is None else o['K'], same_K=same_k,
                             edges=r['edges'], edges_src=None if o is None else o['edges'], src_edge_recall_pm1=match))
    summ = dict(n=len(rows), frac_same_K=float(np.mean([r['same_K'] for r in rows])) if rows else None,
                mean_src_edge_recall_pm1=float(np.mean([r['src_edge_recall_pm1'] for r in rows
                                                        if r['src_edge_recall_pm1'] is not None])) if rows else None)
    Path(args.out).write_text(json.dumps(dict(summary=summ, rows=rows), indent=1))
    print(json.dumps(summ))


if __name__ == '__main__':
    main()
