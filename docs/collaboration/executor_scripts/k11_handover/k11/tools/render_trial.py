#!/usr/bin/env python3
"""Offline re-render of held-out eval trials (diagnostic pictures only): seed 7 / reset / init state exactly as the native
runner, the logged relocation teleports (trial json), then open-loop replay of the logged per-step actions
(trials/<task>/init_XXX.npz 'action', settling + policy phase). Verified per trial: max |eef_pos replay - logged|.
Writes one PNG strip per trial (agentview 256, every --every steps, labelled).
usage: render_trial.py --bpp-root BPP --trial T.json [T.json ...] --out DIR [--every 40]"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bpp-root', required=True)
    ap.add_argument('--trial', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--every', type=int, default=40)
    ap.add_argument('--size', type=int, default=256)
    args = ap.parse_args()
    import cv2
    import torch
    bpp = Path(args.bpp_root)
    from behavior_prompting.train_network.env_runner.libero_image_runner import create_env
    from ksp.eval import libero_state as ls
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = []
    for tj in args.trial:
        tj = Path(tj)
        meta = json.loads(tj.read_text())
        z = np.load(tj.with_suffix('.npz'))
        task = tj.parent.name.replace('_demo', '')
        view = 'libero_goal_chain_selected_view'
        os.environ['LIBERO_CONFIG_PATH'] = str(tj.parents[2] / 'libero_config')
        bddl = bpp / 'behavior_prompting/train_network/env/libero/bddl_files' / view / f'{task}.bddl'
        init = torch.load(bpp / 'behavior_prompting/train_network/env/libero/init_files' / view / f'{task}.pruned_init',
                          weights_only=False)[int(meta['init_index'])]
        env = create_env(str(bddl), 128, 128, control_delta=True, enable_render=True)
        env.register_init_state(None)
        env.seed(7)
        env.reset()
        env.register_init_state(init)
        env.reset()
        inner = env.env
        rel = meta.get('relocation') or {}
        names = list(meta.get('object_names') or [])
        for o in rel.get('objects', []):
            if o.get('applied'):
                q = z['obj_quat'][0][names.index(o['name'])]
                ls.set_object_pose(inner, o['name'], np.asarray(o['to_pos']), np.asarray(q))
        inner.sim.forward()
        acts = z['action']
        frames, dev = [], []
        for k in range(1, len(acts)):
            if (k - 1) % args.every == 0:
                frames.append((k - 1, inner.sim.render(camera_name='agentview', height=args.size, width=args.size)[::-1]))
            env.step(acts[k])
            eef = np.asarray(inner._get_observations()['robot0_eef_pos'], float)
            dev.append(float(np.linalg.norm(eef - z['eef_pos'][k])))
        frames.append((len(acts) - 1, inner.sim.render(camera_name='agentview', height=args.size, width=args.size)[::-1]))
        env.close()
        cols = 8
        rows = int(np.ceil(len(frames) / cols))
        S = args.size
        canvas = np.full((rows * S, cols * S, 3), 255, np.uint8)
        for i, (t, f) in enumerate(frames):
            f = np.ascontiguousarray(f)
            cv2.putText(f, f't={t}', (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            canvas[(i // cols) * S:(i // cols + 1) * S, (i % cols) * S:(i % cols + 1) * S] = f
        cell = tj.parents[2].name
        name = f'{cell}__{task[:60]}__init{int(meta["init_index"]):03d}__{"succ" if meta.get("success") else "fail"}.png'
        cv2.imwrite(str(out / name), canvas[:, :, ::-1])
        r = dict(png=name, cell=cell, task=task, init=int(meta['init_index']), success=bool(meta.get('success')),
                 steps=len(acts), replay_eef_dev_max=round(max(dev), 4), replay_eef_dev_mean=round(float(np.mean(dev)), 5),
                 relocation=[(o['name'], o.get('applied')) for o in rel.get('objects', [])])
        summary.append(r)
        print(json.dumps(r), flush=True)
    (out / 'render_summary.json').write_text(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
