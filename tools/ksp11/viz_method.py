#!/usr/bin/env python3
"""Method-figure visualisation of one held-out eval trial (diagnostics only, no model rerun): v11 internals logged by
--log-attention, next to BPP on the same task / init.

  (a) progress: prompt chunk strip (frames at each 20-step chunk of the prompt demo); ours: attention over prompt chunks
      per policy call (heat map) + the Stage-0 HSMM world coordinate p_t = k + rho mapped onto the chunk axis; BPP: its
      attention over prompt chunks for the same task / init; true sub-task completions (simulator stage predicates).
  (b) key-state candidates: prompt frames at the candidate chunks, kind, learned gate g.
  (d) correspondence: current frames (exact replay of the logged actions) at a few calls with each candidate's predicted
      location m = (x, y) (normalised, upright world view) drawn in its kind colour, size ~ confidence kappa.

usage: viz_method.py --bpp-root BPP --ours T.json [--bpp T.json] --data256 ROOT --out PNG
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

KIND_COLORS = {'first': '#4c78a8', 'random': '#9d9d9d', 'transit_start': '#59a14f', 'transit_end': '#76b7b2',
               'grasp': '#e15759', 'release': '#f28e2b', 'last': '#b07aa1'}
KIND_NAMES = ['first', 'last', 'grasp', 'release', 'transit_start', 'transit_end', 'random']   # fallback index order


def load_trial(path):
    path = Path(path)
    meta = json.loads(path.read_text())
    z = dict(np.load(path.with_suffix('.npz'), allow_pickle=True))
    return meta, z


def prompt_frames(meta, data256):
    """agentview 256 frames of the prompt demo (upright)."""
    import h5py
    uid = meta['prompt_episode_uid']                      # repo::rel/path.hdf5::demo_k
    _, rel, key = uid.split('::')
    rel = rel.replace('demonstration_data/', '')
    cands = list(Path(data256).rglob(Path(rel).name))
    with h5py.File(cands[0], 'r') as f:
        g = f['data'][key]['obs']
        k = 'agentview_rgb_256' if 'agentview_rgb_256' in g else 'agentview_rgb'
        fr = np.asarray(g[k])
    return fr[:, ::-1]


def replay_frames(meta, z, steps, bpp_root, trial_path, size=256):
    """Exact replay (seed 7 / reset / init / logged relocation / logged actions) -> {step: upright agentview}."""
    import torch
    from behavior_prompting.train_network.env_runner.libero_image_runner import create_env
    from ksp.eval import libero_state as ls
    trial_path = Path(trial_path)
    os.environ['LIBERO_CONFIG_PATH'] = str(trial_path.parents[2] / 'libero_config')
    task = trial_path.parent.name.replace('_demo', '')
    view = 'libero_goal_chain_selected_view'
    bpp = Path(bpp_root)
    bddl = bpp / 'behavior_prompting/train_network/env/libero/bddl_files' / view / f'{task}.bddl'
    init = torch.load(bpp / 'behavior_prompting/train_network/env/libero/init_files' / view / f'{task}.pruned_init',
                      weights_only=False)[int(meta['init_index'])]
    env = create_env(str(bddl), 128, 128, control_delta=True, enable_render=True)
    env.register_init_state(None); env.seed(7); env.reset(); env.register_init_state(init); env.reset()
    inner = env.env
    names = list(meta.get('object_names') or [])
    for o in (meta.get('relocation') or {}).get('objects', []):
        if o.get('applied'):
            ls.set_object_pose(inner, o['name'], np.asarray(o['to_pos']), np.asarray(z['obj_quat'][0][names.index(o['name'])]))
    inner.sim.forward()
    acts, t_env = z['action'], z['t']
    want = set(int(s) for s in steps)
    out = {}
    for k in range(1, len(acts)):
        if int(t_env[k - 1]) in want and int(t_env[k - 1]) not in out:
            out[int(t_env[k - 1])] = inner.sim.render(camera_name='agentview', height=size, width=size)[::-1].copy()
        env.step(acts[k])
    env.close()
    return out


def chunk_axis_p(kc, n_chunks):
    """Piecewise-linear chunk -> p map from the compiled candidates (chunk, p) pairs (monotone envelope)."""
    ch = np.asarray(kc['chunks'], float); p = np.asarray(kc['p'], float)
    order = np.argsort(ch); ch, p = ch[order], np.maximum.accumulate(p[order])
    ch = np.r_[0.0, ch, n_chunks - 1]; p = np.r_[0.0, p, p[-1]]
    u, idx = np.unique(ch, return_index=True)
    return u, p[idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bpp-root', required=True)
    ap.add_argument('--ours', required=True)
    ap.add_argument('--bpp')
    ap.add_argument('--data256', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n-current', type=int, default=6)
    args = ap.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    meta, z = load_trial(args.ours)
    kc = meta['ksp_compiled']['ksp11']
    att = np.asarray(z['attn_chunks'], float)              # (calls, n_chunks)
    calls_t = np.asarray(z['attn_t'])
    n_chunks = att.shape[1]
    p_t = np.asarray(z['ksp9_p_t'], float)
    kinds = list(kc['kinds']); cand_chunks = list(kc['chunks'])
    g = np.asarray(z['ksp11_g'], float)
    m = np.asarray(z['ksp11_m'], float); kappa = np.asarray(z['ksp11_kappa'], float)
    k_t = np.asarray(z['ksp11_t'])
    pf = prompt_frames(meta, args.data256)
    # sub-task completion times from the stage predicates (first step each stage becomes true)
    sv = np.asarray(z['stage_values'], bool); tt = np.asarray(z['t'])
    stage_done = [int(tt[np.argmax(sv[:, j])]) for j in range(sv.shape[1]) if sv[:, j].any()]
    bmeta = bz = None
    if args.bpp:
        bmeta, bz = load_trial(args.bpp)
    # current frames at evenly spaced calls
    sel = np.linspace(0, len(k_t) - 1, args.n_current).round().astype(int)
    frames = replay_frames(meta, z, [int(k_t[i]) for i in sel], args.bpp_root, args.ours)

    fig = plt.figure(figsize=(22, 17))
    gs = GridSpec(6, max(n_chunks, 9), figure=fig, height_ratios=[1.0, 1.6, 1.6, 0.25, 1.25, 1.6], hspace=0.45, wspace=0.08)
    title = (f"{Path(args.ours).parent.name.replace('_demo', '')}  |  init {meta['init_index']}  |  "
             f"{'relocation 5 cm' if meta.get('relocation') else 'clean'}  |  ours {'success' if meta['success'] else 'fail'}"
             + (f"  |  BPP {'success' if bmeta['success'] else 'fail'}" if bmeta else ''))
    fig.suptitle(title, fontsize=15, y=0.995)
    # (a) prompt strip
    chs, pv = chunk_axis_p(kc, n_chunks)
    for c in range(n_chunks):
        ax = fig.add_subplot(gs[0, c]); f0 = min(20 * c, len(pf) - 1)
        ax.imshow(pf[f0]); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f'c{c}\np={np.interp(c, chs, pv):.2f}', fontsize=8)
        for kk, cc in zip(kinds, cand_chunks):
            if cc == c:
                for s in ax.spines.values():
                    s.set_edgecolor(KIND_COLORS.get(kk, 'k')); s.set_linewidth(3)
    fig.text(0.01, 0.93, '(a) prompt chunks\n(frame 20c; border = candidate)', fontsize=10, va='top')
    # (a) ours attention + HSMM progress
    t_max = max(int(z['t'][-1]), int(bz['t'][-1]) if bz is not None else 0) + 1

    def heat(ax, A, ts, label, p_line=None):
        ax.imshow(A.T, aspect='auto', origin='lower', cmap='magma', extent=[ts[0], ts[-1] + 1, -0.5, A.shape[1] - 0.5])
        ax.plot(ts, A.argmax(1), 'w.', ms=4, label='attention argmax')
        if p_line is not None:
            ax.plot(ts, np.interp(p_line, pv, chs), color='#00e5ff', lw=2.2, label='HSMM progress p_t (on chunk axis)')
        for s in stage_done:
            ax.axvline(s, color='lime', ls='--', lw=1.2)
        ax.set_xlim(0, t_max)
        ax.set_ylabel('prompt chunk'); ax.set_xlabel('env step'); ax.set_title(label, fontsize=11, loc='left')
        ax.legend(loc='upper left', fontsize=8, framealpha=0.6)
    ax = fig.add_subplot(gs[1, :])
    heat(ax, att, calls_t, '(a) ours (v11D on the aug mix): attention over prompt chunks per policy call + Stage-0 HSMM '
         'progress p_t; green dashes = sub-task completed (simulator)', p_t)
    ax = fig.add_subplot(gs[2, :])
    if bz is not None and 'attn_chunks' in bz:
        heat(ax, np.asarray(bz['attn_chunks'], float), np.asarray(bz['attn_t']),
             '(a) BPP R1@256 (2 ep), same task / init: attention over prompt chunks (no explicit progress)')
    else:
        ax.text(0.5, 0.5, 'no BPP trial given', ha='center'); ax.axis('off')
    # (b) candidates + gates
    for i, (kk, cc) in enumerate(zip(kinds, cand_chunks)):
        ax = fig.add_subplot(gs[4, i]); f0 = min(20 * cc, len(pf) - 1)
        ax.imshow(pf[f0]); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_edgecolor(KIND_COLORS.get(kk, 'k')); s.set_linewidth(3)
        ax.set_title(f'{kk}\nchunk {cc}', fontsize=9, color=KIND_COLORS.get(kk, 'k'))
        ax.set_xlabel(f'g = {g[i]:.3f}', fontsize=9)
    fig.text(0.01, 0.37, '(b) key-state candidates\n(prompt frame, kind, gate g)', fontsize=10, va='top')
    # (d) correspondence on current frames
    for j, i in enumerate(sel):
        ax = fig.add_subplot(gs[5, j * max(1, n_chunks // args.n_current): (j + 1) * max(1, n_chunks // args.n_current)])
        st = int(k_t[i]); img = frames.get(st)
        if img is not None:
            ax.imshow(img)
        H = 256
        for c in range(m.shape[1]):
            if np.isfinite(m[i, c]).all() and np.isfinite(kappa[i, c]):
                kk = kinds[c] if c < len(kinds) else 'random'
                ax.scatter(m[i, c, 0] * H, m[i, c, 1] * H, s=40 + 900 * float(kappa[i, c]), facecolors='none',
                           edgecolors=KIND_COLORS.get(kk, 'k'), linewidths=2)
                ax.scatter(m[i, c, 0] * H, m[i, c, 1] * H, s=10, color=KIND_COLORS.get(kk, 'k'))
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f'step {st}   p_t = {p_t[i]:.2f}', fontsize=10)
    fig.text(0.01, 0.20, '(d) correspondence on the current frame\n(circle = candidate location m,\nsize ~ confidence kappa)',
             fontsize=10, va='top')
    handles = [plt.Line2D([], [], marker='o', ls='', color=c, label=k) for k, c in KIND_COLORS.items()]
    fig.legend(handles=handles, loc='lower center', ncol=len(handles), fontsize=10, frameon=False)
    fig.savefig(args.out, dpi=80, bbox_inches='tight')
    print(json.dumps(dict(out=args.out, calls=len(calls_t), stage_done=stage_done, g=g.round(4).tolist(),
                          kinds=kinds, chunks=cand_chunks, p_t_last=float(p_t[-1]))))


if __name__ == '__main__':
    main()
