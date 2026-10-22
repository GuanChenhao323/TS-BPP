#!/usr/bin/env python3
"""Matcher heat maps for one trial (method figure panel d, full version): the dual-softmax match quality of each explicit
world-view candidate over the current frame (p = q / kappa on the 14 x 14 corr grid), recorded by eval_heat.py.

Rows = one explicit candidate per kind (the one with the largest mean kappa). Column 0 = the candidate's corr key frame in
the prompt (its own chunk, or for release / transit_end the earlier frame of corr_key_chunk) with the footprint weights
omega (what is looked for); columns 1.. = the current frame at evenly spaced policy calls with the heat map p and the soft
location m (+), title = kappa. Checks that the recorded m equals the logged ksp11_m (m_check_maxabs).

usage: viz_heat.py --bpp-root BPP --trial T.json --heat heat_calls.npz --trial-offset K --data256 ROOT --out PNG
       (--trial-offset: number of world-view correspond calls of the trials that ran before this one in the same file)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from viz_method import KIND_COLORS, load_trial, prompt_frames, replay_frames  # noqa: E402


def overlay(h, S, cmap):
    """(G, G) map in [0, 1] -> (S, S, 4) RGBA: colour by cmap, alpha ~ value (transparent where cold)."""
    import matplotlib
    from PIL import Image
    up = np.asarray(Image.fromarray((np.clip(h, 0, 1) * 255).astype(np.uint8)).resize((S, S), Image.BILINEAR)) / 255.0
    rgba = matplotlib.colormaps[cmap](up)
    rgba[..., 3] = np.clip(up * 1.1, 0, 0.85) if float(np.ptp(h)) > 1e-3 else 0.12   # uniform map (no footprint): faint
    return rgba


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bpp-root', required=True)
    ap.add_argument('--trial', required=True)
    ap.add_argument('--heat', required=True)
    ap.add_argument('--trial-offset', type=int, default=0)
    ap.add_argument('--data256', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n-cols', type=int, default=5)
    args = ap.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    meta, z = load_trial(args.trial)
    kc = meta['ksp_compiled']['ksp11']
    H = np.load(args.heat, allow_pickle=True)
    calls = np.asarray(z['ksp11_t'])
    n = len(calls)
    m_log = np.asarray(z['ksp11_m'], float)
    corr_cands = list(kc['corr_cands'])
    # match every policy call to its recorded world-view correspond call: same candidate count and the recorded m_soft
    # equal to the logged ksp11_m (robust to the wrist calls and to other trials in the same file)
    Ce = len(corr_cands)
    pool = [i for i in range(len(H['q'])) if H['q'][i].shape[1] == Ce]
    idx, start = [], 0
    for t in range(n):
        want = m_log[t, corr_cands]
        hit = next((i for i in pool[start:] if np.allclose(H['m_soft'][i][0], want, atol=1e-5, equal_nan=True)), None)
        if hit is None:
            raise SystemExit(f'call {t}: no recorded correspond call matches the logged m')
        idx.append(hit); start = pool.index(hit) + 1
    key_chunk = list(kc.get('corr_key_chunk') or [-1] * len(corr_cands))
    names = [kc['kinds'][c] for c in corr_cands]                  # kind names of the explicit candidates
    chunks = list(kc['chunks'])
    m_rec = np.stack([H['m_soft'][i][0] for i in idx])          # (calls, C_e, 2)
    err = float(np.nanmax(np.abs(m_rec - m_log[:, corr_cands])))
    q = np.stack([H['q'][i][0] for i in idx])                   # (calls, C_e, N)
    kap = np.stack([H['kappa'][i][0] for i in idx])             # (calls, C_e)
    omega = H['omega'][idx[0]]                                  # (C_e, N)
    grid = int(H['grid'][idx[0]])
    p = q / np.clip(q.sum(-1, keepdims=True), 1e-12, None)
    rows = []
    for kd in dict.fromkeys(names):                             # one candidate per kind, largest mean kappa
        c = [j for j in range(len(names)) if names[j] == kd]
        rows.append(max(c, key=lambda j: float(np.nanmean(kap[:, j]))))
    cols = np.linspace(0, n - 1, args.n_cols).round().astype(int)
    frames = replay_frames(meta, z, [int(calls[i]) for i in cols], args.bpp_root, args.trial)
    pf = prompt_frames(meta, args.data256)

    S = 256
    fig, axes = plt.subplots(len(rows), args.n_cols + 1, figsize=(2.6 * (args.n_cols + 1), 2.75 * len(rows)))
    axes = np.atleast_2d(axes)
    for r, j in enumerate(rows):
        kd = names[j]; col = KIND_COLORS.get(kd, 'k'); ci = int(corr_cands[j])
        ch = int(key_chunk[j]) if key_chunk[j] is not None and int(key_chunk[j]) >= 0 else int(chunks[ci])
        ax = axes[r, 0]
        ax.imshow(pf[min(20 * ch, len(pf) - 1)])
        om = omega[j].reshape(grid, grid); om = om / max(om.max(), 1e-12)
        ax.imshow(overlay(om, S, 'viridis'), extent=[0, S, S, 0])
        ax.set_title(f'{kd} (cand. chunk {chunks[ci]})\nkey frame = chunk {ch}: footprint', fontsize=9, color=col)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_edgecolor(col); s.set_linewidth(3)
        for c, i in enumerate(cols):
            ax = axes[r, c + 1]
            img = frames.get(int(calls[i]))
            if img is not None:
                ax.imshow(img)
            hm = p[i, j].reshape(grid, grid); hm = hm / max(hm.max(), 1e-12)
            ax.imshow(overlay(hm, S, 'jet'), extent=[0, S, S, 0])
            mx, my = m_rec[i, j] * S
            ax.plot(mx, my, '+', color='white', ms=14, mew=3); ax.plot(mx, my, '+', color=col, ms=12, mew=2)
            ax.set_title(f'step {int(calls[i])}  kappa={kap[i, j]:.2f}', fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])
    task = Path(args.trial).parent.name.replace('_demo', '')
    fig.suptitle(f"matcher dual-softmax heat maps on the current frame (14x14 patches, p = q / kappa)\n{task} | init "
                 f"{meta['init_index']} | {'relocation 5 cm' if meta.get('relocation') else 'clean'} | "
                 f"{'success' if meta['success'] else 'fail'}", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(args.out, dpi=80)
    print(json.dumps(dict(out=args.out, calls=n, rows=[names[j] for j in rows], m_check_maxabs=err)))


if __name__ == '__main__':
    main()
