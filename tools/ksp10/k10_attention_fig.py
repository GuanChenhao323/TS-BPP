"""Attention vs time for one episode (spec §9.4 figures 2 / 3): prompt chunk index on y, control step on x, last-layer
cross-attention per chunk as the image, the policy's task coordinate p_t overlaid (mapped to the chunk axis: the mean
index of the prompt chunks whose p_i is nearest), inserted chunks (pause transforms) and the perturbation step marked.
For BPP and ksp10 trials of eval_run runs with --log-attention.

Usage:
  python tools/ksp10/k10_attention_fig.py --trial BPP=EVAL_DIR/trials/<task>/init_007.json \
      --trial v10=EVAL_DIR2/trials/<task>/init_007.json --out OUT [--name fig_p4]
Writes OUT/<name>.json (figure data for every trial) and OUT/<name>.png when matplotlib is available.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'implementation'))


def load_trial(path: Path):
    meta = json.loads(path.read_text())
    with np.load(path.with_suffix('.npz')) as z:
        arrays = {k: z[k] for k in z.files}
    return meta, arrays


def plot(panels, out_png: Path) -> bool:
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    fig, axes = plt.subplots(len(panels), 1, figsize=(10, 3.2 * len(panels)), squeeze=False)
    for ax, (name, d) in zip(axes[:, 0], panels):
        A = np.asarray(d['attn'])
        t = np.asarray(d['t'])
        ax.imshow(A, aspect='auto', origin='lower', cmap='GnBu', interpolation='nearest',
                  extent=[t.min() if len(t) else 0, t.max() if len(t) else 1, -0.5, A.shape[0] - 0.5])
        if d.get('p_t_on_chunk_axis') is not None:
            ax.plot(d['p_t_steps'], d['p_t_on_chunk_axis'], color='crimson', lw=1.5, label='p_t (chunk axis)')
        if d.get('inserted'):
            for i, f in enumerate(d['inserted']):
                if f:
                    ax.axhline(i, color='orange', lw=0.6, alpha=0.6)
        if d.get('perturbation') is not None:
            ax.axvline(d['perturbation'], color='black', ls='--', lw=1, label='perturbation')
        ax.set_title(f"{name}: {d.get('trial_id')} ({'success' if d.get('success') else 'failure'})")
        ax.set_ylabel('prompt chunk')
        ax.legend(loc='upper left', fontsize=7)
    axes[-1, 0].set_xlabel('control step')
    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    return True


def main(argv=None):
    from ksp10.eval import attention_figure_data
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--trial', action='append', required=True, help='NAME=path/to/init_XXX.json (npz next to it)')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--name', default='attention_vs_time')
    args = ap.parse_args(argv)
    panels = []
    for item in args.trial:
        name, path = item.split('=', 1)
        meta, arrays = load_trial(Path(path))
        panels.append((name, attention_figure_data(meta, arrays)))
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f'{args.name}.json').write_text(json.dumps(dict(panels), indent=1))
    ok = plot(panels, args.out / f'{args.name}.png')
    print(json.dumps(dict(json=str(args.out / f'{args.name}.json'), png=str(args.out / f'{args.name}.png') if ok else None)))


if __name__ == '__main__':
    main()
