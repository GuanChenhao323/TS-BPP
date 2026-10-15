"""pause_long split (v9.2 spec §15.6.1; metrics only): every pause of an eval_run.py `--prompt-transform pause_long`
trial is classified by the TEACHER phase of the frame it repeats (ksp9.diagnostics.teacher_transit_frames on the
object-state sidecar: transit while an object is held or the world changes within +-5 frames, plateau otherwise);
a trial is 'plateau' / 'transit' when all its pauses are, else 'mixed'. Reports per class: trials, success (%),
attention mass on the inserted chunks (when the trial has --log-attention arrays) and, for ksp9 trials, the number of
k* back-steps.

Usage:
  python tools/ksp9/k9_pause_split.py --eval-dir EVAL_PAUSE_LONG --world-sidecar DIR --out OUT [--name pause_split]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
for sub in ('implementation', 'tools'):
    if str(REPO / sub) not in sys.path:
        sys.path.insert(0, str(REPO / sub))


def split_trials(metas, transit_of, attn_of=None):
    """metas: trial meta dicts; transit_of(uid) -> (T,) bool teacher transit frames (or None if unknown);
    attn_of(meta) -> inserted attention mass or None. -> {class: dict(trials, success_pct, inserted_mass, ...)}."""
    from ksp9 import diagnostics as G
    rows = {}
    for m in metas:
        tr = m.get('transform') or {}
        if tr.get('name') != 'pause_long':
            continue
        pauses = (tr.get('warp') or {}).get('pauses') or []
        transit = transit_of(m.get('prompt_episode_uid'))
        if transit is None or not pauses:
            cls = 'unknown'
        else:
            cls = G.pause_trial_class(G.classify_pauses(pauses, transit))
        r = rows.setdefault(cls, dict(trials=0, success=0, mass=[], back_steps=[]))
        r['trials'] += 1
        r['success'] += int(bool(m.get('success')))
        if attn_of is not None:
            v = attn_of(m)
            if v is not None:
                r['mass'].append(v)
        ks = (m.get('ksp9_summary') or {}).get('k_star_back_steps')
        if ks is not None:
            r['back_steps'].append(ks)
    out = {}
    for cls, r in sorted(rows.items()):
        out[cls] = dict(trials=r['trials'], success_pct=100.0 * r['success'] / max(1, r['trials']),
                        inserted_mass=float(np.mean(r['mass'])) if r['mass'] else None,
                        k_star_back_steps=float(np.mean(r['back_steps'])) if r['back_steps'] else None)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--eval-dir', type=Path, required=True)
    ap.add_argument('--world-sidecar', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--name', default='pause_split')
    args = ap.parse_args()
    from ksp7.world import WorldSidecar
    from ksp9 import diagnostics as G
    sc = WorldSidecar(args.world_sidecar)
    cache = {}

    def transit_of(uid):
        if uid not in cache:
            cache[uid] = G.teacher_transit_frames(sc.track(uid)) if uid in sc else None
        return cache[uid]

    def attn_of(meta, js=None):
        ins = meta.get('prompt_inserted_chunks')
        npz = meta.get('_npz')
        if not ins or npz is None or not Path(npz).exists():
            return None
        with np.load(npz) as z:
            if 'attn_chunks' not in z.files:
                return None
            return G.inserted_attention_mass(z['attn_chunks'], np.asarray(ins, bool))
    metas = []
    for js in sorted(args.eval_dir.glob('trials/*/init_*.json')):
        m = json.loads(js.read_text())
        m['_npz'] = str(js.with_suffix('.npz'))
        metas.append(m)
    res = split_trials(metas, transit_of, attn_of)
    args.out.mkdir(parents=True, exist_ok=True)
    G.write_report(args.out, args.name, {f'{c}_{k}': v for c, d in res.items() for k, v in d.items()})
    print(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
