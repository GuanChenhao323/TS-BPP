"""Gate G-b (v9 spec §8, Stage 1 Chain 2-epoch smoke) from collected artifacts:

  clean           success (%) of the smoke checkpoint (eval_run.py summary.json, clean, Chain held-out)
  bpp_clean_2ep   success (%) of BPP R1-config Chain stopped after epoch 2 (same eval protocol)
  beta            final beta_value in ksp9_train_log.rank0.jsonl (mean of the last 5 % of logged steps)
  inserted_mass   attention mass on inserted chunks: eval_run.py --prompt-transform pause_long --log-attention on the
                  smoke checkpoint; per trial mean over policy calls of (mass on prompt_inserted_chunks / chunk mass)
  overshoot       k* overshoot rate on held-out partner demos (tools/ksp9/k9_gate_a.py run on the smoke checkpoint,
                  test split; falls back to the train split)                                   # FABLE-REVIEW
  step_time_ratio median step_seconds (ksp9 log) / median step_seconds of the bpp_r1_regression run on the same GPUs

Usage:
  python tools/ksp9/k9_gate_b.py --out OUT --smoke-run RUN --bpp-ref-run BPP_REG_RUN \
      --clean-eval EVAL_DIR --bpp-clean-eval BPP_EVAL_DIR --pause-eval EVAL_PAUSE_DIR --gate-a-json GA_SMOKE/ga_chain.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'implementation'))


def read_log(run: Path, name='ksp9_train_log.rank0.jsonl'):
    rows = []
    for line in (run / name).read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return rows


def success_pct(eval_dir: Path) -> float:
    s = json.loads((eval_dir / 'summary.json').read_text())
    o = s.get('overall', s)
    for key in ('success_rate', 'rate', 'mean'):
        if key in o:
            return 100.0 * float(o[key])
    raise KeyError(f'no success rate in {eval_dir}/summary.json')


def inserted_mass(eval_dir: Path) -> float:
    from ksp9.diagnostics import inserted_attention_mass
    vals = []
    for js in sorted(eval_dir.glob('trials/*/init_*.json')):
        meta = json.loads(js.read_text())
        ins = meta.get('prompt_inserted_chunks')
        npz = js.with_suffix('.npz')
        if not ins or not npz.exists():
            continue
        with np.load(npz) as z:
            if 'attn_chunks' not in z.files:
                continue
            vals.append(inserted_attention_mass(z['attn_chunks'], np.asarray(ins, bool)))
    if not vals:
        raise ValueError(f'no attention / inserted-chunk records in {eval_dir} (run eval_run with --log-attention)')
    return float(np.mean(vals))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--smoke-run', type=Path, required=True)
    ap.add_argument('--bpp-ref-run', type=Path, required=True)
    ap.add_argument('--clean-eval', type=Path, required=True)
    ap.add_argument('--bpp-clean-eval', type=Path, required=True)
    ap.add_argument('--pause-eval', type=Path, required=True)
    ap.add_argument('--gate-a-json', type=Path, required=True)
    args = ap.parse_args()
    from ksp9 import diagnostics as G
    log = read_log(args.smoke_run)
    ref = read_log(args.bpp_ref_run)
    tail = log[-max(1, len(log) // 20):]
    st = [r['step_seconds'] for r in log if r.get('step_seconds')]
    st_ref = [r['step_seconds'] for r in ref if r.get('step_seconds')]
    ga = json.loads(args.gate_a_json.read_text())['stats']
    # v9.2 §15.9: the continuous dp overshoot (G-a dp_ref) replaces the integer k* overshoot when present
    over = next((ga[k] for k in ('test_dp_overshoot', 'train_dp_overshoot', 'test_overshoot', 'train_overshoot')
                 if ga.get(k) is not None), None)
    stats = dict(clean=success_pct(args.clean_eval), bpp_clean_2ep=success_pct(args.bpp_clean_eval),
                 beta=float(np.mean([r['beta_value'] for r in tail])), inserted_mass=inserted_mass(args.pause_eval),
                 overshoot=over, step_time_ratio=float(np.median(st) / np.median(st_ref)) if st and st_ref else None,
                 K_last=float(np.mean([r['K'] for r in tail if 'K' in r])) if tail else None)
    gate = G.gate_b(stats)
    G.write_report(args.out, 'gate_b', stats, gate)
    print(json.dumps(dict(stats=stats, gate=gate), indent=2))


if __name__ == '__main__':
    main()
