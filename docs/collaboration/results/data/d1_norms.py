#!/usr/bin/env python3
"""Fable e886628 / 20a5eaf diagnostic D1 (part 1, CPU): from the saved EMAs, the norms that decide whether the candidate gate g
can have received gradient: CandidateGate last layer (weight norm, bias vs its init -2), every MatcherBlock residual output
projection (zero-initialised under matcher_init zero_residual), the slow gates a_1 / a_2, and the U-Net cond-Linear column
norms of the slow (Z) and explicit (R) dims vs the L2 dims. Also g itself recomputed on dummy inputs is NOT done (needs data).
usage: d1_norms.py RUN [RUN ...]  (epoch-2 EMA; epoch-1 EMAs of A / B were removed in the 10-21 storage cleanup)"""
import sys

import torch

RUNS = '/data/guanchenhao/ts_bpp/runs'
for run in sys.argv[1:]:
    ck = torch.load(f'{RUNS}/{run}/checkpoints/epoch_0002_ema.ckpt', map_location='cpu', weights_only=False)
    cfg = ck.get('cfg') or {}
    enc = (cfg.get('encoder') or cfg) if isinstance(cfg, dict) else {}
    sds = ck['state_dicts']
    sd = {}
    for v in (sds.values() if isinstance(sds, dict) else sds):
        if isinstance(v, dict):
            sd.update(v)
    print(f'## {run}  matcher_init={enc.get("matcher_init")} gate_init={enc.get("gate_init")} corr={enc.get("corr")} '
          f'z_source={enc.get("z_source")} readout_gate_input={enc.get("readout_gate_input")}')
    g = 'obs_encoder.ksp11_slow.gate.mlp.2'
    if f'{g}.weight' in sd:
        w, b = sd[f'{g}.weight'].float(), sd[f'{g}.bias'].float()
        print(f'  gate last layer: |W| = {w.norm():.3e} (init 0), b = {b.item():+.4f} (init -2.0000) -> sigmoid(b) = {torch.sigmoid(b).item():.4f}')
    for k in ('obs_encoder.ksp11_slow.a_1', 'obs_encoder.ksp11_slow.a_2'):
        if k in sd:
            print(f'  {k.split(".")[-1]} = {sd[k].float().item():+.4f}')
    for k in sorted(sd):
        if '.ksp11_slow.matcher.blocks.' in k and k.endswith('.weight') and ('out_proj' in k or 'ffn' in k or 'mlp' in k):
            print(f'  {k.replace("obs_encoder.ksp11_slow.", "")}: |W| = {sd[k].float().norm():.3e}')
    # U-Net cond Linear (dsed + l2 + slow Z + explicit R): mean column norm per 768-wide block, last 20 blocks
    W = sd.get('model.mid_modules.0.cond_encoder.1.weight')
    if W is not None:
        W = W.float(); n = W.shape[1]
        prof = [W[:, max(0, n - (i + 1) * 768):n - i * 768].norm(dim=0).mean().item() for i in range(20)][::-1]
        print('  cond cols mid0, mean column norm of the last 20 x 768 blocks (left -> right = ... -> last):')
        print('   ', ' '.join(f'{x:.2e}' for x in prof), f'  (in_features {n})')
    print()
