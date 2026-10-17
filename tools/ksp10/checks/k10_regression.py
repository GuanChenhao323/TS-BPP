"""BPP R1 regression of the v10 code path (spec §6.3, brief §2): ksp10_bpp_regression (every v10 switch off, BPP's
absolute slots, no world branch) must reproduce BPP R1 numerically through the KSP10ObsEncoder / KSP10Policy code
(pooled key = value + prompt_pos_emb, sinks, KSP10Decoder taking nn.MultiheadAttention's exact path).

Builds the native R1 policy (targets swapped back to DiffusionUnetPolicy / PairPromptObsEncoder) and the KSP10Policy
with the SAME weights (strict load; an R1 checkpoint or a shared random init), draws N fixed training batches through
the ksp9 batched dataset (tools/ksp9/checks/k9_regression.build_data; augmentation / partner / masks off), and compares
  (a) the global condition (obs-encoder output) in eval mode on the fixed batch: fp32 and bf16 autocast,
  (b) compute_loss in train mode under identical torch RNG: fp32 and bf16 autocast.
Tolerances: fp32 relative 1e-6 (cond: max-abs relative to max |cond|), bf16 2e-2.

Usage (server, 1 GPU):
  python tools/ksp10/checks/k10_regression.py --run PREPARED_KSP10_REGRESSION_RUN --r1-checkpoint R1_latest.ckpt \
      --out OUT_DIR [--batches 3]
Exit code 1 if any difference exceeds the tolerance.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
for sub in ('implementation', 'tools'):
    if str(REPO / sub) not in sys.path:
        sys.path.insert(0, str(REPO / sub))


def _k9_regression():
    spec = importlib.util.spec_from_file_location('k9_regression_for_k10', REPO / 'tools/ksp9/checks/k9_regression.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def native_model_config(model_cfg: dict) -> dict:
    """KSP10Policy config -> the native BPP R1 policy config (same keys minus the ksp10 additions)."""
    cfg = dict(model_cfg)
    cfg['_target_'] = 'behavior_prompting.train_network.policy.diffusion_unet_policy.DiffusionUnetPolicy'
    enc = dict(cfg['obs_encoder'])
    enc['_target_'] = 'behavior_prompting.train_network.model.prompt.prompt_obs_encoder.PairPromptObsEncoder'
    enc.pop('ksp10', None)
    cfg['obs_encoder'] = enc
    cfg.pop('ksp10_train', None)
    return cfg


def rel(a, b):
    import torch
    a, b = a.float(), b.float()
    return float((a - b).abs().max() / a.abs().max().clamp_min(1e-12))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', type=Path, required=True, help='prepared run of configs/ksp10_bpp_regression.yaml')
    ap.add_argument('--r1-checkpoint', type=Path, help='R1 checkpoint (else both models share a random init)')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--batches', type=int, default=3)
    ap.add_argument('--device', default='cuda:0')
    args = ap.parse_args()
    import dill
    import hydra
    import torch
    from omegaconf import OmegaConf
    from behavior_prompting.common.pytorch_util import move_batch_to_device
    from ksp9.policy import strip_ksp9
    from ksp10 import config as C10

    cfg = OmegaConf.load(args.run / 'resolved_config.yaml')
    OmegaConf.register_new_resolver('eval', eval, replace=True)
    enc_cfg = C10.resolve(OmegaConf.to_container(cfg.model.obs_encoder.ksp10, resolve=True))
    if not C10.is_bpp_equivalent(enc_cfg):
        raise SystemExit('the prepared run is not the ksp10_bpp_regression configuration')
    torch.manual_seed(0)
    native = hydra.utils.instantiate(native_model_config(OmegaConf.to_container(cfg.model, resolve=True)))
    model = hydra.utils.instantiate(cfg.model)
    model.ksp_total_train_steps = 1000
    if args.r1_checkpoint:
        payload = torch.load(str(args.r1_checkpoint), map_location='cpu', pickle_module=dill, weights_only=False)
        native.load_state_dict(payload['state_dicts'].get('ema_model', payload['state_dicts']['model']), strict=True)
    keys = model.load_state_dict({**native.state_dict(), 'ksp_step': torch.zeros((), dtype=torch.long)}, strict=True)
    k9r = _k9_regression()
    dataset, batched, scope = k9r.build_data(cfg)
    normalizer = dataset.get_normalizer()
    native.set_normalizer(normalizer)
    model.set_normalizer(normalizer)
    dev = torch.device(args.device)
    native.to(dev)
    model.to(dev)
    from behavior_prompting.train_network.utils.prompt_util import normalize_obs_with_optional_prompt
    rows, ok = [], True
    for i in range(args.batches):
        torch.manual_seed(100 + i)
        batch = move_batch_to_device(batched[i], dev)
        native_batch = strip_ksp9(batch)
        for mode in ('fp32', 'bf16'):
            tol = 1e-6 if mode == 'fp32' else 2e-2
            ctx = (torch.autocast('cuda', dtype=torch.bfloat16) if mode == 'bf16'
                   else torch.autocast('cuda', enabled=False))
            # (a) global cond, eval mode (deterministic transforms, no dropout)
            native.eval(); model.eval()
            with ctx, torch.no_grad():
                nobs = normalize_obs_with_optional_prompt(native_batch['obs'], native.normalizer)  # on device: a CPU normalizer moves inputs to CPU
                ca, _ = native.obs_encoder(nobs)
                cb = model.obs_encoder.forward_train(nobs)[0]
            rc = rel(ca, cb)
            # (b) loss, train mode, identical RNG
            native.train(); model.train()
            with ctx, torch.no_grad():
                torch.manual_seed(7)
                la = float(native.compute_loss(native_batch))
                torch.cuda.empty_cache()
                torch.manual_seed(7)
                lb = float(model.compute_loss(batch))
                torch.cuda.empty_cache()
            rl = abs(la - lb) / max(abs(la), 1e-12)
            passed = rc <= tol and rl <= tol
            rows.append(dict(batch=i, mode=mode, cond_rel_maxabs=rc, cond_shape=list(ca.shape), native_loss=la,
                             ksp10_loss=lb, loss_rel_diff=rl, pass_=passed))
            ok &= passed
    scope.__exit__(None, None, None)
    args.out.mkdir(parents=True, exist_ok=True)
    rec = dict(passed=bool(ok), rows=rows, strict_load=dict(missing=list(keys.missing_keys),
                                                           unexpected=list(keys.unexpected_keys)),
               r1_checkpoint=str(args.r1_checkpoint) if args.r1_checkpoint else None,
               switches=C10.switches(enc_cfg))
    (args.out / 'k10_regression.json').write_text(json.dumps(rec, indent=2) + '\n')
    print(json.dumps(rec, indent=2))
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
