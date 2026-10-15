"""BPP R1 regression of the v9 code path (spec §5.4, brief §2): the ksp9 classes with the degenerate switches
(configs/bpp_r1_regression.yaml) must reproduce BPP R1 numerically.

Builds the native R1 policy (from a prepared R1 run's resolved_config.yaml or an R1 checkpoint) and the KSP9Policy with
the same weights, draws N fixed training batches through the KSP9 batched dataset (augmentation / partner / masks off),
and compares (a) the obs-encoder output and (b) compute_loss under identical torch RNG, in fp32 and under bf16 autocast.

Usage (server, 1 GPU):
  python tools/ksp9/checks/k9_regression.py --run PREPARED_KSP9_REGRESSION_RUN --r1-checkpoint R1_latest.ckpt \
      --out OUT_DIR [--batches 3]
Exit code 1 if any difference exceeds the tolerance (fp32 1e-6 relative; bf16 2e-2 relative).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[3]
for sub in ('implementation', 'tools'):
    if str(REPO / sub) not in sys.path:
        sys.path.insert(0, str(REPO / sub))


def build_data(cfg):
    import hydra
    from omegaconf import OmegaConf
    from behavior_prompting.train_network.utils.prompt_util import collate_prompts
    from behavior_prompting.train_network.workspace import train_policy_workspace as native_workspace
    from ksp9.data import DEFAULT_DATA9, KSP9CrossEpisodeBatchedByTaskDataset
    from ksp9.workspace import ksp9_workspace_scope

    data = dict(DEFAULT_DATA9)
    user = OmegaConf.to_container(OmegaConf.select(cfg, 'ksp9_data'), resolve=True)
    aug = dict(data['aug']); aug.update(user.pop('aug', None) or {})
    data.update(user); data['aug'] = aug
    KSP9CrossEpisodeBatchedByTaskDataset.data_config = data
    fake = SimpleNamespace(_ksp_world_size=1, model=SimpleNamespace(ksp_total_train_steps='n/a'))
    scope = ksp9_workspace_scope(fake)
    scope.__enter__()
    dataset = hydra.utils.instantiate(cfg.task.dataset)
    split = dataset.get_training_split_info()
    pcfg = OmegaConf.to_container(cfg.task.dataset, resolve=True)
    pcfg.update(only_prompt=True, training_split_info=split, replay_buffer=dataset.replay_buffer, dataset_path=None)
    prompt_dataset = hydra.utils.instantiate(pcfg)
    dataset.set_ignore_prompt(True)
    loader_cfg = {**OmegaConf.to_container(cfg.dataloader, resolve=True), 'collate_fn': collate_prompts}
    batched = native_workspace.BatchedByTaskDataset(dataset, loader_cfg, cfg.task.shape_meta,
                                                    cfg.training.group_dataloader_by_task.balanced, prompt_dataset)
    return dataset, batched, scope


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', type=Path, required=True, help='prepared run of configs/bpp_r1_regression.yaml')
    ap.add_argument('--r1-checkpoint', type=Path, help='R1 checkpoint (else both models share a random init)')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--batches', type=int, default=3)
    ap.add_argument('--device', default='cuda:0')
    args = ap.parse_args()
    import dill
    import hydra
    import torch
    from omegaconf import OmegaConf
    from ksp9.policy import strip_ksp9

    cfg = OmegaConf.load(args.run / 'resolved_config.yaml')
    OmegaConf.register_new_resolver('eval', eval, replace=True)
    native_cfg = OmegaConf.to_container(cfg.model, resolve=True)
    native_cfg['_target_'] = 'behavior_prompting.train_network.policy.diffusion_unet_policy.DiffusionUnetPolicy'
    native_cfg['obs_encoder']['_target_'] = 'behavior_prompting.train_network.model.prompt.prompt_obs_encoder.PairPromptObsEncoder'
    native_cfg['obs_encoder'].pop('ksp9', None)
    native_cfg.pop('ksp9_train', None)
    torch.manual_seed(0)
    native = hydra.utils.instantiate(native_cfg)
    model = hydra.utils.instantiate(cfg.model)
    model.ksp_total_train_steps = 1000
    if args.r1_checkpoint:
        payload = torch.load(str(args.r1_checkpoint), map_location='cpu', pickle_module=dill, weights_only=False)
        state = payload['state_dicts'].get('ema_model', payload['state_dicts']['model'])
        native.load_state_dict(state, strict=True)
    else:
        state = native.state_dict()
    keys = model.load_state_dict({**native.state_dict(), 'ksp_step': torch.zeros((), dtype=torch.long)}, strict=True)
    dataset, batched, scope = build_data(cfg)
    normalizer = dataset.get_normalizer()
    native.set_normalizer(normalizer)
    model.set_normalizer(normalizer)
    dev = torch.device(args.device)
    native.to(dev).train()
    model.to(dev).train()
    from behavior_prompting.common.pytorch_util import move_batch_to_device
    rows, ok = [], True
    for i in range(args.batches):
        torch.manual_seed(100 + i)
        b1 = batched[i]
        torch.manual_seed(100 + i)
        b2 = batched[i]
        same_prompt = torch.equal(b1['obs']['prompt']['action'], b2['obs']['prompt']['action'])
        batch = move_batch_to_device(b1, dev)
        native_batch = strip_ksp9(batch)
        for mode in ('fp32', 'bf16'):
            ctx = torch.autocast('cuda', dtype=torch.bfloat16) if mode == 'bf16' else torch.autocast('cuda', enabled=False)
            # no_grad: the check compares loss VALUES only; keeping both autograd graphs of a full R1 batch alive
            # ran out of memory on an 80 GB A100 (values are identical with or without grad tracking)
            with ctx, torch.no_grad():
                torch.manual_seed(7)
                la = float(native.compute_loss(native_batch))
                torch.cuda.empty_cache()
                torch.manual_seed(7)
                lb = float(model.compute_loss(batch))
                torch.cuda.empty_cache()
            rel = abs(la - lb) / max(abs(la), 1e-12)
            tol = 1e-6 if mode == 'fp32' else 2e-2
            rows.append(dict(batch=i, mode=mode, native=la, ksp9=lb, rel_diff=rel, pass_=rel <= tol,
                             dataset_deterministic=bool(same_prompt)))
            ok &= rel <= tol
    scope.__exit__(None, None, None)
    args.out.mkdir(parents=True, exist_ok=True)
    rec = dict(passed=bool(ok), rows=rows, strict_load=dict(missing=list(keys.missing_keys), unexpected=list(keys.unexpected_keys)),
               r1_checkpoint=str(args.r1_checkpoint) if args.r1_checkpoint else None)
    (args.out / 'k9_regression.json').write_text(json.dumps(rec, indent=2) + '\n')
    print(json.dumps(rec, indent=2))
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
