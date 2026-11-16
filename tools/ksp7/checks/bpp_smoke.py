"""Diagnostic BPP run (runbook Phase 1b P-d / Phase 1c BPP reference): the R1 recipe (tools/trainers/train_bpp_formal.py
prepare: official config, R1 data/split/pairing, seed 0) with either the KSP7-smoke compression (`--smoke-steps`
optimizer steps per epoch over the official epoch count) or the real schedule stopped early
(`--stop-after-epoch N`, Phase 1c), and `checkpoints/latest.ckpt` saved at every epoch end. NOT a formal run: the formal launcher
forbids truncation (max_train_steps), so this tool prepares with it, then edits the copy and skips only that check.

  python tools/ksp7/checks/bpp_smoke.py --out RUN --bpp-root $BPP_ROOT --plan PLAN --sidecar SIDECAR \
      --suite combination --world-size 1 --smoke-steps 200
  CUDA_VISIBLE_DEVICES=g python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=1 \
      tools/ksp7/checks/bpp_smoke.py --worker --out RUN
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]


def _formal():
    spec = importlib.util.spec_from_file_location('train_bpp_formal', REPO / 'tools' / 'trainers/train_bpp_formal.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def prepare(args):
    from omegaconf import OmegaConf, open_dict
    tf = _formal()
    tf.prepare(args)
    cfg_path = args.out / 'resolved_config.yaml'
    cfg = OmegaConf.load(cfg_path)
    if not (args.smoke_steps or args.stop_after_epoch):
        raise ValueError('need --smoke-steps or --stop-after-epoch (otherwise use tools/trainers/train_bpp_formal.py)')
    with open_dict(cfg):
        if args.smoke_steps:
            cfg.training.max_train_steps = int(args.smoke_steps)
        if args.stop_after_epoch:
            cfg.training_state.stop_after_epoch = int(args.stop_after_epoch)
        cfg.checkpoint.save_last_ckpt = True
    OmegaConf.save(cfg, cfg_path)
    prep = json.loads((args.out / 'preparation.json').read_text())
    prep.update(status='prepared_not_started', config_sha256=tf.sha(cfg_path), max_train_steps=args.smoke_steps,
                stop_after_epoch=args.stop_after_epoch, diagnostic_smoke=True, command=sys.argv,
                notes=prep.get('notes', []) + ['DIAGNOSTIC (K7 Phase 1b P-d / 1c BPP reference): truncated, not a formal run'])
    tf.write_json(args.out / 'preparation.json', prep)
    print(json.dumps(dict(status='prepared_not_started', out=str(args.out), smoke_steps=args.smoke_steps,
                          stop_after_epoch=args.stop_after_epoch, epochs=int(cfg.training.num_epochs)), indent=2))


def worker(args):
    tf = _formal()
    prep = json.loads((args.out / 'preparation.json').read_text())
    if not prep.get('diagnostic_smoke'):
        raise ValueError('not a diagnostic smoke run; use tools/trainers/train_bpp_formal.py')
    os.environ['LIBERO_CONFIG_PATH'] = str(args.out / 'libero_config')
    import hydra
    import torch
    from omegaconf import OmegaConf
    torch.set_num_threads(4)
    cfg_path = args.out / 'resolved_config.yaml'
    if tf.sha(cfg_path) != prep['config_sha256']:
        raise ValueError('Prepared config changed')
    cfg = OmegaConf.load(cfg_path)
    world = int(os.environ.get('WORLD_SIZE', '1'))
    if world != prep['world_size']:
        raise ValueError('World size differs from the prepared one')
    frozen = Path(prep['source_root'])
    for relative, expected in cfg.training_state.protocol.implementation_files.items():
        if tf.sha(frozen / relative) != expected:
            raise ValueError('Frozen training implementation changed')
    rank = int(os.environ.get('RANK', '0'))
    record = dict(status='initializing', started_utc=tf.utc(), pid=os.getpid(), rank=rank, world_size=world,
                  epochs=cfg.training.num_epochs, max_train_steps=cfg.training.max_train_steps, completed_epochs=0)
    progress = args.out / f'progress.rank{rank}.json'
    tf.write_json(progress, record)
    try:
        workspace = hydra.utils.get_class(cfg._target_)(cfg, output_dir=str(args.out))
        last = 0.0

        def observe(module, inputs, output):
            nonlocal last
            if not torch.isfinite(output).all():
                raise RuntimeError('Nonfinite loss')
            now = time.monotonic()
            if now - last >= 30:
                record.update(status='training' if module.training else 'validating', updated_utc=tf.utc(),
                              completed_epochs=workspace.epoch, gradient_steps=workspace.num_grad_steps,
                              observed_loss=float(output.detach()),
                              peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated())
                tf.write_json(progress, record)
                with (args.out / f'losses.rank{rank}.jsonl').open('a') as s:
                    s.write(json.dumps(record) + '\n')
                last = now
        handle = workspace.model.register_forward_hook(observe)
        workspace.run()
        handle.remove()
        record.update(status='complete', completed_epochs=workspace.epoch, gradient_steps=workspace.num_grad_steps,
                      finished_utc=tf.utc())
    except Exception as exc:
        record.update(status='failed', error=f'{type(exc).__name__}: {exc}', finished_utc=tf.utc())
        raise
    finally:
        tf.write_json(progress, record)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--worker', action='store_true')
    ap.add_argument('--resume-state', type=Path)
    ap.add_argument('--bpp-root', type=Path)
    ap.add_argument('--plan', type=Path)
    ap.add_argument('--sidecar', type=Path)
    ap.add_argument('--suite', choices=('combination', 'chain'))
    ap.add_argument('--world-size', type=int, default=1)
    ap.add_argument('--smoke-steps', type=int)
    ap.add_argument('--stop-after-epoch', type=int)
    a = ap.parse_args()
    worker(a) if a.worker else prepare(a)
