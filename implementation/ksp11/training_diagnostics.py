"""Action-cross optimizer diagnostics without changing the native update rule."""
from contextlib import contextmanager
import json
import os
from pathlib import Path


@contextmanager
def optimizer_diagnostics(workspace):
    from accelerate import Accelerator
    import torch
    original = Accelerator.clip_grad_norm_
    steps, clipped = 0, 0

    def clip(accelerator, parameters, max_norm, norm_type=2):
        nonlocal steps, clipped
        steps += 1
        policy = accelerator.unwrap_model(workspace.model)
        groups = {}
        if steps <= 3 or steps % 10 == 0:
            for name, prefix in [('cross_image', 'obs_encoder.ksp11_slow.corr.cross_image.'),
                                 ('spatial_mlp', 'obs_encoder.ksp11_slow.corr.mlp_r.'),
                                 ('r_reader', 'obs_encoder.ksp11_slow.history_reader.')]:
                norms = [p.grad.detach().float().square().sum() for key, p in policy.named_parameters()
                         if key.startswith(prefix) and p.grad is not None]
                groups[name] = float(torch.stack(norms).sum().sqrt()) if norms else 0.0
        value = original(accelerator, parameters, max_norm, norm_type)
        norm = float(value)
        clipped += int(norm > max_norm)
        if groups:
            record = dict(optimizer_step=int(workspace.num_grad_steps) + 1, gradient_norm_before_clip=norm,
                          clip_threshold=float(max_norm), clipped_updates=clipped, observed_updates=steps,
                          clipped_fraction=clipped / steps, module_gradient_norms_before_clip=groups,
                          learning_rates=[float(g['lr']) for g in workspace.optimizer.param_groups],
                          ema_enabled=bool(workspace.cfg.training.use_ema))
            target = Path(workspace.output_dir) / f'optimization.rank{os.environ.get("RANK", "0")}.jsonl'
            with target.open('a') as stream:
                stream.write(json.dumps(record, allow_nan=False) + '\n')
        return value
    Accelerator.clip_grad_norm_ = clip
    try:
        yield
    finally:
        Accelerator.clip_grad_norm_ = original
