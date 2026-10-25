"""Diagnostics only (executor D1 part 2, Fable 20a5eaf). Loaded ONLY by the D1 rerun (its PYTHONPATH starts with this
directory); no code file is changed. With $TSBPP_GRAD_PROBE_LOG set, a global optimizer step pre-hook (gradients are
complete, before the update) appends, every $TSBPP_GRAD_PROBE_EVERY steps, the gradient norms of the candidate gate's last
layer, the matcher residual output projections / FFN outputs, the Perceiver output projections and the U-Net cond-Linear
(mid_modules.0) column blocks [last 6 L2 | Z 4 | R 10] x 768, plus the gate bias value and the loss-free step counter."""
import os

if os.environ.get('TSBPP_GRAD_PROBE_LOG'):
    import gc
    import json
    import re

    import torch

    _state = {'n': 0, 'policy': None}
    _pat = re.compile(r'gate\.mlp\.2|matcher\.blocks\.\d+\.(cross|self_q|self_k)\.out_proj\.weight'
                      r'|matcher\.blocks\.\d+\.ffn\.fc2\.weight|perceiver\.attn\.\d+\.out_proj\.weight')

    def _find_policy():
        for o in gc.get_objects():
            try:
                if isinstance(o, torch.nn.Module) and type(o).__name__ == 'KSP11Policy':
                    return o
            except Exception:
                pass
        return None

    def _hook(optimizer, args, kwargs):
        n = _state['n']
        _state['n'] += 1
        if n % int(os.environ.get('TSBPP_GRAD_PROBE_EVERY', '100')):
            return
        if _state['policy'] is None:
            _state['policy'] = _find_policy()
        pol = _state['policy']
        if pol is None:
            return
        rec = {'step': n}
        for name, p in pol.named_parameters():
            if _pat.search(name):
                rec['grad/' + name.split('ksp11_slow.')[-1]] = None if p.grad is None else float(p.grad.detach().float().norm())
                if name.endswith('gate.mlp.2.bias'):
                    rec['value/gate_bias'] = float(p.detach().float().reshape(-1)[0])
            if name.endswith('mid_modules.0.cond_encoder.1.weight') and p.grad is not None:
                g = p.grad.detach().float()
                n_in, D = g.shape[1], 768
                blk = lambda a, b: float(g[:, n_in - b * D:n_in - a * D].norm())
                rec['grad/cond_mid0_L2_last6'] = blk(14, 20)
                rec['grad/cond_mid0_Z'] = blk(10, 14)
                rec['grad/cond_mid0_R'] = blk(0, 10)
        with open(os.environ['TSBPP_GRAD_PROBE_LOG'], 'a') as f:
            f.write(json.dumps(rec) + '\n')

    from torch.optim.optimizer import register_optimizer_step_pre_hook
    register_optimizer_step_pre_hook(_hook)
