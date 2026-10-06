"""Same gradient-health information with batched host readback.

Every parameter is still checked on every invocation. No check is dropped and
no gradient is changed. GPU reductions stay on-device; only a compact table is
copied once per device, instead of synchronizing Python after each parameter.
"""
from __future__ import annotations

from collections import defaultdict
import torch


def gradient_coverage(policy):
    result, pending = {}, defaultdict(list)
    for name, parameter in policy.named_parameters():
        module = '.'.join(name.split('.')[:2]) if name.startswith('obs_encoder.') else name.split('.')[0]
        item = result.setdefault(module, dict(trainable=0, finite=True, nonzero=0))
        item['trainable'] += int(parameter.requires_grad)
        if parameter.grad is not None:
            value = parameter.grad.detach()
            # Same predicates as the previous per-parameter Python checks.
            flags = torch.stack((torch.isfinite(value).all(), value.any()))
            pending[value.device].append((module, flags))
    for entries in pending.values():
        flags = torch.stack([entry[1] for entry in entries]).cpu().tolist()
        for (module, _), (finite, nonzero) in zip(entries, flags):
            result[module]['finite'] &= bool(finite)
            result[module]['nonzero'] += int(bool(nonzero))
    return result


def effect_gradient_diagnostics(policy, *, detailed=False):
    prefixes = ('obs_encoder.verifier.', 'obs_encoder.evidence_encoder.')
    summary = {prefix[:-1]: dict(trainable=0, nonzero=0, finite=True,
                                grad_l2=0., grad_abs_max=0.) for prefix in prefixes}
    rows = {prefix[:-1]: [] for prefix in prefixes}
    pending, squares = defaultdict(list), defaultdict(float)
    for name, parameter in policy.named_parameters():
        group = next((prefix[:-1] for prefix in prefixes if name.startswith(prefix)), None)
        if group is None or not parameter.requires_grad:
            continue
        summary[group]['trainable'] += 1
        row = dict(name=name, grad_present=parameter.grad is not None, grad_l2=0.)
        if detailed:
            rows[group].append(row)
        if parameter.grad is None:
            continue
        value = parameter.grad.detach().float()
        finite = torch.isfinite(value).all()
        # A nonfinite parameter used to contribute zero to norm/max statistics
        # while making the finite flag false. Preserve that exact convention.
        zero = value.new_zeros(())
        norm = torch.where(finite, value.norm(), zero)
        maximum = torch.where(finite, value.abs().max(), zero)
        pending[value.device].append((group, row, torch.stack((finite.float(), norm, maximum))))
    for entries in pending.values():
        statistics = torch.stack([entry[2] for entry in entries]).cpu().tolist()
        for (group, row, _), (finite, norm, maximum) in zip(entries, statistics):
            summary[group]['finite'] &= bool(finite)
            summary[group]['nonzero'] += int(norm > 0)
            squares[group] += norm * norm
            summary[group]['grad_abs_max'] = max(summary[group]['grad_abs_max'], maximum)
            row['grad_l2'] = norm
    for group in summary:
        summary[group]['grad_l2'] = squares[group] ** .5
    return dict(summary=summary, parameters=rows if detailed else None)
