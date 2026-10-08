"""Opt-in, detached diagnostics for MCR-20261006-REFSCALE-01.

These functions do NOT produce supervision, add loss terms, change thresholds,
choose a checkpoint, or run an optimizer. Call only from bounded diagnostic
code, not every production update. Unknown support is never a negative label.
"""
from __future__ import annotations
import math
from collections import defaultdict
from contextlib import AbstractContextManager

import torch
from torch import Tensor
import torch.nn.functional as F


@torch.no_grad()
def activation_summary(value: Tensor, valid: Tensor | None = None) -> dict:
    x = value.detach()
    if valid is not None:
        if valid.dtype != torch.bool or valid.shape != x.shape[:-1]:
            raise ValueError('Activation support must be bool and match all non-feature axes')
        x = x[valid]
    x = x.float()
    out = dict(shape=list(value.shape), supported_values=x.numel(), dtype=str(value.dtype))
    if not x.numel():
        return dict(out, finite=True, rms=None, mean=None, std=None, max_abs=None)
    finite = bool(torch.isfinite(x).all())
    if not finite:
        return dict(out, finite=False, rms=None, mean=None, std=None, max_abs=None)
    return dict(out, finite=True, rms=float(x.square().mean().sqrt()), mean=float(x.mean()),
                std=float(x.std(unbiased=False)), max_abs=float(x.abs().max()))


@torch.no_grad()
def effect_objective_summary(logits, targets, weights, valid, *, coefficient=.1, eps=1e-8):
    """Summarize exact loss-side tensors; inputs must be captured at consumption.

    No target rounding and no class-balancing rewrite. 'positive' uses an
    explicitly diagnostic y>=.5 split, not a physical-success label.
    """
    if not (logits.shape == targets.shape == weights.shape == valid.shape) or valid.dtype != torch.bool:
        raise ValueError('Effect diagnostics need aligned z/y/w/bool validity')
    if not math.isfinite(coefficient) or coefficient < 0 or not math.isfinite(eps) or eps <= 0:
        raise ValueError('Invalid loss coefficient or epsilon')
    if not torch.isfinite(weights).all() or (weights < 0).any():
        raise ValueError('Weights must be finite nonnegative')
    active = valid & (weights > 0)
    z, y, w = logits[active].float(), targets[active].float(), weights[active].float()
    if not torch.isfinite(z).all() or not torch.isfinite(y).all() or ((y < 0) | (y > 1)).any():
        raise ValueError('Supported logits/soft targets must be finite and targets in [0,1]')
    if not z.numel():
        return dict(active_entries=0, weight_sum=0., loss=None, weighted_target_mean=None,
                    derivative_l1=0., final_bias_derivative=0., physical_accuracy=None)
    den = w.sum().clamp_min(eps)
    grad = coefficient*w/den*(z.sigmoid()-y)
    loss = (F.binary_cross_entropy_with_logits(z, y, reduction='none')*w).sum()/den
    return dict(active_entries=z.numel(), weight_sum=float(w.sum()), loss=float(loss),
                constant_half_bce=math.log(2), weighted_target_mean=float((w*y).sum()/den),
                effective_sample_size=float(w.sum().square()/w.square().sum().clamp_min(eps)),
                diagnostic_positive_weight=float(w[y >= .5].sum()),
                diagnostic_negative_weight=float(w[y < .5].sum()),
                logit_min=float(z.min()), logit_max=float(z.max()), logit_mean=float(z.mean()),
                derivative_l1=float(grad.abs().sum()), final_bias_derivative=float(grad.sum()),
                derivative_bound=coefficient, physical_accuracy=None)


@torch.no_grad()
def boundary_readout_summary(logits, chunk_masks, targets, weights, *, threshold,
                             selected_action_indices=None, eps=1e-6):
    """Noisy-OR vs peak readout audit; it does NOT insert or delete boundaries.

    selected_action_indices must be the existing extractor's real output.
    Raw threshold crossings are not confused with NMS/feasibility acceptance.
    """
    if (logits.ndim != 1 or chunk_masks.dtype != torch.bool or chunk_masks.ndim != 2
            or chunk_masks.shape[1] != len(logits) or len(chunk_masks) != len(targets)
            or targets.shape != weights.shape or targets.ndim != 1
            or not 0 <= threshold <= 1 or not 0 < eps < .5):
        raise ValueError('Boundary diagnostic axes or settings disagree')
    if not torch.isfinite(weights).all() or (weights < 0).any():
        raise ValueError('Boundary weights must be finite nonnegative')
    selected = torch.zeros_like(logits, dtype=torch.bool)
    if selected_action_indices is not None:
        if (selected_action_indices.dtype != torch.long or selected_action_indices.ndim != 1
                or ((selected_action_indices < 0) | (selected_action_indices >= len(logits))).any()):
            raise ValueError('Extracted boundary indices outside real action axis')
        selected[selected_action_indices] = True
    rows=[]
    with torch.autocast(device_type=logits.device.type, enabled=False):
        for i, mask in enumerate(chunk_masks):
            x=logits[mask].detach().float()
            if not x.numel() or weights[i] <= 0:
                rows.append(dict(interval=i, supported=False, action_count=x.numel()))
                continue
            if not torch.isfinite(x).all() or not torch.isfinite(targets[i]) or not 0 <= targets[i] <= 1:
                raise ValueError('Invalid supported boundary data')
            raw=1-F.logsigmoid(-x).sum().exp(); bounded=raw.clamp(eps,1-eps)
            p=x.sigmoid(); maximum=p.max()
            rows.append(dict(interval=i,supported=True,action_count=x.numel(),
                target=float(targets[i]),weight=float(weights[i]),probability_any=float(raw),
                probability_clamped=float(bounded),maximum_frame_probability=float(maximum),
                clamp_active=bool(raw < eps or raw > 1-eps),
                above_threshold_count=int((p >= threshold).sum()),
                extracted_count=None if selected_action_indices is None else int(selected[mask].sum()),
                probability_target_abs_error=float((bounded-targets[i]).abs())))
    return dict(semantics='diagnostic_not_boundary_supervision',threshold=float(threshold),intervals=rows)


class VerifierActivationCapture(AbstractContextManager):
    """Bounded read-only hooks on the actual selected Verifier forward.

    Every stored tensor is detached to CPU. The returned diagnostics may cause
    synchronization and MUST NOT be enabled in a throughput measurement.
    """
    def __init__(self, verifier, *, keep_tensors=False):
        self.verifier=verifier; self.keep_tensors=bool(keep_tensors)
        self.records=defaultdict(list); self.tensors=defaultdict(list); self.handles=[]
        self._memory_before_norm = None

    def _record(self,name,x):
        self.records[name].append(activation_summary(x))
        if self.keep_tensors:self.tensors[name].append(x.detach().cpu().clone())

    def __enter__(self):
        if self.handles:raise RuntimeError('Capture is non-reentrant')
        def compare_pre(_m,args,kwargs):
            valid=~kwargs['memory_key_padding_mask']
            if self._memory_before_norm is None:
                raise RuntimeError('Missing memory normalization input in diagnostic capture')
            self.records['compare_memory_before_norm'].append(
                activation_summary(self._memory_before_norm,valid))
            if self.keep_tensors:
                self.tensors['compare_memory_before_norm'].append(self._memory_before_norm.cpu().clone())
            self._memory_before_norm = None
            # memory here is already normalized and re-masked when enabled.
            x=args[1]
            self.records['compare_memory'].append(activation_summary(x,valid))
            if self.keep_tensors:self.tensors['compare_memory'].append(x.detach().cpu().clone())
        def memory_pre(_m,args):
            self._memory_before_norm = args[0].detach()
        self.handles.append(self.verifier.memory_norm.register_forward_pre_hook(memory_pre))
        self.handles.append(self.verifier.score_input_norm.register_forward_pre_hook(
            lambda _m,a:self._record('score_input_before_norm',a[0])))
        self.handles.append(self.verifier.compare.register_forward_pre_hook(compare_pre,with_kwargs=True))
        self.handles.append(self.verifier.compare.register_forward_hook(
            lambda _m,_a,o:self._record('decoded',o)))
        self.handles.append(self.verifier.score.register_forward_pre_hook(
            lambda _m,a:self._record('score_input',a[0])))
        def hidden(_m,_a,o):
            self._record('score_hidden',o)
            x=o.detach().float(); energy=x.square().sum(0); total=energy.sum()
            self.records['hidden_channels'].append(dict(
                positive_channels=int((x>0).any(0).sum()),
                maximum_energy_channel=None if not total>0 else int(energy.argmax()),
                maximum_energy_fraction=None if not total>0 else float(energy.max()/total)))
        self.handles.append(self.verifier.score[1].register_forward_hook(hidden))
        return self

    def __exit__(self,*exc):
        for handle in self.handles:handle.remove()
        self.handles.clear()
        self._memory_before_norm = None
        return False
