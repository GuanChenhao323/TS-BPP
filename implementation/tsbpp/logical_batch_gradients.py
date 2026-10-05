"""Whole-logical-batch TS losses with one prompt forward and one prompt VJP.

Trusted support is derived from real masks/clocks and detached diagnostics from
that same grad-enabled prompt forward. Query graphs are released per microbatch;
the complete prompt output adjoint is accumulated before one encoder backward.
"""
from contextlib import nullcontext
from dataclasses import fields, is_dataclass, replace

import numpy as np
import torch
import torch.distributed as distributed

from .structured_training import TrainingStep
from .training_support import logical_support


class PromptGradientFrontier:
    """Accumulate every differentiable prompt output, preserving tensor aliases."""

    def __init__(self, encoding):
        self.outputs = {}
        self.leaves = {}
        self.adjoints = {}
        self.objects = {}
        self.encoding = self._detach(encoding)

    def _detach(self, value):
        if isinstance(value, torch.Tensor):
            if not value.requires_grad:
                return value
            identity = id(value)
            if identity not in self.leaves:
                self.outputs[identity] = value
                self.leaves[identity] = value.detach().requires_grad_(True)
            return self.leaves[identity]
        if is_dataclass(value):
            identity = id(value)
            if identity not in self.objects:
                self.objects[identity] = replace(value, **{
                    field.name: self._detach(getattr(value, field.name)) for field in fields(value)})
            return self.objects[identity]
        if isinstance(value, dict):
            return {key: self._detach(item) for key, item in value.items()}
        if isinstance(value, (tuple, list)):
            return type(value)(self._detach(item) for item in value)
        return value

    def accumulate(self):
        """Sum microbatch adjoints in FP32, not repeatedly in BF16 leaf storage."""
        for identity, leaf in self.leaves.items():
            if leaf.grad is not None:
                gradient = leaf.grad.detach().float() if leaf.dtype in (
                    torch.bfloat16, torch.float16) else leaf.grad.detach()
                if identity in self.adjoints:
                    self.adjoints[identity].add_(gradient)
                else:
                    self.adjoints[identity] = gradient.clone()
                leaf.grad = None

    def backward(self):
        self.accumulate()
        identities = list(self.adjoints)
        if identities:
            # Leaf adjoints already include Accelerator's loss scaling. Applying
            # Accelerator.backward again would multiply that scaling twice.
            torch.autograd.backward([self.outputs[identity] for identity in identities],
                                    [self.adjoints[identity] for identity in identities])
        return int(bool(identities))


def _synchronize_logical_gradients(model, policy):
    """One exact DDP mean after both query and prompt adjoints are complete."""
    if not isinstance(model, torch.nn.parallel.DistributedDataParallel):
        return
    parameters = [parameter for parameter in policy.parameters() if parameter.requires_grad]
    presence = torch.tensor([parameter.grad is not None for parameter in parameters],
                            device=parameters[0].device, dtype=torch.int32)
    distributed.all_reduce(presence, op=distributed.ReduceOp.MAX, group=model.process_group)
    groups = {}
    for parameter, present in zip(parameters, presence.tolist()):
        if present:
            if parameter.grad is None:
                parameter.grad = torch.zeros_like(parameter)
            if parameter.grad.is_sparse:
                raise ValueError('Logical joint training requires dense parameter gradients')
            groups.setdefault((parameter.grad.device, parameter.grad.dtype), []).append(parameter.grad)
    world = distributed.get_world_size(model.process_group)
    for gradients in groups.values():
        # Bound the temporary flattened buffer; no trainable activation is kept
        # between logical batches. Communication begins only after prompt VJP.
        bucket, size = [], 0
        for gradient in gradients:
            bucket.append(gradient)
            size += gradient.numel() * gradient.element_size()
            if size >= 32 * 1024 * 1024:
                _mean_gradient_bucket(bucket, world, model.process_group)
                bucket, size = [], 0
        if bucket:
            _mean_gradient_bucket(bucket, world, model.process_group)


def _mean_gradient_bucket(gradients, world, group):
    flat = torch.cat([gradient.reshape(-1) for gradient in gradients])
    distributed.all_reduce(flat, group=group)
    flat.div_(world)
    offset = 0
    for gradient in gradients:
        count = gradient.numel()
        gradient.copy_(flat[offset:offset + count].view_as(gradient))
        offset += count


def _row_tensors(value, rows):
    if isinstance(value, torch.Tensor):
        return value[rows]
    if isinstance(value, dict):
        return {key: _row_tensors(item, rows) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(value[index] for index in rows)
    raise TypeError('Step data must contain batch-major tensors or mappings')


def _supervision_rows(source, rows):
    if source is None:
        return None
    p = source.provenance
    provenance = replace(p, query_uids=tuple(p.query_uids[index] for index in rows),
                         query_source_sha256=tuple(p.query_source_sha256[index] for index in rows))
    from .condition_event_supervision import PredicateConditionEventSupervisionV2
    if isinstance(source, PredicateConditionEventSupervisionV2):
        return replace(source, provenance=provenance, query_windows=source.query_windows[rows],
            query_condition_mask=source.query_condition_mask[rows],
            query_condition_weight=source.query_condition_weight[rows],
            effect_targets=source.effect_targets[rows], effect_weights=source.effect_weights[rows])
    return replace(source, provenance=provenance, query_windows=source.query_windows[rows],
                   locator_targets=source.locator_targets[rows], locator_weights=source.locator_weights[rows],
                   effect_targets=source.effect_targets[rows], effect_weights=source.effect_weights[rows])


def _slice_batch(batch, rows, encoding, paired_encoding=None, third_encoding=None):
    result = dict(batch)
    result['query_uids'] = tuple(batch['query_uids'][index] for index in rows)
    if 'pair_supervision' in batch:
        result['pair_supervision'] = batch['pair_supervision'].rows(rows)
        source = dict(batch['adapter_diagnostics'])
        source['query_source_sha256'] = tuple(source['query_source_sha256'][index] for index in rows)
        result['adapter_diagnostics'] = source
    if 'third_pair_supervision' in batch:
        result['third_pair_supervision'] = batch['third_pair_supervision'].rows(rows)
    result['steps'] = []
    for step in batch['steps']:
        if isinstance(step, TrainingStep):
            context = step.context
            context = replace(context, history_tokens=context.history_tokens[rows],
                              history_offsets=context.history_offsets[rows], history_valid=context.history_valid[rows],
                              active_mask=context.active_mask[rows], reference_mask=context.reference_mask[rows],
                              encoding=encoding if encoding is not None else context.encoding)
            fields = {name: getattr(step, name)[rows] for name in (
                'action', 'action_valid', 'observation_index', 'action_index', 'observation_time',
                'query_valid', 'observation_quality', 'history_sufficient')}
            for name in ('condition_check_supports_rollback', 'recoverable'):
                value = getattr(step, name)
                fields[name] = None if value is None else value[rows]
            fields['current_tokens'] = None if step.current_tokens is None else step.current_tokens[rows]
            result['steps'].append(replace(step, obs=_row_tensors(step.obs, rows), context=context,
                comparison_reference=(None if step.comparison_reference is None else step.comparison_reference.rows(rows)),
                supervision=_supervision_rows(step.supervision, rows), **fields))
        else:
            result['steps'].append(_row_tensors(step, rows))
    if not isinstance(batch['steps'][0], TrainingStep):
        if 'comparison_reference' in batch:
            result['comparison_reference'] = _row_tensors(batch['comparison_reference'], rows)
        result['training_prompt_encoding'] = encoding
        if 'pair_supervision' in batch:
            result['paired_training_prompt_encoding'] = paired_encoding
        if 'third_pair_supervision' in batch:
            result['third_training_prompt_encoding'] = third_encoding
        for name in ('observation_quality', 'history_sufficient', 'condition_check_supports_rollback', 'recoverable'):
            if name in batch:
                result[name] = batch[name][:, rows]
        if 'supervision' in batch:
            result['supervision'] = [_supervision_rows(value, rows) for value in batch['supervision']]
    return result


def _encode_prompts(policy, batch, raw):
    if not raw:
        primary = batch['steps'][0].context.encoding
        if any(step.context.encoding is not primary for step in batch['steps']):
            raise ValueError('All unroll steps must share the same fresh prompt encoding')
        return (primary, batch.get('paired_training_prompt_encoding'),
                batch.get('third_training_prompt_encoding'))
    primary = policy.encode_training_prompt(batch['prompt'])
    paired = (policy.encode_training_prompt(batch['paired_prompt'])
              if 'pair_supervision' in batch else None)
    third = (policy.encode_training_prompt(batch['third_prompt'])
             if 'third_pair_supervision' in batch else None)
    return primary, paired, third


def _logical_denominators(items):
    totals = {key: sum(item[key] for item in items) for key in items[0]}
    for key in ('selection', 'boundary', 'progress', 'requirement_consistency'):
        if key not in totals:
            continue
        if any(item[key] != items[0][key] for item in items):
            raise ValueError('Shared prompt supervision changed between microbatches: ' + key)
        totals[key] = items[0][key]
    return totals


def backward_joint_logical_batch(model, policy, batch, *, microbatch_size, autocast, backward=None,
                                no_sync=None, visual_protocol=None):
    """Accumulate one logical batch; caller clips, steps, schedules and updates EMA.

    ``model`` is the prepared native/DDP model; ``policy`` is its unwrapped joint
    policy. Supply Accelerator.backward and Accelerator.no_sync for distributed
    training. Supply the same Accelerator.autocast used for native forwards;
    CPU full-precision callers explicitly supply contextlib.nullcontext.
    DDP must use static_graph=False: captured components bypass DDP's returned
    output sink, which schedules its initial static-graph reduction.
    Optimizer gradients must have been cleared before calling.
    BatchNorm in training mode is refused: replay would mutate its statistics,
    and row splitting would change the full-batch model function.
    """
    size = len(batch['query_uids'])
    if type(microbatch_size) is not int or microbatch_size < 1 or not size:
        raise ValueError('Require nonempty queries and a positive microbatch_size')
    if not callable(autocast):
        raise ValueError('Require an explicit native forward precision context')
    if isinstance(model, torch.nn.parallel.DistributedDataParallel) and model.static_graph:
        raise ValueError('Logical-batch captured objectives require DDP static_graph=False')
    if any(isinstance(module, torch.nn.modules.batchnorm._BatchNorm) and module.training
           for module in policy.modules()):
        raise ValueError('Logical-batch splitting forbids training BatchNorm')
    backward = (lambda loss, **kwargs: loss.backward(**kwargs)) if backward is None else backward
    if no_sync is None:
        no_sync = (lambda prepared: prepared.no_sync() if isinstance(
            prepared, torch.nn.parallel.DistributedDataParallel) else nullcontext())
    parts = [list(range(start, min(start + microbatch_size, size)))
             for start in range(0, size, microbatch_size)]
    raw = not isinstance(batch['steps'][0], TrainingStep)
    visual_report = None
    with autocast():
        if visual_protocol is not None:
            if not raw:
                raise ValueError('Explicit temporal visual protocol requires raw physical source metadata')
            from .temporal_visual import StepVisualBatch
            batch, visual_report = StepVisualBatch(policy, batch, **visual_protocol).encode()
        encoding, paired_encoding = _encode_prompts(policy, batch, raw)
        if visual_protocol is not None:
            batch = policy.prepare_training_batch(batch, encoding=encoding)
            if paired_encoding is not None:
                batch['paired_training_prompt_encoding'] = paired_encoding
    prompt_is_raw = raw
    if visual_protocol is not None:
        raw = False
    frontier = PromptGradientFrontier((encoding, paired_encoding, None if raw else batch))
    encoding, paired_encoding, typed_batch = frontier.encoding
    if not raw:
        batch = typed_batch
    planned = [logical_support(policy, _slice_batch(batch, rows, encoding, paired_encoding), encoding)
               for rows in parts]
    totals = _logical_denominators(planned)
    totals['invariance'] = 0.
    weights = {'action': 1., **vars(policy.loss_weights)}
    logical_components = {key: 0. for key in totals}
    reports = []
    invariance_numerator = 0.
    targets = [parameter for parameter in policy.parameters() if parameter.requires_grad]
    targets.extend(frontier.leaves.values())
    invariance_gradients = [None] * len(targets)
    # The reducer cannot average prompt parameters before their deferred
    # adjoints exist. Complete both routes locally, then synchronize once.
    with no_sync(model):
        for rows, expected in zip(parts, planned):
            objectives = []
            with autocast(), policy.capture_training_objective(objectives.append):
                model(_slice_batch(batch, rows, encoding, paired_encoding))
            if len(objectives) != 1:
                raise ValueError('Require one captured objective per query forward')
            objective = objectives[0]
            if any(objective.denominators[key] != expected[key] for key in expected):
                raise ValueError('Actual forward disagrees with source-layout trusted loss support')
            if objective.weights != weights:
                raise ValueError('Loss weights changed within a logical batch')
            invariant_count = objective.denominators['invariance']
            totals['invariance'] += invariant_count
            invariance_numerator += float(objective.components['invariance'].detach()) * invariant_count
            if invariant_count > 0 and weights['invariance'] > 0:
                # Pair eligibility depends on the actual predicted lookup.
                # Keep its exact numerator adjoints until the logical denominator
                # is known; no second neural forward or approximate admission.
                numerator = objective.components['invariance'] * invariant_count
                gradients = torch.autograd.grad(numerator, targets, retain_graph=True, allow_unused=True)
                for index, gradient in enumerate(gradients):
                    if gradient is not None:
                        gradient = gradient.detach().float() if gradient.dtype in (
                            torch.bfloat16, torch.float16) else gradient.detach()
                        if invariance_gradients[index] is None:
                            invariance_gradients[index] = gradient.clone()
                        else:
                            invariance_gradients[index].add_(gradient)
            weighted = []
            for key, component in objective.components.items():
                if key == 'invariance':
                    # Preserve zero-gradient graph membership for unsupported
                    # pairs as in the original complete objective.
                    weighted.append(component * 0)
                    continue
                denominator = totals[key]
                factor = (1. / len(parts) if key in ('selection', 'boundary') else
                          expected[key] / denominator if denominator > 0 else 1. / len(parts))
                logical_components[key] += float(component.detach()) * factor
                weighted.append(component * (weights[key] * factor))
            loss = sum(weighted)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite logical-batch loss')
            backward(loss)
            frontier.accumulate()
            reports.append(policy.get_training_report())
        if totals['invariance'] > 0:
            logical_components['invariance'] = invariance_numerator / totals['invariance']
            terms = [(target * gradient).sum() for target, gradient in zip(targets, invariance_gradients)
                     if gradient is not None]
            if terms:
                # This surrogate only injects already computed adjoints into
                # parameters/frontier leaves. Accelerator scaling applies once.
                backward(sum(terms) * (weights['invariance'] / totals['invariance']))
                frontier.accumulate()
        prompt_backwards = frontier.backward()
    _synchronize_logical_gradients(model, policy)
    return dict(loss=sum(logical_components[key] * weights[key] for key in totals),
                losses=logical_components, denominators=totals, microbatches=len(parts),
                query_rows=size, optimizer_steps_performed=0, microbatch_reports=reports,
                prompt_encoding_shared_within_each_pass=True, rng_replayed=False,
                full_model_support_prepass=False, query_forward_calls=len(parts),
                prompt_forward_calls=int(prompt_is_raw) * (1 + int(paired_encoding is not None)),
                prompt_backward_calls=prompt_backwards, temporal_visual=visual_report)


def evaluate_joint_logical_batch(model, policy, batch, *, microbatch_size, autocast):
    """One inference pass with whole-batch support weighting, no backward.

    Caller must put the complete policy into eval mode. Its weights may be raw
    or EMA, but the weight choice must be recorded by the training lifecycle.
    """
    size = len(batch['query_uids'])
    if (type(microbatch_size) is not int or microbatch_size < 1 or not size
            or not callable(autocast) or policy.training):
        raise ValueError('Require nonempty queries, positive microbatch size, explicit precision and eval mode')
    objectives, reports = [], []
    raw = not isinstance(batch['steps'][0], TrainingStep)
    with torch.inference_mode(), autocast():
        if 'frame_pool' in batch:
            from .temporal_visual import StepVisualBatch
            batch, _ = StepVisualBatch(policy, batch, global_seed=0, optimizer_step=0,
                deduplicate=True, checkpoint_frames=64, evaluation=True).encode()
            primary, paired = _encode_prompts(policy, batch, True)
            batch = policy.prepare_training_batch(batch, encoding=primary)
            if paired is not None:
                batch['paired_training_prompt_encoding'] = paired
            raw = False
        encoding, paired_encoding = _encode_prompts(policy, batch, raw)
        for start in range(0, size, microbatch_size):
            rows = list(range(start, min(start + microbatch_size, size)))
            captured = []
            with policy.capture_training_objective(captured.append):
                model(_slice_batch(batch, rows, encoding, paired_encoding))
            if len(captured) != 1:
                raise ValueError('Require one captured validation objective per microbatch')
            obj = captured[0]
            objectives.append((dict(obj.denominators), dict(obj.weights),
                               {key: float(value) for key, value in obj.components.items()}))
            reports.append(policy.get_training_report())
    totals = _logical_denominators([item[0] for item in objectives])
    if any(item[1] != objectives[0][1] for item in objectives):
        raise ValueError('Validation loss weights changed within a logical batch')
    components = {key: sum(item[2][key] * (1. / len(objectives) if key in ('selection', 'boundary') else
                          item[0][key] / totals[key] if totals[key] > 0 else 1. / len(objectives))
                          for item in objectives) for key in totals}
    loss = sum(components[key] * objectives[0][1][key] for key in components)
    if not np.isfinite(loss):
        raise ValueError('Nonfinite logical-batch validation loss')
    return dict(loss=loss, losses=components, denominators=totals,
                weights=objectives[0][1], query_rows=size,
                microbatch_reports=reports, optimizer_steps_performed=0)
