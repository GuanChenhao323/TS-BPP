"""Trusted-loss support from real source layouts and one predicted prompt.

This module never evaluates vision, evidence heads, the actor or a runtime.
Zero-width token placeholders represent mask/time geometry only and cannot be
consumed by the model. Supervision remains loss-only. Query-dependent reviewed
pair eligibility is measured by its actual differentiable forward instead.
"""
from dataclasses import replace

import torch

from .canonical_joint_batch import ObservedComparisonReference
from .structured_obs_encoder import StructuredContext
from .structured_training import TrainingStep
from .training_reference import ObservedTrainingReference, training_reference_context


def _history_layout(history, modalities):
    observed = history['history_pair_valid'][..., -1]
    actions = history['history_action_valid']
    observation_mask = observed[..., None].expand(-1, -1, modalities)
    action_mask = torch.zeros_like(observation_mask)
    action_mask[:, :, 0] = actions
    offsets = torch.cat((history['history_offsets'].masked_fill(~observed, 0),
                         history['history_action_offsets'].masked_fill(~actions, 0)), 1)
    return offsets, torch.cat((observation_mask, action_mask), 1)


def _layout_steps(policy, batch, encoding):
    if isinstance(batch['steps'][0], TrainingStep):
        result = []
        for step in batch['steps']:
            context = replace(step.context, encoding=encoding,
                history_tokens=step.context.history_tokens[..., :0])
            reference = step.comparison_reference
            if reference is not None:
                reference = replace(reference, tokens=reference.tokens[..., :0],
                    native_tokens=(None if reference.native_tokens is None else reference.native_tokens[..., :0]))
            result.append(replace(step, context=context, comparison_reference=reference))
        return result
    modalities = len(policy.obs_encoder.current_keys)
    reference = None
    if 'comparison_reference' in batch:
        raw = batch['comparison_reference']
        _, valid = _history_layout(raw['history'], modalities)
        identities = tuple(ObservedComparisonReference(int(raw['observation_index'][row]),
            float(raw['observation_time'][row])) if bool(raw['valid'][row]) else None
            for row in range(len(batch['query_uids'])))
        tokens = raw['history']['history_offsets'].new_empty(len(identities), modalities, 0)
        reference_mask = valid[:, 0] & raw['valid'][:, None]
        reference = ObservedTrainingReference(identities, tokens, reference_mask,
            native_tokens=tokens, native_valid=reference_mask.clone())
        # These are zero-width layout placeholders, never neural observations.

    result = []
    for index, raw in enumerate(batch['steps']):
        offsets, valid = _history_layout(raw['history'], modalities)
        meta = raw['meta']
        tokens = offsets.new_empty(*valid.shape, 0)
        context = StructuredContext(tokens, offsets, valid, meta['query_valid'],
                                    torch.zeros_like(offsets, dtype=torch.bool), encoding=encoding)
        result.append(TrainingStep(obs=raw['obs'], action=raw['action'], action_valid=raw['action_valid'],
            context=context, observation_index=meta['observation_index'], action_index=meta['action_index'],
            observation_time=meta['observation_time'], query_valid=meta['query_valid'],
            observation_quality=batch['observation_quality'][index],
            history_sufficient=batch['history_sufficient'][index], comparison_reference=reference,
            supervision=batch.get('supervision', [None] * len(batch['steps']))[index]))
    return result


def logical_support(policy, batch, encoding):
    """Source-layout denominators known before neural query forwards.

    Learned W-CRPA locator/effect weights depend on current neural progress
    posteriors and are therefore intentionally reported as dynamic zeros here;
    logical_batch_gradients obtains their exact denominators from the real
    microbatch forwards and combines numerators without approximation.
    """
    totals = dict(selection=1., boundary=0., progress=0.,
                  requirement_consistency=0., action=0., locator=0., match=0.)
    with torch.no_grad():
        steps = _layout_steps(policy, batch, encoding)
        for step in steps:
            totals['action'] += float((step.action_valid & step.query_valid[:, None]).sum())
            if policy.supervision_mode == 'weak_progress':
                continue
            context, references, changed = training_reference_context(step, step.context)
            observed = context.history_valid.any(-1)
            offsets = context.history_offsets.masked_fill(~observed, torch.inf)
            start = offsets.min(-1).values
            start = torch.where(torch.isfinite(start), start, torch.zeros_like(start))
            windows = torch.stack((step.observation_time + start, step.observation_time), -1)
            mapped, _ = policy.map_training_supervision(batch, encoding, step, windows,
                references, (None,) * len(batch['query_uids']))
            usable = context.history_valid.flatten(1).any(-1)
            supervised = step.query_valid & usable
            transitions = encoding.diagnostics['transition_valid'].expand(len(usable), -1)
            effect_valid = transitions & usable[:, None] & changed[:, None]
            totals['locator'] += float((mapped.locator_weights * supervised).sum())
            totals['match'] += float((mapped.effect_weights * supervised[:, None]
                                     * effect_valid * mapped.transition_valid).sum())
            totals['boundary'] += float(mapped.boundary_weights.sum())
    return totals
