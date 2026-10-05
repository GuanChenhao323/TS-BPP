"""Loss-only P condition sets and physical-event crossings.

Conditions are not latent stage identities. Events are not complete interaction
spans. Unknown physical support remains unknown; the W mapping stays separate.
"""
from dataclasses import dataclass, asdict

import numpy as np
import torch

from .losses import weighted_bce
from .structured_supervision import PrivilegedObservationProvenance, _provenance, _predicted_windows


@dataclass(frozen=True)
class PredicateConditionEventSupervisionV2:
    provenance: PrivilegedObservationProvenance
    query_windows: torch.Tensor
    condition_patterns: torch.Tensor
    support_segments: torch.Tensor
    support_condition_ids: torch.Tensor
    event_before_condition: torch.Tensor
    event_after_condition: torch.Tensor
    event_interval: torch.Tensor
    event_anchor_time: torch.Tensor
    event_changed_atoms: torch.Tensor
    query_condition_mask: torch.Tensor
    query_condition_weight: torch.Tensor
    effect_targets: torch.Tensor
    effect_weights: torch.Tensor
    physical_support_end: float


@dataclass(frozen=True)
class MappedConditionEvents:
    locator_targets: torch.Tensor  # bool allowed sets, never a probability target
    locator_weights: torch.Tensor
    effect_targets: torch.Tensor
    effect_weights: torch.Tensor
    boundary_targets: torch.Tensor
    boundary_weights: torch.Tensor
    state_valid: torch.Tensor
    transition_valid: torch.Tensor
    diagnostics: dict


def compile_predicate_condition_events_v2(times, values, known):
    if (times.ndim != 1 or values.ndim != 2 or known.shape != values.shape
            or values.shape[0] != len(times) or not len(times) or not values.shape[1]
            or values.dtype != np.bool_ or known.dtype != np.bool_
            or not np.isfinite(times).all() or (np.diff(times) <= 0).any()):
        raise ValueError('Require real ordered clocks and boolean native condition support')
    patterns, segments, ids, events = [], [], [], []
    previous_index, previous_condition = None, None
    for index in np.flatnonzero(known.all(-1)):
        pattern = tuple(values[index].tolist())
        if previous_condition is None or pattern != patterns[previous_condition]:
            if previous_condition is not None:
                old = np.asarray(patterns[previous_condition])
                new = np.asarray(pattern)
                if (old & ~new).any() or pattern in patterns:
                    return dict(status='unsupported_nonmonotone_P')
            condition = len(patterns)
            patterns.append(pattern)
            if previous_condition is not None:
                events.append((previous_condition, condition, float(times[previous_index]),
                               float(times[index]), np.asarray(pattern) & ~old))
        else:
            condition = previous_condition
        if segments and condition == previous_condition and index == previous_index + 1:
            segments[-1][1] = float(times[index])
        else:
            segments.append([float(times[index]), float(times[index])])
            ids.append(condition)
        previous_index, previous_condition = int(index), condition
    if not patterns:
        return dict(status='unknown_no_condition_support')
    return dict(status='supported', patterns=np.asarray(patterns, dtype=bool),
        segments=np.asarray(segments, dtype=np.float64).reshape(-1, 2), ids=np.asarray(ids, dtype=np.int64),
        before=np.asarray([event[0] for event in events], dtype=np.int64),
        after=np.asarray([event[1] for event in events], dtype=np.int64),
        intervals=np.asarray([[event[2], event[3]] for event in events], dtype=np.float64).reshape(-1, 2),
        anchors=np.asarray([event[3] for event in events], dtype=np.float64),
        changed=np.asarray([event[4] for event in events], dtype=bool).reshape(-1, values.shape[1]),
        physical_support_end=float(times[-1]))


def build_state_condition_compatibility(diagnostics, segments, condition_ids, condition_count):
    states = diagnostics['state_valid'][0].detach()
    masks = diagnostics['state_source_masks'].detach()
    times = diagnostics['token_source_times'].detach().double()
    gate = diagnostics['gate'].detach()
    if (masks.dtype != torch.bool or masks.shape != (len(states), len(times))
            or gate.shape != times.shape or not torch.isfinite(times).all()
            or not torch.isfinite(gate).all() or ((gate < 0) | (gate > 1)).any()):
        raise ValueError('Require actual observation payload masks, clocks and selector gates')
    selected = masks & (gate > 0)[None]
    if not torch.equal(selected.any(-1), states):
        raise ValueError('Actual selected observation support must agree with state validity')
    segments = segments.detach().to(times.device).double()
    condition_ids = condition_ids.detach().to(times.device)
    support = torch.zeros(len(times), condition_count, dtype=torch.bool, device=times.device)
    for interval, condition in zip(segments, condition_ids):
        inside = (times >= interval[0] - 1e-7) & (times <= interval[1] + 1e-7)
        support[inside, condition] = True
    if (support.sum(-1) > 1).any():
        raise ValueError('Distinct physical condition supports overlap')
    membership = (selected[:, :, None] & support[None]).any(1)
    ambiguous = membership.sum(-1) > 1
    compatible = membership & ~ambiguous[:, None]
    return compatible, dict(per_condition_compatible_state_counts=compatible.sum(0).cpu().tolist(),
        state_ambiguous_condition_count=int(ambiguous.sum()),
        state_observed_condition_membership=membership.cpu().tolist(),
        state_compatible_conditions=compatible.cpu().tolist(),
        state_no_P_support_count=int((membership.sum(-1) == 0).sum()))


def directed_event_crossings(compatible, transitions, before, after, intervals):
    result = []
    for first, last, interval in zip(before, after, intervals):
        overlap = (transitions[:, 0] <= interval[1]) & (transitions[:, 1] >= interval[0])
        candidate = compatible[:-1, first] & compatible[1:, last] & overlap
        result.append(candidate.nonzero(as_tuple=True)[0])
    return result


def set_valued_locator_loss(logits, allowed, weights, valid):
    if (logits.shape != allowed.shape or logits.shape != valid.shape or weights.shape != logits.shape[:1]
            or allowed.dtype != torch.bool or valid.dtype != torch.bool
            or not torch.isfinite(weights).all() or (weights < 0).any()):
        raise ValueError('Require valid set-valued locator dimensions and nonnegative weights')
    allowed = allowed.detach() & valid.detach()
    weights = weights.detach()
    active = (weights > 0) & allowed.any(-1) & valid.any(-1)
    if not active.any():
        return logits.reshape(-1)[:0].sum()
    current = logits[active]
    log_den = torch.logsumexp(current.masked_fill(~valid[active], -torch.inf), -1)
    log_num = torch.logsumexp(current.masked_fill(~allowed[active], -torch.inf), -1)
    if not torch.isfinite(log_den).all() or not torch.isfinite(log_num).all():
        raise ValueError('Active locator logits must have finite probability normalizers')
    return ((log_den - log_num) * weights[active]).sum() / weights[active].sum()


def map_condition_events(diagnostics, labels, *, batch_size, approved_sidecars,
                         observed_query_windows, supervision_mode):
    return _map_condition_events(diagnostics, labels, batch_size=batch_size,
        approved_sidecars=approved_sidecars, observed_query_windows=observed_query_windows,
        supervision_mode=supervision_mode, condition_resolver=build_state_condition_compatibility,
        crossing_resolver=directed_event_crossings, label_status='reviewed_privileged_condition_event_v2')


def _map_condition_events(diagnostics, labels, *, batch_size, approved_sidecars,
                          observed_query_windows, supervision_mode, condition_resolver,
                          crossing_resolver, label_status):
    if supervision_mode != 'privileged_diagnostic':
        raise ValueError('Condition-event P labels cannot enter the W mapping')
    _provenance(labels.provenance, batch_size, approved_sidecars, supervision_mode)
    states, transitions, sv, tv, action_times = _predicted_windows(diagnostics)
    device, count = states.device, len(states)
    patterns = labels.condition_patterns
    conditions, atoms = patterns.shape
    events = len(labels.event_before_condition)
    if (patterns.dtype != torch.bool or conditions < 1 or atoms < 1
            or labels.query_condition_mask.shape != (batch_size, conditions)
            or labels.query_condition_mask.dtype != torch.bool
            or labels.query_condition_weight.shape != (batch_size,)
            or labels.effect_targets.shape != (batch_size, events)
            or labels.effect_weights.shape != (batch_size, events)
            or labels.support_segments.ndim != 2 or labels.support_segments.shape[1] != 2
            or labels.support_condition_ids.shape != (len(labels.support_segments),)
            or labels.support_condition_ids.dtype != torch.long
            or labels.event_interval.shape != (events, 2)
            or labels.event_anchor_time.shape != (events,)
            or labels.event_after_condition.shape != (events,)
            or labels.event_changed_atoms.shape != (events, atoms)):
        raise ValueError('Require exact P condition/event tensor dimensions')
    if (labels.event_before_condition.dtype != torch.long or labels.event_after_condition.dtype != torch.long
            or labels.event_changed_atoms.dtype != torch.bool
            or not np.isfinite(labels.physical_support_end)
            or not torch.isfinite(labels.event_interval).all() or not torch.isfinite(labels.event_anchor_time).all()
            or (labels.event_interval[:, 1] < labels.event_interval[:, 0]).any()
            or (labels.event_anchor_time < labels.event_interval[:, 0]).any()
            or (labels.event_anchor_time > labels.event_interval[:, 1]).any()
            or (labels.event_interval > labels.physical_support_end + 1e-7).any()):
        raise ValueError('Require actual bounded directed physical events')
    if (not torch.isfinite(labels.support_segments).all()
            or (labels.support_segments[:, 1] < labels.support_segments[:, 0]).any()
            or (labels.support_segments > labels.physical_support_end + 1e-7).any()
            or ((labels.support_condition_ids < 0) | (labels.support_condition_ids >= conditions)).any()
            or ((labels.event_before_condition < 0) | (labels.event_before_condition >= conditions)).any()
            or ((labels.event_after_condition < 0) | (labels.event_after_condition >= conditions)).any()):
        raise ValueError('P condition/event support escapes physical facts')
    delta = patterns[labels.event_after_condition] & ~patterns[labels.event_before_condition]
    regression = patterns[labels.event_before_condition] & ~patterns[labels.event_after_condition]
    if not torch.equal(delta, labels.event_changed_atoms) or not delta.any(-1).all() or regression.any():
        raise ValueError('Event changed atoms must describe an actual monotone condition change')
    for targets, weights in ((labels.effect_targets, labels.effect_weights),):
        if (not torch.isfinite(weights).all() or (weights < 0).any()
                or not torch.isfinite(targets[weights > 0]).all()
                or ((targets[weights > 0] < 0) | (targets[weights > 0] > 1)).any()):
            raise ValueError('Require actual finite supported effect targets')
    source_lw = labels.query_condition_weight.detach().to(device)
    if not torch.isfinite(source_lw).all() or (source_lw < 0).any():
        raise ValueError('Require actual nonnegative condition weights')
    active = (source_lw > 0) | (labels.effect_weights > 0).any(-1).to(device)
    if (labels.query_windows.shape != (batch_size, 2)
            or not torch.allclose(labels.query_windows[active.cpu()].double().cpu(),
                observed_query_windows[active].detach().double().cpu(), atol=1e-7, rtol=0)):
        raise ValueError('P query labels must bind actual scored history windows')
    compatible, facts = condition_resolver(diagnostics, labels.support_segments,
        labels.support_condition_ids, conditions)
    allowed = (labels.query_condition_mask.detach().to(device)[:, None, :] & compatible[None]).any(-1)
    valid_s, valid_t = sv.expand(batch_size, -1), tv.expand(batch_size, -1)
    allowed &= valid_s
    lw = source_lw * allowed.any(-1)
    et = torch.zeros(batch_size, count - 1, device=device)
    ew = torch.zeros_like(et)
    candidates = crossing_resolver(compatible, transitions,
        labels.event_before_condition.to(device), labels.event_after_condition.to(device),
        labels.event_interval.to(device))
    source_et, source_ew = labels.effect_targets.detach().to(device), labels.effect_weights.detach().to(device)
    unique = [(event, int(indices[0])) for event, indices in enumerate(candidates) if len(indices) == 1]
    destinations = [index for _, index in unique]
    for event, index in unique:
        if destinations.count(index) != 1:
            continue  # One g spanning multiple different events has no single P target.
        et[:, index], ew[:, index] = source_et[:, event], source_ew[:, event] * valid_t[:, index]
    boundary_targets, boundary_weights = torch.zeros_like(action_times).float(), torch.zeros_like(action_times).float()
    for anchor in labels.event_anchor_time.to(device):
        supported = torch.isclose(action_times, anchor, atol=1e-7, rtol=0)
        boundary_targets[supported], boundary_weights[supported] = 1., 1.
    report = dict(label_status=label_status, provenance=asdict(labels.provenance),
        forward_structure_modified=False, prediction_state_windows=states.cpu().tolist(),
        prediction_transition_windows=transitions.cpu().tolist(), condition_count=conditions,
        condition_support_segment_count=len(labels.support_segments), physical_support_end=labels.physical_support_end,
        predicted_state_count=count, valid_predicted_state_count=int(sv.sum()), **facts,
        locator_source_rows=int((source_lw > 0).sum()), locator_compatible_rows=int((lw > 0).sum()),
        locator_no_candidate_rows=int(((source_lw > 0) & ~allowed.any(-1)).sum()),
        locator_allowed_state_counts=allowed.sum(-1).cpu().tolist(),
        event_candidate_count_distribution=[len(indices) for indices in candidates],
        event_unique_crossing_count=len(unique), event_ambiguous_crossing_count=sum(len(i) > 1 for i in candidates),
        event_missing_crossing_count=sum(len(i) == 0 for i in candidates),
        event_mapped_transition_indices=[int(indices[0]) if len(indices) == 1
            and destinations.count(int(indices[0])) == 1 else -1 for indices in candidates],
        effect_source_active_pairs=int((source_ew > 0).sum()), effect_mapped_pairs=int((ew > 0).sum()),
        effect_positive_count=int(((et == 1) & (ew > 0)).sum()),
        effect_negative_count=int(((et == 0) & (ew > 0)).sum()),
        P_boundary_positive_count=events, P_boundary_negative_count=0,
        P_boundary_mapped_count=int((boundary_weights > 0).sum()),
        P_locator_semantics='coarse_condition_consistency_not_micro_stage_accuracy',
        predicted_J=len(transitions), state_evidence_reuse=diagnostics.get('state_evidence_reuse'),
        event_anchor_times=labels.event_anchor_time.cpu().tolist(),
        event_anchor_exact_boundary_hits=[bool(torch.isclose(diagnostics['boundary_times'], anchor.to(device),
            atol=1e-7, rtol=0).any()) for anchor in labels.event_anchor_time],
        transition_action_support_counts=[int(((action_times >= left) & (action_times < right)).sum())
            for left, right in transitions])
    if events:
        last_anchor = labels.event_anchor_time.max().to(device)
        token_times, gate = diagnostics['token_source_times'], diagnostics['gate']
        tail = token_times >= last_anchor
        tail_masks = diagnostics['transition_source_masks'] & tail[None]
        report['post_last_effect_tail'] = dict(
            duration=float(diagnostics['boundary_times'][-1] - last_anchor),
            real_payload_count=int(tail.sum()), selected_payload_count=int((tail & (gate > 0)).sum()),
            tail_transition_indices=(transitions[:, 0] >= last_anchor).nonzero(as_tuple=True)[0].cpu().tolist(),
            selected_payload_count_per_transition=(tail_masks & (gate > 0)[None]).sum(-1).cpu().tolist(),
            available_payload_count_per_transition=tail_masks.sum(-1).cpu().tolist())
    return MappedConditionEvents(allowed.detach(), lw.detach(), et.detach(), ew.detach(), boundary_targets,
        boundary_weights, valid_s, valid_t, report)


def condition_event_losses(locator_logits, effect_logits, diagnostics, mapped, *, query_valid, effect_valid):
    locator = set_valued_locator_loss(locator_logits, mapped.locator_targets,
        mapped.locator_weights * query_valid, mapped.state_valid)
    with torch.no_grad():
        probability = locator_logits.float().masked_fill(~mapped.state_valid, -torch.inf).softmax(-1)
        mass = probability.masked_fill(~mapped.locator_targets, 0).sum(-1)
        mapped.diagnostics['locator_compatible_probability_mass'] = mass.cpu().tolist()
        mapped.diagnostics['condition_consistency_loss'] = float(locator.detach())
        confidence, prediction = probability.max(-1)
        valid_count = mapped.state_valid.sum(-1).expand_as(confidence)
        entropy = -(probability * probability.clamp_min(1e-12).log()).sum(-1)
        entropy = torch.where(valid_count > 1, entropy / valid_count.clamp_min(2).float().log(),
                              torch.zeros_like(entropy))
        mapped.diagnostics['locator_calibration'] = dict(
            max_probability=confidence.cpu().tolist(), normalized_entropy=entropy.cpu().tolist(),
            condition_compatible=mapped.locator_targets.gather(-1, prediction[:, None]).squeeze(-1).cpu().tolist(),
            weights=(mapped.locator_weights * query_valid).cpu().tolist(),
            semantics='argmax_in_native_condition_support_set_not_micro_stage_accuracy')
        active = mapped.effect_weights * query_valid[:, None] * effect_valid * mapped.transition_valid
        rows, transitions = (active > 0).nonzero(as_tuple=True)
        mapped.diagnostics['admitted_effect_predictions'] = dict(
            query_rows=rows.cpu().tolist(), transition_indices=transitions.cpu().tolist(),
            targets=mapped.effect_targets[rows, transitions].cpu().tolist(),
            probabilities=effect_logits[rows, transitions].float().sigmoid().cpu().tolist(),
            weights=active[rows, transitions].cpu().tolist())
    return dict(locator=locator,
        match=weighted_bce(effect_logits, mapped.effect_targets,
            mapped.effect_weights * query_valid[:, None] * effect_valid * mapped.transition_valid),
        boundary=weighted_bce(diagnostics['boundary_logits'], mapped.boundary_targets, mapped.boundary_weights),
        selection=diagnostics['selection_loss'])
