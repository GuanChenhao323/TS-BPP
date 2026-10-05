"""P-I: exact physical occupancy, native flip event, instantaneous realization.

This separately typed diagnostic does not reinterpret stable P-v2 or W labels.
Multiple input observations remain contextual evidence; labels bind exact model
anchors only after the forward pass. Persistence never defines availability.
"""
from dataclasses import dataclass

import numpy as np
import torch

from .condition_event_supervision import (PredicateConditionEventSupervisionV2,
    compile_predicate_condition_events_v2, _map_condition_events)


@dataclass(frozen=True)
class InstantaneousConditionEventSupervision(PredicateConditionEventSupervisionV2):
    stable_confirm_time: torch.Tensor
    stable_delay: torch.Tensor


def compile_instantaneous_events(times, values, stable):
    if stable.dtype != np.bool_ or stable.shape != values.shape:
        raise ValueError('Require separate source persistence diagnostics')
    result = compile_predicate_condition_events_v2(times, values, np.ones_like(values))
    if result['status'] != 'supported':
        return result
    # Exact physical rows, not intervals interpolating availability between rows.
    condition = np.array([np.flatnonzero((result['patterns'] == value).all(-1))[0]
                          for value in values], dtype=np.int64)
    result['segments'] = np.stack((times, times), axis=-1)
    result['ids'] = condition
    confirmations, delays = [], []
    for after, anchor in zip(result['after'], result['anchors']):
        supported = np.flatnonzero((times >= anchor) & (condition == after) & stable.all(-1))
        confirmed = float(times[supported[0]]) if len(supported) else float('nan')
        confirmations.append(confirmed)
        delays.append(confirmed - anchor)
    result['stable_confirm_time'] = np.array(confirmations)
    result['stable_delay'] = np.array(delays)
    return result


def instantaneous_realization(values, reference, current, before, after):
    if reference is None or not 0 <= reference < current < len(values):
        return 0., 0.
    if not np.array_equal(values[reference], before):
        return 0., 0.
    if np.array_equal(values[current], after):
        return 1., 1.
    if np.array_equal(values[current], before):
        return 0., 1.
    return 0., 0.


def anchor_condition_compatibility(diagnostics, segments, condition_ids, condition_count):
    anchors = diagnostics['boundary_times'].detach().double()
    valid = diagnostics['state_valid'][0].detach()
    times = segments.detach().to(anchors.device).double()
    ids = condition_ids.detach().to(anchors.device)
    if (times.ndim != 2 or times.shape[1] != 2 or len(times) == 0
            or not torch.equal(times[:, 0], times[:, 1])
            or not (times[1:, 0] > times[:-1, 0]).all() or anchors.shape != valid.shape):
        raise ValueError('P-I requires ordered exact physical rows and model state anchors')
    exact = torch.isclose(anchors[:, None], times[:, 0][None], atol=1e-7, rtol=0)
    if (exact.sum(-1) > 1).any():
        raise ValueError('An anchor must not have multiple exact physical source rows')
    compatible = torch.zeros(len(anchors), condition_count, dtype=torch.bool, device=anchors.device)
    for condition in range(condition_count):
        compatible[:, condition] = (exact & (ids == condition)[None]).any(-1) & valid
    return compatible, dict(per_condition_compatible_state_counts=compatible.sum(0).cpu().tolist(),
        state_ambiguous_condition_count=0, state_no_P_support_count=int((~exact.any(-1)).sum()),
        state_compatible_conditions=compatible.cpu().tolist(),
        state_anchor_physical_available=exact.any(-1).cpu().tolist(),
        prediction_state_anchor_times=anchors.cpu().tolist(),
        state_condition_semantics='native_occupancy_at_exact_predicted_anchor')


def containing_event_crossings(compatible, transitions, before, after, intervals):
    candidates = []
    for first, last, interval in zip(before, after, intervals):
        contains = (transitions[:, 0] <= interval[0] + 1e-7) & (transitions[:, 1] >= interval[1] - 1e-7)
        candidate = compatible[:-1, first] & compatible[1:, last] & contains
        candidates.append(candidate.nonzero(as_tuple=True)[0])
    return candidates


def map_instantaneous_events(diagnostics, labels, **kwargs):
    if not isinstance(labels, InstantaneousConditionEventSupervision):
        raise TypeError('P-I cannot consume stable P-S supervision')
    if (len(labels.support_segments) == 0
            or abs(float(labels.support_segments[-1, 1]) - labels.physical_support_end) > 1e-7
            or labels.stable_confirm_time.shape != labels.event_anchor_time.shape
            or labels.stable_delay.shape != labels.event_anchor_time.shape):
        raise ValueError('P-I physical endpoint or separate stability dimensions disagree')
    confirmed = torch.isfinite(labels.stable_confirm_time)
    if ((labels.stable_confirm_time[confirmed] < labels.event_anchor_time[confirmed]).any()
            or (labels.stable_confirm_time[confirmed] > labels.physical_support_end + 1e-7).any()
            or not torch.allclose(labels.stable_delay[confirmed],
                labels.stable_confirm_time[confirmed] - labels.event_anchor_time[confirmed], atol=1e-7, rtol=0)):
        raise ValueError('Stability confirmation must be separately bounded actual source evidence')
    mapped = _map_condition_events(diagnostics, labels, condition_resolver=anchor_condition_compatibility,
        crossing_resolver=containing_event_crossings,
        label_status='reviewed_privileged_instantaneous_condition_event_P_I', **kwargs)
    report = mapped.diagnostics
    stable = labels.stable_confirm_time.detach().cpu().tolist()
    delay = labels.stable_delay.detach().cpu().tolist()
    report.update(P_diagnostic='P-I', stability_defines_physical_availability=False,
        effect_semantics='instantaneous_realization_since_actual_observed_reference',
        raw_event_intervals=labels.event_interval.detach().cpu().tolist(),
        prediction_state_valid=diagnostics['state_valid'][0].detach().cpu().tolist(),
        raw_first_true_times=labels.event_anchor_time.detach().cpu().tolist(),
        stable_confirm_times=[value if np.isfinite(value) else None for value in stable],
        stable_delays=[value if np.isfinite(value) else None for value in delay],
        query_condition_mask=labels.query_condition_mask.detach().cpu().tolist())
    mapped_indices = report['event_mapped_transition_indices']
    for index in mapped_indices:
        if index >= 0 and report['transition_action_support_counts'][index] < 1:
            raise ValueError('P-I event mapping requires real action support')
    return mapped
