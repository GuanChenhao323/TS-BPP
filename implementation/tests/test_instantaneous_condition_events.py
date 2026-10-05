"""P-I semantic regression fixtures, not physical or policy-success evidence."""
from dataclasses import fields, replace
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from test_condition_event_supervision import fixture
from tsbpp.condition_event_supervision import condition_event_losses
from tsbpp.instantaneous_condition_events import (InstantaneousConditionEventSupervision,
    compile_instantaneous_events, instantaneous_realization, map_instantaneous_events,
    anchor_condition_compatibility, containing_event_crossings)
from tsbpp.native_instantaneous_conditions import NativeInstantaneousConditionSupervision


def pi_fixture():
    old, diag = fixture()
    values = {field.name: getattr(old, field.name) for field in fields(old)}
    values.update(support_segments=torch.tensor([[1., 1.], [3., 3.], [4.9, 4.9],
        [5.1, 5.1], [6., 6.]], dtype=torch.float64), support_condition_ids=torch.tensor([0, 0, 0, 1, 1]),
        query_condition_mask=torch.tensor([[False, True]]), physical_support_end=6.)
    labels = InstantaneousConditionEventSupervision(**values,
        stable_confirm_time=torch.tensor([6.], dtype=torch.float64),
        stable_delay=torch.tensor([.9], dtype=torch.float64))
    return labels, diag


def mapped(labels, diag):
    return map_instantaneous_events(diag, labels, batch_size=1,
        approved_sidecars={'a' * 64: 'synthetic-Pv2'}, observed_query_windows=labels.query_windows,
        supervision_mode='privileged_diagnostic')


class InstantaneousTests(unittest.TestCase):
    def test_multiframe_context_does_not_override_exact_anchor_condition(self):
        labels, diag = pi_fixture()
        diag['state_source_masks'] = torch.ones(3, 3, dtype=torch.bool)
        diag['state_selected_time_bounds'] = torch.tensor([[1., 6.]] * 3, dtype=torch.float64)
        result = mapped(labels, diag)
        self.assertEqual(result.diagnostics['per_condition_compatible_state_counts'], [2, 1])
        self.assertEqual(result.effect_weights.tolist(), [[0., 1.]])
        self.assertEqual(result.diagnostics['P_diagnostic'], 'P-I')

    def test_nonexact_anchor_and_missing_terminal_are_never_nearest_or_carried(self):
        labels, diag = pi_fixture()
        diag['boundary_times'] = torch.tensor([1., 3.01, 6.05], dtype=torch.float64)
        diag['token_source_times'] = diag['boundary_times']
        diag['state_selected_time_bounds'] = torch.stack((diag['boundary_times'], diag['boundary_times']), -1)
        result = mapped(labels, diag)
        self.assertEqual(result.diagnostics['state_anchor_physical_available'], [True, False, False])
        self.assertFalse(result.effect_weights.any())
        self.assertFalse(result.locator_targets.any())

    def test_event_overlap_without_complete_flip_containment_is_rejected(self):
        compatible = torch.tensor([[True, False], [False, True]])
        candidates = containing_event_crossings(compatible, torch.tensor([[4., 5.]]),
            torch.tensor([0]), torch.tensor([1]), torch.tensor([[4.9, 5.1]]))
        self.assertEqual(candidates[0].tolist(), [])

    def test_admitted_fixture_loss_has_effect_gradient(self):
        labels, diag = pi_fixture()
        result = mapped(labels, diag)
        locator = torch.zeros(1, 3, requires_grad=True)
        effects = torch.zeros(1, 2, requires_grad=True)
        losses = condition_event_losses(locator, effects, diag, result,
            query_valid=torch.ones(1, dtype=torch.bool), effect_valid=torch.ones(1, 2, dtype=torch.bool))
        losses['match'].backward()
        self.assertGreater(float(losses['match'].detach()), 0)
        self.assertLess(float(effects.grad[0, 1]), 0)
        self.assertEqual(result.diagnostics['admitted_effect_predictions']['targets'], [1.])

    def test_stability_never_delays_physical_availability(self):
        times = np.arange(12, dtype=np.float64) * .05
        values = np.array([[False]] * 2 + [[True]] * 10)
        stable = np.zeros_like(values)
        stable[-1] = True
        result = compile_instantaneous_events(times, values, stable)
        np.testing.assert_array_equal(result['anchors'], [.1])
        np.testing.assert_array_equal(result['intervals'], [[.05, .1]])
        self.assertAlmostEqual(float(result['stable_delay'][0]), .45)
        np.testing.assert_array_equal(result['segments'][:, 0], times)
        self.assertEqual(instantaneous_realization(values, 1, 2, np.array([False]), np.array([True])), (1., 1.))

    def test_effect_requires_exact_before_pattern_and_current_before_or_after(self):
        values = np.array([[False, False], [True, False], [True, True], [True, True]])
        before, after = values[1], values[2]
        self.assertEqual(instantaneous_realization(values, 0, 2, before, after), (0., 0.))
        self.assertEqual(instantaneous_realization(values, 1, 2, before, after), (1., 1.))
        self.assertEqual(instantaneous_realization(values, 2, 3, before, after), (0., 0.))
        self.assertEqual(instantaneous_realization(values, None, 2, before, after), (0., 0.))

    def test_stable_supervision_is_not_silently_accepted_as_P_I(self):
        labels, diag = fixture()
        with self.assertRaises(TypeError):
            mapped(labels, diag)

    def test_nonmonotone_query_is_explicitly_excluded_from_both_targets(self):
        times = np.array([0., 1., 2.])
        prompt = dict(observation_time=times, predicate_values=np.array([[False], [True], [True]]),
                      predicate_known=np.ones((3, 1), dtype=bool))
        query = dict(prompt, predicate_values=np.array([[False], [True], [False]]))
        record = dict(role='train', task_uid='drawer', atoms=[['open', 'drawer']], source_sha256='b' * 64)
        provider = NativeInstantaneousConditionSupervision.__new__(NativeInstantaneousConditionSupervision)
        provider.source = SimpleNamespace(records={'p': record, 'q': record}, arrays={'p': prompt, 'q': query},
            time_sha256='e' * 64, sha256='f' * 64)
        provider.sha256, provider.approval = 'a' * 64, 'synthetic-P-I'
        provider.annotations = {uid: compile_instantaneous_events(a['observation_time'],
            a['predicate_values'], a['predicate_known']) for uid, a in provider.source.arrays.items()}
        request = SimpleNamespace(role='train', time_contract_sha256='e' * 64, prompt_uid='p',
            query_uids=('q',), observation_indices=(1,), query_windows=((0., 1.),),
            comparison_references=(SimpleNamespace(observation_index=0, observation_time=0.),))
        labels = provider(request)
        self.assertFalse(labels.query_condition_weight.any())
        self.assertFalse(labels.effect_weights.any())


    def test_recovery_query_without_P_source_is_unknown_without_masking_normal_row(self):
        times = np.array([0., 1., 2.])
        arrays = dict(observation_time=times,
                      predicate_values=np.array([[False], [False], [True]]),
                      predicate_known=np.ones((3, 1), dtype=bool))
        record = dict(role='train', task_uid='drawer', atoms=[['open', 'drawer']],
                      source_sha256='b' * 64)
        provider = NativeInstantaneousConditionSupervision.__new__(NativeInstantaneousConditionSupervision)
        provider.source = SimpleNamespace(records={'p': record, 'q': record},
            arrays={'p': arrays, 'q': arrays}, time_sha256='e' * 64, sha256='f' * 64)
        provider.sha256, provider.approval = 'a' * 64, 'synthetic-P-I'
        provider.annotations = {uid: compile_instantaneous_events(a['observation_time'],
            a['predicate_values'], a['predicate_known']) for uid, a in provider.source.arrays.items()}
        reference = SimpleNamespace(observation_index=0, observation_time=0.)
        request = SimpleNamespace(role='train', time_contract_sha256='e' * 64, prompt_uid='p',
            query_uids=('q', 'recovery'), observation_indices=(2, 1),
            query_windows=((0., 2.), (0., 1.)), comparison_references=(reference, reference),
            query_source_sha256=('b' * 64, 'c' * 64))
        labels = provider(request)
        self.assertEqual(labels.query_condition_weight.tolist(), [1., 0.])
        self.assertTrue(labels.effect_weights[0].any())
        self.assertFalse(labels.effect_weights[1].any())
        self.assertEqual(labels.provenance.query_source_sha256, ('b' * 64, 'c' * 64))


if __name__ == '__main__':
    unittest.main()
