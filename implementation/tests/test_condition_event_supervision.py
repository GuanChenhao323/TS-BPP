"""P-v2 partial physical facts; synthetic engineering fixtures only."""
from dataclasses import replace
import unittest

import numpy as np
import torch

from tsbpp.condition_event_supervision import (PredicateConditionEventSupervisionV2,
    compile_predicate_condition_events_v2, map_condition_events, condition_event_losses,
    set_valued_locator_loss, directed_event_crossings)
from tsbpp.structured_supervision import PrivilegedObservationProvenance


def fixture():
    provenance = PrivilegedObservationProvenance('prompt', ('query',), 'b' * 64, ('c' * 64,),
        'a' * 64, 'e' * 64, 'synthetic-Pv2', 'train', 'verified_custom',
        physical_reference_sha256='f' * 64, annotation_protocol_sha256='a' * 64, diagnostic_id='synthetic')
    labels = PredicateConditionEventSupervisionV2(provenance, torch.tensor([[1., 6.]]).double(),
        torch.tensor([[False], [True]]), torch.tensor([[0., 5.], [5.1, 10.]]).double(),
        torch.tensor([0, 1]), torch.tensor([0]), torch.tensor([1]),
        torch.tensor([[4.9, 5.1]]).double(), torch.tensor([5.1]).double(), torch.tensor([[True]]),
        torch.tensor([[True, False]]), torch.ones(1), torch.ones(1, 1), torch.ones(1, 1), 10.)
    times = torch.tensor([1., 3., 6.]).double()
    diag = dict(boundary_times=times, action_times=torch.tensor([1., 3., 5.1, 6.]).double(),
        boundary_logits=torch.zeros(4, requires_grad=True), state_valid=torch.ones(1, 3, dtype=torch.bool),
        transition_valid=torch.ones(1, 2, dtype=torch.bool), state_window_mode='nearest_observed',
        state_selected_time_bounds=torch.stack((times, times), -1), terminal_observation_present=True,
        state_source_masks=torch.eye(3, dtype=torch.bool), token_source_times=times, gate=torch.ones(3),
        transition_source_masks=torch.tensor([[True, False, False], [False, True, False]]),
        selection_loss=torch.tensor(0., requires_grad=True))
    return labels, diag


def mapped(labels, diag):
    return map_condition_events(diag, labels, batch_size=1, approved_sidecars={'a' * 64: 'synthetic-Pv2'},
        observed_query_windows=labels.query_windows, supervision_mode='privileged_diagnostic')


class ConditionEventTests(unittest.TestCase):
    def test_set_locator_and_wide_unique_crossing_have_correct_gradients(self):
        labels, diag = fixture()
        result = mapped(labels, diag)
        self.assertEqual(result.locator_targets.tolist(), [[True, True, False]])
        self.assertEqual(result.effect_weights.tolist(), [[0., 1.]])
        locator, effects = torch.zeros(1, 3, requires_grad=True), torch.zeros(1, 2, requires_grad=True)
        losses = condition_event_losses(locator, effects, diag, result, query_valid=torch.ones(1, dtype=torch.bool),
            effect_valid=torch.ones(1, 2, dtype=torch.bool))
        self.assertAlmostEqual(float(losses['locator'].detach()), float(np.log(1.5)), places=6)
        (losses['locator'] + losses['match'] + losses['boundary']).backward()
        self.assertTrue((locator.grad.abs() > 0).all())
        self.assertGreater(abs(float(effects.grad[0, 1])), 0.)
        self.assertEqual(int((result.boundary_weights > 0).sum()), 1)
        self.assertEqual(result.diagnostics['P_boundary_negative_count'], 0)

    def test_missing_after_and_unsupported_terminal_never_gain_effect_truth(self):
        labels, diag = fixture()
        for endpoint in (4., 10.05):
            times = torch.tensor([1., 3., endpoint]).double()
            current = dict(diag, boundary_times=times, token_source_times=times,
                state_selected_time_bounds=torch.stack((times, times), -1))
            result = mapped(labels, current)
            self.assertFalse(result.effect_weights.any())
            if endpoint > 10:
                self.assertFalse(result.locator_targets[0, -1])

    def test_multiple_crossings_are_not_arbitrarily_selected(self):
        compatible = torch.tensor([[True, False], [False, True], [True, False], [False, True]])
        candidates = directed_event_crossings(compatible, torch.tensor([[1., 3.], [3., 5.], [5., 7.]]),
            torch.tensor([0]), torch.tensor([1]), torch.tensor([[2., 6.]]))
        self.assertEqual(candidates[0].tolist(), [0, 2])

    def test_terminal_support_hull_preserves_preceding_and_unknown_endpoint_times(self):
        labels, diag = fixture()
        labels = replace(labels, physical_support_end=5.95,
            support_segments=torch.tensor([[0., 5.], [5.1, 5.95]], dtype=torch.float64))
        diag.update(token_source_times=torch.tensor([1., 3., 5.9, 6.], dtype=torch.float64), gate=torch.ones(4),
            state_source_masks=torch.tensor([[True, False, False, False],
                [False, True, False, False], [False, False, True, True]]),
            transition_source_masks=torch.tensor([[True, False, False, False],
                [False, True, True, False]]),
            state_selected_time_bounds=torch.tensor([[1., 1.], [3., 3.], [5.9, 6.]], dtype=torch.float64))
        result = mapped(labels, diag)
        self.assertEqual(result.diagnostics['prediction_state_windows'][-1], [5.9, 6.])
        self.assertEqual(result.diagnostics['state_compatible_conditions'][-1], [False, True])
        self.assertEqual(result.diagnostics['physical_support_end'], 5.95)

    def test_unknown_gaps_remain_separate_and_regression_is_unsupported(self):
        times = np.arange(8, dtype=float)
        values = np.array([[False]] * 6 + [[True]] * 2)
        known = np.ones_like(values)
        known[3] = False
        result = compile_predicate_condition_events_v2(times, values, known)
        np.testing.assert_array_equal(result['segments'], [[0, 2], [4, 5], [6, 7]])
        np.testing.assert_array_equal(result['ids'], [0, 0, 1])
        values[-1] = False
        self.assertEqual(compile_predicate_condition_events_v2(times, values, known)['status'],
                         'unsupported_nonmonotone_P')

    def test_empty_set_loss_is_safe_and_event_facts_are_validated(self):
        logits = torch.tensor([[float('nan'), float('nan')]], requires_grad=True)
        loss = set_valued_locator_loss(logits, torch.zeros(1, 2, dtype=torch.bool), torch.zeros(1),
            torch.zeros(1, 2, dtype=torch.bool))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        labels, diag = fixture()
        for invalid in (replace(labels, event_anchor_time=torch.tensor([11.])),
            replace(labels, event_interval=torch.tensor([[5., 4.]])),
            replace(labels, event_changed_atoms=torch.tensor([[False]]))):
            with self.assertRaises(ValueError):
                mapped(invalid, diag)


if __name__ == '__main__':
    unittest.main()
