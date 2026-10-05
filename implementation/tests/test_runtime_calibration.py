"""Actual threshold semantics, unknown masks and sensor-only admission limits."""
import unittest

import torch

from tsbpp.runtime_calibration import (
    fit_locator_thresholds, fit_effect_threshold, fit_runtime_thresholds, collect_runtime_calibration_rows,
)
from tsbpp.observation_checks import NativeObservationIntegrityChecks


class RuntimeCalibrationTests(unittest.TestCase):
    def test_effect_criterion_does_not_choose_majority_negative_or_zero_coverage(self):
        result = fit_effect_threshold([0] * 99 + [1], [.05] * 99 + [.9], [1] * 100)
        self.assertEqual(result['status'], 'defined_discriminative')
        self.assertEqual(result['operating_point']['youden'], 1.)
        self.assertEqual(result['operating_point']['positive_recall'], 1.)
        self.assertGreater(result['settings']['min_completion_support'], .05)
        self.assertLessEqual(result['settings']['min_completion_support'], .9)

    def test_non_discriminative_effect_candidate_is_never_deployed(self):
        result = fit_effect_threshold([0, 1], [.2, .2], [1, 1])
        self.assertEqual(result['status'], 'non_discriminative_on_admitted_validation')
        self.assertEqual(result['operating_point']['youden'], 0.)
        self.assertIsNone(result['settings'])

    def test_observed_scores_are_threshold_candidates_not_only_coarse_grid(self):
        # The separating threshold 0.43 was absent from the old fixed grid.
        result = fit_effect_threshold([0, 1], [.42, .43], [1, 1])
        self.assertEqual(result['status'], 'defined_discriminative')
        self.assertEqual(result['operating_point']['youden'], 1.)
        self.assertAlmostEqual(result['settings']['min_completion_support'], .43)

    def test_unknown_zero_weight_is_not_a_negative_class(self):
        result = fit_effect_threshold([0, 1], [.05, .9], [0, 1])
        self.assertEqual(result['status'], 'undefined_without_both_effect_classes')
        self.assertIsNone(result['settings'])
        with self.assertRaisesRegex(ValueError, 'unknown'):
            fit_effect_threshold([float('nan'), 1], [.05, .9], [0, 1])

    def test_locator_fits_condition_set_correctness_and_keeps_one_class_undefined(self):
        result = fit_locator_thresholds([True, False], [.9, .2], [.1, .95], [1, 1])
        self.assertEqual(result['status'], 'defined_discriminative')
        self.assertEqual(result['operating_point']['youden'], 1.)
        single = fit_locator_thresholds([True, False], [.9, .2], [.1, .95], [1, 0])
        self.assertIsNone(single['settings'])

    def test_non_discriminative_locator_candidate_is_never_deployed(self):
        result = fit_locator_thresholds([True, False], [.5, .5], [.5, .5], [1, 1])
        self.assertEqual(result['status'], 'non_discriminative_on_admitted_validation')
        self.assertIsNone(result['settings'])

    def test_runtime_never_emits_partial_threshold_contract(self):
        reports = [{'steps': [{
            'valid_query_rows': 2,
            'supervision': {
                'effect_source_active_pairs': 2,
                'effect_mapped_pairs': 2,
                'locator_calibration': {
                    'condition_compatible': [True, False],
                    'max_probability': [.9, .2],
                    'normalized_entropy': [.1, .9],
                    'weights': [1., 1.],
                },
                'admitted_effect_predictions': {
                    'targets': [0, 1],
                    'probabilities': [.2, .2],
                    'weights': [1., 1.],
                },
            },
        }]}]
        result = fit_runtime_thresholds(reports)
        self.assertEqual(result['status'], 'not_deployable')
        self.assertIsNone(result['settings'])
        self.assertIsNotNone(result['locator']['settings'])
        self.assertIsNone(result['effect']['settings'])


    def test_raw_calibration_rows_are_preserved_before_fitting(self):
        reports = [{'steps': [{
            'valid_query_rows': 2,
            'supervision': {
                'effect_source_active_pairs': 3,
                'effect_mapped_pairs': 2,
                'locator_calibration': {
                    'condition_compatible': [True, False],
                    'max_probability': [.9, .2],
                    'normalized_entropy': [.1, .9],
                    'weights': [1., .5],
                },
                'admitted_effect_predictions': {
                    'targets': [0, 1],
                    'probabilities': [.42, .43],
                    'weights': [.5, 1.],
                },
            },
        }]}]
        rows = collect_runtime_calibration_rows(reports)
        self.assertEqual(rows['locator']['confidence'], [.9, .2])
        self.assertEqual(rows['effect']['probabilities'], [.42, .43])
        self.assertEqual(rows['denominators'], {
            'query_rows': 2, 'effect_source_pairs': 3, 'effect_mapped_pairs': 2})

    def test_tolerated_entropy_overshoot_is_undefined_instead_of_an_empty_max(self):
        result = fit_locator_thresholds([True, False], [.5, .5], [1.0000005, 1.0000005], [1, 1])
        self.assertEqual(result['status'], 'undefined_without_supported_grid_point')
        self.assertIsNone(result['settings'])

    def observations(self):
        rgb = torch.tensor([0., 1.]).reshape(1, 1, 1, 1, 2).expand(1, 2, 3, 2, 2).clone()
        current = dict(agentview_rgb=rgb, eye_in_hand_rgb=rgb.clone(), ee_pos=torch.zeros(1, 2, 3),
            ee_ori=torch.zeros(1, 2, 6), gripper_states=torch.zeros(1, 2, 2))
        history = dict(history_obs={key: value[:, None] for key, value in current.items()},
            history_pair_valid=torch.ones(1, 1, 2, dtype=torch.bool), history_offsets=torch.zeros(1, 1),
            history_action_exec=torch.zeros(1, 1, 10), history_action_valid=torch.ones(1, 1, dtype=torch.bool),
            history_action_offsets=torch.zeros(1, 1))
        return current, history

    def test_checker_measures_inputs_and_never_certifies_rollback(self):
        current, history = self.observations()
        checker = NativeObservationIntegrityChecks()
        healthy = checker(current, history)
        self.assertEqual(healthy.quality, 1.)
        self.assertTrue(healthy.history_sufficient)
        self.assertFalse(healthy.condition_check_supports_rollback)
        current['ee_pos'][0, 0, 0] = float('nan')
        self.assertEqual(checker(current, history).quality, 0.)

    def test_checker_rejects_blank_camera_and_future_history(self):
        current, history = self.observations()
        current['agentview_rgb'].zero_()
        self.assertEqual(NativeObservationIntegrityChecks()(current, history).quality, 0.)
        current, history = self.observations()
        history['history_offsets'].fill_(1.)
        self.assertFalse(NativeObservationIntegrityChecks()(current, history).history_sufficient)


if __name__ == '__main__':
    unittest.main()
