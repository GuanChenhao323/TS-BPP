"""Calibration candidate bounds, raw support and runtime parameter compatibility."""
from copy import deepcopy
from pathlib import Path
import subprocess
import unittest

import numpy as np

from tsbpp.belief import BeliefConfig
from tsbpp.runtime_calibration import (
    ENTROPY_GRID, fit_locator_thresholds, fit_effect_threshold,
    collect_runtime_calibration_rows,
)


class CalibrationCandidateDomainTests(unittest.TestCase):
    def runtime_config(self, settings):
        return BeliefConfig(min_quality=.5, min_completion_support=.5,
            min_candidate_mass=.5, max_uncertain_steps=2, max_attempt_steps=10,
            max_elapsed_observations=20, retry_budget=1, **settings)

    def test_all_tolerated_overshoots_have_no_supported_legal_candidate(self):
        result = fit_locator_thresholds([True, False], [.5, .5],
                                       [1.0000005, 1.0000005], [1, 1])
        self.assertEqual(result['status'], 'undefined_without_supported_grid_point')
        self.assertIsNone(result['settings'])
        self.assertEqual(result['rows'], 2)
        self.assertEqual(result['candidate_entropy_count'], len(ENTROPY_GRID))

    def test_overshoot_difference_cannot_create_deployable_settings(self):
        result = fit_locator_thresholds([True, False], [.5, .5],
                                       [1.0000004, 1.0000005], [1, 1])
        self.assertEqual(result['status'], 'undefined_without_supported_grid_point')
        self.assertIsNone(result['settings'])

    def test_overshooting_samples_keep_class_support_and_original_weights(self):
        entropy = np.array([1.0000005, .9])
        weight = np.array([3., 4.])
        original_entropy, original_weight = entropy.copy(), weight.copy()
        result = fit_locator_thresholds([True, False], [.9, .2], entropy, weight)
        self.assertEqual(result['rows'], 2)
        self.assertEqual(result['compatible_rows'], 1)
        self.assertEqual(result['incompatible_rows'], 1)
        self.assertEqual(result['status'], 'non_discriminative_on_admitted_validation')
        self.assertEqual(result['operating_point']['positive_recall'], 0.)
        self.assertEqual(result['operating_point']['false_positive_rate'], 1.)
        self.assertEqual(result['operating_point']['accepted_weight'], 4.)
        np.testing.assert_array_equal(entropy, original_entropy)
        np.testing.assert_array_equal(weight, original_weight)

    def test_legal_observed_entropy_still_separates_between_grid_points(self):
        result = fit_locator_thresholds([True, False], [.5, .5], [.63, .64], [1, 1])
        self.assertEqual(result['status'], 'defined_discriminative')
        self.assertEqual(result['operating_point']['youden'], 1.)
        self.assertEqual(result['settings']['max_locator_entropy'], .63)
        self.runtime_config(result['settings'])

    def test_zero_and_one_are_inclusive_runtime_compatible_candidates(self):
        cases = [([.5, .5], [0., .1], 0.), ([.9, .2], [1., 1.], 1.)]
        for confidence, entropy, maximum in cases:
            with self.subTest(maximum=maximum):
                result = fit_locator_thresholds([True, False], confidence, entropy, [1, 1])
                self.assertEqual(result['status'], 'defined_discriminative')
                self.assertEqual(result['settings']['max_locator_entropy'], maximum)
                self.runtime_config(result['settings'])

    def test_tolerated_negative_entropy_does_not_become_negative_threshold(self):
        result = fit_locator_thresholds([True, False], [.5, .5], [-.0000005, 0.], [1, 1])
        self.assertIsNone(result['settings'])
        self.assertEqual(result['rows'], 2)
        self.assertEqual(result['candidate_entropy_count'], len(ENTROPY_GRID))
        self.assertGreaterEqual(result['operating_point']['max_locator_entropy'], 0.)

    def test_inputs_beyond_original_tolerance_are_still_rejected(self):
        for value in (-.000002, 1.000002):
            with self.subTest(entropy=value):
                with self.assertRaisesRegex(ValueError, 'Invalid model confidence/normalized entropy'):
                    fit_locator_thresholds([True, False], [.5, .5], [value, .5], [1, 1])

    def test_raw_receipt_rows_preserve_overshoots_and_support(self):
        reports = [{'steps': [{'valid_query_rows': 2, 'supervision': {
            'locator_calibration': {'condition_compatible': [True, False],
                'max_probability': [.5, .5], 'normalized_entropy': [1.0000004, 1.0000005],
                'weights': [3., 4.]},
            'admitted_effect_predictions': {'targets': [0, 1],
                'probabilities': [.42, .43], 'weights': [3., 4.]},
        }}]}]
        original = deepcopy(reports)
        rows = collect_runtime_calibration_rows(reports)
        fit_locator_thresholds(**rows['locator'])
        self.assertEqual(rows['locator']['entropy'], [1.0000004, 1.0000005])
        self.assertEqual(rows['locator']['weights'], [3., 4.])
        self.assertEqual(reports, original)

    def test_legal_domain_results_match_locked_full_module_before_fix(self):
        # The reference is the complete pinned module, not a replaced test assertion.
        root = Path(__file__).resolve().parents[2]
        source = subprocess.check_output(['git', '-C', str(root), 'show',
            '451175016b217e818f50153977c03fcb274fe006:implementation/tsbpp/runtime_calibration.py'],
            text=True, encoding='utf-8')
        reference = {}
        exec(compile(source, 'locked_runtime_calibration.py', 'exec'), reference)
        rng = np.random.default_rng(51005)
        for _ in range(12):
            target = np.tile([True, False], 6)
            confidence, entropy = rng.random(12), rng.random(12)
            entropy[:2] = [0., 1.]
            weight = rng.random(12) + .25
            actual = fit_locator_thresholds(target, confidence, entropy, weight)
            self.assertEqual(actual, reference['fit_locator_thresholds'](
                target, confidence, entropy, weight))
            if actual['settings'] is not None:
                self.runtime_config(actual['settings'])
            probabilities = rng.random(12)
            self.assertEqual(fit_effect_threshold(target, probabilities, weight),
                reference['fit_effect_threshold'](target, probabilities, weight))


if __name__ == '__main__':
    unittest.main()
