"""Loss-only native predicates and reference-relative realization semantics."""
import unittest
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

from tsbpp.predicate_supervision import NativePredicateSupervision, compile_predicate_states, realization_since_reference
from tsbpp.canonical_joint_batch import ObservedComparisonReference, SupervisionRequest
from tsbpp.structured_supervision import map_supervision, auxiliary_supervision_losses


class PredicateSupervisionTests(unittest.TestCase):
    def test_stable_completion_boundary_uses_first_actual_supported_sample(self):
        times = np.arange(12, dtype=float)
        values = np.array([[False]] * 6 + [[True]] * 6)
        known = np.ones_like(values)
        known[2:9] = False
        result = compile_predicate_states(times, values, known)
        np.testing.assert_array_equal(result['windows'], [[0, 1], [9, 11]])
        positives = result['boundary_windows'][result['boundary_targets'] == 1]
        np.testing.assert_array_equal(positives, [[9, 9]])
        self.assertFalse(any(left <= 5 <= right for left, right in result['boundary_windows']))

    def test_unknown_gaps_and_goal_regressions_do_not_become_known_state_windows(self):
        times = np.arange(8, dtype=float)
        values = np.array([[False]] * 4 + [[True]] * 4)
        known = np.ones_like(values)
        known[1] = False
        self.assertIsNone(compile_predicate_states(times, values, known))
        values[6:] = False
        self.assertIsNone(compile_predicate_states(times, values, np.ones_like(values)))

    def test_effects_bind_actual_past_unmet_reference_and_current_support(self):
        values = np.array([[False, False], [False, False], [True, False], [True, True]])
        known = np.ones_like(values)
        self.assertEqual(realization_since_reference(values, known, 0, 1, [0]), (0., 1.))
        self.assertEqual(realization_since_reference(values, known, 0, 2, [0]), (1., 1.))
        self.assertEqual(realization_since_reference(values, known, 2, 3, [0]), (0., 0.))
        self.assertEqual(realization_since_reference(values, known, None, 3, [1]), (0., 0.))
        known[3, 1] = False
        self.assertEqual(realization_since_reference(values, known, 0, 3, [1]), (0., 0.))

    def test_complete_bundle_admission_mapping_gradients_and_source_rejections(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            times = np.arange(80) * .05
            values = np.array([[False]] * 40 + [[True]] * 40)
            known = np.ones_like(values)
            known[:9] = False
            known[40:49] = False
            arrays = root / 'trace.npz'
            np.savez(arrays, observation_index=np.arange(80), observation_time=times,
                     predicate_values=values, predicate_known=known)
            digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
            rows = [dict(episode_uid=uid, role='train', task_uid='task', atoms=[['open', 'drawer']],
                source_sha256='b' * 64, arrays_path=arrays.name, arrays_sha256=digest(arrays), rows=80)
                for uid in ('prompt', 'query')]
            receipt = root / 'episodes.jsonl'
            receipt.write_text('\n'.join(json.dumps(row) for row in rows) + '\n')
            manifest = root / 'manifest.json'
            manifest.write_text(json.dumps(dict(schema='tsbpp-native-goal-predicate-P-1', status='complete',
                approval_id='synthetic-test', label_source='privileged_offline', new_executed_actions=0,
                rgb_payloads_read=False, test_sources_read=False, episodes=2,
                episodes_sha256=digest(receipt), time_contract_sha256='e' * 64)))
            sha = digest(manifest)
            provider = NativePredicateSupervision(manifest, sha, approval_id='synthetic-test')
            ref = ObservedComparisonReference(10, float(times[10]))
            request = SupervisionRequest('prompt', ('query', 'query'), 'train', 'e' * 64,
                (20, 60), ((.5, float(times[20])), (.5, float(times[60]))),
                attempt_references=(None, None), comparison_references=(ref, ref))
            labels = provider(request)
            torch.testing.assert_close(labels.effect_targets, torch.tensor([[0.], [1.]]))
            diag = dict(boundary_times=torch.tensor([.8, 2.7], dtype=torch.float64),
                action_times=torch.from_numpy(times), boundary_logits=torch.zeros(80, requires_grad=True),
                state_valid=torch.ones(1, 2, dtype=torch.bool), transition_valid=torch.ones(1, 1, dtype=torch.bool),
                state_window_seconds=(.05, .05), terminal_observation_present=True,
                selection_loss=torch.tensor(0., requires_grad=True))
            masks = torch.zeros(2, 80, dtype=torch.bool)
            masks[0, 16], masks[1, 54] = True, True
            diag.update(state_window_mode='nearest_observed',
                state_selected_time_bounds=torch.tensor([[.8, .8], [2.7, 2.7]], dtype=torch.float64),
                token_source_times=torch.from_numpy(times), gate=torch.ones(80), state_source_masks=masks)
            mapped = map_supervision(diag, labels, batch_size=2,
                approved_sidecars={sha: 'synthetic-test'}, supervision_mode='privileged_diagnostic',
                observed_query_windows=labels.query_windows)
            self.assertTrue((mapped.effect_weights > 0).all())
            self.assertEqual(int(((mapped.boundary_targets == 1) & (mapped.boundary_weights > 0)).sum()), 1)
            logits = torch.zeros(2, 1, requires_grad=True)
            losses = auxiliary_supervision_losses(torch.zeros(2, 2, requires_grad=True), logits, diag, mapped,
                query_valid=torch.ones(2, dtype=torch.bool), effect_valid=torch.ones(2, 1, dtype=torch.bool))
            (losses['match'] + losses['boundary']).backward()
            self.assertTrue((logits.grad.abs() > 0).all())
            for invalid in (replace(request, role='test'), replace(request, time_contract_sha256='f' * 64),
                replace(request, comparison_references=(ObservedComparisonReference(10, .55), ref))):
                with self.assertRaises(ValueError):
                    provider(invalid)


if __name__ == '__main__':
    unittest.main()
