"""Past-only comparison references; synthetic engineering evidence only."""
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from tsbpp.training_reference import sample_past_reference, training_reference_context
from test_structured_training import make_joint, batch_for


class TrainingReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(49)
        self.meta, self.policy = make_joint()
        self.batch = batch_for(self.meta, self.policy)

    def test_sampling_is_strictly_past_reproducible_and_never_crosses_reset(self):
        times = np.arange(160) * .05
        reset = np.zeros(160, dtype=bool)
        self.assertIsNone(sample_past_reference('episode', 0, times, reset))
        selected = sample_past_reference('episode', 100, times, reset)
        self.assertTrue(0 <= selected < 100)
        self.assertEqual(selected, sample_past_reference('episode', 100, times, reset))
        reset[90] = True
        self.assertTrue(90 <= sample_past_reference('episode', 100, times, reset) < 100)
        self.assertIsNone(sample_past_reference('episode', 90, times, reset))

    def test_sampling_covers_long_and_short_intervals_without_label_inputs(self):
        times, reset = np.arange(200) * .05, np.zeros(200, dtype=bool)
        gaps = [times[160] - times[sample_past_reference(f'episode_{i}', 160, times, reset)] for i in range(100)]
        self.assertTrue(any(gap <= 2 for gap in gaps))
        self.assertTrue(any(gap > 2 for gap in gaps))
        self.assertTrue(all(gap > 0 for gap in gaps))

    def test_long_reference_is_retained_with_actual_clock_and_live_gradient(self):
        first = self.batch['steps'][0]
        tokens = first.comparison_reference.tokens.detach().clone().requires_grad_()
        reference = replace(first.comparison_reference, tokens=tokens)
        later = replace(self.batch['steps'][-1], comparison_reference=reference,
                        observation_time=torch.full((2,), 5., dtype=torch.float64))
        context, identities, changed = training_reference_context(later, later.context)
        self.assertTrue(changed.all())
        self.assertEqual(identities, reference.identities)
        self.assertTrue(context.reference_mask[:, -1].all())
        torch.testing.assert_close(context.history_offsets[:, -1].double(), torch.full((2,), -4.2).double())
        context.history_tokens[:, -1].sum().backward()
        self.assertTrue((tokens.grad == 1).all())

    def test_existing_reference_is_replaced_without_duplicate_tokens(self):
        step = self.batch['steps'][0]
        context, _, _ = training_reference_context(step, step.context)
        self.assertEqual(context.history_tokens.shape[1], step.context.history_tokens.shape[1] + 1)
        self.assertEqual(int(context.history_valid.sum()), int(step.context.history_valid.sum()))
        self.assertFalse(context.history_valid[:, -1].any())
        self.assertFalse(context.reference_mask[:, -1].any())
        self.assertEqual(float(context.history_tokens[:, -1].abs().sum()), 0.)
        self.assertTrue(context.reference_mask[:, 0].all())
        torch.testing.assert_close(context.history_tokens[:, 0], step.comparison_reference.tokens)

    def test_absent_or_padded_reference_cannot_supervise_directed_effect(self):
        step = self.batch['steps'][0]
        context, identities, changed = training_reference_context(replace(step, comparison_reference=None), step.context)
        self.assertEqual(identities, (None, None))
        self.assertFalse(changed.any())
        self.assertFalse(context.reference_mask.any())
        padded = replace(step, query_valid=torch.tensor([True, False]))
        context, identities, changed = training_reference_context(padded, padded.context)
        self.assertEqual(identities, step.comparison_reference.identities)
        self.assertFalse(changed[1])
        self.assertFalse(context.history_valid[1].any())
        self.assertFalse(context.reference_mask[1].any())
        self.assertFalse(context.active_mask[1])

    def test_current_and_future_references_are_refused(self):
        step = self.batch['steps'][0]
        with self.assertRaisesRegex(ValueError, 'strictly past'):
            earlier = replace(step, observation_time=torch.full((2,), .8, dtype=torch.float64))
            training_reference_context(earlier, earlier.context)

    def test_locator_verifier_and_actor_use_one_observed_context(self):
        contexts = []
        score = self.policy.obs_encoder.score_context
        condition = self.policy.obs_encoder.condition_from_scores
        def capture(context):
            contexts.append(context)
            self.assertTrue(context.reference_mask.any())
            return score(context)
        def check(obs, context, scores, **kwargs):
            self.assertIs(context, contexts[-1])
            return condition(obs, context, scores, **kwargs)
        with patch.object(self.policy.obs_encoder, 'score_context', side_effect=capture), \
                patch.object(self.policy.obs_encoder, 'condition_from_scores', side_effect=check):
            loss = self.policy(self.batch)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(len(contexts), 4)

    def test_explicit_loss_labels_train_effects_while_runtime_quality_stays_unknown(self):
        from tsbpp.structured_supervision import PrivilegedObservationProvenance
        seen, labels = [], []
        def provider(request):
            source = labels[len(seen)]
            seen.append(request)
            old = source.provenance
            provenance = PrivilegedObservationProvenance(old.prompt_uid, old.query_uids,
                old.prompt_source_sha256, old.query_source_sha256, old.sidecar_sha256,
                old.time_audit_sha256, old.approval_id, old.split, old.time_convention,
                physical_reference_sha256='f' * 64, annotation_protocol_sha256='1' * 64,
                diagnostic_id='synthetic-past-reference-effect-contract')
            return replace(source, provenance=provenance,
                query_windows=torch.tensor(request.query_windows, dtype=torch.float64))
        meta, policy = make_joint(supervision_mode='privileged_diagnostic', loss_supervision_provider=provider)
        policy.runtime_config = replace(policy.runtime_config, min_quality=1.)
        batch = batch_for(meta, policy, supervised=True)
        labels.extend(step.supervision for step in batch['steps'])
        batch['steps'] = [replace(step, supervision=None, observation_quality=torch.zeros(2),
            history_sufficient=torch.zeros(2, dtype=torch.bool)) for step in batch['steps']]
        batch['adapter_diagnostics'] = dict(role='train', time_contract_sha256='e' * 64)
        policy(batch).backward()
        report = policy.get_training_report()
        self.assertTrue(all(row['supervision_weight_sums']['match'] > 0 for row in report['steps']))
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in policy.obs_encoder.verifier.parameters()
            if p.grad is not None), 0.)
        self.assertGreater(float(policy.obs_encoder.evidence_encoder.reference_role.grad.abs().sum()), 0.)
        self.assertTrue(all(row['runtime_status'] == ['uncertain', 'uncertain'] for row in report['steps']))
        self.assertTrue(all(request.attempt_references == (None, None) for request in seen))
        self.assertTrue(all(ref.observation_index == 2 for request in seen for ref in request.comparison_references))


if __name__ == '__main__':
    unittest.main()
