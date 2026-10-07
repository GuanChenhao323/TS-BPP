"""Optional observed references: full-source loss and native policy checks."""
from dataclasses import fields, is_dataclass, replace
import unittest
from unittest.mock import patch

import torch

from tsbpp.canonical_joint_batch import ObservedComparisonReference
from tsbpp.progress_alignment import weak_progress_targets, weak_locator_effect_loss
from tsbpp.training_reference import ObservedTrainingReference
from tsbpp.history_features import HistoryFeatureViews
from test_structured_training import make_joint, batch_for, prompt_inputs
from test_triplet_source_binding import triplet_batch


def cuda_tree(value):
    if isinstance(value, torch.Tensor):
        return value.cuda()
    if is_dataclass(value):
        return replace(value, **{f.name: cuda_tree(getattr(value, f.name)) for f in fields(value)})
    if isinstance(value, dict):
        return {key: cuda_tree(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(cuda_tree(item) for item in value)
    if isinstance(value, list):
        return [cuda_tree(item) for item in value]
    return value


class OptionalReferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(271)
        self.meta, self.policy = make_joint(supervision_mode='weak_progress')
        self.policy.unroll_steps = 1
        self.policy.obs_encoder.locator_source = 'native_current'

    def auxiliary_inputs(self, presence):
        batch = batch_for(self.meta, self.policy)
        encoding = batch['steps'][0].context.encoding
        count = len(presence)
        encoder = self.policy.obs_encoder
        modalities = len(encoder.current_keys)
        current = torch.randn(count, encoder.current_horizon * modalities, encoder.n_emb)
        tokens = torch.randn(count, modalities, encoder.n_emb, requires_grad=True)
        valid = torch.tensor(presence)[:, None].expand(count, modalities).clone()
        identities = tuple(ObservedComparisonReference(2, .8) if p else None for p in presence)
        native = torch.randn_like(tokens, requires_grad=True)
        reference = ObservedTrainingReference(identities, tokens, valid,
            native_tokens=native, native_valid=valid.clone())
        step = replace(batch['steps'][0], comparison_reference=reference,
            query_valid=torch.ones(count, dtype=torch.bool),
            observation_index=torch.full((count,), 4, dtype=torch.long),
            observation_time=torch.full((count,), 1., dtype=torch.float64))
        states = encoding.diagnostics['state_chunk_support'].shape[1]
        located = torch.randn(count, states, requires_grad=True)
        effect = torch.randn(count, states - 1, requires_grad=True)
        scores = dict(located=dict(logits=located, probabilities=located.softmax(-1)),
            effect=dict(logits=effect, valid=torch.ones_like(effect, dtype=torch.bool)),
            evidence=dict(usable=torch.ones(count, dtype=torch.bool)),
            state_valid=torch.ones_like(located, dtype=torch.bool))
        return step, encoding, scores, current

    def test_mixed_shuffled_rows_preserve_source_order_targets_and_statistics(self):
        step, encoding, scores, current = self.auxiliary_inputs([False, True, False, True])
        order = torch.tensor([3, 0, 1, 2])
        reference = step.comparison_reference
        step = replace(step, comparison_reference=reference.rows(order.tolist()))
        current = current[order]
        scores['located'] = {k: v[order] for k, v in scores['located'].items()}
        scores['effect'] = {k: v[order] for k, v in scores['effect'].items()}
        rows = torch.tensor([0, 2])
        encoder = self.policy.obs_encoder
        z = encoder.encode_current_progress(current, native_horizon=True)
        ref = step.comparison_reference
        rz = encoder.encode_current_progress(ref.native_tokens[rows], valid_mask=ref.native_valid[rows])
        diag = encoding.diagnostics
        expected = weak_progress_targets(z[rows], diag['progress_embeddings'][0],
            diag['state_chunk_support'][0], reference_progress=rz,
            reference_valid=torch.ones(len(rows), dtype=torch.bool),
            temperature=self.policy.progress_alignment_config.target_temperature,
            state_support_weight=diag['state_expected_evidence_count'],
            transition_support_weight=diag['transition_expected_evidence_count'])
        with patch.object(encoder, 'encode_current_progress', wraps=encoder.encode_current_progress) as calls, patch(
                'tsbpp.structured_training.weak_locator_effect_loss', wraps=weak_locator_effect_loss) as loss_call:
            losses, den, report = self.policy._weak_progress_auxiliary(step, encoding, scores, current)
        self.assertEqual(calls.call_count, 2)
        torch.testing.assert_close(calls.call_args.args[0], ref.native_tokens[rows])
        torch.testing.assert_close(calls.call_args.kwargs['valid_mask'], ref.native_valid[rows])
        actual = loss_call.call_args.args[2]
        for key in ('effect_target', 'effect_weight', 'reference_state_posterior'):
            torch.testing.assert_close(actual[key][rows], expected[key])
            self.assertEqual(float(actual[key][[1, 3]].abs().sum()), 0.)
            self.assertFalse(actual[key].requires_grad)
        eligible = scores['effect']['valid'][rows] & (expected['effect_weight'] > 0)
        self.assertAlmostEqual(den['match'], float(expected['effect_weight'][eligible].sum()), places=7)
        self.assertAlmostEqual(report['effect_target_mean'], float(expected['effect_target'].mean()), places=7)
        self.assertEqual(report['reference_support'], dict(rows=4, present=2, missing=2))
        self.assertTrue(all(row[0] in (0, 2) for row in
            report['admitted_effect_predictions']['query_transition_indices']))
        (losses['locator'] + losses['match']).backward()
        self.assertIsNone(reference.tokens.grad)
        self.assertIsNone(reference.native_tokens.grad)

    def test_all_missing_and_object_none_keep_locator_without_effect_support(self):
        for object_none in (False, True):
            with self.subTest(object_none=object_none):
                step, encoding, scores, current = self.auxiliary_inputs([False] * 3)
                if object_none:
                    step = replace(step, comparison_reference=None)
                encoder = self.policy.obs_encoder
                with patch.object(encoder, 'encode_current_progress', wraps=encoder.encode_current_progress) as calls:
                    losses, den, report = self.policy._weak_progress_auxiliary(step, encoding, scores, current)
                self.assertEqual(calls.call_count, 1)
                self.assertGreater(den['locator'], 0.)
                self.assertEqual(den['match'], 0.)
                self.assertEqual(float(losses['match'].detach()), 0.)
                self.assertIsNone(report['effect_target_mean'])
                self.assertNotIn('admitted_effect_predictions', report)
                self.assertEqual(report['reference_support'], dict(rows=3, present=0, missing=3))
                (losses['locator'] + losses['match']).backward()
                self.assertGreater(float(scores['located']['logits'].grad.abs().sum()), 0.)
                self.assertEqual(float(scores['effect']['logits'].grad.abs().sum()), 0.)

    def test_both_identity_token_contradictions_report_row_and_clock(self):
        for present, token_valid in ((True, False), (False, True)):
            with self.subTest(present=present):
                step, encoding, scores, current = self.auxiliary_inputs([present, present])
                ref = step.comparison_reference
                valid = ref.valid.clone()
                valid[1] = token_valid
                step = replace(step, comparison_reference=replace(ref, valid=valid, native_valid=valid.clone()))
                with self.assertRaisesRegex(ValueError, "identity/token support mismatch.*'row': 1.*observation_time"):
                    self.policy._weak_progress_auxiliary(step, encoding, scores, current)

    def test_all_valid_matches_original_formula_loss_denominators_and_logit_gradients(self):
        step, encoding, scores, current = self.auxiliary_inputs([True] * 3)
        encoder = self.policy.obs_encoder
        ref, diag = step.comparison_reference, encoding.diagnostics
        targets = weak_progress_targets(encoder.encode_current_progress(current, native_horizon=True),
            diag['progress_embeddings'][0], diag['state_chunk_support'][0],
            reference_progress=encoder.encode_current_progress(ref.native_tokens, valid_mask=ref.native_valid),
            reference_valid=torch.ones(3, dtype=torch.bool),
            temperature=self.policy.progress_alignment_config.target_temperature,
            state_support_weight=diag['state_expected_evidence_count'],
            transition_support_weight=diag['transition_expected_evidence_count'])
        expected, expected_den = weak_locator_effect_loss(scores['located']['logits'],
            scores['effect']['logits'], targets, locator_valid=scores['state_valid'],
            effect_valid=scores['effect']['valid'])
        gradients = torch.autograd.grad(sum(expected.values()),
            (scores['located']['logits'], scores['effect']['logits']), retain_graph=True)
        actual, actual_den, _ = self.policy._weak_progress_auxiliary(step, encoding, scores, current)
        self.assertEqual(actual_den, expected_den)
        for key in actual:
            torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
        actual_gradients = torch.autograd.grad(sum(actual.values()),
            (scores['located']['logits'], scores['effect']['logits']))
        for actual_grad, expected_grad in zip(actual_gradients, gradients):
            torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)
        self.assertTrue(all(not value.requires_grad for value in targets.values()))

    def native_batch(self, presence):
        batch = triplet_batch(self.meta, self.policy)
        step = batch['steps'][0]
        ref = step.comparison_reference
        valid = ref.valid & torch.tensor(presence)[:, None]
        ref = replace(ref, identities=tuple(r if p else None for r, p in zip(ref.identities, presence)),
                      valid=valid, native_valid=valid.clone())
        batch['steps'] = [replace(step, comparison_reference=ref)]
        return batch

    def test_full_native_triplet_mixed_missing_and_none_keep_action_locator_gradients(self):
        for mode in ('mixed', 'missing', 'none'):
            with self.subTest(mode=mode):
                batch = self.native_batch([False, mode == 'mixed'])
                if mode == 'none':
                    batch['steps'] = [replace(batch['steps'][0], comparison_reference=None)]
                self.policy.zero_grad(set_to_none=True)
                loss = self.policy(batch)
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                report = self.policy.get_training_report()
                self.assertGreater(report['denominators']['action'], 0.)
                self.assertGreater(report['denominators']['locator'], 0.)
                if mode != 'mixed':
                    self.assertEqual(report['denominators']['match'], 0.)
                for module in (self.policy.model, self.policy.obs_encoder.locator):
                    gradients = [p.grad for p in module.parameters() if p.grad is not None]
                    self.assertTrue(all(torch.isfinite(g).all() for g in gradients))
                    self.assertTrue(any(bool(g.any()) for g in gradients))

    def test_strict_progress_encoder_still_rejects_all_padding(self):
        encoder = self.policy.obs_encoder.progress_encoder
        with self.assertRaisesRegex(ValueError, 'at least one real token'):
            encoder.encode_current(torch.zeros(1, 2, encoder.dim), torch.ones(1, 2, dtype=torch.bool))

    def test_native_triplet_rejects_both_identity_payload_contradictions(self):
        for present in (True, False):
            with self.subTest(present=present):
                batch = self.native_batch([True, present])
                step = batch['steps'][0]
                valid = step.comparison_reference.valid.clone()
                valid[1] = not present
                batch['steps'] = [replace(step, comparison_reference=replace(
                    step.comparison_reference, valid=valid, native_valid=valid.clone()))]
                with self.assertRaisesRegex(ValueError, "identity/token support mismatch.*'row': 1"):
                    self.policy(batch)

    def test_zero_valued_tokens_with_real_masks_are_not_missing(self):
        step, encoding, scores, current = self.auxiliary_inputs([True, True])
        step = replace(step, comparison_reference=replace(step.comparison_reference,
            tokens=torch.zeros_like(step.comparison_reference.tokens),
            native_tokens=torch.zeros_like(step.comparison_reference.native_tokens)))
        _, _, report = self.policy._weak_progress_auxiliary(step, encoding, scores, current)
        self.assertEqual(report['reference_support'], dict(rows=2, present=2, missing=0))

    def test_raw_entry_checks_payload_before_metadata_can_mask_it(self):
        for identity_present, token_present, metadata_valid in (
                (False, True, False), (True, False, True),
                (True, True, False), (False, False, True)):
            with self.subTest(identity=identity_present, token=token_present, metadata=metadata_valid):
                batch = self.native_batch([True, True])
                step = batch['steps'][0]
                ref = step.comparison_reference
                identities = (ref.identities[0], ref.identities[1] if identity_present else None)
                valid = ref.valid.clone()
                valid[1] = token_present
                raw = dict(batch, steps=[dict(meta=dict(observation_index=step.observation_index,
                    observation_time=step.observation_time))],
                    observation_quality=step.observation_quality[None],
                    history_sufficient=step.history_sufficient[None],
                    comparison_reference=dict(source_uids=batch['query_uids'], identities=identities,
                        observation_index=torch.tensor([2, 2 if identity_present else -1]),
                        observation_time=torch.tensor([.8, .8 if identity_present else 0.], dtype=torch.float64),
                        valid=torch.tensor([True, metadata_valid]),
                        history=dict(history_pair_valid=torch.ones(2, 1, 2, dtype=torch.bool))))
                # Controlled observation readout exercises the actual raw-entry
                # caller, including the former metadata AND that hid bad rows.
                with patch.object(self.policy, 'encode_history_views', return_value=HistoryFeatureViews(
                        tokens=ref.tokens[:, None], offsets=torch.zeros(2, 1), valid=valid[:, None],
                        native_observations=ref.native_tokens[:, None], native_valid=valid[:, None])):
                    with self.assertRaisesRegex(ValueError, 'Comparison reference.*row'):
                        self.policy.prepare_training_batch(raw, encoding=step.context.encoding)

    @unittest.skipUnless(torch.cuda.is_available(), 'Requires actual CUDA BF16 execution')
    def test_cuda_bf16_full_native_triplet_mixed_reference_backward(self):
        batch = self.native_batch([False, True])
        self.policy.cuda().train()
        batch = cuda_tree(batch)
        primary = self.policy.encode_training_prompt(cuda_tree(prompt_inputs(self.meta)))
        step = batch['steps'][0]
        batch['steps'] = [replace(step, context=replace(step.context, encoding=primary))]
        for role in ('paired', 'third'):
            batch[role + '_training_prompt_encoding'] = self.policy.encode_training_prompt(
                cuda_tree(prompt_inputs(self.meta)))
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss = self.policy(batch)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        gradients = [p.grad for p in self.policy.parameters() if p.grad is not None]
        self.assertTrue(all(torch.isfinite(g).all() for g in gradients))
        report = self.policy.get_training_report()
        self.assertGreater(report['denominators']['action'], 0.)
        self.assertGreater(report['denominators']['boundary'], 0.)
        self.assertEqual(report['steps'][0]['supervision']['reference_support'],
                         dict(rows=2, present=1, missing=1))
        self.policy.eval()
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            self.policy(batch)
        report = self.policy.get_training_report()
        self.assertTrue(all(row[0] == 1 for row in report['steps'][0]['supervision'][
            'admitted_effect_predictions']['query_transition_indices']))


if __name__ == '__main__':
    unittest.main()
