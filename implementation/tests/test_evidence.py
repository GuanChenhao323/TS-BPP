import unittest

import torch

from tsbpp.evidence import ExecutionEvidenceEncoder, PromptEffectVerifier, PromptStateLocator
from tsbpp.losses import masked_diffusion_mse, soft_locator_loss, weighted_bce
from tsbpp.selection import AlternatingChunkGlobalEncoder, hard_concrete


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        torch.set_num_threads(1)

    def test_invalid_future_and_padding_cannot_change_history(self):
        model = ExecutionEvidenceEncoder(32, 4).eval()
        tokens = torch.randn(2, 4, 3, 32)
        valid = torch.ones(2, 4, 3, dtype=torch.bool)
        valid[:, -1] = False
        offsets = torch.tensor([[-1., -.5, 0., 1.]]).expand(2, -1)
        reference = torch.zeros(2, 4, dtype=torch.bool)
        first = model(tokens, offsets, valid, reference)
        tokens[:, -1] = float("nan")
        second = model(tokens, offsets, valid, reference)
        torch.testing.assert_close(first["evidence"], second["evidence"])
        valid[:, -1] = True
        with self.assertRaises(ValueError):
            model(tokens, offsets, valid, reference)

    def test_all_invalid_is_unknown_not_nan(self):
        model = ExecutionEvidenceEncoder(32, 4)
        result = model(torch.full((1, 2, 3, 32), float("nan")),
                       torch.full((1, 2), float("nan")), torch.zeros(1, 2, 3, dtype=torch.bool),
                       torch.zeros(1, 2, dtype=torch.bool))
        self.assertFalse(result["usable"].item())
        self.assertTrue(torch.isfinite(result["evidence"]).all())
        locator = PromptStateLocator(32)
        located = locator(result["state"], torch.randn(1, 3, 32), torch.zeros(1, 3, dtype=torch.bool))
        self.assertEqual(located["probabilities"].sum().item(), 0)

    def test_attempt_reference_changes_effect_without_changing_persistent_state(self):
        model = ExecutionEvidenceEncoder(32, 4).eval()
        tokens = torch.randn(1, 4, 3, 32, requires_grad=True)
        valid = torch.ones(1, 4, 3, dtype=torch.bool)
        offsets = torch.tensor([[-.3, -.2, -.1, 0.]])
        first_reference = torch.tensor([[True, False, False, False]])
        second_reference = torch.tensor([[False, False, True, False]])
        first = model(tokens, offsets, valid, first_reference)
        second = model(tokens, offsets, valid, second_reference)
        self.assertFalse(torch.equal(first["evidence"], second["evidence"]))
        torch.testing.assert_close(first["state"], second["state"], rtol=0, atol=0)
        first["evidence"].square().sum().backward()
        self.assertGreater(float(model.reference_role.grad.abs().sum()), 0)
        self.assertGreater(float(tokens.grad.abs().sum()), 0)
        for reference in (torch.ones(1, 4, dtype=torch.bool), torch.zeros(1, 4)):
            with self.assertRaises(ValueError):
                model(tokens, offsets, valid, reference)
        valid[:, 0] = False
        with self.assertRaises(ValueError):
            model(tokens, offsets, valid, first_reference)

    def test_matching_reaches_both_required_and_actual_evidence(self):
        verifier = PromptEffectVerifier(32, 4)
        g = torch.randn(2, 2, 4, 32, requires_grad=True)
        e = torch.randn(2, 3, 32, requires_grad=True)
        result = verifier(g, e, torch.ones(2, 2, dtype=torch.bool), torch.ones(2, 3, dtype=torch.bool))
        loss = weighted_bce(result["logits"], torch.tensor([[1., 0.], [0., 1.]]), result["valid"].float())
        loss.backward()
        self.assertGreater(g.grad.abs().sum().item(), 0)
        self.assertGreater(e.grad.abs().sum().item(), 0)

    def test_autocast_verifier_preserves_dtype_and_invalid_rows(self):
        # Real full-model residual tokens can remain float32 under bf16
        # autocast, while the score Linear emits bf16. Include absent evidence
        # and NaN padding so promotion cannot bypass validity or poison grads.
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                verifier = PromptEffectVerifier(32, 4)
                transition_valid = torch.tensor([[True, False], [True, True]])
                evidence_valid = torch.tensor([[True, True, False], [False, False, False]])
                valid = transition_valid & evidence_valid.any(-1, keepdim=True)
                g = torch.randn(2, 2, 4, 32, dtype=dtype).masked_fill(~valid[..., None, None], float('nan')).requires_grad_()
                e = torch.randn(2, 3, 32, dtype=dtype).masked_fill(~evidence_valid[..., None], float('nan')).requires_grad_()
                with torch.autocast('cpu', dtype=torch.bfloat16):
                    result = verifier(g, e, transition_valid, evidence_valid)
                    loss = weighted_bce(result['logits'], torch.ones(2, 2), result['valid'].float())
                self.assertEqual(result['logits'].dtype, dtype)
                torch.testing.assert_close(result['valid'], valid)
                self.assertTrue(torch.isfinite(result['logits']).all())
                self.assertEqual(float(result['logits'][~valid].detach().abs().sum()), 0)
                loss.backward()
                for tensor in (g, e):
                    self.assertTrue(torch.isfinite(tensor.grad).all())
                    self.assertGreater(float(tensor.grad.abs().sum()), 0)
                self.assertEqual(float(g.grad[~valid].abs().sum()), 0)
                self.assertEqual(float(e.grad[~evidence_valid].abs().sum()), 0)

    def test_low_precision_score_with_float_residual_tokens(self):
        class AutocastHead(torch.nn.Module):
            def __init__(self, head):
                super().__init__()
                self.head = head

            def forward(self, value):
                # CPU index_copy autocast promotes types, unlike the observed
                # CUDA path. End the head's autocast before the scatter to
                # reproduce the actual float residual / bf16 score contract.
                with torch.autocast('cpu', dtype=torch.bfloat16):
                    return self.head(value)

        verifier = PromptEffectVerifier(32, 4)
        verifier.score = AutocastHead(verifier.score)
        g = torch.randn(1, 2, 4, 32, requires_grad=True)
        e = torch.randn(1, 3, 32, requires_grad=True)
        result = verifier(g, e, torch.tensor([[True, False]]), torch.ones(1, 3, dtype=torch.bool))
        self.assertEqual(result['logits'].dtype, torch.float32)
        self.assertEqual(float(result['logits'][0, 1].detach()), 0)
        result['logits'].sum().backward()
        self.assertTrue(torch.isfinite(g.grad).all())
        self.assertTrue(torch.isfinite(e.grad).all())
        self.assertGreater(float(g.grad[0, 0].abs().sum()), 0)
        self.assertEqual(float(g.grad[0, 1].abs().sum()), 0)
        self.assertGreater(float(e.grad.abs().sum()), 0)

    def test_mask_excludes_bad_actions_without_nan(self):
        prediction = torch.randn(1, 4, 10, requires_grad=True)
        target = torch.zeros_like(prediction)
        target[:, 1] = float("nan")
        valid = torch.tensor([[True, False, True, True]])
        loss = masked_diffusion_mse(prediction, target, valid)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(prediction.grad[:, 1].abs().sum().item(), 0)
        self.assertGreater(prediction.grad[:, 0].abs().sum().item(), 0)

    def test_locator_padding_and_empty_supervision(self):
        logits = torch.tensor([[1., 2., -torch.inf]], requires_grad=True)
        loss = soft_locator_loss(logits, torch.tensor([[0., 1., 0.]]),
                                 torch.ones(1), torch.tensor([[True, True, False]]))
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertEqual(logits.grad[0, 2].item(), 0)

    def test_global_context_cannot_modify_other_chunk_payload(self):
        model = AlternatingChunkGlobalEncoder(32, 4).eval()
        chunks = [torch.randn(5, 32), torch.randn(7, 32)]
        payload_a, context_a = model(chunks)
        chunks[1] = torch.randn_like(chunks[1]) * 10
        payload_b, context_b = model(chunks)
        torch.testing.assert_close(payload_a[:5], payload_b[:5])
        self.assertFalse(torch.allclose(context_a[:5], context_b[:5]))

    def test_hard_concrete_probability_matches_sampling(self):
        logits = torch.tensor([-2., 0., 2.])
        gates, probability = hard_concrete(logits.repeat(30000, 1), training=True)
        observed = (gates > 0).float().mean(0)
        torch.testing.assert_close(observed, probability[0], atol=.01, rtol=0)
        deterministic, _ = hard_concrete(logits, training=False)
        again, _ = hard_concrete(logits, training=False)
        torch.testing.assert_close(deterministic, again)


if __name__ == "__main__":
    unittest.main()
