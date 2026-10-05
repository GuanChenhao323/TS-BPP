"""Regression checks for unknown evidence and supervision gradient boundaries."""

import unittest

import torch
import torch.nn.functional as F

from tsbpp.evidence import PromptEffectVerifier, PromptStateLocator
from tsbpp.losses import masked_diffusion_mse, soft_locator_loss, weighted_bce


class LossContractTests(unittest.TestCase):
    def test_actual_all_invalid_locator_output_has_finite_zero_loss(self):
        locator = PromptStateLocator(dim=8, hidden=4)
        state = torch.zeros(1, 8, requires_grad=True)
        prototypes = torch.full((1, 2, 8), float("nan"), requires_grad=True)
        valid = torch.zeros(1, 2, dtype=torch.bool)
        output = locator(state, prototypes, valid)
        self.assertTrue(torch.isneginf(output["logits"]).all())
        loss = soft_locator_loss(output["logits"], torch.zeros(1, 2), torch.zeros(1), valid)
        self.assertEqual(float(loss.detach()), 0)
        loss.backward()
        self.assertTrue(torch.equal(state.grad, torch.zeros_like(state)))
        self.assertTrue(torch.equal(prototypes.grad, torch.zeros_like(prototypes)))

    def test_empty_losses_ignore_nonfinite_and_overflowing_payloads(self):
        for dtype in (torch.float32, torch.bfloat16):
            maximum = torch.finfo(dtype).max
            logits = torch.tensor([float("nan"), -float("inf"), float("inf"), maximum, maximum],
                                  dtype=dtype, requires_grad=True)
            loss = weighted_bce(logits, torch.zeros_like(logits), torch.zeros_like(logits))
            self.assertEqual(float(loss.detach()), 0)
            loss.backward()
            self.assertTrue(torch.equal(logits.grad, torch.zeros_like(logits)))
            prediction = logits.detach().view(1, 1, -1).requires_grad_()
            loss = masked_diffusion_mse(prediction, torch.zeros_like(prediction), torch.zeros(1, 1, dtype=torch.bool))
            self.assertEqual(float(loss.detach()), 0)
            loss.backward()
            self.assertTrue(torch.equal(prediction.grad, torch.zeros_like(prediction)))

    def test_invalid_verifier_tokens_are_zero_and_do_not_poison_valid_rows(self):
        torch.manual_seed(3)
        verifier = PromptEffectVerifier(dim=8, heads=2, hidden=4)
        interactions = torch.randn(1, 2, 2, 8)
        interactions[:, 1] = float("inf")
        interactions.requires_grad_()
        output = verifier(interactions, torch.randn(1, 4, 8),
                          torch.tensor([[True, False]]), torch.ones(1, 4, dtype=torch.bool))
        self.assertTrue(torch.isfinite(output["logits"]).all())
        self.assertEqual(float(output["logits"][0, 1].detach()), 0)
        output["logits"].sum().backward()
        self.assertGreater(float(interactions.grad[:, 0].abs().sum()), 0)
        self.assertTrue(torch.equal(interactions.grad[:, 1], torch.zeros_like(interactions.grad[:, 1])))

    def test_bce_labels_and_weights_detach_without_changing_model_gradient(self):
        logits = torch.tensor([2., -1.], requires_grad=True)
        targets = torch.tensor([1., 0.], requires_grad=True)
        weights = torch.tensor([1., 3.], requires_grad=True)
        expected = (F.binary_cross_entropy_with_logits(logits, targets.detach(), reduction="none")
                    * weights.detach()).sum() / weights.detach().sum()
        expected_gradient, = torch.autograd.grad(expected, logits)
        actual = weighted_bce(logits, targets, weights)
        torch.testing.assert_close(actual, expected)
        actual.backward()
        torch.testing.assert_close(logits.grad, expected_gradient)
        self.assertIsNone(targets.grad)
        self.assertIsNone(weights.grad)

    def test_locator_labels_and_weights_detach_with_masked_infinite_logits(self):
        logits = torch.tensor([[2., -1., -float("inf")], [0., 1., -float("inf")]], requires_grad=True)
        targets = torch.tensor([[0.8, 0.2, 0.], [0., 1., 0.]], requires_grad=True)
        weights = torch.tensor([1., 2.], requires_grad=True)
        valid = torch.tensor([[True, True, False], [True, True, False]])
        loss = soft_locator_loss(logits, targets, weights, valid)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertTrue(torch.equal(logits.grad[:, 2], torch.zeros(2)))
        self.assertIsNone(targets.grad)
        self.assertIsNone(weights.grad)

    def test_diffusion_target_is_label_and_invalid_steps_have_no_gradient(self):
        prediction = torch.tensor([[[1., 2.], [float("nan"), float("inf")]]], requires_grad=True)
        target = torch.zeros_like(prediction, requires_grad=True)
        loss = masked_diffusion_mse(prediction, target, torch.tensor([[True, False]]))
        self.assertEqual(float(loss.detach()), 2.5)
        loss.backward()
        torch.testing.assert_close(prediction.grad, torch.tensor([[[1., 2.], [0., 0.]]]))
        self.assertIsNone(target.grad)

    def test_locator_rejects_corrupt_confidence_and_nonboolean_mask(self):
        logits, targets = torch.zeros(1, 2), torch.tensor([[1., 0.]])
        for weight in (-1., float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                soft_locator_loss(logits, targets, torch.tensor([weight]), torch.ones(1, 2, dtype=torch.bool))
        with self.assertRaises(TypeError):
            soft_locator_loss(logits, targets, torch.ones(1), torch.ones(1, 2))


if __name__ == "__main__":
    unittest.main()
