"""Actual CUDA autocast regression for the unchanged interval objective."""
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from tsbpp.progress_alignment import progress_boundary_loss


@unittest.skipUnless(torch.cuda.is_available(), "Requires actual CUDA execution")
class BoundaryCudaPrecisionTests(unittest.TestCase):
    def compare(self, values, masks, targets, weights, *, dtype=torch.bfloat16):
        logits = torch.tensor(values, device="cuda", dtype=dtype, requires_grad=True)
        mask = torch.tensor(masks, device="cuda", dtype=torch.bool)
        target = torch.tensor(targets, device="cuda", requires_grad=True)
        weight = torch.tensor(weights, device="cuda", requires_grad=True)
        reference_logits = logits.detach().float().requires_grad_()
        # Independent FP32 evaluation of the original formula on identical
        # input values (including any quantization at the function boundary).
        probabilities = []
        support = []
        for interval in mask[:-1]:
            selected = reference_logits[interval]
            support.append(bool(selected.numel()))
            probabilities.append((1 - F.logsigmoid(-selected).sum().exp()).clamp(
                1e-6, 1 - 1e-6) if selected.numel() else reference_logits.new_zeros(()))
        reference_weight = weight.detach().float().clamp(max=1) * torch.tensor(
            support, device="cuda", dtype=torch.float32)
        denominator = reference_weight.sum()
        if bool(denominator > 0):
            reference = (F.binary_cross_entropy(torch.stack(probabilities),
                target.detach().float().clamp(0, 1), reduction="none")
                * reference_weight).sum() / denominator.clamp_min(1e-6)
        else:
            reference = reference_logits[:0].sum()
        actual_logsigmoid, actual_bce = F.logsigmoid, F.binary_cross_entropy
        observed = {"aggregation": 0, "bce": 0}

        def inspect_aggregation(value):
            self.assertFalse(torch.is_autocast_enabled("cuda"))
            self.assertEqual(value.dtype, torch.float32)
            observed["aggregation"] += 1
            return actual_logsigmoid(value)

        def inspect_bce(prediction, truth, **kwargs):
            self.assertFalse(torch.is_autocast_enabled("cuda"))
            self.assertEqual(prediction.dtype, torch.float32)
            self.assertEqual(truth.dtype, torch.float32)
            observed["bce"] += 1
            return actual_bce(prediction, truth, **kwargs)

        with patch("tsbpp.progress_alignment.F.logsigmoid", inspect_aggregation), patch(
                "tsbpp.progress_alignment.F.binary_cross_entropy", inspect_bce):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, mass = progress_boundary_loss(logits, mask, target, target_weight=weight)
                self.assertTrue(torch.is_autocast_enabled("cuda"))
        self.assertEqual(loss.dtype, torch.float32)
        self.assertEqual(mass, float(denominator))
        self.assertEqual(observed["aggregation"], sum(support))
        self.assertEqual(observed["bce"], int(mass > 0))
        loss.backward()
        reference.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(logits.grad).all())
        torch.testing.assert_close(loss, reference, rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(logits.grad, reference_logits.grad.to(dtype),
                                   rtol=1e-6, atol=1e-7)
        self.assertIsNone(target.grad)
        self.assertIsNone(weight.grad)
        return logits.grad, mass

    def test_mixed_intervals_soft_targets_and_weight_clamp(self):
        for dtype in (torch.bfloat16, torch.float32):
            with self.subTest(dtype=dtype):
                grad, mass = self.compare([-.7, .2, .9, -.3],
                    [[1, 1, 0, 0], [0, 0, 0, 0], [0, 0, 1, 1], [0, 0, 0, 0]],
                    [.25, .8, .6], [.3, 1.5, .7], dtype=dtype)
                self.assertAlmostEqual(mass, 1.)
                self.assertGreater(float(grad.abs().sum()), 0.)

    def test_empty_intervals_do_not_create_support(self):
        grad, mass = self.compare([.2, -.5], [[0, 0], [0, 0], [0, 0]],
                                  [.3, .7], [1., 1.])
        self.assertEqual(mass, 0.)
        self.assertEqual(float(grad.abs().sum()), 0.)

    def test_zero_weights_do_not_create_support(self):
        grad, mass = self.compare([.2, -.5], [[1, 0], [0, 1], [0, 0]],
                                  [.3, .7], [0., 0.])
        self.assertEqual(mass, 0.)
        self.assertEqual(float(grad.abs().sum()), 0.)

    def test_extreme_logits_preserve_clamp_zero_gradients(self):
        grad, mass = self.compare([-100., 100., -.4],
            [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]],
            [.9, .1, .4], [1., 1., .5])
        self.assertEqual(mass, 2.5)
        self.assertEqual(float(grad[0]), 0.)
        self.assertEqual(float(grad[1]), 0.)
        self.assertGreater(float(grad[2].abs()), 0.)


if __name__ == "__main__":
    unittest.main()
