"""Regression contracts for CRPA masks, support, gradients and target precision.

Normal use imports the actual repository module. TSBPP_REVIEW_SOURCE is only for
an explicitly reported function-extraction harness in environments without the
full repository; running that mode is NOT full-model/native/GPU validation.
"""
import importlib.util
import os
from pathlib import Path
import unittest

import torch
import torch.nn.functional as F

if os.environ.get('TSBPP_REVIEW_SOURCE'):
    source = Path(os.environ['TSBPP_REVIEW_SOURCE']).resolve()
    spec = importlib.util.spec_from_file_location('review_loss_functions', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
else:
    from tsbpp import progress_alignment as module


class CRPALossContractReviewTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)

    def call(self, logits, target, valid, weight=None, effect_logits=None,
             effect_target=None, effect_weight=None, effect_valid=None):
        b, s = logits.shape
        if weight is None:
            weight = torch.ones(b, dtype=logits.dtype)
        if effect_logits is None:
            effect_logits = torch.zeros(b, s - 1, dtype=logits.dtype, requires_grad=True)
        if effect_valid is None:
            effect_valid = torch.ones_like(effect_logits, dtype=torch.bool)
        targets = {'locator_target': target, 'locator_weight': weight}
        if effect_target is not None:
            targets.update(effect_target=effect_target, effect_weight=effect_weight)
        losses, den = module.weak_locator_effect_loss(
            logits, effect_logits, targets, locator_valid=valid, effect_valid=effect_valid)
        return losses, den

    def test_mixed_mask_matches_compact_reference_and_zero_invalid_gradient(self):
        x = torch.tensor([[1., 2., float('nan')]], requires_grad=True)
        losses, den = self.call(x, torch.tensor([[.25, .75, 0.]]),
                                torch.tensor([[True, True, False]]))
        ref_x = x.detach()[:, :2].clone().requires_grad_()
        ref = -(torch.tensor([[.25, .75]]) * F.log_softmax(ref_x, -1)).sum()
        torch.testing.assert_close(losses['locator'], ref)
        losses['locator'].backward(); ref.backward()
        torch.testing.assert_close(x.grad[:, :2], ref_x.grad)
        self.assertEqual(x.grad[0, 2].item(), 0.)
        self.assertEqual(den['locator'], 1.)

    def test_no_retained_target_mass_is_unknown_not_zero_target_example(self):
        x = torch.randn(1, 3, requires_grad=True)
        loss, den = self.call(x, torch.tensor([[0., 0., 1.]]),
                              torch.tensor([[True, True, False]]))
        self.assertEqual(den['locator'], 0.)
        self.assertEqual(loss['locator'].item(), 0.)
        loss['locator'].backward()
        self.assertTrue(torch.equal(x.grad, torch.zeros_like(x)))

    def test_unknown_row_does_not_dilute_denominator(self):
        x = torch.randn(2, 3, requires_grad=True)
        y = torch.tensor([[.5, .5, 0.], [0., 0., 1.]])
        valid = torch.tensor([[True, True, False], [True, True, False]])
        loss, den = self.call(x, y, valid, weight=torch.tensor([2., 1000.]))
        ref, _ = self.call(x[:1], y[:1], valid[:1], weight=torch.tensor([2.]))
        torch.testing.assert_close(loss['locator'], ref['locator'])
        self.assertEqual(den['locator'], 2.)
        loss['locator'].backward()
        self.assertTrue(torch.equal(x.grad[1], torch.zeros(3)))

    def test_all_invalid_with_nan_placeholders_stays_zero_and_connected(self):
        x = torch.full((2, 3), float('nan'), requires_grad=True)
        losses, den = self.call(x, torch.full_like(x, float('nan')),
                                torch.zeros_like(x, dtype=torch.bool))
        self.assertEqual(den['locator'], 0.)
        losses['locator'].backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue(torch.equal(x.grad, torch.zeros_like(x)))

    def test_zero_weight_rows_ignore_placeholder_nan(self):
        x = torch.full((2, 3), float('nan'), requires_grad=True)
        losses, den = self.call(x, torch.full_like(x, float('nan')),
                                torch.ones_like(x, dtype=torch.bool), weight=torch.zeros(2))
        self.assertEqual(den['locator'], 0.)
        self.assertEqual(losses['locator'].item(), 0.)

    def test_positive_weight_real_target_nan_is_error(self):
        with self.assertRaisesRegex(ValueError, 'targets must be finite'):
            self.call(torch.zeros(1, 2), torch.tensor([[float('nan'), 0.]]),
                      torch.ones(1, 2, dtype=torch.bool))

    def test_positive_weight_valid_logit_nan_is_error(self):
        with self.assertRaisesRegex(ValueError, 'logits must be finite'):
            self.call(torch.tensor([[float('nan'), 0.]]), torch.tensor([[1., 0.]]),
                      torch.ones(1, 2, dtype=torch.bool))

    def test_valid_soft_loss_matches_old_finite_formula(self):
        x = torch.randn(5, 4, dtype=torch.float64, requires_grad=True)
        y = torch.softmax(torch.randn(5, 4, dtype=torch.float64), -1)
        w = torch.arange(1, 6, dtype=torch.float64)
        losses, den = self.call(x, y, torch.ones_like(x, dtype=torch.bool), weight=w)
        ref = (-(y * F.log_softmax(x, -1)).sum(-1) * w).sum() / w.sum()
        torch.testing.assert_close(losses['locator'], ref, rtol=1e-12, atol=1e-12)
        self.assertEqual(den['locator'], 15.)

    def test_partial_target_is_renormalized_only_on_real_support(self):
        x = torch.tensor([[.4, -.1, 10.]], dtype=torch.float64, requires_grad=True)
        losses, _ = self.call(x, torch.tensor([[.1, .3, .6]], dtype=torch.float64),
                             torch.tensor([[True, True, False]]))
        ref = -(torch.tensor([[.25, .75]], dtype=torch.float64) * F.log_softmax(x[:, :2], -1)).sum()
        torch.testing.assert_close(losses['locator'], ref)

    def test_effect_invalid_entries_are_not_negative_examples(self):
        x = torch.zeros(1, 3, requires_grad=True)
        e = torch.tensor([[.4, float('nan')]], requires_grad=True)
        losses, den = self.call(x, torch.tensor([[1., 0., 0.]]),
            torch.ones_like(x, dtype=torch.bool), effect_logits=e,
            effect_target=torch.tensor([[.8, float('nan')]]),
            effect_weight=torch.tensor([[2., 1.]]), effect_valid=torch.tensor([[True, False]]))
        ref = F.binary_cross_entropy_with_logits(e[0, :1], torch.tensor([.8]))
        torch.testing.assert_close(losses['match'], ref)
        self.assertEqual(den['match'], 2.)
        losses['match'].backward()
        self.assertEqual(e.grad[0, 1].item(), 0.)

    def test_absent_effect_targets_are_not_manufactured(self):
        x = torch.zeros(1, 3, requires_grad=True)
        losses, den = self.call(x, torch.tensor([[1., 0., 0.]]),
                                torch.ones_like(x, dtype=torch.bool))
        self.assertEqual(den['match'], 0.)
        self.assertEqual(losses['match'].item(), 0.)

    def test_target_and_confidence_are_detached_at_consumer(self):
        x = torch.randn(2, 3, requires_grad=True)
        e = torch.randn(2, 2, requires_grad=True)
        y = torch.full((2, 3), 1/3, requires_grad=True)
        w = torch.ones(2, requires_grad=True)
        ey = torch.full((2, 2), .3, requires_grad=True)
        ew = torch.ones(2, 2, requires_grad=True)
        losses, _ = self.call(x, y, torch.ones_like(x, dtype=torch.bool), weight=w,
            effect_logits=e, effect_target=ey, effect_weight=ew)
        (losses['locator'] + losses['match']).backward()
        for value in [y, w, ey, ew]:
            self.assertIsNone(value.grad)
        self.assertGreater(x.grad.norm().item(), 0)
        self.assertGreater(e.grad.norm().item(), 0)

    def test_invalid_weights_rejected(self):
        for invalid in [float('nan'), -1.]:
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    self.call(torch.zeros(1, 2), torch.tensor([[1., 0.]]),
                        torch.ones(1, 2, dtype=torch.bool), weight=torch.tensor([invalid]))

    def targets(self, s=4, transition_support_weight=None):
        p = torch.eye(s)
        return module.weak_progress_targets(p[1:3], p, p,
            reference_progress=p[:2], reference_valid=torch.tensor([True, False]),
            transition_support_weight=transition_support_weight)

    def test_default_effect_weight_is_B_by_J_for_multiple_sizes(self):
        for s in [3, 4, 7]:
            with self.subTest(states=s):
                targets = self.targets(s)
                self.assertEqual(targets['effect_weight'].shape, (2, s-1))
                self.assertTrue(torch.equal(targets['effect_weight'][1], torch.zeros(s-1)))
                self.assertTrue(torch.equal(targets['effect_weight'][0],
                                           targets['effect_weight'][0, :1].expand(s-1)))

    def test_optional_transition_weight_preserves_masks(self):
        base = self.targets(4)
        factors = torch.tensor([0., .4, 1.])
        target = self.targets(4, factors)
        torch.testing.assert_close(target['effect_weight'], base['effect_weight'] * factors)
        self.assertTrue(torch.equal(target['effect_target'], base['effect_target']))

    def test_provider_and_consumer_default_interfaces_connect(self):
        targets = self.targets(4)
        x = torch.randn(2, 4, requires_grad=True)
        e = torch.randn(2, 3, requires_grad=True)
        losses, den = module.weak_locator_effect_loss(x, e, targets,
            locator_valid=torch.ones_like(x, dtype=torch.bool),
            effect_valid=torch.ones_like(e, dtype=torch.bool))
        self.assertGreater(den['match'], 0.)
        (losses['locator'] + losses['match']).backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(e.grad[0].norm().item(), 0.)
        self.assertEqual(e.grad[1].norm().item(), 0.)

    def test_reference_validity_must_be_bool(self):
        with self.assertRaises(ValueError):
            module.weak_progress_targets(torch.eye(3)[:2], torch.eye(3), torch.eye(3),
                reference_progress=torch.eye(3)[:2], reference_valid=torch.ones(2))

    def test_crossing_formula_unchanged(self):
        r = torch.tensor([[.7, .2, .1]])
        t = torch.tensor([[.1, .3, .6]])
        torch.testing.assert_close(module.effect_crossing_target(r, t), torch.tensor([[.63, .54]]))

    def test_projection_is_FP32_under_cpu_bf16_autocast(self):
        current, prompt = torch.randn(3, 9), torch.randn(6, 9)
        support = torch.rand(4, 6)
        ref = module.project_current_to_states(current, prompt, support)
        with torch.autocast('cpu', dtype=torch.bfloat16):
            actual = module.project_current_to_states(current, prompt, support)
        for key in ['chunk_posterior', 'state_posterior', 'confidence']:
            self.assertEqual(actual[key].dtype, torch.float32)
            torch.testing.assert_close(actual[key], ref[key], rtol=0, atol=0)

    def test_bf16_loss_is_finite_and_reduced_in_fp32(self):
        x = torch.randn(2, 3, dtype=torch.bfloat16, requires_grad=True)
        e = torch.randn(2, 2, dtype=torch.bfloat16, requires_grad=True)
        losses, _ = self.call(x, torch.tensor([[1., 0., 0.], [.3, .7, 0.]]),
            torch.tensor([[True, False, False], [True, True, False]]), effect_logits=e,
            effect_target=torch.tensor([[.2, .7], [.1, .9]]), effect_weight=torch.ones(2, 2))
        self.assertEqual(losses['locator'].dtype, torch.float32)
        self.assertEqual(losses['match'].dtype, torch.float32)
        (losses['locator'] + losses['match']).backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue(torch.isfinite(e.grad).all())

    def test_double_gradcheck_masked_loss(self):
        x = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
        y = torch.tensor([[.25, .75, 0.], [0., 0., 1.]], dtype=torch.float64)
        valid = torch.tensor([[True, True, False], [False, True, True]])
        fn = lambda a: self.call(a, y, valid)[0]['locator']
        self.assertTrue(torch.autograd.gradcheck(fn, (x,), eps=1e-6, atol=1e-5))

    def test_weighted_microbatch_gradient_and_update_match(self):
        x = torch.randn(4, 3, dtype=torch.float64, requires_grad=True)
        xm = x.detach().clone().requires_grad_()
        y = torch.tensor([[.5,.5,0.], [0.,0.,1.], [1.,0.,0.], [0.,1.,0.]],dtype=torch.float64)
        valid = torch.tensor([[True,True,False], [True,True,False], [True,True,True], [False,True,True]])
        w = torch.tensor([1., 100., 3., 2.], dtype=torch.float64)
        whole, den = self.call(x, y, valid, weight=w)
        whole['locator'].backward()
        chunks = []
        for sl in [slice(0,2),slice(2,4)]:
            loss, d = self.call(xm[sl],y[sl],valid[sl],weight=w[sl])
            chunks.append(loss['locator'] * d['locator'] / den['locator'])
        sum(chunks).backward()
        torch.testing.assert_close(x.grad, xm.grad, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(x.detach()-.01*x.grad,xm.detach()-.01*xm.grad,
                                   atol=1e-12,rtol=1e-12)


if __name__ == '__main__':
    unittest.main()
