"""Pure CPU tests for learned cross-realization progress alignment."""
import itertools
import math
import unittest

import torch

from tsbpp.progress_alignment import (
    ProgressStateEncoder, SoftMonotoneAligner, alignment_weighted_infonce,
    cycle_consistency_loss, effect_crossing_target, pair_progress_loss,
    project_current_to_states, shared_transition_score,
    progress_boundary_loss, requirement_consistency_loss,
    weak_progress_targets, weak_locator_effect_loss,
)


def brute_paths(scores, drop):
    n, m = scores.shape
    rows = []

    def visit(i, j, value, matches, left_drop, right_drop):
        if i == n and j == m:
            rows.append((value, matches, left_drop, right_drop))
            return
        if i < n:
            visit(i + 1, j, value + drop, matches,
                  left_drop + (i,), right_drop)
        if j < m:
            visit(i, j + 1, value + drop, matches,
                  left_drop, right_drop + (j,))
        if i < n and j < m:
            visit(i + 1, j + 1, value + float(scores[i, j]),
                  matches + ((i, j),), left_drop, right_drop)

    visit(0, 0, 0., (), (), ())
    weights = torch.tensor([math.exp(row[0]) for row in rows], dtype=torch.float64)
    z = weights.sum()
    match = torch.zeros(n, m, dtype=torch.float64)
    left = torch.zeros(n, dtype=torch.float64)
    right = torch.zeros(m, dtype=torch.float64)
    for weight, row in zip(weights, rows):
        for i, j in row[1]:
            match[i, j] += weight
        for i in row[2]:
            left[i] += weight
        for j in row[3]:
            right[j] += weight
    return math.log(float(z)), match / z, left / z, right / z


class ProgressAlignmentTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(43)
        torch.set_num_threads(2)

    def test_pair_hmm_matches_bruteforce_partition_and_edge_posteriors(self):
        left = torch.tensor([[1., 0.], [.3, .7]], dtype=torch.float64)
        right = torch.tensor([[.9, .1], [.1, .9], [.5, .5]], dtype=torch.float64)
        aligner = SoftMonotoneAligner(temperature=.7, drop_score=-.35)
        result = aligner(left, right)
        expected = brute_paths(result.pair_scores.detach(), -.35)
        self.assertAlmostEqual(float(result.log_partition), expected[0], places=10)
        torch.testing.assert_close(result.match_posterior, expected[1], rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(result.left_drop_posterior, expected[2], rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(result.right_drop_posterior, expected[3], rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(result.left_match_mass + result.left_drop_posterior,
                                   torch.ones(2, dtype=torch.float64), rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(result.right_match_mass + result.right_drop_posterior,
                                   torch.ones(3, dtype=torch.float64), rtol=1e-10, atol=1e-10)

    def test_alignment_is_differentiable(self):
        left = torch.randn(4, 8, requires_grad=True)
        right = torch.randn(5, 8, requires_grad=True)
        align = SoftMonotoneAligner(.2, -.7)(left, right)
        loss, parts = pair_progress_loss(left, right, align, min_match_mass=.3)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(left.grad.abs().sum().item(), 0)
        self.assertGreater(right.grad.abs().sum().item(), 0)
        self.assertTrue(all(torch.isfinite(value) for value in parts.values()))

    def test_constant_embedding_does_not_get_zero_contrastive_loss(self):
        constant_a = torch.ones(4, 8)
        constant_b = torch.ones(5, 8)
        align = SoftMonotoneAligner(.2, -.6)(constant_a, constant_b)
        loss = alignment_weighted_infonce(constant_a, constant_b, align, temperature=.1)
        self.assertGreater(float(loss), 1.0)

    def test_ordered_identity_has_stronger_transition_support_than_reversed_content(self):
        base = torch.eye(4)
        aligner = SoftMonotoneAligner(.08, -1.)
        ordered = aligner(base, base)
        reversed_result = aligner(base, base.flip(0))
        self.assertGreater(float(shared_transition_score(ordered).mean()),
                           float(shared_transition_score(reversed_result).mean()))

    def test_cycle_loss_accepts_compatible_dimensions_and_backpropagates(self):
        a = torch.randn(3, 6, requires_grad=True)
        b = torch.randn(4, 6, requires_grad=True)
        c = torch.randn(5, 6, requires_grad=True)
        aligner = SoftMonotoneAligner(.3, -.5)
        ab, bc, ac = aligner(a, b), aligner(b, c), aligner(a, c)
        loss = cycle_consistency_loss(ab, bc, ac)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(sum(float(x.grad.abs().sum()) for x in (a, b, c)), 0)

    def test_progress_encoder_has_no_external_time_or_index_interface(self):
        encoder = ProgressStateEncoder(dim=16, progress_dim=7, heads=4)
        chunks = [torch.randn(5, 16, requires_grad=True), torch.randn(3, 16, requires_grad=True)]
        progress = encoder.encode_chunks(chunks)
        self.assertEqual(progress.shape, (2, 7))
        torch.testing.assert_close(progress.norm(dim=-1), torch.ones(2), rtol=1e-5, atol=1e-5)
        current = encoder.encode_current(torch.randn(4, 6, 16))
        self.assertEqual(current.shape, (4, 7))
        progress.sum().backward()
        self.assertTrue(all(chunk.grad is not None for chunk in chunks))



    def test_content_anchor_gives_nonzero_gradient_at_collapsed_progress(self):
        encoder = ProgressStateEncoder(dim=12, progress_dim=5, heads=4, hidden_dim=16)
        chunks = [torch.randn(4, 12), torch.randn(5, 12), torch.randn(3, 12)]
        targets = encoder.content_targets(chunks)
        collapsed = torch.nn.Parameter(torch.ones(3, 5))
        loss = encoder.content_anchor_loss(collapsed, targets)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(collapsed.grad.abs().sum()), 0.)

    def test_requirement_consistency_uses_detached_alignment_affinity(self):
        a = torch.eye(3, 5, requires_grad=True)
        b = torch.eye(3, 5, requires_grad=True)
        align = SoftMonotoneAligner(.05, -1.)(a, b)
        support = torch.eye(3)
        ta = a[:2, None, :].expand(-1, 2, -1)
        tb = b[:2, None, :].expand(-1, 2, -1)
        loss, mass = requirement_consistency_loss(
            a, b, ta, tb, support, support, support[:2], support[:2], align)
        loss.backward()
        self.assertGreater(mass["state_mass"], 0)
        self.assertGreater(mass["transition_mass"], 0)
        self.assertIsNotNone(a.grad)
        self.assertIsNotNone(b.grad)

    def test_progress_boundary_loss_supervises_interval_not_exact_frame(self):
        logits = torch.tensor([-4., 2., -4., -4., -3., 1.], requires_grad=True)
        masks = torch.tensor([
            [True, True, True, False, False, False],
            [False, False, False, True, True, True],
            [False, False, False, False, False, False],
        ])
        target = torch.tensor([1., 0.])
        loss, denom = progress_boundary_loss(logits, masks, target)
        self.assertEqual(denom, 2.)
        loss.backward()
        self.assertGreater(logits.grad[:3].abs().sum().item(), 0)
        self.assertGreater(logits.grad[3:].abs().sum().item(), 0)

    def test_weak_targets_are_detached_and_losses_use_no_stage_id(self):
        prompt = torch.eye(3, requires_grad=True)
        current = torch.stack((prompt[0].detach(), prompt[2].detach())).requires_grad_()
        reference = torch.stack((prompt[0].detach(), prompt[0].detach())).requires_grad_()
        support = torch.eye(3)
        targets = weak_progress_targets(
            current, prompt, support, temperature=.02,
            reference_progress=reference, reference_valid=torch.tensor([True, True]))
        self.assertFalse(targets["locator_target"].requires_grad)
        self.assertFalse(targets["effect_target"].requires_grad)
        locator_logits = torch.randn(2, 3, requires_grad=True)
        effect_logits = torch.randn(2, 2, requires_grad=True)
        losses, denom = weak_locator_effect_loss(
            locator_logits, effect_logits, targets,
            locator_valid=torch.ones(2, 3, dtype=torch.bool),
            effect_valid=torch.ones(2, 2, dtype=torch.bool))
        total = losses["locator"] + losses["match"]
        total.backward()
        self.assertGreater(locator_logits.grad.abs().sum().item(), 0)
        self.assertGreater(effect_logits.grad.abs().sum().item(), 0)
        self.assertGreater(denom["locator"], 0)
        self.assertGreater(denom["match"], 0)

    def test_current_projection_and_effect_crossing(self):
        prompt = torch.eye(3)
        current = torch.stack((prompt[0], prompt[2]))
        support = torch.eye(3)
        result = project_current_to_states(current, prompt, support, temperature=.02)
        self.assertEqual(result["state_posterior"].argmax(-1).tolist(), [0, 2])
        self.assertTrue(result["valid"].all())
        crossing = effect_crossing_target(result["state_posterior"][0:1],
                                          result["state_posterior"][1:2])
        self.assertEqual(crossing.shape, (1, 2))
        self.assertTrue((crossing > .9).all())
        same = effect_crossing_target(result["state_posterior"][0:1],
                                      result["state_posterior"][0:1])
        self.assertTrue((same < .1).all())


if __name__ == "__main__":
    unittest.main()
