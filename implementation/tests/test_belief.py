"""Causal runtime checks; the numbers here are test fixtures, not calibration."""

import json
import unittest

import torch

from tsbpp.belief import BeliefConfig, BeliefUpdater, fuse_belief, next_transition_weights
from tsbpp.types import EffectEvidence, RuntimeState


def config(**overrides):
    values = dict(
        min_quality=0.7, min_locator_probability=0.7, max_locator_entropy=0.8,
        min_completion_support=0.8, min_candidate_mass=1e-8,
        max_uncertain_steps=4, max_attempt_steps=20,
        max_elapsed_observations=100, retry_budget=2,
    )
    values.update(overrides)
    return BeliefConfig(**values)


class BeliefTests(unittest.TestCase):
    def setUp(self):
        self.updater = BeliefUpdater(config())
        self.updater.initialize("a", "prompt-a", "model-1", [0.98, 0.01, 0.01],
                                observation_index=0, quality=1, history_sufficient=True)

    def update(self, index, locator, effect=None, **kwargs):
        return self.updater.update("a", locator, observation_index=index,
                                   quality=1, history_sufficient=True, effect=effect, **kwargs)

    def complete_first(self):
        first = self.update(1, [0.01, 0.98, 0.01], EffectEvidence(0, 0, 0, 1, 0.99, 1))
        self.assertGreater(first.belief[1], first.belief[0])
        self.assertEqual(first.active_transition, 0)
        self.assertEqual(first.completion_log, [])
        self.assertEqual(first.pending_completion_count, 1)
        return self.update(2, [0.01, 0.98, 0.01], EffectEvidence(0, 0, 0, 2, 0.99, 1))

    def test_soft_belief_and_two_fresh_confirmations_are_separate(self):
        state = self.complete_first()
        self.assertEqual(state.committed_state, 1)
        self.assertEqual(state.active_attempt_id, 1)
        self.assertEqual(len(state.completion_log), 1)
        self.assertEqual(state.attempt_start_observation_index, 2)
        self.assertEqual(state.status, "active")

    def test_duplicate_window_and_old_attempt_cannot_complete_next_transition(self):
        state = self.complete_first()
        duplicate = self.update(2, [0.0, 0.01, 0.99], EffectEvidence(1, 1, 2, 2, 1, 1))
        self.assertEqual(duplicate.to_dict(), state.to_dict())
        for index, effect in ((3, EffectEvidence(1, 1, 2, 2, 1, 1)),
                              (4, EffectEvidence(0, 1, 2, 4, 1, 1))):
            state = self.update(index, [0.01, 0.01, 0.98], effect)
            self.assertEqual(state.active_transition, 1)
            self.assertEqual(state.pending_completion_count, 0)
            self.assertEqual(len(state.completion_log), 1)
        self.assertEqual(state.last_consumed_effect_window_end, 2)

    def test_low_completion_support_keeps_next_transition_weight_on_current_attempt(self):
        state = self.update(1, [0.98, 0.01, 0.01], EffectEvidence(0, 0, 0, 1, 0.01, 1))
        beta = next_transition_weights(state)
        self.assertGreater(float(beta[0]), 0.99)
        self.assertEqual(state.active_transition, 0)

    def test_unknown_keeps_belief_and_has_no_beta_until_budget_stops(self):
        original = self.updater.state("a").belief
        for index in range(1, 5):
            state = self.updater.update("a", [0.1, 0.8, 0.1], observation_index=index,
                                        quality=0.1, history_sufficient=True)
            self.assertEqual(state.belief, original)
            self.assertTrue(torch.equal(next_transition_weights(state), torch.zeros(2)))
        self.assertEqual(state.status, "stopped")
        self.assertEqual(state.reason, "uncertainty_budget_exhausted")

    def test_locator_verifier_disagreement_withholds_commit_but_keeps_actor_guidance(self):
        state = self.update(1, [0.98, 0.01, 0.01], EffectEvidence(0, 0, 0, 1, 0.99, 1))
        self.assertEqual(state.status, "active")
        self.assertEqual(state.reason, "effect_support_without_state_advance")
        self.assertEqual(state.committed_state, 0)
        self.assertEqual(state.pending_completion_count, 0)
        self.assertEqual(state.last_consumed_effect_window_end, 1)
        self.assertGreater(float(next_transition_weights(state).sum()), .99)

    def test_reanchor_uses_two_fresh_qualified_locator_observations(self):
        self.complete_first()
        pending = self.update(3, [0.98, 0.01, 0.01])
        self.assertEqual(pending.status, "active")
        self.assertEqual(pending.reason, "awaiting_reanchor_confirmation")
        self.assertEqual(pending.committed_state, 1)
        self.assertGreater(float(next_transition_weights(pending)[0]), .98)
        recovered = self.update(4, [0.98, 0.01, 0.01])
        self.assertEqual(recovered.status, "active")
        self.assertEqual(recovered.committed_state, 0)
        self.assertEqual(recovered.active_attempt_id, 2)
        self.assertEqual(recovered.retry_budget_remaining, 1)
        self.assertEqual(len(recovered.completion_log), 1)

    def test_completed_disables_actor_beta(self):
        self.complete_first()
        first = self.update(3, [0.01, 0.01, 0.98], EffectEvidence(1, 1, 2, 3, 0.99, 1))
        self.assertEqual(first.status, "active")
        complete = self.update(4, [0.01, 0.01, 0.98], EffectEvidence(1, 1, 2, 4, 0.99, 1))
        self.assertEqual(complete.status, "completed")
        self.assertIsNone(complete.active_transition)
        self.assertTrue(torch.equal(next_transition_weights(complete), torch.zeros(2)))

    def test_low_confidence_initial_locator_keeps_soft_guidance_without_commit(self):
        state = self.updater.initialize("soft", "p", "v", [0.5, 0.5, 0.0],
                                        observation_index=0, quality=1,
                                        history_sufficient=True)
        self.assertEqual(state.status, "active")
        self.assertEqual(state.reason, "initial_progress_uncommitted")
        self.assertIsNone(state.committed_state)
        self.assertIsNone(state.active_transition)
        beta = next_transition_weights(state)
        torch.testing.assert_close(beta, torch.tensor([0.5, 0.5]), atol=2e-6, rtol=0)

    def test_middle_initialization_and_unknown_process_history(self):
        middle = self.updater.initialize("middle", "p", "v", [0.01, 0.98, 0.01],
                                         observation_index=10, quality=1, history_sufficient=True)
        self.assertEqual(middle.active_transition, 1)
        unknown = self.updater.initialize("unknown", "p", "v", [0.01, 0.01, 0.98],
                                          observation_index=10, quality=1, history_sufficient=False)
        self.assertEqual(unknown.status, "uncertain")
        self.assertIsNone(unknown.committed_state)

    def test_environment_isolation_selective_reset_and_json_roundtrip(self):
        b = self.updater.initialize("b", "prompt-b", "v", [0.98, 0.01, 0.01],
                                    observation_index=0, quality=1, history_sufficient=True)
        a = self.complete_first()
        self.assertEqual(self.updater.state("b").to_dict(), b.to_dict())
        snapshot = self.updater.state("a")
        snapshot.belief[0] = 999
        self.assertNotEqual(self.updater.state("a").belief[0], 999)
        restored = RuntimeState.from_dict(json.loads(json.dumps(a.to_dict())))
        self.assertEqual(restored, a)
        self.updater.reset(["a"])
        self.assertEqual(self.updater.state("b"), b)
        with self.assertRaises(KeyError):
            self.updater.state("a")

    def test_future_window_rejected(self):
        with self.assertRaises(ValueError):
            self.update(1, [0.01, 0.98, 0.01], EffectEvidence(0, 0, 0, 2, 0.99, 1))

    def test_elapsed_and_attempt_budgets_stop_noncompletion(self):
        for fixture, index, expected in ((config(max_elapsed_observations=2), 2, "elapsed_budget_exhausted"),
                                         (config(max_attempt_steps=1), 2, "attempt_budget_exhausted")):
            updater = BeliefUpdater(fixture)
            updater.initialize("a", "p", "v", [0.98, 0.01, 0.01],
                               observation_index=0, quality=1, history_sufficient=True)
            updater.update("a", [0.98, 0.01, 0.01], observation_index=1,
                           quality=1, history_sufficient=True)
            state = updater.update("a", [0.98, 0.01, 0.01], observation_index=index,
                                   quality=1, history_sufficient=True)
            self.assertEqual(state.status, "stopped")
            self.assertEqual(state.reason, expected)

    def test_all_invalid_states_are_unknown_and_never_nan(self):
        state = self.updater.initialize("bad", "p", "v", [0.98, 0.01, 0.01],
                                        observation_index=0, quality=1, history_sufficient=True,
                                        valid_states=[False, False, False])
        self.assertEqual(state.status, "uncertain")
        self.assertEqual(state.belief, [0, 0, 0])
        self.assertTrue(torch.isfinite(next_transition_weights(state)).all())

    def test_fusion_has_expected_value_gradient_and_zero_mass_behavior(self):
        prior = torch.tensor([1., 0., 0.])
        locator = torch.tensor([0.25, 0.75, 0.], requires_grad=True)
        support = torch.tensor([0.8, 0.9], requires_grad=True)
        result, mass = fuse_belief(prior, locator, support, torch.tensor([True, False]))
        self.assertAlmostEqual(float(mass.detach()), 0.65, places=6)
        self.assertTrue(torch.allclose(result, torch.tensor([0.05 / 0.65, 0.6 / 0.65, 0.])))
        result[1].backward()
        self.assertGreater(abs(float(support.grad[0])), 0)
        self.assertEqual(float(support.grad[1]), 0)
        self.assertTrue(torch.isfinite(locator.grad).all())
        empty, mass = fuse_belief(torch.zeros(3), locator.detach(), support.detach(), torch.tensor([False, False]))
        self.assertEqual(float(mass), 0)
        self.assertTrue(torch.equal(empty, torch.zeros(3)))


if __name__ == "__main__":
    unittest.main()
