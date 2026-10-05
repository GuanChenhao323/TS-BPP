"""CPU contracts only: fixture scores are not calibration or physical success."""

from dataclasses import replace
import unittest

import torch

from tsbpp.belief import BeliefConfig, BeliefUpdater
from tsbpp.structured_runtime import (
    ActionBlockedError, RuntimeStep, StructuredRuntime,
)
from tsbpp.types import EffectEvidence


def config(**changes):
    values = dict(min_quality=.7, min_locator_probability=.7,
                  max_locator_entropy=.8, min_completion_support=.8,
                  min_candidate_mass=1e-8, max_uncertain_steps=4,
                  max_attempt_steps=20, max_elapsed_observations=100,
                  retry_budget=2)
    values.update(changes)
    return BeliefConfig(**values)


def runtime(*, training=False, frames=8, **kwargs):
    result = StructuredRuntime(config(), training=training, **kwargs)
    bind(result, "a")
    for i in range(frames):
        append(result, "a", i)
    return result


def bind(result, name):
    result.bind_prompt(name, f"prompt-{name}", "model-1",
                       state_valid=torch.ones(3, dtype=torch.bool),
                       transition_valid=torch.ones(2, dtype=torch.bool))


def append(result, name, i, *, time=None, tokens=None, valid=None):
    result.append_observation(name, observation_index=i,
                              observation_time=i * .05 if time is None else time,
                              tokens=torch.full((2, 4), float(i)) if tokens is None else tokens,
                              valid=torch.ones(2, dtype=torch.bool) if valid is None else valid)


def point(i, p=(.98, .01, .01), *, support=.01, training=False, **kwargs):
    p = torch.tensor(p, dtype=torch.float32, requires_grad=training)
    logits = torch.logit(torch.full((2,), support)).requires_grad_(training)
    return RuntimeStep(i, p, logits, torch.ones(2, dtype=torch.bool),
                       quality=1., history_sufficient=True, **kwargs)


def four_predictions(result, *, training=False, collected=None):
    for i, p in enumerate(((.98, .01, .01), (.01, .98, .01),
                           (.01, .98, .01), (.01, .01, .98))):
        item = point(i, p, support=.99, training=training,
                     **result.new_effect_window("a", i))
        if collected is not None:
            collected.append(item)
        yield item


class StructuredRuntimeTests(unittest.TestCase):
    def test_unroll_four_matches_single_steps_and_detached_inference(self):
        trained, inferred, stepped = runtime(training=True), runtime(), runtime(training=True)
        train_results = trained.unroll("a", four_predictions(trained, training=True))
        infer_results = inferred.unroll("a", four_predictions(inferred))
        step_results = [stepped.step("a", item) for item in four_predictions(stepped, training=True)]
        self.assertEqual(len(train_results), 4)
        for a, b, c in zip(train_results, infer_results, step_results):
            self.assertEqual(a.state.to_dict(), b.state.to_dict())
            self.assertEqual(a.state.to_dict(), c.state.to_dict())
            torch.testing.assert_close(a.belief.detach(), b.belief)
            torch.testing.assert_close(a.belief, c.belief)
            self.assertFalse(a.actor_beta.requires_grad)
            self.assertFalse(b.belief.requires_grad)
        # First soft advance does NOT prematurely start the next attempt.
        self.assertEqual(train_results[1].state.active_transition, 0)
        self.assertEqual(train_results[1].state.pending_completion_count, 1)
        self.assertEqual(train_results[2].state.active_transition, 1)
        self.assertEqual(train_results[3].state.pending_completion_count, 1)
        self.assertEqual(len(train_results[3].state.completion_log), 1)
        self.assertEqual(train_results[3].effect_eligible.tolist(), [False, True])

    def test_live_prior_gradients_cross_all_four_points_and_actor_boundary(self):
        result = runtime(training=True)
        inputs = []
        outputs = result.unroll("a", four_predictions(result, training=True, collected=inputs))
        outputs[-1].belief[-1].backward()
        for item in inputs:
            self.assertIsNotNone(item.locator_probabilities.grad)
            self.assertTrue(torch.isfinite(item.locator_probabilities.grad).all())
            self.assertGreater(float(item.locator_probabilities.grad.abs().sum()), 0)
        self.assertIsNone(inputs[0].effect_logits.grad)  # initialization never verifies a past attempt
        for i in (1, 2, 3):
            self.assertGreater(float(inputs[i].effect_logits.grad.abs().sum()), 0)
        self.assertFalse(outputs[-1].actor_beta.requires_grad)
        self.assertTrue(outputs[-1].beta.requires_grad)
        unblocked = runtime(training=True, stop_gradient_beta=False)
        decision = unblocked.step("a", point(0, training=True))
        self.assertTrue(decision.actor_beta.requires_grad)

    def test_values_and_commit_log_match_existing_registry(self):
        result = runtime(training=True)
        native = BeliefUpdater(config())
        for i, item in enumerate(four_predictions(result, training=True)):
            if i == 0:
                expected = native.initialize("a", "prompt-a", "model-1", item.locator_probabilities,
                                             observation_index=0, quality=1, history_sufficient=True)
            else:
                old = native.state("a")
                effect = EffectEvidence(old.active_attempt_id, old.active_transition,
                                        item.effect_window_start, item.effect_window_end,
                                        float(item.effect_logits[old.active_transition].detach().sigmoid()), 1)
                expected = native.update("a", item.locator_probabilities, observation_index=i,
                                         quality=1, history_sufficient=True, effect=effect)
            actual = result.step("a", item)
            self.assertEqual(actual.state.to_dict(), expected.to_dict())
            torch.testing.assert_close(actual.belief.detach(), torch.tensor(expected.belief))

    def test_duplicate_inference_and_window_are_rejected_without_mutation(self):
        result = runtime()
        initial = result.step("a", point(0))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            result.step("a", point(0))
        self.assertEqual(result.state("a"), initial.state)
        step1 = point(1, effect_window_start=0)
        first = result.step("a", step1)
        before = result.state("a")
        with self.assertRaisesRegex(ValueError, "Duplicate/stale"):
            result.step("a", replace(step1, observation_index=2, effect_window_end=1))
        self.assertEqual(result.state("a"), before)
        self.assertTrue(first.evidence_consumed)
        self.assertEqual(result.new_effect_window("a", 2)["effect_window_start"], 1)

    def test_conflicting_evidence_consumed_once_without_vetoing_actor(self):
        result = runtime(training=True)
        initial = result.step("a", point(0, training=True))
        conflict = result.step("a", point(1, support=.99, effect_window_start=0, training=True))
        self.assertEqual(conflict.state.reason, "effect_support_without_state_advance")
        self.assertTrue(conflict.evidence_consumed)
        self.assertTrue(conflict.action_allowed)
        self.assertGreater(float(conflict.beta.sum()), .99)
        self.assertFalse(torch.equal(conflict.belief.detach(), initial.belief.detach()))
        with self.assertRaisesRegex(ValueError, "Duplicate/stale"):
            result.step("a", point(2, effect_window_start=0, effect_window_end=1))
        resumed = result.step("a", point(2, **result.new_effect_window("a", 2)))
        self.assertTrue(resumed.action_allowed)

    def test_low_quality_submitted_window_cannot_be_recycled_or_block_actor(self):
        result = runtime()
        result.step("a", point(0))
        rejected = result.step("a", point(1, effect_window_start=0, effect_quality=.1))
        self.assertEqual(rejected.state.reason, "effect_evidence_not_qualified")
        self.assertTrue(rejected.evidence_consumed)
        self.assertTrue(rejected.action_allowed)
        with self.assertRaisesRegex(ValueError, "Duplicate/stale"):
            result.step("a", point(2, effect_window_start=0, effect_window_end=1))
        self.assertEqual(result.new_effect_window("a", 2)["effect_window_start"], 1)

    def test_stale_attempt_and_pre_attempt_window_rejected(self):
        result = runtime()
        result.unroll("a", list_for_first_three(result))
        self.assertEqual(result.state("a").active_attempt_id, 1)
        before = result.state("a")
        with self.assertRaisesRegex(ValueError, "Stale effect attempt"):
            result.step("a", point(3, effect_window_start=2, effect_attempt_id=0))
        with self.assertRaisesRegex(ValueError, "within the current attempt"):
            result.step("a", point(3, effect_window_start=0))
        self.assertEqual(result.state("a"), before)

    def test_failure_relocalization_softly_reanchors_then_commits_after_two_checks(self):
        result = runtime(training=True)
        p0 = point(0, (.01, .98, .01), training=True)
        result.step("a", p0)
        p1 = point(1, training=True)
        first = result.step("a", p1)
        self.assertTrue(first.action_allowed)
        self.assertEqual(first.state.reason, "awaiting_reanchor_confirmation")
        self.assertEqual(first.state.committed_state, 1)
        self.assertGreater(float(first.beta[0].detach()), .98)
        p2 = point(2, training=True)
        restored = result.step("a", p2)
        self.assertTrue(restored.action_allowed)
        self.assertEqual(restored.state.committed_state, 0)
        self.assertEqual(restored.state.active_attempt_id, 1)
        self.assertEqual(restored.state.retry_budget_remaining, 1)
        self.assertEqual(restored.state.completion_log, [])
        self.assertFalse(restored.evidence_consumed)
        torch.testing.assert_close(restored.belief, p2.locator_probabilities)
        restored.belief[0].backward()
        self.assertIsNotNone(p2.locator_probabilities.grad)
        self.assertIsNone(p0.locator_probabilities.grad)

    def test_unknown_then_stopped_never_calls_actor_and_can_reinitialize(self):
        result = runtime()
        calls = []
        decision = result.step("a", replace(point(0), history_sufficient=False))
        self.assertIsNone(decision.state.committed_state)
        for i in range(1, 5):
            decision = result.step("a", replace(point(i), quality=.1))
            with self.assertRaises(ActionBlockedError):
                decision.call_actor(lambda: calls.append(i))
        self.assertEqual(calls, [])
        self.assertEqual(decision.state.status, "stopped")
        self.assertEqual(decision.beta.tolist(), [0, 0])
        result.reset(["a"])
        bind(result, "a")
        append(result, "a", 0)
        active = result.step("a", point(0))
        self.assertEqual(active.call_actor(lambda x: x + 1, 3), 4)

    def test_low_confidence_initial_progress_can_still_call_actor_with_soft_beta(self):
        result = runtime()
        soft = result.step("a", point(0, (.5, .5, 0.)))
        self.assertEqual(soft.state.status, "active")
        self.assertEqual(soft.state.reason, "initial_progress_uncommitted")
        self.assertIsNone(soft.state.committed_state)
        self.assertTrue(soft.action_allowed)
        torch.testing.assert_close(soft.beta, torch.tensor([.5, .5]), atol=2e-6, rtol=0)

    def test_completed_and_invalid_transition_block_actor(self):
        result = runtime()
        done = result.step("a", point(0, (.01, .01, .98)))
        self.assertEqual(done.state.status, "completed")
        self.assertFalse(done.action_allowed)
        with self.assertRaises(ActionBlockedError):
            done.call_actor(lambda: self.fail("Actor ran"))
        result.bind_prompt("bad", "p", "v", state_valid=torch.ones(3, dtype=torch.bool),
                           transition_valid=torch.tensor([False, True]))
        append(result, "bad", 0)
        bad = result.step("bad", point(0))
        self.assertFalse(bad.action_allowed)
        self.assertEqual(bad.beta.tolist(), [0, 0])

    def test_environment_prompt_and_reset_isolation(self):
        result = runtime()
        bind(result, "b")
        append(result, "b", 0)
        other = result.step("b", point(0, (.01, .98, .01)))
        result.unroll("a", four_predictions(result))
        self.assertEqual(result.state("b"), other.state)
        with self.assertRaisesRegex(ValueError, "reset"):
            result.bind_prompt("a", "new-prompt", "v", state_valid=torch.ones(3, dtype=torch.bool),
                               transition_valid=torch.ones(2, dtype=torch.bool))
        result.reset(["a"])
        with self.assertRaises(KeyError):
            result.state("a")
        self.assertEqual(result.state("b"), other.state)
        result.reset()
        with self.assertRaises(KeyError):
            result.history("b", 0)

    def test_real_clock_history_excludes_future_and_preserves_attempt_reference(self):
        result = runtime(frames=0, history_steps=2, max_history_observations=3)
        append(result, "a", 0, time=10.)
        result.step("a", point(0))
        for index, time in ((1, 10.02), (2, 10.3), (3, 12.3), (4, 12.31)):
            append(result, "a", index, time=time)
        selected = result.history("a", 3)  # frame4 is already buffered but unavailable to query3
        self.assertEqual(selected.observation_indices, (0, 2, 3))
        torch.testing.assert_close(selected.offsets, torch.tensor([[-2.3, -2., 0.]], dtype=torch.float64))
        self.assertEqual(selected.reference_mask.tolist(), [[True, False, False]])
        self.assertEqual(selected.tokens.shape, (1, 3, 2, 4))
        self.assertNotIn(4, selected.observation_indices)
        with self.assertRaisesRegex(ValueError, "absent"):
            result.history("a", 1)
        with self.assertRaisesRegex(ValueError, "strictly increase"):
            append(result, "a", 4, time=12.4)

    def test_history_invalid_nans_masked_gradients_only_observed_features(self):
        result = runtime(training=True, frames=0, history_steps=1)
        values = torch.tensor([[1., 2., 3., 4.], [float("nan")] * 4], requires_grad=True)
        append(result, "a", 0, tokens=values, valid=torch.tensor([True, False]))
        history = result.history("a", 0)
        self.assertTrue(torch.isfinite(history.tokens).all())
        history.tokens.sum().backward()
        torch.testing.assert_close(values.grad[0], torch.ones(4))
        torch.testing.assert_close(values.grad[1], torch.zeros(4))
        append(result, "a", 1)
        self.assertEqual(result.history("a", 1).observation_indices, (1,))

    def test_observed_feature_and_model_score_gradients_survive_runtime(self):
        # Small learnable heads test the graph contract, not calibrated model
        # predictions or a physical completion label.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(9)
            state_head = torch.nn.Linear(4, 3)
            effect_head = torch.nn.Linear(4, 2)
            with torch.no_grad():
                state_head.weight.mul_(.01)
                state_head.bias.copy_(torch.tensor([4., 0., 0.]))
                effect_head.weight.mul_(.01)
                effect_head.bias.fill_(-4.)
            result = runtime(training=True, frames=0)
            observations = []
            outputs = []
            for i in range(4):
                observed = torch.randn(2, 4, requires_grad=True)
                observations.append(observed)
                append(result, "a", i, tokens=observed)
                history = result.history("a", i)
                feature = history.tokens.mean((0, 1, 2))
                prediction = RuntimeStep(
                    i, state_head(feature).softmax(-1), effect_head(feature),
                    torch.ones(2, dtype=torch.bool), quality=1., history_sufficient=True,
                    **result.new_effect_window("a", i))
                outputs.append(result.step("a", prediction))
            outputs[-1].belief[1].backward()
            for parameter in (*state_head.parameters(), *effect_head.parameters()):
                self.assertTrue(torch.isfinite(parameter.grad).all())
                self.assertGreater(float(parameter.grad.abs().sum()), 0)
            for observed in observations:
                self.assertTrue(torch.isfinite(observed.grad).all())
                self.assertGreater(float(observed.grad.abs().sum()), 0)

    def test_consumed_clock_survives_history_eviction(self):
        result = runtime(frames=0, history_steps=2, max_history_observations=2)
        append(result, "a", 0)
        result.step("a", point(0))
        append(result, "a", 1)
        result.step("a", point(1, **result.new_effect_window("a", 1)))
        for i in range(2, 6):
            append(result, "a", i)
        window = result.new_effect_window("a", 5)
        self.assertEqual(window["effect_window_start"], 1)
        output = result.step("a", point(5, **window))
        self.assertTrue(output.action_allowed)
        self.assertTrue(output.evidence_consumed)

    def test_missing_window_never_turns_high_effect_into_completion(self):
        result = runtime()
        result.step("a", point(0))
        for i in range(1, 4):
            output = result.step("a", point(i, support=.999))
            self.assertEqual(output.state.active_transition, 0)
            self.assertFalse(output.evidence_consumed)
            self.assertFalse(output.effect_eligible.any())
            self.assertEqual(output.state.completion_log, [])

    def test_invalid_shapes_future_windows_and_tiny_candidate_mass(self):
        result = runtime()
        with self.assertRaisesRegex(ValueError, "Model scores"):
            result.step("a", replace(point(0), effect_valid=torch.ones(2)))
        tiny = result.step("a", replace(point(0), locator_probabilities=torch.full((3,), 1e-12)))
        self.assertEqual(tiny.state.status, "uncertain")
        self.assertEqual(tiny.belief.tolist(), [0, 0, 0])
        result.step("a", point(1))
        with self.assertRaisesRegex(ValueError, "observed"):
            result.step("a", point(2, effect_window_start=1, effect_window_end=3))
        with self.assertRaisesRegex(ValueError, "finite/nonnegative"):
            result.step("a", replace(point(2), locator_probabilities=torch.tensor([float("nan"), 0, 0])))


def list_for_first_three(result):
    for i, item in enumerate(four_predictions(result)):
        if i == 3:
            return
        yield item


if __name__ == "__main__":
    unittest.main()
