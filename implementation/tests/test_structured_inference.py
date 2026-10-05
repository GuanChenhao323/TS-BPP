"""Native CPU inference contracts; synthetic fixtures are not rollout evidence."""

from dataclasses import replace
import unittest
from unittest.mock import patch

import torch

from behavior_prompting.train_network.policy.diffusion_unet_policy import DiffusionUnetPolicy
from tsbpp.structured_inference import online_step
from tsbpp.structured_runtime import StructuredRuntime
from test_structured_obs_encoder import make_context, make_prompt
from test_structured_training import make_joint, batch_for


class StructuredInferenceTests(unittest.TestCase):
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

    def runtime(self):
        return StructuredRuntime(self.policy.runtime_config)

    def arguments(self, step=0, **changes):
        item = self.batch["steps"][step]
        args = dict(context=item.context, current_obs=item.obs,
                    env_ids=("left", "right"), prompt_uid=self.batch["prompt_uid"],
                    model_version=self.batch["model_version"],
                    observation_index=item.observation_index, observation_time=item.observation_time,
                    quality=item.observation_quality, history_sufficient=item.history_sufficient,
                    condition_check_supports_rollback=item.condition_check_supports_rollback,
                    recoverable=item.recoverable)
        return {**args, **changes}

    def test_native_sampling_prefix_and_full_horizon_parity(self):
        prefix = torch.rand(2, 3, 10)
        for inpaint in (False, True):
            with self.subTest(inpaint=inpaint):
                self.policy.inpaint_fixed_action_prefix = inpaint
                torch.manual_seed(71)
                with patch.object(self.policy, "conditional_sample", wraps=self.policy.conditional_sample) as sample:
                    actual = online_step(self.policy, self.runtime(), **self.arguments(),
                                         fixed_action_prefix=prefix, need_weights=True)
                condition = sample.call_args.kwargs["global_cond"].clone()
                self.assertEqual(sample.call_count, 1)
                self.assertEqual(actual["action"].shape, (2, 8, 10))
                self.assertEqual(actual["env_ids"], ("left", "right"))
                self.assertEqual(actual["row_indices"].tolist(), [0, 1])
                self.assertIs(actual["action"], actual["action_pred"])
                # Isolate the unchanged native sampling/normalization algorithm
                # with exactly the online interface's already computed condition.
                torch.manual_seed(71)
                with torch.inference_mode(), patch.object(
                        self.policy.obs_encoder, "forward", return_value=(condition, {})):
                    native = DiffusionUnetPolicy.predict_action(
                        self.policy, self.arguments()["current_obs"], fixed_action_prefix=prefix)
                torch.testing.assert_close(actual["action"], native["action"], rtol=0, atol=0)
                if inpaint:
                    torch.testing.assert_close(actual["action"][:, :3], prefix, rtol=1e-6, atol=1e-6)
                    expected = torch.zeros(2, 8, 10)
                    expected[:, :3] = prefix
                    torch.testing.assert_close(sample.call_args.kwargs["condition_data"],
                                               self.policy.normalizer["action"].normalize(expected))

    def test_unknown_rows_never_reach_native_sampler_or_receive_actions(self):
        self.policy.inpaint_fixed_action_prefix = True
        prefix = torch.rand(2, 2, 10)
        obs = {key: value.clone() for key, value in self.arguments()["current_obs"].items()}
        for value in obs.values():
            value[1] = float("nan")
        with patch.object(self.policy, "conditional_sample", wraps=self.policy.conditional_sample) as sample:
            result = online_step(self.policy, self.runtime(), **self.arguments(
                history_sufficient=torch.tensor([True, False]), current_obs=obs), fixed_action_prefix=prefix)
        self.assertEqual(result["row_indices"].tolist(), [0])
        self.assertEqual(result["env_ids"], ("left",))
        self.assertEqual(result["action"].shape, (1, 8, 10))
        self.assertEqual(result["allow_mask"].tolist(), [True, False])
        self.assertEqual(result["runtime_decisions"][1].state.status, "uncertain")
        self.assertEqual(sample.call_args.kwargs["global_cond"].shape[0], 1)
        torch.testing.assert_close(result["action"][:, :2], prefix[:1], rtol=1e-6, atol=1e-6)
        with patch.object(self.policy, "conditional_sample", side_effect=AssertionError("unknown sampler call")):
            empty = online_step(self.policy, self.runtime(), **self.arguments(
                history_sufficient=torch.zeros(2, dtype=torch.bool)))
        self.assertEqual(empty["row_indices"].numel(), 0)
        self.assertEqual(empty["env_ids"], ())
        self.assertEqual(empty["action"].shape, (0, 8, 10))

    def test_no_legacy_forward_or_double_fusion_and_scores_once(self):
        runtime = self.runtime()
        with patch.object(self.policy.obs_encoder, "forward", side_effect=AssertionError("legacy forward")), \
                patch("tsbpp.structured_obs_encoder.fuse_belief", side_effect=AssertionError("double fusion")), \
                patch.object(self.policy.obs_encoder, "score_context", wraps=self.policy.obs_encoder.score_context) as score:
            first = online_step(self.policy, runtime, **self.arguments(0))
            second = online_step(self.policy, runtime, **self.arguments(1))
        self.assertEqual(score.call_count, 2)
        self.assertEqual(first["runtime_decisions"][0].state.current_observation_index, 4)
        self.assertEqual(second["runtime_decisions"][0].state.current_observation_index, 5)
        self.assertTrue(second["runtime_decisions"][0].evidence_consumed)

    def test_sequence_runtime_matches_online_without_sampled_training_reference(self):
        # Sampled offline references and model-owned online attempt references
        # intentionally differ. Compare the runtime using the same observed
        # evidence, without substituting offline references into deployment.
        self.batch['steps'] = [replace(step, comparison_reference=None) for step in self.batch['steps']]
        trained_decisions, trained_conditions = [], []
        original_step = StructuredRuntime.step
        original_condition = self.policy.obs_encoder.condition_from_scores

        def capture_step(runtime, env_id, prediction):
            decision = original_step(runtime, env_id, prediction)
            trained_decisions.append(decision)
            return decision

        def capture_condition(*args, **kwargs):
            output = original_condition(*args, **kwargs)
            trained_conditions.append(output[0].detach().clone())
            return output

        with patch.object(StructuredRuntime, "step", capture_step), patch.object(
                self.policy.obs_encoder, "condition_from_scores", capture_condition):
            self.policy.compute_loss(self.batch)
        runtime = self.runtime()
        for i in range(4):
            with patch.object(self.policy, "conditional_sample", wraps=self.policy.conditional_sample) as sample:
                result = online_step(self.policy, runtime, **self.arguments(i))
            for row, decision in enumerate(result["runtime_decisions"]):
                expected = trained_decisions[i * 2 + row]
                actual_state, expected_state = decision.state.to_dict(), expected.state.to_dict()
                # Eval/no-grad MHA may use a different FP32 kernel. Keep exact
                # assertions for statuses, attempts, indices and budget logic;
                # continuous probabilities use the same tolerance as features.
                for key in ("belief", "recent_locator_window"):
                    torch.testing.assert_close(torch.tensor(actual_state.pop(key)),
                                               torch.tensor(expected_state.pop(key)), rtol=1e-5, atol=1e-7)
                self.assertEqual(actual_state, expected_state)
                torch.testing.assert_close(decision.belief, expected.belief.detach(), rtol=1e-5, atol=1e-7)
                torch.testing.assert_close(decision.actor_beta, expected.actor_beta, rtol=1e-5, atol=1e-7)
            torch.testing.assert_close(sample.call_args.kwargs["global_cond"],
                                       trained_conditions[i][result["row_indices"]], rtol=1e-5, atol=1e-7)
            # Native eval/no-grad attention kernels may differ by FP32 rounding
            # from the grad-enabled training path; discrete states are exact.

    def test_environment_reordering_keeps_attempts_separate(self):
        runtime = self.runtime()
        online_step(self.policy, runtime, **self.arguments(0, history_sufficient=torch.tensor([True, False])))
        item = self.batch["steps"][1]
        context = replace(item.context, history_tokens=item.context.history_tokens.flip(0),
                          history_offsets=item.context.history_offsets.flip(0),
                          history_valid=item.context.history_valid.flip(0))
        result = online_step(self.policy, runtime, **self.arguments(
            1, env_ids=("right", "left"), context=context,
            current_obs={k: v.flip(0) for k, v in item.obs.items()}))
        self.assertEqual(result["env_ids"], ("right", "left"))
        self.assertEqual(runtime.state("left").attempt_start_observation_index, 4)
        self.assertEqual(runtime.state("right").attempt_start_observation_index, 5)
        self.assertEqual(runtime.state("left").current_observation_index, 5)
        self.assertEqual(runtime.state("right").current_observation_index, 5)

    def test_duplicate_prompt_change_and_cache_version_rejected_before_append(self):
        runtime = self.runtime()
        online_step(self.policy, runtime, **self.arguments())
        before = runtime.state("left")
        for changes, text in (({}, "Duplicate"), ({"prompt_uid": "changed"}, "reset"),
                              ({"model_version": "new-weights"}, "reset")):
            with self.subTest(changes=changes), patch.object(self.policy, "append_runtime_history",
                    side_effect=AssertionError("invalid input appended")):
                with self.assertRaisesRegex(ValueError, text):
                    online_step(self.policy, runtime, **self.arguments(**changes))
        self.assertEqual(runtime.state("left"), before)
        runtime.reset(["left", "right"])
        result = online_step(self.policy, runtime, **self.arguments(prompt_uid="changed"))
        self.assertEqual(result["runtime_decisions"][0].state.prompt_uid, "changed")

    def test_prebound_environment_and_binding_snapshot_are_supported(self):
        runtime = self.runtime()
        diag = self.batch["steps"][0].context.encoding.diagnostics
        runtime.bind_prompt("left", self.batch["prompt_uid"], self.batch["model_version"],
                            state_valid=diag["state_valid"][0], transition_valid=diag["transition_valid"][0])
        snapshot = runtime.binding("left")
        snapshot["state_valid"].fill_(False)
        self.assertTrue(runtime.binding("left")["state_valid"].any())
        self.assertIsNone(snapshot["last_observation_index"])
        result = online_step(self.policy, runtime, **self.arguments())
        self.assertEqual(result["row_indices"].tolist(), [0, 1])

    def test_ignored_fields_with_another_horizon_never_enter_normalization(self):
        obs = {**self.arguments()["current_obs"], "task_language": torch.full((2, 1, 7), float("nan"))}
        with patch.object(self.policy.obs_encoder, "ignored_keys", {"task_language"}):
            result = online_step(self.policy, self.runtime(), **self.arguments(current_obs=obs),
                                 generator=torch.Generator().manual_seed(91))
        reference = online_step(self.policy, self.runtime(), **self.arguments(),
                                generator=torch.Generator().manual_seed(91))
        torch.testing.assert_close(result["action"], reference["action"], rtol=0, atol=0)

    def test_native_prompt_cache_used_without_reencoding(self):
        prompt = make_prompt(self.meta)
        key = prompt["metadata"]["tsbpp"]["cache_key"]
        self.policy.prompt(prompt)
        context = replace(make_context(None), encoding=None, cache_key=key)
        with patch.object(self.policy.obs_encoder, "encode_prompt", side_effect=AssertionError("prompt re-encoded")):
            result = online_step(self.policy, self.runtime(), **self.arguments(
                context=context, prompt_uid=key.prompt_uid, model_version=key.model_version))
        self.assertEqual(len(result["runtime_decisions"]), 2)
        with self.assertRaisesRegex(ValueError, "cache identity"):
            online_step(self.policy, self.runtime(), **self.arguments(
                context=context, prompt_uid=key.prompt_uid, model_version="wrong-version"))

    def test_invalid_prefix_rejected_even_when_unknown_or_inpaint_disabled(self):
        for prefix in (torch.zeros(2, 9, 10), torch.zeros(1, 2, 10),
                       torch.full((2, 2, 10), float("nan")), torch.zeros(2, 2, 7)):
            with self.subTest(shape=prefix.shape), patch.object(self.policy.obs_encoder, "score_context",
                    side_effect=AssertionError("bad prefix scored")):
                with self.assertRaisesRegex(ValueError, "Fixed action prefix"):
                    online_step(self.policy, self.runtime(), **self.arguments(
                        history_sufficient=torch.zeros(2, dtype=torch.bool)), fixed_action_prefix=prefix)

    def test_missing_clock_future_history_and_wrong_mode_rejected(self):
        args = self.arguments()
        future = replace(args["context"], history_offsets=args["context"].history_offsets + .01)
        with self.assertRaisesRegex(ValueError, "past-only"):
            online_step(self.policy, self.runtime(), **{**args, "context": future})
        with self.assertRaisesRegex(ValueError, "finite actual clocks"):
            online_step(self.policy, self.runtime(), **{**args, "observation_time": torch.tensor([0., float("nan")])})
        with self.assertRaisesRegex(ValueError, "runtime.training=False"):
            online_step(self.policy, StructuredRuntime(self.policy.runtime_config, training=True), **args)
        self.policy.train()
        with self.assertRaisesRegex(ValueError, "policy.eval"):
            online_step(self.policy, self.runtime(), **args)

    def test_explicit_generator_reproducible_without_changing_global_rng(self):
        rng = torch.get_rng_state().clone()
        first = online_step(self.policy, self.runtime(), **self.arguments(),
                            generator=torch.Generator().manual_seed(42))
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        second = online_step(self.policy, self.runtime(), **self.arguments(),
                             generator=torch.Generator().manual_seed(42))
        torch.testing.assert_close(first["action"], second["action"], rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
