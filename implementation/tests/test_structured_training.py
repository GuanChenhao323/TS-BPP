"""CPU integration with native BPP vision, decoder, UNet and scheduler.

Synthetic tensors/receipts test engineering only; no real W labels, epochs,
simulator rollouts, downloaded models, or GPUs are used.
"""
from dataclasses import replace
from contextlib import nullcontext
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import torch.distributed as distributed
from diffusers import DDPMScheduler
from diffusers.training_utils import EMAModel

from behavior_prompting.train_network.policy.diffusion_unet_policy import DiffusionUnetPolicy
from tsbpp.belief import BeliefConfig
from tsbpp.losses import masked_diffusion_mse
from tsbpp.structured_obs_encoder import StructuredContext
from tsbpp.structured_training import JointStructuredDiffusionPolicy, TrainingStep, DiffusionRandomness
from tsbpp.logical_batch_gradients import (PromptGradientFrontier,
    backward_joint_logical_batch, evaluate_joint_logical_batch)
from tsbpp.structured_runtime import RuntimeStep, StructuredRuntime
from tsbpp.structured_supervision import (
    TrustedWindowSupervision, WeakObservationProvenance, PrivilegedObservationProvenance,
)
from tsbpp.structured_factory import build_structured_encoder
from test_structured_obs_encoder import make_adapter, make_context, make_obs, make_normalizer, make_prompt


def make_joint(*, supervision_mode="weak_obs", loss_supervision_provider=None, initialize_normalizer=True):
    meta, pair, adapter = make_adapter()
    cfg = BeliefConfig(min_quality=0, min_locator_probability=0, max_locator_entropy=1,
                      min_completion_support=1, min_candidate_mass=1e-8,
                      max_uncertain_steps=10, max_attempt_steps=20,
                      max_elapsed_observations=100, retry_budget=2)
    policy = JointStructuredDiffusionPolicy(
        meta, DDPMScheduler(num_train_timesteps=4, clip_sample=False), adapter,
        runtime_config=cfg, num_inference_steps=2, diffusion_step_embed_dim=16,
        down_dims=(16, 32), n_groups=4, input_pertub=.1,
        supervision_mode=supervision_mode,
        loss_supervision_provider=loss_supervision_provider,
        approved_sidecars={"a" * 64: "synthetic-test-only"})
    if initialize_normalizer:
        policy.set_normalizer(make_normalizer(meta, affine=True))
    policy.eval()  # deterministic vision/dropout; gradients remain enabled
    return meta, policy


def prompt_inputs(meta):
    prompt = make_prompt(meta)
    side = prompt["metadata"]["tsbpp"]
    return dict(chunk_obs={k: v[0] for k, v in prompt["obs"].items()}, actions=prompt["action"][0],
                terminal_obs={k: v[0] for k, v in side["terminal_obs"].items()},
                obs_times={k: v[0] for k, v in side["obs_times"].items()},
                **{k: side[k][0] for k in ("action_valid", "chunk_valid", "action_times", "terminal_time")})


def batch_for(meta, policy, *, supervised=False, padding=False):
    from tsbpp.canonical_joint_batch import ObservedComparisonReference
    from tsbpp.training_reference import ObservedTrainingReference
    encoding = policy.encode_training_prompt(prompt_inputs(meta))
    # Symmetric random-weight fixture keeps the predicted initial argmax at 0.
    # This is NOT a stage label fed to a learned policy or a calibrated runtime.
    shared = encoding.structure.states.mean(1, keepdim=True).expand_as(encoding.structure.states)
    encoding = replace(encoding, structure=replace(encoding.structure, states=shared))
    steps = []
    observed_reference = None
    for index in range(4):
        context = make_context(encoding)
        if observed_reference is None:
            observed_reference = ObservedTrainingReference(
                (ObservedComparisonReference(2, .8),) * 2,
                context.history_tokens[:, 0], context.history_valid[:, 0],
                # This synthetic preencoded fixture has identity observation
                # decoration; real native/enriched equivalence is tested through
                # NativeHistoryFeatures.encode_views, not asserted by this clone.
                native_tokens=context.history_tokens[:, 0].clone(),
                native_valid=context.history_valid[:, 0].clone())
        valid = torch.tensor([True, not (padding and index >= 2)])
        obs, actions = make_obs(meta), torch.rand(2, 8, 10)
        if padding and index >= 2:
            obs = {key: value.masked_fill(~valid.reshape(2, *([1] * (value.ndim - 1))), float("nan"))
                   for key, value in obs.items()}
            actions[1] = float("nan")
        time = torch.full((2,), 1. + index * .1, dtype=torch.float64)
        supervision = None
        if supervised:
            diag = encoding.diagnostics
            edges = diag["boundary_times"].detach()
            states = torch.stack((edges - .1, edges + .1), -1)
            states[0, 0], states[-1] = edges[0], edges[-1]
            transitions = torch.stack((edges[:-1], edges[1:]), -1)
            supervision = TrustedWindowSupervision(
                WeakObservationProvenance("p", ("q0", "q1"), "b" * 64, ("c" * 64, "d" * 64),
                                          "a" * 64, "e" * 64, "synthetic-test-only", "train", "verified_custom"),
                query_windows=torch.stack((torch.full_like(time, .8), time), -1),
                prompt_state_windows=states, state_confidence=torch.ones(len(states)),
                prompt_transition_windows=transitions, transition_confidence=torch.ones(len(transitions)),
                locator_targets=torch.tensor([[1., 0.], [1., 0.]]), locator_weights=valid.float(),
                effect_targets=torch.zeros(2, len(transitions)), effect_weights=valid[:, None].float().expand(2, len(transitions)),
                boundary_windows=torch.tensor([[0., .3]]), boundary_targets=torch.tensor([.5]),
                boundary_weights=torch.ones(1),
                transition_state_pairs=torch.stack((torch.arange(len(transitions)),
                                                     torch.arange(1, len(transitions) + 1)), -1))
        steps.append(TrainingStep(obs, actions, torch.ones(2, 8, dtype=torch.bool), context,
                                  torch.full((2,), index + 4, dtype=torch.long),
                                  torch.full((2,), index + 5, dtype=torch.long), time, valid,
                                  torch.ones(2), torch.ones(2, dtype=torch.bool), supervision,
                                  comparison_reference=observed_reference))
    return {"steps": steps, "prompt_uid": "p", "query_uids": ("q0", "q1"),
            "model_version": "random-cpu-fixture", "query_stride": 1}


class StructuredTrainingTests(unittest.TestCase):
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

    def test_validation_microbatches_preserve_actual_supervision_denominators_without_gradients(self):
        batch = batch_for(self.meta, self.policy, supervised=True, padding=True)
        batch['steps'] = [replace(step, supervision=replace(step.supervision,
            locator_weights=torch.tensor([.25, 2.]) * step.query_valid)) for step in batch['steps']]
        original = self.policy.diffusion_prediction

        def fixed_noise(condition, actions, **kwargs):
            noise = DiffusionRandomness(torch.zeros_like(actions), torch.zeros_like(actions),
                                       torch.zeros(len(actions), dtype=torch.long))
            return original(condition, actions, randomness=noise)

        with patch.object(self.policy, 'diffusion_prediction', side_effect=fixed_noise):
            whole = evaluate_joint_logical_batch(self.policy, self.policy, batch,
                microbatch_size=2, autocast=nullcontext)
            split = evaluate_joint_logical_batch(self.policy, self.policy, batch,
                microbatch_size=1, autocast=nullcontext)
        self.assertEqual(whole['denominators'], split['denominators'])
        self.assertEqual(split['denominators']['invariance'], 0.)
        self.assertAlmostEqual(whole['loss'], split['loss'], places=5)
        self.assertEqual(split['optimizer_steps_performed'], 0)
        self.assertTrue(all(parameter.grad is None for parameter in self.policy.parameters()))
        self.assertIsNone(self.policy._objective_receiver)
        self.policy.train()
        with self.assertRaisesRegex(ValueError, 'eval mode'):
            evaluate_joint_logical_batch(self.policy, self.policy, batch,
                microbatch_size=1, autocast=nullcontext)

    def test_logical_batch_refuses_static_graph_DDP_before_forward(self):
        self.assertFalse(distributed.is_initialized())
        with tempfile.TemporaryDirectory() as directory:
            distributed.init_process_group('gloo', rank=0, world_size=1,
                init_method=(Path(directory) / 'rendezvous').as_uri())
            try:
                model = torch.nn.parallel.DistributedDataParallel(self.policy, static_graph=True)
                batch = batch_for(self.meta, self.policy)
                with patch.object(model, 'forward', side_effect=AssertionError('static graph was forwarded')):
                    with self.assertRaisesRegex(ValueError, 'static_graph=False'):
                        backward_joint_logical_batch(model, self.policy, batch,
                            microbatch_size=1, autocast=nullcontext)
            finally:
                distributed.destroy_process_group()

    def test_dynamic_P_labels_bind_actual_history_after_actor_forward(self):
        pending, seen = [], []
        conditioning_calls = []
        def provider(request):
            self.assertEqual(len(conditioning_calls), len(seen) + 1)
            self.assertEqual(diffusion.call_count, len(seen) + 1)
            self.assertEqual(set(vars(request)), {"prompt_uid", "query_uids", "role",
                "time_contract_sha256", "observation_indices", "query_windows", "attempt_references",
                "comparison_references", "task_uid", "prompt_source_sha256", "query_source_sha256"})
            self.assertIsNone(request.task_uid)
            self.assertIsNone(request.prompt_source_sha256)
            self.assertEqual(request.query_source_sha256, ())
            source = pending[len(seen)]
            seen.append(request)
            old = source.provenance
            provenance = PrivilegedObservationProvenance(old.prompt_uid, old.query_uids,
                old.prompt_source_sha256, old.query_source_sha256, old.sidecar_sha256,
                old.time_audit_sha256, old.approval_id, old.split, old.time_convention,
                physical_reference_sha256="f"*64, annotation_protocol_sha256="1"*64,
                diagnostic_id="dynamic-P-synthetic-contract")
            return replace(source, provenance=provenance,
                           query_windows=torch.tensor(request.query_windows, dtype=torch.float64))
        meta, policy = make_joint(supervision_mode="privileged_diagnostic", loss_supervision_provider=provider)
        batch = batch_for(meta, policy, supervised=True)
        pending.extend(step.supervision for step in batch["steps"])
        batch["steps"] = [replace(step, supervision=None) for step in batch["steps"]]
        batch["adapter_diagnostics"] = dict(role="train", time_contract_sha256="e"*64)
        original = policy.obs_encoder.condition_from_scores
        def record(*args, **kwargs):
            result = original(*args, **kwargs)
            conditioning_calls.append(result[0].detach().clone())
            return result
        with patch.object(policy.obs_encoder, "condition_from_scores", side_effect=record), \
                patch.object(policy, "diffusion_prediction", wraps=policy.diffusion_prediction) as diffusion:
            loss = policy(batch)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(len(seen), 4)
        # Initialization creates a new reference only after effect scoring.
        # Its current frame must not retroactively label the scored attempt.
        self.assertEqual(seen[0].attempt_references, (None, None))
        self.assertTrue(all(r.observation_index == 2 and r.observation_time == .8
                            for request in seen for r in request.comparison_references))
        for request in seen[1:]:
            for reference in request.attempt_references:
                self.assertEqual(reference.observation_index, 4)
                self.assertEqual(reference.observation_time, 1.)
                self.assertEqual(reference.attempt_id, 0)
        # Last raw fixture window begins at 1.1; the runtime's actual retained
        # reference at 1.0 is correctly included without changing annotations.
        self.assertAlmostEqual(seen[-1].query_windows[0][0], .8)
        loss.backward()
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in policy.obs_encoder.locator.parameters()), 0)

    def test_dynamic_labels_require_P_and_reject_dual_sources_or_TEST(self):
        with self.assertRaisesRegex(ValueError, "callable P"):
            make_joint(loss_supervision_provider=lambda request: None)
        meta, policy = make_joint(supervision_mode="privileged_diagnostic",
                                  loss_supervision_provider=lambda request: None)
        batch = batch_for(meta, policy, supervised=True)
        batch["adapter_diagnostics"] = dict(role="train", time_contract_sha256="e"*64)
        with self.assertRaisesRegex(ValueError, "one loss supervision"):
            policy(batch)
        batch["steps"] = [replace(step, supervision=None) for step in batch["steps"]]
        batch["adapter_diagnostics"]["role"] = "test"
        with self.assertRaisesRegex(ValueError, "TEST"):
            policy(batch)

    def test_scored_reference_is_distinct_from_oldest_history_and_isolated_per_runtime(self):
        batch = batch_for(self.meta, self.policy)
        encoding = batch['steps'][0].context.encoding
        early = self.policy._training_runtime('p', 'synthetic-reference-test', encoding, 2)
        late = self.policy._training_runtime('p', 'synthetic-reference-test', encoding, 2)
        steps = batch['steps']
        self.policy._training_step_scores(early, steps[0], steps[0].context)
        self.policy._training_step_scores(late, steps[1], steps[1].context)
        first = self.policy._training_step_scores(early, steps[2], steps[2].context)
        second = self.policy._training_step_scores(late, steps[2], steps[2].context)
        # The same supplied history/query has different actual attempt roles.
        # Its oldest observed token is not an attempt-identity substitute.
        self.assertEqual(first[-1][0].observation_index, 4)
        self.assertEqual(second[-1][0].observation_index, 5)
        self.assertAlmostEqual(first[-1][0].observation_time, 1.)
        self.assertAlmostEqual(second[-1][0].observation_time, 1.1)
        self.assertEqual(first[-1][0].attempt_id, second[-1][0].attempt_id)
        self.assertFalse(torch.equal(first[0].reference_mask, second[0].reference_mask))
        self.assertEqual(early.attempt_reference(0)['observation_index'], 4)
        self.assertEqual(late.attempt_reference(0)['observation_index'], 5)
        invalid = replace(steps[3], query_valid=torch.tensor([True, False]))
        result = self.policy._training_step_scores(early, invalid, invalid.context)
        self.assertIsNone(result[-1][1])

    def test_attempt_request_rejects_missing_rows_and_malformed_reference_identity(self):
        from tsbpp.canonical_joint_batch import ScoredAttemptReference, SupervisionRequest
        fields = ('p', ('q0', 'q1'), 'train', 'e' * 64, (5, 6), ((.8, 1.), (.9, 1.1)))
        with self.assertRaisesRegex(ValueError, 'every row'):
            SupervisionRequest(*fields, attempt_references=(None,), comparison_references=(None, None))
        with self.assertRaisesRegex(ValueError, 'every row'):
            SupervisionRequest(*fields, attempt_references=(None, {'observation_index': 1}),
                               comparison_references=(None, None))
        for args in ((True, 1., 0), (-1, 1., 0), (1, float('nan'), 0), (1, 1., True)):
            with self.assertRaisesRegex(ValueError, 'real index'):
                ScoredAttemptReference(*args)

    def test_unknown_quality_never_creates_attempt_reference_for_P_loss(self):
        seen = []
        meta, policy = make_joint(supervision_mode='privileged_diagnostic',
                                  loss_supervision_provider=lambda request: seen.append(request))
        policy.runtime_config = replace(policy.runtime_config, min_quality=1.)
        batch = batch_for(meta, policy)
        batch['steps'] = [replace(step, observation_quality=torch.zeros(2),
                                 history_sufficient=torch.zeros(2, dtype=torch.bool))
                          for step in batch['steps']]
        batch['adapter_diagnostics'] = dict(role='train', time_contract_sha256='e' * 64)
        loss = policy(batch)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(len(seen), 4)
        self.assertTrue(all(request.attempt_references == (None, None) for request in seen))
        self.assertTrue(all(r.observation_index == 2 and r.observation_time == .8
                            for request in seen for r in request.comparison_references))
        report = policy.get_training_report()
        self.assertEqual(report['action_fraction_without_lookup'], 0.)
        self.assertTrue(all(row['runtime_status'] == ['uncertain', 'uncertain']
                            for row in report['steps']))
        self.assertEqual(sum(row['supervision_weight_sums']['match'] for row in report['steps']), 0.)

    def test_native_diffusion_parity_with_perturbation_and_shared_rng(self):
        encoding = self.policy.encode_training_prompt(prompt_inputs(self.meta))
        context = make_context(encoding)
        obs, action = make_obs(self.meta), torch.rand(2, 8, 10)
        torch.manual_seed(72)
        with self.policy.obs_encoder.use_context(context):
            native = DiffusionUnetPolicy.compute_loss(self.policy, {"obs": obs, "action": action})
        normalized = self.policy.normalizer.normalize(obs)
        condition, _ = self.policy.obs_encoder(normalized, context=context)
        torch.manual_seed(72)
        with patch.object(self.policy.noise_scheduler, "add_noise", wraps=self.policy.noise_scheduler.add_noise) as add_noise:
            prediction, target, randomness = self.policy.diffusion_prediction(
                condition, self.policy.normalizer["action"].normalize(action))
        actual = masked_diffusion_mse(prediction, target, torch.ones(2, 8, dtype=torch.bool))
        torch.testing.assert_close(actual, native, rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(target, randomness.noise, rtol=0, atol=0)
        torch.testing.assert_close(add_noise.call_args.args[1], randomness.noise + .1 * randomness.perturbation)

    def test_history_uses_shared_backbone_real_clocks_and_normalizes_once(self):
        history = {"history_obs": {k: v[:, None].expand(2, 3, *v.shape[1:]).clone()
                                   for k, v in make_obs(self.meta).items()},
                   "history_pair_valid": torch.ones(2, 3, 2, dtype=torch.bool),
                   "history_offsets": torch.tensor([[-.2, -.1, 0.]]).expand(2, -1),
                   "history_action_exec": torch.rand(2, 3, 10),
                   "history_action_valid": torch.ones(2, 3, dtype=torch.bool),
                   "history_action_offsets": torch.tensor([[-.25, -.15, -.05]]).expand(2, -1)}
        history["history_pair_valid"][:, 0] = False
        history["history_action_valid"][:, 0] = False
        for v in history["history_obs"].values():
            v[:, 0] = float("nan")
        history["history_action_exec"][:, 0] = float("nan")
        with patch.object(self.policy.obs_encoder.current_encoder, "forward",
                          wraps=self.policy.obs_encoder.current_encoder.forward) as native:
            tokens, offsets, valid = self.policy.encode_history(history)
        self.assertEqual(tokens.shape, (2, 6, 5, 32))
        torch.testing.assert_close(native.call_args.args[0]["ee_pos"],
                                  history["history_obs"]["ee_pos"][:, 1:, -1].reshape(4, 1, 3) * 2 + .3)
        self.assertTrue(torch.isfinite(tokens).all())
        torch.testing.assert_close(offsets[:, 4:], history["history_action_offsets"][:, 1:])
        self.assertFalse(valid[:, 0].any())
        self.assertFalse(valid[:, 3].any())
        tokens.sum().backward()
        self.assertGreater(float(self.policy.obs_encoder.history_features.action_projection[0].weight.grad.abs().sum()), 0)
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in self.policy.parameters()))

    def test_joint_four_steps_backward_padding_and_unknown_supervision(self):
        batch = batch_for(self.meta, self.policy, padding=True)
        loss = self.policy(batch)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        report = self.policy.get_training_report()
        self.assertEqual(len(report["steps"]), 4)
        self.assertGreater(report["valid_action_steps"], 0)
        self.assertEqual(report["losses"]["locator"], 0)
        self.assertEqual(report["losses"]["match"], 0)
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in self.policy.parameters()))
        # Actor stop-gradient: absent W, actor must not train b' heads.
        self.assertTrue(all(p.grad is None or not p.grad.any() for p in self.policy.obs_encoder.locator.parameters()))
        optimizer = self.policy.get_optimizer(lr=5e-5, weight_decay=1e-3)
        params = [p for group in optimizer.param_groups for p in group["params"]]
        self.assertEqual(len(params), len({id(p) for p in params}))
        projection = self.policy.obs_encoder.history_features.action_projection[0].weight
        self.assertEqual(sum(p is projection for p in params), 1)

    def test_logical_microbatches_match_whole_loss_and_gradients_with_unequal_support(self):
        reference = copy.deepcopy(self.policy)
        def make_batch(policy):
            torch.manual_seed(118)
            batch = batch_for(self.meta, policy, supervised=True, padding=True)
            batch['steps'] = [replace(step, supervision=replace(step.supervision,
                locator_weights=step.supervision.locator_weights * torch.tensor([.25, 2.]),
                effect_weights=step.supervision.effect_weights * torch.tensor([[1.], [0.]])))
                for step in batch['steps']]
            return batch
        whole, split = make_batch(reference), make_batch(self.policy)
        def fixed_randomness(policy):
            original = policy.diffusion_prediction
            def call(condition, actions, **kwargs):
                randomness = DiffusionRandomness(torch.zeros_like(actions), torch.zeros_like(actions),
                    torch.zeros(len(actions), dtype=torch.long, device=actions.device))
                return original(condition, actions, randomness=randomness)
            return call
        with patch.object(reference, 'diffusion_prediction', side_effect=fixed_randomness(reference)):
            loss = reference(whole)
            loss.backward()
        with patch.object(self.policy, 'diffusion_prediction', side_effect=fixed_randomness(self.policy)):
            report = backward_joint_logical_batch(self.policy, self.policy, split, microbatch_size=1,
                                                  autocast=nullcontext)
        self.assertAlmostEqual(report['loss'], float(loss.detach()), places=5)
        self.assertEqual(report['microbatches'], 2)
        self.assertEqual(report['optimizer_steps_performed'], 0)
        self.assertEqual(report['prompt_backward_calls'], 1)
        for (name, expected), (other_name, actual) in zip(reference.named_parameters(), self.policy.named_parameters()):
            self.assertEqual(name, other_name)
            self.assertEqual(expected.grad is None, actual.grad is None, name)
            if expected.grad is not None:
                torch.testing.assert_close(actual.grad, expected.grad, rtol=2e-4, atol=2e-5, msg=name)
        self.assertIsNone(self.policy._objective_receiver)

    def test_prompt_frontier_preserves_aliases_and_combines_ancestor_adjoints_once(self):
        parameter = torch.nn.Parameter(torch.tensor([.4, -.7]))
        shared = parameter.square()
        frontier = PromptGradientFrontier({'shared': shared, 'alias': shared,
                                           'child': shared.sum() * 2})
        self.assertIs(frontier.encoding['shared'], frontier.encoding['alias'])
        for coefficient in (1., 3.):
            loss = coefficient * (frontier.encoding['shared'].sum()
                                  + 5 * frontier.encoding['child'])
            loss.backward()
        self.assertIsNone(parameter.grad)
        self.assertEqual(frontier.backward(), 1)
        torch.testing.assert_close(parameter.grad, 88 * parameter.detach())

    def test_logical_batch_rejects_distinct_typed_prompt_encodings_before_slicing(self):
        batch = batch_for(self.meta, self.policy)
        batch['steps'][1] = replace(batch['steps'][1], context=replace(
            batch['steps'][1].context, encoding=replace(batch['steps'][0].context.encoding)))
        with self.assertRaisesRegex(ValueError, 'share the same fresh prompt encoding'):
            backward_joint_logical_batch(self.policy, self.policy, batch,
                                         microbatch_size=1, autocast=nullcontext)

    def test_logical_replay_refuses_mutable_batchnorm_and_clears_objective_capture(self):
        batch = batch_for(self.meta, self.policy)
        self.policy.test_batchnorm = torch.nn.BatchNorm1d(2)
        with self.assertRaisesRegex(ValueError, 'BatchNorm'):
            backward_joint_logical_batch(self.policy, self.policy, batch, microbatch_size=1, autocast=nullcontext)
        del self.policy.test_batchnorm
        with self.assertRaisesRegex(RuntimeError, 'capture stopped'):
            with self.policy.capture_training_objective(lambda objective: None):
                raise RuntimeError('capture stopped')
        self.assertIsNone(self.policy._objective_receiver)

    def test_reviewed_fixture_trains_boundary_locator_verifier_jointly(self):
        batch = batch_for(self.meta, self.policy, supervised=True)
        loss = self.policy(batch)
        loss.backward()
        report = self.policy.get_training_report()
        for name in ("action", "boundary", "locator", "match", "selection"):
            self.assertGreater(report["losses"][name], 0)
        for module in (self.policy.obs_encoder.locator, self.policy.obs_encoder.verifier,
                       self.policy.obs_encoder.evidence_encoder, self.policy.obs_encoder.structure_encoder.boundary_head):
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in module.parameters() if p.grad is not None), 0)

    def test_P_diagnostic_loss_trains_heads_without_changing_runtime_conditions(self):
        meta, policy = make_joint(supervision_mode="privileged_diagnostic")
        batch = batch_for(meta, policy, supervised=True)
        for index, step in enumerate(batch["steps"]):
            source = step.supervision.provenance
            provenance = PrivilegedObservationProvenance(
                source.prompt_uid, source.query_uids, source.prompt_source_sha256, source.query_source_sha256,
                source.sidecar_sha256, source.time_audit_sha256, source.approval_id,
                source.split, source.time_convention,
                physical_reference_sha256="f" * 64, annotation_protocol_sha256="1" * 64,
                diagnostic_id="synthetic-P-training-contract")
            batch["steps"][index] = replace(step, supervision=replace(step.supervision, provenance=provenance))
        captured = []
        original = policy.diffusion_prediction
        def capture(condition, *args, **kwargs):
            captured.append(condition.detach().clone())
            return original(condition, *args, **kwargs)
        torch.manual_seed(80)
        with patch.object(policy, "diffusion_prediction", side_effect=capture):
            loss = policy(batch)
        loss.backward()
        report = policy.get_training_report()
        self.assertEqual(report["supervision_mode"], "privileged_diagnostic")
        for name in ("boundary", "locator", "match"):
            self.assertGreater(report["losses"][name], 0)
        for module in (policy.obs_encoder.locator, policy.obs_encoder.verifier,
                       policy.obs_encoder.evidence_encoder, policy.obs_encoder.structure_encoder.boundary_head):
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in module.parameters() if p.grad is not None), 0)
        unknown = {**batch, "steps": [replace(step, supervision=None) for step in batch["steps"]]}
        captured_without_labels = []
        def capture_unknown(condition, *args, **kwargs):
            captured_without_labels.append(condition.detach().clone())
            return original(condition, *args, **kwargs)
        torch.manual_seed(80)
        with patch.object(policy, "diffusion_prediction", side_effect=capture_unknown):
            policy(unknown)
        self.assertEqual(len(captured), len(captured_without_labels))
        for actual, expected in zip(captured, captured_without_labels):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        self.assertIsNone(batch["steps"][0].condition_check_supports_rollback)

    def test_unknown_and_stopped_predictions_keep_legal_demonstration_targets(self):
        self.policy.runtime_config = replace(self.policy.runtime_config,
                                            min_quality=1., max_uncertain_steps=2)
        batch = batch_for(self.meta, self.policy, padding=True)
        batch["steps"] = [replace(step, observation_quality=torch.zeros(2)) for step in batch["steps"]]
        with patch.object(self.policy.obs_encoder.lookup.decoder, "forward",
                          wraps=self.policy.obs_encoder.lookup.decoder.forward) as lookup_decoder, patch.object(
                self.policy, "diffusion_prediction", wraps=self.policy.diffusion_prediction) as diffuse:
            loss = self.policy(batch)
        report = self.policy.get_training_report()
        self.assertEqual(report["steps"][0]["runtime_status"], ["uncertain", "uncertain"])
        self.assertEqual(report["steps"][-1]["runtime_status"], ["stopped", None])
        self.assertEqual(report["valid_action_steps"], 48)
        self.assertEqual(report["action_steps_without_lookup"], 0)
        self.assertEqual(report["action_fraction_without_lookup"], 0.)
        self.assertEqual(lookup_decoder.call_count, 4)
        self.assertTrue(all(row["runtime_blocked_rows"] == row["valid_query_rows"] for row in report["steps"]))
        self.assertFalse(report["action_loss_skipped"])
        self.assertGreater(report["losses"]["action"], 0)
        for call in diffuse.call_args_list:
            current, lookup = call.args[0].chunk(2, dim=-1)
            self.assertGreater(float(current.detach().abs().sum()), 0)
            self.assertGreater(float(lookup.detach().abs().sum()), 0)
        loss.backward()
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in self.policy.model.parameters()
                               if p.grad is not None), 0)
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in self.policy.obs_encoder.lookup.parameters()
                               if p.grad is not None), 0)
        self.assertGreater(float(self.policy.obs_encoder.query_position.grad.abs().sum()), 0)
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in self.policy.parameters()))
        self.assertTrue(all(p.grad is None or not p.grad.any()
                            for p in self.policy.obs_encoder.locator.parameters()))

    def test_erroneous_completed_prediction_does_not_drop_valid_actions(self):
        batch = batch_for(self.meta, self.policy)
        locate = self.policy.obs_encoder.locator.forward

        def predict_terminal(*args, **kwargs):
            result = locate(*args, **kwargs)
            # Simulate a mistaken model prediction, never a GT stage input.
            probabilities = torch.zeros_like(result["probabilities"])
            probabilities[:, -1] = 1
            return {**result, "probabilities": probabilities}

        with patch.object(self.policy.obs_encoder.locator, "forward", side_effect=predict_terminal), patch.object(
                self.policy.obs_encoder.lookup.decoder, "forward",
                side_effect=AssertionError("completed lookup was decoded")):
            self.policy(batch)
        report = self.policy.get_training_report()
        self.assertTrue(all(row["runtime_status"] == ["completed", "completed"] for row in report["steps"]))
        self.assertEqual(report["valid_action_steps"], 64)
        self.assertEqual(report["action_steps_without_lookup"], 64)
        self.assertGreater(report["losses"]["action"], 0)

    def test_empty_imitation_mask_skips_diffusion_without_claiming_a_good_loss(self):
        batch = batch_for(self.meta, self.policy)
        batch["steps"] = [replace(step, action=torch.full_like(step.action, float("nan")),
                                  action_valid=torch.zeros_like(step.action_valid)) for step in batch["steps"]]
        with patch.object(self.policy, "diffusion_prediction", side_effect=AssertionError("empty mask forwarded")):
            loss = self.policy(batch)
        report = self.policy.get_training_report()
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(report["valid_action_steps"], 0)
        self.assertTrue(report["action_loss_skipped"])
        self.assertIsNone(report["action_fraction_without_lookup"])

    def test_invalid_action_padding_is_excluded_even_when_runtime_blocks(self):
        self.policy.runtime_config = replace(self.policy.runtime_config, min_quality=1.)
        batch = batch_for(self.meta, self.policy)
        for index, step in enumerate(batch["steps"]):
            valid = step.action_valid.clone()
            valid[:, 3:] = False
            batch["steps"][index] = replace(step, action_valid=valid,
                action=step.action.masked_fill(~valid[..., None], float("nan")), observation_quality=torch.zeros(2))
        loss = self.policy(batch)
        loss.backward()
        report = self.policy.get_training_report()
        self.assertEqual(report["valid_action_steps"], 24)
        self.assertEqual(report["action_steps_without_lookup"], 0)
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in self.policy.parameters()))

    def test_unroll_rejects_discontinuous_or_cross_episode_prompt(self):
        batch = batch_for(self.meta, self.policy)
        batch["steps"][2] = replace(batch["steps"][2], observation_index=torch.tensor([9, 9]))
        with self.assertRaisesRegex(ValueError, "consecutive"):
            self.policy(batch)
        batch = batch_for(self.meta, self.policy)
        with self.assertRaisesRegex(ValueError, "Cross-episode"):
            self.policy({**batch, "prompt_uid": "q0"})

    def test_same_noise_invariance_and_unknown_pair_no_forward(self):
        a = torch.rand(2, self.policy.obs_feature_dim, requires_grad=True)
        b = (a.detach() + .1).requires_grad_()
        action, valid = torch.rand(2, 8, 10), torch.ones(2, 8, dtype=torch.bool)
        with patch.object(self.policy.model, "forward", wraps=self.policy.model.forward) as forward:
            loss = self.policy.invariance_loss(a, b, action, valid, torch.ones(2))
        self.assertEqual(forward.call_count, 2)
        torch.testing.assert_close(forward.call_args_list[0].args[0], forward.call_args_list[1].args[0], rtol=0, atol=0)
        torch.testing.assert_close(forward.call_args_list[0].args[1], forward.call_args_list[1].args[1], rtol=0, atol=0)
        loss.backward()
        self.assertGreater(float(a.grad.abs().sum()), 0)
        self.assertGreater(float(b.grad.abs().sum()), 0)
        with patch.object(self.policy.model, "forward", side_effect=AssertionError("unknown pair forwarded")):
            empty = self.policy.invariance_loss(a, b, action, valid, torch.zeros(2))
        self.assertEqual(float(empty.detach()), 0)

    def test_zero_weight_nan_pair_cannot_poison_unet_gradients(self):
        a = torch.rand(2, self.policy.obs_feature_dim)
        b = a + .1
        a[1] = b[1] = float("nan")
        action = torch.rand(2, 8, 10)
        action[1] = float("nan")
        loss = self.policy.invariance_loss(a, b, action, torch.ones(2, 8, dtype=torch.bool),
                                           torch.tensor([1., 0.]))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in self.policy.parameters()))

    def test_sampled_reference_reaches_evidence_with_real_relative_time(self):
        batch = batch_for(self.meta, self.policy)
        batch["steps"] = [replace(step, observation_time=torch.full((2,), 1. + index * 3., dtype=torch.float64))
                          for index, step in enumerate(batch["steps"])]
        with patch.object(self.policy.obs_encoder.evidence_encoder, "forward",
                          wraps=self.policy.obs_encoder.evidence_encoder.forward) as evidence:
            self.policy(batch)
        for index in range(1, 4):
            tokens, offsets, valid, reference_mask = evidence.call_args_list[index].args
            self.assertAlmostEqual(float(offsets[0, -1]), -.2 - 3. * index, places=5)
            torch.testing.assert_close(tokens[:, -1], batch["steps"][0].comparison_reference.tokens)
            self.assertTrue(valid[:, -1].all())
            self.assertTrue(reference_mask[:, -1].all())
            self.assertTrue((reference_mask.sum(-1) == 1).all())

    def test_recent_reference_is_marked_and_ambiguous_batch_refusal_is_atomic(self):
        encoding = self.policy.encode_training_prompt(prompt_inputs(self.meta))
        context = make_context(encoding)
        offsets = torch.tensor([[-.1, -.05, 0.], [-.1, -.1, 0.]], dtype=torch.float64)
        context = replace(context, history_offsets=offsets)
        runtime = StructuredRuntime(self.policy.runtime_config, training=True)
        for row in range(2):
            runtime.bind_prompt(row, "p", "fixture", state_valid=torch.ones(2, dtype=torch.bool),
                                transition_valid=torch.ones(1, dtype=torch.bool))
            runtime.append_observation(row, observation_index=0, observation_time=0.,
                tokens=context.history_tokens[row, 0], valid=context.history_valid[row, 0])
            runtime.step(row, RuntimeStep(0, torch.tensor([.99, .01]), torch.tensor([-10.]),
                                         torch.ones(1, dtype=torch.bool), 1., True))
        arguments = dict(observation_index=torch.ones(2, dtype=torch.long),
            observation_time=torch.full((2,), .1, dtype=torch.float64), query_valid=torch.ones(2, dtype=torch.bool))
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            self.policy.append_runtime_history(runtime, context, **arguments)
        self.assertEqual([runtime.binding(i)["last_observation_index"] for i in range(2)], [0, 0])
        fixed = replace(context, history_offsets=offsets[0:1].expand(2, -1))
        result = self.policy.append_runtime_history(runtime, fixed, **arguments)
        self.assertEqual(result.reference_mask.tolist(), [[True, False, False], [True, False, False]])
        self.assertEqual(result.history_tokens.shape, fixed.history_tokens.shape)
        snapshot = runtime.attempt_reference(0)
        snapshot["tokens"].zero_()
        self.assertFalse(torch.equal(snapshot["tokens"], runtime.attempt_reference(0)["tokens"]))

    def test_raw_history_to_joint_forward_under_cpu_bfloat16(self):
        raw_steps = []
        for index in range(4):
            obs = make_obs(self.meta)
            history = {
                "history_obs": {k: v[:, None].expand(2, 3, *v.shape[1:]).clone() for k, v in obs.items()},
                "history_pair_valid": torch.ones(2, 3, 2, dtype=torch.bool),
                "history_offsets": torch.tensor([[-.2, -.1, 0.]], dtype=torch.float64).expand(2, -1),
                "history_action_exec": torch.rand(2, 3, 10),
                "history_action_valid": torch.ones(2, 3, dtype=torch.bool),
                "history_action_offsets": torch.tensor([[-.25, -.15, -.05]], dtype=torch.float64).expand(2, -1),
            }
            raw_steps.append({"obs": obs, "history": history, "action": torch.rand(2, 8, 10),
                              "action_valid": torch.ones(2, 8, dtype=torch.bool), "meta": {
                                  "observation_index": torch.full((2,), index + 4, dtype=torch.long),
                                  "action_index": torch.full((2,), index + 5, dtype=torch.long),
                                  "observation_time": torch.full((2,), 1 + .1 * index, dtype=torch.float64),
                                  "query_valid": torch.ones(2, dtype=torch.bool)}})
        batch = {"steps": raw_steps, "prompt": prompt_inputs(self.meta), "prompt_uid": "p",
                 "query_uids": ("q0", "q1"), "query_stride": 1, "model_version": "fixture",
                 "observation_quality": torch.ones(4, 2), "history_sufficient": torch.ones(4, 2, dtype=torch.bool)}
        reference_history = {key: ({name: value[:, :1].clone() for name, value in item.items()}
            if isinstance(item, dict) else item[:, :1].clone())
            for key, item in raw_steps[0]['history'].items()}
        reference_history['history_offsets'].zero_()
        reference_history['history_pair_valid'][1].zero_()
        reference_history['history_action_valid'][1].zero_()
        batch['comparison_reference'] = dict(history=reference_history, source_uids=('q0', 'q1'),
            observation_index=torch.tensor([1, -1]), observation_time=torch.tensor([.3, 0.], dtype=torch.float64),
            valid=torch.tensor([True, False]))
        self.policy.train()
        with torch.autocast("cpu", dtype=torch.bfloat16):
            loss = self.policy(batch)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in self.policy.parameters()))

        # The logical-batch helper must apply native precision to shared prompt
        # encoding as well as to each replayed query forward.
        self.policy.zero_grad(set_to_none=True)
        batch['query_uids'] = ('q0', 'q1')
        for step in batch['steps']:
            step['meta']['source_uids'] = ('q0', 'q1')
        encoding_contexts = []
        original = self.policy.encode_training_prompt

        def encode(prompt):
            encoding_contexts.append(torch.is_autocast_enabled('cpu'))
            return original(prompt)

        with patch.object(self.policy, 'encode_training_prompt', side_effect=encode):
            report = backward_joint_logical_batch(
                self.policy, self.policy, batch, microbatch_size=1,
                autocast=lambda: torch.autocast('cpu', dtype=torch.bfloat16))
        self.assertEqual(encoding_contexts, [True])
        self.assertEqual(report['query_rows'], 2)
        self.assertEqual(report['microbatches'], 2)
        self.assertEqual(report['optimizer_steps_performed'], 0)
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in self.policy.parameters()))
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in self.policy.obs_encoder.lookup.parameters()
                               if p.grad is not None), 0.)

    def test_factory_preserves_native_parameters_and_new_weights_round_trip_with_ema(self):
        _, pair, _ = make_adapter()
        built = build_structured_encoder(
            pair, region_grid=(2, 2), structure_config={"heads": 4, "local_layers": 1, "alternating_pairs": 1},
            evidence_config={"heads": 4, "layers": 1}, verifier_config={"heads": 4, "layers": 1})
        self.assertIs(built.current_encoder, pair.obs_encoder.receding_obs_encoder)
        self.assertIs(built.lookup.decoder, pair.prompt_with_obs_decoder)
        self.assertEqual(built.output_shape(), self.policy.obs_encoder.output_shape())
        ema = EMAModel(self.policy.parameters())
        with torch.no_grad():
            self.policy.obs_encoder.history_features.modality_embedding.weight.add_(1)
        ema.step(self.policy.parameters())
        restored = make_joint()[1]
        restored.load_state_dict(copy.deepcopy(self.policy.state_dict()), strict=True)
        ema.copy_to(restored.parameters())
        target = self.policy.obs_encoder.history_features.modality_embedding.weight
        torch.testing.assert_close(restored.obs_encoder.history_features.modality_embedding.weight, target)

    def test_labels_change_losses_but_not_actor_condition_or_runtime_beta(self):
        batch = batch_for(self.meta, self.policy, supervised=True)
        with patch.object(self.policy.obs_encoder, "condition_from_scores",
                          wraps=self.policy.obs_encoder.condition_from_scores) as conditioning:
            torch.manual_seed(73)
            self.policy(batch)
        before = [call.kwargs["actor_beta"].detach().clone() for call in conditioning.call_args_list]
        old_match = self.policy.get_training_report()["losses"]["match"]
        batch["steps"] = [replace(step, supervision=replace(step.supervision,
                            effect_targets=torch.ones_like(step.supervision.effect_targets)))
                          for step in batch["steps"]]
        with patch.object(self.policy.obs_encoder, "condition_from_scores",
                          wraps=self.policy.obs_encoder.condition_from_scores) as conditioning:
            torch.manual_seed(73)
            self.policy(batch)
        for expected, call in zip(before, conditioning.call_args_list):
            torch.testing.assert_close(call.kwargs["actor_beta"], expected, rtol=0, atol=0)
        self.assertNotEqual(old_match, self.policy.get_training_report()["losses"]["match"])

    def test_later_query_does_not_change_earlier_conditioning(self):
        batch = batch_for(self.meta, self.policy)
        original = self.policy.obs_encoder.condition_from_scores
        first, second = [], []

        def record(destination):
            def call(*args, **kwargs):
                result = original(*args, **kwargs)
                destination.append(result[0].detach().clone())
                return result
            return call

        with patch.object(self.policy.obs_encoder, "condition_from_scores", side_effect=record(first)):
            torch.manual_seed(63)
            self.policy(batch)
        last = batch["steps"][-1]
        batch["steps"][-1] = replace(last, obs={k: v + 5 for k, v in last.obs.items()},
                                     context=replace(last.context, history_tokens=last.context.history_tokens + 3),
                                     action=last.action + 4)
        with patch.object(self.policy.obs_encoder, "condition_from_scores", side_effect=record(second)):
            torch.manual_seed(63)
            self.policy(batch)
        for expected, actual in zip(first[:3], second[:3]):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def render_scored_attempt_evidence(output_directory):
    """Actual small-model trace; synthetic quality inputs, no physical labels."""
    import hashlib
    import json
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    torch.set_num_threads(2)
    traces = {}
    for label, known in (('synthetic_known_quality', True), ('current_unknown_quality_sentinels', False)):
        torch.manual_seed(49)
        requests = []
        meta, policy = make_joint(supervision_mode='privileged_diagnostic',
                                  loss_supervision_provider=lambda request: requests.append(request))
        policy.runtime_config = replace(policy.runtime_config, min_quality=1.)
        batch = batch_for(meta, policy)
        if not known:
            batch['steps'] = [replace(step, observation_quality=torch.zeros(2),
                                     history_sufficient=torch.zeros(2, dtype=torch.bool))
                              for step in batch['steps']]
        batch['adapter_diagnostics'] = dict(role='train', time_contract_sha256='e' * 64)
        with torch.no_grad():
            loss = policy(batch)
        report = policy.get_training_report()
        traces[label] = dict(loss=float(loss),
            requests=[dict(observation_indices=r.observation_indices, query_windows=r.query_windows,
                           attempt_references=[None if x is None else vars(x) for x in r.attempt_references])
                      for r in requests],
            runtime_status=[r['runtime_status'] for r in report['steps']],
            action_fraction_without_lookup=report['action_fraction_without_lookup'],
            match_support=sum(r['supervision_weight_sums']['match'] for r in report['steps']))
    receipt = dict(scope='CPU small real joint policy; synthetic observations and explicit quality inputs',
                   traces=traces, cuda_used=False, optimizer_updates=0,
                   physical_labels_generated=False, quality_calibrated=False,
                   learned_task_success=False,
                   test_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    output = Path(output_directory)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'receipt.json').write_text(json.dumps(receipt, indent=2, allow_nan=False) + '\n')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for label, trace in traces.items():
        references = [r['attempt_references'][0] for r in trace['requests']]
        axes[0].plot(range(4), [float('nan') if r is None else r['observation_time'] for r in references],
                     marker='o', label=label)
        axes[1].plot(range(4), [sum(r is not None for r in q['attempt_references'])
                               for q in trace['requests']], marker='o', label=label)
    axes[0].plot(range(4), [q['query_windows'][0][1]
                          for q in traces['synthetic_known_quality']['requests']],
                 '--', color='black', label='actual query clock')
    axes[0].set(title='Scored reference predates runtime advancement', ylabel='Source seconds')
    axes[1].set(title='Unknown quality yields no scored attempt anchor', ylabel='Rows with real reference',
                yticks=(0, 1, 2))
    for axis in axes:
        axis.set(xlabel='Contiguous query step', xticks=(0, 1, 2, 3))
        axis.grid(alpha=.2)
        axis.legend(fontsize=7)
    fig.suptitle('Engineering trace only; no quality calibration, physical supervision or task success')
    fig.tight_layout()
    fig.savefig(output / 'scored_attempt_trace.png', dpi=130)
    plt.close(fig)
    return receipt


if __name__ == "__main__":
    unittest.main()
