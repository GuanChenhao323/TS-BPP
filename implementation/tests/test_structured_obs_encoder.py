"""CPU engineering contracts: real native BPP/timm/diffusion, random weights.

No checkpoint, dataset, network request, environment rollout, or weak labels are
used. Small width/image sizes keep these interface tests inexpensive.
"""

from dataclasses import replace
import unittest
from unittest.mock import patch

import timm
import torch
from diffusers import DDPMScheduler

from behavior_prompting.train_network.model.common.normalizer import Normalizer, SingleFieldLinearNormalizer
from behavior_prompting.train_network.model.prompt.prompt_obs_encoder import PairPromptObsEncoder, PairPromptTransformerTokenizer
from behavior_prompting.train_network.model.vision.transformer_obs_encoder import TransformerObsEncoder
from behavior_prompting.train_network.policy.diffusion_unet_policy import DiffusionUnetPolicy
from behavior_prompting.train_network.utils.training_utils import validate_optimizer_parameters
from tsbpp.evidence import ExecutionEvidenceEncoder, PromptEffectVerifier, PromptStateLocator
from tsbpp.prompt_structure import OrderedPromptStructureEncoder, StructureEncoding
from tsbpp.prompt_tokenizer import LocalPromptTokenizer
from tsbpp.structured_obs_encoder import (
    InvalidStructuredRows, PromptCacheKey, StructuredContext,
    StructuredDiffusionPolicy, StructuredObsEncoder,
)
from tsbpp.types import PromptStructure, TokenType


def make_native(dim=32, *, use_attention_sink=False):
    meta = {
        "obs": {
            "agentview_rgb": {"shape": [3, 16, 16], "type": "rgb", "prompt_type": "observation", "horizon": 2},
            "eye_in_hand_rgb": {"shape": [3, 16, 16], "type": "rgb", "prompt_type": "observation", "horizon": 2},
            "ee_pos": {"shape": [3], "type": "low_dim", "prompt_type": "proprioception", "horizon": 2},
            "ee_ori": {"shape": [6], "type": "low_dim", "prompt_type": "proprioception", "horizon": 2},
            "gripper_states": {"shape": [2], "type": "low_dim", "prompt_type": "proprioception", "horizon": 2},
        },
        "action": {"shape": [10], "horizon": 8},
        "prompt_chunk_n_actions": 2, "max_sequence_length": 12,
    }
    original = timm.create_model

    def tiny_clip(**kwargs):
        assert kwargs["pretrained"] is False
        return original(**kwargs, img_size=16, patch_size=4, depth=1, embed_dim=32, num_heads=4)

    # Retain real timm initialization. The original BPP additional initializer
    # does not support Conv2d when pretrained=False; no upstream edit is made.
    with patch("behavior_prompting.train_network.model.vision.transformer_obs_encoder.timm.create_model",
               side_effect=tiny_clip), patch.object(TransformerObsEncoder, "init_weights", return_value=None):
        visual = TransformerObsEncoder(meta, pretrained=False, n_emb=dim, feature_aggregation="cls",
                                        share_rgb_model=False, concat_time_dimension=False)
    native_tokenizer = PairPromptTransformerTokenizer(meta, visual, dim, False, merge_prompt_tokens="none")
    pair = PairPromptObsEncoder(meta, native_tokenizer, flatten_output=True, n_emb=dim,
                                prompt_with_obs_decoder_n_head=4, prompt_with_obs_decoder_n_layer=1,
                                p_drop_attn=0, use_attention_sink=use_attention_sink)
    return meta, pair


def make_adapter(dim=32, *, use_attention_sink=False):
    meta, pair = make_native(dim, use_attention_sink=use_attention_sink)
    tokenizer = LocalPromptTokenizer(pair.obs_encoder.receding_obs_encoder, meta,
                                     region_grid=(2, 2), hidden_dim=24)
    structure = OrderedPromptStructureEncoder(dim, heads=4, local_layers=1, alternating_pairs=1,
                                               boundary_threshold=1.0)
    adapter = StructuredObsEncoder(pair, tokenizer, structure,
                                    ExecutionEvidenceEncoder(dim, heads=4, layers=1),
                                    PromptStateLocator(dim, hidden=24),
                                    PromptEffectVerifier(dim, heads=4, layers=1, hidden=24))
    return meta, pair, adapter


def make_encoding(batch=1, dim=32, stages=2):
    states = torch.randn(batch, stages + 1, dim, requires_grad=True)
    transitions = torch.randn(batch, stages, 8, dim, requires_grad=True)
    memory, types, ids = [], [], []
    for i in range(stages):
        memory.extend((states[:, i:i + 1], transitions[:, i]))
        types.extend([0] + [1] * 8)
        ids.extend([-1] + [i] * 8)
    memory.append(states[:, -1:])
    types.append(0)
    ids.append(-1)
    memory = torch.cat(memory, dim=1)
    structure = PromptStructure(memory, torch.tensor([types]).expand(batch, -1),
                                torch.tensor([ids]).expand(batch, -1),
                                torch.zeros(memory.shape[:2], dtype=torch.bool), states, transitions)
    return StructureEncoding(structure, {"state_valid": torch.ones(batch, stages + 1, dtype=torch.bool),
                                         "transition_valid": torch.ones(batch, stages, dtype=torch.bool)})


def make_context(encoding, batch=2, dim=32):
    return StructuredContext(torch.randn(batch, 3, 5, dim, requires_grad=True),
                             torch.tensor([[-.2, -.1, 0.]]).expand(batch, -1),
                             torch.ones(batch, 3, 5, dtype=torch.bool),
                             torch.ones(batch, dtype=torch.bool),
                             torch.zeros(batch, 3, dtype=torch.bool), encoding=encoding)


def make_obs(meta, batch=2):
    return {key: torch.rand(batch, 2, *spec["shape"]) for key, spec in meta["obs"].items()}


def make_normalizer(meta, affine=False):
    normalizer = Normalizer()
    for key in [*meta["obs"], "action"]:
        field = SingleFieldLinearNormalizer.create_identity()
        if affine and not key.endswith("rgb"):
            field.params_dict["scale"].data.fill_(2.)
            field.params_dict["offset"].data.fill_(.3)
        normalizer[key] = field
        normalizer.prompt_normalizer[key] = field
    return normalizer


def make_policy(meta, adapter):
    return StructuredDiffusionPolicy(meta, DDPMScheduler(num_train_timesteps=4, clip_sample=False),
                                     adapter, num_inference_steps=2, diffusion_step_embed_dim=16,
                                     down_dims=(16, 32), n_groups=4, input_pertub=0)


def make_prompt(meta):
    keys = list(meta["obs"])
    return {
        "obs": {key: torch.rand(1, 2, *meta["obs"][key]["shape"]) for key in keys},
        "action": torch.rand(1, 2, 2, 10),
        "metadata": {"tsbpp": {
            "cache_key": PromptCacheKey("demo-real", "weights-1", "normalizer-1", "2x2"),
            "action_valid": torch.ones(1, 2, 2, dtype=torch.bool),
            "chunk_valid": torch.ones(1, 2, dtype=torch.bool),
            "action_times": torch.tensor([[[0., .1], [.2, .3]]], dtype=torch.float64),
            "obs_times": {key: torch.tensor([[0., .2]], dtype=torch.float64) for key in keys},
            "terminal_obs": {key: torch.rand(1, *meta["obs"][key]["shape"]) for key in keys},
            "terminal_time": torch.tensor([.4], dtype=torch.float64),
        }},
    }


class StructuredObsEncoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(49)
        self.meta, self.pair, self.adapter = make_adapter()
        self.adapter.eval()
        self.obs = make_obs(self.meta)
        self.context = make_context(make_encoding())

    def test_native_current_decoder_position_identity_shape_and_order(self):
        self.assertIs(self.adapter.current_encoder, self.pair.obs_encoder.receding_obs_encoder)
        self.assertIs(self.adapter.lookup.decoder, self.pair.prompt_with_obs_decoder)
        self.assertIs(self.adapter.query_position, self.pair.prompt_current_obs_pos_emb)
        native_shape = self.pair.output_shape()
        with patch.object(self.adapter, "forward", side_effect=AssertionError("shape probe forwarded")):
            self.assertEqual(self.adapter.output_shape(), tuple(native_shape))
        output, meta = self.adapter(self.obs, context=self.context, need_weights=True)
        native_current, receding = self.pair.obs_encoder(self.obs)
        lookup = self.adapter.lookup(native_current, self.context.encoding.structure, meta["beta"],
                                      query_position=self.pair.prompt_current_obs_pos_emb)
        torch.testing.assert_close(output, torch.cat((receding, lookup.tokens), 1).flatten(1), rtol=0, atol=0)
        self.assertEqual(output.shape, (2, 20 * 32))
        self.assertTrue(meta["valid_rows"].all())

    def test_only_explicitly_ignored_native_fields_are_discarded(self):
        self.adapter.ignored_keys = {"task_language", "goal_image"}
        expected, _ = self.adapter(self.obs, context=self.context)
        with_ignored = {**self.obs, "task_language": torch.ones(2, 1, 77, dtype=torch.long),
                        "goal_image": torch.full((2, 1, 3, 16, 16), float("nan"))}
        actual, _ = self.adapter(with_ignored, context=self.context)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "declared native"):
            self.adapter({**self.obs, "oracle_stage": torch.ones(2)}, context=self.context)

    def test_real_libero_768_native_output_shape_without_dummy_adapter_forward(self):
        # Actual full output width, still small random visual backbone and one
        # decoder layer; this verifies the 2*10*768 native diffusion contract.
        meta, pair, adapter = make_adapter(dim=768, use_attention_sink=True)
        adapter.eval()
        self.assertEqual(tuple(pair.output_shape()), (1, 15360))
        with patch.object(adapter, "forward", side_effect=AssertionError("must not run")):
            self.assertEqual(adapter.output_shape(), (1, 15360))

    def test_native_sinks_shared_neutral_and_attention_columns_preserved(self):
        _, pair, adapter = make_adapter(use_attention_sink=True)
        adapter.eval()
        self.assertIs(adapter.attention_sink_tokens, pair.attention_sink_tokens)
        self.assertIs(adapter.lookup.decoder, pair.prompt_with_obs_decoder)
        before = pair.attention_sink_tokens.detach().clone()
        n_sinks = pair.num_attention_sink_tokens
        for prompt_batch in (1, 2):
            context = make_context(make_encoding(batch=prompt_batch))
            original = context.encoding.structure
            memory_before = original.memory.detach().clone()
            for average in (False, True):
                with self.subTest(prompt_batch=prompt_batch, average=average):
                    decoder = pair.prompt_with_obs_decoder
                    with patch.object(decoder, "forward", wraps=decoder.forward) as called:
                        output, metadata = adapter(self.obs, context=context, need_weights=True,
                                                   average_attn_weights=average)
                    args = called.call_args.kwargs
                    self.assertEqual(args["memory"].shape, (2, n_sinks + original.memory.shape[1], 32))
                    torch.testing.assert_close(args["memory"][:, :n_sinks], before.expand(2, -1, -1))
                    self.assertTrue((args["memory_mask"][..., :n_sinks] == 0).all())
                    state_columns = original.token_type[0] == TokenType.STATE
                    self.assertTrue((args["memory_mask"][..., n_sinks:][..., state_columns] == 0).all())
                    transition_columns = original.token_type[0] == TokenType.TRANSITION
                    self.assertTrue((args["memory_mask"][..., n_sinks:][..., transition_columns] < 0).all())
                    # Reuse the actual native decoder, not a substitute attention implementation.
                    expected, full_weights = decoder(**args)
                    current, _ = adapter.current_encoder(self.obs, rgb_keys=adapter.current_rgb_keys,
                                                         low_dim_keys=adapter.current_low_dim_keys)
                    current = current.reshape(2, adapter.current_token_count, 32)
                    torch.testing.assert_close(output, torch.cat((current, expected), 1).flatten(1), rtol=0, atol=0)
                    prompt_weights = metadata["prompt_with_obs_transfomer_attention_weights"]
                    sink_weights = metadata["attention_sink_weights"]
                    self.assertEqual(prompt_weights.shape[-1], original.memory.shape[1])
                    torch.testing.assert_close(prompt_weights, full_weights[..., n_sinks:], rtol=0, atol=0)
                    torch.testing.assert_close(sink_weights, full_weights[..., :n_sinks], rtol=0, atol=0)
                    torch.testing.assert_close(prompt_weights.sum(-1) + sink_weights.sum(-1),
                                               torch.ones_like(sink_weights.sum(-1)))
                    torch.testing.assert_close(original.memory, memory_before, rtol=0, atol=0)
        output.square().mean().backward()
        self.assertGreater(float(pair.attention_sink_tokens.grad.abs().sum()), 0)
        self.assertGreater(float(pair.prompt_current_obs_pos_emb.grad.abs().sum()), 0)
        self.assertTrue(any(p.grad is not None and bool((p.grad != 0).any())
                            for p in pair.prompt_with_obs_decoder.parameters()))
        torch.testing.assert_close(pair.attention_sink_tokens, before, rtol=0, atol=0)

    def test_sink_optimizer_identity_exact_coverage_and_native_zero_decay(self):
        meta, pair, adapter = make_adapter(use_attention_sink=True)
        policy = make_policy(meta, adapter)
        optimizer = policy.get_optimizer(lr=1e-3, weight_decay=.01)
        validate_optimizer_parameters(optimizer, policy)
        grouped = [p for group in optimizer.param_groups for p in group["params"]]
        self.assertEqual(len(grouped), len({id(p) for p in grouped}))
        self.assertEqual({id(p) for p in grouped if p.requires_grad},
                         {id(p) for p in policy.parameters() if p.requires_grad})
        self.assertTrue({id(p) for p in grouped} <= {id(p) for p in policy.parameters()})
        sink_groups = [group for group in optimizer.param_groups
                       if any(p is pair.attention_sink_tokens for p in group["params"])]
        self.assertEqual(len(sink_groups), 1)
        self.assertEqual(sink_groups[0]["lr"], 1e-3)
        self.assertEqual(sink_groups[0]["weight_decay"], 0)

    def test_sink_padding_and_invalid_transition_rows_cannot_run_diffusion(self):
        meta, pair, adapter = make_adapter(use_attention_sink=True)
        adapter.eval()
        encoding = make_encoding(batch=2)
        encoding.structure.memory_key_padding_mask[:, 2] = True
        context = make_context(encoding)
        expected, _ = adapter(self.obs, context=context)
        encoding.structure.memory = encoding.structure.memory.clone()
        encoding.structure.memory[:, 2] = float("nan")
        actual, metadata = adapter(self.obs, context=context, need_weights=True)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertTrue((metadata["prompt_with_obs_transfomer_attention_weights"][..., 2] == 0).all())
        self.assertTrue(torch.isfinite(metadata["attention_sink_weights"]).all())
        augmented = adapter._prepend_native_sinks(encoding.structure)
        n_sinks = pair.num_attention_sink_tokens
        self.assertTrue((augmented.token_type[:, :n_sinks] == TokenType.SINK).all())
        self.assertTrue((augmented.token_transition_id[:, :n_sinks] == -1).all())
        self.assertFalse(augmented.memory_key_padding_mask[:, :n_sinks].any())
        self.assertIs(augmented.states, encoding.structure.states)
        self.assertIs(augmented.transition_tokens, encoding.structure.transition_tokens)
        policy = make_policy(meta, adapter)
        policy.set_normalizer(make_normalizer(meta))
        policy.eval()
        for valid in ([True, False], [False, False]):
            with self.subTest(valid=valid):
                encoding.diagnostics["transition_valid"][:] = torch.tensor(valid)[:, None]
                _, metadata = adapter(self.obs, context=context, need_weights=True)
                self.assertEqual(metadata["valid_rows"].tolist(), valid)
                invalid = ~torch.tensor(valid)
                self.assertTrue((metadata["attention_sink_weights"][:, invalid] == 0).all())
                self.assertTrue((metadata["prompt_with_obs_transfomer_attention_weights"][:, invalid] == 0).all())
                with patch.object(policy.model, "forward", side_effect=AssertionError("UNet must not run")) as model:
                    with self.assertRaises(InvalidStructuredRows) as error:
                        policy.predict_action(self.obs, tsbpp_context=context, need_weights=True)
                    self.assertEqual(error.exception.valid_rows.tolist(), valid)
                    with self.assertRaises(InvalidStructuredRows):
                        policy.compute_loss({"obs": self.obs, "action": torch.rand(2, 8, 10),
                                             "tsbpp_context": context})
                    model.assert_not_called()

    def test_actor_beta_detached_but_explicit_fusion_and_aux_diagnostics_differentiable(self):
        prior = torch.tensor([[.8, .15, .05], [.7, .2, .1]], requires_grad=True)
        context = replace(self.context, prior_belief=prior,
                          effect_eligible=torch.tensor([[True, False], [True, False]]))
        output, metadata = self.adapter(self.obs, context=context)
        output.square().mean().backward(retain_graph=True)
        self.assertIsNone(prior.grad)
        self.assertIsNone(context.history_tokens.grad)
        self.assertTrue(all(p.grad is None for p in self.adapter.locator.parameters()))
        self.assertTrue(all(p.grad is None for p in self.adapter.verifier.parameters()))
        self.assertGreater(float(self.adapter.query_position.grad.abs().sum()), 0)
        self.assertGreater(float(context.encoding.structure.transition_tokens.grad.abs().sum()), 0)
        aux = metadata["locator_logits"].square().mean() + metadata["effect_logits"].square().mean()
        aux = aux + (metadata["belief"] * torch.arange(3)).sum()
        aux.backward()
        self.assertGreater(float(prior.grad.abs().sum()), 0)
        self.assertGreater(float(context.history_tokens.grad.abs().sum()), 0)
        for module in (self.adapter.evidence_encoder, self.adapter.locator, self.adapter.verifier):
            self.assertTrue(any(p.grad is not None and bool((p.grad != 0).any()) for p in module.parameters()))

    def test_optimizer_covers_new_modules_once_and_native_groups_keep_lr(self):
        self.adapter.current_encoder.pretrained = True
        policy = make_policy(self.meta, self.adapter)
        optimizer = policy.get_optimizer(lr=1e-3, weight_decay=.01)
        # Run the actual upstream validator before attaching frozen normalizer
        # statistics, as it does not distinguish frozen normalizer parameters.
        validate_optimizer_parameters(optimizer, policy)
        grouped = [p for group in optimizer.param_groups for p in group["params"]]
        self.assertEqual(len(grouped), len({id(p) for p in grouped}))
        self.assertEqual({id(p) for p in grouped if p.requires_grad},
                         {id(p) for p in policy.parameters() if p.requires_grad})
        parameter_ids = {id(p) for p in policy.parameters()}
        self.assertFalse({id(p) for p in grouped} - parameter_ids)
        self.assertNotIn(id(self.pair.prompt_pos_emb), parameter_ids)
        self.assertNotIn(id(self.pair.obs_encoder.action_proj.fc1.weight), parameter_ids)
        backbone = next(iter(self.adapter.current_encoder.key_model_map.parameters()))
        group = next(group for group in optimizer.param_groups if any(p is backbone for p in group["params"]))
        self.assertEqual(group["lr"], 1e-4)
        self.assertEqual(group["weight_decay"], 0)
        for module in (self.adapter.tokenizer, self.adapter.structure_encoder,
                       self.adapter.evidence_encoder, self.adapter.locator, self.adapter.verifier,
                       self.adapter.progress_encoder, self.adapter.progress_encoder.content_decoder):
            self.assertTrue({id(p) for p in module.parameters()} <= {id(p) for p in grouped})
        # CRPA state/content parameters are ordinary NEW parameters at the main
        # learning rate, never silently left out of AdamW or EMA.
        for parameter in self.adapter.progress_encoder.parameters():
            groups = [group for group in optimizer.param_groups
                      if any(p is parameter for p in group["params"])]
            self.assertEqual(len(groups), 1)
            self.assertEqual(groups[0]["lr"], 1e-3)

    def test_original_scalar_diffusion_loss_unchanged_and_native_prediction_smoke(self):
        policy = make_policy(self.meta, self.adapter)
        policy.set_normalizer(make_normalizer(self.meta))
        policy.eval()
        batch = {"obs": self.obs, "action": torch.rand(2, 8, 10)}
        torch.manual_seed(10)
        with self.adapter.use_context(self.context):
            expected = DiffusionUnetPolicy.compute_loss(policy, batch)
        torch.manual_seed(10)
        actual = policy({**batch, "tsbpp_context": self.context})
        self.assertEqual(actual.ndim, 0)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        actual.backward()
        self.assertTrue(any(p.grad is not None for p in policy.model.parameters()))
        self.assertIsNone(self.adapter._call_context)
        result = policy.predict_action(self.obs, tsbpp_context=self.context)
        self.assertEqual(set(result), {"action", "action_pred", "obs_encoder_metadata"})
        self.assertEqual(result["action"].shape, (2, 8, 10))
        self.assertTrue(all(isinstance(value, torch.Tensor) for value in result["obs_encoder_metadata"].values()))

    def test_invalid_and_mixed_rows_stop_entire_batch_before_unet(self):
        policy = make_policy(self.meta, self.adapter)
        policy.set_normalizer(make_normalizer(self.meta))
        policy.eval()
        for valid in ([False, False], [True, False]):
            with self.subTest(valid=valid):
                context = replace(self.context, active_mask=torch.tensor(valid))
                with patch.object(policy.model, "forward", side_effect=AssertionError("UNet must not run")) as model:
                    with self.assertRaises(InvalidStructuredRows) as error:
                        policy.predict_action(self.obs, tsbpp_context=context)
                    self.assertEqual(error.exception.valid_rows.tolist(), valid)
                    model.assert_not_called()
                    with self.assertRaises(InvalidStructuredRows):
                        policy.compute_loss({"obs": self.obs, "action": torch.rand(2, 8, 10),
                                             "tsbpp_context": context})
                    model.assert_not_called()
                self.assertIsNone(self.adapter._call_context)
        self.context.encoding.diagnostics["transition_valid"].zero_()
        _, metadata = self.adapter(self.obs, context=self.context)
        self.assertFalse(metadata["valid_rows"].any())

    def test_missing_future_or_unaccounted_history_and_eligibility_rejected(self):
        with self.assertRaisesRegex(ValueError, "explicit StructuredContext"):
            self.adapter(self.obs)
        with self.assertRaisesRegex(ValueError, "observed offsets"):
            self.adapter(self.obs, context=replace(self.context, history_offsets=torch.ones(2, 3)))
        with self.assertRaisesRegex(ValueError, "supplied together"):
            self.adapter(self.obs, context=replace(self.context, prior_belief=torch.ones(2, 3)))
        with self.assertRaisesRegex(ValueError, "at most one"):
            self.adapter(self.obs, context=replace(self.context, prior_belief=torch.ones(2, 3),
                                                   effect_eligible=torch.ones(2, 2, dtype=torch.bool)))
        _, meta = self.adapter(self.obs, context=replace(self.context,
                                  history_valid=torch.zeros_like(self.context.history_valid)))
        self.assertFalse(meta["valid_rows"].any())
        with self.adapter.use_context(self.context):
            with self.assertRaisesRegex(RuntimeError, "nested or concurrent"):
                with self.adapter.use_context(self.context):
                    pass

    def test_prompt_terminal_normalized_once_real_times_retained_and_cache_reset(self):
        policy = make_policy(self.meta, self.adapter)
        normalizer = make_normalizer(self.meta, affine=True)
        policy.set_normalizer(normalizer)
        policy.eval()
        prompt = make_prompt(self.meta)
        captured = []
        original = self.adapter.encode_prompt

        def record(inputs):
            captured.append(inputs)
            return original(inputs)

        with patch.object(self.adapter, "encode_prompt", side_effect=record):
            policy.prompt(prompt)
        for key, value in prompt["obs"].items():
            torch.testing.assert_close(captured[0]["chunk_obs"][key], normalizer.prompt_normalizer[key].normalize(value)[0])
            terminal = prompt["metadata"]["tsbpp"]["terminal_obs"][key]
            torch.testing.assert_close(captured[0]["terminal_obs"][key], normalizer.prompt_normalizer[key].normalize(terminal)[0])
        torch.testing.assert_close(captured[0]["actions"], normalizer.prompt_normalizer["action"].normalize(prompt["action"])[0])
        self.assertEqual(captured[0]["terminal_time"].item(), .4)
        self.assertEqual(captured[0]["terminal_time"].dtype, torch.float64)
        key = prompt["metadata"]["tsbpp"]["cache_key"]
        context = replace(self.context, encoding=None, cache_key=key)
        self.assertTrue(policy.predict_action(self.obs, tsbpp_context=context)["obs_encoder_metadata"]["valid_rows"].all())
        with self.assertRaisesRegex(ValueError, "matching versioned"):
            policy.predict_action(self.obs, tsbpp_context=replace(context, cache_key=replace(key, model_version="changed")))
        policy.reset(action_exec_horizon=12)
        self.assertIsNone(self.adapter._cache)
        policy.prompt(prompt)
        policy.set_normalizer(normalizer)
        self.assertIsNone(self.adapter._cache)
        policy.prompt(prompt)
        policy.load_state_dict(policy.state_dict())
        self.assertIsNone(self.adapter._cache)
        policy.prompt(prompt)
        policy.to(dtype=torch.float32)
        self.assertIsNone(self.adapter._cache)
        policy.prompt(prompt)
        policy.train()
        self.assertIsNone(self.adapter._cache)
        with self.assertRaisesRegex(ValueError, "fresh differentiable"):
            policy.predict_action(self.obs, tsbpp_context=context)

    def test_end_to_end_explicit_tokenizer_structure_actor_gradient_and_fresh_training(self):
        prompt = make_prompt(self.meta)
        sidecar = prompt["metadata"]["tsbpp"]
        inputs = dict(chunk_obs={k: v[0] for k, v in prompt["obs"].items()}, actions=prompt["action"][0],
                      obs_times={k: v[0] for k, v in sidecar["obs_times"].items()},
                      terminal_obs={k: v[0] for k, v in sidecar["terminal_obs"].items()},
                      **{k: sidecar[k][0] for k in ("action_valid", "chunk_valid", "action_times", "terminal_time")})
        encoding = self.adapter.encode_prompt(inputs)
        context = replace(self.context, encoding=encoding)
        output, _ = self.adapter(self.obs, context=context)
        output.square().mean().backward()
        self.assertTrue(any(p.grad is not None and bool((p.grad != 0).any())
                            for p in self.adapter.tokenizer.action_mlp.parameters()))
        self.assertTrue(any(p.grad is not None and bool((p.grad != 0).any())
                            for p in self.adapter.structure_encoder.selector.parameters()))
        self.assertTrue(any(p.grad is not None for p in self.adapter.current_encoder.key_model_map.parameters()))
        self.assertTrue(all(p.grad is None for p in self.adapter.structure_encoder.boundary_head.parameters()))
        self.assertTrue(all(p.grad is None for p in self.adapter.locator.parameters()))


if __name__ == "__main__":
    unittest.main()
