"""Offline CPU contracts against BPP's actual encoder and a real timm ViT.

The CLIP architecture is randomly initialized and reduced in width/depth/image
size for testing. No model is downloaded and no pretrained parity is claimed.
"""

import copy
import unittest
from unittest.mock import patch

import timm
import torch
from torch import nn

from behavior_prompting.train_network.model.vision.transformer_obs_encoder import TransformerObsEncoder
from tsbpp.prompt_tokenizer import LocalPromptTokenizer, PromptModality


def shape_meta():
    return {
        "obs": {
            "agentview_rgb": {"shape": [3, 32, 32], "type": "rgb", "prompt_type": "observation"},
            "eye_in_hand_rgb": {"shape": [3, 32, 32], "type": "rgb", "prompt_type": "observation"},
            "ee_pos": {"shape": [3], "type": "low_dim", "prompt_type": "proprioception"},
            "ee_ori": {"shape": [6], "type": "low_dim", "prompt_type": "proprioception"},
            "gripper_states": {"shape": [2], "type": "low_dim", "prompt_type": "proprioception"},
            "task_language": {"shape": [77], "type": "low_dim", "prompt_type": "ignore", "ignore_by_policy": True},
        },
        "action": {"shape": [10]},
        "prompt_chunk_n_actions": 3,
    }


def make_encoder(n_emb=32):
    original_factory = timm.create_model

    def tiny_clip(**kwargs):
        assert not kwargs["pretrained"]
        return original_factory(**kwargs, img_size=32, patch_size=4, depth=2,
                                embed_dim=32, num_heads=4)

    # BPP's extra random initializer rejects Conv2d for pretrained=False.
    # Retain timm's real random initialization without changing upstream code;
    # production pretrained=True already skips that extra initializer.
    with patch("behavior_prompting.train_network.model.vision.transformer_obs_encoder.timm.create_model",
               side_effect=tiny_clip), patch.object(TransformerObsEncoder, "init_weights", return_value=None):
        return TransformerObsEncoder(shape_meta(), pretrained=False, n_emb=n_emb,
                                     feature_aggregation="cls", share_rgb_model=False,
                                     use_vision_norm=True, concat_time_dimension=False)


def make_inputs(tokenizer, *, poison=True):
    obs = {key: torch.rand(3, *tokenizer.obs_shapes[key]) for key in tokenizer.obs_keys}
    actions = torch.zeros(3, 3, 10)  # Zero is a legitimate valid action.
    valid = torch.tensor([[True, False, True], [True, True, True], [False, True, False]])
    chunks = torch.tensor([True, False, True])
    times = torch.tensor([[0., 1., 2.], [3., 4., 5.], [6., 7., 8.]], dtype=torch.float64)
    obs_times = {key: torch.tensor([0., 3., 6.], dtype=torch.float64) for key in tokenizer.obs_keys}
    if poison:
        actions[~(valid & chunks[:, None])] = float("nan")
        times[~(valid & chunks[:, None])] = float("nan")
        for key in obs:
            obs[key][1] = float("nan")
            obs_times[key][1] = float("nan")
    return dict(chunk_obs=obs, actions=actions, action_valid=valid, chunk_valid=chunks,
                obs_times=obs_times, action_times=times,
                terminal_obs={key: torch.rand(*tokenizer.obs_shapes[key]) for key in tokenizer.obs_keys},
                terminal_time=torch.tensor(10., dtype=torch.float64))


class AddConstant(nn.Module):
    def __init__(self, value):
        super().__init__()
        self.value = value
        self.batch_sizes = []

    def forward(self, images):
        self.batch_sizes.append(len(images))
        return images + self.value


class PromptTokenizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def setUp(self):
        torch.manual_seed(127)
        self.native = make_encoder()
        self.tokenizer = LocalPromptTokenizer(self.native, shape_meta(), hidden_dim=24).eval()

    def native_cls(self, key, frames):
        result, _ = self.native({key: frames.unsqueeze(0)}, rgb_keys=[key], low_dim_keys=[], is_prompt=True)
        return result[0, :, 0]

    def test_strict_parameter_sharing_without_reinitialization(self):
        before = {name: value.clone() for name, value in self.native.state_dict().items()}
        another = LocalPromptTokenizer(self.native, shape_meta(), hidden_dim=24)
        self.assertIs(another.shared_obs_encoder, self.native)
        for key in another.rgb_keys:
            self.assertIs(another.shared_obs_encoder.key_model_map[key], self.native.key_model_map[key])
            self.assertIs(another.shared_obs_encoder.key_projection_map[key], self.native.key_projection_map[key])
        # Native separate-camera settings are preserved, not collapsed to one camera.
        self.assertIsNot(self.native.key_model_map[another.rgb_keys[0]], self.native.key_model_map[another.rgb_keys[1]])
        for name, value in self.native.state_dict().items():
            torch.testing.assert_close(value, before[name], rtol=0, atol=0)
        native_ids = {id(p) for p in self.native.parameters()}
        new_ids = {id(p) for p in another.new_parameters()}
        self.assertTrue(new_ids)
        self.assertFalse(native_ids & new_ids)
        self.assertEqual({id(p) for p in another.parameters()}, native_ids | new_ids)

    def test_native_cls_bitwise_equal_and_current_observation_unchanged(self):
        with torch.no_grad():
            for key in self.tokenizer.rgb_keys:
                frames = torch.rand(3, 3, 32, 32)
                before = self.native_cls(key, frames)
                encoded = self.tokenizer.encode_camera(key, frames)
                torch.testing.assert_close(encoded[:, 0], before, rtol=0, atol=0)
                self.tokenizer(**make_inputs(self.tokenizer))
                torch.testing.assert_close(self.native_cls(key, frames), before, rtol=0, atol=0)

    def test_native_projection_cls_parity(self):
        self.native = make_encoder(n_emb=48).eval()
        tokenizer = LocalPromptTokenizer(self.native, shape_meta(), hidden_dim=24).eval()
        frames = torch.rand(2, 3, 32, 32)
        for key in tokenizer.rgb_keys:
            torch.testing.assert_close(tokenizer.encode_camera(key, frames)[:, 0],
                                       self.native_cls(key, frames), rtol=0, atol=0)
            self.assertIs(tokenizer.shared_obs_encoder.key_projection_map[key], self.native.key_projection_map[key])

    def test_source_ids_preserve_asynchronous_cameras_and_all_frame_regions(self):
        inputs = make_inputs(self.tokenizer)
        other_camera = self.tokenizer.rgb_keys[1]
        inputs["obs_times"][other_camera] = inputs["obs_times"][other_camera] + .02
        result = self.tokenizer(**inputs)
        self.assertEqual(result.source_names, self.tokenizer.obs_keys)
        for chunk, modes, times, sources in zip(result.chunks, result.modality_ids,
                                                result.token_times, result.source_ids):
            self.assertEqual(sources.shape, chunk.shape[:1])
            self.assertTrue((sources[modes == PromptModality.ACTION] == -1).all())
            for source, key in enumerate(result.source_names):
                expected_count = 17 if key in self.tokenizer.rgb_keys else 1
                self.assertEqual(int((sources == source).sum()), expected_count)
        first = result.source_ids[0]
        for source, key in enumerate(result.source_names):
            torch.testing.assert_close(result.token_times[0][first == source],
                inputs["obs_times"][key][0].expand(int((first == source).sum())), rtol=0, atol=0)
        self.assertTrue((result.token_times[-1] == inputs["terminal_time"]).all())


    def test_progress_chunks_exclude_action_and_global_chunk_ordinal(self):
        inputs = make_inputs(self.tokenizer, poison=False)
        result = self.tokenizer(**inputs)
        self.assertIsNotNone(result.progress_chunks)
        self.assertEqual(len(result.progress_chunks), len(result.chunks))
        # CRPA state view is exactly one native token per camera/proprio modality:
        # two camera CLS tokens plus three native low-dimensional projections.
        self.assertEqual([len(chunk) for chunk in result.progress_chunks], [5, 5, 5])
        for progress, full, modes in zip(result.progress_chunks, result.chunks, result.modality_ids):
            self.assertTrue(torch.isfinite(progress).all())
            self.assertEqual(len(progress), int((modes != PromptModality.ACTION).sum()))
            self.assertLessEqual(len(progress), len(full))
        # Action contents/times are forbidden inputs to CRPA progress chunks.
        changed = copy.deepcopy(inputs)
        keep = changed["action_valid"] & changed["chunk_valid"][:, None]
        changed["actions"][keep] = 17.
        changed["action_times"][keep] += .25
        other = self.tokenizer(**changed)
        for left, right in zip(result.progress_chunks, other.progress_chunks):
            torch.testing.assert_close(left, right, rtol=0, atol=0)

    def test_progress_chunks_match_native_single_frame_token_space(self):
        inputs = make_inputs(self.tokenizer, poison=False)
        result = self.tokenizer(**inputs)
        selected = torch.nonzero(inputs["chunk_valid"], as_tuple=False).flatten()
        # Tokenizer calls the shared encoder through the prompt augmentation path.
        # Reconstruct the same native per-modality state tokens from those source
        # frames and verify CRPA has no TS-specific modality/camera/proprio remap.
        for output_idx, source_idx in enumerate((*selected.tolist(), 3)):
            state = []
            for key in self.tokenizer.rgb_keys:
                frame = (inputs["terminal_obs"][key] if source_idx == 3
                         else inputs["chunk_obs"][key][source_idx]).unsqueeze(0)
                state.append(self.tokenizer.encode_camera(key, frame)[:, 0])
            for key in self.tokenizer.proprio_keys:
                value = (inputs["terminal_obs"][key] if source_idx == 3
                         else inputs["chunk_obs"][key][source_idx]).unsqueeze(0)
                state.append(self.native.key_projection_map[key](value))
            expected = torch.cat(state, dim=0)
            torch.testing.assert_close(result.progress_chunks[output_idx], expected, rtol=0, atol=0)

    def test_preprocessing_reuses_native_prompt_train_and_eval_paths(self):
        key = self.tokenizer.rgb_keys[0]
        train, evaluation, nonprompt = AddConstant(.03), AddConstant(.07), AddConstant(1.)
        self.native.key_train_transform_map[key] = train
        self.native.key_eval_transform_map[key] = evaluation
        self.native.key_non_prompt_train_image_transform_map[key] = nonprompt
        frames = torch.rand(2, 3, 32, 32)
        for training in (False, True):
            self.tokenizer.train(training)
            torch.testing.assert_close(self.tokenizer.encode_camera(key, frames)[:, 0],
                                       self.native_cls(key, frames), rtol=0, atol=0)
        self.assertEqual(train.batch_sizes, [2, 2])
        self.assertEqual(evaluation.batch_sizes, [2, 2])
        self.assertEqual(nonprompt.batch_sizes, [])

    def test_disjoint_regions_and_full_patch_capacity(self):
        frames = torch.rand(1, 3, 32, 32)
        key = self.tokenizer.rgb_keys[0]
        model = self.native.key_model_map[key]
        full = model(self.native.model_normalization_transform(frames))
        patches = full[:, 1:].reshape(1, 8, 8, 32)
        for grid in ((4, 4), (7, 7), None):
            tokenizer = LocalPromptTokenizer(self.native, shape_meta(), region_grid=grid, hidden_dim=24).eval()
            result = tokenizer.encode_camera(key, frames)
            if grid is None:
                torch.testing.assert_close(result, full, rtol=0, atol=0)
            else:
                gh, gw = grid
                reference = torch.stack([patches[:, i * 8 // gh:(i + 1) * 8 // gh,
                                                  j * 8 // gw:(j + 1) * 8 // gw].mean((1, 2))
                                         for i in range(gh) for j in range(gw)], dim=1)
                self.assertEqual(result.shape, (1, 1 + gh * gw, 32))
                torch.testing.assert_close(result[:, 0], full[:, 0], rtol=0, atol=0)
                torch.testing.assert_close(result[:, 1:], reference, rtol=0, atol=0)

    def test_invalid_payloads_removed_and_action_metadata_exact(self):
        inputs = make_inputs(self.tokenizer)
        counters = []
        for key in self.tokenizer.rgb_keys:
            counter = AddConstant(0.)
            self.native.key_eval_transform_map[key] = counter
            counters.append(counter)
        result = self.tokenizer(**inputs)
        self.assertEqual([len(chunk) for chunk in result.chunks], [39, 38, 37])
        self.assertEqual(result.terminal_chunk_index, 2)
        self.assertEqual(result.source_chunk_indices.tolist(), [0, 2, 3])
        self.assertEqual(result.action_times.tolist(), [0., 2., 7.])
        flat_indices = torch.cat(result.action_indices)
        self.assertEqual(flat_indices[flat_indices >= 0].tolist(), [0, 1, 2])
        self.assertTrue(all(c.batch_sizes == [3] for c in counters))
        for chunk, modalities, indices, times in zip(result.chunks, result.modality_ids,
                                                     result.action_indices, result.token_times):
            self.assertTrue(torch.isfinite(chunk).all())
            self.assertEqual((modalities == PromptModality.ACTION).tolist(), (indices >= 0).tolist())
            torch.testing.assert_close(times[indices >= 0], result.action_times[indices[indices >= 0]])
        self.assertTrue((result.token_times[-1] == 10.).all())
        self.assertTrue((result.action_indices[-1] == -1).all())
        # Replacing every invalid payload cannot alter any emitted token.
        inputs["actions"][~(inputs["action_valid"] & inputs["chunk_valid"][:, None])] = 999.
        for key in inputs["chunk_obs"]:
            inputs["chunk_obs"][key][1] = 888.
        other = self.tokenizer(**inputs)
        for left, right in zip(result.chunks, other.chunks):
            torch.testing.assert_close(left, right, rtol=0, atol=0)

    def test_per_modality_source_times_and_terminal_precision_preserved(self):
        inputs = make_inputs(self.tokenizer)
        for i, key in enumerate(self.tokenizer.obs_keys):
            inputs["obs_times"][key] = torch.tensor([i / 8., float("nan"), 6. + i / 8.], dtype=torch.float32)
        inputs["terminal_time"] = torch.tensor(10.00000000001, dtype=torch.float64)
        result = self.tokenizer(**inputs)
        self.assertEqual(result.token_times[-1].dtype, torch.float64)
        self.assertTrue((result.token_times[-1] == inputs["terminal_time"]).all())
        offset = 0
        for i, key in enumerate(self.tokenizer.obs_keys):
            width = 17 if key in self.tokenizer.rgb_keys else 1
            self.assertTrue((result.token_times[0][offset:offset + width] == i / 8.).all())
            offset += width

    def test_gradients_share_native_backbone_and_exclude_invalid_inputs(self):
        inputs = make_inputs(self.tokenizer, poison=False)
        for key in inputs["chunk_obs"]:
            inputs["chunk_obs"][key].requires_grad_()
            inputs["terminal_obs"][key].requires_grad_()
            inputs["obs_times"][key].requires_grad_()
        inputs["actions"].requires_grad_()
        inputs["action_times"].requires_grad_()
        inputs["terminal_time"].requires_grad_()
        result = self.tokenizer(**inputs)
        sum(chunk.square().sum() for chunk in result.chunks).backward()
        for key in self.tokenizer.rgb_keys:
            gradient = self.native.key_model_map[key].patch_embed.proj.weight.grad
            self.assertIsNotNone(gradient)
            self.assertGreater(gradient.abs().sum().item(), 0.)
        for module in [self.tokenizer.action_mlp, *self.tokenizer.proprio_mlps.values(),
                       self.tokenizer.modality_embedding, self.tokenizer.camera_embedding]:
            self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in module.parameters()))
        keep = inputs["action_valid"] & inputs["chunk_valid"][:, None]
        self.assertTrue((inputs["actions"].grad[~keep] == 0).all())
        self.assertGreater(inputs["actions"].grad[keep].abs().sum().item(), 0.)
        for key in inputs["chunk_obs"]:
            self.assertTrue((inputs["chunk_obs"][key].grad[1] == 0).all())
            self.assertGreater(inputs["terminal_obs"][key].grad.abs().sum().item(), 0.)
            self.assertIsNone(inputs["obs_times"][key].grad)
        self.assertIsNone(inputs["action_times"].grad)
        self.assertIsNone(inputs["terminal_time"].grad)

    def test_terminal_is_independent_and_all_invalid_has_no_synthetic_actions(self):
        inputs = make_inputs(self.tokenizer)
        first = self.tokenizer(**inputs)
        key = self.tokenizer.rgb_keys[0]
        inputs["terminal_obs"][key] = torch.rand_like(inputs["terminal_obs"][key])
        changed = self.tokenizer(**inputs)
        for left, right in zip(first.chunks[:-1], changed.chunks[:-1]):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
        self.assertFalse(torch.equal(first.chunks[-1], changed.chunks[-1]))
        inputs["chunk_valid"].fill_(False)
        result = self.tokenizer(**inputs)
        self.assertEqual(len(result.chunks), 1)
        self.assertEqual(result.terminal_chunk_index, 0)
        self.assertEqual(result.action_times.numel(), 0)
        self.assertEqual(len(result.chunks[0]), 37)
        self.assertTrue((result.action_indices[0] == -1).all())

    def test_synthetic_structure_to_native_lookup_contract_and_gradient(self):
        from behavior_prompting.train_network.model.common.transformer_decoder_with_attention import (
            TransformerDecoderLayerWithAttn, TransformerDecoderWithAttn,
        )
        from tsbpp.prompt_structure import OrderedPromptStructureEncoder
        from tsbpp.stage_lookup import StageAwarePromptLookup

        # These times are synthetic test fixtures, never inferred from real data.
        tokens = self.tokenizer(**make_inputs(self.tokenizer))
        structure_encoder = OrderedPromptStructureEncoder(
            dim=32, heads=4, interaction_queries=2, local_layers=1,
            alternating_pairs=1, boundary_threshold=1.,
        ).eval()
        encoded = structure_encoder.forward_tokens(tokens)
        structure = encoded.structure
        self.assertEqual(structure.memory.shape, (1, 4, 32))
        self.assertEqual(structure.states.shape, (1, 2, 32))
        self.assertEqual(structure.transition_tokens.shape, (1, 1, 2, 32))
        self.assertTrue(encoded.diagnostics["state_valid"].all())
        self.assertTrue(encoded.diagnostics["transition_valid"].all())
        layer = TransformerDecoderLayerWithAttn(
            d_model=32, nhead=4, dim_feedforward=64, dropout=0,
            activation="gelu", batch_first=True, norm_first=True,
        )
        lookup = StageAwarePromptLookup(TransformerDecoderWithAttn(layer, num_layers=1), 4).eval()
        result = lookup(torch.randn(1, 5, 32), structure, torch.ones(1, 1), need_weights=True)
        self.assertEqual(result.tokens.shape, (1, 5, 32))
        self.assertEqual(result.attention_weights.shape, (1, 1, 4, 5, 4))
        self.assertTrue(result.valid_rows.all())
        self.assertTrue(torch.isfinite(result.tokens).all())
        (result.tokens * torch.linspace(-1., 1., 32)).sum().backward()
        for key in self.tokenizer.rgb_keys:
            gradient = self.native.key_model_map[key].patch_embed.proj.weight.grad
            self.assertIsNotNone(gradient)
            self.assertGreater(gradient.abs().sum().item(), 0.)
        self.assertGreater(self.tokenizer.action_mlp[-1].weight.grad.abs().sum().item(), 0.)

    def test_contract_rejections(self):
        for mutation in (
            lambda x: x.update(action_valid=x["action_valid"].float()),
            lambda x: x.update(actions=x["actions"].unsqueeze(2)),
            lambda x: x["chunk_obs"].update(task_uid=torch.tensor(1)),
            lambda x: x["action_times"].__setitem__((2, 1), 0.),
            lambda x: x.update(terminal_time=torch.tensor(1.)),
            lambda x: x["actions"].__setitem__((0, 0, 0), float("nan")),
            lambda x: x["terminal_obs"][self.tokenizer.rgb_keys[0]].fill_(float("nan")),
        ):
            with self.subTest(mutation=mutation):
                inputs = make_inputs(self.tokenizer)
                mutation(inputs)
                with self.assertRaises(ValueError):
                    self.tokenizer(**inputs)
        inputs = make_inputs(self.tokenizer)
        del inputs["terminal_obs"]
        with self.assertRaises(TypeError):
            self.tokenizer(**inputs)
        with self.assertRaises(ValueError):
            LocalPromptTokenizer(self.native, shape_meta(), region_grid=(9, 4))


if __name__ == "__main__":
    unittest.main()
