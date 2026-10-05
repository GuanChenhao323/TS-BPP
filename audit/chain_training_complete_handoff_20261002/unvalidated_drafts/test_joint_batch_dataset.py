"""CPU HDF5 -> explicit joint DataLoader -> native model/optimizer/EMA/reload.

Temporary data and clock receipts are synthetic engineering fixtures. Quality
and W stay unknown: no trusted weak label, epoch result, GPU, pretrained model,
simulation success, package install or download is supplied by these tests.
"""

import copy
from dataclasses import FrozenInstanceError
import io
import unittest
from unittest.mock import patch

from diffusers import DDPMScheduler
from diffusers.training_utils import EMAModel
import timm
import torch
from torch.utils.data import DataLoader

from behavior_prompting.train_network.model.prompt.prompt_obs_encoder import (
    PairPromptObsEncoder, PairPromptTransformerTokenizer,
)
from behavior_prompting.train_network.model.vision.transformer_obs_encoder import TransformerObsEncoder
from behavior_prompting.train_network.utils.training_utils import validate_optimizer_parameters
from tsbpp.belief import BeliefConfig
from tsbpp.canonical_joint_batch import CanonicalJointBatchAdapter, QueryStart
from tsbpp.joint_batch_dataset import JointBatchRequest, JointBatchRequestDataset
from tsbpp.structured_factory import build_structured_encoder
from tsbpp.structured_training import JointStructuredDiffusionPolicy
from test_canonical_joint_batch import CanonicalJointBatchTests


def make_policy(shape_meta):
    """Small native random ViT retains the reader's real 224px/20-action shapes."""
    original = timm.create_model

    def tiny_clip(**kwargs):
        assert kwargs["pretrained"] is False
        return original(**kwargs, img_size=224, patch_size=56, depth=1, embed_dim=32, num_heads=4)

    # As in existing native-model tests, timm initializes Conv2d because the
    # upstream additional initializer does not support pretrained=False Conv2d.
    with patch("behavior_prompting.train_network.model.vision.transformer_obs_encoder.timm.create_model",
               side_effect=tiny_clip), patch.object(TransformerObsEncoder, "init_weights", return_value=None):
        visual = TransformerObsEncoder(shape_meta, pretrained=False, n_emb=32, feature_aggregation="cls",
                                       share_rgb_model=False, concat_time_dimension=False)
    tokenizer = PairPromptTransformerTokenizer(shape_meta, visual, 32, False, merge_prompt_tokens="none")
    pair = PairPromptObsEncoder(shape_meta, tokenizer, flatten_output=True, n_emb=32,
        prompt_with_obs_decoder_n_head=4, prompt_with_obs_decoder_n_layer=1, p_drop_attn=0)
    encoder = build_structured_encoder(pair, region_grid=(2, 2),
        structure_config={"heads": 4, "local_layers": 1, "alternating_pairs": 1},
        evidence_config={"heads": 4, "layers": 1}, verifier_config={"heads": 4, "layers": 1})
    # Explicit test-only thresholds. Unknown quality must still block the actor.
    config = BeliefConfig(min_quality=1, min_locator_probability=0, max_locator_entropy=1,
        min_completion_support=1, min_candidate_mass=1e-8, max_uncertain_steps=10,
        max_attempt_steps=20, max_elapsed_observations=100, retry_budget=2)
    return JointStructuredDiffusionPolicy(shape_meta, DDPMScheduler(num_train_timesteps=4, clip_sample=False),
        encoder, runtime_config=config, num_inference_steps=2, diffusion_step_embed_dim=16,
        down_dims=(16, 32), n_groups=4, input_pertub=.1)


class JointBatchDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        CanonicalJointBatchTests.setUpClass.__func__(cls)

    @classmethod
    def tearDownClass(cls):
        CanonicalJointBatchTests.tearDownClass.__func__(cls)

    def setUp(self):
        CanonicalJointBatchTests.setUp(self)
        torch.manual_seed(49)

    def adapter(self, dataset=None):
        return CanonicalJointBatchAdapter(self.dataset if dataset is None else dataset,
            clock_provider=self.clocks.__getitem__, model_version="synthetic-fixture-only")

    def plan(self):
        return [JointBatchRequest("train/a::demo_0", (QueryStart("train/a::demo_1", 2),)),
                JointBatchRequest("train/a::demo_0", (QueryStart("train/a::demo_2", 4),))]

    def test_dataloader_preserves_explicit_order_shapes_and_unknown_evidence(self):
        requests = self.plan()
        dataset = JointBatchRequestDataset(self.adapter(), requests)
        requests.reverse()  # caller list mutation cannot alter the stored plan
        original = dataset.selection_manifest()
        changed = dataset.selection_manifest()
        changed["requests"][0]["queries"][0]["start_query"] = 999
        self.assertEqual(dataset.selection_manifest(), original)
        self.assertNotEqual(dataset.selection_sha256,
            JointBatchRequestDataset(self.adapter(), requests).selection_sha256)
        batches = list(DataLoader(dataset, batch_size=None, shuffle=False, num_workers=0))
        self.assertEqual([batch["query_uids"][0] for batch in batches],
                         ["train/a::demo_1", "train/a::demo_2"])
        for index, batch in enumerate(batches):
            self.assertEqual(batch["request_metadata"], {"index": index, "plan_length": 2,
                                                        "selection_sha256": dataset.selection_sha256})
            self.assertEqual(batch["steps"][0]["action"].shape, (1, 16, 10))
            self.assertEqual(batch["observation_quality"].shape, (4, 1))
            self.assertFalse(batch["adapter_diagnostics"]["formal_ready"])
            self.assertFalse(batch["adapter_diagnostics"]["quality_known"].any())
            self.assertEqual(batch["supervision"], [None] * 4)
        with self.assertRaises(FrozenInstanceError):
            dataset.requests[0].prompt_uid = "changed"
        for index in (-1, len(dataset)):
            with self.assertRaises(IndexError):
                dataset[index]

    def test_uid_role_and_source_checks_remain_in_adapter(self):
        bad = JointBatchRequest("train/a::demo_0", (QueryStart("train/b::demo_1", 0),))
        with self.assertRaisesRegex(ValueError, "permitted task"):
            JointBatchRequestDataset(self.adapter(), [bad])[0]
        val = self.dataset.get_validation_dataset()
        self.addCleanup(val.replay_buffer.close)
        val_request = JointBatchRequest("train/a::demo_7", (QueryStart("train/a::demo_8", 1),))
        result = JointBatchRequestDataset(self.adapter(val), [val_request])[0]
        self.assertEqual(result["adapter_diagnostics"]["role"], "val")
        self.assertTrue(all("demo_1" not in uid for uid in result["query_uids"]))
        with self.assertRaises(ValueError):
            JointBatchRequestDataset(self.adapter(val), self.plan())[0]
        self.dataset.sampler.mask[1] = False
        with self.assertRaises(ValueError):
            JointBatchRequestDataset(self.adapter(), self.plan())[0]

    def test_invalid_or_mutable_requests_are_rejected(self):
        for queries in ([], [QueryStart("q", 0)], (), (QueryStart("q", True),), (QueryStart("p", 0),)):
            with self.subTest(queries=queries), self.assertRaises(ValueError):
                JointBatchRequest("p", queries)
        with self.assertRaises(ValueError):
            JointBatchRequestDataset(self.adapter(), [])
        with self.assertRaises(TypeError):
            JointBatchRequestDataset(None, self.plan())

    def test_hdf5_batch_optimizer_ema_and_strict_reload(self):
        batches = JointBatchRequestDataset(self.adapter(), self.plan()[:1])
        batch = next(iter(DataLoader(batches, batch_size=None, num_workers=0)))
        policy = make_policy(self.args["shape_meta"])
        # Compute the real native normalizer only from the fixture's TRAIN UIDs.
        normalizer = self.dataset.get_normalizer()
        policy.set_normalizer(normalizer)
        optimizer = policy.get_optimizer(lr=5e-5, weight_decay=1e-3)
        validate_optimizer_parameters(optimizer, policy)
        ema = EMAModel(policy.parameters())
        before = {name: parameter.detach().clone() for name, parameter in policy.named_parameters()}
        policy.train()
        loss = policy(batch)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in policy.parameters()))
        optimizer.step()
        optimizer.zero_grad()
        ema.step(policy.parameters())
        report = policy.get_training_report()
        self.assertGreater(report["valid_action_steps"], 0)
        self.assertEqual(report["action_fraction_without_lookup"], 1.)
        for name in ("locator", "match", "boundary", "invariance"):
            self.assertEqual(report["losses"][name], 0.)
        self.assertTrue(any(not torch.equal(before[name], parameter)
                            for name, parameter in policy.named_parameters() if name.startswith("model.")))
        self.assertTrue(all(parameter.grad is None or not parameter.grad.any()
                            for parameter in policy.obs_encoder.locator.parameters()))
        # Actual serialization, strict reload, and EMA load/copy; no unique
        # checkpoint is read or overwritten, and no resume completeness claimed.
        stream = io.BytesIO()
        torch.save({"model": policy.state_dict(), "optimizer": optimizer.state_dict(), "ema": ema.state_dict()}, stream)
        stream.seek(0)
        saved = torch.load(stream, map_location="cpu", weights_only=False)
        restored = make_policy(self.args["shape_meta"])
        restored.set_normalizer(normalizer)
        restored.load_state_dict(saved["model"], strict=True)
        restored_optimizer = restored.get_optimizer(lr=5e-5, weight_decay=1e-3)
        restored_optimizer.load_state_dict(saved["optimizer"])
        restored_ema = EMAModel(restored.parameters())
        restored_ema.load_state_dict(saved["ema"])
        ema.copy_to(policy.parameters())
        restored_ema.copy_to(restored.parameters())
        for name, value in policy.state_dict().items():
            torch.testing.assert_close(value, restored.state_dict()[name], rtol=0, atol=0)
        policy.eval()
        restored.eval()
        with torch.inference_mode():
            torch.manual_seed(82)
            expected = policy(batch)
            torch.manual_seed(82)
            actual = restored(batch)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertFalse(batch["adapter_diagnostics"]["formal_ready"])


if __name__ == "__main__":
    unittest.main()
