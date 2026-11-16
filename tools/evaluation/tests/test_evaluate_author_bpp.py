"""Reference evaluation must preserve the complete, verified test prompt pool."""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(_root), str(_root / "implementation")]


import copy
import json
import tempfile
import unittest

from tools.evaluation.evaluate_author_bpp import author_model_config, read_test_records, sha256


class AuthorReferenceInputsTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        canonical = self.root / "suite/demonstration_data/test/task.hdf5"
        canonical.parent.mkdir(parents=True)
        canonical.write_bytes(b"fixture canonical")
        self.manifest = canonical.with_suffix(".hdf5.manifest.json")
        self.record = dict(
            split="test", status="success", verified=True, canonical_published=True,
            task_uid="task", canonical_path=str(canonical),
            canonical=dict(bytes=canonical.stat().st_size, sha256=sha256(canonical)),
            selection=dict(source_demo_count=3, source_demo_names=["demo_0", "demo_2", "demo_10"]),
            episodes=[dict(demo_key=f"demo_{i}", episode_uid=f"task::demo_{i}", role="test")
                      for i in (10, 0, 2)])
        self.write(self.record)

    def write(self, record):
        self.manifest.write_text(json.dumps(record))

    def test_native_numeric_order_without_modifying_manifest(self):
        before = self.manifest.read_bytes()
        records, receipts, root = read_test_records([self.manifest])
        self.assertEqual([e["demo_key"] for e in records[0]["episodes"]],
                         ["demo_0", "demo_2", "demo_10"])
        self.assertEqual(root, self.root / "suite/demonstration_data")
        self.assertEqual(receipts[0]["manifest_sha256"], sha256(self.manifest))
        self.assertEqual(before, self.manifest.read_bytes())

    def test_reject_wrong_role_incomplete_or_changed_source_pool(self):
        variants = []
        record = copy.deepcopy(self.record)
        record["split"] = "train"
        variants.append(record)
        record = copy.deepcopy(self.record)
        record["episodes"][0]["role"] = "val"
        variants.append(record)
        record = copy.deepcopy(self.record)
        record["episodes"].pop()
        variants.append(record)
        record = copy.deepcopy(self.record)
        record["episodes"][0]["demo_key"] = "demo_11"
        variants.append(record)
        for record in variants:
            with self.subTest(record=record):
                self.write(record)
                with self.assertRaises(ValueError):
                    read_test_records([self.manifest])

    def test_reject_same_size_corruption(self):
        path = Path(self.record["canonical_path"])
        path.write_bytes(b"X" * path.stat().st_size)
        with self.assertRaisesRegex(ValueError, "SHA"):
            read_test_records([self.manifest])

    def test_reject_repeated_task_or_empty_request(self):
        with self.assertRaisesRegex(ValueError, "Repeated task"):
            read_test_records([self.manifest, self.manifest])
        with self.assertRaises(ValueError):
            read_test_records([])

    def test_old_author_config_requires_documented_absent_parameter(self):
        config_path = self.root / "behavior_prompting/train_network/config/libero_policy_dunetp.yaml"
        config_path.parent.mkdir(parents=True)
        config_path.write_text("model:\n  obs_encoder:\n    obs_encoder:\n      use_pool_modality_pos_embed: false\n")
        target = "behavior_prompting.train_network.model.prompt.prompt_obs_encoder.PairPromptTransformerTokenizer"
        original = {"obs_encoder": {"obs_encoder": {"_target_": target}}}
        restored, overrides = author_model_config(original, {}, self.root)
        self.assertIs(restored["obs_encoder"]["obs_encoder"]["use_pool_modality_pos_embed"], False)
        self.assertNotIn("use_pool_modality_pos_embed", original["obs_encoder"]["obs_encoder"])
        self.assertEqual(overrides[0]["evidence_sha256"], sha256(config_path))
        from omegaconf import OmegaConf
        locked = OmegaConf.create(original)
        OmegaConf.set_struct(locked, True)
        restored, overrides = author_model_config(locked, {}, self.root)
        self.assertIs(restored.obs_encoder.obs_encoder.use_pool_modality_pos_embed, False)
        self.assertTrue(OmegaConf.is_struct(restored.obs_encoder.obs_encoder))
        self.assertNotIn("use_pool_modality_pos_embed", locked.obs_encoder.obs_encoder)
        _, overrides = author_model_config(original, {"obs_encoder.obs_encoder.pool_modality_pos_embed": object()}, self.root)
        self.assertEqual(overrides, [])
        original["obs_encoder"]["obs_encoder"]["use_pool_modality_pos_embed"] = True
        restored, overrides = author_model_config(original, {}, self.root)
        self.assertIs(restored["obs_encoder"]["obs_encoder"]["use_pool_modality_pos_embed"], True)
        self.assertEqual(overrides, [])


if __name__ == "__main__":
    unittest.main()
