"""Prevent accidental test fitting or unreviewed time adaptation at launch."""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(_root), str(_root / "implementation")]


import json
import tempfile
import unittest

from tools.trainers.train_bpp_shared import compose_config, read_selection, sha256


class SharedTrainingSelectionTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.bundle = self.root / "causal.json"
        self.bundle.write_text("{}")
        self.manifest = self.root / "task.json"
        self.record = dict(status="success", verified=True, canonical_published=True,
                           split="train", task_uid="suite/task", episodes=[
                               dict(episode_uid="train0", role="train"),
                               dict(episode_uid="train1", role="train"),
                               dict(episode_uid="val0", role="val")])
        self.selection = dict(purpose="engineering_training_smoke",
                              manifest_paths=[str(self.manifest)], task_uids=["suite/task"],
                              train_episode_uids=["train0", "train1"],
                              expected_train_demos=2, expected_val_demos=1,
                              causal_sidecar_manifest=str(self.bundle),
                              causal_sidecar_sha256=sha256(self.bundle))
        self.path = self.root / "selection.json"

    def read(self):
        self.path.write_text(json.dumps(self.selection))
        self.manifest.write_text(json.dumps(self.record))
        return read_selection(self.path)

    def test_records_exact_training_and_validation_identities(self):
        _, receipts = self.read()
        self.assertEqual(receipts[0]["train_episode_uids"], ["train0", "train1"])
        self.assertEqual(receipts[0]["val_episode_uids"], ["val0"])

    def test_heldout_task_rejected_before_hdf5_or_model_access(self):
        self.record["split"] = "test"
        with self.assertRaisesRegex(ValueError, "training-task"):
            self.read()

    def test_validation_uid_cannot_become_training(self):
        self.selection["train_episode_uids"] = ["train0", "val0"]
        with self.assertRaisesRegex(ValueError, "quotas or roles"):
            self.read()

    def test_modified_causal_evidence_rejected(self):
        self.bundle.write_text('{"changed": true}')
        with self.assertRaisesRegex(ValueError, "bundle hash"):
            self.read()

    def test_unknown_extra_training_uid_rejected(self):
        self.selection["train_episode_uids"].append("unknown")
        with self.assertRaisesRegex(ValueError, "Unknown or wrong-role"):
            self.read()

    def test_native_capacity_and_joint_training_preserved(self):
        import os
        bpp_root = Path(os.environ.get('BPP_ROOT', Path(__file__).resolve().parents[4] / 'BPP'))
        cfg = compose_config(bpp_root, self.selection, self.root, steps=20, batch_size=8, seed=0)
        self.assertEqual(list(cfg.model.down_dims), [256, 512, 1024])
        self.assertEqual(cfg.model.obs_encoder.n_emb, 768)
        self.assertTrue(cfg.model.obs_encoder.use_attention_sink)
        self.assertTrue(cfg.training.use_ema)
        self.assertEqual(cfg.training.mixed_precision, "bf16")
        self.assertEqual(cfg.task.dataset.time_protocol, "r1_post_action")
        self.assertEqual(cfg.training.rollout_every, -1)
        self.assertEqual(cfg.checkpoint.topk.monitor_key, "val_loss")
        self.assertEqual(cfg.logging.mode, "disabled")
        self.assertFalse(cfg.task.dataset.use_cache)


if __name__ == "__main__":
    unittest.main()
