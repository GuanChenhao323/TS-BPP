"""Real official Hydra composition and small CPU-only rejection checks."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from omegaconf import OmegaConf, open_dict

from tsbpp import formal_training_protocol as formal


BPP_ROOT = Path(__file__).resolve().parents[3] / "BPP"


class FormalTrainingProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocols = {suite: formal.load_official_protocol(BPP_ROOT, suite) for suite in formal.SUITES}

    def candidate(self, suite="combination"):
        cfg = copy.deepcopy(self.protocols[suite].cfg)
        OmegaConf.set_readonly(cfg, False)
        return cfg

    def set_value(self, cfg, path, value):
        with open_dict(cfg):
            OmegaConf.update(cfg, path, value, merge=False, force_add=True)

    def validate(self, cfg, suite="combination", **kwargs):
        return formal.validate_formal_training_config(cfg, self.protocols[suite], world_size=kwargs.pop("world_size", 1), **kwargs)

    def test_actual_official_compositions_and_native_world_size_semantics(self):
        for suite, epochs in (("combination", 13), ("chain", 7)):
            with self.subTest(suite=suite):
                protocol = self.protocols[suite]
                report = self.validate(protocol.cfg, suite, world_size=6)
                self.assertEqual(report["accepted_changes"], [])
                train = report["official_training"]
                self.assertEqual(train["num_epochs"], epochs)
                self.assertIsNone(train["max_train_steps"])
                self.assertEqual(train["max_val_steps"], 64)
                self.assertEqual(train["lr_scheduler"], "cosine")
                self.assertEqual(train["lr_warmup_proportion"], .05)
                self.assertEqual(train["mixed_precision"], "bf16")
                self.assertEqual(train["clip_grad_norm"], .3)
                self.assertTrue(train["use_ema"])
                self.assertEqual(report["official_dataloader"]["batch_size"], 100)
                self.assertEqual(report["official_val_dataloader"]["batch_size"], 16)
                self.assertEqual(report["native_global_batch_size"], 600)
                self.assertAlmostEqual(report["native_scaled_lr_argument"], .0003)
                self.assertFalse(protocol.cfg.model.obs_encoder.obs_encoder.use_pool_modality_pos_embed)
                self.assertTrue(protocol.cfg.model.obs_encoder.use_attention_sink)
                self.assertEqual(protocol.provenance["bpp_commit"], formal.PINNED_BPP_COMMIT)
                self.assertGreater(len(protocol.provenance["config_tree_files"]), 10)

    def test_rejects_both_shorter_and_longer_epochs_and_all_step_caps(self):
        for suite in formal.SUITES:
            for delta in (-1, 1):
                cfg = self.candidate(suite)
                cfg.training.num_epochs += delta
                with self.subTest(suite=suite, delta=delta), self.assertRaisesRegex(ValueError, "training.num_epochs"):
                    self.validate(cfg, suite)
        for path, value in (("training.max_train_steps", 20), ("training.max_train_steps", 0),
                            ("training.max_train_steps", -1), ("training.max_val_steps", 2),
                            ("training_state.stop_after_epoch", 1), ("stop_after_epoch", 13),
                            ("training.stop_after_steps", 1), ("training.debug", True), ("debug", True)):
            cfg = self.candidate()
            self.set_value(cfg, path, value)
            with self.subTest(path=path, value=value), self.assertRaises(ValueError):
                self.validate(cfg)
        for flags in ({"debug": True}, {"stop_after_epoch": 1}, {"stop_after_epoch": 13}):
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                self.validate(self.candidate(), **flags)

    def test_rejects_silent_optimization_model_sampling_and_batch_changes(self):
        mutations = {
            "optimizer.lr": 1.e-4, "optimizer.weight_decay": 0., "optimizer.betas": [.9, .999],
            "optimizer.obs_encoder_lr": 5.e-6, "training.lr_scheduler": "constant",
            "training.lr_warmup_proportion": 0., "training.mixed_precision": "fp16",
            "training.use_ema": False, "ema.decay": .99, "training.clip_grad_norm": 1.,
            "training.gradient_accumulate_every": 2, "training.freeze_encoder": True,
            "training.repeat_dataset_n_times": 2, "training.seed": 3,
            "training.val_every": 1,
            "dataloader.batch_size": 50, "val_dataloader.batch_size": 8,
            "dataloader.drop_last": True, "dataloader.persistent_workers": True,
            "training.group_dataloader_by_task.enabled": False,
            "training.group_dataloader_by_task.balanced": False,
            "task.dataset.max_segments": 3, "task.dataset.sample_type": "episode",
            "task.dataset.action_padding": False, "task.dataset.only_prompt": True,
            "model.obs_encoder.use_attention_sink": False,
            "training.unknown_budget_knob": 1,
        }
        for path, value in mutations.items():
            cfg = self.candidate()
            self.set_value(cfg, path, value)
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, path):
                self.validate(cfg)
        cfg = self.candidate()
        with open_dict(cfg.training):
            del cfg.training.max_train_steps
        with self.assertRaisesRegex(ValueError, "max_train_steps"):
            self.validate(cfg)

    def test_allows_declared_canonical_fixed_split_validation_and_workers(self):
        cfg = self.candidate()
        original = OmegaConf.to_container(cfg, resolve=True)
        changes = {
            "_target_": "tsbpp.resumable_workspace.ResumableCrossEpisodeTrainPolicyWorkspace",
            "task.dataset._target_": "tsbpp.cross_episode_batching.BatchPairedCanonicalDataset",
            "task.dataset.manifest_paths": ["/reviewed/train_manifest.json"],
            "task.dataset.task_uids": ["reviewed_training_task"],
            "task.dataset.train_episode_uids": ["reviewed_training_task::demo_7"],
            "task.dataset.expected_train_demos": 20, "task.dataset.expected_val_demos": 5,
            "task.dataset.role": "train", "task.dataset.use_cache": False,
            "task.dataset.val_ratio": 0., "task.dataset.time_protocol": "r1_post_action",
            "task.dataset.causal_sidecar_manifest": "/reviewed/sidecar.json",
            "task.dataset.causal_sidecar_sha256": "explicit-source-receipt",
            "dataloader.num_workers": 2, "val_dataloader.num_workers": 0,
            "checkpoint.topk.monitor_key": "val_loss", "checkpoint.topk.mode": "min",
            "checkpoint.topk.format_str": "epoch={epoch:04d}-val={val_loss:.4f}.ckpt",
            "training.rollout_every": -1,
            "logging.mode": "disabled", "exp_name": "formal_fixture",
            "training_state": {"protocol": "reviewed-r1", "save_every": 1, "save_final": True,
                               "from_state": None, "stop_after_epoch": None},
        }
        for path, value in changes.items():
            self.set_value(cfg, path, value)
        before = OmegaConf.to_container(cfg, resolve=True)
        result = self.validate(cfg)
        self.assertEqual(before, OmegaConf.to_container(cfg, resolve=True))
        self.assertEqual(original, OmegaConf.to_container(self.protocols["combination"].cfg, resolve=True))
        self.assertGreater(len(result["accepted_changes"]), 20)
        for path, value in (("task.dataset.use_cache", True), ("task.dataset.val_ratio", .1),
                            ("task.dataset.role", "test"), ("checkpoint.topk.mode", "max"),
                            ("checkpoint.topk.k", 0), ("training.val_every", 2),
                            ("dataloader.num_workers", 9), ("_target_", "unreviewed.ShortEpochWorkspace")):
            changed = copy.deepcopy(cfg)
            self.set_value(changed, path, value)
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.validate(changed)

    def test_world_size_and_typed_values_are_not_silently_coerced(self):
        for world_size in (0, 9, True, False, 1.0, "8"):
            with self.subTest(world_size=world_size), self.assertRaises(ValueError):
                self.validate(self.candidate(), world_size=world_size)
        for path, value in (("training.gradient_accumulate_every", True), ("dataloader.num_workers", False)):
            cfg = self.candidate()
            self.set_value(cfg, path, value)
            with self.subTest(path=path), self.assertRaises(ValueError):
                self.validate(cfg)

    def test_authorized_world_sizes_preserve_native_batch_and_lr_scaling(self):
        for suite in formal.SUITES:
            for world_size in (1, 6, 8):
                with self.subTest(suite=suite, world_size=world_size):
                    protocol = self.protocols[suite]
                    before = OmegaConf.to_container(protocol.cfg, resolve=True)
                    report = self.validate(protocol.cfg, suite, world_size=world_size)
                    self.assertEqual(report["world_size"], world_size)
                    self.assertEqual(report["native_global_batch_size"], 100 * world_size)
                    self.assertAlmostEqual(report["native_scaled_lr_argument"], 5.e-5 * world_size)
                    self.assertEqual(report["accepted_changes"], [])
                    self.assertEqual(before, OmegaConf.to_container(protocol.cfg, resolve=True))

    def test_pinned_official_revision_and_source_bytes_are_verified(self):
        real_git = formal._git
        def wrong_commit(root, *args):
            return b"different-revision\n" if args == ("rev-parse", "HEAD") else real_git(root, *args)
        with patch.object(formal, "_git", side_effect=wrong_commit), self.assertRaisesRegex(ValueError, "revision changed"):
            formal.load_official_protocol(BPP_ROOT, "chain")
        def changed_blob(root, *args):
            raw = real_git(root, *args)
            return raw + b"# mismatch\n" if args[0] == "show" else raw
        with patch.object(formal, "_git", side_effect=changed_blob), self.assertRaisesRegex(ValueError, "source was modified"):
            formal.load_official_protocol(BPP_ROOT, "chain")

    def test_audit_contains_complete_resolved_configs_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory(prefix="tsbpp-formal-protocol-") as temp:
            output = Path(temp) / "audit"
            record = formal.write_official_audit(BPP_ROOT, output)
            saved = json.loads((output / "manifest.json").read_text())
            self.assertEqual(saved, record)
            for suite, item in record["suites"].items():
                path = Path(item["resolved_path"])
                self.assertEqual(formal._digest(path.read_bytes()), item["resolved_sha256"])
                cfg = OmegaConf.load(path)
                self.assertEqual(cfg.task.name, formal.SUITES[suite])
                self.assertGreater(item["resolved_bytes"], 30000)
                self.validate(cfg, suite)
            before = {p.name: p.read_bytes() for p in output.iterdir()}
            with self.assertRaises(FileExistsError):
                formal.write_official_audit(BPP_ROOT, output)
            self.assertEqual(before, {p.name: p.read_bytes() for p in output.iterdir()})


if __name__ == "__main__":
    unittest.main()
