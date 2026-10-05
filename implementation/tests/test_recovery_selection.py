"""Recovery-selection contract tests; no simulator/data files are opened."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tsbpp.recovery_selection import load_recovery_augmented_selection


class _Record:
    def __init__(self, source):
        self.source = source


class _Contract:
    episodes = {}


class RecoverySelectionTests(unittest.TestCase):
    def base(self):
        return {
            "suite": "chain",
            "task_uids": ["task-a"],
            "manifest_paths": ["/normal/task-a.json"],
            "train_episode_uids": ["task-a::demo_1"],
            "validation_episode_uids": ["task-a::demo_2"],
            "expected_train_demos": 20,
            "expected_val_demos": 5,
            "time_protocol": "r1_post_action",
            "causal_sidecar_manifest": "/normal/manifest.json",
            "causal_sidecar_sha256": "a" * 64,
        }

    def write(self, root, value):
        path = Path(root) / "selection.json"
        raw = (json.dumps(value, sort_keys=True) + "\n").encode()
        path.write_bytes(raw)
        return path, hashlib.sha256(raw).hexdigest()

    def augmented(self):
        value = self.base()
        value.update(
            causal_sidecar_manifest="/composite/manifest.json",
            causal_sidecar_sha256="b" * 64,
            additional_manifest_paths=["/recovery/manifest.json"],
            additional_train_episode_uids=["task-a::recovery_1"],
            additional_val_episode_uids=[],
            recovery_augmentation={
                "query_only": True,
                "normal_prompt_pool_unchanged": True,
                "privileged_fields_in_model_input": False,
                "failed_attempt_actions_in_bc_target": False,
                "recovery_episode_count": 1,
            },
        )
        return value

    def test_accepts_only_query_only_extension_of_frozen_normal_selection(self):
        contract = _Contract()
        contract.episodes = {
            "task-a::demo_1": _Record({"split": "train"}),
            "task-a::demo_2": _Record({"split": "val"}),
            "task-a::recovery_1": _Record({"split": "train", "is_error_correction": True}),
        }
        with tempfile.TemporaryDirectory() as directory:
            path, digest = self.write(directory, self.augmented())
            with patch("tsbpp.recovery_selection.CausalReplayContract", return_value=contract):
                result = load_recovery_augmented_selection(
                    path, digest, base_selection=self.base())
        self.assertEqual(result["additional_train_episode_uids"], ["task-a::recovery_1"])

    def test_rejects_changing_normal_task_or_prompt_pool(self):
        candidate = self.augmented()
        candidate["train_episode_uids"] = ["task-a::different"]
        contract = _Contract()
        contract.episodes = {}
        with tempfile.TemporaryDirectory() as directory:
            path, digest = self.write(directory, candidate)
            with patch("tsbpp.recovery_selection.CausalReplayContract", return_value=contract):
                with self.assertRaisesRegex(ValueError, "frozen base selection"):
                    load_recovery_augmented_selection(path, digest, base_selection=self.base())

    def test_rejects_non_error_correction_extra(self):
        contract = _Contract()
        contract.episodes = {
            "task-a::demo_1": _Record({"split": "train"}),
            "task-a::demo_2": _Record({"split": "val"}),
            "task-a::recovery_1": _Record({"split": "train", "is_error_correction": False}),
        }
        with tempfile.TemporaryDirectory() as directory:
            path, digest = self.write(directory, self.augmented())
            with patch("tsbpp.recovery_selection.CausalReplayContract", return_value=contract):
                with self.assertRaisesRegex(ValueError, "lost error-correction"):
                    load_recovery_augmented_selection(path, digest, base_selection=self.base())


if __name__ == "__main__":
    unittest.main()
