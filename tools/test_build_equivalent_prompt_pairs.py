"""CPU unit tests for automatic same-task successful-prompt pair construction."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np

from build_equivalent_prompt_pairs import build_pairs, sha256
from tsbpp.prompt_pair_supervision import EquivalentPromptPairManifest


class EquivalentPromptPairBuilderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.canonical = self.root / "task.hdf5"
        paths = {
            "demo_0": np.array([[0., 0., 0.], [.1, 0., 0.], [.2, 0., 0.]]),
            "demo_1": np.array([[0., 0., 0.], [.1, 0., 0.], [.2, 0., 0.]]),
            "demo_2": np.array([[0., 0., 0.], [0., .1, 0.], [0., .2, 0.]]),
            "demo_3": np.array([[0., 0., 0.], [0., 0., .1], [0., 0., .2]]),
            "demo_4": np.array([[0., 0., 0.], [0., 0., -.1], [0., 0., -.2]]),
        }
        with h5py.File(self.canonical, "w") as handle:
            data = handle.create_group("data")
            for demo, xyz in paths.items():
                group = data.create_group(demo)
                obs = group.create_group("obs")
                obs.create_dataset("ee_pos", data=xyz)
        roles = {"demo_0": "train", "demo_1": "train", "demo_2": "train",
                 "demo_3": "val", "demo_4": "val"}
        self.task_uid = "dataset::task.hdf5"
        self.manifest = self.root / "task.manifest.json"
        arrays = {}
        fingerprint_group = {
            "demo_0": "1", "demo_1": "1", "demo_2": "2",
            "demo_3": "3", "demo_4": "4",
        }
        for demo in roles:
            for field, width in (("actions", 7), ("obs/ee_pos", 3), ("obs/ee_ori", 3),
                                 ("obs/gripper_states", 2), ("obs/joint_states", 7)):
                digest = hashlib.sha256(
                    (fingerprint_group[demo] + ":" + field).encode()).hexdigest()
                arrays[f"/data/{demo}/{field}"] = {
                    "shape": [3, width], "dtype": "float32",
                    "bitwise_verified": True,
                    "canonical_sha256": digest,
                    "source_sha256": digest,
                }
        payload = {
            "status": "success",
            "verified": True,
            "canonical_published": True,
            "task_uid": self.task_uid,
            "canonical_path": str(self.canonical),
            "canonical": {"sha256": "a" * 64},
            "arrays": arrays,
            "selection": {
                "partitions": {
                    "train": [k for k, v in roles.items() if v == "train"],
                    "val": [k for k, v in roles.items() if v == "val"],
                }
            },
            "episodes": [
                {"demo_key": demo, "episode_uid": self.task_uid + "::" + demo,
                 "role": role, "length": 3}
                for demo, role in roles.items()
            ],
        }
        self.manifest.write_text(json.dumps(payload), encoding="ascii")
        self.selection_path = self.root / "selection.json"
        selection = {
            "suite": "chain",
            "task_uids": [self.task_uid],
            "train_episode_uids": [self.task_uid + "::" + d
                                   for d in ("demo_0", "demo_1", "demo_2")],
            "validation_episode_uids": [self.task_uid + "::" + d
                                        for d in ("demo_3", "demo_4")],
            "manifest_paths": [str(self.manifest)],
        }
        self.selection_path.write_text(json.dumps(selection), encoding="ascii")
        self.selection = selection

    def test_farthest_realization_is_selected_without_semantic_path_label(self):
        result = build_pairs(self.selection, self.selection_path,
                             pairs_per_prompt=1, approval_id="unit")
        self.assertEqual(result["pair_count"], 5)
        self.assertEqual(result["train_pair_count"], 3)
        self.assertEqual(result["validation_pair_count"], 2)
        row = next(item for item in result["pairs"]
                   if item["prompt_uids"][0].endswith("demo_0"))
        self.assertTrue(row["prompt_uids"][1].endswith("demo_2"))
        self.assertGreater(row["realization_distance"], 0)
        self.assertEqual(row["confidence"], 1.0)
        self.assertEqual(len(set(row["source_group_ids"])), 2)
        self.assertTrue(all(row["independence_evidence_ids"]))
        # demo_1 is an exact motion-fingerprint duplicate of demo_0 and cannot
        # be selected as its independent CRPA partner.
        self.assertFalse(row["prompt_uids"][1].endswith("demo_1"))

    def test_output_loads_as_stage_agnostic_pair_manifest(self):
        result = build_pairs(self.selection, self.selection_path,
                             pairs_per_prompt=1, approval_id="unit")
        path = self.root / "pairs.json"
        path.write_text(json.dumps(result), encoding="ascii")
        provider = EquivalentPromptPairManifest(path, sha256(path), "unit")
        candidates = provider.candidate_prompt_uids(self.task_uid + "::demo_0")
        self.assertEqual(candidates, (self.task_uid + "::demo_2",))

    def test_missing_selected_episode_is_rejected(self):
        bad = dict(self.selection)
        bad["train_episode_uids"] = list(bad["train_episode_uids"]) + [self.task_uid + "::missing"]
        with self.assertRaisesRegex(ValueError, "coverage differs"):
            build_pairs(bad, self.selection_path, pairs_per_prompt=1, approval_id="unit")


if __name__ == "__main__":
    unittest.main()
