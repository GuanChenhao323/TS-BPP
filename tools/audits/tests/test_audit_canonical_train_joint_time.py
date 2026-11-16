"""Synthetic low-dimensional fixtures; no RGB reads or real dataset access."""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(_root), str(_root / "implementation")]


import json
import tempfile
import unittest

import h5py
import numpy as np

from tools.audits.audit_canonical_train_joint_time import audit_demo, freeze_train_sources


class TrainJointAuditTests(unittest.TestCase):
    def fixture(self, path, shifted=True):
        handle = h5py.File(path, "w")
        group = handle.create_group("data/demo_0")
        qpos = np.arange(12, dtype=float)[:, None] * np.arange(1, 8)[None, :] * 0.01
        states = np.zeros((12, 15))
        states[:, 0] = np.arange(12) * 0.05
        states[:, 1:8] = qpos
        group.create_dataset("states", data=states)
        group.create_dataset("obs/joint_states", data=np.r_[qpos[1:], qpos[-1:]] if shifted else qpos)
        group["obs/agentview_rgb"] = h5py.ExternalLink("must_not_open_rgb.hdf5", "/missing")
        group.attrs["model_file"] = '<mujoco><worldbody><body>' + ''.join(
            f'<joint name="robot0_joint{i}" type="hinge"/>' for i in range(1, 8)) + '</body></worldbody></mujoco>'
        return handle, group

    def test_exact_all_adjacent_pairs_and_offsets_without_rgb(self):
        with tempfile.TemporaryDirectory() as temp:
            handle, group = self.fixture(Path(temp) / "fixture.hdf5")
            with handle:
                result, pooled = audit_demo(group, {"episode_uid": "task::demo_0", "demo_key": "demo_0", "length": 12}, 0.05)
            self.assertEqual(result["plus_one_all_adjacent_pairs"]["exact_pairs"], 11)
            self.assertEqual(result["common_candidate_frames"], 8)
            self.assertEqual(result["issues"], [])
            self.assertTrue(all(value["best_offset"] == 1 for value in result["thresholds"].values()))

    def test_unshifted_observations_and_clock_anomalies_are_retained(self):
        with tempfile.TemporaryDirectory() as temp:
            handle, group = self.fixture(Path(temp) / "fixture.hdf5", shifted=False)
            with handle:
                group["states"][6, 0] = group["states"][5, 0]
                result, _ = audit_demo(group, {"episode_uid": "task::demo_0", "demo_key": "demo_0", "length": 12}, 0.05)
            self.assertEqual(result["plus_one_all_adjacent_pairs"]["exact_pairs"], 0)
            self.assertIn("nonexact_plus_one_joint_pairs", result["issues"])
            self.assertIn("nonpositive_state_dt", result["issues"])
            self.assertIn("state_dt_differs_from_metadata", result["issues"])
            self.assertEqual(result["thresholds"]["0.0001"]["best_offset"], 0)

    def test_snapshot_excludes_test_manifests_val_uids_and_late_publications(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            item = {"split": "train", "suite": "chain", "task_uid": "repo::train/task",
                    "source_sha256": "source", "revision": "fixed", "relative_path": "task.hdf5", "path": "train/task.hdf5"}
            late = dict(item, task_uid="repo::train/late", relative_path="late.hdf5", path="train/late.hdf5")
            test = dict(item, split="test", relative_path="test.hdf5")
            plan = {"files": [item, late, test], "train_demos_per_task": 1, "validation_demos_per_task": 1}
            plan_path = root / "plan.json"
            plan_path.write_text(json.dumps(plan))
            (root / "task.hdf5").write_bytes(b"immutable fixture")
            size = (root / "task.hdf5").stat().st_size
            record = {"status": "success", "verified": True, "split": "train", "task_uid": item["task_uid"],
                      "source_sha256": "source", "source": {"observed_sha256": "source", "revision": "fixed"},
                      "canonical": {"bytes": size, "sha256": "recorded"}, "output_bytes": size,
                      "episodes": [{"role": role, "demo_key": key, "episode_uid": item["task_uid"] + "::" + key, "length": 12}
                                   for role, key in [("train", "demo_0"), ("val", "demo_1")]],
                      "selection": {"partitions": {"train": ["demo_0"]}}}
            (root / "task.hdf5.manifest.json").write_text(json.dumps(record))
            (root / "test.hdf5.manifest.json").write_text("INVALID JSON: must never be read")
            snapshot = freeze_train_sources(plan_path, root)
            (root / "late.hdf5.manifest.json").write_text("Published after frozen snapshot")
            self.assertEqual(snapshot["planned_train_files"], 2)
            self.assertEqual(snapshot["published_train_manifests_at_start"], 1)
            self.assertEqual(snapshot["rejected"], [])
            self.assertEqual(len(snapshot["files"]), 1)
            self.assertEqual([e["demo_key"] for e in snapshot["files"][0]["train_episodes"]], ["demo_0"])


if __name__ == "__main__":
    unittest.main()
