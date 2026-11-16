"""Receipt binding, actual clock and offset-reference counterexamples."""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(_root), str(_root / "implementation")]


from dataclasses import asdict
import json
import tempfile
import unittest

import h5py
import numpy as np

from tools.data.collect_libero_recovery import Protocol, sha256
from tools.data.prepare_privileged_recovery_pilot import load_verified_trial


class SourceBindingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.n = 35
        self.manifest_path = self.root / "manifest.json"
        self.validation_path = self.root / "validation.json"
        self.audit = self.root / "audit.hdf5"
        self.trajectory = self.root / "trajectory.hdf5"
        self.events = self.root / "events.jsonl"
        with h5py.File(self.audit, "w") as f:
            f.attrs["model_input_allowed"] = False
            f.attrs["parent_episode_uid"] = "train/demo_44"
            f["object_pose"] = np.zeros((self.n, 7), dtype=np.float64)
            f["eef_pos"] = np.zeros((self.n, 3), dtype=np.float64)
            for key in ("grasp_contact", "left_finger_contact", "right_finger_contact",
                        "task_goal", "place_predicate"):
                f[key] = np.zeros(self.n, dtype=np.bool_)
        times = np.arange(self.n, dtype=np.float64) * 0.05
        with h5py.File(self.trajectory, "w") as f:
            f.attrs["schema"] = "tsbpp-continuous-preaction-1"
            f["observation_times"] = times
            f["action_times"] = times[:-1]
            f["actions"] = np.zeros((self.n - 1, 7))
        # Offset motion separates the source geometry reference from pre-closure.
        self.events.write_text(json.dumps({"event": "intervention_reference",
                                           "reference_observation_index": 1}) + "\n" +
                               json.dumps({"event": "attempt_start", "attempt": 0,
                                           "observation_index": 5, "action_index": 5}) + "\n")
        self.manifest = {"schema": "tsbpp-recovery-trial-1", "status": "completed",
                         "role": "train", "control_frequency_hz": 20,
                         "result": {"reset_during_episode": False},
                         "execution_steps": ["Grasp cheese_1", "Place cheese_1 cabinet_1_top"],
                         "parent_episode_uid": "train/demo_44", "protocol": asdict(Protocol()),
                         "executed_steps": self.n - 1}
        self.validation = {"schema": "tsbpp-recovery-postflight-2",
                           "status": "passed_recording_and_audit_contracts",
                           "checks": [{"name": "test_fixture_recording_contract", "passed": True}]}
        self.publish_receipts()

    def publish_receipts(self):
        inputs = {name: {"path": str(p), "bytes": p.stat().st_size, "sha256": sha256(p)}
                  for name, p in (("audit", self.audit), ("trajectory", self.trajectory), ("events", self.events))}
        self.manifest["outputs"] = {x["path"]: {"bytes": x["bytes"], "sha256": x["sha256"]}
                                    for x in inputs.values()}
        self.manifest_path.write_text(json.dumps(self.manifest))
        inputs["manifest"] = {"path": str(self.manifest_path), "bytes": self.manifest_path.stat().st_size,
                              "sha256": sha256(self.manifest_path)}
        self.validation["inputs"] = inputs
        self.validation_path.write_text(json.dumps(self.validation))

    def load(self):
        return load_verified_trial(self.manifest_path, sha256(self.manifest_path),
                                   self.validation_path, sha256(self.validation_path))

    def test_preclosure_reference_is_after_offset_not_intervention_reference(self):
        result = self.load()
        self.assertEqual(result[-1], 5)

    def test_source_modification_is_rejected_without_new_receipts(self):
        with h5py.File(self.audit, "r+") as f:
            f["eef_pos"][0, 0] = 0.01
        with self.assertRaisesRegex(ValueError, "bound by both"):
            self.load()

    def test_validation_binding_cannot_be_replaced_by_another_manifest(self):
        self.validation["inputs"]["manifest"]["sha256"] = "0" * 64
        self.validation_path.write_text(json.dumps(self.validation))
        with self.assertRaisesRegex(ValueError, "does not bind"):
            self.load()

    def test_postaction_clock_and_parent_uid_are_rejected_even_if_rehashed(self):
        with h5py.File(self.trajectory, "r+") as f:
            f["action_times"][...] = f["observation_times"][1:]
        self.publish_receipts()
        with self.assertRaisesRegex(ValueError, "clocks disagree"):
            self.load()
        with h5py.File(self.trajectory, "r+") as f:
            f["action_times"][...] = f["observation_times"][:-1]
        with h5py.File(self.audit, "r+") as f:
            f.attrs["parent_episode_uid"] = "other/demo_44"
        self.publish_receipts()
        with self.assertRaisesRegex(ValueError, "identities differ"):
            self.load()

    def test_nontrain_source_failed_validation_and_ambiguous_reference_are_rejected(self):
        self.manifest["role"] = "test"
        self.publish_receipts()
        with self.assertRaises(ValueError):
            self.load()
        self.manifest["role"] = "train"
        self.validation["checks"][0]["passed"] = False
        self.publish_receipts()
        with self.assertRaises(ValueError):
            self.load()
        self.validation["checks"][0]["passed"] = True
        with self.events.open("a") as f:
            f.write(json.dumps({"event": "attempt_start", "attempt": 0,
                                "observation_index": 6, "action_index": 6}) + "\n")
        self.publish_receipts()
        with self.assertRaisesRegex(ValueError, "single recorded"):
            self.load()


if __name__ == "__main__":
    unittest.main()
