"""Provenance, clock and unchanged-rule checks; no simulator/model is mocked."""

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
from tools.data.prepare_original_physical_fit_bundle import (
    APPROVAL, HEADS, OUTPUTS, SOURCES, train_episodes, validate_receipt,
)
from tools.data.privileged_recovery_supervision import build_privileged_recovery_targets


class BundleContracts(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.directory = self.root / "receipt"
        self.directory.mkdir()
        self.bpp = self.root / "bpp"
        self.bpp.mkdir()
        self.bddl = self.root / "task.bddl"
        self.bddl.write_text("test task provenance\n")
        (self.root / "task_metadata.yaml").write_text("test metadata provenance\n")
        self.episode = {"episode_uid": "train-task::demo_1", "demo_key": "demo_1", "role": "train", "length": 31}
        self.source = self.root / "source.hdf5"
        states = np.zeros((31, 8))
        states[:, 0] = 0.05 + np.arange(31) * 0.05
        with h5py.File(self.source, "x") as file:
            file.create_dataset("data/demo_1/states", data=states)
            actions = np.zeros((31, 7))
            actions[:, -1] = 1
            actions[0, -1] = -1
            file.create_dataset("data/demo_1/actions", data=actions)
            file["data/demo_1"].attrs["seed"] = 16
        self.manifest = {"canonical_path": str(self.source),
                         "canonical": {"sha256": sha256(self.source)}}
        self.source_hashes = {key: "pinned-" + name for key, name in SOURCES.items()}
        n = 30
        xyz = np.zeros((n, 3))
        xyz[1:, 2] = 0.04
        contact = (np.arange(n) > 0) & (np.arange(n) < 20)
        goal = np.arange(n) >= 20
        self.audit = {"object_pose": np.c_[xyz, np.tile([0., 0., 0., 1.], (n, 1))],
                      "eef_pos": xyz.copy(), "grasp_contact": contact,
                      "left_finger_contact": contact.copy(), "right_finger_contact": contact.copy(),
                      "task_goal": goal, "place_predicate": goal.copy()}
        self.refs = build_privileged_recovery_targets(self.audit, protocol=Protocol(), reference_index=0)
        del self.refs["valid_imitation_action"]
        times = states[1:, 0].copy()
        self.refs.update(query_action_source_index=np.arange(1, n + 1, dtype=np.int64),
                         sim_state_source_index=np.arange(1, n + 1, dtype=np.int64),
                         observation_time=times, physical_reference_time=times.copy(),
                         source_eef_cached_time=times - 0.002)
        native = {}
        for name in ("wrapper.py", "utils.py", "task.py"):
            p = self.bpp / name
            p.write_text("test native source provenance\n")
            native[name] = sha256(p)
        self.report = {"schema": "tsbpp-original-postaction-physical-diagnostic-1",
                       "approval_id": APPROVAL, "label_source": "privileged_offline",
                       "episode_uid": self.episode["episode_uid"], "parent_uid": self.episode["episode_uid"],
                       "split": "train", "source_path": str(self.source.resolve()),
                       "source_sha256": sha256(self.source), "source_manifest_sha256": "pinned-manifest",
                       "bddl_sha256": sha256(self.bddl), "object": "cream_cheese_1",
                       "place_site": "wooden_cabinet_1_top_side",
                       "task_metadata_sha256": sha256(self.root / "task_metadata.yaml"),
                       "protocol": asdict(Protocol()), "new_executed_actions": 0,
                       "rgb_payloads_read": False, "weak_labels_generated": False,
                       "training_registered": False, "formal_training_ready": False,
                       "visual_observability_validated": False,
                       "physical_references_claim_pixel_time_alignment": False,
                       "baseline_is_an_effect_label": False,
                       "restored_snapshots_are_continuous_rollout": False,
                       "queries_are_independent_samples": False,
                       "time_mapping": "obs[t] -> states[t+1]; next action target index t+1",
                       "physical_reference_clock": "current saved integration state",
                       "source_eef_clock": "saved-state time minus one native Euler physics step",
                       "native_source_hashes": native, "queried_observations": n,
                       "source_seed": 16,
                       "preclosure_reference_observation_index": 0, "first_close_action_source_index": 1,
                       "source_eef_cache_delay_seconds": 0.002,
                       "clock_diagnostics": {"integrator": 0, "physics_step_seconds": 0.002,
                                             "scratch_saved_state_unchanged": True,
                                             "cached_eef_errors_m": [0.] * n,
                                             "current_eef_errors_m": [0.001] * n},
                       "restored_proprioception_max_abs_errors": {
                           "ee_pos_cached": 0., "ee_pos_current": 0.001,
                           "joint_states": 0., "gripper_states": 0.},
                       "joint_mapping_max_abs_error": 0., "unavailable_final_observation_index": n}
        self.report.update(self.source_hashes)
        self.report["counts"] = {head: {
            "positive": int(((self.refs[head + "_target"] == 1) & (self.refs[head + "_weight"] > 0)).sum()),
            "negative": int(((self.refs[head + "_target"] == 0) & (self.refs[head + "_weight"] > 0)).sum()),
            "unknown": int((self.refs[head + "_weight"] == 0).sum())} for head in HEADS}
        self.write_fixture()

    def tearDown(self):
        self.temp.cleanup()

    def write_fixture(self):
        np.savez_compressed(self.directory / "physical_audit.npz", **self.audit)
        np.savez_compressed(self.directory / "references.npz", **self.refs)
        (self.directory / "physical_references.png").write_bytes(b"test visual artifact provenance")
        self.report["outputs"] = {name: sha256(self.directory / name) for name in OUTPUTS}
        (self.directory / "report.json").write_text(json.dumps(self.report))

    def validate(self):
        return validate_receipt(self.directory, manifest=self.manifest, manifest_hash="pinned-manifest",
                                episode=self.episode, source_hashes=self.source_hashes,
                                bpp_root=self.bpp, bddl=self.bddl, object_name="cream_cheese_1",
                                place_site="wooden_cabinet_1_top_side")

    def test_verified_rules_preserve_positive_negative_and_unknown(self):
        report, refs = self.validate()
        self.assertGreater(report["counts"]["grasp_event"]["positive"], 0)
        self.assertGreater(report["counts"]["stable_goal"]["negative"], 0)
        self.assertGreater(report["counts"]["current_hold"]["unknown"], 0)
        self.assertEqual(report["counts"]["current_hold"]["negative"], 0)
        self.assertNotIn("valid_imitation_action", refs)

    def test_explicit_train_selection_and_duplicate_rejection(self):
        other = {"episode_uid": "train-task::demo_2", "demo_key": "demo_2", "role": "validation"}
        self.assertEqual(train_episodes({"episodes": [other, self.episode]}), [self.episode])
        with self.assertRaises(ValueError):
            train_episodes({"episodes": [self.episode, self.episode]})

    def test_rehashed_fabricated_hold_negative_still_rejected(self):
        self.refs["current_hold_target"][0] = 0
        self.refs["current_hold_weight"][0] = 1
        self.write_fixture()
        with self.assertRaisesRegex(ValueError, "physical rule"):
            self.validate()

    def test_producer_or_protocol_drift_rejected(self):
        self.report["protocol"]["stable_steps"] = 11
        self.write_fixture()
        with self.assertRaisesRegex(ValueError, "provenance/protocol"):
            self.validate()
        self.report["protocol"] = asdict(Protocol())
        self.report["producer_sha256"] = "changed-producer"
        self.write_fixture()
        with self.assertRaisesRegex(ValueError, "provenance/protocol"):
            self.validate()

    def test_native_source_and_payload_hash_drift_rejected(self):
        (self.bpp / "task.py").write_text("changed source")
        with self.assertRaisesRegex(ValueError, "Native physical"):
            self.validate()

    def test_cached_pose_clock_and_postaction_mapping_rejected(self):
        self.refs["source_eef_cached_time"] += 0.002
        self.write_fixture()
        with self.assertRaisesRegex(ValueError, "clock"):
            self.validate()
        self.refs["source_eef_cached_time"] -= 0.002
        self.refs["query_action_source_index"] -= 1
        self.write_fixture()
        with self.assertRaisesRegex(ValueError, "post-action"):
            self.validate()

    def test_withheld_visual_observability_cannot_be_promoted(self):
        self.report["visual_observability_validated"] = True
        self.write_fixture()
        with self.assertRaisesRegex(ValueError, "provenance/protocol"):
            self.validate()

    def test_rehashed_consistent_clock_shift_rejected_by_source(self):
        for name in ("observation_time", "physical_reference_time", "source_eef_cached_time"):
            self.refs[name] += 1
        self.write_fixture()
        with self.assertRaisesRegex(ValueError, "actual source states"):
            self.validate()

    def test_rehashed_truncated_episode_cannot_count_as_verified(self):
        n = 20
        self.audit = {key: value[:n] for key, value in self.audit.items()}
        self.refs = {key: value[:n] for key, value in self.refs.items()}
        self.report["queried_observations"] = n
        self.report["unavailable_final_observation_index"] = n
        self.write_fixture()
        with self.assertRaisesRegex(ValueError, "complete declared original episode"):
            self.validate()

    def test_path_components_in_source_demo_key_rejected(self):
        for name in ("../escape", "/absolute", "demo_1/extra", "demo_1\\extra", ".", ".."):
            episode = {**self.episode, "demo_key": name}
            with self.assertRaisesRegex(ValueError, "without path components"):
                train_episodes({"episodes": [episode]})

    def test_rehashed_relabeling_with_false_baseline_rejected(self):
        changed = build_privileged_recovery_targets(self.audit, protocol=Protocol(), reference_index=1)
        del changed["valid_imitation_action"]
        self.refs.update(changed)
        self.report["preclosure_reference_observation_index"] = 1
        self.report["first_close_action_source_index"] = 2
        self.write_fixture()
        with self.assertRaisesRegex(ValueError, "differs from actual source"):
            self.validate()

    def test_source_seed_is_not_an_unverified_receipt_claim(self):
        self.report["source_seed"] = 17
        self.write_fixture()
        with self.assertRaisesRegex(ValueError, "differs from actual source"):
            self.validate()


if __name__ == "__main__":
    unittest.main()
