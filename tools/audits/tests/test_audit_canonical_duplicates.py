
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

from tools.audits.audit_canonical_duplicates import (CORE_FIELDS, audit, bddl_fingerprints,
    check_snapshot_stable, episode_fingerprint, freeze_manifests, read_frozen_snapshot)


def array_record(value="a", shape=(5, 7), dtype="float64"):
    return {"shape": list(shape), "dtype": dtype, "source_sha256": value * 64,
            "canonical_sha256": value * 64, "bitwise_verified": True}


def task(uid, split):
    return {"task_uid": uid, "split": split, "suite": "chain", "revision": "revision",
            "source_sha256": "f" * 64, "path": "demonstration_data/" + uid + "/a_demo.hdf5"}


def manifest(uid, split, role):
    return {"status": "success", "verified": True, "canonical_published": True,
            "task_uid": uid, "split": split,
            "source": {"observed_sha256": "f" * 64, "expected_sha256": "f" * 64, "revision": "revision"},
            "episodes": [{"demo_key": "demo_0", "episode_uid": uid + "::demo_0", "role": role, "length": 5}],
            "selection": {"source_demo_count": 1, "partitions": {key: ["demo_0"] if key == role else [] for key in ("train", "val", "test")}},
            "arrays": {"/data/demo_0/" + field: array_record() for field in CORE_FIELDS}}


def receipt(uid):
    return {"path": uid + ".manifest.json", "sha256": "e" * 64}


class DuplicateAuditTests(unittest.TestCase):
    def test_shape_dtype_field_names_and_verification_are_identity(self):
        arrays = {"actions": array_record(), "states": array_record()}
        expected = episode_fingerprint(arrays, 5, ("actions", "states"))
        for field, value in (("shape", [5, 8]), ("dtype", "float32")):
            changed = copy.deepcopy(arrays)
            changed["states"][field] = value
            self.assertNotEqual(expected, episode_fingerprint(changed, 5, ("actions", "states")))
        arrays["states"]["bitwise_verified"] = False
        self.assertIsNone(episode_fingerprint(arrays, 5, ("actions", "states")))

    def test_missing_and_length_mismatch_not_eligible(self):
        self.assertIsNone(episode_fingerprint({"actions": array_record()}, 5, CORE_FIELDS))
        self.assertIsNone(episode_fingerprint({"actions": array_record(shape=(4, 7))}, 5, ("actions",)))

    def test_cross_task_cross_role_duplicate_is_found_despite_distinct_uids(self):
        plan = {"files": [task("first", "train"), task("second", "test")],
                "train_demos_per_task": 1, "validation_demos_per_task": 0}
        first, second = manifest("first", "train", "train"), manifest("second", "test", "test")
        result = audit([(receipt("first"), first), (receipt("second"), second)], plan, {"rows": []})
        self.assertEqual(result["episode_contract_errors"], [])
        group = result["episode_duplicate_groups"]["dynamics_core"][0]
        self.assertTrue(group["cross_task"] and group["cross_role"] and group["cross_source_directory"])
        self.assertEqual(group["roles"], ["test", "train"])

    def test_copy_receipt_is_not_a_second_episode(self):
        one = manifest("first", "train", "train")
        plan = {"files": [task("first", "train")], "train_demos_per_task": 1, "validation_demos_per_task": 0}
        result = audit([(receipt("first"), one), (receipt("copy"), copy.deepcopy(one))], plan, {"rows": []})
        self.assertEqual(result["coverage"]["episode_roles"], {"train": 1})
        self.assertEqual(len(result["redundant_manifest_copies"]), 1)
        self.assertEqual(result["episode_duplicate_groups"]["all_stored_arrays"], [])

    def test_same_robot_motion_not_hidden_by_different_scene_states(self):
        plan = {"files": [task("first", "train"), task("second", "test")],
                "train_demos_per_task": 1, "validation_demos_per_task": 0}
        first, second = manifest("first", "train", "train"), manifest("second", "test", "test")
        second["arrays"]["/data/demo_0/states"] = array_record("b")
        result = audit([(receipt("first"), first), (receipt("second"), second)], plan, {"rows": []})
        self.assertEqual(len(result["episode_duplicate_groups"]["actions_robot_proprio"]), 1)
        self.assertEqual(result["episode_duplicate_groups"]["dynamics_core"], [])

    def test_conflicting_uid_and_partition_reported(self):
        one = manifest("first", "train", "train")
        two = copy.deepcopy(one)
        two["arrays"]["/data/demo_0/actions"] = array_record("b")
        one["selection"]["partitions"]["train"] = []
        plan = {"files": [task("first", "train")], "train_demos_per_task": 1, "validation_demos_per_task": 0}
        result = audit([(receipt("first"), one), (receipt("copy"), two)], plan, {"rows": []})
        self.assertEqual(len(result["invalid_manifests"]), 1)
        self.assertEqual(len(result["episode_contract_errors"]), 1)

    def test_bddl_normalizes_only_stated_bookkeeping(self):
        source = '(define (problem A) (:language "task; words") (:init (At x 0.1)) (:goal (And (Open a) (Close b))))'
        comment = source.replace("(:init", "; ignored\n  (:init")
        self.assertEqual(bddl_fingerprints(source), bddl_fingerprints(comment))
        renamed = source.replace("problem A", "problem B").replace("task; words", "other")
        self.assertEqual(bddl_fingerprints(source)["normalized_task_definition_sha256"],
                         bddl_fingerprints(renamed)["normalized_task_definition_sha256"])
        self.assertNotEqual(bddl_fingerprints(source)["normalized_full_sha256"],
                            bddl_fingerprints(renamed)["normalized_full_sha256"])
        for changed in (source.replace("0.1", "0.2"), source.replace("(Open a) (Close b)", "(Close b) (Open a)")):
            self.assertNotEqual(bddl_fingerprints(source)["normalized_task_definition_sha256"],
                                bddl_fingerprints(changed)["normalized_task_definition_sha256"])

    def test_frozen_snapshot_excludes_late_files_and_detects_changed_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = root / "first.manifest.json"
            first.write_text(json.dumps({"task_uid": "first"}))
            snapshot, records = freeze_manifests(root)
            snapshot_path = root / "snapshot.json"
            snapshot_path.write_text(json.dumps(snapshot))
            (root / "late.manifest.json").write_text(json.dumps({"task_uid": "late"}))
            self.assertEqual(len(records), 1)
            self.assertEqual(len(read_frozen_snapshot(snapshot_path)[1]), 1)
            self.assertEqual(check_snapshot_stable(snapshot), [])
            first.write_text(json.dumps({"task_uid": "changed"}))
            self.assertEqual(len(check_snapshot_stable(snapshot)), 1)
            with self.assertRaisesRegex(ValueError, "no longer matches"):
                read_frozen_snapshot(snapshot_path)


if __name__ == "__main__":
    unittest.main()
