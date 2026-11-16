"""Pure index and publication checks; no simulator, GPU, SSH or HDF5 reader."""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(_root), str(_root / "implementation")]


import hashlib
import json
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import tools.data.causal_time_sidecar as sidecar


class CausalIndexTests(unittest.TestCase):
    def test_invalid_lengths_are_rejected(self):
        for length in (0, -1, True, False, 2.0, "2", 1_000_001):
            with self.subTest(length=length), self.assertRaises(ValueError):
                sidecar.post_action_indices(length)

    def test_single_observation_has_only_a_real_terminal(self):
        arrays = sidecar.post_action_indices(1)
        for key in ("obs_source_index", "act_source_index", "history_end_index"):
            self.assertEqual(arrays[key].shape, (0,))
        self.assertEqual(int(arrays["terminal_obs_source_index"]), 0)
        self.assertFalse(arrays["action_has_stored_pre_obs"][0])

    def test_two_observations_exclude_first_action_and_preserve_last(self):
        arrays = sidecar.post_action_indices(2)
        np.testing.assert_array_equal(arrays["obs_source_index"], [0])
        np.testing.assert_array_equal(arrays["act_source_index"], [1])
        np.testing.assert_array_equal(arrays["history_end_index"], [0])
        np.testing.assert_array_equal(arrays["action_has_stored_pre_obs"], [False, True])
        self.assertEqual(int(arrays["terminal_obs_source_index"]), 1)

    def test_prefix_invariance_and_no_future_query_or_action_history(self):
        short, long = sidecar.post_action_indices(9), sidecar.post_action_indices(100)
        for key in ("obs_source_index", "act_source_index", "history_end_index"):
            np.testing.assert_array_equal(short[key], long[key][:8])
        self.assertTrue(np.all(long["obs_source_index"] < long["act_source_index"]))
        self.assertTrue(np.all(long["history_end_index"] < long["act_source_index"]))
        self.assertTrue(np.all(long["obs_source_index"] < long["terminal_obs_source_index"]))
        self.assertEqual(long["act_source_index"][-1], 99)
        for action, history_end in zip(short["act_source_index"], short["history_end_index"]):
            complete_effect_actions = np.arange(1, history_end + 1)
            self.assertTrue(np.all(complete_effect_actions < action))

    def test_npz_roundtrip_has_no_pickle_or_semantic_label(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "indices"
            manifest = sidecar.write_sidecars(
                [{"source_uid": "reviewed::demo_1", "split": "train", "raw_length": 7}], out,
                evidence_suite_sha256="fixed-evidence")
            entry = json.loads((out / "episodes.jsonl").read_text())
            with np.load(out / entry["arrays_path"], allow_pickle=False) as arrays:
                self.assertEqual(set(arrays.files), set(sidecar.post_action_indices(7)))
                self.assertFalse(any(arrays[key].dtype.hasobject for key in arrays.files))
                self.assertEqual(int(arrays["terminal_obs_source_index"]), 6)
            self.assertIsNone(entry["terminal_success"])
            self.assertIsNone(entry["terminal_action_source_index"])
            self.assertFalse(entry["effect_labels_generated"])
            self.assertEqual(manifest["query_count"], 6)
            self.assertTrue((out / "manifest.json").is_file())
            self.assertFalse((out / "manifest.pending.json").exists())

    def test_existing_output_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "indices"
            out.mkdir()
            sentinel = out / "existing"
            sentinel.write_bytes(b"must remain")
            with self.assertRaises(FileExistsError):
                sidecar.write_sidecars([{"source_uid": "a", "split": "train", "raw_length": 4}], out,
                                       evidence_suite_sha256="evidence")
            self.assertEqual(sentinel.read_bytes(), b"must remain")
            self.assertEqual(list(out.iterdir()), [sentinel])

    def test_test_split_and_duplicate_uids_rejected_before_creation(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "indices"
            for episodes in ([{"source_uid": "a", "split": "test", "raw_length": 2}],
                             [{"source_uid": "a", "split": "train", "raw_length": 2}] * 2):
                with self.assertRaises(ValueError):
                    sidecar.write_sidecars(episodes, out, evidence_suite_sha256="evidence")
                self.assertFalse(out.exists())

    def test_unreviewed_evidence_rejected_before_source_access(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "suite.json"
            path.write_text("{}")
            with patch.object(sidecar, "verify_task") as verify:
                with self.assertRaisesRegex(ValueError, "allowlist"):
                    sidecar.load_audited_episodes(path)
                verify.assert_not_called()

    def test_mixed_roles_preserve_each_evidence_source(self):
        episodes = [{"source_uid": "a", "split": "train", "role": "train", "raw_length": 3,
                     "evidence_suite_sha256": "train-evidence"},
                    {"source_uid": "b", "split": "val", "role": "val", "raw_length": 5,
                     "evidence_suite_sha256": "val-evidence"}]
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "indices"
            manifest = sidecar.write_sidecars(episodes, out,
                evidence_suite_sha256=["train-evidence", "val-evidence"])
            self.assertEqual(manifest["role_counts"], {"train": 1, "val": 1})
            self.assertNotIn("evidence_suite_sha256", manifest)
            self.assertEqual(manifest["evidence_suite_sha256s"], ["train-evidence", "val-evidence"])
            entries = [json.loads(line) for line in (out / "episodes.jsonl").read_text().splitlines()]
            self.assertEqual([entry["split"] for entry in entries], ["train", "val"])
            self.assertEqual([entry["evidence_suite_sha256"] for entry in entries],
                             ["train-evidence", "val-evidence"])

    def test_mixed_bundle_missing_or_wrong_evidence_and_wrong_role_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "indices"
            for episode in (
                {"source_uid": "a", "split": "val", "raw_length": 2},
                {"source_uid": "a", "split": "val", "raw_length": 2, "evidence_suite_sha256": "unknown"},
                {"source_uid": "a", "split": "val", "role": "train", "raw_length": 2,
                 "evidence_suite_sha256": "a"},
            ):
                with self.assertRaises(ValueError):
                    sidecar.write_sidecars([episode], out, evidence_suite_sha256=["a", "b"])
                self.assertFalse(out.exists())

    def test_reviewed_val_suite_keeps_role_and_checks_exact_report_identity(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); source = root / "source.hdf5"; bddl = root / "task.bddl"
            source.write_bytes(b"fixture"); bddl.write_text("fixture")
            source_stat = {"size_bytes": source.stat().st_size, "mtime_ns": source.stat().st_mtime_ns}
            episodes = [{"episode_uid": f"t::demo_{i}", "demo_key": f"demo_{i}", "role": "val", "length": 7}
                        for i in range(5)]
            published = root / "published.json"
            published.write_text(json.dumps({"split": "train", "status": "success", "verified": True,
                "task_uid": "t", "canonical": {"bytes": 7, "sha256": "canonical"}, "episodes": episodes}))
            task = {"task_uid": "t", "split": "train", "episodes": episodes, "canonical_path": str(source),
                    "manifest_path": str(published), "manifest_sha256": hashlib.sha256(published.read_bytes()).hexdigest(),
                    "canonical_sha256_recorded": "canonical", "bddl_path": str(bddl)}
            runs = []
            for episode in episodes:
                report = root / (episode["demo_key"] + ".json")
                report.write_text(json.dumps({"status": "completed_diagnostic_only", "source_stat_unchanged": True,
                    "source_path": str(source), "demo": episode["demo_key"], "input_contract": {"demo_length": 7},
                    "source_stat_before": source_stat}))
                runs.append({"episode_uid": episode["episode_uid"], "role": "val", "exit_code": 0,
                             "output": str(report), "report_sha256": hashlib.sha256(report.read_bytes()).hexdigest()})
            suite = root / "suite.json"
            suite.write_text(json.dumps({"status": "completed_diagnostic_only", "plan": {"episode_role": "val", "tasks": [task]}, "runs": runs}))
            sha = hashlib.sha256(suite.read_bytes()).hexdigest()
            with patch.dict(sidecar.REVIEWED_SUITES, {sha: "val"}):
                loaded = sidecar.load_audited_episodes(suite)
                self.assertEqual({e["split"] for e in loaded}, {"val"})
                self.assertEqual({e["canonical_source_split"] for e in loaded}, {"train"})
                self.assertEqual({e["evidence_suite_sha256"] for e in loaded}, {sha})
                # A changed report cannot enter a bundle under the previous evidence.
                report.write_text("{}")
                with self.assertRaisesRegex(ValueError, "hash mismatch"):
                    sidecar.load_audited_episodes(suite)


if __name__ == "__main__":
    unittest.main()
