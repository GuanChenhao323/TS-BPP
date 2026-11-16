"""Counterexamples for the observation pilot's diagnostic interpretation."""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(_root), str(_root / "implementation")]

import unittest
import hashlib
import json
import tempfile

import numpy as np

from tools.audits.audit_observation_feasibility import change_diagnostic, load_reference


class ChangeDiagnosticTests(unittest.TestCase):
    def test_reference_selects_window_without_looking_at_change_scores(self):
        intervals = np.array([[0, 7], [2, 9], [4, 11], [6, 13]])
        norms = np.array([100., 3., 2., 1.])
        result = change_diagnostic(intervals, norms, [7, 8], 4)
        self.assertEqual(result["reference_selected_obs_interval"], [4, 11])
        self.assertEqual(result["rank_best"], 3)
        self.assertFalse(result["top1_contains_reference_onset"])
        self.assertFalse(result["interpreted_as_completion"])

    def test_equal_distance_cut_uses_earlier_window_and_reports_tied_ranks(self):
        intervals = np.array([[0, 7], [2, 9], [4, 11]])
        result = change_diagnostic(intervals, np.array([1., 2., 2.]), [6, 7], 4)
        self.assertEqual(result["reference_selected_obs_interval"], [2, 9])
        self.assertEqual((result["rank_best"], result["rank_worst"]), (1, 2))

    def test_future_window_is_only_an_offline_reference_diagnostic(self):
        result = change_diagnostic(np.array([[0, 7]]), np.array([1.]), [3, 4], 4)
        self.assertEqual(result["reference_selected_obs_interval"][1], 7)
        self.assertFalse(result["interpreted_as_completion"])

    def test_invalid_measurements_and_unrepresented_onset_are_rejected(self):
        windows = np.array([[0, 7], [2, 9]])
        for norms in (np.array([np.nan, 1.]), np.array([-1., 1.]), np.array([1.])):
            with self.subTest(norms=norms), self.assertRaises(ValueError):
                change_diagnostic(windows, norms, [3, 4], 4)
        with self.assertRaises(ValueError):
            change_diagnostic(windows, np.ones(2), [19, 20], 4)
        with self.assertRaises(ValueError):
            change_diagnostic(windows, np.ones(2), [3, 5], 4)
        with self.assertRaises(ValueError):
            change_diagnostic(windows[::-1], np.ones(2), [3, 4], 4)


class ReferenceBindingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        sources, entries = [], []
        report_path = root / "tail_report.json"
        for index in range(3):
            uid = f"synthetic-fixture::demo_{index}"
            image = root / f"demo_{index}.png"
            image.write_bytes(f"synthetic-image-{index}".encode())
            image_sha = hashlib.sha256(image.read_bytes()).hexdigest()
            receipt = {"dataset": f"/data/demo_{index}/obs/agentview_rgb",
                       "sha256": "a" * 64, "shape": [10, 128, 128, 3], "dtype": "uint8",
                       "matches_published_array_sha256": True}
            source = {"episode_uid": uid, "role": "train", "raw_length": 10,
                      "selected_obs_indices": list(range(10)),
                      "source_manifest_sha256": "b" * 64, "time_binding": "synthetic-clock",
                      "observation_array_receipt": receipt,
                      "sheet": {"path": image.name, "sha256": image_sha}}
            sources.append(source)
            entries.append({"source_uid": uid, "role": "train", "raw_length": 10,
                            "onset_obs_interval": [5, 6], "visible_off_interval": [3, 5],
                            "visible_on_interval": [6, 9], "review_material_path": str(image),
                            "review_material_sha256": image_sha, "review_report_path": str(report_path),
                            "observation_array_receipt": dict(receipt),
                            "source_hash": "b" * 64, "time_source_id": "synthetic-clock"})
        report_path.write_text(json.dumps({"episodes": sources}), encoding="utf-8")
        report_sha = hashlib.sha256(report_path.read_bytes()).hexdigest()
        for item in entries:
            item["review_report_sha256"] = report_sha
        self.reference = {"schema_version": "tsbpp-model-visual-eval-reference-1",
                          "usage": "quality_diagnostic_only", "reviewer_kind": "model_visual_review",
                          "qualifies_training_source": False, "blind_to_feature_scores": True,
                          "entries": entries}
        self.path = root / "reference.json"

    def load_current(self):
        self.path.write_text(json.dumps(self.reference), encoding="utf-8")
        return load_reference(self.path, hashlib.sha256(self.path.read_bytes()).hexdigest())

    def test_valid_reference_is_diagnostic_only(self):
        ref, entries = self.load_current()
        self.assertEqual(len(entries), 3)
        self.assertFalse(ref["qualifies_training_source"])

    def test_different_valid_episode_image_cannot_be_rebound(self):
        first, other = self.reference["entries"][:2]
        for key in ("review_material_path", "review_material_sha256"):
            first[key] = other[key]
        with self.assertRaisesRegex(ValueError, "does not belong"):
            self.load_current()

    def test_report_array_receipt_and_clock_are_not_caller_owned(self):
        first = self.reference["entries"][0]
        first["observation_array_receipt"]["sha256"] = "c" * 64
        with self.assertRaisesRegex(ValueError, "does not belong"):
            self.load_current()
        first["observation_array_receipt"]["sha256"] = "a" * 64
        first["time_source_id"] = "different-clock"
        with self.assertRaisesRegex(ValueError, "does not belong"):
            self.load_current()

    def test_empty_reversed_and_unreviewed_ranges_do_not_pass(self):
        first = self.reference["entries"][0]
        for interval in ([8, 5], [-1, 5], [3., 5], [True, 5]):
            with self.subTest(interval=interval):
                first["visible_off_interval"] = interval
                with self.assertRaises(ValueError):
                    self.load_current()
        first["visible_off_interval"] = [3, 5]
        first["visible_on_interval"] = [6, 10]
        with self.assertRaises(ValueError):
            self.load_current()

    def test_physical_or_training_promotion_is_rejected(self):
        self.reference["qualifies_training_source"] = True
        with self.assertRaises(ValueError):
            self.load_current()

    def test_rehashed_reference_cannot_hide_a_modified_report(self):
        report = Path(self.reference["entries"][0]["review_report_path"])
        report.write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "provenance changed"):
            self.load_current()


if __name__ == "__main__":
    unittest.main()
