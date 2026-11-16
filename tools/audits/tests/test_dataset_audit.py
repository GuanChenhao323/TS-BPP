"""Synthetic-fixture checks; never reads or changes a research dataset."""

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

import h5py
import numpy as np
import zarr

import tools.audits.dataset_audit as audit


OPTIONS = {"sample_rows": 3, "max_row_elements": 4096, "max_metadata_items": 200000}


class DatasetAuditTests(unittest.TestCase):
    def test_no_image_payload_read_even_without_known_codec(self):
        def forbidden(_):
            raise AssertionError("image payload must never be accessed")

        result = audit.describe_array("data/image", (20, 8, 8, 3), "uint8", (1, 8, 8, 3), forbidden, 3, 4096)
        self.assertEqual(result["payload_read"], "skipped_image_or_high_rank_array")
        result = audit.describe_array("obs/agentview_depth", (20, 8, 8), "float32", None, forbidden, 3, 4096)
        self.assertNotIn("sample", result)

    def test_sampling_finds_nonfinite_without_serializing_nan(self):
        data = np.array([[0.0, 1.0], [np.nan, 2.0], [3.0, np.inf]])
        result = audit.describe_array("data/action", data.shape, data.dtype, None, lambda i: data[i], 3, 4096)
        self.assertEqual(result["sample"]["nonfinite_count"], 2)
        json.dumps(result, allow_nan=False)

    def test_invalid_episode_boundaries(self):
        self.assertFalse(audit.episode_summary(np.array([3, 3, 5]))["valid"])
        self.assertFalse(audit.episode_summary(np.array([2.5, 4.5]))["valid"])
        self.assertEqual(audit.episode_summary(np.array([3, 7]))["length_min"], 3)

    def test_zarr_counts_segments_separately_from_episodes(self):
        with tempfile.TemporaryDirectory(prefix="tsbpp_audit_test_") as temp:
            path = Path(temp) / "synthetic.zarr"
            root = zarr.open_group(str(path), mode="w")
            meta = root.create_group("meta")
            data = root.create_group("data")
            labels = root.create_group("labels")
            for key, value in {
                "episode_ends": np.array([4, 8]),
                "episode_names": np.array(["demo_0", "demo_1"]),
                "task_names": np.array(["task_a", "task_a", "task_a"]),
                "task_lengths": np.array([2, 2, 4]),
                "task_data_ends": np.array([2, 4, 8]),
                "task_labels_ends": np.array([2, 4, 8]),
                "is_episode_error_correction": np.array([False, False]),
            }.items():
                meta.array(key, value)
            data.array("action", np.zeros((8, 3), dtype=np.float32))
            labels.array("boundary_angle", np.zeros((8, 1), dtype=np.float32))
            image = data.create_dataset("image", shape=(8, 8, 8, 3), dtype="uint8", chunks=(1, 8, 8, 3))
            del image
            metadata_path = path / "data/image/.zarray"
            spec = json.loads(metadata_path.read_text())
            spec["compressor"] = {"id": "nonexistent_codec_for_no_read_test"}
            metadata_path.write_text(json.dumps(spec))
            result = audit.audit_path(path, **OPTIONS)
            self.assertEqual(result["status"], "ok", result)
            self.assertEqual(result["episodes"]["count"], 2)
            self.assertEqual(result["tasks"]["unique_task_name_count"], 1)
            self.assertEqual(result["tasks"]["task_segment_count"], 3)
            self.assertEqual(result["tasks"]["demo_counts_by_task"], {"task_a": 2})
            self.assertIn("completion_target", result["features"]["sidecar_fields_not_found"])
            with self.assertRaises(ValueError):
                audit.main([str(path), "--out", str(path / "forbidden.json")])
            self.assertFalse((path / "forbidden.json").exists())

    def test_hdf5_metadata_markers_and_readonly_source(self):
        with tempfile.TemporaryDirectory(prefix="tsbpp_audit_test_") as temp:
            path = Path(temp) / "synthetic_demo.hdf5"
            with h5py.File(path, "w") as source:
                data = source.create_group("data")
                data.attrs["num_demos"] = 1
                data.attrs["total"] = 4
                data.attrs["env_info"] = '{"control_freq": 20}'
                demo = data.create_group("demo_0")
                demo.create_dataset("actions", data=np.zeros((4, 7)))
                demo.create_dataset("states", data=np.zeros((4, 15)))
                demo.create_dataset("rewards", data=[0, 0, 0, 1])
                demo.create_dataset("dones", data=[0, 0, 0, 1])
                obs = demo.create_group("obs")
                obs.create_dataset("ee_pos", data=np.zeros((4, 3)))
                obs.create_dataset("agentview_rgb", shape=(4, 8, 8, 3), dtype="uint8")
                obs.create_dataset("agentview_depth", shape=(4, 8, 8), dtype="float32")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            output = Path(temp) / "report.json"
            self.assertEqual(audit.main([str(path), "--out", str(output)]), 0)
            report = json.loads(output.read_text())
            result = report["datasets"][0]
            self.assertEqual(result["episodes"]["count"], 1)
            self.assertEqual(result["arrays"]["data/demo_0/actions"]["shape"], [4, 7])
            self.assertEqual(result["arrays"]["data/demo_0/rewards"]["sample"]["last_value"]["values"], [1])
            self.assertIn("not proof", result["arrays"]["data/demo_0/rewards"]["sample"]["warning"])
            self.assertEqual(result["features"]["depth_arrays"], ["data/demo_0/obs/agentview_depth"])
            self.assertEqual(result["features"]["recorded_time_parameters"]["data@env_info.control_freq"], 20)
            self.assertFalse(result["features"]["time_contract_verified"])
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), digest)
            report_bytes = output.read_bytes()
            with self.assertRaises(FileExistsError):
                audit.main([str(path), "--out", str(output)])
            self.assertEqual(output.read_bytes(), report_bytes)

    def test_bad_lengths_and_missing_path_are_reported(self):
        with tempfile.TemporaryDirectory(prefix="tsbpp_audit_test_") as temp:
            path = Path(temp) / "bad.hdf5"
            with h5py.File(path, "w") as source:
                demo = source.create_group("data/demo_0")
                demo.create_dataset("actions", shape=(4, 7), dtype="float32")
                demo.create_dataset("obs/ee_pos", shape=(3, 3), dtype="float32")
            result = audit.audit_path(path, **OPTIONS)
            self.assertEqual(result["status"], "issues_found")
            self.assertTrue(any("rows differ" in issue for issue in result["issues"]))
            output = Path(temp) / "errors.json"
            self.assertEqual(audit.main([str(Path(temp) / "missing.zarr"), "--out", str(output)]), 2)
            self.assertIn("FileNotFoundError", json.loads(output.read_text())["datasets"][0]["error"])


if __name__ == "__main__":
    unittest.main()
