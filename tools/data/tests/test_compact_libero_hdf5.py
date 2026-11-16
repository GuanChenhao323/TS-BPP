"""Small synthetic fixtures only; never touches downloaded research data."""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(_root), str(_root / "implementation")]


import json
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np

import tools.data.compact_libero_hdf5 as compact


class CompactHdf5Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="ts_bpp_compact_test_")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source.hdf5"
        with h5py.File(self.source, "w") as source:
            source.attrs["num_demos"] = np.int32(6)
            source.attrs["total"] = np.int64(sum(range(3, 9)))
            source.attrs["description"] = "synthetic only 合成"
            data = source.create_group("data")
            data.attrs["num_demos"] = 6
            data.attrs["total"] = sum(range(3, 9))
            data.attrs["problem_info"] = json.dumps({"language_instruction": "put bowl on plate"})
            data.attrs["env_args"] = json.dumps({"env_kwargs": {"control_freq": 20}})
            for i in range(6):
                length = i + 3
                demo = data.create_group(f"demo_{i * 2}")  # Preserve noncontiguous original IDs.
                demo.attrs["num_samples"] = length
                demo.attrs["model_file"] = "<model name='synthetic'/>"
                demo.attrs["init_state"] = np.array([i, 0.0, -0.0], dtype=np.float64)
                actions = np.arange(length * 7, dtype=np.float64).reshape(length, 7)
                actions.view(np.uint64)[0, 0] = 0x7FF8000000000012  # Nontrivial NaN payload.
                demo.create_dataset("actions", data=actions)
                for name in ("abs_actions", "states", "robot_states"):
                    demo.create_dataset(name, data=np.full((length, 7), i, dtype=np.float32))
                demo.create_dataset("rewards", data=np.arange(length, dtype=np.float32))
                demo.create_dataset("dones", data=np.arange(length) == length - 1)
                image = demo.create_dataset("obs/agentview_rgb", data=np.full((length, 12, 12, 3), i, dtype=np.uint8))
                image.attrs["view"] = "agent"
                demo.create_dataset("obs/eye_in_hand_rgb", data=np.full((length, 12, 12, 3), i + 2, dtype=np.uint8))
                demo.create_dataset("scalar", data=np.float32(i))
                demo.create_dataset("empty", shape=(0, 3), dtype="f4")
                demo.create_dataset("null", data=h5py.Empty("f4"))
                demo.create_dataset("fixed_string", data=np.array([b"x", b"yz"], dtype="S4"))

    def command(self, stem="canonical", split="train"):
        return ["--source", str(self.source), "--out", str(self.root / f"{stem}.hdf5"),
                "--manifest-out", str(self.root / f"{stem}.json"), "--task-uid", "fixture/task_a",
                "--source-sha256", compact.sha256_file(self.source), "--revision", "synthetic-revision",
                "--split", split, "--train-demos", "2", "--val-demos", "2"]

    def run_conversion(self, stem="canonical", split="train", command=None):
        code = compact.main(command or self.command(stem, split))
        return code, json.loads((self.root / f"{stem}.json").read_text())

    def assert_failed_without_output(self, code, report, stem="canonical"):
        self.assertEqual(code, 2, report)
        self.assertEqual(report["status"], "error")
        self.assertFalse(report["verified"])
        self.assertFalse((self.root / f"{stem}.hdf5").exists())
        self.assertFalse((self.root / f"{stem}.hdf5.partial").exists())

    def test_train_round_trip_all_fields_counts_attributes_and_source_unchanged(self):
        before = compact.sha256_file(self.source), compact.identity(self.source)
        code, report = self.run_conversion()
        self.assertEqual(code, 0, report)
        self.assertTrue(report["verified"])
        self.assertEqual(report["language"], "put bowl on plate")
        self.assertEqual(report["selection"]["source_demo_count"], 6)
        parts = report["selection"]["partitions"]
        self.assertEqual(len(parts["train"]), 2)
        self.assertEqual(len(parts["val"]), 2)
        self.assertFalse(set(parts["train"]) & set(parts["val"]))
        self.assertEqual({x["role"] for x in report["episodes"]}, {"train", "val"})
        with h5py.File(self.source, "r") as source, h5py.File(self.root / "canonical.hdf5", "r") as target:
            selected = set(parts["train"] + parts["val"])
            self.assertEqual(set(target["data"]), selected)
            expected_total = sum(source[f"data/{name}/actions"].shape[0] for name in selected)
            for path in ("/", "/data"):
                self.assertEqual(int(target[path].attrs["num_demos"]), 4)
                self.assertEqual(int(target[path].attrs["total"]), expected_total)
            for name in selected:
                self.assertEqual(set(source[f"data/{name}"]), set(target[f"data/{name}"]))
                image = target[f"data/{name}/obs/agentview_rgb"]
                self.assertEqual(image.chunks, (1, 12, 12, 3))
                self.assertEqual((image.compression, image.compression_opts), ("gzip", 4))
                np.testing.assert_array_equal(compact.byte_view(source[f"data/{name}/actions"][:]),
                                              compact.byte_view(target[f"data/{name}/actions"][:]))
        self.assertEqual(before, (compact.sha256_file(self.source), compact.identity(self.source)))
        self.assertEqual(report["canonical"]["sha256"], compact.sha256_file(self.root / "canonical.hdf5"))
        self.assertTrue(all(x["bitwise_verified"] and x["source_sha256"] == x["canonical_sha256"] for x in report["arrays"].values()))

    def test_test_split_keeps_actual_demos_and_selection_is_deterministic(self):
        code, report = self.run_conversion(split="test")
        self.assertEqual(code, 0, report)
        self.assertEqual(len(report["episodes"]), 6)
        self.assertEqual({x["role"] for x in report["episodes"]}, {"test"})
        demos = report["selection"]["source_demo_names"]
        a = compact.select_demos(demos, "task_a", "train", 2, 2)
        b = compact.select_demos(list(reversed(demos)), "task_a", "train", 3, 2)
        self.assertEqual(a["val"], b["val"])
        self.assertEqual(a["train"], b["train"][:2])

    def test_default_25_demos_fails_on_real_six_not_assumed_fifty(self):
        command = self.command()[:-4]
        code, report = self.run_conversion(command=command)
        self.assert_failed_without_output(code, report)
        self.assertIn("found 6, require 25", report["error"])

    def test_missing_actions_and_sha_mismatch_fail_with_json(self):
        with h5py.File(self.source, "r+") as source:
            del source["data/demo_0/actions"]
        code, report = self.run_conversion()
        self.assert_failed_without_output(code, report)
        self.assertIn("Missing required dataset", report["error"])
        command = self.command("bad_hash")
        command[command.index("--source-sha256") + 1] = "0" * 64
        code, report = self.run_conversion("bad_hash", command=command)
        self.assert_failed_without_output(code, report, "bad_hash")
        self.assertIn("SHA256 mismatch", report["error"])

    def test_existing_output_partial_and_manifest_are_untouched(self):
        for suffix in (".hdf5", ".hdf5.partial"):
            target = self.root / ("canonical" + suffix)
            target.write_bytes(b"must preserve existing artifact")
            before = target.read_bytes(), target.stat().st_mtime_ns
            code, report = self.run_conversion()
            self.assertEqual(code, 2)
            self.assertEqual(before, (target.read_bytes(), target.stat().st_mtime_ns))
            target.unlink()
            (self.root / "canonical.json").unlink()
        manifest = self.root / "canonical.json"
        manifest.write_text("existing report")
        before = manifest.read_bytes(), manifest.stat().st_mtime_ns
        with self.assertRaises(FileExistsError):
            compact.main(self.command())
        self.assertEqual(before, (manifest.read_bytes(), manifest.stat().st_mtime_ns))

    def test_external_soft_links_vds_and_references_fail(self):
        mutations = {
            "external": lambda f: f.__setitem__("extra", h5py.ExternalLink("missing.h5", "/data")),
            "soft": lambda f: f.__setitem__("extra", h5py.SoftLink("/data")),
            "reference": lambda f: f.create_dataset("extra", data=np.array([f["data"].ref], dtype=h5py.ref_dtype)),
        }
        for name, mutate in mutations.items():
            with self.subTest(name=name):
                with h5py.File(self.source, "r+") as source:
                    mutate(source)
                code, report = self.run_conversion(name)
                self.assert_failed_without_output(code, report, name)
                with h5py.File(self.source, "r+") as source:
                    del source["extra"]
        with h5py.File(self.source, "r+") as source:
            layout = h5py.VirtualLayout(shape=(2,), dtype="i4")
            layout[:] = h5py.VirtualSource("missing.h5", "values", shape=(2,))
            source.create_virtual_dataset("extra", layout)
        code, report = self.run_conversion("vds")
        self.assert_failed_without_output(code, report, "vds")
        self.assertIn("VDS", report["error"])

    def test_verification_detects_corruption_and_removes_only_owned_partial(self):
        original = compact.copy_dataset

        def corrupt(source, parent, name):
            digest = original(source, parent, name)
            if name == "rewards":
                parent[name][0] = -999
            return digest

        with patch.object(compact, "copy_dataset", side_effect=corrupt):
            code, report = self.run_conversion()
        self.assert_failed_without_output(code, report)
        self.assertIn("bitwise verification failed", report["error"])
        self.assertTrue(self.source.exists())

    def test_publication_race_does_not_replace_new_destination(self):
        original_link = compact.os.link

        def race(partial, output):
            output.write_bytes(b"created by someone else")
            return original_link(partial, output)

        with patch.object(compact.os, "link", side_effect=race):
            code, report = self.run_conversion()
        self.assertEqual(code, 2)
        self.assertFalse(report["verified"])
        self.assertEqual((self.root / "canonical.hdf5").read_bytes(), b"created by someone else")
        self.assertFalse((self.root / "canonical.hdf5.partial").exists())

    def test_slice_planner_respects_payload_bound(self):
        with h5py.File(self.source, "r+") as source:
            data = source.create_dataset("large_contiguous", shape=(100, 128, 128, 3), dtype="u1")
            spans = list(compact.slices(data))
            self.assertGreater(len(spans), 0)
            for span in spans:
                self.assertLessEqual((span.stop - span.start) * 128 * 128 * 3, compact.SLICE_BYTES)


if __name__ == "__main__":
    unittest.main()
