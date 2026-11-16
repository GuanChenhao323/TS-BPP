"""Bounded runner role and idle-GPU safeguards; no SSH or simulator."""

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

import tools.audits.run_libero_alignment_suite as runner


class RunnerTests(unittest.TestCase):
    def test_gpu_zero_invalid_type_and_out_of_range_are_rejected_before_sources(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); plan = root / "plan.json"
            for index in (0, -1, 8, True, "1"):
                plan.write_text(json.dumps({"physical_gpu": index, "tasks": [{}]}))
                with patch.object(runner.sys, "argv", ["runner", "--plan", str(plan), "--out-dir", str(root / "out"), "--bpp-root", str(root)]):
                    with self.assertRaises(ValueError): runner.main()
            self.assertFalse((root / "out").exists())

    def test_idle_driver_baseline_requires_both_process_checks(self):
        responses = ["1, GPU-test, 4, 0", "", "# gpu pid type\n1 - - - -\n"]
        with patch.object(runner.subprocess, "check_output", side_effect=responses):
            self.assertEqual(runner.gpu_check(1)["physical_gpu"], 1)
        for query, compute, pmon in [
            ("1, GPU-test, 9, 0", "", "1 - -"),
            ("1, GPU-test, 4, 1", "", "1 - -"),
            ("1, GPU-test, 4, 0", "GPU-test, 20, python, 4", "1 - -"),
            ("1, GPU-test, 4, 0", "", "1 20 G 0 0"),
        ]:
            with self.subTest(query=query, compute=compute, pmon=pmon):
                with patch.object(runner.subprocess, "check_output", side_effect=[query, compute, pmon]):
                    with self.assertRaises(RuntimeError):
                        runner.gpu_check(1)

    def test_val_requires_all_five_exact_published_roles_and_train_task(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, bddl, manifest = root / "demo.hdf5", root / "demo.bddl", root / "manifest.json"
            source.write_bytes(b"fixture"); bddl.write_text("fixture")
            episodes = [{"episode_uid": f"t::{i}", "role": "val", "demo_key": f"demo_{i}", "length": 8}
                        for i in range(5)]
            record = {"split": "train", "status": "success", "verified": True, "task_uid": "t",
                      "canonical": {"sha256": "sha", "bytes": 7}, "episodes": episodes}
            manifest.write_text(json.dumps(record))
            task = {"manifest_path": str(manifest), "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
                    "split": "train", "task_uid": "t", "canonical_sha256_recorded": "sha",
                    "canonical_path": str(source), "bddl_path": str(bddl), "episodes": episodes}
            runner.verify_task(task, "val")
            for role in ("train", "test"):
                with self.assertRaises(ValueError): runner.verify_task(task, role)
            task["episodes"] = episodes[:4]
            with self.assertRaises(ValueError): runner.verify_task(task, "val")


if __name__ == "__main__":
    unittest.main()
