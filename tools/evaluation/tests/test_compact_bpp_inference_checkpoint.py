"""Tiny CPU fixtures only; no actual dataset/checkpoint/GPU/network access."""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(_root), str(_root / "implementation")]

from collections import OrderedDict
import copy
import hashlib
import json
import tempfile
import unittest
from unittest.mock import patch

import dill
import numpy as np
from omegaconf import OmegaConf
import torch

import tools.evaluation.compact_bpp_inference_checkpoint as compact


class CompactCheckpointTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="tsbpp-compact-checkpoint-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source.ckpt"
        base = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        base.view(torch.int32)[0, 0] = 0x7FC00012  # Preserve noncanonical NaN payload.
        base[0, 1] = -0.0
        model = OrderedDict(weight=base, transposed=base.t(), sliced=base[:, 1:],
                            normalizer=torch.tensor([0., 1.], dtype=torch.float64),
                            _extra_training_split_info={"task/demo": True, "task/val": False},
                            metadata_bytes=b"model opaque metadata")
        model._metadata = OrderedDict({"": {"version": 1}, "normalizer": {"version": 2}})
        cfg = OmegaConf.create({"seed": 42, "interpolation": "${seed}", "unresolved": "${unavailable:x}",
                                "model": {"_target_": "keep.original.Policy"}, "ratio": -0.0})
        OmegaConf.set_readonly(cfg, True)
        self.payload = {"cfg": cfg, "state_dicts": {"model": model,
                          "optimizer": {"state": {0: {"step": torch.tensor(3.), "exp_avg": torch.ones(200),
                                                       "exp_avg_sq": torch.ones(200)}}, "param_groups": [{"lr": .01}]},
                          "unknown_auxiliary_model": {"weight": torch.arange(2)}},
                        "pickles": {"epoch": dill.dumps(4), "_output_dir": dill.dumps("/original/run")},
                        "unknown_top_level_metadata": {"bytes": b"unchanged", "array": np.array([-0., np.nan]), "scalar": np.int64(7)}}
        torch.save(self.payload, self.source, pickle_module=dill)

    def command(self, stem="out", inspect=False):
        result = ["--source", str(self.source), "--expected-source-sha256", compact.sha256(self.source),
                  "--source-hf-repo", "synthetic/fixture", "--source-hf-path", "source.ckpt",
                  "--source-hf-revision", "synthetic-fixture-only", "--report", str(self.root / (stem + ".json"))]
        return result + (["--inspect-only"] if inspect else ["--out", str(self.root / (stem + ".ckpt"))])

    def run_tool(self, stem="out", inspect=False, command=None):
        code = compact.main(command or self.command(stem, inspect))
        return code, json.loads((self.root / (stem + ".json")).read_text())

    def test_retained_model_config_pickles_extra_keys_and_aliases_are_lossless(self):
        before = compact.identity(self.source), compact.sha256(self.source)
        code, report = self.run_tool()
        self.assertEqual(code, 0, report)
        self.assertEqual(report["status"], "verified")
        self.assertEqual(report["removed_keys"], ["state_dicts.optimizer"])
        self.assertEqual(report["retained_state_dict_keys"], ["model", "unknown_auxiliary_model"])
        self.assertFalse(report["source_deleted"])
        self.assertEqual(before, (compact.identity(self.source), compact.sha256(self.source)))
        actual = compact.load_checkpoint(self.root / "out.ckpt")
        expected = compact.retain_inference_payload(compact.load_checkpoint(self.source))
        compact.verify_retained(expected, actual)
        self.assertTrue(OmegaConf.is_readonly(actual["cfg"]))
        self.assertEqual(actual["cfg"]._get_node("unresolved")._value(), "${unavailable:x}")
        self.assertEqual(actual["pickles"], self.payload["pickles"])
        self.assertEqual(actual["state_dicts"]["model"]._metadata, self.payload["state_dicts"]["model"]._metadata)
        self.assertEqual(report["output_sha256"], compact.sha256(self.root / "out.ckpt"))
        self.assertEqual(report["output_bytes"], report["counted_output_bytes"])
        self.assertFalse(list(self.root.glob("*.partial")))

    def test_inspection_counts_exact_saved_size_without_creating_checkpoint(self):
        before = compact.identity(self.source), compact.sha256(self.source)
        code, inspection = self.run_tool("inspect", inspect=True)
        self.assertEqual(code, 0, inspection)
        self.assertEqual(inspection["status"], "inspected_only")
        self.assertFalse(inspection["output_written"])
        self.assertFalse((self.root / "inspect.ckpt").exists())
        self.assertEqual(before, (compact.identity(self.source), compact.sha256(self.source)))
        _, actual = self.run_tool()
        self.assertEqual(inspection["counted_output_bytes"], actual["output_bytes"])
        self.assertEqual(inspection["model_storage"]["unique_storages"], 2)

    def test_wrong_source_hash_fails_before_deserialization(self):
        command = self.command()
        command[command.index("--expected-source-sha256") + 1] = "0" * 64
        with patch.object(compact, "load_checkpoint", side_effect=AssertionError("must not load")):
            code, report = self.run_tool(command=command)
        self.assertEqual(code, 2)
        self.assertIn("SHA256 mismatch", report["error"]["message"])
        self.assertFalse((self.root / "out.ckpt").exists())

    def test_existing_output_and_report_remain_unchanged(self):
        output = self.root / "out.ckpt"
        output.write_bytes(b"existing unique weights")
        before = compact.identity(output), output.read_bytes()
        code, report = self.run_tool()
        self.assertEqual(code, 2)
        self.assertEqual(before, (compact.identity(output), output.read_bytes()))
        report_path = self.root / "out.json"
        record = compact.identity(report_path), report_path.read_bytes()
        with self.assertRaises(FileExistsError):
            compact.main(self.command())
        self.assertEqual(record, (compact.identity(report_path), report_path.read_bytes()))

    def test_tensor_nan_payload_signed_zero_and_nontensor_mutations_are_detected(self):
        left = compact.retain_inference_payload(compact.load_checkpoint(self.source))
        for mutation in ("tensor", "split", "cfg", "pickles", "metadata", "alias"):
            right = copy.deepcopy(left)
            model = right["state_dicts"]["model"]
            if mutation == "tensor":
                model["weight"].view(torch.int32)[0, 0] = 0x7FC00013
            elif mutation == "split":
                model["_extra_training_split_info"]["task/demo"] = False
            elif mutation == "cfg":
                OmegaConf.set_readonly(right["cfg"], False)
            elif mutation == "pickles":
                right["pickles"]["epoch"] = dill.dumps(5)
            elif mutation == "metadata":
                model._metadata[""]["version"] = 99
            elif mutation == "alias":
                model["weight"] = model["weight"].clone()
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                compact.verify_retained(left, right)

    def test_byte_cap_and_failed_verification_never_publish_partial(self):
        command = self.command()
        code, _ = self.run_tool(command=command + ["--max-output-bytes", "1"])
        self.assertEqual(code, 2)
        self.assertFalse((self.root / "out.ckpt").exists())
        with patch.object(compact, "verify_retained", side_effect=ValueError("injected mismatch")):
            code, report = self.run_tool("failed")
        self.assertEqual(code, 2)
        self.assertEqual(report["error"]["message"], "injected mismatch")
        self.assertFalse((self.root / "failed.ckpt").exists())
        self.assertFalse(list(self.root.glob("*.partial")))
        sentinel = self.root / "unrelated.partial"
        sentinel.write_bytes(b"must stay")
        with patch.object(compact.tempfile, "mkstemp", side_effect=OSError("injected create failure")):
            code, _ = self.run_tool("creation")
        self.assertEqual(code, 2)
        self.assertEqual(sentinel.read_bytes(), b"must stay")

    def test_publication_race_cannot_overwrite_new_target(self):
        original = compact.os.link
        def appear_before_link(source, output):
            Path(output).write_bytes(b"other writer")
            return original(source, output)
        with patch.object(compact.os, "link", side_effect=appear_before_link):
            code, report = self.run_tool()
        self.assertEqual(code, 2)
        self.assertEqual((self.root / "out.ckpt").read_bytes(), b"other writer")
        self.assertFalse(list(self.root.glob("*.partial")))

    def test_already_compact_and_unknown_root_schema_do_not_create_duplicates(self):
        for source in ({"state_dicts": {"model": {}}}, compact.retain_inference_payload(self.payload)):
            with self.assertRaises(ValueError):
                compact.retain_inference_payload(source)


if __name__ == "__main__":
    unittest.main()
