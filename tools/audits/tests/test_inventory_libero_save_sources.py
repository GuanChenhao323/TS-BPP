"""Metadata provenance is retained, and only the listed train groups are opened."""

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

from tools.audits.inventory_libero_save_sources import identity, inspect_source


class InventoryTests(unittest.TestCase):
    def test_only_train_clock_and_metadata_are_read_and_exact_parent_is_preserved(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); path = root / "task.hdf5"; manifest = root / "manifest.json"
            with h5py.File(path, "w") as h:
                data = h.create_group("data")
                data.attrs["env_args"] = json.dumps({"env_kwargs": {"bddl_file_name": "/producer/run123/bddl/a.bddl", "control_freq": 20}})
                data.attrs["bddl_file_name"] = "/producer/run123/bddl/a.bddl"
                demo = data.create_group("demo_1")
                demo.create_dataset("states", data=np.array([[.5, 1.], [.55, 2.]]))
                demo.attrs["model_file"] = '<mujoco><asset><mesh file="/old/libero/libero/assets/a.msh"/></asset></mujoco>'
                demo["rgb"] = h5py.ExternalLink("must_not_open.hdf5", "/rgb")
                data["val_forbidden"] = h5py.ExternalLink("must_not_open.hdf5", "/val")
            manifest.write_text("{}")
            record = {"path": str(path), "source_stat": identity(path), "manifest_path": str(manifest),
                      "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
                      "source_directory": "directory", "task_uid": "t",
                      "train_episodes": [{"demo_key": "demo_1", "episode_uid": "t::demo_1", "role": "train", "length": 2}]}
            result = inspect_source(record)
            self.assertEqual(result["signature"]["stored_bddl_parent"], "/producer/run123/bddl")
            self.assertEqual(result["signature"]["initial_state_clocks"], [.5])
            self.assertEqual(result["signature"]["libero_xml_asset_prefixes"], ["/old/libero/libero/assets/"])
            self.assertTrue(result["source_stat_unchanged"])
            manifest.write_text('{"changed": true}')
            with self.assertRaises(ValueError): inspect_source(record)


if __name__ == "__main__":
    unittest.main()
