"""Fail-fast path/configuration contracts for explicit execution migration."""
from pathlib import Path
import sys
import tempfile
import unittest

from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from migrate_perf15_state import require_disjoint_roots, scientific_configuration


class Perf15MigrationTests(unittest.TestCase):
    def test_state_and_original_source_cannot_receive_migration_outputs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            originals = [root / "old_run", root / "old_state", root / "old_source"]
            for protected in originals:
                for output in [protected, protected / "child", root]:
                    with self.assertRaises(ValueError):
                        require_disjoint_roots((output, root / "next_source"), originals)
            self.assertEqual(list(root.iterdir()), [])

    def test_new_run_and_source_are_disjoint(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            originals = [root / "old_run"]
            with self.assertRaises(ValueError):
                require_disjoint_roots((root / "new", root / "new/source"), originals)
            require_disjoint_roots((root / "new_run", root / "new_source"), originals)
            self.assertEqual(list(root.iterdir()), [])

    def test_only_execution_binding_fields_are_ignored(self):
        cfg = OmegaConf.create(dict(training=dict(num_epochs=7), loss=dict(effect=.1),
            training_state=dict(from_state=None, protocol=dict(method_id="W-CRPA",
                implementation_files={"source.py": "old"},
                executed_ts_package={"files": {"source.py": "old"}},
                native_libero_config=dict(path="old", sha256="same")))))
        expected = scientific_configuration(cfg)
        cfg.training_state.from_state = "new"
        cfg.training_state.protocol.implementation_files["source.py"] = "new"
        cfg.training_state.protocol.executed_ts_package.files["source.py"] = "new"
        cfg.training_state.protocol.native_libero_config.path = "new"
        self.assertEqual(scientific_configuration(cfg), expected)
        cfg.loss.effect = .2
        self.assertNotEqual(scientific_configuration(cfg), expected)


if __name__ == "__main__":
    unittest.main()
