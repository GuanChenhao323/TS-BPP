"""Typed physical-GPU authorization checks before formal data preparation."""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(_root), str(_root / "implementation")]

import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import tools.trainers.train_bpp_formal as launcher


class FormalLauncherAuthorizationTests(unittest.TestCase):
    def arguments(self, output, world_size):
        return SimpleNamespace(out=output, world_size=world_size,
                               plan=Path("unused-plan.json"),
                               sidecar=Path("unused-sidecar.json"), suite="chain")

    def test_invalid_world_sizes_fail_before_data_reads_or_publication(self):
        with tempfile.TemporaryDirectory(prefix="tsbpp-gpu-authorization-") as temporary:
            output = Path(temporary) / "new-run"
            for world_size in (0, 9, True, False, 1.0, "8"):
                with self.subTest(world_size=world_size), patch.object(
                        launcher, "selection_from_snapshot") as selection:
                    with self.assertRaisesRegex(ValueError, "integer world_size 1..8"):
                        launcher.prepare(self.arguments(output, world_size))
                    selection.assert_not_called()
                    self.assertFalse(output.exists())

    def test_valid_world_sizes_reach_data_validation_without_publication(self):
        with tempfile.TemporaryDirectory(prefix="tsbpp-gpu-authorization-") as temporary:
            output = Path(temporary) / "new-run"
            for world_size in (1, 6, 8):
                with self.subTest(world_size=world_size), patch.object(
                        launcher, "selection_from_snapshot",
                        side_effect=RuntimeError("data validation reached")) as selection:
                    with self.assertRaisesRegex(RuntimeError, "data validation reached"):
                        launcher.prepare(self.arguments(output, world_size))
                    selection.assert_called_once_with(
                        Path("unused-plan.json"), Path("unused-sidecar.json"), "chain")
                    self.assertFalse(output.exists())

    def test_existing_output_is_rejected_at_eight_gpus_before_data_reads(self):
        with tempfile.TemporaryDirectory(prefix="tsbpp-gpu-authorization-") as temporary:
            output = Path(temporary)
            with patch.object(launcher, "selection_from_snapshot") as selection:
                with self.assertRaisesRegex(ValueError, "new run directory"):
                    launcher.prepare(self.arguments(output, 8))
                selection.assert_not_called()
            self.assertEqual(list(output.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
