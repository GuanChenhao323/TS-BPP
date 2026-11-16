"""Synthetic contract checks; never evidence of real-data model performance."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.trainers.train_ts_structure_pilot import compile_structure_labels, PilotSupervision
from tsbpp.canonical_joint_batch import SupervisionRequest


def references():
    values = dict(observation_time=np.arange(80, dtype=np.float64) * .05,
                  obs_source_index=np.arange(80))
    for name, start, end in (("current_hold", 20, 55), ("stable_goal", 65, 79)):
        values[name + "_weight"] = np.zeros(80)
        values[name + "_target"] = np.full(80, np.nan)
        values[name + "_weight"][start:end + 1] = 1
        values[name + "_target"][start:end + 1] = 1
    return values


class PilotLabelTests(unittest.TestCase):
    def test_unknowns_do_not_become_negative_states_or_effects(self):
        refs = references()
        provider = PilotSupervision({uid:dict(source_sha256="a" * 64) for uid in ("p", "q")},
                                    {"p":refs, "q":refs}, "b" * 64, "c" * 64)
        for index, expected in ((3, [0., 0.]), (30, [1., 0.]), (70, [0., 1.])):
            sidecar = provider(SupervisionRequest("p", ("q",), "train", "d" * 64,
                               (index,), ((index * .05 - .2, index * .05),),
                               attempt_references=(None,), comparison_references=(None,)))
            self.assertEqual(sidecar.locator_targets[0].tolist(), expected)
            self.assertEqual(float(sidecar.locator_weights[0]), float(index != 3))
            self.assertEqual(sidecar.effect_targets.shape, (1, 0))
            self.assertFalse(sidecar.effect_weights.any())
            self.assertEqual(sidecar.provenance.label_source, "privileged_offline")

    def test_boundaries_are_first_stable_endpoints_not_persistent_positives(self):
        result = compile_structure_labels(references())
        self.assertEqual(result["boundary_targets"], [1., 1., 0.])
        self.assertAlmostEqual(sum(result["boundary_windows"][0])/2, 1.)
        self.assertAlmostEqual(sum(result["boundary_windows"][1])/2, 3.25)
        self.assertEqual(result["boundary_windows"][2], [1.5, 2.25])
        self.assertEqual(result["boundary_weights"], [8., 8., 1.])

    def test_discontinuous_physical_labels_are_refused(self):
        refs = references()
        refs["current_hold_weight"][30] = 0
        with self.assertRaisesRegex(ValueError, "contiguous"):
            compile_structure_labels(refs)

    def test_conflicting_known_states_and_shifted_indices_are_refused(self):
        refs = references()
        reports = {uid:dict(source_sha256="a" * 64) for uid in ("p", "q")}
        provider = PilotSupervision(reports, {"p":references(), "q":refs}, "b"*64, "c"*64)
        refs["stable_goal_weight"][30] = 1
        refs["stable_goal_target"][30] = 1
        request = SupervisionRequest("p", ("q",), "train", "d"*64, (30,), ((1., 1.5),),
                                     attempt_references=(None,), comparison_references=(None,))
        with self.assertRaisesRegex(ValueError, "conflict"):
            provider(request)
        refs["stable_goal_weight"][30] = 0
        refs["obs_source_index"][30] = 31
        with self.assertRaisesRegex(ValueError, "identity"):
            provider(request)


if __name__ == "__main__":
    unittest.main()
