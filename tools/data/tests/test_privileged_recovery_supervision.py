"""Meaningful physical counterexamples for offline P diagnostic references."""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(_root), str(_root / "implementation")]


import unittest

import numpy as np

from tools.data.collect_libero_recovery import Protocol
from tools.data.privileged_recovery_supervision import build_privileged_recovery_targets


def recorded_audit(n=60):
    obj = np.zeros((n, 7), dtype=np.float64)
    obj[:, 2], obj[:, 6] = 0.8, 1
    eef = np.zeros((n, 3), dtype=np.float64)
    eef[:, 2] = 0.82
    obj[1:21, 2] += 0.04
    eef[1:, 2] += 0.04
    contact = np.zeros(n, dtype=np.bool_)
    contact[1:21] = True
    return dict(object_pose=obj, eef_pos=eef, grasp_contact=contact,
                left_finger_contact=contact.copy(), right_finger_contact=contact.copy(),
                task_goal=np.zeros(n, dtype=np.bool_),
                place_predicate=np.zeros(n, dtype=np.bool_))


class PrivilegedRecoveryTests(unittest.TestCase):
    def test_achieved_event_and_current_hold_diverge_after_drop(self):
        result = build_privileged_recovery_targets(recorded_audit(), protocol=Protocol(), reference_index=0)
        self.assertEqual(result["current_hold_target"][20], 1)
        self.assertEqual(result["current_hold_weight"][20], 1)
        self.assertEqual(result["current_hold_target"][30], 0)
        self.assertEqual(result["current_hold_weight"][30], 1)
        self.assertEqual(result["grasp_event_target"][30], 1)
        self.assertEqual(result["first_grasp_evidence_end_index"][30], 10)
        self.assertEqual(result["current_hold_weight"][21], 0)
        self.assertFalse(result["valid_imitation_action"].any())
        self.assertFalse(result["visual_observability_validated"].any())

    def test_future_audit_frames_cannot_change_earlier_targets(self):
        audit = recorded_audit()
        full = build_privileged_recovery_targets(audit, protocol=Protocol(), reference_index=0)
        prefix = build_privileged_recovery_targets({k: v[:31] for k, v in audit.items()},
                                                  protocol=Protocol(), reference_index=0)
        for key in prefix:
            np.testing.assert_array_equal(prefix[key], full[key][:len(prefix[key])])

    def test_event_keeps_original_evidence_and_drop_keeps_fixed_ten_frames(self):
        result = build_privileged_recovery_targets(recorded_audit(), protocol=Protocol(stable_steps=20),
                                                  reference_index=0)
        self.assertEqual(result["grasp_event_evidence_start_index"][40], 1)
        self.assertEqual(result["grasp_event_evidence_end_index"][40], 20)
        self.assertEqual(result["current_hold_weight"][30], 1)
        self.assertEqual(result["current_hold_evidence_start_index"][30], 21)
        self.assertEqual(result["current_hold_evidence_end_index"][30], 30)
        for name in ("grasp_event", "current_hold", "stable_goal"):
            valid = result[name + "_weight"] > 0
            self.assertTrue((result[name + "_evidence_end_index"][valid]
                             <= result["obs_source_index"][valid]).all())

    def test_transient_contact_loss_and_single_finger_contact_are_unknown(self):
        audit = recorded_audit()
        audit["left_finger_contact"][21:] = True
        result = build_privileged_recovery_targets(audit, protocol=Protocol(), reference_index=0)
        self.assertTrue((result["current_hold_weight"][21:] == 0).all())

    def test_contact_loss_without_relative_separation_is_not_drop(self):
        audit = recorded_audit()
        audit["object_pose"][21:, 2] = 0.84
        result = build_privileged_recovery_targets(audit, protocol=Protocol(), reference_index=0)
        self.assertEqual(result["current_hold_weight"][-1], 0)

    def test_no_successful_grasp_does_not_fabricate_event_or_negative_hold(self):
        audit = recorded_audit()
        for key in ("grasp_contact", "left_finger_contact", "right_finger_contact"):
            audit[key][:] = False
        result = build_privileged_recovery_targets(audit, protocol=Protocol(), reference_index=0)
        self.assertFalse(result["grasp_event_weight"].any())
        self.assertFalse(result["current_hold_weight"].any())

    def test_goal_requires_stable_predicates_release_and_motion(self):
        audit = recorded_audit()
        audit["task_goal"][30:] = True
        result = build_privileged_recovery_targets(audit, protocol=Protocol(), reference_index=0)
        self.assertEqual(result["stable_goal_weight"][-1], 0)
        audit["place_predicate"][30:] = True
        result = build_privileged_recovery_targets(audit, protocol=Protocol(), reference_index=0)
        self.assertEqual(result["stable_goal_target"][-1], 1)
        self.assertEqual(result["current_hold_weight"][-1], 0)
        audit["object_pose"][-1, 0] += 0.01
        result = build_privileged_recovery_targets(audit, protocol=Protocol(), reference_index=0)
        self.assertEqual(result["stable_goal_weight"][-1], 0)

    def test_source_dims_types_finiteness_and_reference_are_strict(self):
        with self.assertRaisesRegex(ValueError, "integer frame count"):
            build_privileged_recovery_targets(recorded_audit(), protocol=Protocol(stable_steps=10.0),
                                              reference_index=0)
        for key, value in (("eef_pos", np.zeros((60, 2))),
                           ("task_goal", np.zeros(60, dtype=np.float32)),
                           ("object_pose", np.full((60, 7), np.nan))):
            audit = recorded_audit()
            audit[key] = value
            with self.assertRaises(ValueError):
                build_privileged_recovery_targets(audit, protocol=Protocol(), reference_index=0)
        for index in (-1, 60, True):
            with self.assertRaises(ValueError):
                build_privileged_recovery_targets(recorded_audit(), protocol=Protocol(), reference_index=index)


if __name__ == "__main__":
    unittest.main()
