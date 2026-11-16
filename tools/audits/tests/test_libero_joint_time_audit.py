"""Synthetic checks; no real data or simulator required."""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(_root), str(_root / "implementation")]

import unittest

import numpy as np

from tools.audits.libero_joint_time_audit import offset_errors, summarize, verify_state_layout


class JointTimeAuditTests(unittest.TestCase):
    def test_detects_one_step_ahead_and_excludes_boundaries(self):
        q = np.arange(20, dtype=float)[:, None] * np.arange(1, 8)[None, :]
        obs = np.concatenate((q[1:], q[-1:]))
        indices, motion, errors = offset_errors(obs, q)
        self.assertEqual(indices.tolist(), list(range(2, 18)))
        self.assertTrue(np.all(motion > 1e-3))
        self.assertEqual(summarize(errors)["best_offset"], 1)
        self.assertEqual(summarize(errors)["offsets"]["1"]["rmse_rad"], 0)

    def test_stationary_has_no_motion_and_no_unique_best(self):
        q = np.zeros((10, 7))
        _, motion, errors = offset_errors(q, q)
        self.assertTrue(np.all(motion == 0))
        self.assertIsNone(summarize(errors)["best_offset"])
        self.assertEqual(summarize(errors[motion > 1e-4])["frames"], 0)

    def test_exact_xml_layout_and_reject_wrong_prefix_or_width(self):
        joints = ''.join(f'<joint name="robot0_joint{i}" type="hinge"/>' for i in range(1, 8))
        xml = '<mujoco><worldbody><body>' + joints + '</body></worldbody></mujoco>'
        self.assertEqual(verify_state_layout(xml, 15)["flattened_indices"], list(range(1, 8)))
        with self.assertRaises(ValueError):
            verify_state_layout(xml.replace('robot0_joint1', 'other_joint'), 15)
        with self.assertRaises(ValueError):
            verify_state_layout(xml, 16)
        self.assertEqual(verify_state_layout(xml.replace('type="hinge"', ''), 15)["nq"], 7)
        with self.assertRaises(ValueError):
            verify_state_layout(xml.replace('<worldbody>', '<default><joint type="slide"/></default><worldbody>'), 15)


if __name__ == "__main__":
    unittest.main()
