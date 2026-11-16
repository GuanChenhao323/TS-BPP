"""Original post-action source contracts; no simulator or model is mocked."""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(_root), str(_root / "implementation")]

import unittest
import mujoco
import numpy as np
from tools.data.prepare_original_physical_pilot import (
    source_time_mapping, preclosure_reference, validate_task_binding, proprioception_error,
    cached_euler_position,
)


class OriginalSourceContractTests(unittest.TestCase):
    def setUp(self):
        self.states = np.zeros((5, 8))
        self.states[:, 0] = np.arange(5) * 0.05
        self.states[:, 1:] = np.arange(35).reshape(5, 7) * 0.001
        self.joints = np.vstack((self.states[1:, 1:], np.zeros((1, 7))))

    def test_original_mapping_excludes_unavailable_terminal(self):
        q, s, error = source_time_mapping(self.states, self.joints)
        np.testing.assert_array_equal(q, [0, 1, 2, 3])
        np.testing.assert_array_equal(s, [1, 2, 3, 4])
        self.assertEqual(error, 0)

    def test_reject_preaction_and_clock_mismatch(self):
        with self.assertRaises(ValueError):
            source_time_mapping(self.states, self.states[:, 1:])
        bad = self.states.copy()
        bad[3, 0] += 0.01
        with self.assertRaises(ValueError):
            source_time_mapping(bad, self.joints)

    def test_preclosure_baseline_is_before_actual_close(self):
        actions = np.zeros((5, 7))
        actions[:, -1] = [-1, -1, 1, 1, -1]
        self.assertEqual(preclosure_reference(actions, 4), (1, 2))
        actions[0, -1] = 1
        with self.assertRaises(ValueError):
            preclosure_reference(actions, 4)
        actions[:, -1] = -1
        with self.assertRaises(ValueError):
            preclosure_reference(actions, 4)

    def test_task_binding_rejects_wrong_goal_and_site(self):
        obj, site = "cream_cheese_1", "wooden_cabinet_1_top_side"
        metadata = {"execution_steps": ["Grasp " + obj, "Place " + obj + " " + site]}
        validate_task_binding(metadata, [["on", obj, site]], obj, site)
        with self.assertRaises(ValueError):
            validate_task_binding(metadata, [["on", obj, site]], obj, "main_table")
        with self.assertRaises(ValueError):
            validate_task_binding(metadata, [["on", obj, site], ["open", "drawer"]], obj, site)

    def test_proprioception_rejects_nan_and_broadcastable_shape(self):
        self.assertEqual(proprioception_error(np.zeros(3), np.zeros(3)), 0)
        with self.assertRaises(ValueError):
            proprioception_error(np.array([np.nan, 0, 0]), np.zeros(3))
        with self.assertRaises(ValueError):
            proprioception_error(np.zeros((1, 3)), np.zeros(3))

    def test_native_euler_cached_pose_and_saved_state_are_preserved(self):
        model = mujoco.MjModel.from_xml_string(
            '<mujoco><option timestep="0.002" integrator="Euler" gravity="0 0 0"/>'
            '<worldbody><body><joint type="hinge" axis="0 0 1"/>'
            '<geom type="sphere" size="0.1"/><site pos="0.2 0 0"/>'
            '</body></worldbody></mujoco>')
        data, scratch = mujoco.MjData(model), mujoco.MjData(model)
        data.qpos[0], data.qvel[0] = 0.2, 0.7
        mujoco.mj_step(model, data)
        source_cached_pose = data.site_xpos[0].copy()
        before = np.r_[data.qpos, data.qvel, data.time]
        mujoco.mj_forward(model, data)
        self.assertGreater(np.linalg.norm(data.site_xpos[0] - source_cached_pose), 1e-5)
        recovered = cached_euler_position(model, data, 0, scratch)
        np.testing.assert_allclose(recovered, source_cached_pose, atol=1e-15, rtol=0)
        np.testing.assert_array_equal(np.r_[data.qpos, data.qvel, data.time], before)
        model.opt.integrator = mujoco.mjtIntegrator.mjINT_RK4
        with self.assertRaises(ValueError):
            cached_euler_position(model, data, 0, scratch)


if __name__ == "__main__":
    unittest.main()
