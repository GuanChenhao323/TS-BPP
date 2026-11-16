"""CPU-only recovery contracts; no LIBERO import or environment/GPU creation."""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(_root), str(_root / "implementation")]

import ast
from dataclasses import replace
import hashlib
import json
import tempfile
from types import SimpleNamespace
import unittest

import h5py
import numpy as np

import tools.data.collect_libero_recovery as recovery


class FakeEnv:
    def __init__(self, miss=True):
        self.sim = self
        self.data = self
        self.time = 0.0
        self.ee = np.array([0.0, 0.0, 0.1])
        self.obj = self.ee.copy()
        self.grasp = False
        self.goal = False
        self.miss = miss
        self.resets = 0

    def get_state(self):
        value = np.r_[self.time, self.ee, self.obj, float(self.grasp), float(self.goal)]
        return SimpleNamespace(flatten=lambda: value.copy())

    def _get_observations(self):
        return {"agentview_image": np.full((2, 2, 3), round(self.time * 20) % 255, dtype=np.uint8),
                "robot0_eye_in_hand_image": np.zeros((2, 2, 3), dtype=np.uint8),
                "robot0_eef_pos": self.ee.copy(), "robot0_eef_quat": np.array([0., 0., 0., 1.]),
                "robot0_joint_pos": np.zeros(7), "robot0_gripper_qpos": np.zeros(2),
                "forbidden_hidden_state": np.array([1234.])}

    def step(self, action):
        if action[-1] < 0:
            self.grasp = False
        elif abs(self.ee[0] - self.obj[0]) < 0.001 or not self.miss:
            self.grasp = True
        delta = np.asarray(action[:3])
        self.ee += delta
        if self.grasp:
            self.obj += delta
        self.time += 0.05
        return self._get_observations(), 0.0, False, {}


def audit(env, obs):
    return {"object_pose": np.r_[env.obj, 0., 0., 0., 1.], "grasp_contact": np.bool_(env.grasp),
            "left_finger_contact": np.bool_(env.grasp), "right_finger_contact": np.bool_(env.grasp),
            "task_goal": np.bool_(env.goal), "place_predicate": np.bool_(env.goal)}


class FakeExpert:
    def __init__(self, recorder):
        self.env = recorder

    def move_from_to(self, *args, **kwargs):
        return True

    def move_to_pose(self, pose, close_gripper=False, **kwargs):
        self.env.step(np.r_[pose[:3] - self.env.env.ee, 0., 0., 0., 1. if close_gripper else -1.])
        return True

    def complete_stage(self, previous, stage, **kwargs):
        if stage.startswith("Grasp"):
            self.move_to_pose(np.r_[self.env.env.obj, 0., 0., 0., 1.])
            recovery.hold(self.env, 1, True)
        else:
            # Fake goal effect happens within a real step, not through recorder bypass.
            original = self.env.env.step
            def goal_step(action):
                output = original(action)
                self.env.env.goal = True
                return output
            self.env.env.step = goal_step
            recovery.hold(self.env, 1, False)
            self.env.env.step = original
        return True


class TransportFailureExpert(FakeExpert):
    """Controlled physical effects happen ONLY inside real recorded steps."""
    failure_steps = 10
    drop_steps = 10
    failed_place_calls = 1
    failure_goal = False
    separation_m = 0.03

    def __init__(self, recorder):
        super().__init__(recorder)
        self.place_calls = 0
        self.regrasp_calls = 0

    def complete_stage(self, previous, stage, **kwargs):
        if stage.startswith("Grasp"):
            self.regrasp_calls += 1
            return super().complete_stage(previous, stage, **kwargs)
        self.place_calls += 1
        if self.place_calls > self.failed_place_calls:
            return super().complete_stage(previous, stage, **kwargs)
        env = self.env.env
        original = env.step
        relative = env.obj - env.ee
        step_index = 0

        def failure_step(action):
            nonlocal step_index
            result = original(action)
            step_index += 1
            if step_index > self.failure_steps - self.drop_steps:
                env.grasp = False
                env.obj = env.ee + relative + np.array([0., 0., -self.separation_m])
            env.goal = self.failure_goal
            return result

        env.step = failure_step
        try:
            recovery.hold(self.env, self.failure_steps, closed=True)
        finally:
            env.step = original
        return False


NATIVE = SimpleNamespace(get_robot_poses_at_current_state=lambda env: np.r_[env.env.ee.copy(), 0., 0., 0., 1.])


class RecoveryTests(unittest.TestCase):
    def test_native_call_logs_exact_pose_and_kwargs_without_changing_inputs(self):
        pose = np.array([.123456789, -.03, .51, 0., 0., .6, .8], dtype=np.float64)
        original = pose.copy()
        kwargs = {"close_gripper": True, "pos_threshold": .003,
                  "max_steps": 100, "stage": None, "label": "fixed_target"}
        with tempfile.TemporaryDirectory() as tmp:
            recorder = recovery.ContinuousRecorder(FakeEnv(), tmp, audit, 2)
            try:
                def move_to_pose(actual_pose, **actual_kwargs):
                    self.assertIs(actual_pose, pose)
                    self.assertEqual(actual_kwargs, kwargs)
                    recovery.hold(recorder, 1, closed=actual_kwargs["close_gripper"])
                    return np.bool_(True)
                # Exercise both legal argument spellings; numpy keyword poses
                # must be serialized too, without converting controller inputs.
                first = recovery.call_native(recorder, "positional_pose", move_to_pose, pose, **kwargs)
                second = recovery.call_native(recorder, "keyword_pose", move_to_pose, actual_pose=pose, **kwargs)
                self.assertIsInstance(first, np.bool_)
                self.assertIsInstance(second, np.bool_)
                np.testing.assert_array_equal(pose, original)
            finally:
                recorder.close()
            events = [json.loads(line) for line in (Path(tmp) / "events.jsonl").read_text().splitlines()]
            self.assertEqual([item["event"] for item in events],
                             ["native_call_start", "native_call_end"] * 2)
            for index, item in enumerate(events):
                is_keyword = index >= 2
                self.assertEqual(item["arguments"], [] if is_keyword else [original.tolist()])
                self.assertEqual(item["keyword_arguments"],
                                 {**kwargs, "actual_pose": original.tolist()} if is_keyword else kwargs)
                self.assertEqual(item["start_action_index"], 1 if is_keyword else 0)
                if item["event"] == "native_call_end":
                    self.assertTrue(item["returned"])
                    self.assertEqual(item["end_action_index"], 2 if is_keyword else 1)

    def test_failed_place_preserves_held_state_without_extra_open_actions(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = FakeEnv(miss=False)
            recorder = recovery.ContinuousRecorder(env, tmp, audit, 200)
            try:
                recovery.hold(recorder, 1, closed=True)
                self.assertTrue(env.grasp)
                before, steps, rows = recorder.state(), recorder.steps, len(recorder.rows)
                failed_expert = SimpleNamespace(complete_stage=lambda *args, **kwargs: False)
                result = recovery.finish_place(failed_expert, recorder, "Grasp bowl", "Place bowl plate",
                                               recovery.Protocol())
                self.assertEqual(recorder.steps, steps)
                self.assertEqual(len(recorder.rows), rows)
                np.testing.assert_array_equal(recorder.state(), before)
                self.assertTrue(env.grasp)
                self.assertFalse(result["controller_reported_success"])
                self.assertFalse(result["stable_goal_audit"])
                self.assertEqual(result["goal_audit_status"], "not_run_controller_failed")
                self.assertEqual(result["goal_window_steps"], 0)
                self.assertIsNone(result["goal_window_object_motion_m"])
            finally:
                recorder.close()
            with h5py.File(Path(tmp) / "trajectory.hdf5") as trajectory:
                self.assertEqual(trajectory["actions"][:, -1].tolist(), [1.])

    def test_successful_place_keeps_native_release_and_stable_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = FakeEnv(miss=False)
            recorder = recovery.ContinuousRecorder(env, tmp, audit, 200)
            protocol = recovery.Protocol()
            try:
                recovery.hold(recorder, 1, closed=True)
                before = recorder.steps
                result = recovery.finish_place(FakeExpert(recorder), recorder, "Grasp bowl", "Place bowl plate",
                                               protocol)
                # Fake native place uses one step; the original post-place open
                # audit still executes exactly stable_steps additional steps.
                self.assertEqual(recorder.steps - before, 1 + protocol.stable_steps)
                self.assertTrue(result["controller_reported_success"])
                self.assertTrue(result["stable_goal_audit"])
                self.assertEqual(result["goal_window_steps"], protocol.stable_steps)
            finally:
                recorder.close()
            with h5py.File(Path(tmp) / "trajectory.hdf5") as trajectory:
                self.assertEqual(trajectory["actions"][-protocol.stable_steps:, -1].tolist(),
                                 [-1.] * protocol.stable_steps)

    def run_trial(self, directory, miss=True, expert_class=FakeExpert,
                  recovery_protocol="missed-grasp-retry-v1", max_steps=200):
        env = FakeEnv(miss)
        recorder = recovery.ContinuousRecorder(env, directory, audit, max_steps)
        try:
            result = recovery.collect_trial(expert_class(recorder), NATIVE, recorder,
                                            ["Grasp bowl", "Place bowl plate"],
                                            replace(recovery.Protocol(), max_steps=max_steps),
                                            recovery_protocol=recovery_protocol)
            self.assertEqual(env.resets, 0)
            return result, recorder.steps
        finally:
            recorder.close()

    def test_continuous_miss_retry_success_and_time_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            result, steps = self.run_trial(tmp)
            self.assertEqual(result["outcome"], "missed_grasp_then_recovered")
            self.assertTrue(result["missed_grasp_observed"])
            self.assertTrue(result["recovery_attempted"])
            with h5py.File(Path(tmp) / "trajectory.hdf5") as f, h5py.File(Path(tmp) / "audit.hdf5") as a:
                self.assertEqual(set(f["obs"]), set(recovery.OBS_KEYS))
                self.assertEqual(len(f["actions"]), steps)
                self.assertEqual(len(f["obs/agentview_image"]), steps + 1)
                np.testing.assert_array_equal(f["action_times"][:], f["observation_times"][:-1])
                self.assertTrue(np.all(np.diff(f["observation_times"][:]) > 0))
                self.assertTrue(f["action_valid"][:].all())
                self.assertEqual(len(a["states"]), steps + 1)
                self.assertFalse(a["native_done"][:].any())
                self.assertEqual(a["native_reward"][:].sum(), 0)
                self.assertTrue(a["task_goal"][-1])
                self.assertNotIn("task_goal", f)
                self.assertNotIn("attempt", f)
            events = [json.loads(line) for line in (Path(tmp) / "events.jsonl").read_text().splitlines()]
            names = [item["event"] for item in events]
            self.assertLess(names.index("attempt_audit"), names.index("retry_start"))

    def test_intervention_that_grasps_is_not_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            result, _ = self.run_trial(tmp, miss=False)
            self.assertEqual(result["outcome"], "success_without_miss")
            self.assertFalse(result["missed_grasp_observed"])
            self.assertFalse(result["recovery_attempted"])

    def test_transport_protocol_held_object_failure_does_not_open_or_retry(self):
        class HeldFailure(TransportFailureExpert):
            drop_steps = 0
        with tempfile.TemporaryDirectory() as tmp:
            result, steps = self.run_trial(tmp, miss=False, expert_class=HeldFailure,
                                           recovery_protocol="transport-drop-retry-v1")
            self.assertEqual(result["outcome"], "ambiguous_transport_failure_preserved")
            self.assertEqual(result["transport_drop_audit"]["classification"], "ambiguous_contact_or_transient_loss")
            self.assertFalse(result["recovery_attempted"])
            self.assertEqual(steps, result["initial_place_audit"]["native_place_end_action_index"])
            with h5py.File(Path(tmp) / "trajectory.hdf5") as trajectory, h5py.File(Path(tmp) / "audit.hdf5") as hidden:
                self.assertTrue(hidden["grasp_contact"][-1])
                self.assertEqual(trajectory["actions"][-10:, -1].tolist(), [1.] * 10)

    def test_transport_protocol_single_frame_contact_loss_does_not_retry(self):
        class TransientLoss(TransportFailureExpert):
            drop_steps = 1
        with tempfile.TemporaryDirectory() as tmp:
            result, steps = self.run_trial(tmp, miss=False, expert_class=TransientLoss,
                                           recovery_protocol="transport-drop-retry-v1")
            self.assertEqual(result["transport_drop_audit"]["classification"], "ambiguous_contact_or_transient_loss")
            self.assertEqual(result["transport_drop_audit"]["evidence"]["contact_frames"]["left_finger_contact"], 9)
            self.assertFalse(result["recovery_attempted"])
            self.assertEqual(steps, result["initial_place_audit"]["native_place_end_action_index"])

    def test_transport_drop_retries_once_preserving_native_failure_and_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            result, steps = self.run_trial(tmp, miss=False, expert_class=TransportFailureExpert,
                                           recovery_protocol="transport-drop-retry-v1")
            self.assertEqual(result["outcome"], "transport_drop_then_recovered")
            self.assertFalse(result["missed_grasp_observed"])
            self.assertTrue(result["transport_drop_observed"])
            self.assertEqual(result["recovery_attempt_count"], 1)
            self.assertTrue(result["stable_goal_audit"])
            self.assertFalse(result["initial_place_audit"]["controller_reported_success"])
            self.assertEqual(result["initial_place_audit"]["goal_window_steps"], 0)
            evidence = result["transport_drop_audit"]["evidence"]
            self.assertEqual(evidence["window_first_observation_index"], evidence["reference_observation_index"] + 1)
            self.assertAlmostEqual(evidence["min_relative_separation_m"], .03)
            self.assertEqual(evidence["separation_threshold_m"], .02)
            events = [json.loads(line) for line in (Path(tmp) / "events.jsonl").read_text().splitlines()]
            retries = [item for item in events if item["event"] == "retry_start"]
            self.assertEqual(len(retries), 1)
            self.assertEqual(retries[0]["action_index"], result["initial_place_audit"]["native_place_end_action_index"])
            calls = [item for item in events if item["event"] == "native_call_end"]
            place_calls = [item for item in calls if item["phase"] == "place"]
            self.assertEqual([item["returned"] for item in place_calls], [False, True])
            self.assertEqual(len([item for item in calls if item["phase"] == "retry_grasp"]), 1)
            self.assertEqual(place_calls[0]["start_action_index"], evidence["reference_observation_index"])
            self.assertEqual(place_calls[0]["arguments"], ["Grasp bowl", "Place bowl plate"])
            self.assertEqual(place_calls[0]["keyword_arguments"], {"demo_idx": 0})
            with h5py.File(Path(tmp) / "trajectory.hdf5") as trajectory:
                self.assertEqual(len(trajectory["actions"]), steps)
                self.assertEqual(len(trajectory["observation_times"]), steps + 1)
                np.testing.assert_array_equal(trajectory["action_times"][:], trajectory["observation_times"][:-1])
                self.assertTrue(np.all(np.diff(trajectory["observation_times"][:]) > 0))

    def test_second_transport_drop_has_no_second_retry_or_extra_release(self):
        class DropTwice(TransportFailureExpert):
            failed_place_calls = 2
        with tempfile.TemporaryDirectory() as tmp:
            result, steps = self.run_trial(tmp, miss=False, expert_class=DropTwice,
                                           recovery_protocol="transport-drop-retry-v1")
            self.assertEqual(result["outcome"], "retry_place_failed")
            self.assertFalse(result["stable_goal_audit"])
            self.assertFalse(result["controller_reported_success"])
            self.assertEqual(result["recovery_attempt_count"], 1)
            self.assertEqual(steps, result["native_place_end_action_index"])
            events = [json.loads(line) for line in (Path(tmp) / "events.jsonl").read_text().splitlines()]
            self.assertEqual(sum(item["event"] == "retry_start" for item in events), 1)
            with h5py.File(Path(tmp) / "trajectory.hdf5") as trajectory:
                self.assertEqual(trajectory["actions"][-10:, -1].tolist(), [1.] * 10)

    def test_default_protocol_still_stops_after_transport_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            result, steps = self.run_trial(tmp, miss=False, expert_class=TransportFailureExpert)
            self.assertEqual(result["outcome"], "no_miss_place_failed")
            self.assertFalse(result["recovery_attempted"])
            self.assertFalse(result["transport_drop_observed"])
            self.assertEqual(steps, result["native_place_end_action_index"])

    def test_transport_protocol_does_not_change_missed_grasp_commands(self):
        with tempfile.TemporaryDirectory() as old, tempfile.TemporaryDirectory() as new:
            default, _ = self.run_trial(old)
            selected, _ = self.run_trial(new, recovery_protocol="transport-drop-retry-v1")
            self.assertEqual(default["outcome"], selected["outcome"])
            with h5py.File(Path(old) / "trajectory.hdf5") as a, h5py.File(Path(new) / "trajectory.hdf5") as b:
                np.testing.assert_array_equal(a["actions"][:], b["actions"][:])
                np.testing.assert_array_equal(a["observation_times"][:], b["observation_times"][:])

    def test_transport_drop_missing_short_goal_or_separation_evidence_is_unknown(self):
        reference = {"object_pose": np.array([0., 0., .1, 0., 0., 0., 1.]),
                     "eef_pos": np.array([0., 0., .1]), "grasp_contact": True}
        row = {**reference, "object_pose": np.array([0., 0., .07, 0., 0., 0., 1.]),
               "grasp_contact": False, "left_finger_contact": False, "right_finger_contact": False,
               "task_goal": False, "place_predicate": False}
        cases = [([row] * 9, "ambiguous_insufficient_window"),
                 ([{key: value for key, value in row.items() if key != "left_finger_contact"}] * 10, "ambiguous_missing_evidence"),
                 ([{**row, "object_pose": np.full(7, np.nan)}] * 10, "ambiguous_missing_evidence"),
                 ([{**row, "eef_pos": np.array([.1])}] * 10, "ambiguous_missing_evidence"),
                 ([{**row, "left_finger_contact": None}] * 10, "ambiguous_missing_evidence"),
                 ([{**row, "task_goal": True}] * 10, "ambiguous_goal_or_place_satisfied"),
                 ([{**row, "place_predicate": True}] * 10, "ambiguous_goal_or_place_satisfied"),
                 ([{**row, "object_pose": reference["object_pose"]}] * 10, "ambiguous_relative_separation"),
                 ([row] * 9 + [{**row, "right_finger_contact": True}], "ambiguous_contact_or_transient_loss")]
        for window, expected in cases:
            with self.subTest(expected=expected, last=window[-1]):
                self.assertEqual(recovery.classify_transport_drop(reference, window, recovery.Protocol())[0], expected)
        self.assertEqual(recovery.classify_transport_drop(reference, [row] * 10, recovery.Protocol())[0], "transport_drop_audit")

    def test_place_failure_cannot_reuse_stable_grasp_observations_for_drop_window(self):
        class ShortFailure(TransportFailureExpert):
            failure_steps = 1
            drop_steps = 1
        with tempfile.TemporaryDirectory() as tmp:
            result, _ = self.run_trial(tmp, miss=False, expert_class=ShortFailure,
                                       recovery_protocol="transport-drop-retry-v1")
            self.assertEqual(result["transport_drop_audit"]["classification"], "ambiguous_insufficient_window")
            self.assertEqual(result["transport_drop_audit"]["evidence"]["window_frames"], 1)
            self.assertFalse(result["recovery_attempted"])

    def test_transport_protocol_cannot_relax_native_or_goal_success(self):
        class FalseControllerWithGoal(TransportFailureExpert):
            failure_goal = True
        class ClaimedPlace(FakeExpert):
            def complete_stage(self, previous, stage, **kwargs):
                if stage.startswith("Place"):
                    return True  # Goal remains false despite this claim.
                return super().complete_stage(previous, stage, **kwargs)
        for expert_class in (FalseControllerWithGoal, ClaimedPlace):
            with self.subTest(expert_class=expert_class), tempfile.TemporaryDirectory() as tmp:
                result, _ = self.run_trial(tmp, miss=False, expert_class=expert_class,
                                           recovery_protocol="transport-drop-retry-v1")
                self.assertFalse(result["stable_goal_audit"])
                self.assertFalse(result["recovery_attempted"])

    def test_transport_retry_does_not_extend_total_real_step_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(RuntimeError, "budget"):
                self.run_trial(tmp, miss=False, expert_class=TransportFailureExpert,
                               recovery_protocol="transport-drop-retry-v1", max_steps=31)
            with h5py.File(Path(tmp) / "trajectory.hdf5") as trajectory:
                self.assertEqual(len(trajectory["actions"]), 31)
                self.assertEqual(len(trajectory["observation_times"]), 32)

    def test_transient_contact_is_not_called_missed_grasp(self):
        class TransientContact(FakeEnv):
            closures = 0
            def step(self, action):
                result = super().step(action)
                if action[-1] > 0:
                    self.closures += 1
                    self.grasp = self.closures == 1
                return result
        with tempfile.TemporaryDirectory() as tmp:
            recorder = recovery.ContinuousRecorder(TransientContact(), tmp, audit, 200)
            try:
                result = recovery.collect_trial(FakeExpert(recorder), NATIVE, recorder,
                    ["Grasp bowl", "Place bowl plate"], recovery.Protocol())
                self.assertEqual(result["intervention_audit"]["classification"], "transient_contact_or_dropped_grasp")
                self.assertFalse(result["missed_grasp_observed"])
                self.assertFalse(result["recovery_attempted"])
            finally:
                recorder.close()

    def test_skipped_approach_is_not_missed_grasp(self):
        class FailedApproach(FakeExpert):
            def move_from_to(self, *args, **kwargs):
                return False
        with tempfile.TemporaryDirectory() as tmp:
            result, steps = self.run_trial(tmp, expert_class=FailedApproach)
            self.assertEqual(steps, 0)
            self.assertFalse(result["missed_grasp_observed"])
            self.assertEqual(result["outcome"], "approach_controller_failed")

    def test_controller_return_alone_does_not_prove_offset(self):
        class NoMotion(FakeExpert):
            def move_to_pose(self, *args, **kwargs):
                return True
        with tempfile.TemporaryDirectory() as tmp:
            result, steps = self.run_trial(tmp, expert_class=NoMotion)
            self.assertEqual(steps, 0)
            self.assertFalse(result["intervention_executed"])
            self.assertFalse(result["missed_grasp_observed"])
            self.assertEqual(result["outcome"], "offset_not_reached")

    def test_reset_bypass_and_step_budget_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = FakeEnv()
            recorder = recovery.ContinuousRecorder(env, tmp, audit, 1)
            try:
                with self.assertRaisesRegex(RuntimeError, "Reset/restore"):
                    recorder.reset()
                env.ee[0] += 1
                with self.assertRaisesRegex(RuntimeError, "Unrecorded"):
                    recovery.hold(recorder, 1, False)
                env.ee[0] -= 1
                recovery.hold(recorder, 1, False)
                with self.assertRaisesRegex(RuntimeError, "budget"):
                    recovery.hold(recorder, 1, False)
            finally:
                recorder.close()

    def test_absolute_action_is_recorded_at_execution_time(self):
        with tempfile.TemporaryDirectory() as tmp:
            env = FakeEnv()
            recorder = recovery.ContinuousRecorder(env, tmp, audit, 2,
                absolute_action_fn=lambda actual, action: np.r_[actual.ee, 0., 0., 0., action[-1]])
            recorder.step(np.array([.1, 0., 0., 0., 0., 0., -1.]))
            recorder.close()
            with h5py.File(Path(tmp) / "trajectory.hdf5") as file:
                np.testing.assert_array_equal(file["abs_actions"][0], [.1, 0., .1, 0., 0., 0., -1.])
                self.assertEqual(file["actions"][0, 2], 0.)
                self.assertTrue(file.attrs["absolute_commands_recorded"])

    def test_audit_directory_is_separate_from_policy_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            data, hidden = Path(tmp) / "data", Path(tmp) / "audit"
            data.mkdir(); hidden.mkdir()
            env = FakeEnv()
            env.robots = [SimpleNamespace(controller=SimpleNamespace(goal_pos=np.zeros(3), goal_ori=np.eye(3)))]
            recorder = recovery.ContinuousRecorder(env, data, audit, 2,
                absolute_action_fn=lambda actual, action: np.r_[np.zeros(6), action[-1]], audit_output=hidden)
            recovery.hold(recorder, 1, False)
            recorder.close()
            self.assertEqual([p.name for p in data.iterdir()], ["trajectory.hdf5"])
            with h5py.File(hidden / "audit.hdf5") as file:
                np.testing.assert_array_equal(file["controller_goal_ori"][0], np.eye(3))
                self.assertEqual(file["controller_goal_pos"].shape, (1, 3))

    def test_closing_reference_binds_its_own_gl_context(self):
        current = {"name": "execution"}
        calls = []
        def activate():
            current["name"] = "reference"
            calls.append("reference_current")
        def close():
            self.assertEqual(current["name"], "reference")
            calls.append("reference_close")
        env = SimpleNamespace(sim=SimpleNamespace(_render_context_offscreen=SimpleNamespace(
            gl_ctx=SimpleNamespace(make_current=activate))), close=close)
        recovery.close_render_environment(env)
        self.assertEqual(calls, ["reference_current", "reference_close"])
        # CPU-only environments have no rendering context and still close normally.
        recovery.close_render_environment(SimpleNamespace(sim=None, close=lambda: calls.append("cpu_close")))
        self.assertEqual(calls[-1], "cpu_close")

    def test_insufficient_lift_and_inconsistent_contact_remain_ambiguous(self):
        before = {"eef_pos": np.array([0., 0., 0.]), "object_pose": np.zeros(7)}
        row = {"eef_pos": np.array([0., 0., 0.]), "object_pose": np.zeros(7), "grasp_contact": False}
        label, _ = recovery.classify_lift(before, [row] * 10, recovery.Protocol())
        self.assertEqual(label, "ambiguous_insufficient_lift")
        row["eef_pos"][2] = .04
        rows = [dict(row) for _ in range(10)]
        rows[0]["grasp_contact"] = True
        label, _ = recovery.classify_lift(before, rows, recovery.Protocol())
        self.assertEqual(label, "ambiguous_contact_or_motion")

    def test_source_role_task_hash_and_native_primitive_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pick_demo.hdf5"
            path.write_bytes(b"fake fixture")
            manifest = {"status": "success", "verified": True, "canonical_published": True,
                        "canonical_path": str(path), "canonical": {"bytes": path.stat().st_size},
                        "episodes": [{"demo_key": "demo_0", "role": "train"}]}
            mp = Path(tmp) / "manifest.json"
            def put():
                mp.write_text(json.dumps(manifest))
                return hashlib.sha256(mp.read_bytes()).hexdigest()
            recovery.select_source(mp, put(), "demo_0", Path("pick.bddl"))
            with self.assertRaisesRegex(ValueError, "SHA"):
                recovery.select_source(mp, "0" * 64, "demo_0", Path("pick.bddl"))
            for role in ("val", "test"):
                manifest["episodes"][0]["role"] = role
                with self.assertRaisesRegex(ValueError, "TRAIN"):
                    recovery.select_source(mp, put(), "demo_0", Path("pick.bddl"))
        recovery.validate_stages({"execution_steps": ["Grasp bowl", "Place bowl plate"]})
        for stages in (["Open drawer"], ["Grasp bowl", "Place cup plate"]):
            with self.assertRaises(ValueError):
                recovery.validate_stages({"execution_steps": stages})

    def test_protocol_bounds_and_no_sim_import(self):
        for changes in ({"offset_x": .04}, {"close_steps": 11}, {"lift_m": np.nan},
                        {"transport_drop_separation_m": 0}, {"transport_drop_separation_m": -.01},
                        {"transport_drop_separation_m": np.inf}):
            with self.assertRaises(ValueError):
                replace(recovery.Protocol(), **changes).validate()
        self.assertNotIn("generate_demonstrations", __import__("sys").modules)

    def test_selected_protocol_and_threshold_recorded_before_source_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.json"
            source.write_text("{}")
            output = Path(tmp) / "trial"
            args = ["--source-manifest", str(source), "--source-manifest-sha256", "0" * 64,
                    "--demo", "demo_0", "--bddl", str(Path(tmp) / "pick.bddl"),
                    "--output-dir", str(output), "--seed", "7",
                    "--recovery-protocol", "transport-drop-retry-v1",
                    "--transport-drop-separation-m", "0.025"]
            self.assertEqual(recovery.main(args), 1)
            for filename in ("trial_plan.json", "manifest.json"):
                report = json.loads((output / filename).read_text())
                self.assertEqual(report["recovery_protocol"], "transport-drop-retry-v1")
                self.assertEqual(report["protocol"]["transport_drop_separation_m"], .025)
                self.assertEqual(report["transport_drop_window_steps"], 10)
                self.assertFalse(report["weak_completion_labels_generated"])
            self.assertNotIn("generate_demonstrations", __import__("sys").modules)

    def test_failed_trial_plan_and_error_preserved_without_importing_simulator(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = Path(tmp) / "source.json"
            manifest.write_text("{}")
            output = Path(tmp) / "trial"
            args = ["--source-manifest", str(manifest), "--source-manifest-sha256", "0" * 64,
                    "--demo", "demo_0", "--bddl", str(Path(tmp) / "pick.bddl"),
                    "--output-dir", str(output), "--seed", "7"]
            self.assertEqual(recovery.main(args), 1)
            report = json.loads((output / "manifest.json").read_text())
            self.assertEqual(report["status"], "error_preserved")
            self.assertIn("SHA mismatch", report["error"]["message"])
            self.assertTrue((output / "trial_plan.json").is_file())
            original = (output / "manifest.json").read_bytes()
            with self.assertRaises(FileExistsError):
                recovery.main(args)
            self.assertEqual(original, (output / "manifest.json").read_bytes())

    def test_actual_native_complete_stage_dispatch_uses_current_env(self):
        # Execute the real upstream dispatch method without importing its simulator.
        import os
        bpp_root = Path(os.environ.get('BPP_ROOT', Path(__file__).resolve().parents[4] / 'BPP'))
        path = bpp_root / 'behavior_prompting/train_network/scripts/libero/generate_demonstrations.py'
        tree = ast.parse(path.read_text())
        cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "TaskDemonstrationGenerator")
        method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "complete_stage")
        namespace = {"stage_to_predicate": lambda stage: stage.lower().split(),
                     "get_end_location_of_stage": lambda stage: stage.lower().split()[1]}
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)
        calls = []
        obj = SimpleNamespace(move_and_grasp_object=lambda *a, **k: calls.append(("grasp", a)) or True,
                              move_and_place_grasped_object=lambda *a, **k: calls.append(("place", a)) or True,
                              check_predicate_success=lambda *a: True, env=object(), _print=lambda *a: None)
        self.assertTrue(namespace["complete_stage"](obj, None, "Grasp bowl"))
        self.assertTrue(namespace["complete_stage"](obj, "Grasp bowl", "Place bowl plate"))
        self.assertEqual([call[0] for call in calls], ["grasp", "place"])
        with self.assertRaises(NotImplementedError):
            namespace["complete_stage"](obj, "Grasp bowl", "Open drawer")


if __name__ == "__main__":
    unittest.main()
