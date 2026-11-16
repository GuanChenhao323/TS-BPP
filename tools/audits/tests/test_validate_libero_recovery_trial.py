"""Small CPU fixtures for independent postflight checks; no real data or GPU."""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(_root), str(_root / "implementation")]

from dataclasses import asdict
import json
import tempfile
import unittest

import h5py
import numpy as np

import tools.data.collect_libero_recovery as collector
from tools.data.tests.test_collect_libero_recovery import FakeEnv, FakeExpert, NATIVE, TransportFailureExpert, audit
import tools.audits.validate_libero_recovery_trial as validator


class PostflightTests(unittest.TestCase):
    def fixture(self, directory):
        env = FakeEnv(miss=False)
        recorder = collector.ContinuousRecorder(env, directory, audit, 200)
        try:
            result = collector.collect_trial(TransportFailureExpert(recorder), NATIVE, recorder,
                ["Grasp bowl", "Place bowl plate"], collector.Protocol(), recovery_protocol="transport-drop-retry-v1")
            steps = recorder.steps
        finally:
            recorder.close()
        with h5py.File(Path(directory) / "trajectory.hdf5", "a") as policy, h5py.File(Path(directory) / "audit.hdf5", "a") as hidden:
            positions = policy["obs/robot0_eef_pos"][1:]
            hidden.create_dataset("controller_goal_pos", data=positions)
            hidden.create_dataset("controller_goal_ori", data=np.tile(np.eye(3), (steps, 1, 1)))
            policy.create_dataset("abs_actions", data=np.concatenate([positions, np.zeros((steps, 3)), policy["actions"][:, -1:]], axis=1))
        collector_path = Path(directory).resolve() / 'frozen_collector.py'
        collector_path.write_text('# synthetic executed source fixture\n', encoding='ascii')
        source_sha256 = validator.sha256(collector_path)
        plan = {"selected_episode": {"episode_uid": "fixed-train::demo_0"}, "protocol": asdict(collector.Protocol()),
                "recovery_protocol": "transport-drop-retry-v1", "collector_sha256": source_sha256,
                "collector_path": str(collector_path), "transport_drop_window_steps": 10}
        manifest = {"role": "train", "parent_episode_uid": "fixed-train::demo_0", "protocol": plan["protocol"],
                    "recovery_protocol": plan["recovery_protocol"], "executed_steps": steps, "control_frequency_hz": 20,
                    "source_hashes": {str(collector_path): source_sha256}, "result": result}
        events = [json.loads(line) for line in (Path(directory) / "events.jsonl").read_text().splitlines()]
        return plan, manifest, events

    def test_independent_complete_drop_retry_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan, manifest, events = self.fixture(tmp)
            report = {"checks": []}
            with h5py.File(Path(tmp) / "trajectory.hdf5") as policy, h5py.File(Path(tmp) / "audit.hdf5") as hidden:
                validator.validate(plan, manifest, policy, hidden, events, report)
            self.assertTrue(all(item["passed"] for item in report["checks"]), report["checks"])
            drop = [phase for phase in report["physical_phases"] if phase["kind"] == "transport_drop"]
            self.assertEqual(len(drop), 1)
            self.assertTrue(drop[0]["eligible_recomputed"])

    def test_native_call_target_tampering_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, manifest, events = self.fixture(tmp)
            end = next(event for event in events if event["event"] == "native_call_end" and event["phase"] == "offset")
            end["arguments"][0][0] += .01
            report = {"checks": []}
            validator.native_calls(events, manifest["executed_steps"], report)
            self.assertFalse(next(item for item in report["checks"] if item["name"] == "native_call_logs_consistent")["passed"])

    def test_different_collector_path_cannot_borrow_same_source_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan, manifest, events = self.fixture(tmp)
            manifest['source_hashes'] = {'/different/collector.py': plan['collector_sha256']}
            report = {'checks': []}
            with h5py.File(Path(tmp) / 'trajectory.hdf5') as policy, h5py.File(Path(tmp) / 'audit.hdf5') as hidden:
                validator.validate(plan, manifest, policy, hidden, events, report)
            self.assertFalse(next(item for item in report['checks']
                if item['name'] == 'collector_source_matches_plan')['passed'])

    def test_executed_source_drift_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan, manifest, events = self.fixture(tmp)
            Path(plan['collector_path']).write_text('# changed source\n', encoding='ascii')
            report = {'checks': []}
            with h5py.File(Path(tmp) / 'trajectory.hdf5') as policy, h5py.File(Path(tmp) / 'audit.hdf5') as hidden:
                validator.validate(plan, manifest, policy, hidden, events, report)
            self.assertFalse(next(item for item in report['checks']
                if item['name'] == 'collector_source_matches_plan')['passed'])

    def test_noncausal_clock_and_incorrect_abs_command_detected(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan, manifest, events = self.fixture(tmp)
            with h5py.File(Path(tmp) / "trajectory.hdf5", "a") as policy:
                policy["action_times"][0] += .05
                policy["abs_actions"][0, 0] += .001
            report = {"checks": []}
            with h5py.File(Path(tmp) / "trajectory.hdf5") as policy, h5py.File(Path(tmp) / "audit.hdf5") as hidden:
                validator.validate(plan, manifest, policy, hidden, events, report)
            failures = {item["name"] for item in report["checks"] if not item["passed"]}
            self.assertIn("sim_clock_and_preaction_clock_match", failures)
            self.assertIn("absolute_commands_match_executed_native_goals", failures)

    def test_prefix_is_bitwise_not_numerical_and_reports_short_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            with h5py.File(Path(tmp) / "left.h5", "w") as left, h5py.File(Path(tmp) / "right.h5", "w") as right:
                left.create_dataset("actions", data=np.zeros((250, 7)))
                right.create_dataset("actions", data=np.zeros((250, 7)))
                left["actions"][17, 0] = -0.0
                left.create_dataset("obs/x", data=np.zeros((200, 3), dtype=np.uint8))
                right.create_dataset("obs/x", data=np.zeros((251, 3), dtype=np.uint8))
                report = validator.compare_prefix(left, right, {"actions": False, "obs/x": True})
            self.assertFalse(report["actions"]["compared_bytes_equal"])
            self.assertEqual(report["actions"]["first_different_row"], 17)
            self.assertFalse(report["obs/x"]["full_requested_prefix_available"])
            self.assertEqual(report["obs/x"]["compared_rows"], 200)


if __name__ == "__main__":
    unittest.main()
