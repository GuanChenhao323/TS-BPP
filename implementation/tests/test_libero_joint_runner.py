"""Real random-weight joint policy with a deterministic control-protocol fixture.

No simulator task, trained checkpoint, calibrated checker, or benchmark result
is claimed. The fixture acknowledges commands; it never supplies model labels.
"""
from dataclasses import replace
import argparse
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np
import torch

from tsbpp.libero_joint_runner import (LiberoJointRunner, LiberoTrial, ObservationChecks,
    ReviewedPrompt, _ObservedHistory, _Trace, RAW_KEYS, POLICY_KEYS, encoding_sha256)
from tsbpp.structured_obs_encoder import PromptCacheKey
from test_structured_training import make_joint, prompt_inputs


class NativeControlFixture:
    def __init__(self, *, reward_at=None, done_at=None, fail_at=None, close_fail=False):
        self.reward_at, self.done_at, self.fail_at = reward_at, done_at, fail_at
        self.close_fail = close_fail
        self.actions, self.resets, self.closed, self.clock = [], [], False, 0.
        self.init_state = None

    def register_init_state(self, state):
        self.init_state = state

    def seed(self, seed):
        self.seed_value = seed

    def reset(self):
        self.clock = 0.
        self.resets.append(self.init_state)
        return self.observation()

    def observation(self):
        image = np.zeros((16, 16, 3), dtype=np.uint8)
        image[0] = 255  # upright top row must remain at the top
        return dict(agentview_image=image, robot0_eye_in_hand_image=image.copy(),
            robot0_eef_pos=np.array([len(self.actions) * .01, .1, .2]),
            robot0_eef_quat=np.array([0., 0., 0., 1.]),
            robot0_gripper_qpos=np.array([.04, -.04]),
            oracle_stage=np.array([999]), task_success_truth=np.array([True]))

    def step(self, action):
        if self.fail_at == len(self.actions) + 1:
            raise RuntimeError("fixture execution acknowledgement missing")
        self.actions.append(action.copy())
        self.clock = len(self.actions) * .05
        return self.observation(), float(self.reward_at is not None and len(self.actions) >= self.reward_at), \
               bool(self.done_at == len(self.actions)), {"oracle_stage": 999}

    def close(self):
        self.closed = True
        if self.close_fail:
            raise RuntimeError("fixture close failure")


def fixture_trial(policy, meta, uid="trial", encoding=None):
    if encoding is None:
        encoding = policy.encode_training_prompt(prompt_inputs(meta))
        # Existing symmetric CPU fixture: deterministic initial locator, no GT.
        shared = encoding.structure.states.mean(1, keepdim=True).expand_as(encoding.structure.states)
        encoding = replace(encoding, structure=replace(encoding.structure, states=shared))
    prompt = ReviewedPrompt(encoding, PromptCacheKey("full-fixture-prompt", "random-cpu-policy",
        "fixture-normalizer-v1", "full-fixture-token-budget"), "a"*64, "b"*64, 4, 4,
        "train", "synthetic full prompt engineering receipt")
    return LiberoTrial(uid, "synthetic_control_protocol", "engineering", "engineering", 0,
                       np.array([0., 1.]), prompt)


class LiberoJointRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setUp(self):
        torch.manual_seed(49)
        self.meta, self.policy = make_joint()
        self.meta["action"]["rep"] = "delta"
        self.environments, self.checker_calls = [], []

    def checker(self, current, history):
        self.assertEqual(set(current), set(POLICY_KEYS))
        self.assertEqual(set(history["history_obs"]), set(POLICY_KEYS))
        self.assertTrue((history["history_offsets"] <= 0).all())
        self.assertTrue((history["history_action_offsets"] <= 0).all())
        self.checker_calls.append((current, history))
        return ObservationChecks(1., True, False, True)

    def runner(self, *, env_options=None, checker=None, max_steps=4):
        def factory(trial):
            env = NativeControlFixture(**(env_options or {}))
            self.environments.append(env)
            return env
        return LiberoJointRunner(self.policy, shape_meta=self.meta, env_factory=factory,
            observation_clock=lambda env: env.clock, clock_id="fixture-20Hz-control-time",
            quality_checker=self.checker if checker is None else checker,
            quality_checker_id="uncalibrated-engineering-checker", exec_action_horizon=2,
            max_steps=max_steps)

    def run_trial(self, runner, directory, trial=None):
        return runner.run([fixture_trial(self.policy, self.meta) if trial is None else trial],
                          Path(directory) / "run")

    def test_real_policy_full_prompt_and_native_macro_success_history(self):
        runner = self.runner(env_options={"reward_at": 11})
        trial = fixture_trial(self.policy, self.meta)
        original_hash = encoding_sha256(trial.prompt.encoding)
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(self.policy, "conditional_sample", wraps=self.policy.conditional_sample) as sample:
                report = self.run_trial(runner, directory, trial)
            self.assertEqual(sample.call_count, 1)
            result = report["trials"][0]
            self.assertEqual(result["status"], "native_success")
            self.assertEqual(result["actions_acknowledged"], 12)  # finish two-action macro
            self.assertEqual(result["settling_actions"], 10)
            self.assertEqual(result["policy_actions"], 2)
            self.assertEqual(report["native_success_rate_all_planned"], 1.)
            self.assertEqual(original_hash, encoding_sha256(trial.prompt.encoding))
            env = self.environments[0]
            self.assertEqual(env.seed_value, 7)
            self.assertIsNone(env.resets[0])
            np.testing.assert_array_equal(env.resets[1], trial.init_state)
            self.assertTrue(env.closed)
            np.testing.assert_array_equal(env.actions[:10], np.tile([0,0,0,0,0,0,-1], (10,1)))
            with h5py.File(Path(directory) / "run/trial/trace.hdf5") as trace:
                self.assertEqual(len(trace["observations/control_time"]), 13)
                self.assertEqual(len(trace["actions/native7"]), 12)
                np.testing.assert_allclose(trace["actions/completion_control_time"][:], np.arange(1,13)*.05)
                np.testing.assert_allclose(trace["actions/native7"][:], env.actions)
                np.testing.assert_allclose(runner.to_policy_action(trace["actions/native7"][:]),
                                           trace["actions/policy10"][:], atol=1e-6)
                self.assertEqual(set(trace["observations"]) - {"control_time", "availability_wall_time"}, set(RAW_KEYS))
            events = [json.loads(line) for line in
                      (Path(directory) / "run/trial/events.jsonl").read_text().splitlines()]
            decision = next(event for event in events if event["kind"] == "decision")
            for key in ("locator_probabilities", "effect_logits", "effect_probabilities",
                        "effect_valid", "lookup_valid"):
                self.assertIn(key, decision)
            self.assertEqual(len(decision["locator_probabilities"]),
                             len(trial.prompt.encoding.structure.states[0]))
            self.assertEqual(len(decision["effect_probabilities"]),
                             len(trial.prompt.encoding.structure.transition_tokens[0]))
            current, history = self.checker_calls[0]
            self.assertEqual(float(current["agentview_rgb"][0,-1,:,0].mean()), 1.)
            self.assertEqual(float(current["agentview_rgb"][0,-1,:,-1].mean()), 0.)
            self.assertTrue(history["history_action_valid"].any())
            valid = history["history_action_valid"]
            self.assertTrue((history["history_action_exec"][valid][:,-1] == -1).all())
            self.assertTrue((history["history_action_exec"][valid][:,:3] == 0).all())

    def test_missing_checker_refuses_before_factory_and_shape_mismatch_refuses(self):
        with self.assertRaisesRegex(ValueError, "quality checker"):
            LiberoJointRunner(self.policy, shape_meta=self.meta, env_factory=lambda trial: self.fail(),
                observation_clock=lambda env: 0., clock_id="test", quality_checker=None, quality_checker_id="")
        self.meta = copy.deepcopy(self.meta)
        self.meta["obs"]["agentview_rgb"]["shape"] = [3,224,224]
        with self.assertRaisesRegex(ValueError, "shapes differ"):
            self.runner()

    def test_blocked_checker_does_not_sample_or_execute_synthetic_hold(self):
        runner = self.runner(checker=lambda current, history: ObservationChecks(1., False, False, False))
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(self.policy, "conditional_sample", wraps=self.policy.conditional_sample) as sample:
                report = self.run_trial(runner, directory)
            sample.assert_not_called()
            result = report["trials"][0]
            self.assertEqual(result["status"], "blocked")
            self.assertFalse(result["native_success"])
            self.assertEqual(result["actions_acknowledged"], 10)
            self.assertEqual(result["policy_actions"], 0)

    def test_action_budget_and_macro_interior_observations_are_complete(self):
        runner = self.runner(max_steps=3)
        with tempfile.TemporaryDirectory() as directory:
            report = self.run_trial(runner, directory)
            result = report["trials"][0]
            self.assertEqual(result["status"], "budget_exhausted")
            self.assertEqual(result["actions_acknowledged"], 13)
            with h5py.File(Path(directory) / "run/trial/trace.hdf5") as trace:
                self.assertEqual(len(trace["observations/control_time"]), 14)
            events = [json.loads(line) for line in (Path(directory)/"run/trial/events.jsonl").read_text().splitlines()]
            decisions = [event for event in events if event["kind"] == "decision"]
            self.assertEqual([event["observation_index"] for event in decisions], [10,12])
            self.assertIn([11,12], decisions[1]["history_pairs"])

    def test_execution_error_and_close_error_keep_all_trial_denominators(self):
        runner = self.runner(env_options={"fail_at": 11})
        trial = fixture_trial(self.policy, self.meta)
        with tempfile.TemporaryDirectory() as directory:
            report = runner.run([trial, replace(trial, uid="trial2")], Path(directory)/"run")
            self.assertEqual(report["planned_trials"], 2)
            self.assertEqual(report["recorded_trials"], 2)
            self.assertEqual(report["status_counts"], {"error": 2})
            for result in report["trials"]:
                self.assertEqual(result["commands_issued"], 11)
                self.assertEqual(result["actions_acknowledged"], 10)
                self.assertEqual(result["unacknowledged_command_index"], 10)
                self.assertFalse(result["native_success"])
        runner = self.runner(env_options={"close_fail": True}, max_steps=1)
        with tempfile.TemporaryDirectory() as directory:
            report = self.run_trial(runner, directory)
            self.assertEqual(report["trials"][0]["status"], "error")
            self.assertIn("environment_close", report["trials"][0]["reason"])

    def test_same_environment_uid_across_runs_has_fresh_runtime(self):
        runner = self.runner(max_steps=2)
        trial = fixture_trial(self.policy, self.meta)
        with tempfile.TemporaryDirectory() as directory:
            report1 = runner.run([trial], Path(directory)/"run1", generator=torch.Generator().manual_seed(2))
            report2 = runner.run([trial], Path(directory)/"run2", generator=torch.Generator().manual_seed(2))
            self.assertEqual(report1["trials"][0]["actions_acknowledged"], report2["trials"][0]["actions_acknowledged"])
            events = [[json.loads(line) for line in (Path(directory)/run/"trial/events.jsonl").read_text().splitlines()
                       if json.loads(line)["kind"] == "decision"] for run in ("run1", "run2")]
            self.assertEqual(events[0][0]["runtime_state"], events[1][0]["runtime_state"])
            self.assertEqual(events[0][0]["observation_index"], 10)

    def test_confirmed_execution_survives_later_trace_persistence_failure(self):
        runner = self.runner(env_options={"reward_at": 11})
        original = _Trace.append
        def append(trace, name, value):
            if name == "actions/native7" and len(self.environments[-1].actions) == 11:
                raise OSError("fixture trace persistence failure after returned step")
            return original(trace, name, value)
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(_Trace, "append", new=append):
                report = self.run_trial(runner, directory)
            result = report["trials"][0]
            self.assertEqual(result["status"], "error")
            self.assertEqual(result["failure_phase"], "trace_persistence")
            self.assertEqual(result["commands_issued"], 11)
            self.assertEqual(result["actions_acknowledged"], 11)
            self.assertIsNone(result["unacknowledged_command_index"])
            self.assertTrue(result["native_success"])
            events = [json.loads(line) for line in (Path(directory)/"run/trial/events.jsonl").read_text().splitlines()]
            self.assertEqual(events[-1]["actions_acknowledged"], 11)

    def test_failed_pre_issue_logging_never_claims_an_unissued_action(self):
        runner = self.runner()
        original = _Trace.event
        def event(trace, **values):
            if values["kind"] == "control_issued" and values["command_index"] == 10:
                raise OSError("fixture pre-issue trace failure")
            return original(trace, **values)
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(_Trace, "event", new=event):
                report = self.run_trial(runner, directory)
            result = report["trials"][0]
            self.assertEqual(result["status"], "error")
            self.assertEqual(result["failure_phase"], "pre_issue_trace_persistence")
            self.assertEqual(result["commands_issued"], 10)
            self.assertEqual(result["actions_acknowledged"], 10)
            self.assertIsNone(result["unacknowledged_command_index"])
            self.assertEqual(len(self.environments[-1].actions), 10)

    def test_native_absolute_settling_and_rotation_conversion(self):
        self.meta["action"]["rep"] = "abs"
        runner = self.runner()
        raw = NativeControlFixture().observation()
        action = runner.settling_action(raw)
        np.testing.assert_allclose(action[:3], raw["robot0_eef_pos"])
        np.testing.assert_allclose(action[3:6], [0,0,-np.pi/2], atol=1e-6)
        self.assertEqual(action[-1], -1)
        native = np.array([[.1,.2,.3,.1,-.2,.3,-1.]])
        np.testing.assert_allclose(runner.to_native_action(runner.to_policy_action(native)), native, atol=1e-6)

    def test_online_history_has_no_unexecuted_future_or_fabricated_first_pair(self):
        runner = self.runner()
        history = _ObservedHistory(runner)
        env = NativeControlFixture()
        history.append_observation(env.observation(), 0.)
        current, past, indices = history.tensors()
        self.assertFalse(past["history_action_valid"].any())
        self.assertEqual(int(past["history_pair_valid"].sum()), 1)
        self.assertEqual(indices["current_indices"], [0,0])
        with self.assertRaisesRegex(ValueError, "strictly ordered"):
            history.append_observation(env.observation(), 0.)

    def test_native_raw_done_truncates_prefix_without_padding(self):
        runner = self.runner(env_options={"done_at": 11})
        with tempfile.TemporaryDirectory() as directory:
            report = self.run_trial(runner, directory)
            result = report["trials"][0]
            self.assertEqual(result["status"], "native_done")
            self.assertEqual(result["actions_acknowledged"], 11)
            self.assertEqual(result["policy_actions"], 1)

    def test_model_completed_is_not_native_success_and_has_no_actor_action(self):
        trial = fixture_trial(self.policy, self.meta)
        # Synthetic validity counterexample: only terminal evidence is supported.
        # The actual locator/runtime run; no simulator predicate or success is fed.
        diagnostics = dict(trial.prompt.encoding.diagnostics)
        state_valid = torch.zeros_like(diagnostics["state_valid"])
        state_valid[:,-1] = True
        diagnostics["state_valid"] = state_valid
        diagnostics["transition_valid"] = torch.zeros_like(diagnostics["transition_valid"])
        encoding = replace(trial.prompt.encoding, diagnostics=diagnostics)
        trial = replace(trial, prompt=replace(trial.prompt, encoding=encoding))
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(self.policy, "conditional_sample", wraps=self.policy.conditional_sample) as sample:
                report = self.run_trial(self.runner(), directory, trial)
            sample.assert_not_called()
            result = report["trials"][0]
            self.assertEqual(result["status"], "model_completed")
            self.assertFalse(result["native_success"])
            self.assertEqual(result["policy_actions"], 0)
            self.assertEqual(report["native_success_rate_all_planned"], 0.)

    def test_trial_and_prompt_roles_paths_and_provenance_are_explicit(self):
        trial = fixture_trial(self.policy, self.meta)
        with self.assertRaisesRegex(ValueError, "safe unique"):
            replace(trial, uid="../escape")
        self.assertEqual(replace(trial.prompt, source_role="test").source_role, "test")
        with self.assertRaisesRegex(ValueError, "TRAIN"):
            replace(trial.prompt, source_role="val")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            replace(trial.prompt, source_sha256="unknown")
        with self.assertRaisesRegex(ValueError, "unique"):
            self.runner().run([trial, trial], "unused-must-not-be-created")
        with self.assertRaisesRegex(ValueError, "separate result denominators"):
            self.runner().run([trial, replace(trial, uid="test_trial", role="test")],
                              "unused-must-not-be-created")

    def test_formal_test_role_refuses_fixture_environment_before_controls(self):
        trial = replace(fixture_trial(self.policy, self.meta), role="test")
        with tempfile.TemporaryDirectory() as directory:
            report = self.run_trial(self.runner(), directory, trial)
            self.assertEqual(report["role"], "test")
            result = report["trials"][0]
            self.assertEqual(result["status"], "error")
            self.assertIn("actual native ControlEnvForRunner", result["reason"])
            self.assertIsNone(result["native_success"])
            self.assertEqual(result["commands_issued"], 0)
            self.assertEqual(len(self.environments[-1].actions), 0)


def write_engineering_evidence(directory):
    """Persistent debug traces from the real CPU policy and explicit fixture."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    case = LiberoJointRunnerTests("test_real_policy_full_prompt_and_native_macro_success_history")
    case.setUp()
    trial = fixture_trial(case.policy, case.meta)
    active = case.runner(env_options={"reward_at": 11}).run([trial], directory/"active",
                generator=torch.Generator().manual_seed(20261002))
    blocked = case.runner(checker=lambda current, history: ObservationChecks(1., False, False, False)).run(
                [replace(trial, uid="blocked_trial")], directory/"blocked")
    with h5py.File(directory/"active/trial/trace.hdf5") as trace:
        times = trace["observations/control_time"][:]
        action_times = trace["actions/completion_control_time"][:]
        settling = trace["actions/settling"][:]
        positions = trace["observations/robot0_eef_pos"][:,0]
        reward = trace["evaluator/reward"][:]
    events = [json.loads(line) for line in (directory/"active/trial/events.jsonl").read_text().splitlines()]
    queries = [event["observation_time"] for event in events if event["kind"] == "decision"]
    fig, axes = plt.subplots(3,1,figsize=(9,6),sharex=True,layout="constrained")
    axes[0].scatter(action_times[settling], np.zeros(settling.sum()), label="Acknowledged settling controls", color="gray")
    axes[0].scatter(action_times[~settling], np.ones((~settling).sum()), label="Acknowledged policy controls", color="teal")
    axes[0].set_yticks([0,1], ["Native settling", "Real diffusion policy"])
    axes[0].legend(loc="upper left",fontsize=8)
    axes[1].plot(times,positions,"o-",color="navy",markersize=4)
    axes[1].set_ylabel("Fixture eef x")
    axes[2].step(action_times,reward,where="post",label="Fixture evaluator reward",color="darkorange")
    axes[2].set_ylabel("Fixture reward")
    axes[2].set_xlabel("Actual fixture control clock (s), all T+1 observations recorded")
    for axis in axes:
        axis.set_xlim(times[0],times[-1])
        axis.grid(alpha=.2)
        for query in queries:
            axis.axvline(query,color="purple",linestyle=":",alpha=.7)
    axes[2].annotate("Reward at action 11; native macro finishes action 12", xy=(.55,1),
                     xytext=(.06,.7), arrowprops={"arrowstyle":"->"},fontsize=8)
    fig.suptitle("CPU engineering trace: random joint policy + synthetic control fixture\n"
                 "No simulator task result; blocked trial generated zero policy actions",fontsize=11)
    figure = directory/"libero_joint_runner_trace.png"
    fig.savefig(figure,dpi=150)
    plt.close(fig)
    from tsbpp import libero_joint_runner
    files = {"runner_source": Path(libero_joint_runner.__file__), "test_source": Path(__file__),
             "trace_png": figure, "active_plan": directory/"active/plan.json",
             "active_summary": directory/"active/summary.json", "active_trace": directory/"active/trial/trace.hdf5",
             "active_events": directory/"active/trial/events.jsonl", "blocked_summary": directory/"blocked/summary.json",
             "blocked_trace": directory/"blocked/blocked_trial/trace.hdf5"}
    receipt = {"scope": "CPU random-weight engineering fixture only; no LIBERO task/calibration/benchmark claim",
               "active": active, "blocked": blocked,
               "cuda_available_to_process": torch.cuda.is_available(),
               "hashes": {name: {"path": str(path), "bytes": path.stat().st_size,
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()} for name,path in files.items()}}
    (directory/"receipt.json").write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n",encoding="ascii")
    print(json.dumps(receipt,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence-dir")
    options, remaining = parser.parse_known_args()
    if options.evidence_dir:
        if remaining:
            parser.error("Evidence generation does not accept unittest arguments")
        write_engineering_evidence(options.evidence_dir)
    else:
        unittest.main(argv=[__file__, *remaining])
