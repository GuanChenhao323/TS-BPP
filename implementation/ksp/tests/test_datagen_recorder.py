"""Recorder layout (create_dataset convention) with a fake env; EC span; manifest builder; scope; probe."""
import json
from pathlib import Path
import tempfile

import numpy as np

from ksp.datagen.constants import CAP_INDEX
from ksp.datagen.recorder import EpisodeAbort, EpisodeRecorder, PerturbationReplan, quat2axisangle


class _State:
    def __init__(self, v):
        self.v = v

    def flatten(self):
        return np.array([self.v, 0.0])


class _Sim:
    def __init__(self):
        self.t = 0
        self.data = type("D", (), {"time": 0.0})()
        self.model = type("M", (), {"get_xml": staticmethod(lambda: "<mujoco/>")})()

    def get_state(self):
        return _State(float(self.t))


class FakeEnv:
    """state value = number of steps executed; obs value = state after the step."""

    def __init__(self):
        self.sim = _Sim()
        self.received = []

    def step(self, action):
        self.received.append(np.array(action))
        self.sim.t += 1
        self.sim.data.time = self.sim.t * 0.05
        t = float(self.sim.t)
        obs = {"agentview_image": np.full((2, 2, 3), self.sim.t % 255, np.uint8),
               "robot0_eye_in_hand_image": np.zeros((2, 2, 3), np.uint8),
               "robot0_eef_pos": np.array([t, 0, 1.0]), "robot0_eef_quat": np.array([0, 0, 0, 1.0]),
               "robot0_joint_pos": np.zeros(7) + t, "robot0_gripper_qpos": np.array([action[6], -action[6]])}
        return obs, 0.0, self.sim.t >= 9, {}

    def custom(self):
        return "proxied"


def _rec(**kw):
    return EpisodeRecorder(FakeEnv(), robot_state_fn=lambda env, obs: np.array([obs["robot0_eef_pos"][0]]),
                           abs_action_fn=lambda env, a: np.concatenate([np.full(6, env.sim.t), a[-1:]]), **kw)


def test_layout_matches_create_dataset_convention():
    rec = _rec()
    rec.begin()
    for k in range(10):
        rec.step(np.array([0.1 * k, 0, 0, 0, 0, 0, -1.0]))
    arr = rec.to_arrays()
    T = 10 - CAP_INDEX
    assert len(arr["actions"]) == T and arr["obs/agentview_rgb"].shape == (T, 2, 2, 3)
    for k in range(T):
        assert arr["states"][k][0] == k + CAP_INDEX            # state BEFORE actions[k]
        assert arr["obs/ee_pos"][k][0] == k + CAP_INDEX + 1     # obs AFTER actions[k]
        assert np.isclose(arr["actions"][k][0], 0.1 * (k + CAP_INDEX))
        assert arr["abs_actions"][k][0] == k + CAP_INDEX + 1
    assert arr["rewards"].tolist() == [0] * (T - 1) + [1] and arr["dones"].tolist() == arr["rewards"].tolist()
    assert arr["obs/ee_states"].shape == (T, 6) and np.allclose(arr["obs/ee_ori"], 0)
    assert arr["ksp/native_done"].tolist() == [False] * 3 + [True] * 2
    assert rec.custom() == "proxied" and rec.raw_index(7) == 2


def test_clip_override_hooks_and_replan():
    rec = _rec()
    calls = []

    def pre(r):
        if r.steps == 2:
            r.gripper_override = -1.0
            r.annotate(perturbation_active=True)

    def post(r, obs):
        calls.append(r.steps)
        if r.steps == 4:
            r.gripper_override = None
            r.annotate(perturbation_active=False)
            raise PerturbationReplan("P1")

    rec.pre_step_hooks.append(pre)
    rec.post_step_hooks.append(post)
    rec.begin()
    rec.step(np.array([2.0, 0, 0, 0, 0, 0, 1.0]))
    rec.step(np.array([0, 0, 0, 0, 0, 0, 1.0]))
    rec.step(np.array([0, 0, 0, 0, 0, 0, 1.0]))
    try:
        rec.step(np.array([0, 0, 0, 0, 0, 0, 1.0]))
        raise AssertionError("expected replan")
    except PerturbationReplan:
        pass
    assert rec.axis_clip_steps == 1 and rec.env.received[0][0] == 1.0
    assert [a[6] for a in rec.env.received] == [1.0, 1.0, -1.0, -1.0]
    assert rec.intended_gripper == [1.0, 1.0, 1.0, 1.0]
    assert rec.ann["forced_gripper"] == [False, False, True, True]
    assert rec.ann["perturbation_active"] == [False, False, True, True]
    assert calls == [1, 2, 3, 4] and rec.steps == 4


def test_budget_and_not_recording():
    rec = _rec(max_steps=2)
    try:
        rec.step(np.zeros(7))
        raise AssertionError("expected abort before begin")
    except EpisodeAbort:
        pass
    rec.begin()
    rec.step(np.zeros(7))
    rec.step(np.zeros(7))
    try:
        rec.step(np.zeros(7))
        raise AssertionError("expected budget abort")
    except EpisodeAbort:
        pass
    try:
        rec.to_arrays()
        raise AssertionError("expected too-short abort")
    except EpisodeAbort:
        pass


def test_quat2axisangle_matches_scipy():
    from scipy.spatial.transform import Rotation
    rng = np.random.default_rng(3)
    for _ in range(50):
        q = Rotation.random(random_state=rng).as_quat()  # xyzw
        if q[3] < 0:
            q = -q
        assert np.allclose(quat2axisangle(q), Rotation.from_quat(q).as_rotvec(), atol=1e-8)
    assert np.allclose(quat2axisangle([0, 0, 0, 1.0]), 0)


def test_ec_span_recovery_and_full():
    from ksp.datagen.raw_io import demo_key_for, ec_span
    # perturbation window ended after rollout step 29 (recorder.steps == 30)
    assert ec_span(100, {"end": 30}, "recovery") == (30 - CAP_INDEX - 1, 100)
    assert ec_span(100, {"end": 30}, "full") == (0, 100)
    for bad in ({"end": None}, {"end": 2}, {"end": 200}):
        try:
            ec_span(100, bad, "recovery")
            raise AssertionError(f"expected ValueError for {bad}")
        except ValueError:
            pass
    assert demo_key_for("ec_p1_grasp_slip", 3) == "demo_100003"
    assert demo_key_for("b2_detour", 0) == "demo_200000"


def test_manifest_builder_flags():
    from ksp.datagen.publish import build_manifest_record, episode_entry
    e1 = episode_entry("T", "demo_100000", "ec_p1_grasp_slip", (24, 90), 90)
    e2 = episode_entry("T", "demo_200000", "b2_detour", (0, 50), 50)
    assert e1["is_task_error_correction"] and not e1["prompt_only"] and e1["length"] == 66
    assert e2["prompt_only"] and not e2["is_task_error_correction"] and e1["episode_uid"] == "T::demo_100000"
    rec = build_manifest_record(task_uid="T", language="do it", canonical_path="/c.hdf5", canonical_bytes=10,
                                canonical_sha256="a" * 64, episodes=[e1, e2], mode="ec", source_raw={},
                                natural_manifest={}, ec_span_mode="recovery")
    assert rec["status"] == "success" and rec["ksp_generated"] and rec["split"] == "train"
    assert rec["selection"]["partitions"] == {"train": ["demo_100000", "demo_200000"], "val": [], "test": []}
    try:
        build_manifest_record(task_uid="T", language=None, canonical_path="/c", canonical_bytes=1,
                              canonical_sha256="a", episodes=[e1, e1], mode="ec", source_raw={},
                              natural_manifest={}, ec_span_mode="full")
        raise AssertionError("expected duplicate rejection")
    except ValueError:
        pass


def test_resolve_task_scope_and_probe_report():
    from ksp.datagen.runner import kind_counts, probe_report, resolve_task_scope, task_paths
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        files = [{"suite": "chain", "split": "train", "task_uid": "repo::demonstration_data/v1/do_a_demo.hdf5",
                  "path": "demonstration_data/v1/do_a_demo.hdf5", "relative_path": "repo/demonstration_data/v1/do_a_demo.hdf5"},
                 {"suite": "chain", "split": "test", "task_uid": "x", "path": "demonstration_data/v1/x_demo.hdf5",
                  "relative_path": "repo/x"},
                 {"suite": "combination", "split": "train", "task_uid": "y", "path": "demonstration_data/v2/y_demo.hdf5",
                  "relative_path": "repo/demonstration_data/v2/y_demo.hdf5"}]
        (tmp / "plan.json").write_text(json.dumps({"files": files}))
        man = tmp / "canon" / "repo/demonstration_data/v1/do_a_demo.hdf5.manifest.json"
        man.parent.mkdir(parents=True)
        man.write_text(json.dumps({"status": "success", "verified": True, "canonical_published": True,
                                   "task_uid": files[0]["task_uid"], "canonical_path": "/c.hdf5", "language": "do a",
                                   "episodes": [{"demo_key": "demo_3", "role": "train"}, {"demo_key": "demo_9", "role": "val"}]}))
        scopes = resolve_task_scope(tmp / "plan.json", tmp / "canon", "/bddl", ["chain"])
        assert len(scopes) == 1 and scopes[0]["view"] == "v1" and scopes[0]["task"] == "do_a"
        assert scopes[0]["bddl"] == "/bddl/v1/do_a.bddl" and scopes[0]["train_demo_keys"] == ["demo_3"]
        try:
            resolve_task_scope(tmp / "plan.json", tmp / "canon", "/bddl", ["combination"])
            raise AssertionError("expected missing manifest")
        except FileNotFoundError:
            pass
        paths = task_paths("/out", {"mode": "b2"}, scopes[0])
        assert str(paths["raw"]) == "/out/raw/b2_detour/v1/do_a_demo.hdf5"
        assert kind_counts({"mode": "ec", "n_per_type": 4}) == {"ec_p1_grasp_slip": 4, "ec_p3_transport_drop": 4}
    good = probe_report([{"task_uid": "a", "attempts": 22, "successes": 20, "worker_seconds": 1200.0,
                          "attempt_seconds": [50.0] * 22, "raw_bytes": 2e8, "failure_reasons": {"stage_failed": 2}}])
    assert good["go"] and abs(good["success_rate"] - 20 / 22) < 1e-12 and good["seconds_per_success_per_worker"] == 60
    bad = probe_report([{"task_uid": "a", "attempts": 40, "successes": 20, "worker_seconds": 1200.0}])
    assert not bad["go"]
    slow = probe_report([{"task_uid": "a", "attempts": 20, "successes": 20, "worker_seconds": 20 * 130.0}])
    assert not slow["go"]
