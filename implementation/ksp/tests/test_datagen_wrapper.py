"""Constrained-executor wrapper with a fake env (clip and fault-freeze modes)."""
import numpy as np

from ksp.datagen.env_wrapper import ConstrainedExecutorWrapper
from ksp.datagen.envelope import Envelope


class FakeEnv:
    def __init__(self):
        self.pos = np.array([0.0, 0.0, 1.0])
        self.executed = []

    def reset(self):
        self.pos = np.array([0.0, 0.0, 1.0])
        return {"robot0_eef_pos": self.pos.copy()}

    def step(self, action):
        self.executed.append(np.array(action))
        self.pos = self.pos + np.clip(action[:3], -1, 1) * 0.05
        return {"robot0_eef_pos": self.pos.copy()}, 0.0, False, {}


ENV = Envelope(z_table=0.9, x_range=(-0.5, 0.5))


def test_clip_mode_counts_and_executes_clamped():
    w = ConstrainedExecutorWrapper(FakeEnv(), ENV)
    w.reset()
    _, _, _, info = w.step(np.array([1.0, 0, 0, 0, 0, 0, 1.0]))
    assert np.isclose(w.env.executed[-1][0] * 0.05, 0.015) and info["ksp_executor"]["violations"]["dpos"]
    w.step(np.array([0.1, 0, 0, 0, 0, 0, 1.0]))
    assert np.isclose(w.env.executed[-1][0], 0.1)
    s = w.stats()
    assert s["steps"] == 2 and s["violating_steps"] == 1 and s["violation_dpos"] == 1
    assert np.isclose(s["violating_step_fraction"], 0.5)


def test_box_clamp_uses_current_position():
    w = ConstrainedExecutorWrapper(FakeEnv(), ENV)
    w.reset()
    for _ in range(30):
        w.step(np.array([0, 0.3, 0, 0, 0, 0, -1.0]))
    assert w.env.pos[1] <= 0.30 + 1e-9 and w.counts["violation_box"] > 0


def test_fault_freeze_holds_still_with_previous_gripper():
    w = ConstrainedExecutorWrapper(FakeEnv(), ENV, mode="fault_freeze", freeze_steps=3)
    w.reset()
    w.step(np.array([0.1, 0, 0, 0, 0, 0, 1.0]))      # fine, gripper closed
    w.step(np.array([1.0, 0, 0, 0, 0, 0, -1.0]))     # violation -> fault (frozen step 1)
    w.step(np.array([0.1, 0, 0, 0, 0, 0, -1.0]))     # frozen step 2
    w.step(np.array([0.1, 0, 0, 0, 0, 0, -1.0]))     # frozen step 3
    w.step(np.array([0.1, 0, 0, 0, 0, 0, -1.0]))     # executes again
    ex = w.env.executed
    assert all(np.allclose(e[:6], 0) and e[6] == 1.0 for e in ex[1:4])
    assert np.isclose(ex[4][0], 0.1) and ex[4][6] == -1.0
    assert w.counts["faults"] == 1 and w.counts["frozen_steps"] == 3


def test_rejects_absolute_controller():
    class Abs(FakeEnv):
        robots = [type("R", (), {"controller": type("C", (), {"use_delta": False})()})()]
    try:
        ConstrainedExecutorWrapper(Abs(), ENV)
        raise AssertionError("expected ValueError")
    except ValueError:
        pass
