"""Constrained-executor proxy wrapper for LIBERO evaluation (Tier 2).

Wraps any env whose ``step(action)`` takes a 7-d OSC delta action and returns
(obs, reward, done, info) with ``obs['robot0_eef_pos']`` (raw LIBERO env and
BPP's ControlEnvForRunner both do). Every action is clipped/clamped into the
envelope with ``envelope.clamp_action`` -- the same function that defines the
training feasibility labels -- and violations are counted.

mode='clip'         : execute the clamped action (default).
mode='fault_freeze' : on any violation the executor faults and holds still
                      (zero motion, previous gripper command) for
                      ``freeze_steps`` steps, ignoring the policy's actions.
Counters are exposed via ``stats()`` and added to ``info['ksp_executor']``.
Wrap each env BEFORE vectorisation (AsyncVectorEnv pickles constructors).
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from .envelope import Envelope, clamp_action


def _default_ee_pos(obs):
    if isinstance(obs, dict):
        for key in ("robot0_eef_pos", "ee_pos"):
            if key in obs:
                return np.asarray(obs[key], dtype=float)
    return None


class ConstrainedExecutorWrapper:
    def __init__(self, env, envelope: Envelope, *, mode: str = "clip", freeze_steps: int = 10,
                 ee_pos_fn=None, require_delta_controller: bool = True):
        if mode not in ("clip", "fault_freeze"):
            raise ValueError("mode must be 'clip' or 'fault_freeze'")
        if freeze_steps < 1:
            raise ValueError("freeze_steps must be positive")
        self.env, self.envelope, self.mode, self.freeze_steps = env, envelope, mode, int(freeze_steps)
        self.ee_pos_fn = ee_pos_fn or _default_ee_pos
        self.require_delta_controller = require_delta_controller
        self._last_obs = None
        self._freeze_left = 0
        self._last_gripper = -1.0
        self.counts = Counter()
        self._check_controller()

    def _check_controller(self):
        if not self.require_delta_controller:
            return
        robots = getattr(self.env, "robots", None)
        if robots:
            controller = getattr(robots[0], "controller", None)
            use_delta = getattr(controller, "use_delta", None)
            if use_delta is False:
                raise ValueError("Constrained executor requires the OSC delta controller (control_delta=True)")

    def __getattr__(self, name):
        return getattr(self.env, name)

    def reset(self, *args, **kwargs):
        obs = self.env.reset(*args, **kwargs)
        self._last_obs = obs
        self._freeze_left = 0
        self._last_gripper = -1.0
        self.counts["episodes"] += 1
        return obs

    def _current_ee(self):
        p = self.ee_pos_fn(self._last_obs) if self._last_obs is not None else None
        if p is None and hasattr(self.env, "sim") and hasattr(self.env, "robots"):
            try:
                site = self.env.robots[0].eef_site_id
                p = np.asarray(self.env.sim.data.site_xpos[site], dtype=float)
            except Exception:
                p = None
        return p

    def step(self, action):
        action = np.asarray(action, dtype=float)
        if action.shape != (7,):
            raise ValueError("ConstrainedExecutorWrapper expects one 7-d action per step")
        self.counts["steps"] += 1
        if self._freeze_left > 0:
            self._freeze_left -= 1
            self.counts["frozen_steps"] += 1
            executed = np.zeros(7)
            executed[6] = self._last_gripper
            violations = {}
        else:
            executed, violations = clamp_action(action, self._current_ee(), self.envelope)
            fired = [k for k, v in violations.items() if v]
            for k in fired:
                self.counts["violation_" + k] += 1
            faulted = False
            if fired:
                self.counts["violating_steps"] += 1
                if self.mode == "fault_freeze":
                    faulted = True
                    self.counts["faults"] += 1
                    self._freeze_left = self.freeze_steps - 1
                    executed = np.zeros(7)
                    executed[6] = self._last_gripper
                    self.counts["frozen_steps"] += 1
            if not faulted:
                self._last_gripper = float(executed[6])
        obs, reward, done, info = self.env.step(executed)
        self._last_obs = obs
        if isinstance(info, dict):
            info = dict(info)
            info["ksp_executor"] = {"violations": violations, "executed_action": executed.tolist(),
                                    "frozen": self._freeze_left > 0}
        return obs, reward, done, info

    def stats(self):
        steps = max(self.counts["steps"], 1)
        out = dict(self.counts)
        out["violating_step_fraction"] = self.counts["violating_steps"] / steps
        return out
