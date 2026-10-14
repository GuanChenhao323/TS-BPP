"""Recording proxy env producing the LIBERO-Gen / create_dataset.py HDF5 layout.

Upstream ``TaskDemonstrationGenerator`` drives ``self.env``; replacing it with
``EpisodeRecorder(raw_env)`` lets the unmodified scripted planner run while we
record every executed step online (instead of upstream's DataCollectionWrapper
-> gather -> create_dataset replay, whose exact-replay assertion cannot survive
the P3 state teleport). Upstream query helpers unwrap ``env.env`` and therefore
read the raw env directly.

Layout after ``to_arrays()`` (identical to create_dataset.py):
  rollout steps 0..N-1 are recorded; the first CAP_INDEX are dropped; then for
  raw index k = rollout step - CAP_INDEX:
    states[k]      simulator state BEFORE actions[k]
    actions[k]     executed 7-d command (after per-axis clip to [-1, 1])
    abs_actions[k] [controller.goal_pos, rotvec(goal_ori), gripper] after the step
    obs/*[k]       observation returned by env.step(actions[k])
    rewards/dones  zeros with the last entry 1 (as create_dataset writes them)
  plus analysis arrays under ``ksp/`` (not policy inputs).

Hooks:
  pre_step_hooks(recorder)        before the pre-action state is recorded (may
                                  edit the simulator, e.g. P3 teleport, or set
                                  ``gripper_override``)
  post_step_hooks(recorder, obs)  after recording (may raise PerturbationReplan)
"""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional

import numpy as np

from .constants import ACTION_CLIP, CAP_INDEX


class PerturbationReplan(Exception):
    """Raised at the end of a perturbation window to unwind the upstream planner."""


class EpisodeAbort(Exception):
    """Unrecoverable episode failure (budget exhausted, invalid state...)."""


OBS_KEYS = ("agentview_image", "robot0_eye_in_hand_image", "robot0_eef_pos", "robot0_eef_quat",
            "robot0_joint_pos", "robot0_gripper_qpos")
ANNOTATION_DEFAULTS = {"stage_index": -1, "segment_id": -1, "waypoint_id": -1, "dwell": False,
                       "perturbation_active": False, "forced_gripper": False, "next_unsatisfied_stage": -1}
ANNOTATION_DTYPES = {"stage_index": np.int16, "segment_id": np.int16, "waypoint_id": np.int16,
                     "dwell": np.bool_, "perturbation_active": np.bool_, "forced_gripper": np.bool_,
                     "next_unsatisfied_stage": np.int16}


def quat2axisangle(quat) -> np.ndarray:
    """robosuite.utils.transform_utils.quat2axisangle (xyzw), re-implemented exactly."""
    q = np.array(quat, dtype=float)
    q[3] = min(1.0, max(-1.0, q[3]))
    den = np.sqrt(1.0 - q[3] * q[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (q[:3] * 2.0 * math.acos(q[3])) / den


def _flat_state(env):
    return np.asarray(env.sim.get_state().flatten(), dtype=np.float64).copy()


class EpisodeRecorder:
    def __init__(self, env, *, max_steps: int = 3000, clip_actions: bool = True,
                 robot_state_fn: Optional[Callable] = None, abs_action_fn: Optional[Callable] = None,
                 monitor_fn: Optional[Callable] = None):
        self.env = env
        self.max_steps = int(max_steps)
        self.clip_actions = clip_actions
        self.robot_state_fn = robot_state_fn
        self.abs_action_fn = abs_action_fn
        self.monitor_fn = monitor_fn
        self.pre_step_hooks: List[Callable] = []
        self.post_step_hooks: List[Callable] = []
        self.recording = False
        self._reset_buffers()

    # -- proxy -------------------------------------------------------------
    def __getattr__(self, name):
        # Only called for attributes not found on the recorder itself.
        if name in {"env"}:
            raise AttributeError(name)
        return getattr(self.env, name)

    def _start_new_episode(self):
        """Called by upstream copy_actions_from_hdf5 / our controller: start recording."""
        self.begin()

    @property
    def ep_directory(self):  # upstream bookkeeping reads this attribute
        return "ksp_recorder_episode"

    # -- buffers -----------------------------------------------------------
    def _reset_buffers(self):
        self.steps = 0
        self.states, self.actions, self.intended_gripper = [], [], []
        self.abs_actions, self.robot_states, self.rewards, self.dones, self.sim_times = [], [], [], [], []
        self.obs = {k: [] for k in OBS_KEYS}
        self.ann = {k: [] for k in ANNOTATION_DEFAULTS}
        self.monitor = {}
        self.events = []
        self.axis_clip_steps = 0
        self.gripper_override = None
        self.current = dict(ANNOTATION_DEFAULTS)
        self.model_xml = None
        self.initial_state = None

    def begin(self):
        self._reset_buffers()
        try:
            self.model_xml = self.env.sim.model.get_xml()
        except Exception:
            self.model_xml = None
        self.initial_state = _flat_state(self.env)
        self.recording = True
        self.event("episode_begin")

    def event(self, name, **fields):
        self.events.append({"event": name, "rollout_step": self.steps,
                            "raw_index": self.steps - CAP_INDEX, **fields})

    def annotate(self, **values):
        unknown = set(values) - set(ANNOTATION_DEFAULTS)
        if unknown:
            raise KeyError(f"Unknown annotation(s): {sorted(unknown)}")
        self.current.update(values)

    # -- stepping ----------------------------------------------------------
    def step(self, action):
        if not self.recording:
            raise EpisodeAbort("env.step before the episode started recording")
        if self.steps >= self.max_steps:
            raise EpisodeAbort(f"Step budget {self.max_steps} exhausted")
        for hook in list(self.pre_step_hooks):
            hook(self)
        a = np.asarray(action, dtype=np.float64).reshape(-1).copy()
        if a.shape != (7,) or not np.isfinite(a).all():
            raise EpisodeAbort("Expected a finite 7-d delta action")
        intended = float(a[6])
        forced = self.gripper_override is not None
        if forced:
            a[6] = float(self.gripper_override)
        if self.clip_actions:
            if np.any(np.abs(a) > ACTION_CLIP):
                self.axis_clip_steps += 1
            a = np.clip(a, -ACTION_CLIP, ACTION_CLIP)
        state = _flat_state(self.env)
        obs, reward, done, info = self.env.step(a)
        self.states.append(state)
        self.actions.append(a)
        self.intended_gripper.append(intended)
        for key in OBS_KEYS:
            self.obs[key].append(np.array(obs[key], copy=True))
        self.robot_states.append(np.asarray(self.robot_state_fn(self.env, obs) if self.robot_state_fn
                                            else np.zeros(0), dtype=np.float64))
        self.abs_actions.append(np.asarray(self.abs_action_fn(self.env, a) if self.abs_action_fn
                                           else np.full(7, np.nan), dtype=np.float64))
        self.rewards.append(float(reward))
        self.dones.append(bool(done))
        try:
            self.sim_times.append(float(self.env.sim.data.time))
        except Exception:
            self.sim_times.append(float("nan"))
        self.current["forced_gripper"] = forced
        for key in ANNOTATION_DEFAULTS:
            self.ann[key].append(self.current[key])
        self.steps += 1
        if self.monitor_fn is not None:
            values = self.monitor_fn(self, obs) or {}
            if "next_unsatisfied_stage" in values:
                self.ann["next_unsatisfied_stage"][-1] = int(values.pop("next_unsatisfied_stage"))
            for key, value in values.items():
                self.monitor.setdefault(key, []).append(value)
        for hook in list(self.post_step_hooks):
            hook(self, obs)
        return obs, reward, done, info

    # -- export ------------------------------------------------------------
    def to_arrays(self, cap_index: int = CAP_INDEX) -> Dict[str, np.ndarray]:
        n = self.steps - cap_index
        if n < 2:
            raise EpisodeAbort(f"Episode too short after dropping {cap_index} steps")
        s = slice(cap_index, None)
        eef_pos = np.stack(self.obs["robot0_eef_pos"][s]).astype(np.float64)
        eef_quat = np.stack(self.obs["robot0_eef_quat"][s]).astype(np.float64)
        ee_ori = np.stack([quat2axisangle(q) for q in eef_quat])
        ee_states = np.hstack([eef_pos, ee_ori])
        rewards = np.zeros(n, dtype=np.uint8)
        rewards[-1] = 1
        out = {
            "actions": np.stack(self.actions[s]),
            "abs_actions": np.stack(self.abs_actions[s]),
            "states": np.stack(self.states[s]),
            "robot_states": np.stack(self.robot_states[s]),
            "rewards": rewards,
            "dones": rewards.copy(),
            "obs/agentview_rgb": np.stack(self.obs["agentview_image"][s]).astype(np.uint8),
            "obs/eye_in_hand_rgb": np.stack(self.obs["robot0_eye_in_hand_image"][s]).astype(np.uint8),
            "obs/gripper_states": np.stack(self.obs["robot0_gripper_qpos"][s]).astype(np.float64),
            "obs/joint_states": np.stack(self.obs["robot0_joint_pos"][s]).astype(np.float64),
            "obs/ee_states": ee_states,
            "obs/ee_pos": ee_states[:, :3].copy(),
            "obs/ee_ori": ee_states[:, 3:].copy(),
        }
        for key, dtype in ANNOTATION_DTYPES.items():
            out["ksp/" + key] = np.asarray(self.ann[key][s], dtype=dtype)
        out["ksp/intended_gripper"] = np.asarray(self.intended_gripper[s], dtype=np.float32)
        out["ksp/native_done"] = np.asarray(self.dones[s], dtype=np.bool_)
        out["ksp/sim_time"] = np.asarray(self.sim_times[s], dtype=np.float64)
        return out

    def raw_index(self, rollout_step: Optional[int]) -> Optional[int]:
        return None if rollout_step is None else int(rollout_step) - CAP_INDEX
