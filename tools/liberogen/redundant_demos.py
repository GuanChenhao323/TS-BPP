#!/usr/bin/env python3
"""LIBERO-Gen redundancy generator (brief docs/collaboration/experiments/LIBEROGEN_REDUNDANCY_BRIEF.md).

Physically executed redundant demonstrations (pause / hesitate / detour / speed / regrasp / mixed) for the held-out
Chain tasks, used as evaluation prompts. The upstream BPP generator
(behavior_prompting/train_network/scripts/libero/generate_demonstrations.py) is SUBCLASSED, never edited: the
subclass overrides only `move_to_pose`, `grasp_object` and `release_object`; the upstream `generate_single_demo`
(reset, actions_from prefix replay, stages, settle, padding, fall check) decides success and the upstream
`finalize()` writes the standard LIBERO HDF5 (states / actions / 128 px obs).

Segment tags (which upstream call a `move_to_pose` is):
  setdown       called from set_down_object (contact; never touched)
  target        check_stage= or pos_threshold= given (the final move of move_from_to; contact: never slowed by > 1.0,
                never hesitated)
  pregrasp      enable_early_termination=True and the pose object is move_from_to's local `pregrasp_pose`
  intermediate  enable_early_termination=True and the pose object is move_from_to's local `varied_intermediate_pose`
                (pose_idx 0 = the first intermediate of a move_from_to -> a new segment)
The intermediate and pregrasp calls have IDENTICAL kwargs upstream, so the kwargs alone cannot separate them; the
tag also uses the caller frame (function name + identity of the pose argument with the caller's local). A call that
matches neither is logged as ambiguous and treated as `intermediate` (brief §1).

Output per type: OUT/<type>/datasets/<split>/<task>_demo.hdf5 (upstream finalize naming; <split> = the bddl's
directory, libero_goal_chain_selected_view for the held-out Chain tasks, so eval's hdf5_to_split / init_files /
bddl lookup are the held-out task's), OUT/<type>/plans/<task>.json (per task) and OUT/<type>/plan.json (all tasks):
per demo the seeds, the sampled plan, every applied injection with its step span, every move_to_pose call with its
tag and speed factor, the outcome. The plan is the ground truth of redundancy_audit.py.

Usage (server; LIBERO + EGL):
  python tools/liberogen/redundant_demos.py --bpp-root $BPP --run-dir $DATA/data/canonical_redundant \\
      --tasks '$CANON/libero_gen_goal_chain_hdf5/demonstration_data/libero_goal_chain_selected_view/*.manifest.json' \\
      [--types pause,hesitate,detour,speed,regrasp,mixed] [--n-per-type 10] [--start-demo-idx 1000] [--pilot]
  --dry-run: resolve tasks and print the sampled plans only (no simulator; runs on CPU).
  --prefix-redundancy on|off (default on): pause / speed / mixed also warp the actions_from teleop-replay prefix
  (copy_actions_from_hdf5 override: holds at 1-2 points outside the last 10 %, one speed factor in {0.6, 1.0, 1.5});
  a warped prefix that fails the prefix stages fails the demo (plan: prefix_ok, per task prefix_failures).
"""
from __future__ import annotations

import argparse
import contextlib
import glob
import hashlib
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

TYPES = ("pause", "hesitate", "detour", "speed", "regrasp", "mixed", "none")
# "none" (Phase 1d, Fable 2026-10-18): the same generator subclass with ALL injections off (no holds, no hesitation, no
# detour, speed factor 1.0, no regrasp, prefix untouched) = the matched clean control for the other types.

# ------------------------------------------------------------------------------------------------ parameters
# Every value below is a choice the brief left open or gave as a range.                            # FABLE-REVIEW
PAUSE_SITES = ("after_pregrasp", "after_grasp", "after_carry_intermediate", "after_release")
PAUSE_STEPS = (20, 40, 60, 80)          # brief: n in {20, 40, 60, 80} (= 1-4 chunks of 20, training pause range)
PAUSE_COUNT = (2, 3)                    # brief: 2-3 of the 4 sites, uniformly
HES_DH = (0.05, 0.12)                   # brief: stop-short distance d_h (m), uniform
HES_B = (0.02, 0.05)                    # brief: retreat distance b (m), uniform
HES_REPS = (1, 2)                       # brief: repeat 1-2 times (uniform)
HES_RETREAT_SPEED = 0.5                 # brief: retreat at max_pos_speed x 0.5
HES_HOLD_P = 0.5                        # FABLE-REVIEW: "optional _hold(10-20)" -> p = 0.5 per repetition
HES_HOLD = (10, 20)                     # FABLE-REVIEW: integer uniform, both ends included
HES_SLOW_P = 0.5                        # brief: 50 %: the last 8 cm of the pregrasp approach at speed factor 0.4
HES_SLOW_DIST = 0.08
HES_SLOW_F = 0.4
DET_R_FREE = (0.08, 0.15)               # brief: horizontal offset r (m), robot free
DET_R_HOLD = (0.06, 0.10)               # brief: horizontal offset r (m), holding an object
DET_Z = (0.03, 0.08)                    # brief: up offset (m)
SPEED_F = (0.4, 0.6, 1.0, 1.5)          # brief: per-call factor, uniform over the set
SPEED_F_CONTACT = (0.4, 0.6, 1.0)       # brief: f <= 1.0 only on target / setdown (uniform over the admissible set)
REGRASP_HOLD = 10                       # brief: _hold(10) after the release
REGRASP_LIFT = 0.03                     # brief: lift 3 cm
REGRASP_MAX_DISP = 0.03                 # brief: abort when the object moved > 3 cm (or fell over)
N_SLOTS = 8                             # pre-sampled application slots per demo (hesitations, detours)
N_SPEED_CALLS = 128                     # pre-sampled per-call speed draws (a demo has ~5-10 scripted calls)
# teleop-replay PREFIX (actions_from; Fable follow-up 2026-10-17): open-loop-safe types only
PREFIX_TYPES = ("pause", "speed", "mixed")
PREFIX_PAUSE_COUNT = (1, 2)             # Fable: 1-2 holds per prefix (mixed: 1)
PREFIX_PAUSE_STEPS = PAUSE_STEPS        # Fable: n in {20, 40, 60, 80}
PREFIX_PAUSE_MAX_FRAC = 0.9             # Fable: never inside the last 10 % of the prefix
PREFIX_SPEED_F = (0.6, 1.0, 1.5)        # Fable: one factor per prefix
MOVE_DEFAULTS = dict(kp_pos=6.0, kp_rot=2.0, max_pos_speed=0.5, max_rot_speed=0.5, max_steps=150,
                     early_termination_speed=0.25, early_termination_distance=0.04)
SPEED_KEYS = ("kp_pos", "kp_rot", "max_pos_speed", "max_rot_speed")
PASS_KEYS = ("kp_pos", "kp_rot", "max_pos_speed", "max_rot_speed", "max_steps", "rot_gain_position_scaling")


# ------------------------------------------------------------------------------------------------ seeds and plans
def stable_seed(*key) -> int:
    """Deterministic 63-bit seed of a JSON-able key. The brief writes hash((task_uid, demo_idx, type)); Python's
    str hash is salted per process (PYTHONHASHSEED), so a SHA-256 of the JSON key is used instead.   # FABLE-REVIEW"""
    return int.from_bytes(hashlib.sha256(json.dumps(list(key)).encode()).digest()[:8], "big") >> 1


def _u(rng, lo_hi) -> float:
    return float(rng.uniform(lo_hi[0], lo_hi[1]))


def _choice(rng, seq):
    return seq[int(rng.integers(len(seq)))]


def _hes_rep(rng) -> dict:
    hold = int(rng.integers(HES_HOLD[0], HES_HOLD[1] + 1)) if rng.random() < HES_HOLD_P else 0
    return dict(d_h=_u(rng, HES_DH), b=_u(rng, HES_B), hold=hold)


def _hesitation(rng, reps=None) -> dict:
    n = int(_choice(rng, HES_REPS)) if reps is None else int(reps)
    return dict(reps=[_hes_rep(rng) for _ in range(n)], slow_last=bool(rng.random() < HES_SLOW_P))


def _detour(rng) -> dict:
    """theta uniform in [0, 2 pi); r drawn by one u for both ranges (the range is chosen at run time by whether the
    robot holds an object)."""
    u = float(rng.random())
    return dict(theta=float(rng.uniform(0.0, 2.0 * math.pi)), u_r=u,
                r_free=DET_R_FREE[0] + u * (DET_R_FREE[1] - DET_R_FREE[0]),
                r_hold=DET_R_HOLD[0] + u * (DET_R_HOLD[1] - DET_R_HOLD[0]), z=_u(rng, DET_Z))


def sample_plan(rtype: str, seed: int) -> dict:
    """All redundancy draws of one demo from ONE np.random.default_rng(seed), drawn up front in a fixed order (the
    plan is JSON and is stored in plan.json before the run). Run-time consumption:
      pause     sites {site: n_steps}; each applied at the FIRST occurrence of its site.
      hesitate  slots[i] = {reps: [{d_h, b, hold}], slow_last}; consumed in order by the eligible calls (every pregrasp
                and the first intermediate of every move_from_to while not holding).
      detour    slots[i] = {theta, r_free, r_hold, z}; slot s before the first intermediate of segment s (free or
                holding).
      speed     u[i] for move_to_pose call i -> factor SPEED_F / SPEED_F_CONTACT by the call's tag.
      regrasp   fixed parameters; applied at the first scripted grasp.
      mixed     one pause site, one hesitation (1 repetition) at the first pregrasp or first free intermediate, one
                detour at the first free or first holding intermediate, speed on every call.        # FABLE-REVIEW"""
    if rtype not in TYPES:
        raise ValueError(f"unknown redundancy type {rtype!r}; one of {TYPES}")
    rng = np.random.default_rng(int(seed))
    plan = dict(type=rtype, rng_seed=int(seed))
    if rtype == "pause":
        k = int(_choice(rng, PAUSE_COUNT))
        sites = [PAUSE_SITES[i] for i in sorted(rng.choice(len(PAUSE_SITES), size=k, replace=False).tolist())]
        plan["pause"] = {s: int(_choice(rng, PAUSE_STEPS)) for s in sites}
    elif rtype == "hesitate":
        plan["hesitate"] = [_hesitation(rng) for _ in range(N_SLOTS)]
    elif rtype == "detour":
        plan["detour"] = [_detour(rng) for _ in range(N_SLOTS)]
    elif rtype == "speed":
        plan["speed_u"] = [float(x) for x in rng.random(N_SPEED_CALLS)]
    elif rtype == "regrasp":
        plan["regrasp"] = dict(hold=REGRASP_HOLD, lift=REGRASP_LIFT, max_disp=REGRASP_MAX_DISP)
    elif rtype == "none":
        pass                                  # no draws: every hook is keyed by its type, nothing is injected
    else:  # mixed
        site = _choice(rng, PAUSE_SITES)
        plan["pause"] = {site: int(_choice(rng, PAUSE_STEPS))}
        plan["mixed_hesitate_at"] = _choice(rng, ("pregrasp", "intermediate_free"))
        plan["hesitate"] = [_hesitation(rng, reps=1)]
        plan["mixed_detour_at"] = _choice(rng, ("free", "holding"))
        plan["detour"] = [_detour(rng)]
        plan["speed_u"] = [float(x) for x in rng.random(N_SPEED_CALLS)]
    # prefix draws come AFTER every scripted draw: the scripted part of a plan is the same as before the prefix
    # extension, and the same with --prefix-redundancy off (then the prefix plan is sampled but not applied)
    if rtype in PREFIX_TYPES:
        pre = dict(pauses=[], f=1.0)
        if rtype in ("pause", "mixed"):
            k = 1 if rtype == "mixed" else int(_choice(rng, PREFIX_PAUSE_COUNT))
            pre["pauses"] = [dict(u=float(rng.uniform(0.0, PREFIX_PAUSE_MAX_FRAC)),
                                  n=int(_choice(rng, PREFIX_PAUSE_STEPS))) for _ in range(k)]
        if rtype in ("speed", "mixed"):
            pre["f"] = float(_choice(rng, PREFIX_SPEED_F))
        plan["prefix"] = pre
    return plan


# ------------------------------------------------------------------------------------------------ prefix warps
def insert_holds(actions, positions, ns):
    """Insert holds into a (T, 7) delta-action stream: before original index p, n rows of zero motion with the
    gripper command held at its current value (the command of row p - 1; row 0's for p = 0). Every original row is
    kept unchanged and in order. -> (new (T + sum n, 7), spans [(start, end)] of the inserted rows in new indices,
    sorted by position)."""
    a = np.asarray(actions, np.float64)
    order = sorted(range(len(positions)), key=lambda i: (int(positions[i]), i))
    rows, spans, prev, off = [], [], 0, 0
    for i in order:
        p = min(max(int(positions[i]), 0), len(a))
        rows.append(a[prev:p])
        g = a[p - 1, 6] if p > 0 else a[0, 6]
        h = np.zeros((int(ns[i]), a.shape[1]))
        h[:, 6] = g
        rows.append(h)
        spans.append((p + off, p + off + int(ns[i])))
        off += int(ns[i])
        prev = p
    rows.append(a[prev:])
    return np.concatenate(rows, 0), spans


def gripper_segments(g):
    """[(start, end)] maximal runs of an identical gripper command."""
    g = np.asarray(g)
    cuts = [0] + [i for i in range(1, len(g)) if g[i] != g[i - 1]] + [len(g)]
    return list(zip(cuts[:-1], cuts[1:]))


def resample_speed(actions, f: float):
    """Speed factor f on a (T, 7) delta-action stream, separately inside every run of constant gripper command (so a
    gripper flip is never interpolated across and stays at the same place in the order of runs). A run of L rows
    becomes M = max(1, round(L / f)) rows by linear interpolation of the cumulative deltas at M equally spaced
    times: f < 1 -> more rows, each ~f x the original delta; f > 1 -> fewer rows, consecutive deltas summed (with
    fractional splitting when L / f is not an integer). The summed delta of every run, hence of the whole stream, is
    preserved exactly; the gripper command is carried. Values are not clipped (the OSC controller clips each
    component to [-1, 1]; with f = 1.5 a few large deltas may saturate).                          # FABLE-REVIEW"""
    a = np.asarray(actions, np.float64)
    f = float(f)
    if f == 1.0 or len(a) == 0:
        return a.copy()
    out = []
    for s0, s1 in gripper_segments(a[:, 6]):
        seg = a[s0:s1]
        L = len(seg)
        M = max(1, int(round(L / f)))
        C = np.vstack([np.zeros((1, 6)), np.cumsum(seg[:, :6], 0)])           # cumulative at times 0..L
        t = np.linspace(0.0, L, M + 1)
        Ci = np.stack([np.interp(t, np.arange(L + 1), C[:, j]) for j in range(6)], 1)
        new = np.zeros((M, a.shape[1]))
        new[:, :6] = np.diff(Ci, axis=0)
        new[:, 6] = seg[0, 6]
        out.append(new)
    return np.concatenate(out, 0)


def warp_prefix(actions, prefix_plan: dict):
    """The prefix plan applied to the replayed teleop actions: speed factor first, then the holds at
    floor(u * len(resampled)) with u in [0, 0.9) (so never inside the last 10 % of the prefix stream).
                                                                                                   # FABLE-REVIEW
    -> (warped, info {f, raw_len, warped_len, pauses: [{u, n, start, end}]})."""
    a = np.asarray(actions, np.float64)
    pre = prefix_plan or {}
    f = float(pre.get("f", 1.0))
    w = resample_speed(a, f)
    pauses = list(pre.get("pauses", []))
    pos = [int(math.floor(float(q["u"]) * len(w))) for q in pauses]
    w, spans = insert_holds(w, pos, [int(q["n"]) for q in pauses]) if pauses else (w, [])
    order = sorted(range(len(pauses)), key=lambda i: (pos[i], i))
    info = dict(f=f, raw_len=int(len(a)), resampled_len=int(len(w) - sum(int(q["n"]) for q in pauses)),
                warped_len=int(len(w)),
                pauses=[dict(u=float(pauses[i]["u"]), n=int(pauses[i]["n"]), start=int(sp[0]), end=int(sp[1]))
                        for i, sp in zip(order, spans)])
    return w, info


def speed_factor(u: float, tag: str) -> float:
    """Factor of one call from its uniform draw u: SPEED_F, or SPEED_F_CONTACT on target / setdown (contact)."""
    opts = SPEED_F_CONTACT if tag in ("target", "setdown") else SPEED_F
    return float(opts[min(int(float(u) * len(opts)), len(opts) - 1)])


def scale_move_kwargs(kw: dict, f: float) -> dict:
    """Scale kp_pos, kp_rot, max_pos_speed, max_rot_speed by f (brief). Also scaled, so that f changes speed only:
    early_termination_speed by f (the early stop needs |kp_pos * err| < early_termination_speed, so scaling kp
    without it would move the early-stop distance, e.g. 4 cm -> 10 cm at f = 0.4) and, for f < 1, max_steps by 1 / f
    (a slowed move would otherwise hit upstream's 150-step limit and fail as non-converged).       # FABLE-REVIEW"""
    f = float(f)
    if f == 1.0:
        return dict(kw)
    out = dict(kw)
    for k in SPEED_KEYS + ("early_termination_speed",):
        out[k] = float(kw.get(k, MOVE_DEFAULTS[k])) * f
    if f < 1.0:
        out["max_steps"] = int(math.ceil(int(kw.get("max_steps", MOVE_DEFAULTS["max_steps"])) / f))
    return out


# ------------------------------------------------------------------------------------------------ geometry
def detour_waypoint(current_pos, theta: float, r: float, z: float) -> np.ndarray:
    """current_pos + horizontal offset r in direction theta + z up (metres). The upstream max_height clip applies
    inside move_to_pose."""
    p = np.asarray(current_pos, np.float64).reshape(3)
    return p + np.array([r * math.cos(theta), r * math.sin(theta), z])


def retreat_target(current_pos, target_pos, b: float) -> np.ndarray:
    """current - u * b with u = unit(target - current). Degenerate (|target - current| < 1e-6): straight up by b.
                                                                                                   # FABLE-REVIEW"""
    c = np.asarray(current_pos, np.float64).reshape(3)
    d = np.asarray(target_pos, np.float64).reshape(3) - c
    n = float(np.linalg.norm(d))
    if n < 1e-6:
        return c + np.array([0.0, 0.0, float(b)])
    return c - d / n * float(b)


def quat_z_axis(q_xyzw) -> np.ndarray:
    """World z-axis of a body with quaternion (x, y, z, w) (robosuite convention): third rotation-matrix column."""
    x, y, z, w = (float(v) for v in np.asarray(q_xyzw, np.float64).reshape(4))
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])


def regrasp_correction(grasp_pose, obj_before, obj_after, max_disp: float, fall_thr_rad: float):
    """Re-grasp target: the first grasp pose translated by the object's displacement since the first grasp (pose
    orientation kept: translation-only correction).                                                # FABLE-REVIEW
    -> (pose (7,), ok, info). Not ok when the object moved > max_disp or tilted > fall_thr_rad (z-axis angle between
    the two object poses)."""
    g = np.asarray(grasp_pose, np.float64).reshape(7)
    b, a = np.asarray(obj_before, np.float64).reshape(7), np.asarray(obj_after, np.float64).reshape(7)
    disp = a[:3] - b[:3]
    zb, za = quat_z_axis(b[3:]), quat_z_axis(a[3:])
    tilt = float(np.arccos(np.clip(np.dot(zb, za), -1.0, 1.0)))
    dn = float(np.linalg.norm(disp))
    ok = dn <= float(max_disp) and tilt <= float(fall_thr_rad)
    pose = g.copy()
    pose[:3] = g[:3] + disp
    return pose, ok, dict(displacement_m=dn, tilt_rad=tilt,
                          reason=None if ok else ("moved" if dn > max_disp else "fell_over"))


# ------------------------------------------------------------------------------------------------ segment tags
def classify_call(caller: str, kwargs: dict, is_pregrasp_pose: bool, is_intermediate_pose: bool):
    """-> (tag, ambiguous). See the module docstring."""
    if caller == "set_down_object":
        return "setdown", False
    if "check_stage" in kwargs or "pos_threshold" in kwargs:
        return "target", False
    if kwargs.get("enable_early_termination"):
        if is_pregrasp_pose and not is_intermediate_pose:
            return "pregrasp", False
        if is_intermediate_pose and not is_pregrasp_pose:
            return "intermediate", False
    return "intermediate", True


class LGAbort(RuntimeError):
    """A redundancy step that makes the demo a failure (e.g. regrasp: object moved / fell)."""


class RedundancyMixin:
    """Hooks over TaskDemonstrationGenerator (combined by make_generator_class). Pure python + numpy: the upstream
    pose helpers are injected as `_lg_robot_pose(env)` / `_lg_object_pose(env, name)` so the hooks run in CPU tests
    against a fake generator."""

    _lg_state = None
    _lg_rtype = None

    # ---- setup / per-demo bookkeeping
    def lg_configure(self, rtype: str, task_key: str, prefix_redundancy: bool = True):
        if rtype not in TYPES:
            raise ValueError(rtype)
        self._lg_rtype, self._lg_task_key, self._lg_steps = rtype, task_key, 0
        self._lg_prefix_on = bool(prefix_redundancy)
        orig = self.env.step

        def counted_step(action, _orig=orig):
            self._lg_steps += 1
            return _orig(action)
        self.env.step = counted_step              # instance attribute: counts every env step (prefix + scripted)

    def lg_begin_demo(self, demo_idx: int) -> dict:
        seed = stable_seed(self._lg_task_key, int(demo_idx), self._lg_rtype)
        base_seed = stable_seed(self._lg_task_key, int(demo_idx), "base") % (2 ** 32)
        # upstream draws its own pose variations from the global np.random (never seeded upstream): seeded per
        # (task, demo_idx) and shared by all types -> reproducible, and the same base draws across types.  # FABLE-REVIEW
        np.random.seed(base_seed)
        self._lg_steps = 0
        self._lg_state = dict(demo_idx=int(demo_idx), rng_seed=seed, base_np_seed=int(base_seed),
                              plan=sample_plan(self._lg_rtype, seed), segment=-1, calls=[], injections=[],
                              done_sites=[], hes_used=0, grasps=0, regrasp_done=False, ambiguous=0,
                              first_scripted_step=None, mixed_hes_done=False, mixed_det_done=False,
                              prefix_redundancy=bool(getattr(self, "_lg_prefix_on", True)), prefix_ok=None,
                              prefix=None)
        return self._lg_state

    def lg_end_demo(self, success: bool, reason: str = None) -> dict:
        st, self._lg_state = self._lg_state, None
        st.update(success=bool(success), failure=reason, total_steps=int(self._lg_steps))
        if st["first_scripted_step"] is not None:
            st["prefix_steps"] = int(st["first_scripted_step"])
        return st

    # ---- teleop-replay prefix (actions_from)
    def _lg_load_prefix(self, demo_idx):
        """(actions, initial state) of the base teleop demo upstream replays (same file / key rule as upstream)."""
        import h5py
        with h5py.File(self.actions_from_hdf5_path, "r") as f:
            num_demos = len(f["data"].keys())
            g = f["data"][f"demo_{demo_idx % num_demos}"]
            return np.asarray(g["actions"][:]), np.asarray(g["states"][0])

    def copy_actions_from_hdf5(self, demo_idx):
        """Upstream's prefix replay with the warped action stream (pause / speed / mixed; warp_prefix). Same initial
        state, settle, touch-stage skip, per-step predicate check, additional_replay_steps_after_stage and return
        value as upstream; only the action array differs. Other types, --prefix-redundancy off, or outside a demo:
        upstream's method unchanged."""
        st = self._lg_state
        pre = (st or {}).get("plan", {}).get("prefix")
        if st is None or not getattr(self, "_lg_prefix_on", True) or pre is None:
            ok = super().copy_actions_from_hdf5(demo_idx)
            if st is not None:
                st["prefix_ok"] = bool(ok)
            return ok
        raw, init_state = self._lg_load_prefix(demo_idx)
        actions, info = warp_prefix(raw, pre)
        self._lg_set_state(self.env, init_state)
        self.env._start_new_episode()
        if hasattr(self.env, "ep_directory") and self.env.ep_directory is not None:
            d = self.task_metadata.get("demo_idx")
            if d is not None:
                self.ep_directory_to_demo_idx[os.path.basename(self.env.ep_directory)] = d
        zero = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
        for _ in range(5):
            self.env.step(zero)
        t_replay = int(self._lg_steps)
        stages = self.actions_from_steps
        i, step, ok = 0, 0, False
        while step < len(actions):
            self.env.step(actions[step])
            cur = stages[i]
            if self._lg_stage_to_predicate(cur)[0] == "touch":
                assert i + 1 < len(stages), f"Touch stage '{cur}' is the last stage in actions_from_steps"
                i += 1
                step += 1
            elif self.check_predicate_success(self.env, cur):
                extra = None
                for cfg in self.additional_replay_steps_after_stage:
                    if cfg["stage"] != cur:
                        continue
                    if cfg.get("base_split_condition") is not None and cfg["base_split_condition"] != self.base_split_name:
                        continue
                    if cfg.get("task_name") is not None and cfg["task_name"] != self.actions_from:
                        continue
                    extra = cfg["additional_steps"]
                    break
                if extra is not None:
                    assert i == len(stages) - 1, "additional_replay_steps_after_stage only for the last prefix stage"
                    for _ in range(extra):
                        step += 1
                        if step < len(actions):
                            self.env.step(actions[step])
                        else:
                            break
                i += 1
                if i == len(stages):
                    ok = True
                    break
                step += 1
            else:
                step += 1
        executed = int(self._lg_steps) - t_replay
        info.update(executed_steps=executed, replay_t0=t_replay, completed=bool(ok))
        for q in info["pauses"]:                                     # holds actually reached before completion
            q["executed"] = q["start"] < executed
            if q["executed"]:
                st["injections"].append(dict(kind="prefix_pause", segment=-1, call=-1, t0=t_replay + q["start"],
                                             t1=t_replay + min(q["end"], executed), n=q["n"], u=q["u"]))
        if info["f"] != 1.0:
            st["injections"].append(dict(kind="prefix_speed", segment=-1, call=-1, t0=t_replay,
                                         t1=t_replay + executed, f=info["f"]))
        info["saturated_rows"] = int(np.sum(np.abs(actions[:executed, :6]).max(1) > 1.0)) if executed else 0
        st["prefix"] = info
        st["prefix_steps_warped"] = executed
        st["prefix_ok"] = bool(ok)
        return ok

    # ---- primitives
    def _lg_hold(self, n: int, close_gripper: bool):
        a = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0 if close_gripper else -1.0])
        for _ in range(int(n)):
            self.env.step(a)

    def _lg_pose(self) -> np.ndarray:
        return np.asarray(self._lg_robot_pose(self.env), np.float64)

    def _lg_inject(self, kind, t0, **info):
        st = self._lg_state
        st["injections"].append(dict(kind=kind, segment=st["segment"], call=len(st["calls"]), t0=int(t0),
                                     t1=int(self._lg_steps), **info))

    def _lg_pause(self, site: str, close_gripper: bool):
        st = self._lg_state
        n = (st["plan"].get("pause") or {}).get(site)
        if n is None or site in st["done_sites"]:
            return
        st["done_sites"].append(site)
        t0 = self._lg_steps
        self._lg_hold(n, close_gripper)
        self._lg_inject("pause", t0, site=site, n=int(n), gripper_closed=bool(close_gripper))

    def _lg_base_move(self, pose, close_gripper, **kw):
        return super().move_to_pose(pose, close_gripper=close_gripper, **kw)

    # ---- hesitation / detour
    def _lg_hesitate(self, pose, close_gripper, kw, h, tag):
        base_kw = {k: v for k, v in kw.items() if k in PASS_KEYS}
        target = np.asarray(pose, np.float64)
        for j, rep in enumerate(h["reps"]):
            t0 = self._lg_steps
            ok = self._lg_base_move(target, close_gripper, enable_early_termination=True,
                                    early_termination_distance=rep["d_h"], early_termination_speed=np.inf, **base_kw)
            # FABLE-REVIEW: early_termination_speed = inf for the stop-short approach (upstream also requires the
            # commanded speed < 0.25, true only within ~4 cm at kp_pos = 6, which would make d_h > 4 cm ineffective)
            if not ok:
                self._lg_inject("hesitate_approach_failed", t0, tag=tag, rep=j)
                return False
            cur = self._lg_pose()
            back = np.concatenate([retreat_target(cur[:3], target[:3], rep["b"]), cur[3:7]])
            rkw = dict(base_kw)
            rkw["max_pos_speed"] = float(base_kw.get("max_pos_speed", MOVE_DEFAULTS["max_pos_speed"])) * HES_RETREAT_SPEED
            # FABLE-REVIEW: the retreat converges with upstream's default thresholds (pos 0.01 m, current orientation)
            ok = self._lg_base_move(back, close_gripper, **rkw)
            if not ok:
                self._lg_inject("hesitate_retreat_failed", t0, tag=tag, rep=j)
                return False
            if rep["hold"]:
                self._lg_hold(rep["hold"], close_gripper)
            self._lg_inject("hesitate", t0, tag=tag, rep=j, d_h=rep["d_h"], b=rep["b"], hold=rep["hold"],
                            stop_dist_m=float(np.linalg.norm(cur[:3] - target[:3])))
        return True

    def _lg_detour(self, close_gripper, kw, d):
        cur = self._lg_pose()
        r = d["r_hold"] if close_gripper else d["r_free"]
        wp = np.concatenate([detour_waypoint(cur[:3], d["theta"], r, d["z"]), cur[3:7]])
        base_kw = {k: v for k, v in kw.items() if k in PASS_KEYS}
        t0 = self._lg_steps
        ok = self._lg_base_move(wp, close_gripper, enable_early_termination=True, **base_kw)
        self._lg_inject("detour", t0, holding=bool(close_gripper), theta=d["theta"], r=r, z=d["z"],
                        waypoint=[float(x) for x in wp[:3]], reached=bool(ok))
        return ok

    def _lg_next_hesitation(self, tag, holding, first_intermediate):
        """The hesitation slot for this call, or None."""
        st, plan = self._lg_state, self._lg_state["plan"]
        if self._lg_rtype == "hesitate":
            eligible = tag == "pregrasp" or (tag == "intermediate" and first_intermediate and not holding)
            if eligible and st["hes_used"] < len(plan["hesitate"]):
                st["hes_used"] += 1
                return plan["hesitate"][st["hes_used"] - 1]
        elif self._lg_rtype == "mixed" and not st["mixed_hes_done"]:
            want = plan["mixed_hesitate_at"]
            if (want == "pregrasp" and tag == "pregrasp") or (
                    want == "intermediate_free" and tag == "intermediate" and first_intermediate and not holding):
                st["mixed_hes_done"] = True
                return plan["hesitate"][0]
        return None

    def _lg_next_detour(self, holding):
        st, plan = self._lg_state, self._lg_state["plan"]
        if self._lg_rtype == "detour":
            s = st["segment"]
            return plan["detour"][s] if 0 <= s < len(plan["detour"]) else None
        if self._lg_rtype == "mixed" and not st["mixed_det_done"]:
            if (plan["mixed_detour_at"] == "holding") == bool(holding):
                st["mixed_det_done"] = True
                return plan["detour"][0]
        return None

    # ---- overrides
    def move_to_pose(self, pose, close_gripper=False, **kw):
        st = self._lg_state
        if st is None:
            return super().move_to_pose(pose, close_gripper=close_gripper, **kw)
        frame = sys._getframe(1)
        try:
            caller, loc = frame.f_code.co_name, frame.f_locals
            tag, ambiguous = classify_call(caller, kw, loc.get("pregrasp_pose") is pose,
                                           loc.get("varied_intermediate_pose") is pose)
            pose_idx = loc.get("pose_idx") if tag == "intermediate" else None
        finally:
            del frame
        if st["first_scripted_step"] is None:
            st["first_scripted_step"] = int(self._lg_steps)
        first = tag == "intermediate" and (pose_idx in (0, None))
        if first:
            st["segment"] += 1
        if ambiguous:
            st["ambiguous"] += 1
            print(f"[liberogen] ambiguous move_to_pose call from {caller} kwargs={sorted(kw)}: treated as intermediate",
                  flush=True)
        holding = bool(close_gripper)
        call = dict(i=len(st["calls"]), tag=tag, segment=st["segment"], holding=holding, t0=int(self._lg_steps),
                    ambiguous=bool(ambiguous))
        f = 1.0
        if self._lg_rtype in ("speed", "mixed"):
            us = st["plan"]["speed_u"]
            f = speed_factor(us[call["i"]], tag) if call["i"] < len(us) else 1.0
            kw = scale_move_kwargs(kw, f)
        call["f"] = f
        ok = True
        if first:                                                        # before the intermediate move
            d = self._lg_next_detour(holding)
            if d is not None:
                ok = self._lg_detour(close_gripper, kw, d)
        h = self._lg_next_hesitation(tag, holding, first) if ok else None
        if ok and h is not None:
            ok = self._lg_hesitate(pose, close_gripper, kw, h, tag)
        if ok:
            if tag == "pregrasp" and h is not None and h["slow_last"]:
                t0 = self._lg_steps
                base_kw = {k: v for k, v in kw.items() if k in PASS_KEYS}
                ok = self._lg_base_move(pose, close_gripper, enable_early_termination=True,
                                        early_termination_distance=HES_SLOW_DIST, early_termination_speed=np.inf,
                                        **base_kw)
                if ok:
                    t1 = self._lg_steps
                    ok = self._lg_base_move(pose, close_gripper, **scale_move_kwargs(kw, HES_SLOW_F))
                    self._lg_inject("slow_approach", t1, tag=tag, dist_m=HES_SLOW_DIST, f=HES_SLOW_F,
                                    approach_t0=int(t0))
            else:
                ok = self._lg_base_move(pose, close_gripper, **kw)
        call.update(t1=int(self._lg_steps), ok=bool(ok))
        st["calls"].append(call)
        if ok and tag == "pregrasp":
            self._lg_pause("after_pregrasp", close_gripper)
        if ok and first and holding:
            self._lg_pause("after_carry_intermediate", close_gripper)
        return ok

    def grasp_object(self, object_name, stage, max_grasp_steps=15):
        ok = super().grasp_object(object_name, stage, max_grasp_steps)
        st = self._lg_state
        if st is None or not ok:
            return ok
        st["grasps"] += 1
        if self._lg_rtype == "regrasp" and not st["regrasp_done"]:
            st["regrasp_done"] = True                       # FABLE-REVIEW: the first scripted grasp only
            ok = self._lg_regrasp(object_name, stage, max_grasp_steps)
            if not ok:
                return False
        self._lg_pause("after_grasp", True)
        return ok

    def release_object(self, object_name, stage, max_release_steps=10):
        ok = super().release_object(object_name, stage, max_release_steps)
        if self._lg_state is not None and ok:
            self._lg_pause("after_release", False)
        return ok

    def _lg_regrasp(self, object_name, stage, max_grasp_steps):
        p = self._lg_state["plan"]["regrasp"]
        t0 = self._lg_steps
        grasp_pose = self._lg_pose()
        obj0 = np.asarray(self._lg_object_pose(self.env, object_name), np.float64)
        if not super().release_object(object_name, stage):
            self._lg_inject("regrasp_failed", t0, reason="release")
            return False
        self._lg_hold(p["hold"], False)
        cur = self._lg_pose()
        lift = np.concatenate([cur[:3] + np.array([0.0, 0.0, p["lift"]]), cur[3:7]])
        self._lg_base_move(lift, False)
        obj1 = np.asarray(self._lg_object_pose(self.env, object_name), np.float64)
        fall = float(getattr(self, "object_fall_angle_threshold_rad", math.radians(20.0)))
        target, ok, info = regrasp_correction(grasp_pose, obj0, obj1, p["max_disp"], fall)
        if not ok:
            self._lg_inject("regrasp_failed", t0, **info)
            raise LGAbort(f"regrasp: object {info['reason']} ({info['displacement_m']:.3f} m, "
                          f"{math.degrees(info['tilt_rad']):.1f} deg)")
        if not self._lg_base_move(target, False, pos_threshold=0.01):
            self._lg_inject("regrasp_failed", t0, reason="return_to_grasp", **info)
            return False
        ok = super().grasp_object(object_name, stage, max_grasp_steps)
        self._lg_inject("regrasp", t0, regrasped=bool(ok), **info)
        return ok


def make_generator_class(up):
    """RedundantDemoGenerator = RedundancyMixin over the upstream TaskDemonstrationGenerator (module `up`)."""
    class RedundantDemoGenerator(RedundancyMixin, up.TaskDemonstrationGenerator):
        _lg_robot_pose = staticmethod(up.get_robot_poses_at_current_state)
        _lg_object_pose = staticmethod(up.get_object_pose)
        _lg_set_state = staticmethod(up.set_sim_state_from_flattened_with_update)
        _lg_stage_to_predicate = staticmethod(up.stage_to_predicate)
    return RedundantDemoGenerator


# ------------------------------------------------------------------------------------------------ tasks
def native_bddl_root(bpp_root) -> Path:
    return Path(bpp_root) / "behavior_prompting/train_network/env/libero/bddl_files"


def resolve_tasks(items, bddl_root) -> list:
    """--tasks items -> [bddl path]. An item is a converter manifest (JSON; glob allowed): its canonical HDF5
    <split>/<task>_demo.hdf5 -> <bddl_root>/<split>/<task>.bddl; a .bddl file; or a task name (looked up as
    <bddl_root>/*/<name>.bddl; must be unique). Order kept, duplicates dropped."""
    out = []
    for item in items:
        hits = sorted(glob.glob(item)) if any(c in item for c in "*?[") else [item]
        if not hits:
            raise FileNotFoundError(f"--tasks: no match for {item}")
        for h in hits:
            if h.endswith(".json"):
                rec = json.loads(Path(h).read_text())
                c = Path(rec.get("canonical_path") or rec["canonical"]["path"])
                b = Path(bddl_root) / c.parent.name / c.name.replace("_demo.hdf5", ".bddl")
            elif h.endswith(".bddl"):
                b = Path(h)
            else:
                found = sorted(Path(bddl_root).glob(f"*/{h}.bddl"))
                if len(found) != 1:
                    raise ValueError(f"task {h!r}: {len(found)} bddl files under {bddl_root} (pass the bddl path or a "
                                     f"manifest)")
                b = found[0]
            if not b.exists():
                raise FileNotFoundError(b)
            if b not in out:
                out.append(b)
    return out


def task_key(bddl) -> str:
    """Seed key of a task: '<split>/<task>' (stable whatever the --tasks form).                     # FABLE-REVIEW"""
    b = Path(bddl)
    return f"{b.parent.name}/{b.stem}"


def private_libero_config(bpp_root, datasets, out_dir) -> str:
    """LIBERO config whose `datasets` holds the base teleop files the actions_from prefix replays."""
    import yaml
    lib = Path(bpp_root) / "deps/LIBERO/libero/libero"
    d = Path(out_dir) / "_libero_config"
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.yaml").write_text(yaml.safe_dump(dict(
        benchmark_root=str(lib), assets=str(lib / "assets"), bddl_files=str(native_bddl_root(bpp_root)),
        init_states=str(Path(bpp_root) / "behavior_prompting/train_network/env/libero/init_files"),
        datasets=str(datasets))))
    os.environ["LIBERO_CONFIG_PATH"] = str(d)
    return str(d)


def load_upstream(bpp_root):
    """Import the upstream generator module (lazily: torch / mujoco / LIBERO are server-only)."""
    import importlib
    bpp_root = Path(bpp_root)
    script_dir = bpp_root / "behavior_prompting/train_network/scripts/libero"
    for p in (script_dir, bpp_root, bpp_root / "deps/LIBERO", bpp_root / "deps/robomimic"):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
    return importlib.import_module("generate_demonstrations")


# ------------------------------------------------------------------------------------------------ driver
def _write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=1, default=float))
    os.replace(tmp, path)


def aggregate_plans(type_dir: Path) -> dict:
    """OUT/<type>/plan.json from every OUT/<type>/plans/<task>.json (rebuilt in full; atomic replace)."""
    tasks = {}
    for p in sorted((Path(type_dir) / "plans").glob("*.json")):
        rec = json.loads(p.read_text())
        tasks[rec["task_key"]] = rec
    out = dict(type=Path(type_dir).name, n_tasks=len(tasks), tasks=tasks)
    _write_json(Path(type_dir) / "plan.json", out)
    return out


def run_task_type(job: dict) -> dict:
    """Generate n successful demos of one (task, type) with the subclass, finalize, write the per-task plan."""
    if job.get("egl_device") is not None:
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(job["egl_device"])
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    up = load_upstream(job["bpp_root"])
    Gen = make_generator_class(up)
    rtype, n, bddl = job["type"], int(job["n"]), job["bddl"]
    type_dir = Path(job["run_dir"]) / rtype
    t_start = time.time()
    gen = Gen(bddl, resolution=job["resolution"], suppress_print=not job["verbose"], run_dir=str(type_dir),
              config_path=job["config_path"], bddl_path=job["bddl_path"], suffix=job["suffix"])
    key = task_key(bddl)
    gen.lg_configure(rtype, key, prefix_redundancy=job.get("prefix_redundancy", True))
    n_base = None
    if gen.actions_from is not None:
        if not os.path.exists(gen.actions_from_hdf5_path):
            raise FileNotFoundError(
                f"{key}: actions_from teleop file missing: {gen.actions_from_hdf5_path} (set --libero-datasets to the "
                f"directory holding <base split>/<task>_demo.hdf5)")
        import h5py
        with h5py.File(gen.actions_from_hdf5_path, "r") as f:
            n_base = len(f["data"].keys())
    demos, results = [], []
    succ = fail = 0
    idx = int(job["start_demo_idx"])
    while succ < n:
        gen.lg_begin_demo(idx)
        reason = None
        try:
            ok = bool(gen.generate_single_demo(idx))
        except Exception as exc:                          # a hook / upstream exception = a failed demo (dropped)
            ok, reason = False, f"{type(exc).__name__}: {exc}"
            if not isinstance(exc, LGAbort):
                reason += " | " + traceback.format_exc(limit=3)[-600:]
            try:
                if getattr(gen.env, "ep_directory", None) is not None:
                    gen._mark_current_demo_as_failed()
            except Exception:
                pass
        rec = gen.lg_end_demo(ok, reason)
        if not ok and reason is None and rec.get("prefix_ok") is False:
            rec["failure"] = "prefix: warped teleop replay did not satisfy the prefix stages"
        rec.update(env_seed=idx, prefix_source_demo=(f"demo_{idx % n_base}" if n_base else None),
                   actions_from=gen.actions_from, n_base_demos=n_base)
        demos.append(rec)
        results.append((idx, ok))
        if job["verbose"]:
            print(json.dumps(dict(task=key, type=rtype, demo_idx=idx, success=ok, failure=reason,
                                  total_steps=rec["total_steps"], prefix_steps=rec.get("prefix_steps"),
                                  prefix_ok=rec.get("prefix_ok"), prefix=rec.get("prefix"),
                                  injections=[(i["kind"], i.get("site") or i.get("tag"), i["t1"] - i["t0"])
                                              for i in rec["injections"]],
                                  calls=[(c["tag"], c["f"], c.get("t1", 0) - c["t0"]) for c in rec["calls"]],
                                  plan=rec["plan"] if job["pilot"] else None), default=float), flush=True)
        idx += 1
        succ += int(ok)
        fail += int(not ok)
        att = succ + fail
        if job["max_attempts"] and att >= job["max_attempts"]:
            break
        if att >= job["min_attempts_for_rate_check"] and succ / att < job["min_success_rate"]:
            break
    # finalize: with >= 1 success the failed episodes are removed and the file goes to datasets/ even when fewer than
    # n succeeded (upstream would write ALL attempts, failures included, to datasets_failed/: that would break
    # "every demo passes the success checks"); with 0 successes the upstream failure path.          # FABLE-REVIEW
    final_hdf5, _ = gen.finalize(generate_video=False, run_dir=str(type_dir), overall_success=succ > 0,
                                 demo_results=results)
    rec = dict(task_key=key, bddl=str(bddl), type=rtype, hdf5=str(final_hdf5) if succ > 0 else None,
               failed_hdf5=str(final_hdf5) if succ == 0 else None, n_requested=n, n_success=succ, n_failed=fail,
               attempts=succ + fail, complete=succ == n,
               prefix_redundancy=bool(job.get("prefix_redundancy", True)),
               prefix_failures=sum(1 for d in demos if d.get("prefix_ok") is False), start_demo_idx=int(job["start_demo_idx"]),
               actions_from=gen.actions_from, n_base_demos=n_base, seconds=round(time.time() - t_start, 1),
               params=dict(PAUSE_STEPS=PAUSE_STEPS, PAUSE_COUNT=PAUSE_COUNT, HES_DH=HES_DH, HES_B=HES_B,
                           HES_REPS=HES_REPS, DET_R_FREE=DET_R_FREE, DET_R_HOLD=DET_R_HOLD, DET_Z=DET_Z,
                           SPEED_F=SPEED_F, SPEED_F_CONTACT=SPEED_F_CONTACT, REGRASP_MAX_DISP=REGRASP_MAX_DISP),
               demos=demos)
    _write_json(type_dir / "plans" / f"{Path(bddl).stem}.json", rec)
    aggregate_plans(type_dir)
    print(json.dumps(dict(task=key, type=rtype, success=succ, failed=fail, hdf5=rec["hdf5"],
                          seconds=rec["seconds"])), flush=True)
    return dict(task_key=key, type=rtype, n_success=succ, n_failed=fail, hdf5=rec["hdf5"])


def _run_job_safe(job):
    try:
        return run_task_type(job)
    except Exception as exc:
        return dict(task_key=task_key(job["bddl"]), type=job["type"], error=f"{type(exc).__name__}: {exc}",
                    trace=traceback.format_exc()[-2000:])


def build_jobs(args, bddls) -> list:
    jobs = []
    devs = args.egl_devices or [None]
    for b in bddls:
        for t in args.types:
            jobs.append(dict(bpp_root=str(args.bpp_root), bddl=str(b), type=t, n=args.n_per_type,
                             start_demo_idx=args.start_demo_idx, run_dir=str(args.run_dir),
                             resolution=args.resolution, config_path=args.config_path,
                             bddl_path=str(args.bddl_path), suffix=args.suffix, verbose=args.verbose or args.pilot,
                             pilot=args.pilot, max_attempts=args.max_attempts,
                             min_attempts_for_rate_check=args.min_attempts_for_rate_check,
                             min_success_rate=args.min_success_rate, prefix_redundancy=args.prefix_redundancy == "on",
                             egl_device=devs[len(jobs) % len(devs)]))
    return jobs


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bpp-root", type=Path, required=True)
    ap.add_argument("--bddl-path", type=Path, help="bddl_files root (default: BPP's native bddl_files)")
    ap.add_argument("--suffix", default=None, help="as the upstream generator (only used without --bddl-path upstream)")
    ap.add_argument("--config-path", default=None, help="upstream generate_spec.yaml (default: upstream's default)")
    ap.add_argument("--tasks", nargs="+", required=True,
                    help="held-out manifests (glob), bddl files or task names")
    ap.add_argument("--types", default=",".join(TYPES), help="comma list of " + ",".join(TYPES))
    ap.add_argument("--n-per-type", type=int, default=10)
    ap.add_argument("--start-demo-idx", type=int, default=1000)
    ap.add_argument("--run-dir", type=Path, required=True, help="OUT: OUT/<type>/datasets/<split>/<task>_demo.hdf5")
    ap.add_argument("--resolution", type=int, default=128)
    ap.add_argument("--pilot", action="store_true", help="1 task x 2 demos per type; prints per-demo plans + steps")
    ap.add_argument("--max-attempts", type=int, default=None, help="per (task, type); default 4 x n-per-type")
    ap.add_argument("--min-attempts-for-rate-check", type=int, default=20)
    ap.add_argument("--min-success-rate", type=float, default=0.10)
    ap.add_argument("--libero-datasets", type=Path,
                    help="writes a private LIBERO config whose datasets = this dir (base teleop files for actions_from)")
    ap.add_argument("--workers", type=int, default=1, help="parallel (task, type) jobs (one process per job)")
    ap.add_argument("--egl-devices", nargs="*", type=int, help="MUJOCO_EGL_DEVICE_ID per job, round robin")
    ap.add_argument("--prefix-redundancy", choices=("on", "off"), default="on",
                    help="pause / speed / mixed also in the actions_from teleop-replay prefix (copy_actions_from_hdf5)")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="resolve tasks, print sampled plans; no simulator")
    args = ap.parse_args(argv)
    args.types = [t.strip() for t in args.types.split(",") if t.strip()]
    bad = [t for t in args.types if t not in TYPES]
    if bad:
        ap.error(f"unknown types {bad}")
    if args.start_demo_idx < 1000:
        ap.error("--start-demo-idx must be >= 1000 (brief §0)")
    if args.pilot:
        args.n_per_type = 2
    if args.max_attempts is None:
        args.max_attempts = 4 * args.n_per_type          # FABLE-REVIEW: bounds the regrasp / detour failure loops
    if args.bddl_path is None:
        args.bddl_path = native_bddl_root(args.bpp_root)
    return args


def main(argv=None):
    args = parse_args(argv)
    bddls = resolve_tasks(args.tasks, args.bddl_path)
    if args.pilot:
        bddls = bddls[:1]
    print(json.dumps(dict(tasks=[task_key(b) for b in bddls], types=args.types, n_per_type=args.n_per_type,
                          start_demo_idx=args.start_demo_idx, run_dir=str(args.run_dir))), flush=True)
    if args.dry_run:
        for b in bddls:
            for t in args.types:
                for i in range(args.start_demo_idx, args.start_demo_idx + args.n_per_type):
                    s = stable_seed(task_key(b), i, t)
                    print(json.dumps(dict(task=task_key(b), type=t, demo_idx=i, plan=sample_plan(t, s))))
        return 0
    if args.libero_datasets:
        private_libero_config(args.bpp_root, args.libero_datasets, args.run_dir)
    jobs = build_jobs(args, bddls)
    if args.workers <= 1:
        res = [_run_job_safe(j) for j in jobs]
    else:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(args.workers, maxtasksperchild=1) as pool:
            res = pool.map(_run_job_safe, jobs, chunksize=1)
    _write_json(Path(args.run_dir) / f"run_summary_{time.strftime('%Y%m%dT%H%M%S')}.json", res)
    errs = [r for r in res if r.get("error")]
    for r in errs:
        print(f"[liberogen] JOB ERROR {r['task_key']} {r['type']}: {r['error']}\n{r.get('trace', '')}", flush=True)
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
