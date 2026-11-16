#!/usr/bin/env python3
"""Collect one isolated, continuous pick/place recovery trial (never run on import).

Only an explicitly selected canonical TRAIN episode supplies initial state and
object-relative expert geometry. Policy payload contains T actions and T+1 raw
RGB/proprio observations; it is NOT the native post-action HDF5 schema. A common
BPP/TS adapter is still required. No weak completion labels are produced.
"""
from __future__ import annotations

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_root), str(_root / "implementation")]


import argparse
from contextlib import contextmanager
from dataclasses import asdict, dataclass
import hashlib
import importlib
import importlib.metadata
import json
import os
import random
import shlex
import subprocess
import tempfile
import traceback

import numpy as np

OBS_KEYS = ("agentview_image", "robot0_eye_in_hand_image", "robot0_eef_pos",
            "robot0_eef_quat", "robot0_joint_pos", "robot0_gripper_qpos")
RECOVERY_PROTOCOLS = ("missed-grasp-retry-v1", "transport-drop-retry-v1")
TRANSPORT_DROP_WINDOW_STEPS = 10


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class Protocol:
    # Engineering thresholds, NOT upstream LIBERO ground-truth definitions.
    offset_x: float = 0.02
    offset_y: float = 0.0
    close_steps: int = 8  # 0.4 s at native 20 Hz
    stable_steps: int = 10
    lift_m: float = 0.04
    min_eef_lift_m: float = 0.025
    max_missed_object_motion_m: float = 0.006
    min_grasp_object_lift_m: float = 0.015
    max_relative_drift_m: float = 0.012
    max_goal_motion_m: float = 0.003
    transport_drop_separation_m: float = 0.02
    offset_tolerance_m: float = 0.002
    open_steps: int = 10
    max_steps: int = 1500

    def validate(self):
        numeric = np.asarray(list(asdict(self).values()), dtype=float)
        if not np.isfinite(numeric).all():
            raise ValueError("Protocol values must be finite")
        if not 0.01 <= np.hypot(self.offset_x, self.offset_y) <= 0.03:
            raise ValueError("First-round horizontal offset must be 1..3 cm")
        if not 4 <= self.close_steps <= 10 or not 5 <= self.stable_steps <= 40:
            raise ValueError("Use 0.2..0.5 s intervention closure and 5..40 stable steps")
        if not 0.03 <= self.lift_m <= 0.05 or not 1 <= self.open_steps <= 20:
            raise ValueError("Bounded lift/opening required")
        if not 0 < self.min_eef_lift_m < self.lift_m or not 1 <= self.max_steps <= 3000:
            raise ValueError("Invalid lift evidence threshold or total step budget")
        if min(self.max_missed_object_motion_m, self.min_grasp_object_lift_m,
               self.max_relative_drift_m, self.max_goal_motion_m,
               self.transport_drop_separation_m) <= 0:
            raise ValueError("Evidence tolerances must be positive")
        if not 0 < self.offset_tolerance_m <= 0.004:
            raise ValueError("Require offset arrival tolerance in (0, 4 mm]")


def classify_lift(before, window, protocol):
    """Conservative AUDIT classifier; ambiguous trials remain ambiguous."""
    if len(window) != protocol.stable_steps:
        return "insufficient_window", {}
    xyz = np.asarray([item["object_pose"][:3] for item in window])
    ee = np.asarray([item["eef_pos"] for item in window])
    obj_start = np.asarray(before["object_pose"][:3])
    ee_start = np.asarray(before["eef_pos"])
    contact = np.asarray([item["grasp_contact"] for item in window], dtype=bool)
    evidence = {
        "min_eef_lift_m": float(np.min(ee[:, 2] - ee_start[2])),
        "max_object_motion_m": float(np.max(np.linalg.norm(xyz - obj_start, axis=1))),
        "min_object_lift_m": float(np.min(xyz[:, 2] - obj_start[2])),
        "max_relative_drift_m": float(np.max(np.linalg.norm((xyz - ee) - (obj_start - ee_start), axis=1))),
        "contact_frames": int(contact.sum()), "window_frames": len(window),
    }
    if evidence["min_eef_lift_m"] < protocol.min_eef_lift_m:
        return "ambiguous_insufficient_lift", evidence
    if not contact.any() and evidence["max_object_motion_m"] <= protocol.max_missed_object_motion_m:
        return "missed_grasp_audit", evidence
    if contact.all() and evidence["min_object_lift_m"] >= protocol.min_grasp_object_lift_m and evidence["max_relative_drift_m"] <= protocol.max_relative_drift_m:
        return "stable_grasp_audit", evidence
    return "ambiguous_contact_or_motion", evidence


def classify_transport_drop(reference, window, protocol):
    """Hidden expert/audit evidence only; never a policy input or W label.

    Compare object-minus-EEF position to its last stable-grasp value. Every
    observation in the fixed window must support separation and absent contact.
    The caller supplies only observations AFTER the failed native place began.
    """
    evidence = {"window_frames": len(window),
                "required_window_frames": TRANSPORT_DROP_WINDOW_STEPS,
                "separation_threshold_m": protocol.transport_drop_separation_m,
                "threshold_status": "engineering_parameter_pending_physical_validation"}
    if len(window) != TRANSPORT_DROP_WINDOW_STEPS:
        return "ambiguous_insufficient_window", evidence
    bool_keys = ("left_finger_contact", "right_finger_contact", "grasp_contact",
                 "task_goal", "place_predicate")
    try:
        if not isinstance(reference["grasp_contact"], (bool, np.bool_)) or not reference["grasp_contact"]:
            return "ambiguous_reference_contact", evidence
        if any(not isinstance(row[key], (bool, np.bool_)) for row in window for key in bool_keys):
            return "ambiguous_missing_evidence", evidence
        xyz = np.asarray([row["object_pose"][:3] for row in window], dtype=float)
        ee = np.asarray([row["eef_pos"] for row in window], dtype=float)
        ref_xyz = np.asarray(reference["object_pose"], dtype=float)[:3]
        ref_ee = np.asarray(reference["eef_pos"], dtype=float)
        if xyz.shape != (TRANSPORT_DROP_WINDOW_STEPS, 3) or ee.shape != xyz.shape or ref_xyz.shape != (3,) or ref_ee.shape != (3,):
            return "ambiguous_missing_evidence", evidence
        relative, reference_relative = xyz - ee, ref_xyz - ref_ee
        if not np.isfinite(relative).all() or not np.isfinite(reference_relative).all():
            return "ambiguous_missing_evidence", evidence
    except (KeyError, TypeError, ValueError, IndexError):
        return "ambiguous_missing_evidence", evidence
    separation = np.linalg.norm(relative - reference_relative, axis=1)
    evidence.update({"reference_object_minus_eef_m": reference_relative.tolist(),
                     "relative_separation_m": separation.tolist(),
                     "min_relative_separation_m": float(separation.min()),
                     "contact_frames": {key: sum(bool(row[key]) for row in window) for key in bool_keys[:3]},
                     "task_goal_frames": sum(bool(row["task_goal"]) for row in window),
                     "place_predicate_frames": sum(bool(row["place_predicate"]) for row in window)})
    if any(evidence["contact_frames"].values()):
        return "ambiguous_contact_or_transient_loss", evidence
    if evidence["task_goal_frames"] or evidence["place_predicate_frames"]:
        return "ambiguous_goal_or_place_satisfied", evidence
    if evidence["min_relative_separation_m"] <= protocol.transport_drop_separation_m:
        return "ambiguous_relative_separation", evidence
    return "transport_drop_audit", evidence


class ContinuousRecorder:
    """Single live environment; one lossless copy of RGB, separate hidden audit."""
    def __init__(self, env, output, audit_fn, max_steps, absolute_action_fn=None, audit_output=None):
        import h5py
        self.env, self.audit_fn, self.max_steps = env, audit_fn, max_steps
        self.absolute_action_fn = absolute_action_fn
        audit_output = Path(output) if audit_output is None else Path(audit_output)
        self.policy = h5py.File(Path(output) / "trajectory.hdf5", "x")
        self.audit_file = h5py.File(audit_output / "audit.hdf5", "x")
        self.event_file = (audit_output / "events.jsonl").open("x", encoding="utf-8")
        self.policy.attrs["schema"] = "tsbpp-continuous-preaction-1"
        self.policy.attrs["observation_alignment"] = "obs[i] before actions[i]; obs[T] is actual terminal observation"
        self.policy.attrs["raw_rgb_orientation"] = "unchanged simulator arrays"
        self.policy.attrs["absolute_commands_recorded"] = absolute_action_fn is not None
        self.audit_file.attrs["model_input_allowed"] = False
        self.steps = 0
        self.rows = []  # only small audit records; images stream directly to HDF5
        self.last_state = self.state()
        self._record_observation(env._get_observations())

    def __getattr__(self, key):
        if key in {"reset", "reset_from_xml_string", "_start_new_episode", "set_init_state"}:
            raise RuntimeError("Reset/restore forbidden inside continuous recovery trial")
        return getattr(self.env, key)

    def state(self):
        return np.asarray(self.env.sim.get_state().flatten(), dtype=np.float64).copy()

    @staticmethod
    def append(file, key, value):
        value = np.asarray(value)
        if key not in file:
            parent, _, name = key.rpartition("/")
            group = file.require_group(parent) if parent else file
            group.create_dataset(name, shape=(0,) + value.shape, maxshape=(None,) + value.shape,
                                 chunks=(1,) + value.shape, dtype=value.dtype,
                                 compression="gzip", compression_opts=1)
        dataset = file[key]
        if dataset.shape[1:] != value.shape or dataset.dtype != value.dtype:
            raise ValueError(f"Changing array contract: {key}")
        dataset.resize(dataset.shape[0] + 1, axis=0)
        dataset[-1] = value

    def _record_observation(self, obs):
        for key in OBS_KEYS:
            value = np.asarray(obs[key])
            if "image" in key and (value.dtype != np.uint8 or value.ndim != 3 or value.shape[-1] != 3):
                raise ValueError(f"Require raw uint8 HWC camera: {key}")
            if not np.isfinite(value).all():
                raise ValueError(f"Nonfinite observation: {key}")
            self.append(self.policy, "obs/" + key, value)
        self.append(self.policy, "observation_times", np.float64(self.env.sim.data.time))
        row = self.audit_fn(self.env, obs)
        row["eef_pos"] = np.asarray(obs["robot0_eef_pos"]).copy()
        self.rows.append(row)
        self.append(self.audit_file, "states", self.state())
        for key, value in row.items():
            self.append(self.audit_file, key, value)

    def step(self, action):
        if self.steps >= self.max_steps:
            raise RuntimeError("Total real-action budget exhausted")
        if not np.array_equal(self.state(), self.last_state):
            raise RuntimeError("Unrecorded state change / reset detected before action")
        action = np.asarray(action, dtype=np.float64)
        if action.shape != (7,) or not np.isfinite(action).all():
            raise ValueError("Expected finite 7D native delta command")
        before_time = float(self.env.sim.data.time)
        result = self.env.step(action)
        self.steps += 1
        self.last_state = self.state()
        after_time = float(self.env.sim.data.time)
        if not after_time > before_time:
            raise RuntimeError("Simulator time did not advance continuously")
        obs, reward, done, _ = result
        self.append(self.policy, "actions", action)
        if self.absolute_action_fn is not None:
            absolute = np.asarray(self.absolute_action_fn(self.env, action), dtype=np.float64)
            if absolute.shape != (7,) or not np.isfinite(absolute).all():
                raise ValueError("Invalid executed absolute controller command")
            self.append(self.policy, "abs_actions", absolute)
            if hasattr(self.env, "robots"):
                controller = self.env.robots[0].controller
                self.append(self.audit_file, "controller_goal_pos", np.asarray(controller.goal_pos).copy())
                self.append(self.audit_file, "controller_goal_ori", np.asarray(controller.goal_ori).copy())
        self.append(self.policy, "action_times", np.float64(before_time))
        # True means actually executed, including unsuccessful/recovery commands.
        self.append(self.policy, "action_valid", np.bool_(True))
        self.append(self.audit_file, "native_reward", np.float64(reward))
        self.append(self.audit_file, "native_done", np.bool_(done))
        self._record_observation(obs)
        return result

    def event(self, name, **fields):
        self.event_file.write(json.dumps({"event": name, "action_index": self.steps,
                                         "observation_index": self.steps, **fields}) + "\n")
        self.event_file.flush()

    def close(self):
        self.policy.attrs["terminal_observation_index"] = self.steps
        self.policy.attrs["action_count"] = self.steps
        self.event_file.close()
        self.policy.close()
        self.audit_file.close()


def hold(env, steps, closed):
    command = np.zeros(7)
    command[-1] = 1.0 if closed else -1.0
    for _ in range(steps):
        env.step(command)


def call_native(recorder, phase, function, *args, **kwargs):
    """Log collector-to-native call boundaries without changing the controller."""
    start = recorder.steps
    fields = {"phase": phase, "method": function.__name__, "start_action_index": start,
              "arguments": [value.tolist() if isinstance(value, np.ndarray) else value for value in args],
              "keyword_arguments": {key: value.tolist() if isinstance(value, np.ndarray) else value
                                    for key, value in kwargs.items()}}
    recorder.event("native_call_start", **fields)
    try:
        returned = function(*args, **kwargs)
    except Exception as exc:
        recorder.event("native_call_error", **fields, end_action_index=recorder.steps,
                       error_type=type(exc).__name__)
        raise
    recorder.event("native_call_end", **fields, end_action_index=recorder.steps,
                   returned=bool(returned) if isinstance(returned, (bool, np.bool_)) else returned)
    return returned


def finish_place(expert, recorder, grasp_stage, place_stage, protocol):
    recorder.event("place_start")
    start = recorder.steps
    controller_success = bool(call_native(recorder, "place", expert.complete_stage,
                                          grasp_stage, place_stage, demo_idx=0))
    call_indices = {"native_place_start_action_index": start,
                    "native_place_end_action_index": recorder.steps}
    if not controller_success:
        # A failed movement may still be holding the object. Do not turn an
        # audit into an unrequested release or invent a stable goal window.
        result = {**call_indices, "controller_reported_success": False, "stable_goal_audit": False,
                  "goal_audit_status": "not_run_controller_failed",
                  "goal_window_object_motion_m": None, "goal_window_steps": 0}
        recorder.event("place_audit", **result)
        return result
    hold(recorder, protocol.stable_steps, closed=False)
    window = recorder.rows[-protocol.stable_steps:]
    xyz = np.asarray([row["object_pose"][:3] for row in window])
    motion = float(np.max(np.linalg.norm(xyz - xyz[0], axis=1)))
    stable_goal = all(row["task_goal"] and row["place_predicate"] and not row["grasp_contact"] for row in window) and motion <= protocol.max_goal_motion_m
    result = {**call_indices, "controller_reported_success": controller_success, "stable_goal_audit": bool(stable_goal),
              "goal_window_object_motion_m": motion, "goal_window_steps": len(window)}
    recorder.event("place_audit", **result)
    return result


def collect_trial(expert, native, recorder, stages, protocol, *, recovery_protocol="missed-grasp-retry-v1"):
    """No reset/state restoration here or in native movement/grasp/place calls."""
    protocol.validate()
    if recovery_protocol not in RECOVERY_PROTOCOLS:
        raise ValueError("Unknown recovery protocol")
    grasp_stage, place_stage = stages
    object_name = grasp_stage.split()[1].lower()
    result = {"intervention_executed": False, "missed_grasp_observed": False,
              "recovery_attempted": False, "stable_goal_audit": False,
              "recovery_protocol": recovery_protocol, "recovery_attempt_count": 0,
              "transport_drop_observed": False, "recovery_trigger": None,
              "reset_during_episode": False, "thresholds_status": "engineering_protocol_pending_physical_validation"}
    recorder.event("approach_start")
    if not call_native(recorder, "approach", expert.move_from_to, object_name, grasp_stage, demo_idx=0):
        return {**result, "outcome": "approach_controller_failed"}
    recorder.event("intervention_reference", reference_observation_index=recorder.steps,
                   reference_audit_state_index=recorder.steps)
    reference_pose = native.get_robot_poses_at_current_state(recorder)
    pose = reference_pose.copy()
    pose[:2] += [protocol.offset_x, protocol.offset_y]
    recorder.event("offset_start", world_xy_m=[protocol.offset_x, protocol.offset_y])
    # This is real motion, not a simulator object/state perturbation.
    offset_start = recorder.steps
    offset_arrived = call_native(recorder, "offset", expert.move_to_pose, pose,
                                 close_gripper=False, max_steps=100,
                                 pos_threshold=protocol.offset_tolerance_m)
    actual_pose = native.get_robot_poses_at_current_state(recorder)
    displacement = actual_pose[:3] - reference_pose[:3]
    result["offset_execution"] = {"actual_world_xy_m": displacement[:2].tolist(),
                                  "actual_world_xyz_m": displacement.tolist(),
                                  "actual_xy_norm_m": float(np.linalg.norm(displacement[:2])),
                                  "actual_3d_norm_m": float(np.linalg.norm(displacement)),
                                  "target_error_m": float(np.linalg.norm(actual_pose[:3] - pose[:3])),
                                  "controller_reported_arrived": bool(offset_arrived),
                                  "movement_steps": recorder.steps - offset_start,
                                  "closure_duration_excludes_offset_motion_and_lift": True}
    recorder.event("offset_end", **result["offset_execution"])
    if not offset_arrived:
        return {**result, "outcome": "offset_controller_failed"}
    if np.linalg.norm(actual_pose[:3] - pose[:3]) > protocol.offset_tolerance_m:
        return {**result, "outcome": "offset_not_reached"}
    if not (0.01 <= np.linalg.norm(displacement[:2]) <= 0.03 and
            0.01 <= np.linalg.norm(displacement) <= 0.03):
        return {**result, "outcome": "actual_offset_outside_protocol_bounds"}
    before = recorder.rows[-1]
    result["intervention_executed"] = True
    attempt_start_index = recorder.steps
    recorder.event("attempt_start", attempt=0, closure_steps=protocol.close_steps,
                   closure_seconds=protocol.close_steps / 20.0)
    hold(recorder, protocol.close_steps, closed=True)
    lift = native.get_robot_poses_at_current_state(recorder)
    lift[2] += protocol.lift_m
    moved = call_native(recorder, "initial_lift", expert.move_to_pose, lift, close_gripper=True, max_steps=100)
    hold(recorder, protocol.stable_steps, closed=True)
    classification, evidence = classify_lift(before, recorder.rows[-protocol.stable_steps:], protocol)
    evidence["contact_frames_during_entire_attempt"] = sum(
        bool(row["grasp_contact"]) for row in recorder.rows[attempt_start_index + 1:])
    if classification == "missed_grasp_audit" and evidence["contact_frames_during_entire_attempt"]:
        classification = "transient_contact_or_dropped_grasp"
    recorder.event("attempt_audit", attempt=0, classification=classification,
                   lift_controller_reported_success=bool(moved), evidence=evidence)
    result["intervention_audit"] = {"classification": classification, "evidence": evidence}
    if classification == "stable_grasp_audit":
        reference_index = recorder.steps
        reference = recorder.rows[-1]
        placed = finish_place(expert, recorder, grasp_stage, place_stage, protocol)
        if recovery_protocol != "transport-drop-retry-v1" or placed["controller_reported_success"]:
            return {**result, **placed, "outcome": "success_without_miss" if placed["stable_goal_audit"] else "no_miss_place_failed"}
        first = max(reference_index + 1, recorder.steps - TRANSPORT_DROP_WINDOW_STEPS + 1)
        drop_classification, drop_evidence = classify_transport_drop(reference, recorder.rows[first:], protocol)
        drop_evidence.update({"reference_observation_index": reference_index,
                              "window_first_observation_index": first if first <= recorder.steps else None,
                              "window_last_observation_index": recorder.steps if first <= recorder.steps else None})
        result["initial_place_audit"] = placed
        result["transport_drop_audit"] = {"classification": drop_classification, "evidence": drop_evidence}
        recorder.event("transport_drop_audit", classification=drop_classification, evidence=drop_evidence)
        if drop_classification != "transport_drop_audit":
            return {**result, **placed, "outcome": "ambiguous_transport_failure_preserved"}
        result["transport_drop_observed"] = True
        result["recovery_trigger"] = "transport_drop_audit"
    elif classification == "missed_grasp_audit":
        result["missed_grasp_observed"] = True
        result["recovery_trigger"] = "missed_grasp_audit"
    else:
        return {**result, "outcome": "ambiguous_intervention_preserved"}
    result["recovery_attempted"] = True
    result["recovery_attempt_count"] = 1
    recorder.event("retry_start", attempt=1, trigger=result["recovery_trigger"])
    hold(recorder, protocol.open_steps, closed=False)
    retract = native.get_robot_poses_at_current_state(recorder)
    retract[2] += protocol.lift_m
    if not call_native(recorder, "retry_retract", expert.move_to_pose, retract, close_gripper=False, max_steps=100):
        return {**result, "outcome": "retract_controller_failed"}
    if not call_native(recorder, "retry_grasp", expert.complete_stage, None, grasp_stage, demo_idx=0):
        return {**result, "outcome": "retry_grasp_controller_failed"}
    retry_before = recorder.rows[-1]
    lift = native.get_robot_poses_at_current_state(recorder)
    lift[2] += protocol.lift_m
    moved = call_native(recorder, "retry_lift", expert.move_to_pose, lift, close_gripper=True, max_steps=100)
    hold(recorder, protocol.stable_steps, closed=True)
    classification, evidence = classify_lift(retry_before, recorder.rows[-protocol.stable_steps:], protocol)
    recorder.event("attempt_audit", attempt=1, classification=classification,
                   lift_controller_reported_success=bool(moved), evidence=evidence)
    result["retry_audit"] = {"classification": classification, "evidence": evidence}
    if classification != "stable_grasp_audit":
        return {**result, "outcome": "retry_grasp_not_stable"}
    placed = finish_place(expert, recorder, grasp_stage, place_stage, protocol)
    recovered = "transport_drop_then_recovered" if result["transport_drop_observed"] else "missed_grasp_then_recovered"
    return {**result, **placed, "outcome": recovered if placed["stable_goal_audit"] else "retry_place_failed"}


def select_source(manifest_path, expected_sha256, demo_key, bddl):
    raw = Path(manifest_path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("Pinned source manifest SHA mismatch")
    manifest = json.loads(raw)
    if manifest.get("status") != "success" or manifest.get("verified") is not True or manifest.get("canonical_published") is not True:
        raise ValueError("Require verified published canonical manifest")
    episodes = [item for item in manifest["episodes"] if item["demo_key"] == demo_key]
    if len(episodes) != 1 or episodes[0]["role"] != "train":
        raise ValueError("Reference/initial episode must be explicitly TRAIN")
    path = Path(manifest["canonical_path"]).resolve()
    if path.stem.removesuffix("_demo") != Path(bddl).stem:
        raise ValueError("Canonical task filename must match explicit BDDL")
    if path.stat().st_size != manifest["canonical"]["bytes"]:
        raise ValueError("Canonical source byte-size changed")
    return manifest, episodes[0], path


def validate_stages(metadata):
    stages = metadata["execution_steps"]
    predicates = [stage.lower().split() for stage in stages]
    if metadata.get("actions_from") or len(predicates) != 2 or len(predicates[0]) != 2 or len(predicates[1]) != 3 or predicates[0][0] != "grasp" or predicates[1][0] != "place" or predicates[0][1] != predicates[1][1]:
        raise ValueError("First-round collector requires exactly Grasp X -> Place X Y, with no actions_from prefix")
    return stages


@contextmanager
def native_import(bpp_root):
    """Scoped log override avoids native import creating ~/.robosuite logs."""
    from tools.audits.libero_alignment_probe import avoid_shared_robosuite_log
    config = os.environ.get("LIBERO_CONFIG_PATH")
    if not config or not (Path(config) / "config.yaml").is_file():
        raise RuntimeError("Set an existing private LIBERO_CONFIG_PATH before launch")
    script_dir = bpp_root / "behavior_prompting/train_network/scripts/libero"
    sys.path[:0] = [str(bpp_root), str(bpp_root / "deps/LIBERO"), str(script_dir)]
    package = importlib.import_module("behavior_prompting.train_network")
    original = package.fix_robosuite_log_permission_issue
    package.fix_robosuite_log_permission_issue = lambda: None
    try:
        with avoid_shared_robosuite_log():
            yield importlib.import_module("generate_demonstrations")
    finally:
        package.fix_robosuite_log_permission_issue = original


def initialize_state(native, env, xml, state, seed):
    """Only before recording, or in the completely separate reference env."""
    env.seed(seed)
    env.reset()
    env.reset_from_xml_string(xml)
    env.sim.reset()
    native.set_sim_state_from_flattened_with_update(env, state)
    for robot in env.robots:
        robot.controller.update(force=True)
        robot.controller.reset_goal()


def close_render_environment(env):
    """Robosuite's MjrContext.free needs its OWN GL context to be current."""
    sim = getattr(env, "sim", None)
    context = getattr(sim, "_render_context_offscreen", None)
    if context is not None:
        context.gl_ctx.make_current()
    env.close()


def make_expert(native, args, source, temporary_root, report):
    from tools.audits.libero_alignment_probe import relocate_libero_assets, DEFAULT_LIBERO_ASSET_MARKER
    from libero.libero.utils.utils import postprocess_model_xml
    import h5py
    metadata = native.load_metadata_for_task(str(args.bddl), bddl_path=str(args.bddl.parent.parent))
    stages = validate_stages(metadata)
    with h5py.File(source, "r") as file:
        demo = file["data/" + args.demo]
        states = np.asarray(demo["states"])
        if states.ndim != 2 or len(states) < 2 or states.shape[1] > 4096 or not np.isfinite(states).all():
            raise ValueError("Require finite original low-dimensional simulator states")
        xml = demo.attrs["model_file"]
        if isinstance(xml, bytes):
            xml = xml.decode()
    report["stored_xml_sha256"] = hashlib.sha256(xml.encode()).hexdigest()
    xml = postprocess_model_xml(xml, {})
    xml, remaps = relocate_libero_assets(xml, args.bpp_root / "deps/LIBERO/libero/libero/assets",
                                       [DEFAULT_LIBERO_ASSET_MARKER] + args.libero_asset_marker)
    report["asset_remaps"] = remaps
    report["processed_xml_sha256"] = hashlib.sha256(xml.encode()).hexdigest()
    for path in (args.bddl.parent / "task_metadata.yaml",
                 args.bddl.parent.parent / metadata["base_split_name"] / "task_metadata.yaml"):
        if path.is_file():
            report["source_hashes"][str(path.resolve())] = sha256(path)
    reference_env = None

    class CanonicalExpert(native.TaskDemonstrationGenerator):
        def get_rel_robot_pose_from_teleop_data(self, stage):
            nonlocal reference_env
            if stage.lower().split()[0] != "grasp":
                return super().get_rel_robot_pose_from_teleop_data(stage)
            object_name = stage.lower().split()[1]
            reference_env, _, _ = native.get_environment(str(args.bddl), use_camera_obs=False, suppress_print=True)
            initialize_state(native, reference_env, xml, states[0], args.seed)
            for index, state in enumerate(states):
                native.set_sim_state_from_flattened_with_update(reference_env, state)
                if self.check_object_grasped(reference_env, object_name)[0]:
                    relative = native.compute_relative_pose(native.get_robot_poses_at_current_state(reference_env),
                                                            native.get_object_pose(reference_env, object_name))
                    report["grasp_reference"] = {"state_index": index, "relative_pose_xyzw": relative.tolist(),
                                                 "source": "same-task train demo, separate reference environment",
                                                 "selection": "first native grasp contact; controller state not serialized"}
                    return [{"relative_pose": relative, "object_name": object_name, "use_position_only": False}]
            raise ValueError("No native grasp contact found in selected reference demo")

    expert = None
    try:
        expert = CanonicalExpert(str(args.bddl), vis_grasp_poses=True, run_dir=str(temporary_root),
                                 resolution=args.resolution, suppress_print=True, skip_variations=True,
                                 config_path=str(args.generator_config), bddl_path=str(args.bddl.parent.parent))
        # Constructor only wraps; wrapper has never reset/stepped and has no data.
        wrapper = expert.env
        if wrapper.has_interaction:
            raise RuntimeError("Unexpected native wrapper interaction before recorder")
        expert.env = wrapper.env
        # Native render() does not re-bind the GL context each call. Closing the
        # reference AFTER initializing the live env corrupts its later renders.
        # End reference rendering first; only then create the final live context.
        if reference_env is not None:
            close_render_environment(reference_env)
            reference_env = None
        initialize_state(native, expert.env, xml, states[0], args.seed)
        expert.env.sim._render_context_offscreen.gl_ctx.make_current()
        report["render_context_lifecycle"] = "reference closed with own context current BEFORE final execution initialization; execution context explicitly current before recording"
        return expert, stages
    except BaseException:
        if expert is not None:
            close_render_environment(expert.env)
        raise
    finally:
        if reference_env is not None:
            close_render_environment(reference_env)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", required=True, type=Path)
    parser.add_argument("--source-manifest-sha256", required=True)
    parser.add_argument("--demo", required=True)
    parser.add_argument("--bddl", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--audit-dir", type=Path,
                        help="Separate new directory for hidden audit, events, plan and manifest")
    parser.add_argument("--bpp-root", type=Path, default=Path(__file__).resolve().parents[3] / "BPP")
    parser.add_argument("--generator-config", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--resolution", type=int, default=128)
    parser.add_argument("--libero-asset-marker", action="append", default=[])
    parser.add_argument("--recovery-protocol", choices=RECOVERY_PROTOCOLS, default=RECOVERY_PROTOCOLS[0])
    for name, value in asdict(Protocol()).items():
        parser.add_argument("--" + name.replace("_", "-"), type=type(value), default=value)
    args = parser.parse_args(argv)
    protocol = Protocol(**{name: getattr(args, name) for name in asdict(Protocol())})
    protocol.validate()
    if args.resolution != 128:
        parser.error("First-round protocol keeps native 128x128 camera resolution")
    args.bpp_root, args.bddl, args.output_dir = args.bpp_root.resolve(), args.bddl.resolve(), args.output_dir.resolve()
    args.audit_dir = args.output_dir if args.audit_dir is None else args.audit_dir.resolve()
    args.generator_config = args.generator_config or args.bpp_root / "behavior_prompting/train_network/scripts/libero/generate_demonstrations_configs/generate_spec.yaml"
    args.output_dir.mkdir(parents=True, exist_ok=False)
    if args.audit_dir != args.output_dir:
        args.audit_dir.mkdir(parents=True, exist_ok=False)
    sys.dont_write_bytecode = True
    report = {"schema": "tsbpp-recovery-trial-1", "status": "started", "seed": args.seed,
              "command": shlex.join([sys.executable, str(Path(__file__).resolve())] + (sys.argv[1:] if argv is None else argv)),
              "protocol": asdict(protocol), "model_methods_shared": ["BPP", "TS-BPP"],
              "recovery_protocol": args.recovery_protocol,
              "transport_drop_window_steps": TRANSPORT_DROP_WINDOW_STEPS,
              "weak_completion_labels_generated": False, "native_training_adapter_ready": False,
              "controller_state_note": "Original controller internals are not serialized; reinitialized before first recorded action only",
              "environment": {key: os.environ.get(key) for key in ("LIBERO_CONFIG_PATH", "CUDA_VISIBLE_DEVICES", "MUJOCO_EGL_DEVICE_ID", "MUJOCO_GL")},
              "versions": {name: importlib.metadata.version(name) for name in ("numpy", "h5py")}}
    report["source_hashes"] = {str(Path(__file__).resolve()): sha256(__file__)}
    for name in ("scipy", "robosuite", "mujoco", "mujoco-py", "torch"):
        try:
            report["versions"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            report["versions"][name] = None
    recorder, expert = None, None
    with (args.audit_dir / "trial_plan.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
    try:
        manifest, episode, source = select_source(args.source_manifest, args.source_manifest_sha256, args.demo, args.bddl)
        report["parent_episode_uid"] = episode["episode_uid"]
        report["episode_uid"] = episode["episode_uid"] + "::recovery::" + hashlib.sha256(report["command"].encode()).hexdigest()[:16]
        report["task_uid"] = manifest["task_uid"]
        report["role"] = "train"
        report["source"] = {"manifest": str(args.source_manifest.resolve()), "manifest_sha256": args.source_manifest_sha256,
                            "canonical_path": str(source), "canonical_sha256_recorded": manifest["canonical"]["sha256"],
                            "canonical_sha256_verified_this_run": False, "stat": {"bytes": source.stat().st_size, "mtime_ns": source.stat().st_mtime_ns}}
        observed_source_sha = sha256(source)
        report["source"]["canonical_sha256_observed"] = observed_source_sha
        if observed_source_sha != manifest["canonical"]["sha256"]:
            raise ValueError("Canonical HDF5 content SHA changed")
        report["source"]["canonical_sha256_verified_this_run"] = True
        native_dir = args.bpp_root / "behavior_prompting/train_network/scripts/libero"
        paths = [Path(__file__), args.bddl, args.generator_config, native_dir / "generate_demonstrations.py",
                 native_dir / "collect_demonstration.py", native_dir / "create_dataset.py", (Path(__file__).resolve().parents[2] / 'tools/audits/libero_alignment_probe.py')]
        report["source_hashes"] = {str(path.resolve()): sha256(path) for path in paths}
        report["bpp_commit"] = subprocess.check_output(["git", "-C", str(args.bpp_root), "rev-parse", "HEAD"], text=True).strip()
        random.seed(args.seed)
        np.random.seed(args.seed)
        with native_import(args.bpp_root) as native, tempfile.TemporaryDirectory(prefix="native_init_", dir=args.audit_dir) as temp:
            import inspect
            wrapper_source = Path(inspect.getfile(native.DataCollectionWrapper))
            report["source_hashes"][str(wrapper_source.resolve())] = sha256(wrapper_source)
            expert, stages = make_expert(native, args, source, temp, report)
            report["execution_steps"] = stages
            report["native_env_info"] = json.loads(expert.env_info)
            report["problem_info"] = expert.problem_info
            report["control_frequency_hz"] = expert.env.control_freq
            report["image_convention"] = importlib.import_module("robosuite.macros").IMAGE_CONVENTION
            object_name = stages[0].split()[1].lower()
            robot_geom_ids = {i for i in range(expert.env.sim.model.ngeom)
                              if any(prefix in ((expert.env.sim.model.geom_id2name(i) or "") + " " +
                                                (expert.env.sim.model.body_id2name(int(expert.env.sim.model.geom_bodyid[i])) or ""))
                                     for prefix in ("robot0", "gripper0"))}
            def audit(env, obs):
                gripper = env.robots[0].gripper
                object_geoms = env.get_object(object_name).contact_geoms
                contacts = env.sim.data.contact[:env.sim.data.ncon]
                return {"object_pose": native.get_object_pose(env, object_name),
                        "grasp_contact": np.bool_(expert.check_object_grasped(env, object_name)[0]),
                        "left_finger_contact": np.bool_(env.check_contact(gripper.important_geoms["left_fingerpad"], object_geoms)),
                        "right_finger_contact": np.bool_(env.check_contact(gripper.important_geoms["right_fingerpad"], object_geoms)),
                        "robot_contact_count": np.int64(sum(int(c.geom1) in robot_geom_ids or int(c.geom2) in robot_geom_ids for c in contacts)),
                        "sim_contact_count": np.int64(env.sim.data.ncon),
                        "task_goal": np.bool_(env._check_success()),
                        "place_predicate": np.bool_(expert.check_predicate_success(env, stages[1]))}
            def absolute_action(env, action):
                # Exact native create_dataset.py conversion, at actual execution time.
                controller = env.robots[0].controller
                return np.concatenate([controller.goal_pos,
                                       native.Rotation.from_matrix(controller.goal_ori).as_rotvec(),
                                       action[-1:]])
            recorder = ContinuousRecorder(expert.env, args.output_dir, audit, protocol.max_steps,
                                          absolute_action_fn=absolute_action, audit_output=args.audit_dir)
            recorder.audit_file.attrs["model_file"] = expert.env.sim.model.get_xml()
            recorder.audit_file.attrs["parent_episode_uid"] = episode["episode_uid"]
            expert.env = recorder
            if recorder.rows[0]["task_goal"]:
                raise ValueError("Initial state already satisfies goal; trial rejected and retained")
            report["result"] = collect_trial(expert, native, recorder, stages, protocol,
                                             recovery_protocol=args.recovery_protocol)
            report["status"] = "completed"
    except Exception as exc:
        report["status"] = "error_preserved"
        report["error"] = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
    finally:
        if recorder is not None:
            report["executed_steps"] = recorder.steps
            recorder.event("trial_end", status=report["status"], outcome=report.get("result", {}).get("outcome"))
            recorder.close()
        if expert is not None:
            try:
                close_render_environment(expert.env.env if isinstance(expert.env, ContinuousRecorder) else expert.env)
            except Exception as exc:
                report["environment_close_error"] = str(exc)
        report["outputs"] = {str(path): {"bytes": path.stat().st_size, "sha256": sha256(path)}
                             for directory in {args.output_dir, args.audit_dir}
                             for path in directory.iterdir() if path.is_file()}
        with (args.audit_dir / "manifest.json").open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2)
        print(json.dumps({"status": report["status"], "outcome": report.get("result", {}).get("outcome"),
                          "manifest": str(args.audit_dir / "manifest.json")}))
    return 0 if report["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
