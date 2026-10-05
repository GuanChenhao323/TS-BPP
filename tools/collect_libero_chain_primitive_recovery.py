#!/usr/bin/env python3
"""Collect continuous recovery trials for Open / TurnOn / Push Chain primitives.

BPP's native generator has a scripted current-state controller for Grasp/Place,
but Open/TurnOn/Touch are supplied by successful action replay.  This collector
therefore does NOT invent a new expert.  It uses one verified TRAIN
demonstration of the exact Chain task as a source action trace.

Protocol:
  1. identify the first task requirement from native execution_steps:
       Open X, TurnOn X, or Touch X -> Place X Y (push);
  2. find the first source state where that native requirement is satisfied;
  3. replay the real source prefix in one continuously recorded environment;
  4. execute a bounded, scaled-motion version of the source interaction window;
     accept it as a failed/partial attempt only if the native requirement remains
     false;
  5. without reset/state mutation, retry the unscaled source interaction window;
     accept correction only if the native requirement becomes true;
  6. continue the source suffix and require the full native task goal to remain
     true for a fixed real control window.

All intervention/replay indices and predicates are hidden audit provenance.  The
published correction episode later contains RGB/proprio and actually executed
correction actions only; no stage ID, predicate, attempt ID or source index is a
policy input.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import shlex
import subprocess
import sys
import traceback

import h5py
import numpy as np

from collect_libero_recovery import (
    ContinuousRecorder, close_render_environment, initialize_state, native_import,
    sha256,
)

PROTOCOL = "chain-primitive-underact-retry-v1"
SUPPORTED_PRIMITIVES = ("open", "turnon", "push")


@dataclass(frozen=True)
class UnderactProtocol:
    attempt_window_steps: int = 20
    motion_scale: float = 0.25
    max_retry_passes: int = 2
    retry_tail_steps: int = 10
    stable_goal_steps: int = 10
    max_total_steps: int = 2200

    def validate(self):
        if not 4 <= self.attempt_window_steps <= 80:
            raise ValueError("attempt_window_steps must be 4..80")
        if not 0.05 <= self.motion_scale <= 0.6:
            raise ValueError("motion_scale must be in [0.05, 0.6]")
        if not 1 <= self.max_retry_passes <= 3:
            raise ValueError("max_retry_passes must be 1..3")
        if not 0 <= self.retry_tail_steps <= 40:
            raise ValueError("retry_tail_steps must be 0..40")
        if not 3 <= self.stable_goal_steps <= 40:
            raise ValueError("stable_goal_steps must be 3..40")
        if not 100 <= self.max_total_steps <= 5000:
            raise ValueError("max_total_steps must be 100..5000")


def load_bound_json(path, expected_sha256):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("SHA256 mismatch: " + str(path))
    return json.loads(raw)


def choose_first_requirement(execution_steps):
    """Return (primitive, terminal_stage, consumed_stage_count).

    These are native generator declarations used only to design collection.
    They are never model stage labels.
    """
    if not execution_steps:
        raise ValueError("Task has no native execution_steps")
    parsed = [stage.lower().split() for stage in execution_steps]
    head = parsed[0][0]
    if head == "open" and len(parsed[0]) == 2:
        return "open", execution_steps[0], 1
    if head == "turnon" and len(parsed[0]) == 2:
        return "turnon", execution_steps[0], 1
    if (head == "touch" and len(parsed) >= 2 and parsed[1][0] == "place"
            and len(parsed[0]) == 2 and len(parsed[1]) == 3
            and parsed[0][1] == parsed[1][1]):
        return "push", execution_steps[1], 2
    if head == "grasp" and len(parsed) >= 2 and parsed[1][0] == "place":
        raise ValueError(
            "Grasp->Place uses the existing missed-grasp/transport-drop recovery collector; "
            "do not replace it with this replay protocol")
    raise ValueError("Unsupported first Chain primitive: " + execution_steps[0])


def stage_satisfied(env, stage):
    predicate = [part.lower() for part in stage.split()]
    raw = env.env if hasattr(env, "env") else env
    if predicate[0] == "place":
        if len(predicate) != 3:
            raise ValueError("Place stage must have two arguments")
        on = ["on", predicate[1], predicate[2]]
        inside = ["in", predicate[1], predicate[2]]
        option1 = bool(raw._eval_predicate(on))
        try:
            option2 = bool(raw._eval_predicate(inside))
        except Exception:
            option2 = False
        return option1 or option2
    if predicate[0] not in {"open", "turnon"} or len(predicate) != 2:
        raise ValueError("Collector only audits Open, TurnOn, and Touch->Place endpoints")
    return bool(raw._eval_predicate(predicate))


def first_satisfied_state(native, env, states, stage):
    values = []
    for state in states:
        native.set_sim_state_from_flattened_with_update(env, state)
        values.append(stage_satisfied(env, stage))
    positive = np.flatnonzero(values)
    if not len(positive) or positive[0] == 0:
        raise ValueError("Source demo lacks a false->true first-requirement transition")
    first = int(positive[0])
    if any(values[:first]):
        raise ValueError("First requirement source truth is nonmonotone before its first event")
    if not all(values[first:]):
        raise ValueError("Source first-requirement predicate does not remain true after its first event")
    return first, np.asarray(values, dtype=bool)


def source_episode(manifest, demo_key, bddl):
    if (manifest.get("status") != "success" or manifest.get("verified") is not True
            or manifest.get("canonical_published") is not True):
        raise ValueError("Require a verified published canonical source")
    matches = [row for row in manifest["episodes"] if row["demo_key"] == demo_key]
    if len(matches) != 1 or matches[0]["role"] != "train":
        raise ValueError("Recovery source must be one explicit TRAIN episode")
    canonical = Path(manifest["canonical_path"]).resolve()
    if canonical.stem.removesuffix("_demo") != Path(bddl).stem:
        raise ValueError("Selected canonical task does not match BDDL")
    if canonical.stat().st_size != manifest["canonical"]["bytes"] or sha256(canonical) != manifest["canonical"]["sha256"]:
        raise ValueError("Canonical source bytes changed")
    return matches[0], canonical


def replay_step(recorder, action, *, source_index, phase, scale):
    action = np.asarray(action, dtype=np.float64).copy()
    if action.shape != (7,) or not np.isfinite(action).all():
        raise ValueError("Require finite native 7D source actions")
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid action scale")
    if scale != 1:
        action[:6] *= scale
    recorder.step(action)
    ContinuousRecorder.append(recorder.audit_file, "source_action_index", np.int64(source_index))
    ContinuousRecorder.append(recorder.audit_file, "source_motion_scale", np.float64(scale))
    ContinuousRecorder.append(recorder.audit_file, "source_phase_code",
                              np.int64({"prefix": 0, "underact": 1, "retry": 2, "suffix": 3, "goal_hold": 4}[phase]))
    return action


def hold_action(gripper_value):
    return np.asarray([0., 0., 0., 0., 0., 0., float(gripper_value)], dtype=np.float64)


def collect(native, env, recorder, actions, *, terminal_stage, event_action, protocol):
    """Execute one continuous under-act -> retry -> suffix trial."""
    start = max(0, event_action - protocol.attempt_window_steps + 1)
    if start >= event_action:
        raise ValueError("Need a nontrivial source interaction window")

    for source_index in range(start):
        replay_step(recorder, actions[source_index], source_index=source_index,
                    phase="prefix", scale=1.0)
    if stage_satisfied(env, terminal_stage):
        return dict(outcome="requirement_already_true_before_attempt",
                    recovery_attempted=False, stable_goal_audit=False,
                    recovery_attempt_count=0, recovery_trigger=None,
                    reset_during_episode=False)

    recorder.event("attempt_start", attempt=0, source_window=[start, event_action],
                   primitive_terminal_stage=terminal_stage)
    for source_index in range(start, event_action + 1):
        replay_step(recorder, actions[source_index], source_index=source_index,
                    phase="underact", scale=protocol.motion_scale)
        if stage_satisfied(env, terminal_stage):
            recorder.event("attempt_audit", attempt=0,
                           classification="unexpected_requirement_success",
                           terminal_stage=terminal_stage)
            return dict(outcome="underact_unexpectedly_succeeded",
                        recovery_attempted=False, stable_goal_audit=False,
                        recovery_attempt_count=0, recovery_trigger=None,
                        reset_during_episode=False)
    recorder.event("attempt_audit", attempt=0,
                   classification="underact_requirement_unsatisfied",
                   terminal_stage=terminal_stage)
    recorder.event("retry_start", attempt=1, trigger="underact_requirement_unsatisfied",
                   source_window=[start, event_action])

    recovered = False
    recovered_source_index = None
    retry_source_stop = min(len(actions), event_action + 1 + protocol.retry_tail_steps)
    recovery_actions = 0
    for retry_pass in range(protocol.max_retry_passes):
        for source_index in range(start, retry_source_stop):
            replay_step(recorder, actions[source_index], source_index=source_index,
                        phase="retry", scale=1.0)
            recovery_actions += 1
            if stage_satisfied(env, terminal_stage):
                recovered = True
                recovered_source_index = source_index
                recorder.event("retry_effect_observed", attempt=1, retry_pass=retry_pass,
                               source_action_index=source_index,
                               terminal_stage=terminal_stage)
                break
        if recovered:
            break
    recorder.event("retry_end", attempt=1, recovered=recovered,
                   executed_correction_actions=recovery_actions,
                   terminal_stage=terminal_stage)
    if not recovered:
        return dict(outcome="retry_did_not_realize_requirement",
                    recovery_attempted=True, stable_goal_audit=False,
                    recovery_attempt_count=1,
                    recovery_trigger="underact_requirement_unsatisfied",
                    reset_during_episode=False)

    # Continue only after the original source requirement endpoint.  We never
    # pretend the repeated source indices changed semantic time; they are hidden
    # provenance for an actually executed correction trajectory.
    suffix_start = max(event_action + 1, int(recovered_source_index) + 1)
    for source_index in range(suffix_start, len(actions)):
        replay_step(recorder, actions[source_index], source_index=source_index,
                    phase="suffix", scale=1.0)

    gripper = float(actions[-1, -1])
    stable = True
    for _ in range(protocol.stable_goal_steps):
        replay_step(recorder, hold_action(gripper), source_index=-1,
                    phase="goal_hold", scale=1.0)
        stable &= bool((env.env if hasattr(env, "env") else env)._check_success())
    recorder.event("goal_audit", stable_goal=bool(stable),
                   stable_steps=protocol.stable_goal_steps)
    return dict(
        outcome=("primitive_underact_then_recovered" if stable
                 else "requirement_recovered_but_full_task_not_stable"),
        recovery_attempted=True,
        stable_goal_audit=bool(stable),
        recovery_attempt_count=1,
        recovery_trigger="underact_requirement_unsatisfied",
        reset_during_episode=False,
        retry_source_window=[start, retry_source_stop - 1],
        recovered_source_action_index=int(recovered_source_index),
        suffix_source_start_index=suffix_start,
        event_source_action_index=event_action,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--source-manifest-sha256", required=True)
    parser.add_argument("--demo", required=True)
    parser.add_argument("--bddl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--audit-dir", type=Path)
    parser.add_argument("--bpp-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--resolution", type=int, default=128)
    for name, value in asdict(UnderactProtocol()).items():
        parser.add_argument("--" + name.replace("_", "-"), type=type(value), default=value)
    args = parser.parse_args(argv)
    protocol = UnderactProtocol(**{name: getattr(args, name) for name in asdict(UnderactProtocol())})
    protocol.validate()
    if args.resolution != 128:
        parser.error("Recovery collection keeps native 128x128 cameras")
    if args.output_dir.exists():
        raise ValueError("Refuse to overwrite a recovery trial")
    args.audit_dir = args.output_dir if args.audit_dir is None else args.audit_dir
    args.output_dir.mkdir(parents=True)
    if args.audit_dir != args.output_dir:
        if args.audit_dir.exists():
            raise ValueError("Refuse to overwrite an audit directory")
        args.audit_dir.mkdir(parents=True)

    manifest = load_bound_json(args.source_manifest, args.source_manifest_sha256)
    episode, canonical = source_episode(manifest, args.demo, args.bddl)
    report = {
        "schema": "tsbpp-recovery-trial-1",
        "collector_variant": "chain_primitive_underact",
        "status": "started",
        "role": "train",
        "task_uid": manifest["task_uid"],
        "parent_episode_uid": episode["episode_uid"],
        "episode_uid": episode["episode_uid"] + "::recovery::" +
                       hashlib.sha256((PROTOCOL + ":" + str(args.seed)).encode()).hexdigest()[:16],
        "recovery_protocol": PROTOCOL,
        "protocol": asdict(protocol),
        "weak_completion_labels_generated": False,
        "native_training_adapter_ready": False,
        "model_methods_shared": ["BPP", "TS-BPP"],
        "command": shlex.join([sys.executable, str(Path(__file__).resolve())] +
                              (sys.argv[1:] if argv is None else argv)),
        "source": {
            "manifest": str(args.source_manifest.resolve()),
            "manifest_sha256": args.source_manifest_sha256,
            "canonical_path": str(canonical),
            "canonical_sha256_recorded": manifest["canonical"]["sha256"],
        },
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    recorder = env = reference_env = None
    try:
        random.seed(args.seed)
        np.random.seed(args.seed)
        with native_import(args.bpp_root.resolve()) as native:
            metadata = native.load_metadata_for_task(
                str(args.bddl.resolve()), bddl_path=str(args.bddl.resolve().parent.parent))
            primitive, terminal_stage, stage_count = choose_first_requirement(metadata["execution_steps"])
            report.update(primitive=primitive, first_requirement_terminal_stage=terminal_stage,
                          first_requirement_native_stage_count=stage_count,
                          native_execution_steps=metadata["execution_steps"])
            with h5py.File(canonical, "r") as source:
                demo = source["data/" + args.demo]
                actions = np.asarray(demo["actions"], dtype=np.float64)
                states = np.asarray(demo["states"], dtype=np.float64)
                xml = demo.attrs["model_file"]
                if isinstance(xml, bytes):
                    xml = xml.decode()
            if actions.ndim != 2 or actions.shape[1] != 7 or len(states) != len(actions):
                raise ValueError("Require native source actions/states with matching T x 7/T rows")
            if not np.isfinite(actions).all() or not np.isfinite(states).all():
                raise ValueError("Source action/state arrays must be finite")

            from libero.libero.utils.utils import postprocess_model_xml
            from libero_alignment_probe import relocate_libero_assets, DEFAULT_LIBERO_ASSET_MARKER
            xml = postprocess_model_xml(xml, {})
            xml, remaps = relocate_libero_assets(
                xml, args.bpp_root / "deps/LIBERO/libero/libero/assets",
                [DEFAULT_LIBERO_ASSET_MARKER])
            report["asset_remaps"] = remaps

            reference_env, _, _ = native.get_environment(
                str(args.bddl), use_camera_obs=False, resolution=args.resolution, suppress_print=True)
            initialize_state(native, reference_env, xml, states[0], args.seed)
            first_state, source_truth = first_satisfied_state(
                native, reference_env, states, terminal_stage)
            event_action = first_state - 1
            report["source_event_audit"] = {
                "first_satisfied_state_index": first_state,
                "planned_event_action_index": event_action,
                "false_state_count_before_event": int((~source_truth[:first_state]).sum()),
                "source_truth_monotone_after_first": bool(source_truth[first_state:].all()),
                "alignment_note": "stored state i is used only to plan a pre-event source window; live predicates decide trial acceptance",
            }
            close_render_environment(reference_env)
            reference_env = None

            env, _, _ = native.get_environment(
                str(args.bddl), use_camera_obs=True, resolution=args.resolution, suppress_print=True)
            initialize_state(native, env, xml, states[0], args.seed)
            env.sim._render_context_offscreen.gl_ctx.make_current()

            def audit(current_env, obs):
                raw = current_env.env if hasattr(current_env, "env") else current_env
                return {
                    "requirement_predicate": np.bool_(stage_satisfied(raw, terminal_stage)),
                    "task_goal": np.bool_(raw._check_success()),
                    "eef_pos": np.asarray(obs["robot0_eef_pos"]).copy(),
                }

            def absolute_action(current_env, action):
                raw = current_env.env if hasattr(current_env, "env") else current_env
                controller = raw.robots[0].controller
                from scipy.spatial.transform import Rotation
                return np.concatenate([
                    controller.goal_pos,
                    Rotation.from_matrix(controller.goal_ori).as_rotvec(),
                    action[-1:],
                ])

            recorder = ContinuousRecorder(
                env, args.output_dir, audit, protocol.max_total_steps,
                absolute_action_fn=absolute_action, audit_output=args.audit_dir)
            recorder.audit_file.attrs["model_file"] = env.sim.model.get_xml()
            recorder.audit_file.attrs["parent_episode_uid"] = episode["episode_uid"]
            report["result"] = collect(
                native, env, recorder, actions,
                terminal_stage=terminal_stage, event_action=event_action, protocol=protocol)
            report["status"] = "completed"
    except Exception as error:
        report["status"] = "error_preserved"
        report["error"] = {
            "type": type(error).__name__,
            "message": str(error),
            "traceback": traceback.format_exc(),
        }
    finally:
        if recorder is not None:
            report["executed_steps"] = recorder.steps
            recorder.event("trial_end", status=report["status"],
                           outcome=report.get("result", {}).get("outcome"))
            recorder.close()
        if reference_env is not None:
            try:
                close_render_environment(reference_env)
            except Exception as error:
                report["reference_close_error"] = str(error)
        if env is not None:
            try:
                close_render_environment(env)
            except Exception as error:
                report["environment_close_error"] = str(error)
        report["outputs"] = {
            str(path): {"bytes": path.stat().st_size, "sha256": sha256(path)}
            for directory in {args.output_dir, args.audit_dir}
            for path in directory.iterdir() if path.is_file()
        }
        with (args.audit_dir / "manifest.json").open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
        print(json.dumps({
            "status": report["status"],
            "primitive": report.get("primitive"),
            "outcome": report.get("result", {}).get("outcome"),
            "manifest": str(args.audit_dir / "manifest.json"),
        }))
    return 0 if report["status"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
