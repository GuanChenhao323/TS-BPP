#!/usr/bin/env python3
"""CPU-only, read-only postflight audit of one completed recovery collection.

No simulator, policy, W labels, BC qualification, replay, or data registration.
JSON and bounded review PNGs are written only to a new exclusive directory.
"""
from __future__ import annotations

import sys
from pathlib import Path


import argparse
from datetime import datetime, timezone
import hashlib
import json
import traceback

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

OBS_KEYS = ("agentview_image", "robot0_eye_in_hand_image", "robot0_eef_pos",
            "robot0_eef_quat", "robot0_joint_pos", "robot0_gripper_qpos")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check(report, name, passed, **details):
    report["checks"].append({"name": name, "passed": bool(passed), **details})


def compare_prefix(current, previous, keys, action_count=250):
    """Byte comparison, not tolerant numerical equality; RGB read one frame at a time."""
    result = {}
    for key, is_observation in keys.items():
        requested = action_count + int(is_observation)
        if key not in current or key not in previous:
            result[key] = {"status": "missing_dataset", "requested_rows": requested}
            continue
        new, old = current[key], previous[key]
        if new.dtype != old.dtype or new.shape[1:] != old.shape[1:]:
            result[key] = {"status": "dtype_or_shape_differs", "requested_rows": requested}
            continue
        available = min(len(new), len(old), requested)
        digests = [hashlib.sha256(), hashlib.sha256()]
        first_difference = None
        for index in range(available):
            left, right = np.asarray(new[index]).tobytes(), np.asarray(old[index]).tobytes()
            digests[0].update(left)
            digests[1].update(right)
            if left != right and first_difference is None:
                first_difference = index
        result[key] = {"status": "compared", "requested_rows": requested, "compared_rows": available,
                       "full_requested_prefix_available": available == requested,
                       "compared_bytes_equal": first_difference is None,
                       "first_different_row": first_difference,
                       "current_prefix_sha256": digests[0].hexdigest(),
                       "previous_prefix_sha256": digests[1].hexdigest()}
    return result


def native_calls(events, count, report):
    calls, pending = [], None
    positions = [event.get("action_index", -1) for event in events]
    check(report, "event_indices_monotone_in_bounds", all(isinstance(i, int) and 0 <= i <= count for i in positions)
          and positions == sorted(positions)
          and all(event.get("observation_index") == event.get("action_index") for event in events))
    errors = []
    for event in events:
        if event["event"] == "native_call_start":
            if pending is not None:
                errors.append("nested_or_unclosed_direct_call")
            pending = event
            if event.get("start_action_index") != event["action_index"]:
                errors.append("start_index_mismatch")
            if not isinstance(event.get("arguments"), list) or not isinstance(event.get("keyword_arguments"), dict):
                errors.append("missing_arguments")
            elif event.get("method") == "move_to_pose":
                pose = event["arguments"][0] if event["arguments"] else event["keyword_arguments"].get("pose")
                array = np.asarray(pose, dtype=float)
                if array.shape != (7,) or not np.isfinite(array).all():
                    errors.append("invalid_logged_pose")
        elif event["event"] in ("native_call_end", "native_call_error"):
            if pending is None:
                errors.append("end_without_start")
                continue
            for key in ("phase", "method", "start_action_index", "arguments", "keyword_arguments"):
                if event.get(key) != pending.get(key):
                    errors.append("call_field_changed:" + key)
            if event.get("end_action_index") != event["action_index"] or event["action_index"] < pending["action_index"]:
                errors.append("end_index_mismatch")
            if event["event"] == "native_call_end" and not isinstance(event.get("returned"), bool):
                errors.append("native_return_not_boolean")
            calls.append(event)
            pending = None
    if pending is not None:
        errors.append("unclosed_direct_call")
    check(report, "native_call_logs_consistent", not errors, errors=errors)
    return calls


def physical_audit(policy, audit, events, calls, manifest, plan, report):
    count = len(policy["actions"])
    actions = policy["actions"][:]
    xyz = policy["obs/robot0_eef_pos"][:]
    obj = audit["object_pose"][:, :3]
    grip = audit["grasp_contact"][:].astype(bool)
    left, right = audit["left_finger_contact"][:].astype(bool), audit["right_finger_contact"][:].astype(bool)
    goal, place = audit["task_goal"][:].astype(bool), audit["place_predicate"][:].astype(bool)
    protocol = plan["protocol"]
    stable_steps = protocol["stable_steps"]
    phases = []
    stable_grasp_indices = set()
    for event in events:
        if event["event"] != "attempt_audit":
            continue
        attempt, end = event["attempt"], event["action_index"]
        starts = ([e["action_index"] for e in events if e["event"] == "attempt_start" and e["attempt"] == attempt]
                  if attempt == 0 else [e["end_action_index"] for e in calls if e["phase"] == "retry_grasp"])
        if len(starts) != 1 or end - stable_steps + 1 <= starts[0]:
            check(report, "grasp_audit_window_supported", False, attempt=attempt)
            continue
        start = starts[0]
        window = slice(end - stable_steps + 1, end + 1)
        ee_lift = float((xyz[window, 2] - xyz[start, 2]).min())
        object_lift = float((obj[window, 2] - obj[start, 2]).min())
        drift = float(np.linalg.norm((obj[window] - xyz[window]) - (obj[start] - xyz[start]), axis=1).max())
        stable = bool(grip[window].all() and ee_lift >= protocol["min_eef_lift_m"]
                      and object_lift >= protocol["min_grasp_object_lift_m"] and drift <= protocol["max_relative_drift_m"])
        if stable:
            stable_grasp_indices.add(end)
        check(report, "stable_grasp_claim_matches_observations", (event["classification"] == "stable_grasp_audit") == stable,
              attempt=attempt)
        phases.append({"kind": "grasp", "attempt": attempt, "reference_observation": start, "end_observation": end,
                       "stable_grasp_recomputed": stable, "bilateral_contact_all": bool((left[window] & right[window]).all()),
                       "min_eef_lift_m": ee_lift, "min_object_lift_m": object_lift, "max_relative_drift_m": drift})
    retries = [e for e in events if e["event"] == "retry_start"]
    check(report, "at_most_one_retry", len(retries) <= 1 and all(e.get("attempt") == 1 for e in retries))
    for event in events:
        if event["event"] != "transport_drop_audit":
            continue
        evidence, end = event["evidence"], event["action_index"]
        reference = evidence["reference_observation_index"]
        first = max(reference + 1, end - plan["transport_drop_window_steps"] + 1)
        window = slice(first, end + 1)
        separation = np.linalg.norm((obj[window] - xyz[window]) - (obj[reference] - xyz[reference]), axis=1)
        failed_native = [c for c in calls if c["phase"] == "place" and c["start_action_index"] == reference
                         and c["end_action_index"] == end and c.get("returned") is False]
        supported = (reference in stable_grasp_indices and len(failed_native) == 1 and len(separation) == 10
                     and not (left[window] | right[window] | grip[window] | goal[window] | place[window]).any()
                     and bool((separation > protocol["transport_drop_separation_m"]).all()))
        check(report, "drop_claim_matches_full_evidence", (event["classification"] == "transport_drop_audit") == supported)
        check(report, "drop_window_indices_exact", evidence["window_first_observation_index"] == (first if first <= end else None)
              and evidence["window_last_observation_index"] == (end if first <= end else None))
        if supported:
            check(report, "supported_drop_enters_one_immediate_retry", len(retries) == 1
                  and retries[0]["action_index"] == end and retries[0].get("trigger") == "transport_drop_audit")
        phases.append({"kind": "transport_drop", "reference_observation": reference, "window_first": first,
                       "window_last": end, "eligible_recomputed": bool(supported),
                       "min_relative_separation_m": float(separation.min()) if len(separation) else None,
                       "left_contact_frames": int(left[window].sum()), "right_contact_frames": int(right[window].sum()),
                       "grasp_contact_frames": int(grip[window].sum()), "task_goal_frames": int(goal[window].sum()),
                       "place_predicate_frames": int(place[window].sum())})
    for event in events:
        if event["event"] != "place_audit":
            continue
        start, end = event["native_place_start_action_index"], event["native_place_end_action_index"]
        matching = [c for c in calls if c["phase"] == "place" and c["start_action_index"] == start and c["end_action_index"] == end]
        check(report, "place_audit_matches_native_return", len(matching) == 1
              and matching[0].get("returned") == event["controller_reported_success"])
        stable_goal = False
        if not event["controller_reported_success"]:
            check(report, "failed_place_has_no_extra_release", event["action_index"] == end
                  and event["goal_window_steps"] == 0 and event["goal_window_object_motion_m"] is None)
        else:
            stop = event["action_index"]
            window = slice(end + 1, stop + 1)
            check(report, "successful_native_place_has_original_open_audit", stop - end == stable_steps
                  and np.array_equal(actions[end:stop], np.tile([0., 0., 0., 0., 0., 0., -1.], (stable_steps, 1))))
            if stop > end:
                motion = float(np.linalg.norm(obj[window] - obj[end + 1], axis=1).max())
                stable_goal = bool(goal[window].all() and place[window].all() and not grip[window].any()
                                   and motion <= protocol["max_goal_motion_m"] and stop - end == stable_steps)
        check(report, "stable_goal_claim_matches_physical_audit", event["stable_goal_audit"] == stable_goal)
        phases.append({"kind": "place", "native_start": start, "native_end": end,
                       "native_return": event["controller_reported_success"], "audit_end": event["action_index"],
                       "stable_goal_recomputed": stable_goal, "goal_at_native_return": bool(goal[end]),
                       "left_at_native_return": bool(left[end]), "right_at_native_return": bool(right[end])})
    for event in retries:
        start = event["action_index"]
        stop = min(start + protocol["open_steps"], count)
        check(report, "retry_open_commands_match_recorded_execution", np.array_equal(
            actions[start:stop], np.tile([0., 0., 0., 0., 0., 0., -1.], (stop - start, 1))))
    result = manifest.get("result", {})
    if result:
        check(report, "manifest_retry_count_matches_events", result["recovery_attempt_count"] == len(retries)
              and result["recovery_attempted"] == bool(retries))
        place_phases = [p for p in phases if p["kind"] == "place"]
        expected_goal = place_phases[-1]["stable_goal_recomputed"] if place_phases else False
        check(report, "manifest_goal_claim_matches_last_audit", result["stable_goal_audit"] == expected_goal)
    report["physical_phases"] = phases
    report["contact_goal_transitions"] = [
        {"observation_index": i, "left": bool(left[i]), "right": bool(right[i]), "grasp": bool(grip[i]),
         "task_goal": bool(goal[i]), "place_predicate": bool(place[i])}
        for i in range(1, count + 1) if any(values[i] != values[i - 1] for values in (left, right, grip, goal, place))]
    report["terminal_audit"] = {"observation_index": count, "task_goal": bool(goal[-1]), "place_predicate": bool(place[-1]),
                                "left": bool(left[-1]), "right": bool(right[-1]),
                                "native_reward_sum": float(audit["native_reward"][:].sum()),
                                "native_done_count": int(audit["native_done"][:].sum())}


def review_sheets(policy, audit, events, out, report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    count = len(policy["actions"])
    priorities = [0, count]
    priorities += [e["action_index"] for e in events if e["event"] in
                   ("attempt_audit", "transport_drop_audit", "retry_start", "place_audit", "place_start")]
    priorities += [entry["observation_index"] for entry in report.get("contact_goal_transitions", [])]
    priorities += np.linspace(0, count, 16, dtype=int).tolist()
    selected = sorted(dict.fromkeys(priorities)) if len(set(priorities)) <= 16 else sorted(list(dict.fromkeys(priorities))[:16])
    times = policy["observation_times"][:]
    report["review_frames"] = []
    for key in OBS_KEYS[:2]:
        fig, axes = plt.subplots(4, 4, figsize=(12, 12))
        for axis in axes.flat:
            axis.axis("off")
        for axis, index in zip(axes.flat, selected):
            raw = policy["obs/" + key][index]
            axis.imshow(raw[::-1], interpolation="nearest")
            axis.set_title(f'obs {index} | t={times[index]:.3f}s\nL/R={int(audit["left_finger_contact"][index])}/{int(audit["right_finger_contact"][index])} goal={int(audit["task_goal"][index])}', fontsize=8)
            report["review_frames"].append({"camera": key, "observation_index": index,
                                            "sim_time": float(times[index]), "raw_frame_sha256": hashlib.sha256(raw.tobytes()).hexdigest()})
        fig.suptitle(key + " | expert/audit review only; no W/BC qualification")
        fig.tight_layout()
        fig.savefig(out / (key + "_review.png"), dpi=110)
        plt.close(fig)
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    axes[0].plot(times, policy["obs/robot0_eef_pos"][:, 2], label="EEF z")
    axes[0].plot(times, audit["object_pose"][:, 2], label="object z")
    for key in ("left_finger_contact", "right_finger_contact", "grasp_contact"):
        axes[1].step(times, audit[key][:], where="post", label=key)
    for key in ("task_goal", "place_predicate"):
        axes[2].step(times, audit[key][:], where="post", label=key)
    for axis in axes:
        axis.legend()
        for event in events:
            if event["event"] in ("transport_drop_audit", "retry_start", "place_start"):
                axis.axvline(times[event["action_index"]], color="gray", alpha=.4)
    axes[-1].set_xlabel("Actual simulator clock (seconds)")
    fig.tight_layout()
    fig.savefig(out / "contact_goal_curves.png", dpi=110)
    plt.close(fig)
    report["display_transform"] = "Review only: vertical flip of native OpenGL RGB and nearest rendering. HDF5 untouched."


def validate(plan, manifest, policy, audit, events, report):
    check(report, "train_source_and_protocol_match_plan", manifest.get("role") == "train"
          and manifest.get("parent_episode_uid") == plan["selected_episode"]["episode_uid"]
          and manifest.get("protocol") == plan["protocol"]
          and manifest.get("recovery_protocol") == plan["recovery_protocol"])
    collector_path = Path(plan['collector_path'])
    if not collector_path.is_absolute():
        raise ValueError('Require the explicitly executed absolute collector source path')
    check(report, "collector_source_matches_plan", manifest.get("source_hashes", {}).get(
        str(collector_path)) == plan["collector_sha256"] == sha256(collector_path))
    count = len(policy["actions"])
    report["actions"], report["observations"] = count, count + 1
    check(report, "action_shapes_and_budget", policy["actions"].shape == (count, 7)
          and policy["abs_actions"].shape == (count, 7) and count <= plan["protocol"]["max_steps"])
    check(report, "actual_T_plus_one_observations", set(policy["obs"]) == set(OBS_KEYS)
          and all(len(dataset) == count + 1 for dataset in policy["obs"].values())
          and len(audit["states"]) == count + 1 and len(policy["observation_times"]) == count + 1)
    check(report, "recorded_terminal_index", int(policy.attrs["terminal_observation_index"]) == count
          and int(policy.attrs["action_count"]) == count and manifest.get("executed_steps") == count)
    times = policy["observation_times"][:]
    difference = np.diff(times)
    check(report, "strict_continuous_20hz_clock", np.isfinite(times).all() and (difference > 0).all()
          and np.allclose(difference, .05, rtol=0, atol=1e-8) and manifest.get("control_frequency_hz") == 20,
          dt_min=float(difference.min()) if len(difference) else None, dt_max=float(difference.max()) if len(difference) else None)
    check(report, "sim_clock_and_preaction_clock_match", np.array_equal(audit["states"][:, 0], times)
          and np.array_equal(policy["action_times"][:], times[:-1]))
    expected = np.concatenate([audit["controller_goal_pos"][:], Rotation.from_matrix(
        audit["controller_goal_ori"][:]).as_rotvec(), policy["actions"][:, -1:]], axis=1)
    check(report, "absolute_commands_match_executed_native_goals", np.array_equal(expected, policy["abs_actions"][:]))
    check(report, "finite_actions_and_execution_mask", np.isfinite(policy["actions"][:]).all()
          and np.isfinite(policy["abs_actions"][:]).all() and len(policy["action_valid"]) == count
          and bool(policy["action_valid"][:].all()))
    report["execution_mask_meaning"] = "action_valid only marks actual execution, including bad/failed actions; NOT BC validity."
    calls = native_calls(events, count, report)
    report["native_calls"] = calls
    if all(item["passed"] for item in report["checks"]):
        physical_audit(policy, audit, events, calls, manifest, plan, report)
    report["no_reset_or_splice_evidence"] = {
        "clock_and_preaction_checks_recorded": True,
        "collector_guards": "Pinned collector forbids reset/restore and rejects unrecorded state changes before each real step.",
        "limitation": "Offline stream checks plus pinned implementation are evidence, not an independent physics re-simulation."}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--previous-trajectory", type=Path)
    parser.add_argument("--previous-audit", type=Path)
    parser.add_argument("--previous-manifest", type=Path)
    parser.add_argument("--no-sheets", action="store_true", help="Skip PNGs for CPU fixture tests")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=False)
    report = {"schema": "tsbpp-recovery-postflight-2", "checks": [], "created_utc": datetime.now(timezone.utc).isoformat(),
              "weak_labels_generated": False, "bc_action_validity_assigned": False, "physical_success_is_not_contract_success": True,
              "command_argv": sys.argv if argv is None else argv, "validator_sha256": sha256(__file__)}
    try:
        if sha256(args.plan) != args.plan_sha256:
            raise ValueError("Fixed plan SHA mismatch")
        plan = json.loads(args.plan.read_text())
        trial = Path(plan["audit_root"]) / plan["trial_name"]
        paths = {"manifest": trial / "manifest.json", "events": trial / "events.jsonl", "audit": trial / "audit.hdf5",
                 "trajectory": Path(plan["data_root"]) / plan["trial_name"] / "trajectory.hdf5"}
        report["inputs"] = {key: {"path": str(path), "sha256": sha256(path), "bytes": path.stat().st_size,
                                  "mtime_ns": path.stat().st_mtime_ns} for key, path in paths.items()}
        manifest = json.loads(paths["manifest"].read_text())
        report["collector_status"], report["collector_result"] = manifest["status"], manifest.get("result")
        for key in ("events", "audit", "trajectory"):
            recorded = manifest.get("outputs", {}).get(str(paths[key]), {})
            check(report, key + "_matches_collector_digest", recorded.get("sha256") == report["inputs"][key]["sha256"])
        events = [json.loads(line) for line in paths["events"].read_text().splitlines()]
        with h5py.File(paths["trajectory"], "r") as policy, h5py.File(paths["audit"], "r") as audit:
            validate(plan, manifest, policy, audit, events, report)
            previous = {}
            previous_manifest = json.loads(args.previous_manifest.read_text()) if args.previous_manifest and args.previous_manifest.is_file() else None
            for label, path, current in (("trajectory", args.previous_trajectory, policy), ("audit", args.previous_audit, audit)):
                if not path or not path.is_file():
                    previous[label] = {"status": "unavailable"}
                    continue
                actual = sha256(path)
                recorded = previous_manifest.get("outputs", {}).get(str(path), {}).get("sha256") if previous_manifest else None
                if recorded != actual:
                    previous[label] = {"status": "previous_digest_unverified", "observed_sha256": actual}
                    continue
                keys = ({"actions": False, "abs_actions": False, "action_times": False, "action_valid": False,
                         "observation_times": True, **{"obs/" + key: True for key in OBS_KEYS}}
                        if label == "trajectory" else {key: key not in ("controller_goal_pos", "controller_goal_ori", "native_reward", "native_done") for key in current})
                with h5py.File(path, "r") as old:
                    previous[label] = {"status": "verified_source_compared", "sha256": actual,
                                       "datasets": compare_prefix(current, old, keys)}
            report["previous_trial003_prefix"] = previous
            if not args.no_sheets:
                review_sheets(policy, audit, events, args.out, report)
        check(report, "sources_unchanged_during_validation", all(path.stat().st_size == report["inputs"][key]["bytes"]
              and path.stat().st_mtime_ns == report["inputs"][key]["mtime_ns"] for key, path in paths.items()))
        report["status"] = "passed_recording_and_audit_contracts" if all(item["passed"] for item in report["checks"]) else "failed_contracts_preserved"
    except Exception as exc:
        report["status"] = "validation_error_preserved"
        report["error"] = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
    report["outputs"] = {path.name: {"bytes": path.stat().st_size, "sha256": sha256(path)} for path in args.out.iterdir() if path.is_file()}
    with (args.out / "validation.json").open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps({"status": report["status"], "report": str(args.out / "validation.json")}))
    return 0 if report["status"] == "passed_recording_and_audit_contracts" else 1


if __name__ == "__main__":
    raise SystemExit(main())
