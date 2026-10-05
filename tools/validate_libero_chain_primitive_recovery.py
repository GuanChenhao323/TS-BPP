#!/usr/bin/env python3
"""CPU-only postflight for Open / TurnOn / Push under-act recovery trials.

The validator recomputes the collection claims from the recorded policy/audit
streams and the immutable successful source actions.  It performs no simulator
replay, no policy inference and no training.  A passed report qualifies the
recording contract for later query-only correction registration; it is not a
task-success benchmark result.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np


PROTOCOL = "chain-primitive-underact-retry-v1"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def bound_file(path, expected=None):
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    observed = sha256(path)
    if expected is not None and observed != expected:
        raise ValueError("SHA256 mismatch: " + str(path))
    return path, observed


def add_check(report, name, passed, **details):
    report["checks"].append({"name": name, "passed": bool(passed), **details})


def load_events(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError("Recovery event stream is empty")
    return rows


def only(events, name):
    rows = [row for row in events if row.get("event") == name]
    if len(rows) != 1:
        raise ValueError(f"Require exactly one {name} event, found {len(rows)}")
    return rows[0]


def validate(manifest_path, manifest_sha, output):
    manifest_path, manifest_sha = bound_file(manifest_path, manifest_sha)
    manifest = json.loads(manifest_path.read_text())
    if (manifest.get("schema") != "tsbpp-recovery-trial-1"
            or manifest.get("collector_variant") != "chain_primitive_underact"
            or manifest.get("recovery_protocol") != PROTOCOL
            or manifest.get("status") != "completed"
            or manifest.get("role") != "train"):
        raise ValueError("Require a completed primitive-underact TRAIN recovery trial")
    if manifest.get("primitive") not in {"open", "turnon", "push"}:
        raise ValueError("Postflight only supports Open/TurnOn/Push collector outputs")

    outputs = manifest.get("outputs", {})
    def find(name):
        matches = [(Path(path), meta) for path, meta in outputs.items() if Path(path).name == name]
        if len(matches) != 1:
            raise ValueError(f"Manifest must bind exactly one {name}")
        path, meta = matches[0]
        path, observed = bound_file(path, meta["sha256"])
        if path.stat().st_size != meta["bytes"]:
            raise ValueError("Recorded output byte-size changed: " + name)
        return path, observed

    trajectory_path, trajectory_sha = find("trajectory.hdf5")
    audit_path, audit_sha = find("audit.hdf5")
    events_path, events_sha = find("events.jsonl")
    events = load_events(events_path)
    result = manifest.get("result", {})
    protocol = manifest["protocol"]

    report = {
        "schema": "tsbpp-recovery-postflight-2",
        "status": "started",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "collector_variant": "chain_primitive_underact",
        "recovery_protocol": PROTOCOL,
        "inputs": {
            "manifest": {"path": str(manifest_path), "sha256": manifest_sha,
                         "bytes": manifest_path.stat().st_size},
            "trajectory": {"path": str(trajectory_path), "sha256": trajectory_sha,
                           "bytes": trajectory_path.stat().st_size},
            "audit": {"path": str(audit_path), "sha256": audit_sha,
                      "bytes": audit_path.stat().st_size},
            "events": {"path": str(events_path), "sha256": events_sha,
                       "bytes": events_path.stat().st_size},
        },
        "checks": [],
        "scope": ("recording/action/provenance/physical-predicate consistency only; "
                  "not policy success, W labels, or recovery generalization"),
    }

    source_path = Path(manifest["source"]["canonical_path"])
    source_manifest = Path(manifest["source"]["manifest"])
    source_path, source_sha = bound_file(source_path, manifest["source"]["canonical_sha256_recorded"])
    source_manifest, source_manifest_sha = bound_file(
        source_manifest, manifest["source"]["manifest_sha256"])
    report["inputs"]["source_canonical"] = {
        "path": str(source_path), "sha256": source_sha, "bytes": source_path.stat().st_size}
    report["inputs"]["source_manifest"] = {
        "path": str(source_manifest), "sha256": source_manifest_sha,
        "bytes": source_manifest.stat().st_size}

    with h5py.File(trajectory_path, "r") as policy, h5py.File(audit_path, "r") as audit,             h5py.File(source_path, "r") as source:
        actions = np.asarray(policy["actions"])
        abs_actions = np.asarray(policy["abs_actions"])
        times = np.asarray(policy["observation_times"])
        action_times = np.asarray(policy["action_times"])
        requirement = np.asarray(audit["requirement_predicate"]).astype(bool)
        goal = np.asarray(audit["task_goal"]).astype(bool)
        source_index = np.asarray(audit["source_action_index"])
        source_scale = np.asarray(audit["source_motion_scale"])
        phase = np.asarray(audit["source_phase_code"])
        hidden_states = np.asarray(audit["states"])
        demo = source["data/" + manifest["parent_episode_uid"].split("::")[-1]]
        source_actions = np.asarray(demo["actions"])

        count = len(actions)
        add_check(report, "stream_lengths",
                  len(abs_actions) == len(action_times) == len(source_index) ==
                  len(source_scale) == len(phase) == count
                  and len(times) == len(requirement) == len(goal) ==
                  len(hidden_states) == count + 1,
                  action_count=count, observation_count=len(times))
        add_check(report, "continuous_20hz_clock",
                  count > 0 and np.all(np.diff(times) > 0)
                  and np.allclose(np.diff(times), .05, atol=1e-9, rtol=0)
                  and np.array_equal(action_times, times[:-1]))
        add_check(report, "finite_policy_stream",
                  np.isfinite(actions).all() and np.isfinite(abs_actions).all()
                  and np.isfinite(times).all() and np.isfinite(hidden_states).all())
        add_check(report, "source_indices_in_range_or_hold",
                  np.all((source_index == -1)
                         | ((source_index >= 0) & (source_index < len(source_actions)))))

        reconstructed_ok = True
        first_bad = None
        for row in range(count):
            idx = int(source_index[row])
            if idx < 0:
                expected = actions[row].copy()
                expected[:6] = 0
                ok = int(phase[row]) == 4 and np.allclose(actions[row, :6], 0, atol=0, rtol=0)
            else:
                expected = source_actions[idx].astype(np.float64, copy=True)
                expected[:6] *= float(source_scale[row])
                ok = np.allclose(actions[row], expected, atol=1e-12, rtol=0)
            if not ok:
                reconstructed_ok = False
                first_bad = row
                break
        add_check(report, "executed_actions_match_logged_source_and_scale",
                  reconstructed_ok, first_bad_action_row=first_bad)

        attempt_start = only(events, "attempt_start")
        attempt_audit = only(events, "attempt_audit")
        retry_start = only(events, "retry_start")
        retry_end = only(events, "retry_end")
        retry_effect = only(events, "retry_effect_observed")
        goal_audit = only(events, "goal_audit")
        trial_end = only(events, "trial_end")
        event_indices = [row["action_index"] for row in events]
        add_check(report, "event_indices_monotone_and_bound",
                  event_indices == sorted(event_indices)
                  and all(isinstance(value, int) and 0 <= value <= count for value in event_indices)
                  and all(row.get("observation_index") == row.get("action_index") for row in events))

        a0, a1 = int(attempt_start["action_index"]), int(attempt_audit["action_index"])
        r0, r1 = int(retry_start["action_index"]), int(retry_end["action_index"])
        reffect = int(retry_effect["action_index"])
        add_check(report, "underact_attempt_is_real_and_unsatisfied",
                  a0 < a1 == r0 and not requirement[a0:a1 + 1].any()
                  and attempt_audit.get("classification") == "underact_requirement_unsatisfied"
                  and np.all(phase[a0:a1] == 1)
                  and np.allclose(source_scale[a0:a1], float(protocol["motion_scale"]),
                                  atol=0, rtol=0))
        add_check(report, "retry_is_real_and_realizes_requirement",
                  r0 < reffect <= r1 and not requirement[r0]
                  and bool(requirement[reffect])
                  and retry_end.get("recovered") is True
                  and np.all(phase[r0:reffect] == 2)
                  and np.allclose(source_scale[r0:reffect], 1, atol=0, rtol=0))

        stable_steps = int(protocol["stable_goal_steps"])
        stable_first = int(goal_audit["action_index"]) - stable_steps + 1
        stable_ok = (stable_first >= 0 and bool(goal[stable_first:goal_audit["action_index"] + 1].all())
                     and goal_audit.get("stable_goal") is True)
        add_check(report, "full_native_goal_stable_after_recovery", stable_ok,
                  stable_window=[stable_first, int(goal_audit["action_index"])])

        add_check(report, "manifest_result_matches_recording",
                  result.get("outcome") == "primitive_underact_then_recovered"
                  and result.get("recovery_attempted") is True
                  and result.get("recovery_attempt_count") == 1
                  and result.get("recovery_trigger") == "underact_requirement_unsatisfied"
                  and result.get("stable_goal_audit") is True
                  and result.get("reset_during_episode") is False
                  and trial_end.get("outcome") == result.get("outcome"))

        report["primitive"] = manifest["primitive"]
        report["first_requirement_terminal_stage"] = manifest["first_requirement_terminal_stage"]
        report["action_count"] = count
        report["attempt_window"] = [a0, a1]
        report["retry_window"] = [r0, r1]
        report["retry_effect_observation_index"] = reffect
        report["source_event_audit"] = manifest["source_event_audit"]

    passed = all(item["passed"] for item in report["checks"])
    report["status"] = ("passed_recording_and_audit_contracts"
                        if passed else "failed_recording_or_audit_contract")
    output = Path(output)
    if output.exists():
        raise ValueError("Refuse to overwrite a postflight audit")
    output.mkdir(parents=True)
    path = output / "report.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="ascii")
    return report, path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial-manifest", type=Path, required=True)
    parser.add_argument("--trial-manifest-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report, path = validate(args.trial_manifest, args.trial_manifest_sha256, args.output)
    print(json.dumps({
        "status": report["status"],
        "primitive": report.get("primitive"),
        "report": str(path),
        "sha256": sha256(path),
    }))
    return 0 if report["status"] == "passed_recording_and_audit_contracts" else 1


if __name__ == "__main__":
    raise SystemExit(main())
