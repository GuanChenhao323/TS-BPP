#!/usr/bin/env python3
"""Register a verified continuous LIBERO recovery as query-only BC data.

The collector records T executed actions and T+1 real observations without a
reset.  This registrar publishes only the correction suffix as an
error-correction episode compatible with BPP's existing sampler semantics.

For a retry starting at raw action k, source row 0 is the *preceding* executed
action k-1 and its post-action observation k.  Under the reviewed R1 post-action
contract row 0 is never an imitation target; query obs[0] predicts source
action[1], which is exactly raw correction action k.  Thus the failed/pre-retry
action is retained only as temporal alignment evidence and every supervised
action is an actually executed correction.

No intervention/attempt ID, simulator predicate, hidden state, or audit label is
added to policy observations.  Hidden audit data is used only to verify that the
continuous trial really recovered and to preserve the source control clock.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

import h5py
import numpy as np

from causal_time_sidecar import post_action_indices, SCHEMA_VERSION


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_bound_json(path, expected):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"SHA256 mismatch: {path}")
    return json.loads(raw)


def _source_paths(validation):
    inputs = validation["inputs"]
    result = {}
    for key in ("manifest", "trajectory", "audit", "events"):
        item = inputs[key]
        path = Path(item["path"]).resolve()
        if not path.is_file() or path.stat().st_size != item["bytes"] or sha256(path) != item["sha256"]:
            raise ValueError(f"Validated recovery source changed: {key}")
        result[key] = path
    return result


def validate_trial(manifest, validation, *, manifest_sha256, validation_sha256):
    if (manifest.get("schema") != "tsbpp-recovery-trial-1"
            or manifest.get("status") != "completed"
            or manifest.get("role") != "train"
            or manifest.get("result", {}).get("reset_during_episode") is not False
            or manifest.get("result", {}).get("recovery_attempted") is not True
            or manifest.get("result", {}).get("stable_goal_audit") is not True
            or manifest.get("result", {}).get("outcome") not in {
                "missed_grasp_then_recovered", "transport_drop_then_recovered",
                "primitive_underact_then_recovered"}):
        raise ValueError("Require one continuously recorded, physically audited recovered TRAIN trial")
    if (validation.get("schema") != "tsbpp-recovery-postflight-2"
            or validation.get("status") != "passed_recording_and_audit_contracts"
            or not validation.get("checks")
            or not all(row.get("passed") is True for row in validation["checks"])):
        raise ValueError("Require independently passed recovery postflight validation")
    if validation["inputs"]["manifest"]["sha256"] != manifest_sha256:
        raise ValueError("Postflight validation does not bind the selected trial manifest")
    paths = _source_paths(validation)
    if sha256(paths["manifest"]) != manifest_sha256 or sha256(Path(validation["inputs"]["manifest"]["path"])) != manifest_sha256:
        raise ValueError("Recovery manifest source identity changed")
    events = [json.loads(line) for line in paths["events"].read_text().splitlines() if line.strip()]
    retries = [row for row in events if row.get("event") == "retry_start" and row.get("attempt") == 1]
    if len(retries) != 1:
        raise ValueError("Require exactly one recorded correction attempt")
    retry = int(retries[0]["action_index"])
    if retry < 1:
        raise ValueError("Recovery correction needs one real predecessor action for post-action alignment")
    return paths, retry


def _quat_to_axis_angle(quaternions):
    from robosuite.utils.transform_utils import quat2axisangle
    return np.stack([quat2axisangle(value) for value in np.asarray(quaternions)], axis=0)


def publish_correction(manifest, validation, paths, retry, output, *, approval_id,
                       source_manifest_sha256, validation_sha256):
    output = Path(output)
    if output.exists():
        raise ValueError("Refuse to overwrite recovery training registration")
    output.mkdir(parents=True)
    canonical = output / "recovery_correction.hdf5"
    source_manifest = load_bound_json(manifest["source"]["manifest"],
                                      manifest["source"]["manifest_sha256"])
    language = source_manifest.get("language")
    task_uid = manifest["task_uid"]
    suffix = hashlib.sha256((manifest["episode_uid"] + ":correction").encode()).hexdigest()[:16]
    demo_key = "recovery_" + suffix
    episode_uid = task_uid + "::" + demo_key

    with h5py.File(paths["trajectory"], "r") as trajectory, h5py.File(paths["audit"], "r") as audit:
        actions = np.asarray(trajectory["actions"])
        absolute = np.asarray(trajectory["abs_actions"])
        observation_times = np.asarray(trajectory["observation_times"])
        action_times = np.asarray(trajectory["action_times"])
        states = np.asarray(audit["states"])
        reward = np.asarray(audit["native_reward"])
        done = np.asarray(audit["native_done"])
        total = len(actions)
        if (len(absolute) != total or len(action_times) != total
                or len(observation_times) != total + 1 or len(states) != total + 1
                or len(reward) != total or len(done) != total
                or not 1 <= retry < total):
            raise ValueError("Continuous recovery source dimensions disagree")
        if (not np.allclose(np.diff(observation_times), .05, atol=1e-9, rtol=0)
                or not np.array_equal(action_times, observation_times[:-1])):
            raise ValueError("Recovery source must preserve its actual 20Hz pre-action clock")
        predecessor = retry - 1
        # Canonical source row j stores action predecessor+j and the resulting
        # post-action observation predecessor+j+1, matching original LIBERO.
        source_actions = actions[predecessor:]
        source_abs = absolute[predecessor:]
        source_states = states[predecessor:-1]
        source_reward = reward[predecessor:]
        source_done = done[predecessor:]
        obs_slice = slice(retry, total + 1)
        length = len(source_actions)
        if not (len(source_states) == len(source_reward) == len(source_done) == length
                and observation_times[obs_slice].shape == (length,)):
            raise ValueError("Correction suffix cannot satisfy the post-action row contract")
        if not np.allclose(source_states[:, 0], action_times[predecessor:], atol=1e-9, rtol=0):
            raise ValueError("Hidden audit control clock differs from executed correction commands")

        with h5py.File(canonical, "x") as target:
            data = target.create_group("data")
            group = data.create_group(demo_key)
            obs = group.create_group("obs")
            mapping = {
                "agentview_rgb": "agentview_image",
                "eye_in_hand_rgb": "robot0_eye_in_hand_image",
                "ee_pos": "robot0_eef_pos",
                "gripper_states": "robot0_gripper_qpos",
                "joint_states": "robot0_joint_pos",
            }
            for destination, source in mapping.items():
                values = np.asarray(trajectory["obs/" + source][obs_slice])
                obs.create_dataset(destination, data=values, compression="gzip")
            quat = np.asarray(trajectory["obs/robot0_eef_quat"][obs_slice])
            ori = _quat_to_axis_angle(quat)
            obs.create_dataset("ee_ori", data=ori, compression="gzip")
            obs.create_dataset("ee_states",
                               data=np.concatenate((np.asarray(obs["ee_pos"]), ori), axis=-1),
                               compression="gzip")
            group.create_dataset("actions", data=source_actions, compression="gzip")
            group.create_dataset("abs_actions", data=source_abs, compression="gzip")
            group.create_dataset("states", data=source_states, compression="gzip")
            group.create_dataset("rewards", data=source_reward, compression="gzip")
            group.create_dataset("dones", data=source_done, compression="gzip")
            group.attrs["num_samples"] = length
            if "model_file" in audit.attrs:
                group.attrs["model_file"] = audit.attrs["model_file"]
            data.attrs["recovery_query_only"] = True
            data.attrs["parent_episode_uid"] = manifest["parent_episode_uid"]
            data.attrs["recovery_trigger"] = manifest["result"]["recovery_trigger"]

    canonical_sha = sha256(canonical)
    stat = canonical.stat()
    published_manifest = {
        "status": "success",
        "verified": True,
        "canonical_published": True,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "task_uid": task_uid,
        "split": "train",
        "language": language,
        "scope": "continuous correction-only query episode; never a behavior prompt",
        "canonical_path": str(canonical.resolve()),
        "canonical": {"path": str(canonical.resolve()), "bytes": stat.st_size,
                      "sha256": canonical_sha,
                      "publish_method": "new owned recovery registration"},
        "source_trial_manifest_sha256": source_manifest_sha256,
        "source_postflight_sha256": validation_sha256,
        "approval_id": approval_id,
        "episodes": [{
            "demo_key": demo_key,
            "episode_uid": episode_uid,
            "role": "train",
            "length": length,
            "is_error_correction": True,
            "parent_episode_uid": manifest["parent_episode_uid"],
            "recovery_trigger": manifest["result"]["recovery_trigger"],
            "first_logical_correction_action_source_index": 1,
        }],
        "selection": {"partitions": {"train": [demo_key], "val": [], "test": []}},
        "imitation_contract": {
            "row0_action": "real predecessor action retained only for post-action alignment; R1 never supervises it",
            "logical_actions": "source indices 1..T-1 are actually executed correction actions after retry_start",
            "failed_attempt_actions_as_bc_targets": False,
            "intervention_metadata_is_model_input": False,
            "simulator_audit_is_model_input": False,
        },
    }
    manifest_path = output / "manifest.json"
    manifest_path.write_text(json.dumps(published_manifest, indent=2, allow_nan=False) + "\n")
    manifest_sha = sha256(manifest_path)

    # Publish a one-episode pure-time bundle. It can later be merged with the
    # frozen normal-data causal contract without re-deriving any indices.
    causal = output / "causal"
    causal.mkdir()
    arrays_name = "episode_" + hashlib.sha256(episode_uid.encode()).hexdigest()[:20] + ".npz"
    arrays_path = causal / arrays_name
    with arrays_path.open("xb") as stream:
        np.savez_compressed(stream, **post_action_indices(length))
    entry = {
        "schema_version": SCHEMA_VERSION,
        "time_convention": "obs_after_action",
        "source_uid": episode_uid,
        "task_uid": task_uid,
        "split": "train",
        "role": "train",
        "canonical_source_split": "train",
        "raw_length": length,
        "source_path": str(canonical.resolve()),
        "source_stat": {"size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns},
        "source_hash": manifest_sha,
        "source_hash_kind": "published_manifest_sha256",
        "manifest_path": str(manifest_path.resolve()),
        "canonical_sha256_recorded": canonical_sha,
        "evidence_type": "rgb_action_replay_suite_v1",
        "evidence_suite_sha256": validation_sha256,
        "is_error_correction": True,
        "parent_episode_uid": manifest["parent_episode_uid"],
        "arrays_path": arrays_name,
        "arrays_sha256": sha256(arrays_path),
        "query_count": length - 1,
        "terminal_obs_source_index": length - 1,
        "terminal_action_source_index": None,
        "terminal_success": None,
        "effect_labels_generated": False,
        "imitation_quality_verified": False,
    }
    episodes_path = causal / "episodes.jsonl"
    episodes_path.write_text(json.dumps(entry, allow_nan=False) + "\n")
    sidecar = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "evidence_type": "rgb_action_replay_suite_v1",
        "evidence_suite_sha256": validation_sha256,
        "episode_count": 1,
        "query_count": length - 1,
        "role_counts": {"train": 1, "val": 0},
        "episodes_jsonl": episodes_path.name,
        "episodes_jsonl_sha256": sha256(episodes_path),
        "definitions": {
            "query": "standard R1 post-action indices; row0 predecessor is never an imitation target",
            "recovery": "all logical action targets are real executed correction actions after retry_start",
        },
    }
    sidecar_path = causal / "manifest.json"
    sidecar_path.write_text(json.dumps(sidecar, indent=2, allow_nan=False) + "\n")
    receipt = {
        "schema": "tsbpp-recovery-training-registration-1",
        "status": "registered_query_only_correction",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "approval_id": approval_id,
        "task_uid": task_uid,
        "parent_episode_uid": manifest["parent_episode_uid"],
        "episode_uid": episode_uid,
        "retry_start_raw_action_index": retry,
        "predecessor_alignment_action_index": retry - 1,
        "logical_correction_action_count": length - 1,
        "recovery_manifest": str(manifest_path),
        "recovery_manifest_sha256": manifest_sha,
        "causal_manifest": str(sidecar_path),
        "causal_manifest_sha256": sha256(sidecar_path),
        "canonical_hdf5": str(canonical),
        "canonical_sha256": canonical_sha,
        "privileged_fields_in_model_input": False,
        "failed_attempt_actions_in_bc_target": False,
    }
    (output / "registration.json").write_text(
        json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial-manifest", type=Path, required=True)
    parser.add_argument("--trial-manifest-sha256", required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--validation-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--approval-id", required=True)
    args = parser.parse_args()
    if not args.approval_id.strip():
        raise ValueError("Require explicit recovery-training approval/protocol ID")
    manifest = load_bound_json(args.trial_manifest, args.trial_manifest_sha256)
    validation = load_bound_json(args.validation, args.validation_sha256)
    paths, retry = validate_trial(manifest, validation,
                                  manifest_sha256=args.trial_manifest_sha256,
                                  validation_sha256=args.validation_sha256)
    receipt = publish_correction(
        manifest, validation, paths, retry, args.output,
        approval_id=args.approval_id,
        source_manifest_sha256=args.trial_manifest_sha256,
        validation_sha256=args.validation_sha256)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
