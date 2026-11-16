"""Freeze published train manifests, then audit only their train joint/state arrays.

Reuses the reviewed layout and offset functions. No RGB, validation/test array
reads, simulator imports, labels, source writes or sidecar-allowlist changes.
"""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_root), str(_root / "implementation")]


import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json

import h5py
import numpy as np

import tools.audits.libero_joint_time_audit as core


def now():
    return datetime.now(timezone.utc).isoformat()


def identity(path):
    stat = path.stat()
    return {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def save_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def plan_role_quotas(plan):
    """Per-task train/val quotas from the plan; a zero-count role (e.g. val=0) is omitted."""
    train, val = plan["train_demos_per_task"], plan["validation_demos_per_task"]
    if any(type(n) is not int for n in (train, val)) or train < 1 or val < 0:
        raise ValueError("Plan quotas must be integers with train >= 1 and val >= 0")
    return {role: n for role, n in (("train", train), ("val", val)) if n}


def freeze_train_sources(plan_path, canonical_root):
    started = now()
    plan_raw = plan_path.read_bytes()
    plan = json.loads(plan_raw)
    planned = [item for item in plan["files"] if item["split"] == "train"]
    # Only train manifest paths are touched. Freeze this list before reading
    # manifest contents; a later publication cannot enter the array audit.
    initial = [(item, canonical_root / (item["relative_path"] + ".manifest.json"))
               for item in planned]
    initial = [(item, path) for item, path in initial if path.is_file()]
    snapshot = {"started_utc": started, "initial_path_list_frozen_utc": now(),
                "plan_path": str(plan_path), "plan_sha256": hashlib.sha256(plan_raw).hexdigest(),
                "planned_train_files": len(planned), "published_train_manifests_at_start": len(initial),
                "files": [], "rejected": [], "unpublished_at_start": len(planned) - len(initial)}
    seen = set()
    for item, path in initial:
        try:
            before = identity(path)
            raw = path.read_bytes()
            record = json.loads(raw)
            if path.is_symlink() or identity(path) != before:
                raise ValueError("Manifest changed or is a symlink")
            if (record["status"] != "success" or record["verified"] is not True or record["split"] != "train"
                    or record["task_uid"] != item["task_uid"] or record["task_uid"] in seen
                    or record["source_sha256"] != item["source_sha256"]
                    or record["source"]["observed_sha256"] != item["source_sha256"]
                    or record["source"]["revision"] != item["revision"]):
                raise ValueError("Manifest identity/status differs from approved plan")
            source = canonical_root / item["relative_path"]
            if source.is_symlink() or not source.is_file():
                raise ValueError("Canonical source missing or symlink")
            stat = identity(source)
            if stat["bytes"] != record["canonical"]["bytes"] or stat["bytes"] != record["output_bytes"]:
                raise ValueError("Canonical size differs from published manifest")
            roles = Counter(e["role"] for e in record["episodes"])
            if dict(roles) != plan_role_quotas(plan):
                raise ValueError("Manifest role quotas differ from plan")
            episodes = [e for e in record["episodes"] if e["role"] == "train"]
            if (len({e["episode_uid"] for e in episodes}) != len(episodes)
                    or sorted(e["demo_key"] for e in episodes) != sorted(record["selection"]["partitions"]["train"])
                    or any(e["episode_uid"] != item["task_uid"] + "::" + e["demo_key"] for e in episodes)):
                raise ValueError("Train episode identity/partition mismatch")
            seen.add(item["task_uid"])
            snapshot["files"].append({"task_uid": item["task_uid"], "suite": item["suite"],
                "source_directory": Path(item["path"]).parent.name, "path": str(source),
                "manifest_path": str(path), "manifest_sha256": hashlib.sha256(raw).hexdigest(),
                "canonical_sha256_recorded": record["canonical"]["sha256"],
                "source_revision": item["revision"], "source_sha256": item["source_sha256"],
                "source_stat": stat, "train_episodes": episodes})
        except Exception as exc:
            snapshot["rejected"].append({"manifest": str(path), "error": f"{type(exc).__name__}: {exc}"})
    snapshot["completed_utc"] = now()
    return snapshot


def expected_dt(handle):
    value = handle["data"].attrs.get("env_args")
    if value is None:
        return None
    if isinstance(value, bytes):
        value = value.decode()
    frequency = json.loads(value).get("env_kwargs", {}).get("control_freq")
    if frequency is None or not np.isfinite(frequency) or frequency <= 0:
        return None
    return 1.0 / frequency


def audit_demo(demo, episode, dt_expected):
    missing = [name for name in ("states", "obs/joint_states") if name not in demo]
    if "model_file" not in demo.attrs:
        missing.append("@model_file")
    if missing:
        raise ValueError("Missing required fields: " + ", ".join(missing))
    states = demo["states"]
    joints = demo["obs/joint_states"]
    if (states.ndim != 2 or joints.ndim != 2 or joints.shape[1] != 7
            or states.shape[0] != episode["length"] or joints.shape[0] != episode["length"]
            or states.shape[1] > 4096):
        raise ValueError("Unexpected state/joint dimensions or length")
    xml = demo.attrs["model_file"]
    if isinstance(xml, bytes):
        xml = xml.decode()
    layout = core.verify_state_layout(xml, states.shape[1])
    qpos = np.asarray(states[:, 1:8], dtype=np.float64)
    obs = np.asarray(joints[:], dtype=np.float64)
    clock = np.asarray(states[:, 0], dtype=np.float64)
    indices, motion, errors = core.offset_errors(obs, qpos)
    if not np.isfinite(clock).all():
        raise ValueError("Nonfinite state timestamps")
    dt = np.diff(clock)
    difference = obs[:-1] - qpos[1:]
    pair_rms = np.sqrt(np.mean(difference ** 2, axis=1))
    exact = np.all(difference == 0, axis=1)
    result = {"episode_uid": episode["episode_uid"], "demo_key": episode["demo_key"], "status": "audited",
              "frames": len(obs), "layout": layout, "common_candidate_frames": len(indices),
              "plus_one_all_adjacent_pairs": {"pairs": len(pair_rms), "exact_pairs": int(exact.sum()),
                  "max_abs_rad": float(np.max(np.abs(difference))), "rmse_rad": float(np.sqrt(np.mean(difference ** 2))),
                  "median_frame_rms_rad": float(np.median(pair_rms)),
                  "first_nonexact_source_t": np.flatnonzero(~exact)[:10].tolist()},
              "state_time": {"first": float(clock[0]), "last": float(clock[-1]),
                  "expected_dt_from_metadata": dt_expected,
                  "dt_min_median_max": [float(np.min(dt)), float(np.median(dt)), float(np.max(dt))],
                  "nonpositive_dt_count": int(np.count_nonzero(dt <= 0)),
                  "dt_tolerance_seconds": 1e-8,
                  "off_metadata_dt_count": int(np.count_nonzero(np.abs(dt - dt_expected) > 1e-8)) if dt_expected is not None else None},
              "thresholds": {}, "issues": []}
    if not np.all(exact):
        result["issues"].append("nonexact_plus_one_joint_pairs")
    if result["state_time"]["nonpositive_dt_count"]:
        result["issues"].append("nonpositive_state_dt")
    if dt_expected is None:
        result["issues"].append("missing_control_frequency_metadata")
    elif result["state_time"]["off_metadata_dt_count"]:
        result["issues"].append("state_dt_differs_from_metadata")
    pooled = {}
    for threshold in core.THRESHOLDS:
        selected = errors[motion > threshold]
        result["thresholds"][str(threshold)] = core.summarize(selected)
        pooled[threshold] = selected
        if len(selected) and result["thresholds"][str(threshold)]["best_offset"] != 1:
            result["issues"].append("nonunique_or_nonplusone_best_offset_at_" + str(threshold))
    return result, pooled


def new_group():
    return {"counts": Counter(), "issues": Counter(), "best": {v: Counter() for v in core.THRESHOLDS},
            "pool": {v: [] for v in core.THRESHOLDS}, "dt_min": [], "dt_max": [], "first_time": Counter(),
            "plus_one_squared_error_sum": 0.0, "plus_one_max_abs_rad": 0.0}


def add(group, result, arrays):
    counts = group["counts"]
    counts["audited_train_demos"] += 1
    counts["frames"] += result["frames"]
    counts["common_candidate_frames"] += result["common_candidate_frames"]
    pairs = result["plus_one_all_adjacent_pairs"]
    counts["plus_one_pairs"] += pairs["pairs"]
    counts["plus_one_exact_pairs"] += pairs["exact_pairs"]
    counts["demos_all_plus_one_pairs_exact"] += int(pairs["pairs"] == pairs["exact_pairs"])
    group["plus_one_squared_error_sum"] += pairs["pairs"] * pairs["rmse_rad"] ** 2
    group["plus_one_max_abs_rad"] = max(group["plus_one_max_abs_rad"], pairs["max_abs_rad"])
    group["issues"].update(result["issues"])
    group["dt_min"].append(result["state_time"]["dt_min_median_max"][0])
    group["dt_max"].append(result["state_time"]["dt_min_median_max"][2])
    group["first_time"][format(result["state_time"]["first"], ".8g")] += 1
    for threshold in core.THRESHOLDS:
        group["pool"][threshold].append(arrays[threshold])
        group["best"][threshold][str(result["thresholds"][str(threshold)]["best_offset"])] += 1


def finish(group):
    counts = group["counts"]
    result = {"counts": dict(counts), "issues": dict(group["issues"]), "thresholds": {},
              "first_state_time_counts": dict(group["first_time"]),
              "plus_one_max_abs_rad": group["plus_one_max_abs_rad"],
              "plus_one_all_pairs_rmse_rad": float(np.sqrt(group["plus_one_squared_error_sum"] / counts["plus_one_pairs"])) if counts["plus_one_pairs"] else None,
              "state_dt_min_max": [min(group["dt_min"]), max(group["dt_max"])] if group["dt_min"] else None}
    for threshold in core.THRESHOLDS:
        arrays = group["pool"][threshold]
        summary = core.summarize(np.concatenate(arrays) if arrays else np.empty((0, len(core.OFFSETS))))
        summary["per_demo_best_offset_counts"] = dict(group["best"][threshold])
        result["thresholds"][str(threshold)] = summary
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--canonical-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=False)
    snapshot = freeze_train_sources(args.plan, args.canonical_root)
    snapshot_path = args.out_dir / "snapshot.json"
    save_json(snapshot_path, snapshot)
    print(f"FROZEN {len(snapshot['files'])} train files, {sum(len(f['train_episodes']) for f in snapshot['files'])} train demos; rejected={len(snapshot['rejected'])}", flush=True)
    groups = defaultdict(new_group)
    files, exceptions = [], []
    with (args.out_dir / "demonstrations.jsonl").open("x") as output:
        for index, item in enumerate(snapshot["files"]):
            path, manifest = Path(item["path"]), Path(item["manifest_path"])
            group_name = item["suite"] + "/" + item["source_directory"]
            file_result = {"task_uid": item["task_uid"], "path": str(path), "manifest_sha256": item["manifest_sha256"],
                           "source_stat_before": identity(path), "train_demos_expected": len(item["train_episodes"]),
                           "train_demos_audited": 0, "exceptions": []}
            try:
                if (identity(path) != item["source_stat"]
                        or hashlib.sha256(manifest.read_bytes()).hexdigest() != item["manifest_sha256"]):
                    raise ValueError("Source/manifest changed since fixed snapshot")
                with h5py.File(path, "r") as handle:
                    dt_expected = expected_dt(handle)
                    for episode in item["train_episodes"]:
                        try:
                            result, arrays = audit_demo(handle["data"][episode["demo_key"]], episode, dt_expected)
                            for key in ("all", group_name):
                                add(groups[key], result, arrays)
                            file_result["train_demos_audited"] += 1
                        except Exception as exc:
                            result = {"episode_uid": episode["episode_uid"], "status": "error", "error": f"{type(exc).__name__}: {exc}"}
                            file_result["exceptions"].append(result)
                            exceptions.append(result)
                        output.write(json.dumps(result, allow_nan=False) + "\n")
                file_result["source_stat_after"] = identity(path)
                file_result["source_size_mtime_unchanged"] = identity(path) == item["source_stat"]
                file_result["manifest_sha256_unchanged"] = hashlib.sha256(manifest.read_bytes()).hexdigest() == item["manifest_sha256"]
                if not file_result["source_size_mtime_unchanged"] or not file_result["manifest_sha256_unchanged"]:
                    raise ValueError("Source/manifest changed during array audit")
            except Exception as exc:
                error = {"task_uid": item["task_uid"], "error": f"{type(exc).__name__}: {exc}"}
                file_result["exceptions"].append(error)
                exceptions.append(error)
            files.append(file_result)
            if (index + 1) % 25 == 0:
                output.flush()
                print(f"AUDITED {index+1}/{len(snapshot['files'])} files, {groups['all']['counts']['audited_train_demos']} train demos, exceptions={len(exceptions)}", flush=True)
    result = {"status": "completed_read_only_audit", "snapshot_started_utc": snapshot["started_utc"], "completed_utc": now(),
              "command": sys.argv, "python": sys.executable,
              "versions": {p: importlib.metadata.version(p) for p in ("numpy", "h5py")},
              "tool_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "reused_core_sha256": hashlib.sha256(Path(core.__file__).read_bytes()).hexdigest(),
              "snapshot_sha256": hashlib.sha256(snapshot_path.read_bytes()).hexdigest(),
              "demonstrations_jsonl_sha256": hashlib.sha256((args.out_dir / "demonstrations.jsonl").read_bytes()).hexdigest(),
              "planned_train_files": snapshot["planned_train_files"], "published_at_snapshot": snapshot["published_train_manifests_at_start"],
              "snapshot_rejected": snapshot["rejected"], "exceptions": exceptions, "files": files,
              "groups": {name: finish(group) for name, group in groups.items()},
              "method": {"full_adjacent_pairs": "obs/joint_states[t] vs states[t+1,1:8], t=0..T-2; final obs has no stored next state",
                         "motion_candidates": "Reviewed core offset_errors: offsets -2..2, common t=2..T-3, minimum adjacent joint RMS in candidate window",
                         "motion_thresholds_rad": list(core.THRESHOLDS), "state_dt_tolerance_seconds": 1e-8,
                         "source_validation": "published manifest SHA and unchanged source stat, not fresh full-HDF5 SHA"},
              "rgb_or_depth_arrays_read": False, "validation_or_test_arrays_read": False,
              "semantic_labels_generated": False, "sidecar_allowlist_changed": False,
              "limitations": ["Joint/state index facts do not prove the RGB/action causal contract for every file.",
                              "No simulation replay, semantic completion or failure-recovery labels.",
                              "Fixed snapshot excludes files published after the initial train manifest list was frozen.",
                              "Empty-motion/tied offsets remain unresolved; exact-value equality is not a success label."]}
    save_json(args.out_dir / "summary.json", result)
    print(json.dumps({"files": len(files), "train_demos": groups["all"]["counts"]["audited_train_demos"], "exceptions": len(exceptions)}), flush=True)


if __name__ == "__main__":
    main()
