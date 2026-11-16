"""Six bounded RGB contact sheets for three fixed TRAIN stove demonstrations.

CPU-only review material, no learned features, semantic labels, or raw RGB copy.
Whole observed arrays are hash-checked while streaming. states[:,0] is used only
for the audited post-action clock; no other simulation-state column is read.
"""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_root), str(_root / "implementation")]


import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
import resource
import time
import traceback

import h5py
import numpy as np

from tools.data.extract_weak_window_features import (
    CAMERAS, PROPRIO, checked_json, load_fixed_train_sources, sha256_file, source_stat,
)


TASK_UID = "austinpatel/libero_gen_goal_chain_hdf5::demonstration_data/libero_goal_chain_firststep_view/turn_on_the_stove_demo.hdf5"
DEMOS = {"demo_33": 79, "demo_14": 89, "demo_35": 86}


def selected_review_frames(ee_pos, gripper):
    """Eight uniform frames plus up to two pre/post change pairs per channel.

    Largest measured adjacent-coordinate changes are proposal locations only.
    They are not interpreted as grasp, completion, or visibility observations.
    """
    length = len(ee_pos)
    if length < 2 or ee_pos.ndim != 2 or gripper.ndim != 2 or len(gripper) != length:
        raise ValueError("Expected aligned [T,D] observed position and gripper arrays")
    if not np.isfinite(ee_pos).all() or not np.isfinite(gripper).all():
        raise ValueError("Nonfinite observed position/gripper values cannot select review frames")
    reasons = {}
    for index in np.unique(np.rint(np.linspace(0, length - 1, min(8, length))).astype(int)):
        reasons.setdefault(int(index), []).append("uniform_full_episode")
    changes, peaks = {}, {}
    for name, values in (("gripper", gripper), ("ee_pos", ee_pos)):
        delta = np.linalg.norm(np.diff(values.astype(np.float64), axis=0), axis=1)
        chosen = []
        for offset in sorted(range(len(delta)), key=lambda k: (-float(delta[k]), k)):
            index = offset + 1
            if delta[offset] <= 0 or any(abs(index - previous) < 2 for previous in chosen):
                continue
            chosen.append(index)
            for frame in (index - 1, index):
                reasons.setdefault(frame, []).append(f"{name}_change_at_{index}")
            if len(chosen) == 2:
                break
        changes[name] = delta
        peaks[name] = [{"post_obs_index": i, "pre_obs_index": i - 1,
                        "adjacent_coordinate_l2": float(delta[i - 1])} for i in chosen]
    indices = sorted(reasons)
    if len(indices) > 16 or indices[0] != 0 or indices[-1] != length - 1:
        raise RuntimeError("Review frame budget/endpoints violated")
    return indices, reasons, peaks


def hard_dataset(file, name):
    current = file
    for part in name.strip("/").split("/"):
        if not isinstance(current.get(part, getlink=True), h5py.HardLink):
            raise ValueError("External/symbolic HDF5 redirection is not permitted")
        current = current[part]
    if not isinstance(current, h5py.Dataset) or current.is_virtual or current.external:
        raise ValueError("Require an ordinary internal HDF5 dataset")
    return current


def read_verified(file, row, field, selected=None):
    name = "/data/" + row["episode"]["demo_key"] + "/obs/" + field
    dataset, expected = hard_dataset(file, name), row["arrays"]["obs/" + field]
    length = row["episode"]["length"]
    if (list(dataset.shape) != expected["shape"] or str(dataset.dtype) != expected["dtype"]
            or dataset.shape[0] != length or expected.get("bitwise_verified") is not True
            or expected["source_sha256"] != expected["canonical_sha256"]):
        raise ValueError("Observed dataset differs from published verified manifest")
    camera = field in CAMERAS
    if camera and (dataset.dtype != np.uint8 or dataset.ndim != 4 or dataset.shape[-1] != 3):
        raise ValueError("Expected raw uint8 THWC RGB")
    digest, parts = hashlib.sha256(), []
    for start in range(0, length, 16):
        stop = min(start + 16, length)
        raw = dataset[start:stop]
        digest.update(np.ascontiguousarray(raw).view(np.uint8))
        if selected is None:
            parts.append(raw)
        else:
            local = [i - start for i in selected if start <= i < stop]
            if local:
                parts.append(raw[local])
    actual_sha = digest.hexdigest()
    if actual_sha != expected["canonical_sha256"]:
        raise ValueError("Observed array SHA256 mismatch: " + name)
    return np.concatenate(parts), {"dataset": name, "shape": list(dataset.shape), "dtype": str(dataset.dtype),
                                    "read_scope": "all rows, streamed; only selected RGB frames retained in RAM" if camera else "all rows",
                                    "sha256": actual_sha, "matches_published_array_sha256": True}


def draw_sheet(path, frames, indices, times, demo, camera, plt):
    figure, axes = plt.subplots(4, 4, figsize=(10.4, 11.3), dpi=120)
    for axis in axes.flat:
        axis.axis("off")
    for axis, frame, index in zip(axes.flat, frames, indices):
        axis.imshow(np.moveaxis(frame, 0, -1), interpolation="nearest")
        axis.set_title(f"raw obs {index} | derived t={times[index]:.3f}s", fontsize=8)
    timing = "source-stratum timing; NOT per-UID RGB replay" if demo == "demo_35" else "per-UID RGB timing audit exists; semantics unreviewed"
    figure.suptitle(f"TRAIN turn_on_the_stove | {demo} | {camera}\nReview only: no visibility or completion labels", fontsize=12)
    figure.text(.5, .015, f"{timing}\nNative vertical flip + bilinear224. Derived macro control time, not sensor timestamp.",
                ha="center", fontsize=8)
    figure.subplots_adjust(left=.015, right=.985, bottom=.06, top=.89, wspace=.08, hspace=.23)
    with path.open("xb") as stream:
        figure.savefig(stream, format="png", dpi=120)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canonical", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--expected-manifest-sha256", required=True)
    parser.add_argument("--time-sidecar", type=Path, required=True)
    parser.add_argument("--expected-time-sidecar-sha256", required=True)
    parser.add_argument("--bpp-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Explicit CUDA_VISIBLE_DEVICES='' required for this CPU-only operation")
    if not (Path(os.environ.get("LIBERO_CONFIG_PATH", "")) / "config.yaml").is_file():
        raise RuntimeError("An existing private LIBERO config is required; no global config creation")
    if args.out_dir.exists():
        raise FileExistsError("Review directory must be new")
    source_manifest = checked_json(args.manifest, args.expected_manifest_sha256)
    if source_manifest["task_uid"] != TASK_UID or Path(source_manifest["canonical_path"]) != args.canonical:
        raise ValueError("This tool is pinned to the stove canonical task")
    actual = {entry["demo_key"]: entry for entry in source_manifest["episodes"]}
    episodes = []
    for key, length in DEMOS.items():
        entry = actual[key]
        if entry["role"] != "train" or entry["length"] != length or entry["episode_uid"] != TASK_UID + "::" + key:
            raise ValueError("Pinned TRAIN UID/length differs from canonical publication")
        episodes.append({field: entry[field] for field in ("demo_key", "episode_uid", "role", "length")})
    plan = {"selection_rule": "Fixed prior report: first three SHA256(episode UID)-ordered retained stove TRAIN demos; no outcome selection",
            "tasks": [{"task_uid": TASK_UID, "split": "train", "canonical_path": str(args.canonical),
                       "canonical_sha256_recorded": source_manifest["canonical"]["sha256"],
                       "manifest_path": str(args.manifest), "manifest_sha256": args.expected_manifest_sha256,
                       "episodes": episodes}]}
    args.out_dir.mkdir(parents=True, exist_ok=False)
    plan_path, report_path = args.out_dir / "selection.json", args.out_dir / "report.json"
    with plan_path.open("x") as stream:
        json.dump(plan, stream, indent=2)
        stream.write("\n")
    started = time.perf_counter()
    report = {"schema": "tsbpp-weak-stove-review-material-1", "status": "starting",
              "started_utc": datetime.now(timezone.utc).isoformat(), "command": sys.argv, "python": sys.executable,
              "tool_sha256": sha256_file(__file__), "plan_sha256": sha256_file(plan_path),
              "time_sidecar": str(args.time_sidecar), "time_sidecar_sha256": args.expected_time_sidecar_sha256,
              "environment": {key: os.environ.get(key) for key in ("CUDA_VISIBLE_DEVICES", "LIBERO_CONFIG_PATH", "PYTHONPATH", "HF_HUB_OFFLINE")},
              "network_features_extracted": False, "gpu_used": False, "labels_generated": False,
              "visibility_status": "unreviewed", "success_evidence": None, "episodes": []}
    with report_path.open("x") as stream:
        json.dump(report, stream, indent=2)
    try:
        rows = load_fixed_train_sources(plan_path, report["plan_sha256"], args.time_sidecar, args.expected_time_sidecar_sha256)
        sys.path.insert(0, str(args.bpp_root))
        import torch
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib import pyplot as plt
        from behavior_prompting.train_network.dataset.libero_replay_image_dataset import _receding_rgb_numpy_thwc_to_float_chw
        torch.set_num_threads(2)
        if torch.cuda.is_initialized():
            raise RuntimeError("CUDA was unexpectedly initialized")
        converter = args.bpp_root / "behavior_prompting/train_network/dataset/libero_replay_image_dataset.py"
        report["native_conversion"] = {"source": str(converter), "sha256": sha256_file(converter),
                                       "function": "_receding_rgb_numpy_thwc_to_float_chw",
                                       "display": "vertical flip, float /255, bilinear224 align_corners=False; no crop/vision normalization"}
        report["versions"] = {"torch": torch.__version__, "numpy": np.__version__, "h5py": h5py.__version__, "matplotlib": matplotlib.__version__}
        for row in rows:
            before = source_stat(args.canonical)
            if before != row["timing"]["source_stat"]:
                raise ValueError("Canonical changed since the pinned time audit")
            demo, receipts, proprio = row["episode"]["demo_key"], {}, {}
            with h5py.File(args.canonical, "r") as file:
                for key in PROPRIO:
                    proprio[key], receipts[key] = read_verified(file, row, key)
                indices, reasons, peaks = selected_review_frames(proprio["ee_pos"], proprio["gripper_states"])
                clock_name = "/data/" + demo + "/states"
                state_dataset = hard_dataset(file, clock_name)
                expected_states = row["arrays"]["states"]
                if list(state_dataset.shape) != expected_states["shape"] or str(state_dataset.dtype) != expected_states["dtype"]:
                    raise ValueError("State clock dataset metadata differs from source receipt")
                clock = state_dataset[:, 0]  # only this temporal column, no hidden content features
                dt = np.diff(clock.astype(np.float64))
                if not np.isfinite(clock).all() or not np.allclose(dt, .05, rtol=0, atol=1e-8):
                    raise ValueError("Real saved state clock violates the audited 20Hz contract")
                obs_times = np.concatenate((clock[1:].astype(np.float64), [float(clock[-1]) + .05]))
                report["episodes"].append({"episode_uid": row["episode"]["episode_uid"], "role": "train", "raw_length": row["episode"]["length"],
                    "source_stat_before": before, "source_stat_after": None,
                    "source_manifest_sha256": args.expected_manifest_sha256,
                    "canonical_sha256_recorded_not_freshly_rehashed": source_manifest["canonical"]["sha256"],
                    "time_binding": row["time_source_id"],
                    "timing_evidence_scope": "source_stratum_protocol_v1; no per-UID RGB replay" if demo == "demo_35" else "source_stratum_protocol_v1 plus prior per-UID RGB replay",
                    "clock": {"dataset_slice": clock_name + "[:,0]", "read_column_sha256": hashlib.sha256(np.ascontiguousarray(clock).view(np.uint8)).hexdigest(),
                              "dtype": str(clock.dtype), "shape": list(clock.shape), "first": float(clock[0]), "last": float(clock[-1]),
                              "dt_min": float(dt.min()), "dt_max": float(dt.max()), "control_hz": 20,
                              "formula": "obs[i<T-1] -> states[i+1,0]; terminal obs[T-1] -> states[T-1,0]+0.05",
                              "native_sensor_timestamp": False, "other_sim_state_columns_read": False},
                    "selected_obs_indices": indices, "selected_count": len(indices),
                    "selected_derived_macro_times": obs_times[indices].tolist(),
                    "selection_reasons": reasons, "change_proposals_not_event_labels": peaks,
                    "selected_observed_proprio": {key: value[indices].tolist() for key, value in proprio.items()},
                    "observation_array_receipts": receipts, "sheets": [], "visibility_status": "unreviewed", "success_evidence": None})
                current = report["episodes"][-1]
                for camera in CAMERAS:
                    raw, receipts[camera] = read_verified(file, row, camera, indices)
                    converted = _receding_rgb_numpy_thwc_to_float_chw(raw)
                    if not np.isfinite(converted).all() or converted.min() < 0 or converted.max() > 1:
                        raise ValueError("Native display conversion emitted invalid values")
                    path = args.out_dir / (demo + "_" + camera + ".png")
                    draw_sheet(path, converted, indices, obs_times, demo, camera, plt)
                    current["sheets"].append({"path": path.name, "sha256": sha256_file(path), "bytes": path.stat().st_size})
                    del raw, converted
            current["source_stat_after"] = source_stat(args.canonical)
            if current["source_stat_after"] != before:
                raise ValueError("Canonical changed during the read-only review")
            print(json.dumps({"demo": demo, "selected_frames": len(indices), "sheets": len(current["sheets"])}), flush=True)
        report["cuda_initialized_at_end"] = torch.cuda.is_initialized()
        if report["cuda_initialized_at_end"]:
            raise RuntimeError("CUDA was unexpectedly initialized")
        report["status"] = "review_material_ready_unreviewed"
    except Exception as exc:
        report["status"] = "failed_preserved"
        report["error"] = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
    finally:
        report["elapsed_seconds"] = time.perf_counter() - started
        report["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report["finished_utc"] = datetime.now(timezone.utc).isoformat()
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(json.dumps({"status": report["status"], "report": str(report_path), "elapsed_seconds": report["elapsed_seconds"]}), flush=True)
    return 0 if report["status"] == "review_material_ready_unreviewed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
