"""Read-only last-16-frame agentview sheets; no change detector or W labels."""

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
import time
import traceback

import h5py
import numpy as np

from tools.data.extract_weak_window_features import load_fixed_train_sources, sha256_file, source_stat, window_descriptors
from tools.data.prepare_weak_stove_review import DEMOS, TASK_UID, draw_sheet, hard_dataset, read_verified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot-dir", type=Path, required=True)
    parser.add_argument("--expected-pilot-report-sha256", required=True)
    parser.add_argument("--bpp-root", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Explicit CUDA_VISIBLE_DEVICES='' required")
    parent_path = args.pilot_dir / "report.json"
    if sha256_file(parent_path) != args.expected_pilot_report_sha256:
        raise ValueError("Parent review report SHA changed")
    parent = json.loads(parent_path.read_text())
    if parent["status"] != "review_material_ready_unreviewed" or parent["labels_generated"]:
        raise ValueError("Require the unchanged unreviewed pilot")
    plan = args.pilot_dir / "selection.json"
    rows = load_fixed_train_sources(plan, parent["plan_sha256"], Path(parent["time_sidecar"]), parent["time_sidecar_sha256"])
    if [r["episode"]["demo_key"] for r in rows] != list(DEMOS) or any(r["task"]["task_uid"] != TASK_UID for r in rows):
        raise ValueError("Only the original three fixed stove TRAIN UIDs are permitted")
    out = args.pilot_dir / "tail_review"
    out.mkdir(exist_ok=False)
    started = time.perf_counter()
    report = {"schema": "tsbpp-weak-stove-tail-review-1", "status": "starting", "command": sys.argv,
              "python": sys.executable, "started_utc": datetime.now(timezone.utc).isoformat(),
              "tool_sha256": sha256_file(__file__), "parent_report_sha256": args.expected_pilot_report_sha256,
              "selection_rule": "Every one of the last 16 raw observations; no content/score/predicate selection",
              "gpu_used": False, "network_features_extracted": False, "labels_generated": False,
              "visibility_status": "unreviewed", "success_evidence": None, "episodes": []}
    report_path = out / "report.json"
    with report_path.open("x") as stream:
        json.dump(report, stream, indent=2)
    try:
        sys.path.insert(0, str(args.bpp_root))
        if not (Path(os.environ.get("LIBERO_CONFIG_PATH", "")) / "config.yaml").is_file():
            raise RuntimeError("Existing private LIBERO configuration required")
        import torch
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib import pyplot as plt
        from behavior_prompting.train_network.dataset.libero_replay_image_dataset import _receding_rgb_numpy_thwc_to_float_chw
        torch.set_num_threads(2)
        if torch.cuda.is_initialized():
            raise RuntimeError("CUDA must stay uninitialized")
        report["source_code_sha256"] = {
            "prepare_weak_stove_review.py": sha256_file(Path(__file__).with_name("prepare_weak_stove_review.py")),
            "extract_weak_window_features.py": sha256_file(Path(__file__).with_name("extract_weak_window_features.py")),
            "native_libero_replay_image_dataset.py": sha256_file(args.bpp_root / "behavior_prompting/train_network/dataset/libero_replay_image_dataset.py")}
        prior = {ep["episode_uid"]: ep for ep in parent["episodes"]}
        for row in rows:
            demo, length = row["episode"]["demo_key"], row["episode"]["length"]
            if length != DEMOS[demo]:
                raise ValueError("Pinned raw length changed")
            uid, path = row["episode"]["episode_uid"], row["task"]["canonical_path"]
            before = source_stat(path)
            if before != row["timing"]["source_stat"] or before != prior[uid]["source_stat_after"]:
                raise ValueError("Canonical changed since original review")
            indices = list(range(length - 16, length))
            with h5py.File(path, "r") as file:
                raw, receipt = read_verified(file, row, "agentview_rgb", indices)
                states = hard_dataset(file, "/data/" + demo + "/states")
                expected = row["arrays"]["states"]
                if list(states.shape) != expected["shape"] or str(states.dtype) != expected["dtype"]:
                    raise ValueError("State-clock dataset metadata changed")
                clock = states[:, 0]
                clock_sha = hashlib.sha256(np.ascontiguousarray(clock).view(np.uint8)).hexdigest()
                if clock_sha != prior[uid]["clock"]["read_column_sha256"]:
                    raise ValueError("Clock differs from prior review")
                dt = np.diff(clock.astype(np.float64))
                if not np.isfinite(clock).all() or not np.allclose(dt, .05, rtol=0, atol=1e-8):
                    raise ValueError("Real saved clock violates 20Hz contract")
                times = np.concatenate((clock[1:].astype(np.float64), [float(clock[-1]) + .05]))
                converted = _receding_rgb_numpy_thwc_to_float_chw(raw)
                sheet = out / (demo + "_agentview_last16.png")
                draw_sheet(sheet, converted, indices, times, demo, "agentview_rgb | LAST 16 RAW FRAMES", plt)
                # Only the grid calculation is evaluated; these zeros are not
                # descriptors extracted from the demonstration or W labels.
                intervals, _, _ = window_descriptors({"index_geometry_only": np.zeros((length, 1), np.float32)}, 4, 2)
                last_start, last_end = intervals[-1].tolist()
                after = source_stat(path)
                if after != before:
                    raise ValueError("Canonical changed during tail review")
                report["episodes"].append({
                    "episode_uid": uid, "role": "train", "raw_length": length,
                    "source_stat_before": before, "source_stat_after": after,
                    "source_manifest_sha256": row["task"]["manifest_sha256"],
                    "canonical_sha256_recorded_not_freshly_rehashed": row["task"]["canonical_sha256_recorded"],
                    "timing_evidence_scope": prior[uid]["timing_evidence_scope"],
                    "time_binding": row["time_source_id"], "clock_column_sha256": clock_sha,
                    "clock_formula": prior[uid]["clock"]["formula"], "native_sensor_timestamp": False,
                    "selected_obs_indices": indices, "selected_derived_macro_times": times[indices].tolist(),
                    "selected_raw_rgb_frame_sha256": [hashlib.sha256(np.ascontiguousarray(frame).view(np.uint8)).hexdigest() for frame in raw],
                    "observation_array_receipt": receipt,
                    "window_grid_check": {"scope": "actual window_descriptors function evaluated for index geometry only; no new feature extraction",
                                          "radius": 4, "stride": 2, "count": len(intervals), "last_interval": [last_start, last_end],
                                          "last_before": [last_start, last_start + 3], "last_after": [last_start + 4, last_end],
                                          "terminal_obs_index": length - 1, "terminal_covered": bool(last_end == length - 1)},
                    "sheet": {"path": sheet.name, "sha256": sha256_file(sheet), "bytes": sheet.stat().st_size},
                    "visibility_status": "unreviewed", "success_evidence": None})
                del raw, converted
            print(json.dumps({"demo": demo, "tail_start": indices[0], "tail_end": indices[-1], "last_window": [last_start, last_end]}), flush=True)
        report["cuda_initialized_at_end"] = torch.cuda.is_initialized()
        if report["cuda_initialized_at_end"]:
            raise RuntimeError("CUDA was unexpectedly initialized")
        report["status"] = "review_material_ready_unreviewed"
    except Exception as exc:
        report["status"] = "failed_preserved"
        report["error"] = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
    finally:
        report["elapsed_seconds"] = time.perf_counter() - started
        report["finished_utc"] = datetime.now(timezone.utc).isoformat()
        report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(json.dumps({"status": report["status"], "report": str(report_path), "elapsed_seconds": report["elapsed_seconds"]}), flush=True)
    return 0 if report["status"] == "review_material_ready_unreviewed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
