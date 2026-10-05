"""Replay the pinned CLS diagnostic on patch descriptors; no quality labels.

Only three input/output globals are adapted in the imported original module.
The original cost/ranking loops, visual brackets and equal weights are reused.
"""
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path(__file__).resolve().parent
OLD = ROOT / "audit/weak_stove_descriptor_diagnostic_20261001"
FEATURES = ROOT / "audit/weak_stove_three_demo_patchgrid_cpu_20261001"
MANIFEST_SHA = "e951a27157effcc3aa202b2f651671aae049ff88f3f3809968a4c706343b7a52"
PINNED = {
    "analyze.py": "75874fddc0a381fc8411cecd5db2916f9e0262cc0f8ebc4e18ace70522100561",
    "result.json": "f5900dff196905a16ca22d41a27aebecb814503a726f73e60837803777e49e11",
    "all_channel_costs.npz": "d105aa9731fc1c30ccfb32468a13b8d7ef042ea1b179ecc6512313c0f009d6ef",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(name, value):
    with (OUTPUT / name).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def main():
    started = time.monotonic()
    receipt = {"started_utc": datetime.now(timezone.utc).isoformat(), "argv": sys.argv,
               "python": sys.version, "numpy": np.__version__, "pid": os.getpid(),
               "environment": {k: os.environ.get(k) for k in (
                   "CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                   "OPENBLAS_NUM_THREADS", "PYTHONDONTWRITEBYTECODE", "PYTHONPATH")},
               "old_inputs": {str(OLD / name): expected for name, expected in PINNED.items()},
               "feature_manifest": str(FEATURES / "manifest.json"),
               "feature_manifest_sha256": MANIFEST_SHA, "wrapper_sha256": sha(Path(__file__)),
               "network_used": False, "gpu_used": False, "model_run": False,
               "labels_generated": False, "thresholds_fitted": False}
    for name in ("all_channel_costs.npz", "result.json", "comparison.json", "run.json"):
        if (OUTPUT / name).exists():
            raise FileExistsError(OUTPUT / name)
    for name, expected in PINNED.items():
        if sha(OLD / name) != expected:
            raise ValueError("Original diagnostic changed: " + name)
    if sha(FEATURES / "manifest.json") != MANIFEST_SHA:
        raise ValueError("Patch feature manifest changed")
    manifest = json.loads((FEATURES / "manifest.json").read_text())
    if set(manifest["sequence_metadata"]) != {p.name for p in FEATURES.glob("episode_*.json")}:
        raise ValueError("Extra/missing feature metadata")
    for name, expected in manifest["sequence_metadata"].items():
        if sha(FEATURES / name) != expected:
            raise ValueError("Feature metadata changed")
    previous = json.loads((OLD / "result.json").read_text())
    review = ROOT / "research/weak_stove_tail_observation_20261001.md"
    if sha(review) != previous["visual_review_sha256"]:
        raise ValueError("Original model-assisted visual observation changed")

    spec = importlib.util.spec_from_file_location("pinned_cls_diagnostic", OLD / "analyze.py")
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    original.FEATURES = FEATURES
    original.MANIFEST_SHA = MANIFEST_SHA
    # Its __file__ is used only for output-directory and script-SHA selection.
    # Keep both honest for this adapter; imported cost/rank code stays unchanged.
    original.__file__ = str(Path(__file__).resolve())
    original.main()
    current = json.loads((OUTPUT / "result.json").read_text())
    if current["appearance_brackets"] != previous["appearance_brackets"]:
        raise ValueError("Appearance brackets differ")
    old_rank = {(r["demo"], r["channel"]): r for r in previous["change_rankings"]}
    old_directed = {(r["left"], r["right"], r["channel"]): r
                    for r in previous["directed_comparisons"]}
    comparison = {"warning": "Appearance brackets are earlier model-assisted observations, not independent GT; overlapping directed windows are not independent samples or precision.",
                  "labels_generated": False, "thresholds_fitted": False, "eligibility_changed": False,
                  "all_channels_retained": True, "part_weights": [1/3] * 3,
                  "cls_result_sha256": PINNED["result.json"],
                  "patch_result_sha256": sha(OUTPUT / "result.json"),
                  "change_rankings": [], "channels": [], "cost_differences": []}
    for row in current["change_rankings"]:
        before = old_rank[(row["demo"], row["channel"])]
        comparison["change_rankings"].append({"demo": row["demo"], "channel": row["channel"],
            "cls_best_bracketed_change_rank": min(before["bracketed_change_ranks"]),
            "patch_best_bracketed_change_rank": min(row["bracketed_change_ranks"]),
            "cls_maximum_change_window": before["maximum_change_window"],
            "patch_maximum_change_window": row["maximum_change_window"]})
    for channel in sorted({r["channel"] for r in current["directed_comparisons"]}):
        pairs = []
        for row in current["directed_comparisons"]:
            if row["channel"] != channel:
                continue
            before = old_directed[(row["left"], row["right"], channel)]
            if row["part_weights"] != before["part_weights"]:
                raise ValueError("Cost weights changed")
            for left, right in zip(before["windows"], row["windows"], strict=True):
                if left["left_window"] != right["left_window"]:
                    raise ValueError("Candidate order changed")
                pairs.append({"left_demo": row["left"], "right_demo": row["right"],
                              "cls": left, "patch": right})
        comparison["channels"].append({"channel": channel, "directed_window_count": len(pairs),
            "cls_nearest_overlaps_bracket": sum(p["cls"]["nearest_overlaps_appearance_bracket"] for p in pairs),
            "patch_nearest_overlaps_bracket": sum(p["patch"]["nearest_overlaps_appearance_bracket"] for p in pairs),
            "nearest_window_changed_count": sum(p["cls"]["nearest_right_window"] != p["patch"]["nearest_right_window"] for p in pairs),
            "outside_to_inside_count": sum(not p["cls"]["nearest_overlaps_appearance_bracket"] and p["patch"]["nearest_overlaps_appearance_bracket"] for p in pairs),
            "inside_to_outside_count": sum(p["cls"]["nearest_overlaps_appearance_bracket"] and not p["patch"]["nearest_overlaps_appearance_bracket"] for p in pairs),
            "outside_bracket_nearest": [p for p in pairs if not p["patch"]["nearest_overlaps_appearance_bracket"]],
            "all_directed_windows": pairs})
    with np.load(OLD / "all_channel_costs.npz", allow_pickle=False) as a, np.load(OUTPUT / "all_channel_costs.npz", allow_pickle=False) as b:
        if set(a.files) != set(b.files):
            raise ValueError("Cost matrix channels differ")
        for key in sorted(a.files):
            x, y = a[key], b[key]
            if x.shape != y.shape or not np.isfinite(y).all():
                raise ValueError("Invalid new cost matrix")
            equal = np.array_equal(x, y)
            if "__proprio_" in key and not equal:
                raise ValueError("Unchanged proprioception has different costs")
            delta = np.abs(x.astype(np.float64) - y)
            comparison["cost_differences"].append({"key": key, "shape": list(x.shape),
                "exactly_equal": equal, "max_absolute_change": float(delta.max()),
                "mean_absolute_change": float(delta.mean())})
    write_json("comparison.json", comparison)
    for name, expected in PINNED.items():
        if sha(OLD / name) != expected:
            raise ValueError("Original artifact modified")
    receipt.update(status="complete", finished_utc=datetime.now(timezone.utc).isoformat(),
                   elapsed_seconds=time.monotonic()-started,
                   peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                   old_artifacts_unchanged=True,
                   outputs={name: {"bytes": (OUTPUT/name).stat().st_size, "sha256": sha(OUTPUT/name)}
                            for name in ("all_channel_costs.npz", "result.json", "comparison.json")})
    write_json("run.json", receipt)
    print(json.dumps({"status": "complete", "elapsed_seconds": receipt["elapsed_seconds"],
                      "peak_rss_bytes": receipt["peak_rss_bytes"]}))


if __name__ == "__main__":
    main()
