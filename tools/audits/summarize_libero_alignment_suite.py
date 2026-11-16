"""Summarize observed replay comparisons without assigning training labels."""

import sys
from pathlib import Path


import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import statistics


def describe(values):
    return {"count": len(values), "median": statistics.median(values),
            "mean": statistics.mean(values), "min": min(values), "max": max(values)} if values else {"count": 0}


def ranked(comparisons, field, expected):
    values = {int(offset): comparison["errors"][field]["raw"]["mae"]
              for offset, comparison in comparisons.items()}
    order = sorted(values, key=values.get)
    best = [offset for offset in order if abs(values[offset] - values[order[0]]) <= 1e-12]
    return {"mae_by_offset": values, "best_offsets": best, "expected_offset": expected,
            "expected_is_unique_best": best == [expected] if expected in values else None,
            "best_to_runner_up_margin": values[order[1]] - values[order[0]] if len(order) > 1 else None,
            "expected_to_best_alternative_margin":
                min(value for offset, value in values.items() if offset != expected) - values[expected]
                if expected in values and len(values) > 1 else None}


def summarize(root):
    suite = json.loads((root / "suite.json").read_text())
    if suite["status"] != "completed_diagnostic_only":
        raise ValueError("Only summarize a fully completed fixed suite")
    aggregates, rows, demos = defaultdict(list), [], []
    counts = Counter()
    for run in suite["runs"]:
        path = root / Path(run["output"]).name
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != run["report_sha256"]:
            raise ValueError("Replay report hash differs from completed suite")
        report = json.loads(raw)
        expected_role = suite["plan"].get("episode_role", "train")
        if (expected_role not in ("train", "val") or run["role"] != expected_role
                or report["status"] != "completed_diagnostic_only" or not report["source_stat_unchanged"]):
            raise ValueError("Unexpected replay or source role status")
        demo = {"task_uid": run["task_uid"], "episode_uid": run["episode_uid"], "role": run["role"],
                "report": str(path), "length": report["input_contract"]["demo_length"],
                "anchors": report["input_contract"]["anchors"], "windows": []}
        for window in report["windows"]:
            # First step per independently restored anchor. Later steps overlap
            # other windows and are retained in the underlying report, not pooled here.
            step = window["steps"][0]
            anchor = window["anchor"]
            motion = step["before_vs_source"]["0"]["errors"]["joint_states"]["l2"] / math.sqrt(7)
            row = {"task_uid": run["task_uid"], "episode_uid": run["episode_uid"], "anchor": anchor,
                   "terminal_anchor": anchor == demo["length"] - 1,
                   "source_joint_change_rms": motion,
                   "motion_threshold_rad": 1e-4, "moving": motion > 1e-4,
                   "before_joint_l2_vs_previous": step["before_vs_source"].get("-1", {}).get("errors", {}).get("joint_states", {}).get("l2"),
                   "after_joint_l2_vs_current": step["after_vs_source"]["0"]["errors"]["joint_states"]["l2"],
                   "rgb": {}}
            counts["restored_anchors"] += 1
            counts["replayed_steps_including_overlapping_windows"] += len(window["steps"])
            aggregates["after_joint_l2_vs_current"].append(row["after_joint_l2_vs_current"])
            if row["before_joint_l2_vs_previous"] is not None:
                aggregates["before_joint_l2_vs_previous"].append(row["before_joint_l2_vs_previous"])
            if "replay_vs_next_stored_state_excluding_time" in step:
                value = step["replay_vs_next_stored_state_excluding_time"]["l2"]
                row["next_state_mixed_units_l2_excluding_time"] = value
                aggregates["next_state_mixed_units_l2_excluding_time"].append(value)
            for timing, expected in (("before_vs_source", -1), ("after_vs_source", 0)):
                row["rgb"][timing] = {}
                for field in ("agentview_rgb", "eye_in_hand_rgb"):
                    rank = ranked(step[timing], field, expected)
                    row["rgb"][timing][field] = rank
                    key = timing + "/" + field
                    if rank["expected_is_unique_best"] is not None:
                        counts[key + "/comparisons"] += 1
                        counts[key + "/expected_unique_best"] += int(rank["expected_is_unique_best"])
                        aggregates[key + "/expected_mae"].append(rank["mae_by_offset"][expected])
                        aggregates[key + "/expected_margin"].append(rank["expected_to_best_alternative_margin"])
                        if row["moving"]:
                            counts[key + "/moving_comparisons"] += 1
                            counts[key + "/moving_expected_unique_best"] += int(rank["expected_is_unique_best"])
                    if row["terminal_anchor"]:
                        counts[key + "/terminal_comparisons"] += 1
                        counts[key + "/terminal_expected_unique_best"] += int(bool(rank["expected_is_unique_best"]))
            rows.append(row)
            demo["windows"].append(row)
        demos.append(demo)
    return {"created_utc": datetime.now(timezone.utc).isoformat(), "suite": str(root / "suite.json"),
            "suite_sha256": hashlib.sha256((root / "suite.json").read_bytes()).hexdigest(),
            "tasks": len({run["task_uid"] for run in suite["runs"]}), "demos": len(demos),
            "counts": dict(counts), "metrics": {key: describe(values) for key, values in aggregates.items()},
            "demo_results": demos,
            "rgb_disagreements": [row for row in rows if any(
                ranking["expected_is_unique_best"] is False
                for timing in row["rgb"].values() for ranking in timing.values())],
            "analysis_rule": "Raw uint8 RGB MAE; all offsets retained, ties not counted as unique support. First step of each independently restored anchor only. Joint-motion threshold 1e-4 rad RMS inherited from the prior low-dimensional audit, not tuned here.",
            "limitations": ["Rank agreement is diagnostic evidence, not an exact-render or semantic-completion guarantee.",
                            "Anchors within the same demo and adjacent restored windows are correlated.",
                            "Full-state L2 mixes qpos/qvel units; it is only a divergence diagnostic.",
                            "Source joint-change RMS uses restored joint state; interpret only together with before-vs-previous error.",
                            "No effect labels or dataset-wide index corrections were produced."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite_dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = summarize(args.suite_dir)
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({key: report[key] for key in ("tasks", "demos", "counts", "metrics")}, indent=2))


if __name__ == "__main__":
    main()
