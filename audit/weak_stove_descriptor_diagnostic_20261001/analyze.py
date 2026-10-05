"""Threshold-free descriptor diagnostic; no eligibility or training labels.

The visual appearance brackets are earlier model-assisted observations, not
independent GT or task completion. They only locate descriptive ranks here.
All cameras/channels and candidates are retained; no threshold is selected.
"""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
from extract_weak_window_features import load_window_sequence

FEATURES = ROOT / "audit/weak_stove_three_demo_features_cpu_20261001"
MANIFEST_SHA = "64ccf66b770abaceb35be31261062d9ae587953f0974988068b61f169ff65412"
APPEARANCE = {"demo_33": 68, "demo_14": 78, "demo_35": 75}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalized(value):
    value = np.asarray(value, dtype=np.float64)
    norm = np.linalg.norm(value, axis=-1, keepdims=True)
    return np.divide(value, norm, out=np.zeros_like(value), where=norm > 1e-12)


def main():
    assert sha(FEATURES / "manifest.json") == MANIFEST_SHA
    rows = []
    for path in sorted(FEATURES.glob("episode_*.json")):
        seq = load_window_sequence(path)
        name = seq.source_uid.rsplit("::", 1)[-1]
        assert name in APPEARANCE and seq.split == "train"
        assert seq.success_evidence is None and not seq.visibility.any()
        # Inclusive windows containing both neighboring visually reviewed frames.
        bracket = APPEARANCE[name]
        crossed = np.flatnonzero((seq.obs_intervals[:, 0] <= bracket - 1)
                                 & (seq.obs_intervals[:, 1] >= bracket))
        rows.append((name, seq, crossed, path))
    assert {r[0] for r in rows} == set(APPEARANCE)
    report = dict(started_utc=datetime.now(timezone.utc).isoformat(),
        script_sha256=sha(Path(__file__)), feature_manifest_sha256=MANIFEST_SHA,
        visual_review_sha256=sha(ROOT / "research/weak_stove_tail_observation_20261001.md"),
        appearance_brackets={k: [v-1, v] for k, v in APPEARANCE.items()},
        purpose="descriptive feature sensitivity only; no correspondence/completion quality claim",
        semantic_labels_generated=False, eligibility_changed=False, thresholds_fitted=False,
        gpu_used=False, metadata=[], change_rankings=[], directed_comparisons=[])
    arrays = {}
    for name, seq, crossed, path in rows:
        report["metadata"].append(dict(demo=name, metadata_sha256=sha(path),
            source_uid=seq.source_uid, candidates=len(seq.obs_intervals),
            visually_bracketed_windows=seq.obs_intervals[crossed].tolist()))
        for channel, features in sorted(seq.features.items()):
            norms = np.linalg.norm(features[:, 1].astype(np.float64), axis=1)
            ranks = 1 + (norms[None, :] > norms[:, None]).sum(axis=1)
            report["change_rankings"].append(dict(demo=name, channel=channel,
                maximum_change_window=seq.obs_intervals[int(norms.argmax())].tolist(),
                bracketed_change_ranks=ranks[crossed].tolist(),
                bracketed_change_norms=norms[crossed].tolist(),
                all_change_norms=norms.tolist()))
    for lname, left, left_ids, _ in rows:
        for rname, right, right_ids, _ in rows:
            if lname == rname:
                continue
            for channel in sorted(left.features):
                x, y = normalized(left.features[channel]), normalized(right.features[channel])
                # Each channel is separate: no camera alignment or scale claim.
                part_cost = 1.0 - np.clip(np.einsum("ipd,jpd->ijp", x, y), -1, 1)
                cost = part_cost.mean(axis=2)
                key = lname + "__" + rname + "__" + channel.replace("/", "_")
                arrays[key] = part_cost.astype(np.float32)
                comparisons = []
                for i in left_ids:
                    nearest = int(cost[i].argmin())
                    best_bracketed = int(right_ids[np.argmin(cost[i, right_ids])])
                    comparisons.append(dict(left_window=left.obs_intervals[i].tolist(),
                        nearest_right_window=right.obs_intervals[nearest].tolist(),
                        nearest_overlaps_appearance_bracket=bool(nearest in right_ids),
                        best_bracketed_rank=int(1 + (cost[i] < cost[i, best_bracketed]).sum()),
                        best_bracketed_window=right.obs_intervals[best_bracketed].tolist(),
                        nearest_cost=float(cost[i, nearest]),
                        best_bracketed_cost=float(cost[i, best_bracketed])))
                report["directed_comparisons"].append(dict(left=lname, right=rname,
                    channel=channel, part_weights=[1/3]*3, windows=comparisons))
    output = Path(__file__).parent
    with (output / "all_channel_costs.npz").open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    report["cost_arrays_sha256"] = sha(output / "all_channel_costs.npz")
    with (output / "result.json").open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    for row in report["change_rankings"]:
        if row["channel"].startswith("vision/"):
            print(json.dumps(row))
    for channel in sorted(rows[0][1].features):
        windows = [w for r in report["directed_comparisons"] if r["channel"] == channel
                   for w in r["windows"]]
        print(json.dumps(dict(channel=channel, nearest_overlaps_visual_bracket=
            sum(w["nearest_overlaps_appearance_bracket"] for w in windows), total=len(windows),
            warning="overlapping windows, not independent samples or measured precision")))


if __name__ == "__main__":
    main()
