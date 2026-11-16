"""Hash-bound observation-feature diagnostics; never training supervision.

A model visual-review reference describes a visible RGB indicator only. It is
not a human annotation, physical success predicate, or qualified W sidecar.
No quality mask is changed, no feature is re-extracted, and no policy is run.
"""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_root), str(_root / "implementation")]

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tools.data.extract_weak_window_features import (
    bundle_path, checked_json, digest, load_window_sequence, sha256_file,
)
from tsbpp.weak_alignment import AlignmentConfig, bootstrap_group


def change_diagnostic(intervals, magnitudes, onset, radius):
    """Rank a reference-selected window, with no score-based window selection."""
    intervals = np.asarray(intervals)
    magnitudes = np.asarray(magnitudes)
    onset = np.asarray(onset)
    if (intervals.ndim != 2 or intervals.shape[1] != 2
            or not np.issubdtype(intervals.dtype, np.integer) or len(intervals) == 0
            or magnitudes.shape != (len(intervals),) or not np.isfinite(magnitudes).all()
            or np.any(magnitudes < 0) or onset.shape != (2,)
            or not np.issubdtype(onset.dtype, np.integer)
            or onset[1] != onset[0] + 1 or not isinstance(radius, int)
            or isinstance(radius, bool) or radius < 1
            or np.any(intervals[:, 1] - intervals[:, 0] + 1 != 2 * radius)
            or np.any(np.diff(intervals[:, 0]) <= 0)):
        raise ValueError("Require ordered fixed-radius intervals, finite norms, and adjacent onset observations")
    cuts = intervals[:, 0] + radius
    selected = int(np.argmin(np.abs(cuts - onset[1])))
    contains = (intervals[:, 0] <= onset[0]) & (intervals[:, 1] >= onset[1])
    if not contains[selected]:
        raise ValueError("Reference onset is outside the candidate window grid")
    value = float(magnitudes[selected])
    strict_rank = 1 + int((magnitudes > value).sum())
    ties = int((magnitudes == value).sum())
    top = np.argsort(-magnitudes, kind="stable")[:3]
    return {
        "reference_selected_window_index": selected,
        "reference_selected_obs_interval": intervals[selected].tolist(),
        "selection_rule": "closest half-window cut to first visible indicator; ties use earlier window",
        "reference_selected_cut": int(cuts[selected]),
        "magnitude": value,
        "rank_best": strict_rank,
        "rank_worst": strict_rank + ties - 1,
        "total_windows": len(intervals),
        "top3_change_windows": [
            {"obs_interval": intervals[i].tolist(), "magnitude": float(magnitudes[i]),
             "contains_reference_onset": bool(contains[i])} for i in top
        ],
        "top1_contains_reference_onset": bool(contains[top[0]]),
        "interpreted_as_completion": False,
    }


def load_reference(path, expected_sha):
    ref = checked_json(path, expected_sha)
    if (ref["schema_version"] != "tsbpp-model-visual-eval-reference-1"
            or ref["usage"] != "quality_diagnostic_only"
            or ref["reviewer_kind"] != "model_visual_review"
            or ref["qualifies_training_source"] is not False
            or ref["blind_to_feature_scores"] is not True):
        raise ValueError("Require an independent diagnostic-only visual reference")
    entries = {}
    for item in ref["entries"]:
        uid = item["source_uid"]
        if uid in entries or item["role"] != "train":
            raise ValueError("Require distinct fixed TRAIN references")
        ranges = [item[k] for k in ("onset_obs_interval", "visible_off_interval", "visible_on_interval")]
        length = item["raw_length"]
        if (not isinstance(length, int) or isinstance(length, bool) or length < 2
                or any(not isinstance(r, list) or len(r) != 2
                       or any(not isinstance(v, int) or isinstance(v, bool) for v in r)
                       or not 0 <= r[0] <= r[1] < length for r in ranges)):
            raise ValueError("Require nonempty ordered in-range visual observations")
        first = item["onset_obs_interval"][1]
        if (item["onset_obs_interval"][0] != first - 1
                or item["visible_off_interval"][1] != first - 1
                or item["visible_on_interval"][0] != first):
            raise ValueError("Visual reference onset and condition intervals disagree")
        if sha256_file(item["review_material_path"]) != item["review_material_sha256"]:
            raise ValueError("Review image changed after independent review")
        if sha256_file(item["review_report_path"]) != item["review_report_sha256"]:
            raise ValueError("Review material provenance changed")
        report = json.loads(Path(item["review_report_path"]).read_text())
        source = [e for e in report["episodes"] if e["episode_uid"] == uid]
        if len(source) != 1 or source[0]["role"] != "train":
            raise ValueError("Review image has no unique TRAIN episode binding")
        source = source[0]
        expected_image = bundle_path(Path(item["review_report_path"]).parent, source["sheet"]["path"])
        if (Path(item["review_material_path"]).resolve() != expected_image
                or item["review_material_sha256"] != source["sheet"]["sha256"]
                or item["observation_array_receipt"] != source["observation_array_receipt"]
                or item["source_hash"] != source["source_manifest_sha256"]
                or item["time_source_id"] != source["time_binding"]
                or source["observation_array_receipt"]["matches_published_array_sha256"] is not True):
            raise ValueError("Review image/array/source/clock does not belong to this report episode")
        if item["raw_length"] != source["raw_length"]:
            raise ValueError("Review and reference lengths disagree")
        reviewed = set(source["selected_obs_indices"])
        required = set(range(item["visible_off_interval"][0], item["visible_on_interval"][1] + 1))
        if not required.issubset(reviewed):
            raise ValueError("Reference claims observations outside the reviewed sheet")
        entries[uid] = item
    if len(entries) != 3:
        raise ValueError("This preregistered pilot requires exactly three reference episodes")
    return ref, entries


def load_bundle(path, expected_sha, reference, descriptor):
    manifest = checked_json(path, expected_sha)
    if (manifest["status"] != "complete" or manifest["episodes"] != 3
            or manifest["completion_labels_generated"] is not False
            or manifest["formal_training_quality_verified"] is not False):
        raise ValueError("Require the fixed unqualified three-episode feature bundle")
    preprocessing = manifest["encoder"]["preprocessing"]
    patch = preprocessing.get("patch_descriptor")
    if ((descriptor == "cls" and (patch is not None or "CLS;" not in preprocessing["descriptor"]))
            or (descriptor == "patch_grid" and (patch is None
                or patch["protocol"] != "native-clip-patch-grid-concat-1"
                or patch["region_grid"] != [4, 4]))):
        raise ValueError("Manifest does not implement the declared descriptor protocol")
    sequences, metadata, norms = [], [], []
    for name, expected in sorted(manifest["sequence_metadata"].items()):
        meta_path = bundle_path(path.parent, name)
        meta = checked_json(meta_path, expected)
        sequence = load_window_sequence(meta_path)
        visual = {k: v for k, v in sequence.features.items() if k.startswith("vision/")}
        if (set(visual) != {"vision/agentview_rgb", "vision/eye_in_hand_rgb"}
                or any(v.shape[2] != (768 if descriptor == "cls" else 12288) for v in visual.values())):
            raise ValueError("Observed visual arrays do not match the declared native descriptor dimensions")
        if (sequence.source_uid not in reference or sequence.raw_length != reference[sequence.source_uid]["raw_length"]
                or sequence.feature_source_id != digest(meta["feature_contract"])
                or meta["visibility_status"] != "unreviewed" or sequence.visibility.any()
                or sequence.success_evidence is not None):
            raise ValueError("Feature source or unknown qualification changed")
        ref = reference[sequence.source_uid]
        receipt = ref["observation_array_receipt"]
        feature_receipt = meta["observation_array_receipts"][receipt["dataset"]]
        if (any(feature_receipt[k] != receipt[k] for k in ("sha256", "shape", "dtype"))
                or sequence.source_hash != ref["source_hash"]
                or sequence.time_source_id != ref["time_source_id"]
                or meta["feature_contract"]["vision"] != manifest["encoder"]):
            raise ValueError("Visual reference and feature package refer to different source RGB/observations")
        with np.load(bundle_path(path.parent, meta["arrays_path"]), allow_pickle=False) as arrays:
            row = {}
            for channel, fields in meta["channels"].items():
                values = arrays[fields["change_norm"]].copy()
                if (values.shape != (len(sequence.obs_intervals),)
                        or not np.isfinite(values).all() or (values < 0).any()):
                    raise ValueError("Invalid change norms")
                row[channel] = values
        sequences.append(sequence)
        metadata.append(meta)
        norms.append(row)
    if ({s.source_uid for s in sequences} != set(reference) or len(sequences) != 3
            or len({s.feature_source_id for s in sequences}) != 1):
        raise ValueError("Feature bundle does not match the exact fixed reference group")
    return manifest, sequences, metadata, norms


def run_protocol(name, manifest_path, expected_sha, reference, out):
    manifest, sequences, metadata, norms = load_bundle(manifest_path, expected_sha, reference, name)
    channels = sorted(sequences[0].features)
    config = AlignmentConfig(channel_weights={key: 1 for key in channels},
                             part_weights=(1, 1, 1), drop_cost=.5, max_cost=.1,
                             min_margin=.01, min_visibility=.1)
    alignment = bootstrap_group(sequences, config)
    # Unknown qualification is preserved; this is a refusal-path diagnostic.
    accepted = sum(len(pair["accepted_candidates"]) for pair in alignment["pairs"])
    if accepted:
        raise ValueError("Unqualified real observation packages unexpectedly yielded accepted candidates")
    reasons = Counter(detail["reason"] for pair in alignment["pairs"]
                      for field in ("unknown_left", "unknown_right") for detail in pair[field].values())
    diagnostics = []
    figure, axes = plt.subplots(len(sequences), 3, figsize=(13, 9), constrained_layout=True)
    plotted = ("vision/agentview_rgb", "vision/eye_in_hand_rgb", "proprio/ee_pos")
    for row, (sequence, meta, changes) in enumerate(zip(sequences, metadata, norms)):
        ref = reference[sequence.source_uid]
        radius = meta["feature_contract"]["window"]["radius_frames"]
        entry = {"source_uid": sequence.source_uid, "raw_length": sequence.raw_length,
                 "reference": {k: ref[k] for k in ("onset_obs_interval", "visible_off_interval", "visible_on_interval")},
                 "candidate_windows": len(sequence.obs_intervals),
                 "obs_intervals": sequence.obs_intervals.tolist(),
                 "time_source_id": sequence.time_source_id,
                 "source_hash": sequence.source_hash,
                 "observation_array_receipts": meta["observation_array_receipts"], "channels": {}}
        for key in channels:
            entry["channels"][key] = change_diagnostic(
                sequence.obs_intervals, changes[key], ref["onset_obs_interval"], radius)
        for col, key in enumerate(plotted):
            axis = axes[row, col]
            cuts = sequence.obs_intervals[:, 0] + radius
            axis.plot(cuts, changes[key], color="#355c7d", label="observed feature change")
            axis.axvline(ref["onset_obs_interval"][1], color="#c0392b", linestyle="--",
                         label="visible red-indicator onset (eval only)")
            axis.set_title(sequence.source_uid.split("::")[-1] + " | " + key)
            axis.set_xlabel("raw observation index at half-window cut")
            axis.set_ylabel("descriptor change norm")
            axis.legend(fontsize=7)
        diagnostics.append(entry)
    figure.suptitle(name + ": change magnitude is not requirement completion")
    figure.savefig(out / (name + "_change_diagnostics.png"), dpi=140)
    plt.close(figure)
    return {
        "manifest": str(manifest_path), "manifest_sha256": expected_sha,
        "feature_source_id": sequences[0].feature_source_id,
        "encoder_checkpoint_sha256": manifest["encoder"]["checkpoint_sha256"],
        "observation_windows": sum(len(s.obs_intervals) for s in sequences),
        "accepted_correspondence_candidates": accepted,
        "qualified_windows": sum(int((s.visibility > 0).sum()) for s in sequences),
        "unknown_reason_counts_pair_sides": dict(reasons),
        "counts_note": "pair-side incidences include repeated windows; not independent labels",
        "thresholds_note": "explicit diagnostic settings only; not learned or calibrated",
        "alignment": alignment,
        "episodes": diagnostics,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cls-manifest", type=Path, required=True)
    parser.add_argument("--cls-sha256", required=True)
    parser.add_argument("--patch-manifest", type=Path, required=True)
    parser.add_argument("--patch-sha256", required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--reference-sha256", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    ref, entries = load_reference(args.reference, args.reference_sha256)
    args.out_dir.mkdir(parents=True, exist_ok=False)
    protocols = {}
    for name, path, sha in (("cls", args.cls_manifest, args.cls_sha256),
                            ("patch_grid", args.patch_manifest, args.patch_sha256)):
        protocols[name] = run_protocol(name, path, sha, entries, args.out_dir)
    for key in entries:
        a = next(e for e in protocols["cls"]["episodes"] if e["source_uid"] == key)
        b = next(e for e in protocols["patch_grid"]["episodes"] if e["source_uid"] == key)
        if (a["obs_intervals"] != b["obs_intervals"]
                or a["time_source_id"] != b["time_source_id"]
                or a["source_hash"] != b["source_hash"]
                or a["observation_array_receipts"] != b["observation_array_receipts"]
                or protocols["cls"]["encoder_checkpoint_sha256"] != protocols["patch_grid"]["encoder_checkpoint_sha256"]):
            raise ValueError("CLS and patch protocols do not use identical observation windows")
    report = {
        "schema_version": "tsbpp-observation-feasibility-pilot-1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "diagnostic_complete_semantic_quality_not_validated",
        "tool_sha256": sha256_file(__file__),
        "reference_sha256": args.reference_sha256,
        "reference_kind": ref["reviewer_kind"],
        "reference_target": ref["target"],
        "reference_not_physical_success": True,
        "labels_generated": False, "formal_training_ready": False,
        "precision": None, "recall": None, "coverage_semantically_validated": None,
        "protocols": protocols,
        "figures": {p.name: sha256_file(p) for p in args.out_dir.glob("*.png")},
    }
    with (args.out_dir / "report.json").open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps({"status": report["status"], "report": str(args.out_dir / "report.json"),
                      "labels_generated": False}))


if __name__ == "__main__":
    main()
