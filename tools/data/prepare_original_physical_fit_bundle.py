"""Bundle unchanged offline P references from distinct original TRAIN episodes.

Calls the existing saved-state producer only. No policy, controller, perturbation
or simulation stepping is introduced. Previous receipts stay immutable.
"""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_root), str(_root / "implementation")]

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
import re
import shutil
import subprocess

import h5py
import numpy as np

from tools.data.collect_libero_recovery import Protocol, select_source, sha256
from tools.data.prepare_original_physical_pilot import preclosure_reference
from tools.data.privileged_recovery_supervision import build_privileged_recovery_targets


APPROVAL = "A03-user-20261002-P-diagnostic"
OUTPUTS = ("physical_audit.npz", "references.npz", "physical_references.png")
SOURCES = {"producer_sha256": "data/prepare_original_physical_pilot.py",
           "classifier_sha256": "data/collect_libero_recovery.py",
           "loader_sha256": "audits/libero_alignment_probe.py",
           "label_module_sha256": "data/privileged_recovery_supervision.py"}
HEADS = ("grasp_event", "current_hold", "stable_goal")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def train_episodes(manifest):
    """Preserve published selection order, rejecting duplicate source identities."""
    episodes = [e for e in manifest["episodes"] if e["role"] == "train"]
    if any(not isinstance(e["demo_key"], str)
           or re.fullmatch(r"demo_(0|[1-9][0-9]*)", e["demo_key"]) is None for e in episodes):
        raise ValueError("TRAIN demo keys must be canonical numeric names without path components")
    if (len({e["episode_uid"] for e in episodes}) != len(episodes)
            or len({e["demo_key"] for e in episodes}) != len(episodes)):
        raise ValueError("TRAIN source identities must be unique")
    return episodes


def validate_receipt(directory, *, manifest, manifest_hash, episode, source_hashes,
                     bpp_root, bddl, object_name, place_site):
    """Recompute exactly the existing P rules and verify provenance and clocks."""
    report_path = directory / "report.json"
    report = json.loads(report_path.read_text())
    expected = {"schema": "tsbpp-original-postaction-physical-diagnostic-1",
                "approval_id": APPROVAL, "label_source": "privileged_offline",
                "episode_uid": episode["episode_uid"], "parent_uid": episode["episode_uid"],
                "split": "train", "source_path": str(Path(manifest["canonical_path"]).resolve()),
                "source_sha256": manifest["canonical"]["sha256"],
                "source_manifest_sha256": manifest_hash,
                "bddl_sha256": sha256(bddl), "object": object_name, "place_site": place_site,
                "task_metadata_sha256": sha256(bddl.parent / "task_metadata.yaml"),
                "protocol": asdict(Protocol()), "new_executed_actions": 0,
                "rgb_payloads_read": False, "weak_labels_generated": False,
                "training_registered": False, "formal_training_ready": False,
                "visual_observability_validated": False,
                "physical_references_claim_pixel_time_alignment": False,
                "baseline_is_an_effect_label": False,
                "restored_snapshots_are_continuous_rollout": False,
                "queries_are_independent_samples": False,
                "time_mapping": "obs[t] -> states[t+1]; next action target index t+1",
                "physical_reference_clock": "current saved integration state",
                "source_eef_clock": "saved-state time minus one native Euler physics step"}
    expected.update(source_hashes)
    if any(report.get(k) != value for k, value in expected.items()):
        raise ValueError("Receipt provenance/protocol mismatch")
    native = report.get("native_source_hashes", {})
    if len(native) != 3 or any(sha256(bpp_root / path) != digest for path, digest in native.items()):
        raise ValueError("Native physical producer source changed")
    if set(report.get("outputs", {})) != set(OUTPUTS):
        raise ValueError("Unexpected physical receipt output set")
    for name, digest in report["outputs"].items():
        if sha256(directory / name) != digest:
            raise ValueError("Physical output content hash mismatch: " + name)
    with np.load(directory / "physical_audit.npz", allow_pickle=False) as saved:
        audit = {key: saved[key].copy() for key in saved.files}
    with np.load(directory / "references.npz", allow_pickle=False) as saved:
        references = {key: saved[key].copy() for key in saved.files}
    n = report["queried_observations"]
    with h5py.File(manifest["canonical_path"], "r") as original:
        demo = original["data/" + episode["demo_key"]]
        states = demo["states"]
        if (states.ndim != 2 or states.shape[0] != episode["length"]
                or states.shape[1] < 8 or n != episode["length"] - 1):
            raise ValueError("Receipt must cover the complete declared original episode")
        source_clock = np.asarray(states[1:, 0])
        source_baseline, source_close = preclosure_reference(np.asarray(demo["actions"]), n)
        source_seed = int(demo.attrs["seed"])
    if not np.array_equal(references.get("observation_time"), source_clock):
        raise ValueError("Physical reference clock differs from actual source states")
    baseline = report["preclosure_reference_observation_index"]
    if (baseline != source_baseline or report["first_close_action_source_index"] != source_close
            or report["source_seed"] != source_seed):
        raise ValueError("Preclosure baseline/close command or seed differs from actual source")
    rebuilt = build_privileged_recovery_targets(audit, protocol=Protocol(), reference_index=baseline)
    del rebuilt["valid_imitation_action"]
    extra = {"query_action_source_index", "sim_state_source_index", "observation_time",
             "physical_reference_time", "source_eef_cached_time"}
    if set(references) != set(rebuilt) | extra:
        raise ValueError("Physical reference keys changed")
    for name, array in rebuilt.items():
        if (references[name].dtype != array.dtype or not np.array_equal(references[name], array)):
            raise ValueError("Unchanged physical rule does not reproduce: " + name)
    for name in ("query_action_source_index", "sim_state_source_index"):
        if (references[name].dtype != np.int64
                or not np.array_equal(references[name], np.arange(1, n + 1))):
            raise ValueError("Original post-action source mapping changed")
    times = references["observation_time"]
    delay = report["source_eef_cache_delay_seconds"]
    clocks = report["clock_diagnostics"]
    errors = report["restored_proprioception_max_abs_errors"]
    if (times.shape != (n,) or not np.isfinite(times).all()
            or not np.allclose(np.diff(times), 0.05, atol=1e-8, rtol=0)
            or not np.array_equal(references["physical_reference_time"], times)
            or not 0 < delay < 0.05
            or not np.array_equal(references["source_eef_cached_time"], times - delay)
            or clocks["integrator"] != 0 or clocks["physics_step_seconds"] != delay
            or clocks["scratch_saved_state_unchanged"] is not True
            or len(clocks["cached_eef_errors_m"]) != n
            or len(clocks["current_eef_errors_m"]) != n
            or not np.isfinite(clocks["cached_eef_errors_m"]).all()
            or max(clocks["cached_eef_errors_m"]) > 1e-8
            or not np.isfinite(list(errors.values())).all()
            or any(errors[k] > 1e-8 for k in ("ee_pos_cached", "joint_states", "gripper_states"))
            or report["joint_mapping_max_abs_error"] > 1e-9
            or report["unavailable_final_observation_index"] != n):
        raise ValueError("Physical clock or source reconstruction check failed")
    counts = {}
    for name in HEADS:
        target, weight = references[name + "_target"], references[name + "_weight"]
        counts[name] = {"positive": int(((target == 1) & (weight > 0)).sum()),
                        "negative": int(((target == 0) & (weight > 0)).sum()),
                        "unknown": int((weight == 0).sum())}
    if counts != report["counts"] or any(sum(c.values()) != n for c in counts.values()):
        raise ValueError("Physical receipt target counts disagree")
    return report, references


def make_visual(verified, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(verified), len(HEADS), figsize=(12, 2 * len(verified)),
                             squeeze=False)
    for row, item in enumerate(verified):
        with np.load(output / item["relative_directory"] / "references.npz", allow_pickle=False) as refs:
            for col, head in enumerate(HEADS):
                axis = axes[row, col]
                axis.plot(refs["observation_time"], np.where(
                    refs[head + "_weight"] > 0, refs[head + "_target"], np.nan),
                    drawstyle="steps-post")
                axis.set(ylim=(-0.1, 1.1), yticks=(0, 1), title=head if row == 0 else "",
                         ylabel=item["demo_key"] if col == 0 else "",
                         xlim=(refs["observation_time"][0], refs["observation_time"][-1]))
                axis.grid(alpha=0.2)
    for axis in axes[-1]:
        axis.set_xlabel("Recorded simulator time (s)")
    fig.suptitle("Original TRAIN episodes: unchanged P references; gaps are unknown")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(output / "physical_reference_overview.png", dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-manifest", required=True, type=Path)
    parser.add_argument("--source-manifest-sha256", required=True)
    parser.add_argument("--bpp-root", required=True, type=Path)
    parser.add_argument("--bddl", required=True, type=Path)
    parser.add_argument("--object", required=True)
    parser.add_argument("--place-site", required=True)
    parser.add_argument("--existing", required=True, type=Path, nargs=2)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    tools = Path(__file__).resolve().parents[1]
    source_hashes = {key: sha256(tools / filename) for key, filename in SOURCES.items()}
    raw = args.source_manifest.read_bytes()
    import hashlib
    if hashlib.sha256(raw).hexdigest() != args.source_manifest_sha256:
        raise ValueError("Pinned source manifest changed")
    source = json.loads(raw)
    episodes = train_episodes(source)
    if len(episodes) < 8:
        raise ValueError("At least eight distinct explicit TRAIN episodes are required")
    _, _, source_path = select_source(args.source_manifest, args.source_manifest_sha256,
                                      episodes[0]["demo_key"], args.bddl)
    if sha256(source_path) != source["canonical"]["sha256"]:
        raise ValueError("Original canonical source changed")
    by_uid = {e["episode_uid"]: e for e in episodes}
    validation = dict(manifest=source, manifest_hash=args.source_manifest_sha256,
                      source_hashes=source_hashes, bpp_root=args.bpp_root, bddl=args.bddl,
                      object_name=args.object, place_site=args.place_site)
    history = []
    for directory in args.existing:
        uid = json.loads((directory / "report.json").read_text())["episode_uid"]
        if uid not in by_uid or uid in {e["episode_uid"] for _, e in history}:
            raise ValueError("Historical receipt must have a distinct explicit TRAIN identity")
        validate_receipt(directory, episode=by_uid[uid], **validation)
        history.append((directory, by_uid[uid]))
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False)
    (output / "episodes").mkdir()
    (output / "attempt_logs").mkdir()
    manifest = {"schema": "tsbpp-original-physical-fit-bundle-1", "status": "started",
                "started_utc": utc_now(), "approval_id": APPROVAL,
                "source_manifest": str(args.source_manifest),
                "source_manifest_sha256": args.source_manifest_sha256,
                "source_path": str(source_path), "source_sha256": source["canonical"]["sha256"],
                "train_source_episode_uids": list(by_uid), "required_distinct_episodes": 8,
                "protocol": asdict(Protocol()), "producer_sources": source_hashes,
                "orchestrator_sha256": sha256(__file__), "attempts": [], "episodes": [],
                "label_source": "privileged_offline", "new_executed_actions": 0,
                "training_registered": False, "formal_training_ready": False,
                "visual_observability_validated": False,
                "physical_references_claim_pixel_time_alignment": False,
                "queries_are_independent_samples": False,
                "recovery_success_validated": False, "benchmark_success_measured": False}

    def save():
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    save()
    planned = [(e, directory) for directory, e in history]
    reused_uids = {e["episode_uid"] for _, e in history}
    planned += [(e, None) for e in episodes if e["episode_uid"] not in reused_uids]
    for episode, historical in planned:
        if len(manifest["episodes"]) >= 8:
            break
        target = output / "episodes" / episode["demo_key"]
        attempt = {"episode_uid": episode["episode_uid"], "demo_key": episode["demo_key"],
                   "mode": "verified_history_copy" if historical else "unchanged_producer",
                   "started_utc": utc_now(), "status": "started"}
        manifest["attempts"].append(attempt)
        save()
        if historical:
            target.mkdir()
            for name in (*OUTPUTS, "report.json"):
                shutil.copyfile(historical / name, target / name)
            attempt["historical_directory"] = str(historical)
            attempt["historical_report_sha256"] = sha256(historical / "report.json")
        else:
            command = [sys.executable, "-B", str(tools / SOURCES["producer_sha256"]),
                       "--source-manifest", str(args.source_manifest),
                       "--source-manifest-sha256", args.source_manifest_sha256,
                       "--bpp-root", str(args.bpp_root), "--bddl", str(args.bddl),
                       "--demo", episode["demo_key"], "--object", args.object,
                       "--place-site", args.place_site, "--approval-id", APPROVAL,
                       "--output-dir", str(target)]
            attempt["command"] = command
            prefix = output / "attempt_logs" / episode["demo_key"]
            with Path(str(prefix) + ".stdout.log").open("wb") as stdout, \
                    Path(str(prefix) + ".stderr.log").open("wb") as stderr:
                result = subprocess.run(command, stdout=stdout, stderr=stderr, check=False)
            attempt["returncode"] = result.returncode
            attempt["logs"] = {str(p.relative_to(output)): sha256(p) for p in
                               (Path(str(prefix) + ".stdout.log"), Path(str(prefix) + ".stderr.log"))}
            if result.returncode:
                attempt.update(status="producer_failed", finished_utc=utc_now())
                save()
                continue
        try:
            report, _ = validate_receipt(target, episode=episode, **validation)
        except (ValueError, OSError) as error:
            attempt.update(status="receipt_verification_failed", error=str(error), finished_utc=utc_now())
            save()
            continue
        attempt.update(status="verified", finished_utc=utc_now())
        manifest["episodes"].append({"episode_uid": episode["episode_uid"], "demo_key": episode["demo_key"],
                                     "relative_directory": str(target.relative_to(output)),
                                     "source_length": episode["length"],
                                     "report_sha256": sha256(target / "report.json"),
                                     "outputs": report["outputs"], "queried_observations": report["queried_observations"],
                                     "counts": report["counts"],
                                     "source_seed": report["source_seed"],
                                     "physical_reference_clock": report["physical_reference_clock"],
                                     "source_eef_clock": report["source_eef_clock"],
                                     "source_eef_cache_delay_seconds": report["source_eef_cache_delay_seconds"],
                                     "restored_proprioception_max_abs_errors": report["restored_proprioception_max_abs_errors"]})
        save()
        print(json.dumps({"verified_distinct_episodes": len(manifest["episodes"]),
                          "demo_key": episode["demo_key"], "counts": report["counts"]}), flush=True)
    verified = manifest["episodes"]
    manifest["verified_distinct_episodes"] = len({e["episode_uid"] for e in verified})
    manifest["queried_observations"] = sum(e["queried_observations"] for e in verified)
    manifest["counts"] = {head: {kind: sum(e["counts"][head][kind] for e in verified)
                                for kind in ("positive", "negative", "unknown")} for head in HEADS}
    manifest["status"] = "verified_fit_diagnostic" if len(verified) >= 8 else "incomplete_preserved"
    if verified:
        make_visual(verified, output)
        manifest["visual_debug_sha256"] = sha256(output / "physical_reference_overview.png")
    manifest["finished_utc"] = utc_now()
    save()
    return 0 if len(verified) >= 8 else 1


if __name__ == "__main__":
    raise SystemExit(main())
