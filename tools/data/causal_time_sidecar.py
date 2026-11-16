"""Pure temporal indices for explicitly reviewed LIBERO-Gen train/val episodes.

This is not the semantic M13 sidecar: no effect, success or imitation-quality
labels are produced. R0 and source HDF5 files are never modified.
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
from numbers import Integral

import numpy as np

from tools.audits.run_libero_alignment_suite import verify_task


AUDITED_SUITE_SHA256 = "ffb9907a230a028708a5b7570b91a5ed061b43c4d0141030d965359809f31cfe"
# Reviewed macro ordering, not exact pixel replay; the val report preserves
# five moving anchors with imperfect after-step RGB nearest-neighbor rankings.
REVIEWED_SUITES = {AUDITED_SUITE_SHA256: "train",
                   "07ef72c5bd61ecb4e81f558ae341ee4bb0d78196fa75894c9b1d639f60bcd4fe": "val"}
SCHEMA_VERSION = "tsbpp-causal-time-indices-1"


def post_action_indices(raw_length):
    """Map query rows to source indices; history bounds are inclusive raw actions.

    Query row i observes source obs[i], predicts source action[i+1], and may
    access executed actions through i. A complete observed effect tuple for
    action j additionally needs obs[j-1], so action zero has no such tuple.
    The final observation is a separate full-prompt endpoint, never a future
    observation attached to an earlier query row.
    """
    if isinstance(raw_length, bool) or not isinstance(raw_length, Integral) or not 1 <= raw_length <= 1_000_000:
        raise ValueError("raw_length must be an integer in 1..1000000")
    obs = np.arange(raw_length - 1, dtype=np.int64)
    return {"obs_source_index": obs,
            "act_source_index": obs + 1,
            "history_end_index": obs.copy(),
            "action_has_stored_pre_obs": np.arange(raw_length) > 0,
            "terminal_obs_source_index": np.asarray(raw_length - 1, dtype=np.int64)}


def load_audited_episodes(suite_path):
    """Validate a fixed evidence allowlist, manifest identity and file stat."""
    suite_path = Path(suite_path)
    raw = suite_path.read_bytes()
    evidence_sha = hashlib.sha256(raw).hexdigest()
    if evidence_sha not in REVIEWED_SUITES:
        raise ValueError("Evidence suite is not the reviewed allowlist")
    suite = json.loads(raw)
    role = REVIEWED_SUITES[evidence_sha]
    if role not in ("train", "val") or suite["plan"].get("episode_role", "train") != role:
        raise ValueError("Evidence suite role differs from its explicit review")
    if suite["status"] != "completed_diagnostic_only":
        raise ValueError("Require a completed diagnostic suite")
    tasks = {task["task_uid"]: task for task in suite["plan"]["tasks"]}
    if len(tasks) != len(suite["plan"]["tasks"]):
        raise ValueError("Repeated task UID")
    for task in tasks.values():
        verify_task(task, role)
    selected = {episode["episode_uid"]: (task, episode)
                for task in tasks.values() for episode in task["episodes"]}
    runs = suite["runs"]
    if (len(runs) != len(selected) or len({run["episode_uid"] for run in runs}) != len(runs)
            or {run["episode_uid"] for run in runs} != set(selected)):
        raise ValueError("Completed replay UIDs differ from the fixed plan")
    episodes = []
    for run in runs:
        task, episode = selected[run["episode_uid"]]
        if run["role"] != role or episode["role"] != role or run["exit_code"] != 0:
            raise ValueError("Only the exact audited episode role is allowed")
        report_path = suite_path.parent / Path(run["output"]).name
        report_raw = report_path.read_bytes()
        if hashlib.sha256(report_raw).hexdigest() != run["report_sha256"]:
            raise ValueError("Replay report hash mismatch")
        report = json.loads(report_raw)
        if (report["status"] != "completed_diagnostic_only" or report["source_stat_unchanged"] is not True
                or report["source_path"] != task["canonical_path"] or report["demo"] != episode["demo_key"]
                or report["input_contract"]["demo_length"] != episode["length"]):
            raise ValueError("Replay report/source identity mismatch")
        stat = Path(task["canonical_path"]).stat()
        identity = report["source_stat_before"]
        if (stat.st_size, stat.st_mtime_ns) != (identity["size_bytes"], identity["mtime_ns"]):
            raise ValueError("Canonical source changed since the replay audit")
        episodes.append({"source_uid": episode["episode_uid"], "task_uid": task["task_uid"],
                         "split": role, "role": role, "canonical_source_split": "train",
                         "raw_length": episode["length"], "evidence_suite_sha256": evidence_sha,
                         "source_path": task["canonical_path"], "source_stat": identity,
                         "source_hash": task["manifest_sha256"], "source_hash_kind": "published_manifest_sha256",
                         "manifest_path": task["manifest_path"],
                         "canonical_sha256_recorded": task["canonical_sha256_recorded"],
                         "replay_report": str(report_path), "replay_report_sha256": run["report_sha256"]})
    return episodes


def write_sidecars(episodes, output_dir, *, evidence_suite_sha256):
    """Create a new bundle; publish its complete manifest after all arrays."""
    output_dir = Path(output_dir)
    if not episodes or len({e["source_uid"] for e in episodes}) != len(episodes):
        raise ValueError("Require distinct episode UIDs")
    if any(e["split"] not in ("train", "val") or e.get("role", e["split"]) != e["split"] for e in episodes):
        raise ValueError("Only explicit train/val roles are allowed; test is forbidden")
    evidence = ([evidence_suite_sha256] if isinstance(evidence_suite_sha256, str)
                else list(evidence_suite_sha256))
    if (not evidence or len(set(evidence)) != len(evidence)
            or any(not isinstance(value, str) or not value for value in evidence)
            or any(e.get("evidence_suite_sha256", evidence[0]) not in evidence for e in episodes)
            or len(evidence) > 1 and any("evidence_suite_sha256" not in e for e in episodes)):
        raise ValueError("Every mixed-bundle episode must identify its declared evidence suite")
    arrays = [post_action_indices(episode["raw_length"]) for episode in episodes]
    output_dir.mkdir(parents=True, exist_ok=False)
    entries = []
    for episode, indices in zip(episodes, arrays):
        name = "episode_" + hashlib.sha256(episode["source_uid"].encode()).hexdigest()[:20] + ".npz"
        path = output_dir / name
        with path.open("xb") as stream:
            np.savez_compressed(stream, **indices)
        entry = dict(episode, schema_version=SCHEMA_VERSION, time_convention="obs_after_action",
                     arrays_path=name, arrays_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                     query_count=episode["raw_length"] - 1,
                     terminal_obs_source_index=episode["raw_length"] - 1,
                     terminal_action_source_index=None, terminal_success=None,
                     effect_labels_generated=False, imitation_quality_verified=False)
        entries.append(entry)
    jsonl = output_dir / "episodes.jsonl"
    with jsonl.open("x") as stream:
        for entry in entries:
            stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
    manifest = {"schema_version": SCHEMA_VERSION, "status": "complete",
                "created_utc": datetime.now(timezone.utc).isoformat(), "command": sys.argv,
                "tool_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "role_counts": {role: sum(e["split"] == role for e in entries) for role in ("train", "val")},
                "episode_count": len(entries), "query_count": sum(e["query_count"] for e in entries),
                "episodes_jsonl": jsonl.name, "episodes_jsonl_sha256": hashlib.sha256(jsonl.read_bytes()).hexdigest(),
                "definitions": {
                    "query": "For source action k=1..T-1: obs_source_index=k-1; act_source_index=k; history_end_index=k-1.",
                    "history_end_index": "Inclusive raw action index of already executed actions; not an observed-success label.",
                    "complete_effect_history": "Only j>=1 has stored obs[j-1], action[j], obs[j]. At query k, require j<=k-1. Action zero has no stored pre-obs.",
                    "terminal": "Read real obs[T-1] separately for a complete reference prompt. No invented action; success unknown. Never expose that future endpoint to an earlier query.",
                    "timing": "Macro control-call ordering supported by source and sampled RGB/action replay, not exact physical sensor timestamps or full-state replay.",
                    "scope": "Pure temporal indices for reviewed UIDs only; not the full M13 semantic sidecar, not integrated into R0 or sampler."},
                "hdf5_array_payloads_read": False, "source_validation": "manifest SHA and unchanged source stat; no fresh full-HDF5 hash"}
    if len(evidence) == 1:
        manifest["evidence_suite_sha256"] = evidence[0]
    else:
        manifest["evidence_suite_sha256s"] = evidence
    # The new owned directory has no concurrent writer. Publishing last keeps
    # consumers from treating partial NPZ/JSONL output as a complete bundle.
    pending = output_dir / "manifest.pending.json"
    with pending.open("x") as stream:
        json.dump(manifest, stream, indent=2)
        stream.write("\n")
    pending.rename(output_dir / "manifest.json")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-suite", type=Path, required=True, action="append")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    episodes = [episode for path in args.evidence_suite for episode in load_audited_episodes(path)]
    evidence = [hashlib.sha256(path.read_bytes()).hexdigest() for path in args.evidence_suite]
    manifest = write_sidecars(episodes, args.out_dir, evidence_suite_sha256=evidence)
    print(json.dumps({"output_dir": str(args.out_dir), "episodes": manifest["episode_count"],
                      "queries": manifest["query_count"], "status": manifest["status"]}))


if __name__ == "__main__":
    main()
