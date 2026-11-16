"""Publish pure TEST time indices only after separately pinned written review.

Completed replay is necessary, never sufficient. This tool does not decide a
macro ordering premise from RGB rankings/reward/done. It checks an explicit
review, complete fixed audit and all fourteen preselected replay reports, then
validates every output UID through the evaluation-only consumer before commit.
No TRAIN parser, canonical file, normalizer or semantic label is changed.
"""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_root), str(_root / "implementation")]


import argparse
import copy
import hashlib
import json
import math
from types import SimpleNamespace

import numpy as np

from tools.data.causal_time_sidecar import post_action_indices
from tools.evaluation.run_eval_time_replay import ANCHORS, parse_indices, read_audit, sha, verified, now

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "implementation"))
from tsbpp.causal_eval_replay import (EvalCausalReplayContract, SCHEMA_VERSION, REVIEW_SCHEMA,
    PURPOSE, EVIDENCE_TYPE, PROTOCOL_ASSUMPTION)
from tsbpp.causal_replay import _bundle_file
from tsbpp.source_stratum_contract import matching_strata


def encoded(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def write_new(path, raw):
    with Path(path).open("xb") as stream:
        stream.write(raw)


def review_signature(signature):
    """Express one exact group in the consumer's reviewed-set schema."""
    result = copy.deepcopy(signature)
    result["initial_state_clocks"] = [result.pop("initial_state_clock")]
    result["seed_and_abs_actions_present"] = [result["seed_and_abs_actions_present"]]
    return result


def fixed_uids(groups, rows):
    return [uid for index in sorted(groups) for uid in sorted(
        (uid for uid, (row, _) in rows.items() if row["pending_source_group_id"] == index),
        key=lambda uid: (hashlib.sha256(uid.encode()).hexdigest(), uid))[:2]]


def check_replay(suite_path, suite_sha256, summary_sha256, summary, groups, episodes, rows):
    suite_path = Path(suite_path)
    suite = json.loads(verified(suite_path, suite_sha256))
    if (suite.get("schema") != "tsbpp-eval-time-replay-suite-1"
            or suite.get("status") != "completed_diagnostic_only"
            or suite.get("usable_causal_contract") is not False
            or suite.get("semantic_labels_generated") is not False
            or suite.get("training_or_normalizer_fitting") is not False):
        raise ValueError("Require all fixed TEST replays completed as diagnostics, not approval")
    plan_raw = verified(suite["plan_path"], suite["plan_sha256"])
    plan = json.loads(plan_raw)
    if (suite["plan"] != plan or plan.get("schema") != "tsbpp-eval-time-replay-plan-1"
            or plan.get("split") != "test" or plan.get("group_count") != 7 or plan.get("episode_count") != 14
            or plan.get("audit_summary_sha256") != summary_sha256
            or plan.get("metadata_sha256") != {name: summary[key] for name, key in (
                ("snapshot.json", "snapshot_sha256"), ("time_evidence.jsonl", "time_evidence_sha256"),
                ("source_groups.json", "source_groups_sha256"))}
            or plan.get("anchors") != ANCHORS or plan.get("steps") != 2 or plan.get("settle_steps") != 0
            or plan.get("rgb") is not True or plan.get("action_rep") != "delta" or plan.get("control_hz") != 20):
        raise ValueError("Replay extent/audit differs from the pinned fixed TEST plan")
    expected = fixed_uids(groups, rows)
    if ([item["episode_uid"] for item in plan["selected"]] != expected
            or [run["episode_uid"] for run in suite["runs"]] != expected):
        raise ValueError("Replay must retain exactly the fourteen hash-selected UIDs in fixed order")
    reports = []
    for item, run in zip(plan["selected"], suite["runs"]):
        uid = item["episode_uid"]
        task, episode = episodes[uid]
        row, row_sha = rows[uid]
        if (item.get("role") != "test" or item.get("task_uid") != task["task_uid"]
                or item.get("demo_key") != episode["demo_key"] or item.get("raw_length") != episode["length"]
                or item.get("group_index") != row["pending_source_group_id"]
                or item.get("canonical_path") != task["path"] or item.get("manifest_path") != task["manifest_path"]
                or item.get("manifest_sha256") != task["manifest_sha256"]
                or item.get("canonical_sha256_recorded") != task["canonical_sha256_recorded"]
                or item.get("source_stat") != task["source_stat"] or item.get("source_signature") != row["source_signature"]
                or item.get("time_evidence_sha256") != row_sha or item.get("model_xml_sha256") != row["model_xml_sha256"]
                or item.get("anchors") != parse_indices(ANCHORS, episode["length"])
                or len(item["anchors"]) != 6
                or run.get("role") != "test" or run.get("group_index") != item["group_index"]
                or run.get("status") != "completed_diagnostic_only" or run.get("exit_code") != 0):
            raise ValueError("Replay identity/source differs from the fixed TEST audit")
        report_path = suite_path.parent / Path(run["output"]).name
        raw = verified(report_path, run["report_sha256"])
        result = json.loads(raw)
        contract = result["input_contract"]
        if (result.get("schema_version") != "tsbpp-libero-alignment-probe-1"
                or result.get("status") != "completed_diagnostic_only" or result.get("source_stat_unchanged") is not True
                or result.get("time_contract_verified") is not False
                or result.get("source_path") != task["path"] or result.get("demo") != episode["demo_key"]
                or result.get("bddl_path") != item["bddl_path"] or result.get("bddl_sha256") != item["bddl_sha256"]
                or result.get("script_sha256") != plan["probe_sha256"]
                or result.get("source_stat_before") != {"size_bytes": task["source_stat"]["bytes"], "mtime_ns": task["source_stat"]["mtime_ns"]}
                or contract.get("demo_length") != episode["length"] or contract.get("action_key") != "actions"
                or contract.get("control_hz") != 20 or contract.get("stored_xml_sha256") != row["model_xml_sha256"]
                or contract.get("anchors") != item["anchors"]
                or [w["anchor"] for w in result["windows"]] != item["anchors"]
                or any(w["settle_steps"] != 0 or [s["action_index"] for s in w["steps"]] !=
                       list(range(w["anchor"], min(w["anchor"] + 2, episode["length"]))) for w in result["windows"])):
            raise ValueError("Probe report does not match its full fixed source/extent")
        # Both cameras and all valid offsets must exist; ties/disagreement are
        # retained and never used here as an automatic accept/reject threshold.
        for window in result["windows"]:
            for step in window["steps"]:
                for timing in ("before_vs_source", "after_vs_source"):
                    offsets = {str(i) for i in (-1, 0, 1) if 0 <= step["action_index"] + i < episode["length"]}
                    if set(step[timing]) != offsets:
                        raise ValueError("Probe omitted a valid offset comparison")
                    for offset, comparison in step[timing].items():
                        if comparison["source_index"] != step["action_index"] + int(offset):
                            raise ValueError("Probe comparison source index differs")
                        for camera in ("agentview_rgb", "eye_in_hand_rgb"):
                            if not {"raw", "vertical_flip_diagnostic"} <= comparison["errors"][camera].keys():
                                raise ValueError("Probe omitted a raw/flip RGB comparison")
                            for variant in ("raw", "vertical_flip_diagnostic"):
                                error = comparison["errors"][camera][variant]
                                if (error.get("comparable") is not True or not isinstance(error.get("mae"), (int, float))
                                        or not math.isfinite(error["mae"]) or error["mae"] < 0):
                                    raise ValueError("Probe has no finite comparable RGB diagnostic")
        reports.append((report_path, raw))
    return suite, plan_raw, reports


def check_review(path, digest, summary_sha256, summary, groups, suite_sha256, plan_sha256):
    path = Path(path)
    raw = verified(path, digest)
    review = json.loads(raw)
    if (review.get("schema_version") != REVIEW_SCHEMA or review.get("status") != "reviewed"
            or review.get("source_snapshot_sha256") != summary["snapshot_sha256"]
            or review.get("audit_summary_sha256") != summary_sha256
            or review.get("replay_suite_sha256") != suite_sha256 or review.get("replay_plan_sha256") != plan_sha256
            or review.get("protocol_assumption") != PROTOCOL_ASSUMPTION
            or review.get("per_uid_rgb_verified") is not False or review.get("semantic_labels_generated") is not False
            or not isinstance(review.get("review_method"), str) or not review["review_method"].strip()
            or not isinstance(review.get("reviewed_utc"), str) or not review["reviewed_utc"].strip()):
        raise ValueError("Require explicit pinned written source review; completed replay alone is insufficient")
    strata = review["metadata_strata"]
    if len(strata) != 7 or {g["group_index"] for g in strata} != set(groups):
        raise ValueError("Written review must address all seven exact source groups")
    evidence_files = {}
    for group in strata:
        original = groups[group["group_index"]]
        if (group.get("source_signature") != original["signature"]
                or group.get("signature") != review_signature(original["signature"])
                or group.get("macro_post_action_supported") is not True
                or not isinstance(group.get("review_conclusion"), str) or not group["review_conclusion"].strip()
                or set(group.get("reviewed_task_uids", [])) != set(original["task_uids"])
                or len(group.get("reviewed_task_uids", [])) != len(original["task_uids"])
                or not group.get("evidence_files")):
            raise ValueError("Each unchanged TEST source group needs an explicit written macro-protocol conclusion")
        for evidence in group["evidence_files"]:
            name = evidence["file"]
            source = _bundle_file(path.parent, name)
            if source.suffix not in {".md", ".json", ".jsonl", ".txt"} or source.stat().st_size > 16 * 1024 * 1024:
                raise ValueError("Review evidence must be a small text/JSON receipt, never canonical data")
            content = verified(source, evidence["sha256"])
            if not content.strip() or (name in evidence_files and evidence_files[name] != content):
                raise ValueError("Empty/conflicting source-review evidence")
            evidence_files[name] = content
    return raw, review, evidence_files


def publish(metadata_dir, audit_summary_sha256, reviewed_sources, reviewed_sources_sha256,
            replay_suite, replay_suite_sha256, out_dir):
    out = Path(out_dir)
    if out.exists():
        raise FileExistsError("Never overwrite an existing time-contract directory")
    metadata_dir = Path(metadata_dir)
    summary, snapshot, groups, episodes, rows = read_audit(metadata_dir, audit_summary_sha256)
    suite, plan_raw, reports = check_replay(replay_suite, replay_suite_sha256, audit_summary_sha256,
                                          summary, groups, episodes, rows)
    review_raw, review, evidence_files = check_review(reviewed_sources, reviewed_sources_sha256,
        audit_summary_sha256, summary, groups, replay_suite_sha256, suite["plan_sha256"])
    reserved = {"snapshot.json", "reviewed_sources.json", "time_evidence.jsonl", "episodes.jsonl",
        "raw_time_evidence.jsonl", "source_groups.json", "audit_summary.json", "replay_suite.json", "replay_plan.json",
        "manifest.pending.json", "manifest.json", "validation.json"} | {f"replay_{i:02d}.json" for i in range(14)}
    if any(name in reserved or name.startswith("episode_") for name in evidence_files):
        raise ValueError("Review receipt filename collides with a generated bundle member")
    out.mkdir(parents=True, exist_ok=False)
    for name, raw in evidence_files.items():
        write_new(out / name, raw)
    for name, target in (("summary.json", "audit_summary.json"), ("snapshot.json", "snapshot.json"),
                         ("source_groups.json", "source_groups.json"), ("time_evidence.jsonl", "raw_time_evidence.jsonl")):
        expected = audit_summary_sha256 if name == "summary.json" else summary[{
            "snapshot.json": "snapshot_sha256", "source_groups.json": "source_groups_sha256",
            "time_evidence.jsonl": "time_evidence_sha256"}[name]]
        write_new(out / target, verified(metadata_dir / name, expected))
    write_new(out / "reviewed_sources.json", review_raw)
    write_new(out / "replay_suite.json", verified(replay_suite, replay_suite_sha256))
    write_new(out / "replay_plan.json", plan_raw)
    for i, (_, raw) in enumerate(reports):
        write_new(out / f"replay_{i:02d}.json", raw)
    query_count = 0
    with (out / "time_evidence.jsonl").open("xb") as evidence_stream, (out / "episodes.jsonl").open("xb") as episode_stream:
        for uid, (original, original_sha) in rows.items():
            task, episode = episodes[uid]
            matches = matching_strata(original["source_signature"], review)
            if matches != [original["pending_source_group_id"]]:
                raise ValueError("Review does not preserve exactly the original TEST source groups")
            row = copy.deepcopy(original)
            row.update(matching_stratum_ids=matches, source_stratum_id=matches[0], macro_protocol_reviewed=True,
                original_time_evidence_row_sha256=original_sha, original_audit_summary_sha256=audit_summary_sha256,
                source_review_sha256=reviewed_sources_sha256,
                macro_review_scope="Explicit reviewed source-group premise, not per-UID RGB verification")
            line = encoded(row)
            evidence_stream.write(line + b"\n")
            name = "episode_" + hashlib.sha256(uid.encode()).hexdigest() + ".npz"
            with (out / name).open("xb") as stream:
                np.savez_compressed(stream, **post_action_indices(episode["length"]))
            stat, length = task["source_stat"], episode["length"]
            entry = dict(schema_version=SCHEMA_VERSION, time_convention="obs_after_action", source_uid=uid,
                task_uid=task["task_uid"], split="test", role="test", canonical_source_split="test", raw_length=length,
                source_path=task["path"], source_stat=dict(size_bytes=stat["bytes"], mtime_ns=stat["mtime_ns"]),
                source_hash=task["manifest_sha256"], source_hash_kind="published_manifest_sha256",
                manifest_path=task["manifest_path"], canonical_sha256_recorded=task["canonical_sha256_recorded"],
                evidence_type=EVIDENCE_TYPE, per_uid_rgb_verified=False,
                time_evidence_sha256=hashlib.sha256(line).hexdigest(), source_stratum_id=matches[0],
                arrays_path=name, arrays_sha256=sha(out / name), query_count=length - 1,
                terminal_obs_source_index=length - 1, terminal_action_source_index=None, terminal_success=None,
                effect_labels_generated=False, imitation_quality_verified=False)
            episode_stream.write(encoded(entry) + b"\n")
            query_count += length - 1
    manifest = dict(schema_version=SCHEMA_VERSION, purpose=PURPOSE, status="complete", created_utc=now(), command=sys.argv,
        evidence_type=EVIDENCE_TYPE, time_convention="obs_after_action", protocol_assumption=PROTOCOL_ASSUMPTION,
        per_uid_rgb_verified=False, semantic_labels_generated=False, task_count=20, episode_count=1000, query_count=query_count,
        source_snapshot_file="snapshot.json", source_snapshot_sha256=sha(out / "snapshot.json"),
        reviewed_sources_file="reviewed_sources.json", reviewed_sources_sha256=reviewed_sources_sha256,
        time_evidence_jsonl="time_evidence.jsonl", time_evidence_jsonl_sha256=sha(out / "time_evidence.jsonl"),
        episodes_jsonl="episodes.jsonl", episodes_jsonl_sha256=sha(out / "episodes.jsonl"),
        raw_audit_file="raw_time_evidence.jsonl", raw_audit_sha256=summary["time_evidence_sha256"],
        audit_summary_sha256=audit_summary_sha256, replay_suite_sha256=replay_suite_sha256,
        replay_plan_sha256=suite["plan_sha256"], tool_sha256=sha(__file__), normalizer_or_labels_fit=False)
    pending = out / "manifest.pending.json"
    write_new(pending, encoded(manifest) + b"\n")
    try:
        contract = EvalCausalReplayContract(pending, expected_sha256=sha(pending))
        for task in snapshot["files"]:
            refs = [SimpleNamespace(path=task["path"], task_uid=task["task_uid"], **episode)
                    for episode in sorted(task["episodes"], key=lambda e: int(e["demo_key"][5:]))]
            contract.validate_task_episodes(refs)
        validation = dict(status="all_test_uids_validated", completed_utc=now(), task_count=20, episode_count=1000,
            manifest_sha256=sha(pending), consumer_sha256=sha(Path(sys.modules[EvalCausalReplayContract.__module__].__file__)),
            canonical_sha256_verified=True, gpu_used=False, rgb_decoded=False, semantic_labels_generated=False)
        write_new(out / "validation.json", encoded(validation) + b"\n")
    except Exception as exc:
        # Keep diagnostics, but a failed candidate must not resemble a published
        # complete manifest even if somebody explicitly opens the pending path.
        failed = dict(manifest, status="validation_failed", error=f"{type(exc).__name__}: {exc}")
        pending.write_bytes(encoded(failed) + b"\n")
        raise
    pending.rename(out / "manifest.json")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("metadata-dir", "reviewed-sources", "replay-suite", "out-dir"):
        parser.add_argument("--" + name, required=True, type=Path)
    for name in ("audit-summary-sha256", "reviewed-sources-sha256", "replay-suite-sha256"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args(argv)
    publish(args.metadata_dir, args.audit_summary_sha256, args.reviewed_sources, args.reviewed_sources_sha256,
            args.replay_suite, args.replay_suite_sha256, args.out_dir)
    print(json.dumps(dict(status="published_eval_only_time_contract", manifest=str(args.out_dir / "manifest.json"),
                         sha256=sha(args.out_dir / "manifest.json"), tasks=20, episodes=1000, gpu_used=False)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
