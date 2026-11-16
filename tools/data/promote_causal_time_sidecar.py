"""Freeze one published TRAIN pool and explicitly apply reviewed source strata.

Read train/val joint/state arrays and XML metadata only. No RGB/action payloads,
test tasks, training, normalizer fitting, labels, downloads or source writes.
Whole-task rejection preserves the plan's published train / val quota (default 20 / 5).
"""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_root), str(_root / "implementation")]

import argparse
from collections import Counter
import hashlib
import json
import xml.etree.ElementTree as ET

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "implementation"))
from tsbpp.source_stratum_contract import EVIDENCE_TYPE, PROTOCOL_ASSUMPTION, matching_strata, check_lowdim_evidence
from tools.audits.audit_canonical_train_joint_time import (audit_demo, expected_dt, freeze_train_sources, identity, now,
                                              plan_role_quotas, save_json)
from tools.data.causal_time_sidecar import post_action_indices, SCHEMA_VERSION


REVIEWED_STRATA_SHA256 = "499a47163d655611db7ae36ed1e2393373fbcca114679714355239b4e13c246c"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_line(record):
    return json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def text(value):
    return value.decode() if isinstance(value, bytes) else str(value)


def freeze_roles(plan_path, canonical_root):
    plan = json.loads(plan_path.read_text())
    quotas = plan_role_quotas(plan)
    total = sum(quotas.values())
    snapshot = freeze_train_sources(plan_path, canonical_root)
    accepted = []
    for item in snapshot["files"]:
        try:
            path = Path(item["manifest_path"])
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != item["manifest_sha256"]:
                raise ValueError("Manifest changed during role freeze")
            record = json.loads(raw)
            episodes = record["episodes"]
            if (record.get("canonical_published") is not True
                    or Path(record["canonical_path"]).resolve() != Path(item["path"]).resolve()
                    or dict(Counter(e["role"] for e in episodes)) != quotas
                    or len({e["episode_uid"] for e in episodes}) != total
                    or len({e["demo_key"] for e in episodes}) != total
                    or record["selection"]["partitions"].get("test", [])
                    or any(e["episode_uid"] != item["task_uid"] + "::" + e["demo_key"] for e in episodes)):
                raise ValueError("Published canonical identity or exact train/val roles differ")
            for role in ("train", "val"):
                if sorted(e["demo_key"] for e in episodes if e["role"] == role) != sorted(record["selection"]["partitions"].get(role, [])):
                    raise ValueError("Published role partition differs from episode records")
            item.update(split="train", episodes=episodes)
            accepted.append(item)
        except Exception as exc:
            snapshot["rejected"].append({"manifest": item["manifest_path"], "error": f"{type(exc).__name__}: {exc}"})
    snapshot["files"] = accepted
    snapshot["episode_role_quotas"] = {"train": plan["train_demos_per_task"], "val": plan["validation_demos_per_task"]}
    snapshot["role_freeze_completed_utc"] = now()
    return snapshot


def episode_signature(data, demo, item, first_time):
    env = json.loads(text(data.attrs["env_args"]))
    xml_text = text(demo.attrs["model_file"])
    prefixes, unknown = set(), set()
    for node in ET.fromstring(xml_text).iter():
        file = node.get("file", "")
        if node.tag not in ("mesh", "texture") or not file:
            continue
        for marker in ("/libero/libero/assets/", "/chiliocosm/assets/"):
            if marker in file:
                prefixes.add(file.split(marker, 1)[0] + marker)
                break
        else:
            if "/robosuite/models/assets/" not in file:
                unknown.add(file)
    return {"source_directory": item["source_directory"],
            "stored_bddl_parent": str(Path(text(data.attrs.get("bddl_file_name", ""))).parent),
            "env_bddl_parent": str(Path(env.get("env_kwargs", {}).get("bddl_file_name", env.get("bddl_file", ""))).parent),
            "initial_state_clock": round(first_time, 8),
            "seed_and_abs_actions_present": ["seed" in demo.attrs, "abs_actions" in demo],
            "libero_xml_asset_prefixes": sorted(prefixes), "unclassified_asset_paths": sorted(unknown),
            "control_hz": env.get("env_kwargs", {}).get("control_freq")}, hashlib.sha256(xml_text.encode()).hexdigest()


def audit_task(item, reviewed):
    path, manifest = Path(item["path"]), Path(item["manifest_path"])
    if identity(path) != item["source_stat"] or sha(manifest) != item["manifest_sha256"]:
        raise ValueError("Source or manifest changed since the frozen snapshot")
    rows = []
    with h5py.File(path, "r") as handle:
        dt = expected_dt(handle)
        for episode in item["episodes"]:
            row = {"source_uid": episode["episode_uid"], "task_uid": item["task_uid"],
                   "role": episode["role"], "raw_length": episode["length"], "source_hash": item["manifest_sha256"]}
            try:
                if episode["role"] not in ("train", "val"):
                    raise ValueError("Test or unknown episode role is forbidden")
                demo = handle["data"][episode["demo_key"]]
                result, _ = audit_demo(demo, episode, dt)
                signature, xml_sha = episode_signature(handle["data"], demo, item, result["state_time"]["first"])
                matches = matching_strata(signature, reviewed)
                row.update(status="passed", issues=result["issues"], layout_verified=True,
                           layout=result["layout"], model_xml_sha256=xml_sha,
                           joint_alignment=result["plus_one_all_adjacent_pairs"], state_time=result["state_time"],
                           source_signature=signature, matching_stratum_ids=matches,
                           source_stratum_id=matches[0] if matches else None)
                check_lowdim_evidence(row, episode["length"])
                if not matches:
                    raise ValueError("Unknown saved-source signature; no protocol promotion")
            except Exception as exc:
                row.update(status="rejected", error=f"{type(exc).__name__}: {exc}")
            rows.append(row)
    if identity(path) != item["source_stat"] or sha(manifest) != item["manifest_sha256"]:
        raise ValueError("Source or manifest changed during read-only audit")
    return rows


def write_episode(item, row, out, evidence_stream, episodes_stream):
    encoded = json_line(row)
    evidence_stream.write(encoded + "\n")
    name = "episode_" + hashlib.sha256(row["source_uid"].encode()).hexdigest()[:20] + ".npz"
    with (out / name).open("xb") as stream:
        np.savez_compressed(stream, **post_action_indices(row["raw_length"]))
    stat = item["source_stat"]
    entry = {"schema_version": SCHEMA_VERSION, "time_convention": "obs_after_action",
             "source_uid": row["source_uid"], "task_uid": row["task_uid"], "split": row["role"], "role": row["role"],
             "canonical_source_split": "train", "raw_length": row["raw_length"], "source_path": item["path"],
             "source_stat": {"size_bytes": stat["bytes"], "mtime_ns": stat["mtime_ns"]},
             "source_hash": item["manifest_sha256"], "source_hash_kind": "published_manifest_sha256",
             "manifest_path": item["manifest_path"], "canonical_sha256_recorded": item["canonical_sha256_recorded"],
             "evidence_type": EVIDENCE_TYPE, "per_uid_rgb_verified": False,
             "time_evidence_sha256": hashlib.sha256(encoded.encode()).hexdigest(), "source_stratum_id": row["source_stratum_id"],
             "arrays_path": name, "arrays_sha256": sha(out / name), "query_count": row["raw_length"] - 1,
             "terminal_obs_source_index": row["raw_length"] - 1, "terminal_action_source_index": None,
             "terminal_success": None, "effect_labels_generated": False, "imitation_quality_verified": False}
    episodes_stream.write(json_line(entry) + "\n")


def generate(plan_path, canonical_root, reviewed_path, out, *, expected_reviewed_sha256=REVIEWED_STRATA_SHA256):
    raw = reviewed_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_reviewed_sha256:
        raise ValueError("Source-stratum reference is not the reviewed evidence")
    reviewed = json.loads(raw)
    if len(reviewed["metadata_strata"]) != 13 or reviewed["claims"]["macro_post_action_support_for_replayed_uids"] is not True:
        raise ValueError("Require the thirteen reviewed strata and their macro-order evidence")
    out.mkdir(parents=True, exist_ok=False)
    snapshot = freeze_roles(plan_path, canonical_root)
    save_json(out / "snapshot.json", snapshot)
    with (out / "reviewed_strata.json").open("xb") as stream:
        stream.write(raw)
    report = {"started_utc": now(), "frozen_train_tasks": len(snapshot["files"]),
              "planned_train_tasks": snapshot["planned_train_files"], "unpublished_train_tasks": snapshot["unpublished_at_start"],
              "snapshot_rejected": snapshot["rejected"], "accepted_tasks": [], "rejected_tasks": [],
              "role_counts": Counter(), "query_count": 0, "exact_joint_pairs": Counter(), "stratum_role_counts": Counter()}
    quotas = snapshot["episode_role_quotas"]
    print(f"FROZEN {len(snapshot['files'])} TRAIN files; {quotas['train']} train + {quotas['val']} val each", flush=True)
    with (out / "time_evidence.jsonl").open("x") as evidence_stream, (out / "episodes.jsonl").open("x") as episodes_stream, (out / "rejected_evidence.jsonl").open("x") as rejected_stream:
        for index, item in enumerate(snapshot["files"]):
            try:
                rows = audit_task(item, reviewed)
                rejected = [row for row in rows if row["status"] != "passed"]
                if rejected:
                    for row in rows:
                        rejected_stream.write(json_line(row) + "\n")
                    raise ValueError(f"{len(rejected)} episode(s) failed; whole task excluded to preserve the train/val roles")
            except (ValueError, KeyError, OSError) as exc:
                report["rejected_tasks"].append({"task_uid": item["task_uid"], "error": f"{type(exc).__name__}: {exc}"})
                continue
            # Publication failures are fatal: never continue after a partial
            # task write and advertise an incomplete role quota as complete.
            for row in rows:
                write_episode(item, row, out, evidence_stream, episodes_stream)
                report["role_counts"][row["role"]] += 1
                report["query_count"] += row["raw_length"] - 1
                report["exact_joint_pairs"][row["role"]] += row["joint_alignment"]["exact_pairs"]
                report["stratum_role_counts"][str(row["source_stratum_id"]) + "/" + row["role"]] += 1
            report["accepted_tasks"].append(item["task_uid"])
            if (index + 1) % 25 == 0:
                print(f"AUDITED {index+1}/{len(snapshot['files'])}; accepted={len(report['accepted_tasks'])}, rejected={len(report['rejected_tasks'])}", flush=True)
    report["finished_utc"] = now()
    save_json(out / "audit_summary.json", report)
    if not report["accepted_tasks"]:
        raise ValueError("No complete task passed; retained audit only, no usable sidecar manifest")
    for item in snapshot["files"]:
        if item["task_uid"] in report["accepted_tasks"]:
            if identity(Path(item["path"])) != item["source_stat"] or sha(item["manifest_path"]) != item["manifest_sha256"]:
                raise ValueError("An admitted source changed before publication; no complete manifest published")
    manifest = {"schema_version": SCHEMA_VERSION, "status": "complete", "created_utc": now(), "command": sys.argv,
                "tool_sha256": sha(__file__), "evidence_type": EVIDENCE_TYPE, "protocol_assumption": PROTOCOL_ASSUMPTION,
                "per_uid_rgb_verified": False, "semantic_labels_generated": False,
                "episode_count": sum(report["role_counts"].values()), "query_count": report["query_count"],
                "role_counts": report["role_counts"], "task_count": len(report["accepted_tasks"]),
                "episodes_jsonl": "episodes.jsonl", "episodes_jsonl_sha256": sha(out / "episodes.jsonl"),
                "time_evidence_jsonl": "time_evidence.jsonl", "time_evidence_jsonl_sha256": sha(out / "time_evidence.jsonl"),
                "reviewed_strata_file": "reviewed_strata.json", "reviewed_strata_sha256": expected_reviewed_sha256,
                "source_snapshot_file": "snapshot.json", "source_snapshot_sha256": sha(out / "snapshot.json"),
                "audit_summary_file": "audit_summary.json", "audit_summary_sha256": sha(out / "audit_summary.json"),
                "source_validation": "Exact published manifest SHA and unchanged size/mtime; recorded canonical SHA, no fresh full-HDF5 hash.",
                "definitions": {"query": "k=1..T-1: obs=k-1, action=k, inclusive raw history_end=k-1",
                                "terminal": "Real obs[T-1] separately; no invented action, success unknown, never leaked to earlier query.",
                                "first_action": "action[0] has no archived pre-observation; not a complete observed effect tuple."},
                "read_scope": "Only frozen TRAIN-file train/val joint/state arrays and source/XML metadata; no RGB/action payload or test tasks.",
                "normalizer_or_labels_fit": False, "existing_35uid_bundle_modified": False}
    save_json(out / "manifest.pending.json", manifest)
    (out / "manifest.pending.json").rename(out / "manifest.json")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--canonical-root", required=True, type=Path)
    parser.add_argument("--reviewed-strata", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    manifest = generate(args.plan, args.canonical_root, args.reviewed_strata, args.out_dir)
    print(json.dumps({"manifest": str(args.out_dir / "manifest.json"), "sha256": sha(args.out_dir / "manifest.json"),
                      "tasks": manifest["task_count"], "roles": manifest["role_counts"], "queries": manifest["query_count"]}))


if __name__ == "__main__":
    main()
