"""Freeze the approved complete TEST prompt pools and audit their saved clock.

This produces pending evidence, not a usable R1 contract. Source signatures
must still be reviewed against generator/replay evidence. Read-only HDF5 access
is limited to model XML, metadata, states and joint observations; no labels,
normalizer fitting, RGB/action arrays, simulator or GPU are used.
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

import h5py

from tools.audits.audit_canonical_train_joint_time import audit_demo, expected_dt, identity, now, save_json
from tools.data.promote_causal_time_sidecar import episode_signature, json_line


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze_test_sources(plan_path, expected_plan_sha256, canonical_root):
    raw = Path(plan_path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_plan_sha256:
        raise ValueError("Approved plan hash differs")
    plan = json.loads(raw)
    planned = [item for item in plan["files"] if item["split"] == "test"]
    if not planned or len({item["task_uid"] for item in planned}) != len(planned):
        raise ValueError("Require a nonempty fixed TEST task set without duplicates")
    root = Path(canonical_root).resolve()
    snapshot = dict(schema_version="tsbpp-causal-eval-source-snapshot-1", split="test",
                    pool="full_source_prompt_pool", status="frozen_test_pool_only", started_utc=now(), plan_path=str(plan_path),
                    plan_sha256=expected_plan_sha256, files=[])
    for item in planned:
        relative = Path(item["relative_path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Canonical relative path leaves its root")
        source = root / relative
        manifest = source.with_name(source.name + ".manifest.json")
        if source.is_symlink() or manifest.is_symlink():
            raise ValueError("Symlinked TEST source/manifest is not accepted")
        before = identity(manifest)
        content = manifest.read_bytes()
        record = json.loads(content)
        episodes = record["episodes"]
        names = record["selection"]["source_demo_names"]
        if (identity(manifest) != before or record.get("status") != "success"
                or record.get("verified") is not True or record.get("canonical_published") is not True
                or record.get("split") != "test" or record["task_uid"] != item["task_uid"]
                or record["source_sha256"] != item["source_sha256"]
                or record["source"]["observed_sha256"] != item["source_sha256"]
                or record["source"]["revision"] != item["revision"]
                or Path(record["canonical_path"]).resolve() != source.resolve()
                or not episodes or any(e["role"] != "test" for e in episodes)
                or len(episodes) != record["selection"]["source_demo_count"]
                or len(set(names)) != len(episodes)
                or {e["demo_key"] for e in episodes} != set(names)
                or len({e["episode_uid"] for e in episodes}) != len(episodes)
                or record["selection"]["partitions"].get("train", [])
                or record["selection"]["partitions"].get("val", [])
                or set(record["selection"]["partitions"]["test"]) != set(names)
                or any(e["episode_uid"] != item["task_uid"] + "::" + e["demo_key"] for e in episodes)):
            raise ValueError("TEST manifest differs from its approved source or full prompt pool")
        if any(not e["demo_key"].startswith("demo_") or not e["demo_key"][5:].isdigit()
               or type(e["length"]) is not int or e["length"] < 2 for e in episodes):
            raise ValueError("Require numeric demo names and at least two real frames")
        episodes = sorted(episodes, key=lambda e: int(e["demo_key"][5:]))
        stat = identity(source)
        if stat["bytes"] != record["canonical"]["bytes"] or stat["bytes"] != record["output_bytes"]:
            raise ValueError("Published TEST source size differs")
        snapshot["files"].append(dict(task_uid=item["task_uid"], suite=item["suite"], split="test",
            source_directory=Path(item["path"]).parent.name, path=str(source),
            manifest_path=str(manifest), manifest_sha256=hashlib.sha256(content).hexdigest(),
            canonical_sha256_recorded=record["canonical"]["sha256"],
            source_revision=item["revision"], source_sha256=item["source_sha256"],
            source_stat=stat, episodes=episodes))
    snapshot.update(completed_utc=now(), task_count=len(planned),
                    episode_count=sum(len(item["episodes"]) for item in snapshot["files"]))
    return snapshot


def audit(plan_path, expected_plan_sha256, canonical_root, out):
    snapshot = freeze_test_sources(plan_path, expected_plan_sha256, canonical_root)
    out.mkdir(parents=True, exist_ok=False)
    save_json(out / "snapshot.json", snapshot)
    groups, rejected, counts = {}, [], Counter()
    with (out / "time_evidence.jsonl").open("x") as stream:
        for item in snapshot["files"]:
            source = Path(item["path"])
            if identity(source) != item["source_stat"] or sha(item["manifest_path"]) != item["manifest_sha256"]:
                raise ValueError("Source changed after TEST freeze")
            with h5py.File(source, "r") as handle:
                for episode in item["episodes"]:
                    row = dict(source_uid=episode["episode_uid"], task_uid=item["task_uid"],
                               role="test", raw_length=episode["length"], source_hash=item["manifest_sha256"])
                    try:
                        demo = handle["data"][episode["demo_key"]]
                        result, _ = audit_demo(demo, episode, expected_dt(handle))
                        signature, xml_sha = episode_signature(handle["data"], demo, item,
                                                               result["state_time"]["first"])
                        key = json_line(signature)
                        group = groups.setdefault(key, dict(group_index=len(groups), signature=signature,
                            representative_uid=episode["episode_uid"], task_uids=[], episode_count=0))
                        if item["task_uid"] not in group["task_uids"]:
                            group["task_uids"].append(item["task_uid"])
                        group["episode_count"] += 1
                        row.update(status="passed" if not result["issues"] else "rejected",
                            issues=result["issues"], layout_verified=True, layout=result["layout"],
                            model_xml_sha256=xml_sha, joint_alignment=result["plus_one_all_adjacent_pairs"],
                            state_time=result["state_time"], source_signature=signature,
                            pending_source_group_id=group["group_index"], macro_protocol_reviewed=False)
                        if signature["unclassified_asset_paths"]:
                            row["issues"].append("unclassified_asset_paths")
                            row["status"] = "rejected"
                        counts["joint_pairs"] += row["joint_alignment"]["pairs"]
                        counts["exact_joint_pairs"] += row["joint_alignment"]["exact_pairs"]
                    except Exception as exc:
                        row.update(status="rejected", error=type(exc).__name__ + ": " + str(exc))
                    counts[row["status"]] += 1
                    if row["status"] != "passed":
                        rejected.append(row["source_uid"])
                    stream.write(json_line(row) + "\n")
            if identity(source) != item["source_stat"] or sha(item["manifest_path"]) != item["manifest_sha256"]:
                raise ValueError("Source changed during TEST evidence read")
            stream.flush()
            print(json.dumps(dict(task_uid=item["task_uid"], episodes=len(item["episodes"]),
                                  status="test_clock_read_complete")), flush=True)
    save_json(out / "source_groups.json", dict(status="pending_independent_source_review",
        groups=list(groups.values()), per_uid_rgb_verified=False, macro_protocol_reviewed=False))
    result = dict(status="completed_pending_source_review", command=sys.argv, completed_utc=now(),
        task_count=snapshot["task_count"], episode_count=snapshot["episode_count"], counts=dict(counts),
        rejected_uids=rejected, source_group_count=len(groups), usable_causal_contract=False,
        snapshot_sha256=sha(out / "snapshot.json"), time_evidence_sha256=sha(out / "time_evidence.jsonl"),
        source_groups_sha256=sha(out / "source_groups.json"), tool_sha256=sha(__file__),
        source_validation="Manifest SHA and source size/mtime, recorded canonical SHA; no fresh full-file hash",
        evidence_scope="Full TEST prompt-pool lowdim/time audit only; no generator/replay approval inferred",
        rgb_action_payload_read=False, gpu_used=False, training_or_normalizer_fitting=False,
        semantic_labels_generated=False)
    save_json(out / "summary.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "canonical-root", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True, help="SHA256 of the previously approved plan")
    args = parser.parse_args()
    print(json.dumps(audit(args.plan, args.plan_sha256, args.canonical_root, args.out), indent=2))
