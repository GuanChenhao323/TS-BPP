"""Read-only duplicate evidence audit; never opens canonical HDF5 payloads.

Array identities rely on previously verified converter manifests. Equality is
exact equality of complete arrays, not a detector for crops, retiming, partial
trajectories, approximate replay, or semantic equivalence of different BDDL.
"""
from __future__ import annotations

import sys
from pathlib import Path


import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import re


CORE_FIELDS = ("actions", "states", "obs/ee_pos", "obs/ee_ori",
               "obs/gripper_states", "obs/joint_states")
TIERS = {"all_stored_arrays": None, "dynamics_core": CORE_FIELDS,
         "actions_robot_proprio": tuple(field for field in CORE_FIELDS if field != "states"),
         "actions_states": ("actions", "states"), "actions_only_candidate": ("actions",)}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False).encode()).hexdigest()


def sha256_bytes(value):
    return hashlib.sha256(value).hexdigest()


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def write_new(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


def parse_bddl(text):
    """Conservative S-expression parse: remove comments/spacing, retain order."""
    tokens = re.findall(r'"(?:\\.|[^"\\])*"|;[^\n]*|[()]|[^\s();"]+', text)
    stack, roots = [], []
    for token in tokens:
        if token.startswith(";"):
            continue
        if token == "(":
            item = []
            (stack[-1] if stack else roots).append(item)
            stack.append(item)
        elif token == ")":
            if not stack:
                raise ValueError("Unbalanced BDDL parentheses")
            stack.pop()
        else:
            (stack[-1] if stack else roots).append(token)
    if stack or len(roots) != 1 or not isinstance(roots[0], list):
        raise ValueError("Expected one complete BDDL S-expression")
    return roots[0]


def bddl_fingerprints(text):
    tree = parse_bddl(text)
    if not tree or tree[0] != "define":
        raise ValueError("Expected BDDL define form")
    task_tree = []
    for child in tree:
        if isinstance(child, list) and child and child[0] == ":language":
            continue
        if isinstance(child, list) and child and child[0] == "problem":
            child = ["problem"]
        task_tree.append(child)
    return {"normalized_full_sha256": digest(tree),
            "normalized_task_definition_sha256": digest(task_tree)}


def build_bddl_table(plan_path, inventory_path, bddl_root):
    plan_raw, inventory_raw = plan_path.read_bytes(), inventory_path.read_bytes()
    plan, inventory = json.loads(plan_raw), json.loads(inventory_raw)
    records = {(repo["repo"], item["path"]): (repo["revision"], item)
               for repo in inventory for item in repo["files"]}
    rows = []
    for task in plan["files"]:
        source_path = Path(task["path"])
        relative = Path(source_path.parts[1]) / source_path.name.removesuffix("_demo.hdf5")
        relative = relative.with_name(relative.name + ".bddl")
        path = bddl_root / relative
        row = {"task_uid": task["task_uid"], "suite": task["suite"],
               "split": task["split"], "local_path": str(path.resolve()),
               "repo": task["repo"], "revision": task["revision"],
               "source_directory": source_path.parts[1]}
        try:
            raw = path.read_bytes()
            revision, item = records[(task["repo"], "bddl_files/" + relative.as_posix())]
            blob_sha = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
            row.update(local_sha256=sha256_bytes(raw), local_git_blob_oid=blob_sha,
                       inventory_git_blob_oid=item["oid"], inventory_revision=revision,
                       verified_against_inventory=(blob_sha == item["oid"] and revision == task["revision"]))
            row.update(bddl_fingerprints(raw.decode()))
        except (OSError, KeyError, UnicodeError, ValueError) as exc:
            row["error"] = str(exc)
        rows.append(row)
    return {"created_utc": utc_now(), "plan_sha256": sha256_bytes(plan_raw),
            "inventory_sha256": sha256_bytes(inventory_raw),
            "normalization": "Parse S-expressions; strip whitespace/comments only. Task-definition variant also removes top-level language and problem name. Preserve all numbers, symbols, list order, physical/init/goal definitions.",
            "rows": rows}


def freeze_manifests(root):
    """Freeze paths first. Files published after this enumeration are excluded."""
    started = utc_now()
    paths = sorted(root.rglob("*.manifest.json"))
    rows, manifests, failures = [], [], []
    for path in paths:
        try:
            before = path.stat()
            raw = path.read_bytes()
            after = path.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise ValueError("Manifest changed while reading")
            manifest = json.loads(raw)
            receipt = {"path": str(path.resolve()), "sha256": sha256_bytes(raw),
                       "bytes": len(raw), "mtime_ns": after.st_mtime_ns,
                       "task_uid": manifest.get("task_uid"),
                       "canonical_sha256_recorded": manifest.get("canonical", {}).get("sha256")}
            rows.append(receipt)
            manifests.append((receipt, manifest))
        except (OSError, ValueError) as exc:
            failures.append({"path": str(path), "error": str(exc)})
    snapshot = {"started_utc": started, "completed_utc": utc_now(),
                "manifest_root": str(root.resolve()), "enumerated_path_count": len(paths),
                "enumerated_paths_sha256": digest([str(path.resolve()) for path in paths]),
                "manifests": rows, "failures": failures}
    return snapshot, manifests


def check_snapshot_stable(snapshot):
    changes = []
    for receipt in snapshot["manifests"]:
        try:
            if sha256_bytes(Path(receipt["path"]).read_bytes()) != receipt["sha256"]:
                changes.append({"path": receipt["path"], "error": "SHA256 changed after freeze"})
        except OSError as exc:
            changes.append({"path": receipt["path"], "error": str(exc)})
    return changes


def read_frozen_snapshot(path):
    """Reanalyze only a prior frozen path list, with the same manifest bytes."""
    snapshot = json.loads(path.read_bytes())
    manifests = []
    for receipt in snapshot["manifests"]:
        raw = Path(receipt["path"]).read_bytes()
        if sha256_bytes(raw) != receipt["sha256"]:
            raise ValueError("Frozen manifest no longer matches: " + receipt["path"])
        manifests.append((receipt, json.loads(raw)))
    return snapshot, manifests


def episode_fingerprint(arrays, length, fields):
    fields = sorted(arrays) if fields is None else sorted(fields)
    if not fields or any(field not in arrays for field in fields):
        return None
    payload = []
    for field in fields:
        array = arrays[field]
        sha = array.get("canonical_sha256")
        shape = array.get("shape")
        if (array.get("bitwise_verified") is not True or not isinstance(sha, str)
                or not re.fullmatch("[0-9a-f]{64}", sha)
                or array.get("source_sha256") != sha
                or not isinstance(shape, list) or not shape or shape[0] != length
                or not isinstance(array.get("dtype"), str)):
            return None
        payload.append([field, shape, array["dtype"], sha])
    return digest([length, payload])


def duplicate_groups(grouped):
    result = []
    for fingerprint, members in sorted(grouped.items()):
        if len(members) < 2:
            continue
        result.append({"fingerprint": fingerprint, "member_count": len(members),
                       "roles": sorted({m.get("role", m.get("split")) for m in members}),
                       "cross_role": len({m.get("role", m.get("split")) for m in members}) > 1,
                       "cross_task": len({m["task_uid"] for m in members}) > 1,
                       "cross_source_directory": len({m["source_directory"] for m in members}) > 1,
                       "members": members})
    return result


def group_summary(groups):
    return {"groups": len(groups), "episode_or_task_members": sum(g["member_count"] for g in groups),
            **{key + "_groups": sum(g[key] for g in groups)
               for key in ("cross_role", "cross_task", "cross_source_directory")}}


def audit(manifests, plan, bddl_table):
    planned = {task["task_uid"]: task for task in plan["files"]}
    seen, invalid, duplicate_receipts = {}, [], []
    for receipt, manifest in manifests:
        uid = manifest.get("task_uid")
        try:
            if not (manifest.get("status") == "success" and manifest.get("verified") is True
                    and manifest.get("canonical_published") is True):
                raise ValueError("Manifest is not successfully verified and published")
            task = planned[uid]
            if manifest.get("split") != task["split"]:
                raise ValueError("Manifest split differs from plan")
            source = manifest.get("source", {})
            if (source.get("observed_sha256") != task["source_sha256"]
                    or source.get("expected_sha256") != task["source_sha256"]
                    or source.get("revision") != task["revision"]):
                raise ValueError("Manifest source verification differs from pinned plan")
            semantic_identity = digest({key: manifest.get(key) for key in
                                        ("task_uid", "split", "episodes", "arrays", "selection")})
            if uid in seen:
                if seen[uid][2] != semantic_identity:
                    raise ValueError("Conflicting manifests for one task UID")
                duplicate_receipts.append({"task_uid": uid, "path": receipt["path"]})
                continue
            seen[uid] = (receipt, manifest, semantic_identity)
        except (KeyError, ValueError) as exc:
            invalid.append({"path": receipt["path"], "task_uid": uid, "error": str(exc)})

    fingerprints = {tier: defaultdict(list) for tier in TIERS}
    tier_coverage = {tier: Counter() for tier in TIERS}
    roles, suite_roles, episode_errors = Counter(), Counter(), []
    for uid, (receipt, manifest, _) in seen.items():
        task = planned[uid]
        episodes = manifest.get("episodes", [])
        demo_names = [ep["demo_key"] for ep in episodes]
        try:
            if len(set(demo_names)) != len(demo_names):
                raise ValueError("One demo appears multiple times in manifest episodes")
            for role in ("train", "val", "test"):
                if sorted(ep["demo_key"] for ep in episodes if ep["role"] == role) != sorted(
                        manifest["selection"]["partitions"][role]):
                    raise ValueError("Episode roles disagree with selection partitions")
            counts = Counter(ep["role"] for ep in episodes)
            expected = ({"train": plan["train_demos_per_task"], "val": plan["validation_demos_per_task"]}
                        if task["split"] == "train" else {"test": manifest["selection"]["source_demo_count"]})
            expected = {role: count for role, count in expected.items() if count}
            if counts != expected:
                raise ValueError(f"Role quota mismatch: {dict(counts)} != {expected}")
        except (KeyError, ValueError) as exc:
            episode_errors.append({"task_uid": uid, "error": str(exc)})
        for ep in episodes:
            if ep.get("episode_uid") != uid + "::" + ep["demo_key"]:
                episode_errors.append({"task_uid": uid, "demo_key": ep["demo_key"], "error": "Episode UID mismatch"})
            member = {"task_uid": uid, "episode_uid": ep["episode_uid"], "demo_key": ep["demo_key"],
                      "role": ep["role"], "length": ep["length"], "suite": task["suite"],
                      "source_directory": Path(task["path"]).parts[1], "manifest_sha256": receipt["sha256"]}
            roles[ep["role"]] += 1
            suite_roles[(task["suite"], ep["role"])] += 1
            prefix = "/data/" + ep["demo_key"] + "/"
            arrays = {path[len(prefix):]: value for path, value in manifest.get("arrays", {}).items()
                      if path.startswith(prefix)}
            for tier, fields in TIERS.items():
                value = episode_fingerprint(arrays, ep["length"], fields)
                tier_coverage[tier]["eligible" if value else "missing_or_unverified"] += 1
                if value:
                    fingerprints[tier][value].append(member)

    grouped = {tier: duplicate_groups(values) for tier, values in fingerprints.items()}
    source_groups = defaultdict(list)
    for task in plan["files"]:
        source_groups[task["source_sha256"]].append({"task_uid": task["task_uid"], "split": task["split"],
            "suite": task["suite"], "source_directory": Path(task["path"]).parts[1],
            "published_in_snapshot": task["task_uid"] in seen})
    bddl_groups = {key: defaultdict(list) for key in
                   ("normalized_full_sha256", "normalized_task_definition_sha256")}
    for row in bddl_table["rows"]:
        if row.get("verified_against_inventory") is not True:
            continue
        for key in bddl_groups:
            bddl_groups[key][row[key]].append({**row, "published_in_snapshot": row["task_uid"] in seen})
    source_groups = duplicate_groups(source_groups)
    bddl_groups = {key: duplicate_groups(values) for key, values in bddl_groups.items()}
    return {"coverage": {"planned_tasks": len(planned), "published_unique_valid_tasks": len(seen),
            "missing_task_uids": sorted(set(planned) - seen.keys()), "episode_roles": dict(roles),
            "suite_episode_roles": {"/".join(key): value for key, value in sorted(suite_roles.items())},
            "published_task_splits": dict(Counter(planned[uid]["suite"] + "/" + planned[uid]["split"] for uid in seen)),
            "fingerprint_tiers": {key: dict(value) for key, value in tier_coverage.items()}},
            "invalid_manifests": invalid, "redundant_manifest_copies": duplicate_receipts,
            "episode_contract_errors": episode_errors,
            "episode_duplicate_summary": {key: group_summary(value) for key, value in grouped.items()},
            "episode_duplicate_groups": grouped,
            "plan_exact_source_file_duplicate_summary": group_summary(source_groups),
            "plan_exact_source_file_duplicate_groups": source_groups,
            "bddl": {"verified_tasks": sum(row.get("verified_against_inventory") is True for row in bddl_table["rows"]),
                     "unverified": [row for row in bddl_table["rows"] if not row.get("verified_against_inventory")],
                     "summary": {key: group_summary(value) for key, value in bddl_groups.items()}, "groups": bddl_groups}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--build-bddl-table", action="store_true")
    parser.add_argument("--inventory", type=Path)
    parser.add_argument("--bddl-root", type=Path)
    parser.add_argument("--bddl-table", type=Path)
    parser.add_argument("--manifest-root", type=Path)
    parser.add_argument("--reuse-snapshot", type=Path,
                        help="Use only the paths and identical bytes in an earlier frozen snapshot")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Refusing to overwrite output")
    if args.build_bddl_table:
        if not args.inventory or not args.bddl_root:
            parser.error("BDDL table requires --inventory and --bddl-root")
        table = build_bddl_table(args.plan, args.inventory, args.bddl_root)
        write_new(args.out, table)
        print(json.dumps({"bddl_tasks": len(table["rows"]), "verified": sum(row.get("verified_against_inventory") is True for row in table["rows"])}))
        return 0
    if not args.bddl_table or not (args.reuse_snapshot or (args.manifest_root and args.manifest_root.is_dir())):
        parser.error("Audit requires existing --manifest-root and --bddl-table")
    plan_raw, bddl_raw = args.plan.read_bytes(), args.bddl_table.read_bytes()
    plan, bddl = json.loads(plan_raw), json.loads(bddl_raw)
    if bddl["plan_sha256"] != sha256_bytes(plan_raw):
        parser.error("BDDL table was built from a different plan")
    snapshot, manifests = (read_frozen_snapshot(args.reuse_snapshot) if args.reuse_snapshot
                           else freeze_manifests(args.manifest_root))
    snapshot_path = args.out.with_suffix(".snapshot.json")
    write_new(snapshot_path, snapshot)
    print(json.dumps({"frozen_manifests": len(manifests), "snapshot": str(snapshot_path)}), flush=True)
    report = audit(manifests, plan, bddl)
    report.update(created_utc=utc_now(), command=sys.argv,
                  script_sha256=sha256_bytes(Path(__file__).read_bytes()),
                  plan_sha256=sha256_bytes(plan_raw), bddl_table_sha256=sha256_bytes(bddl_raw),
                  snapshot_path=str(snapshot_path), snapshot_sha256=sha256_bytes(snapshot_path.read_bytes()),
                  reused_snapshot=str(args.reuse_snapshot) if args.reuse_snapshot else None,
                  snapshot_started_utc=snapshot["started_utc"], snapshot_completed_utc=snapshot["completed_utc"],
                  snapshot_read_failures=snapshot["failures"], snapshot_changed_manifests=check_snapshot_stable(snapshot),
                  array_payloads_read=0, hdf5_files_opened=0,
                  evidence_limits=["Array equality is based on converter-recorded verified hashes; payloads were not rehashed in this audit.",
                    "Full-array equality cannot exclude partial trajectories, re-timing, approximate duplicates, or differently rendered rollouts.",
                    "Identical BDDL is task-definition equality, not evidence that demonstrations share a recorded rollout.",
                    "Identical actions and robot proprioception prove the same recorded robot motion, but do not alone prove identical environmental states or a common source recording.",
                    "Different task UIDs are never treated as proof of independent trajectories.",
                    "Only manifest paths enumerated at snapshot start participate; acquisition may publish more later."])
    report["status"] = "complete_snapshot" if not any(report[key] for key in
        ("invalid_manifests", "episode_contract_errors", "snapshot_read_failures", "snapshot_changed_manifests")) else "snapshot_has_errors"
    write_new(args.out, report)
    print(json.dumps({"status": report["status"], "coverage": report["coverage"],
                      "episode_duplicates": report["episode_duplicate_summary"],
                      "source_duplicates": report["plan_exact_source_file_duplicate_summary"],
                      "bddl_duplicates": report["bddl"]["summary"]}, indent=2))
    return 0 if report["status"] == "complete_snapshot" else 2


if __name__ == "__main__":
    raise SystemExit(main())
