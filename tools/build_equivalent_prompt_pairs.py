#!/usr/bin/env python3
"""Build stage-agnostic same-task successful-prompt pairs for L_inv.

This tool does NOT infer latent stages, essential actions, completion events, or
redundancy labels.  It exploits only the behavior-prompt contract already used
by BPP: the selected canonical episodes are complete successful demonstrations
of one exact task.  For each prompt source it chooses a different successful
episode of the same task/split whose *observed end-effector path* is maximally
different under a deterministic diagnostic metric.

Path distance is used only to choose informative counterfactual prompt
realizations.  It never enters the policy, pair confidence, stage/effect labels,
or task semantics.  The output is consumed by EquivalentPromptPairManifest and
therefore supervises only same-query action-distribution invariance.

The upstream BPP LIBERO generator rejects a demonstration when an execution
stage fails and checks final success/persistence before retaining a normal
demonstration.  This script nevertheless validates only the frozen canonical
source contract; it does not re-run a simulator or create new success truth.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from audit_canonical_duplicates import TIERS, episode_fingerprint


SCHEMA = "tsbpp-equivalent-prompt-pair-1"
BASIS = "same_exact_task_successful_demonstrations"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path, expected_sha256: str | None = None):
    raw = path.read_bytes()
    observed = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and observed != expected_sha256:
        raise ValueError(f"Digest mismatch: {path}")
    return json.loads(raw), observed


def _resample_path(points: np.ndarray, count: int = 64) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 2 or not np.isfinite(points).all():
        raise ValueError("Require at least two finite observed EEF xyz rows")
    source = np.linspace(0.0, 1.0, len(points))
    target = np.linspace(0.0, 1.0, count)
    sampled = np.column_stack([np.interp(target, source, points[:, axis]) for axis in range(3)])
    # Remove the absolute initial robot position.  The remaining diagnostic
    # captures realization geometry/time-normalized motion rather than scene
    # translation.  It is not a semantic equivalence score.
    return sampled - sampled[0]


def realization_distance(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        raise ValueError("Resampled realization paths must share shape")
    return float(np.sqrt(np.mean(np.sum(np.square(a - b), axis=-1))))


def _manifest_episodes(manifest_path: Path):
    manifest, digest = load_json(manifest_path)
    if (manifest.get("status") != "success" or manifest.get("verified") is not True
            or manifest.get("canonical_published") is not True
            or not isinstance(manifest.get("task_uid"), str)
            or not manifest["task_uid"]
            or not isinstance(manifest.get("canonical"), dict)
            or not isinstance(manifest["canonical"].get("sha256"), str)
            or len(manifest["canonical"]["sha256"]) != 64):
        raise ValueError(f"Canonical manifest is not a verified published source: {manifest_path}")
    canonical = Path(manifest["canonical_path"])
    if not canonical.is_file():
        raise FileNotFoundError(canonical)
    episodes = manifest.get("episodes", [])
    if not episodes:
        raise ValueError(f"No selected episodes: {manifest_path}")
    partition = manifest.get("selection", {}).get("partitions", {})
    expected_role = {}
    for role in ("train", "val"):
        for demo_key in partition.get(role, []):
            if demo_key in expected_role:
                raise ValueError("Demo appears in multiple canonical partitions")
            expected_role[demo_key] = role
    rows = []
    with h5py.File(canonical, "r") as handle:
        for episode in episodes:
            demo = episode.get("demo_key")
            uid = episode.get("episode_uid")
            role = episode.get("role")
            if (not isinstance(demo, str) or not isinstance(uid, str) or role not in {"train", "val"}
                    or expected_role.get(demo) != role):
                raise ValueError("Canonical episode role/identity differs from partition")
            group = f"data/{demo}"
            if group not in handle:
                raise ValueError(f"Missing canonical episode {demo}")
            if "obs/ee_pos" not in handle[group]:
                raise ValueError(f"Canonical episode lacks observed ee_pos: {uid}")
            eef = np.asarray(handle[f"{group}/obs/ee_pos"])
            if len(eef) != int(episode["length"]):
                raise ValueError(f"EEF length differs from canonical episode length: {uid}")
            prefix = f"/data/{demo}/"
            arrays = {name[len(prefix):]: value for name, value in manifest.get("arrays", {}).items()
                      if name.startswith(prefix)}
            fingerprint = episode_fingerprint(
                arrays, int(episode["length"]), TIERS["actions_robot_proprio"])
            if fingerprint is None:
                raise ValueError(
                    f"Equivalent/CRPA prompt source lacks verified motion fingerprint: {uid}")
            rows.append(dict(
                uid=uid, demo_key=demo, role=role,
                task_uid=manifest["task_uid"],
                source_sha256=manifest["canonical"]["sha256"],
                manifest_path=str(manifest_path.resolve()),
                manifest_sha256=digest,
                source_group_id="actions_robot_proprio:" + fingerprint,
                independence_evidence_id="verified-manifest-motion-fingerprint:" + digest,
                path=_resample_path(eef[:, :3]),
            ))
    return rows


def build_pairs(selection, selection_path: Path, *, pairs_per_prompt: int, approval_id: str):
    selected = {
        "train": set(selection["train_episode_uids"]),
        "val": set(selection["validation_episode_uids"]),
    }
    task_uids = set(selection["task_uids"])
    all_rows = []
    manifest_receipts = []
    for path_string in selection["manifest_paths"]:
        path = Path(path_string)
        rows = _manifest_episodes(path)
        all_rows.extend(row for row in rows if row["uid"] in selected[row["role"]])
        manifest_receipts.append(dict(path=str(path.resolve()), sha256=sha256(path)))

    observed = {role: {row["uid"] for row in all_rows if row["role"] == role}
                for role in ("train", "val")}
    if observed["train"] != selected["train"] or observed["val"] != selected["val"]:
        missing = {role: sorted(selected[role] - observed[role])[:10] for role in observed}
        extra = {role: sorted(observed[role] - selected[role])[:10] for role in observed}
        raise ValueError(f"Pair source coverage differs from selection; missing={missing}, extra={extra}")
    if {row["task_uid"] for row in all_rows} != task_uids:
        raise ValueError("Pair source task set differs from selection")
    groups = {}
    for row in all_rows:
        groups.setdefault((row["task_uid"], row["role"]), []).append(row)

    pairs = []
    distances = []
    for (task_uid, role), rows in sorted(groups.items()):
        if len(rows) < 2:
            raise ValueError(f"Task {task_uid} role {role} has fewer than two successful prompts")
        rows = sorted(rows, key=lambda row: row["uid"])
        for source in rows:
            alternatives = []
            for target in rows:
                if (target["uid"] == source["uid"]
                        or target["source_group_id"] == source["source_group_id"]):
                    continue
                distance = realization_distance(source["path"], target["path"])
                alternatives.append((distance, target["uid"], target))
            if not alternatives:
                raise ValueError(
                    f"Task {task_uid} role {role} has no independent realization for {source['uid']}")
            # Deterministic: farthest independent source first, then UID. No
            # threshold is tuned on TEST success.
            alternatives.sort(key=lambda item: (-item[0], item[1]))
            for distance, _, target in alternatives[:pairs_per_prompt]:
                distances.append(distance)
                pairs.append(dict(
                    prompt_uids=[source["uid"], target["uid"]],
                    prompt_source_sha256=[source["source_sha256"], target["source_sha256"]],
                    source_group_ids=[source["source_group_id"], target["source_group_id"]],
                    independence_evidence_ids=[source["independence_evidence_id"],
                                               target["independence_evidence_id"]],
                    task_uid=task_uid,
                    split="train" if role == "train" else "validation",
                    confidence=1.0,
                    realization_distance=distance,
                    success_evidence=[
                        f"canonical_successful_behavior_prompt:{source['manifest_sha256']}:{source['demo_key']}",
                        f"canonical_successful_behavior_prompt:{target['manifest_sha256']}:{target['demo_key']}",
                    ],
                ))
    return dict(
        schema=SCHEMA,
        status="complete",
        created_utc=datetime.now(timezone.utc).isoformat(),
        approval_id=approval_id,
        equivalence_basis=BASIS,
        selection_path=str(selection_path.resolve()),
        selection_sha256=hashlib.sha256(selection_path.read_bytes()).hexdigest(),
        source_manifest_receipts=manifest_receipts,
        pairs_per_prompt=pairs_per_prompt,
        pair_count=len(pairs),
        train_pair_count=sum(row["split"] == "train" for row in pairs),
        validation_pair_count=sum(row["split"] == "validation" for row in pairs),
        # Cycle supervision needs two independent alternates for one primary.
        # Keep exact source-level coverage visible rather than silently falling
        # back to pair-only CRPA for an entire task family.
        prompt_candidate_counts={
            uid: sum(row["prompt_uids"][0] == uid for row in pairs)
            for uid in sorted({row["prompt_uids"][0] for row in pairs})
        },
        triplet_capable_prompt_count=sum(
            sum(row["prompt_uids"][0] == uid for row in pairs) >= 2
            for uid in {row["prompt_uids"][0] for row in pairs}),
        triplet_capable_task_count=len({
            row["task_uid"] for uid in {item["prompt_uids"][0] for item in pairs}
            if sum(item["prompt_uids"][0] == uid for item in pairs) >= 2
            for row in pairs if row["prompt_uids"][0] == uid
        }),
        realization_metric=(
            "64-sample normalized-elapsed-time RMS distance between start-relative "
            "observed EEF xyz paths; selection diagnostic only, never a semantic label"
        ),
        realization_distance_summary=dict(
            minimum=float(min(distances)) if distances else None,
            median=float(np.median(distances)) if distances else None,
            maximum=float(max(distances)) if distances else None,
        ),
        semantics=(
            "Exact task identity plus the successful behavior-prompt source contract "
            "defines task equivalence; verified motion fingerprints prevent duplicate "
            "recordings from counting as independent realizations. Path distance only chooses an informative "
            "alternate realization. No latent stage/path segment is labeled essential "
            "or redundant and no simulator predicate enters policy inference."
        ),
        pairs=pairs,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--selection-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--approval-id", required=True)
    parser.add_argument("--pairs-per-prompt", type=int, default=2)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Refuse to overwrite a pair manifest")
    if args.pairs_per_prompt < 1:
        raise ValueError("pairs-per-prompt must be positive")
    if not args.approval_id.strip():
        raise ValueError("Require an explicit approval/protocol identifier")
    selection, _ = load_json(args.selection, args.selection_sha256)
    required = {"suite", "task_uids", "train_episode_uids",
                "validation_episode_uids", "manifest_paths"}
    if not required <= set(selection):
        raise ValueError("Selection manifest lacks canonical task/episode sources")
    result = build_pairs(selection, args.selection,
                         pairs_per_prompt=args.pairs_per_prompt,
                         approval_id=args.approval_id)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                           encoding="ascii")
    print(json.dumps({
        "status": "equivalent_prompt_pairs_written",
        "path": str(args.output),
        "sha256": sha256(args.output),
        "pairs": result["pair_count"],
        "distance_summary": result["realization_distance_summary"],
    }))


if __name__ == "__main__":
    main()
