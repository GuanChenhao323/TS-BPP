#!/usr/bin/env python3
"""Augment a frozen R1 LIBERO selection with verified recovery query episodes.

This tool does not generate recovery behavior, simulator labels, stage labels or
prompt pairs.  It only appends already registered query-only correction episodes
to the TRAIN data allowlist and binds a separately published composite causal
clock contract.  Normal successful demonstrations remain the only prompt pool.

The output is intentionally compatible with CanonicalLiberoDataset's
additional_* fields so both BPP and TS-BPP can consume exactly the same recovery
queries.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from tsbpp.causal_replay import CausalReplayContract


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path, expected):
    raw = Path(path).read_bytes()
    observed = hashlib.sha256(raw).hexdigest()
    if observed != expected:
        raise ValueError(f"SHA256 mismatch: {path}")
    return json.loads(raw)


def augment(base, *, recovery_receipts, composite_path, composite_sha256):
    required = {
        "suite", "task_uids", "manifest_paths", "train_episode_uids",
        "validation_episode_uids", "expected_train_demos", "expected_val_demos",
        "causal_sidecar_manifest", "causal_sidecar_sha256",
    }
    if not required <= set(base):
        raise ValueError("Base selection lacks the canonical R1 fields")
    tasks = tuple(base["task_uids"])
    if not tasks or len(set(tasks)) != len(tasks):
        raise ValueError("Base selection needs distinct task_uids")
    normal_uids = set(base["train_episode_uids"]) | set(base["validation_episode_uids"])
    if len(normal_uids) != len(base["train_episode_uids"]) + len(base["validation_episode_uids"]):
        raise ValueError("Base train/validation episodes must be disjoint")

    manifests, uids = [], []
    provenance = []
    for receipt in recovery_receipts:
        if (receipt.get("schema") != "tsbpp-recovery-training-registration-1"
                or receipt.get("status") != "registered_query_only_correction"
                or receipt.get("privileged_fields_in_model_input") is not False
                or receipt.get("failed_attempt_actions_in_bc_target") is not False):
            raise ValueError("Require a verified query-only recovery registration")
        task_uid = receipt["task_uid"]
        uid = receipt["episode_uid"]
        manifest = Path(receipt["recovery_manifest"]).resolve()
        if task_uid not in tasks:
            raise ValueError(f"Recovery task {task_uid!r} is outside the base selection")
        if uid in normal_uids or uid in uids:
            raise ValueError("Recovery episode UID collides with another selected source")
        if not manifest.is_file() or sha256(manifest) != receipt["recovery_manifest_sha256"]:
            raise ValueError("Recovery published manifest changed")
        published = json.loads(manifest.read_text())
        matches = [row for row in published.get("episodes", []) if row.get("episode_uid") == uid]
        if (published.get("task_uid") != task_uid or len(matches) != 1
                or matches[0].get("role") != "train"
                or matches[0].get("is_error_correction") is not True):
            raise ValueError("Recovery manifest does not bind the query-only TRAIN episode")
        manifests.append(str(manifest))
        uids.append(uid)
        provenance.append({
            "registration_path": receipt["_registration_path"],
            "registration_sha256": receipt["_registration_sha256"],
            "task_uid": task_uid,
            "episode_uid": uid,
            "recovery_manifest": str(manifest),
            "recovery_manifest_sha256": receipt["recovery_manifest_sha256"],
        })

    if not uids:
        raise ValueError("At least one verified recovery episode is required")

    composite = CausalReplayContract(composite_path, expected_sha256=composite_sha256)
    expected = normal_uids | set(uids)
    actual = set(composite.episodes)
    if actual != expected:
        missing = sorted(expected - actual)[:10]
        extra = sorted(actual - expected)[:10]
        raise ValueError(f"Composite causal coverage mismatch; missing={missing}, extra={extra}")
    for uid in uids:
        record = composite.episodes[uid].source
        if record.get("is_error_correction") is not True or record.get("split") != "train":
            raise ValueError("Composite causal contract lost recovery query semantics")

    output = dict(base)
    if any(key in output for key in (
        "additional_manifest_paths", "additional_train_episode_uids",
        "additional_val_episode_uids", "recovery_augmentation",
    )):
        raise ValueError("Base selection is already augmented; compose a new immutable version explicitly")
    output["additional_manifest_paths"] = manifests
    output["additional_train_episode_uids"] = uids
    output["additional_val_episode_uids"] = []
    output["causal_sidecar_manifest"] = str(Path(composite_path).resolve())
    output["causal_sidecar_sha256"] = composite_sha256
    output["recovery_augmentation"] = {
        "query_only": True,
        "normal_prompt_pool_unchanged": True,
        "recovery_episode_count": len(uids),
        "recovery_task_count": len({row["task_uid"] for row in provenance}),
        "registrations": provenance,
        "privileged_fields_in_model_input": False,
        "failed_attempt_actions_in_bc_target": False,
        "fairness_contract": "same augmented selection must be used by BPP and TS-BPP controls",
    }
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-selection", type=Path, required=True)
    parser.add_argument("--base-selection-sha256", required=True)
    parser.add_argument("--recovery-registration", type=Path, action="append", required=True)
    parser.add_argument("--recovery-registration-sha256", action="append", required=True)
    parser.add_argument("--composite-causal-manifest", type=Path, required=True)
    parser.add_argument("--composite-causal-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(args.recovery_registration) != len(args.recovery_registration_sha256):
        raise ValueError("Recovery registration paths/SHA256 counts differ")
    if args.output.exists():
        raise ValueError("Refuse to overwrite an augmented selection")

    base = load_json(args.base_selection, args.base_selection_sha256)
    receipts = []
    for path, digest in zip(args.recovery_registration, args.recovery_registration_sha256):
        row = load_json(path, digest)
        row["_registration_path"] = str(path.resolve())
        row["_registration_sha256"] = digest
        receipts.append(row)
    result = augment(base, recovery_receipts=receipts,
        composite_path=args.composite_causal_manifest,
        composite_sha256=args.composite_causal_sha256)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="ascii")
    print(json.dumps({
        "status": "recovery_augmented_selection_written",
        "path": str(args.output),
        "sha256": sha256(args.output),
        "recovery_episodes": len(result["additional_train_episode_uids"]),
        "recovery_tasks": result["recovery_augmentation"]["recovery_task_count"],
    }))


if __name__ == "__main__":
    main()
