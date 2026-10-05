"""Explicit source-family protocol checks, without HDF5 or simulator reads."""

from collections import Counter
import hashlib
import json
import math


EVIDENCE_TYPE = "source_stratum_protocol_v1"
PROTOCOL_ASSUMPTION = (
    "Generalize macro post-action ordering from reviewed saved-source strata to "
    "matching TRAIN-file train/val episodes with exact full-sequence joint +1 "
    "and state-clock checks. This is a protocol assumption, not per-UID RGB "
    "timestamp verification or a success/completion label."
)


def matching_strata(signature, reviewed):
    """Project file-level reviewed sets to one episode; never invent a source."""
    fields = ("source_directory", "stored_bddl_parent", "env_bddl_parent",
              "libero_xml_asset_prefixes", "control_hz")
    if signature.get("unclassified_asset_paths") != []:
        return []
    matches = []
    for group in reviewed["metadata_strata"]:
        known = group["signature"]
        if (all(signature.get(key) == known.get(key) for key in fields)
                and signature.get("initial_state_clock") in known["initial_state_clocks"]
                and signature.get("seed_and_abs_actions_present") in known["seed_and_abs_actions_present"]):
            matches.append((len(known["seed_and_abs_actions_present"]), group["group_index"]))
    # Prefer the narrower reviewed class when a seeded episode belongs to both
    # the seeded-only and mixed-seed file strata. Keep every match in evidence.
    return [index for _, index in sorted(matches)]


def check_lowdim_evidence(row, raw_length):
    if row.get("status") != "passed" or row.get("layout_verified") is not True or row.get("issues") != []:
        raise ValueError("Source protocol requires passed layout and low-dimensional evidence")
    pairs, clock = row["joint_alignment"], row["state_time"]
    if (pairs["pairs"] != raw_length - 1 or pairs["exact_pairs"] != raw_length - 1
            or pairs["max_abs_rad"] != 0 or pairs["rmse_rad"] != 0):
        raise ValueError("Source protocol requires every adjacent joint pair to be exactly +1")
    times = clock["dt_min_median_max"]
    if (clock["expected_dt_from_metadata"] != 0.05 or clock["nonpositive_dt_count"] != 0
            or clock["off_metadata_dt_count"] != 0 or clock["dt_tolerance_seconds"] != 1e-8
            or len(times) != 3 or any(not math.isfinite(t) or abs(t - 0.05) > 1e-8 for t in times)):
        raise ValueError("Source protocol requires the reviewed 20 Hz state clock")


def validate_protocol_bundle(manifest, entries, read_verified):
    """Validate the explicit protocol and exact per-UID evidence before arrays.

    read_verified accepts a bundle-local filename and its declared SHA256.
    The caller also pins the entire manifest hash, as for legacy replay bundles.
    """
    if (manifest.get("evidence_type") != EVIDENCE_TYPE
            or manifest.get("protocol_assumption") != PROTOCOL_ASSUMPTION
            or manifest.get("per_uid_rgb_verified") is not False
            or manifest.get("semantic_labels_generated") is not False):
        raise ValueError("Require explicit source-stratum protocol assumption, without RGB or semantic claims")
    reviewed = json.loads(read_verified(manifest["reviewed_strata_file"], manifest["reviewed_strata_sha256"]))
    strata = reviewed.get("metadata_strata", [])
    if (len(strata) != 13 or len({g["group_index"] for g in strata}) != 13
            or reviewed.get("claims", {}).get("macro_post_action_support_for_replayed_uids") is not True):
        raise ValueError("Require the reviewed thirteen source strata and their replay evidence")
    snapshot = json.loads(read_verified(manifest["source_snapshot_file"], manifest["source_snapshot_sha256"]))
    if snapshot.get("episode_role_quotas") != {"train": 20, "val": 5}:
        raise ValueError("Source protocol must preserve the fixed 20 train / 5 val quotas")
    files = {item["task_uid"]: item for item in snapshot["files"]}
    if len(files) != len(snapshot["files"]):
        raise ValueError("Repeated task in source snapshot")
    tasks = {entry["task_uid"] for entry in entries}
    if not tasks <= files.keys():
        raise ValueError("Sidecar task was not in the frozen source snapshot")
    expected = {}
    for task in tasks:
        item = files[task]
        if item.get("split") != "train" or Counter(e["role"] for e in item["episodes"]) != {"train": 20, "val": 5}:
            raise ValueError("Frozen task does not preserve train/val quotas")
        for episode in item["episodes"]:
            uid = episode["episode_uid"]
            if uid in expected or uid != task + "::" + episode["demo_key"]:
                raise ValueError("Duplicate or invalid frozen episode UID")
            expected[uid] = (item, episode)
    if len(entries) != len(expected) or {entry["source_uid"] for entry in entries} != expected.keys():
        raise ValueError("Promoted tasks must contain every frozen train and val UID")

    raw = read_verified(manifest["time_evidence_jsonl"], manifest["time_evidence_jsonl_sha256"])
    evidence = {}
    for line in raw.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["source_uid"] in evidence:
            raise ValueError("Duplicate time evidence UID")
        evidence[row["source_uid"]] = (row, hashlib.sha256(line).hexdigest())
    if evidence.keys() != expected.keys():
        raise ValueError("Per-UID time evidence does not match the promoted episode set")
    for source in entries:
        uid = source["source_uid"]
        item, episode = expected[uid]
        row, digest = evidence[uid]
        stat = item["source_stat"]
        if (source.get("evidence_type") != EVIDENCE_TYPE or source.get("per_uid_rgb_verified") is not False
                or source.get("canonical_source_split") != "train"
                or source.get("time_evidence_sha256") != digest
                or source["split"] != episode["role"] or source.get("role") != episode["role"]
                or source["raw_length"] != episode["length"]
                or source["source_hash"] != item["manifest_sha256"]
                or source["manifest_path"] != item["manifest_path"]
                or source["source_path"] != item["path"]
                or source["canonical_sha256_recorded"] != item["canonical_sha256_recorded"]
                or source["source_stat"] != {"size_bytes": stat["bytes"], "mtime_ns": stat["mtime_ns"]}
                or any(row.get(key) != source.get(key) for key in ("source_uid", "task_uid", "role", "raw_length", "source_hash"))):
            raise ValueError("Per-UID source evidence identity differs from its frozen source")
        matches = matching_strata(row["source_signature"], reviewed)
        if (not matches or row.get("matching_stratum_ids") != matches
                or source.get("source_stratum_id") != matches[0] or row.get("source_stratum_id") != matches[0]):
            raise ValueError("Source signature does not match its reviewed stratum")
        check_lowdim_evidence(row, source["raw_length"])
