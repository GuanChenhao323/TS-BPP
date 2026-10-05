"""Hash-pinned data-selection extension for fair recovery training.

A recovery-augmented selection may change only the causal replay bundle and add
explicit query-only error-correction manifests/UIDs.  The normal task set,
20/5 normal demonstrations, split, and prompt pool remain byte-for-byte the
same logical selection.  This validator is shared by BPP and TS-BPP launchers so
neither method can receive a different recovery-data contract.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .causal_replay import CausalReplayContract


_ALLOWED_CHANGED = {
    "causal_sidecar_manifest",
    "causal_sidecar_sha256",
    "additional_manifest_paths",
    "additional_train_episode_uids",
    "additional_val_episode_uids",
    "recovery_augmentation",
}


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_recovery_augmented_selection(path, expected_sha256, *, base_selection):
    path = Path(path)
    if _sha256(path) != expected_sha256:
        raise ValueError("Recovery-augmented selection SHA256 mismatch")
    candidate = json.loads(path.read_text())

    base_keys = set(base_selection)
    unexpected_added = set(candidate) - base_keys - _ALLOWED_CHANGED
    if unexpected_added:
        raise ValueError("Augmented selection added unreviewed fields: " + repr(sorted(unexpected_added)))
    unexpected_removed = base_keys - set(candidate)
    if unexpected_removed:
        raise ValueError("Augmented selection removed base fields: " + repr(sorted(unexpected_removed)))
    for key in base_keys - _ALLOWED_CHANGED:
        if candidate[key] != base_selection[key]:
            raise ValueError("Recovery augmentation changed the frozen base selection: " + key)

    extras = candidate.get("recovery_augmentation")
    manifests = candidate.get("additional_manifest_paths")
    train = candidate.get("additional_train_episode_uids")
    val = candidate.get("additional_val_episode_uids")
    if (not isinstance(extras, dict) or extras.get("query_only") is not True
            or extras.get("normal_prompt_pool_unchanged") is not True
            or extras.get("privileged_fields_in_model_input") is not False
            or extras.get("failed_attempt_actions_in_bc_target") is not False
            or not isinstance(manifests, list) or not manifests
            or not isinstance(train, list) or not train
            or len(set(manifests)) != len(manifests)
            or len(set(train)) != len(train)
            or val != []):
        raise ValueError("Require explicit query-only TRAIN recovery augmentation")
    normal = set(base_selection["train_episode_uids"]) | set(base_selection["validation_episode_uids"])
    if normal & set(train):
        raise ValueError("Recovery query UID collides with a normal demonstration")
    if extras.get("recovery_episode_count") != len(train):
        raise ValueError("Recovery augmentation episode count disagrees with its UID allowlist")

    causal_path = Path(candidate["causal_sidecar_manifest"])
    causal_sha = candidate["causal_sidecar_sha256"]
    contract = CausalReplayContract(causal_path, expected_sha256=causal_sha)
    expected = normal | set(train)
    if set(contract.episodes) != expected:
        raise ValueError("Composite causal contract does not exactly cover normal + recovery episodes")
    for uid in train:
        source = contract.episodes[uid].source
        if source.get("is_error_correction") is not True or source.get("split") != "train":
            raise ValueError("Recovery UID lost error-correction TRAIN provenance")

    return candidate
