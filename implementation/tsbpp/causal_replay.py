"""Verified pure time-index sidecars for explicitly selected R1 replay views.

The caller pins a reviewed bundle SHA256. This module consumes its saved arrays;
it does not infer a contract from task names, joint alignment, or action values.
No canonical HDF5 payload is read while validating the sidecar.
"""

from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import re

import numpy as np

from tsbpp.source_stratum_contract import EVIDENCE_TYPE, validate_protocol_bundle


SCHEMA_VERSION = "tsbpp-causal-time-indices-1"
COMPOSITE_EVIDENCE_TYPE = "composite_causal_replay_suite_v1"
TIME_PROTOCOLS = {"r0_native", "r1_post_action"}


def _verified_bytes(path, expected_sha256):
    if not isinstance(expected_sha256, str) or not re.fullmatch("[0-9a-f]{64}", expected_sha256):
        raise ValueError("An explicit lowercase SHA256 is required")
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError(f"Sidecar/source SHA256 mismatch: {path}")
    return raw


def _bundle_file(root, name):
    path = Path(name)
    if path.is_absolute() or len(path.parts) != 1 or path.name in {".", ".."}:
        raise ValueError("Sidecar filenames must stay inside their bundle")
    target = root / path
    if target.is_symlink():
        raise ValueError("Sidecar file symlinks are not accepted")
    return target


@dataclass(frozen=True)
class CausalEpisodeIndices:
    source: dict
    obs_source_index: np.ndarray
    act_source_index: np.ndarray
    history_end_index: np.ndarray
    action_has_stored_pre_obs: np.ndarray
    terminal_obs_source_index: int

    @property
    def logical_length(self):
        return len(self.obs_source_index)


@dataclass(frozen=True)
class TerminalObservation:
    episode_uid: str
    obs_source_index: int
    obs: dict
    # No action or success label is inferred from an archived endpoint.
    action_source_index: None = None
    success: None = None


class CausalReplayContract:
    def __init__(self, manifest_path, *, expected_sha256):
        self.manifest_path = str(Path(manifest_path).resolve())
        self.sha256 = expected_sha256
        root = Path(self.manifest_path).parent
        manifest = json.loads(_verified_bytes(self.manifest_path, expected_sha256))
        evidence_type = manifest.get("evidence_type", "rgb_action_replay_suite_v1")
        self.evidence_type = evidence_type
        is_source_protocol = evidence_type == EVIDENCE_TYPE
        evidence_hashes = manifest.get("evidence_suite_sha256s", [manifest.get("evidence_suite_sha256")])
        if (manifest.get("status") != "complete" or manifest.get("schema_version") != SCHEMA_VERSION
                or evidence_type not in {"rgb_action_replay_suite_v1", EVIDENCE_TYPE,
                                         COMPOSITE_EVIDENCE_TYPE}
                or (not is_source_protocol and (
                    not isinstance(evidence_hashes, list) or not evidence_hashes
                    or any(not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value)
                           for value in evidence_hashes)))):
            raise ValueError("Require a complete, reviewed pure-time sidecar bundle")
        jsonl = _verified_bytes(_bundle_file(root, manifest["episodes_jsonl"]),
                                manifest["episodes_jsonl_sha256"])
        entries = [json.loads(line) for line in jsonl.splitlines() if line.strip()]
        if not entries or len(entries) != manifest["episode_count"]:
            raise ValueError("Sidecar episode count mismatch")
        if is_source_protocol:
            validate_protocol_bundle(manifest, entries,
                lambda name, digest: _verified_bytes(_bundle_file(root, name), digest))
        self.episodes = {}
        for source in entries:
            uid, length = source["source_uid"], source["raw_length"]
            if uid in self.episodes:
                raise ValueError("Duplicate episode UID in causal sidecar")
            if (source.get("split") not in {"train", "val"}
                    or source.get("role", source.get("split")) != source.get("split")
                    or source.get("evidence_type", "rgb_action_replay_suite_v1") != evidence_type
                    or (not is_source_protocol and (
                        source.get("evidence_suite_sha256", evidence_hashes[0]) not in evidence_hashes
                        or (len(evidence_hashes) > 1 and "evidence_suite_sha256" not in source)))
                    or source.get("schema_version") != SCHEMA_VERSION
                    or source.get("time_convention") != "obs_after_action"
                    or source.get("source_hash_kind") != "published_manifest_sha256"
                    or source.get("terminal_action_source_index") is not None
                    or source.get("terminal_success") is not None
                    or source.get("effect_labels_generated") is not False
                    or source.get("imitation_quality_verified") is not False):
                raise ValueError("R1 requires explicitly audited train/val post-action indices, without semantic labels")
            if isinstance(length, bool) or not isinstance(length, int) or not 1 <= length <= 1_000_000:
                raise ValueError("Invalid causal sidecar physical length")
            array_path = _bundle_file(root, source["arrays_path"])
            array_bytes = _verified_bytes(array_path, source["arrays_sha256"])
            with np.load(io.BytesIO(array_bytes), allow_pickle=False) as stored:
                required = {"obs_source_index", "act_source_index", "history_end_index",
                            "action_has_stored_pre_obs", "terminal_obs_source_index"}
                if set(stored.files) != required:
                    raise ValueError("Unexpected pure-time sidecar array schema")
                arrays = {key: stored[key].copy() for key in required}
            # Validate the existing post_action_indices output, then use those
            # authoritative arrays rather than deriving an independent mapping.
            obs = arrays["obs_source_index"]
            for key in ("obs_source_index", "act_source_index", "history_end_index"):
                if arrays[key].dtype != np.int64 or arrays[key].shape != (length - 1,):
                    raise ValueError("Invalid causal index shape/dtype")
            terminal = arrays["terminal_obs_source_index"]
            availability = arrays["action_has_stored_pre_obs"]
            if (not np.array_equal(obs, np.arange(length - 1, dtype=np.int64))
                    or not np.array_equal(arrays["act_source_index"], obs + 1)
                    or not np.array_equal(arrays["history_end_index"], obs)
                    or terminal.shape != () or terminal.dtype != np.int64 or int(terminal) != length - 1
                    or availability.dtype != np.bool_ or availability.shape != (length,)
                    or availability[0] or not availability[1:].all()
                    or source["query_count"] != length - 1
                    or source["terminal_obs_source_index"] != int(terminal)):
                raise ValueError("Sidecar does not satisfy the reviewed post-action index contract")
            for array in arrays.values():
                array.setflags(write=False)
            self.episodes[uid] = CausalEpisodeIndices(source, obs, arrays["act_source_index"],
                arrays["history_end_index"], availability, int(terminal))
        if sum(record.logical_length for record in self.episodes.values()) != manifest["query_count"]:
            raise ValueError("Sidecar query count mismatch")

    def validate_episode(self, episode):
        """Validate only the chosen role/UID before any HDF5 file is opened."""
        if episode.episode_uid not in self.episodes:
            raise ValueError(f"R1 has no reviewed causal sidecar for episode {episode.episode_uid!r}")
        record = self.episodes[episode.episode_uid]
        source = record.source
        if (episode.role not in {"train", "val"} or source["split"] != episode.role
                or source["task_uid"] != episode.task_uid or source["raw_length"] != episode.length
                or episode.episode_uid != episode.task_uid + "::" + episode.demo_key
                or Path(source["source_path"]).resolve() != Path(episode.path).resolve()):
            raise ValueError("Selected episode differs from the reviewed causal source identity")
        manifest = json.loads(_verified_bytes(source["manifest_path"], source["source_hash"]))
        if self.evidence_type == EVIDENCE_TYPE and manifest.get("split") != "train":
            raise ValueError("Source-stratum protocol cannot admit a test-task source manifest")
        if (manifest.get("status") != "success" or manifest.get("verified") is not True
                or manifest.get("canonical_published") is not True
                or manifest.get("task_uid") != episode.task_uid
                or manifest.get("canonical", {}).get("sha256") != source["canonical_sha256_recorded"]
                or Path(manifest["canonical_path"]).resolve() != Path(episode.path).resolve()):
            raise ValueError("Causal source manifest no longer matches the selected canonical file")
        matches = [item for item in manifest["episodes"] if item["episode_uid"] == episode.episode_uid]
        if (len(matches) != 1 or matches[0]["role"] != episode.role
                or matches[0]["demo_key"] != episode.demo_key or matches[0]["length"] != episode.length):
            raise ValueError("Causal episode role/length differs from the published manifest")
        stat, expected = Path(episode.path).stat(), source["source_stat"]
        if (stat.st_size, stat.st_mtime_ns) != (expected["size_bytes"], expected["mtime_ns"]):
            raise ValueError("Canonical source changed since causal evidence review")
        if record.logical_length < 1:
            raise ValueError("R1 episode has no supervised pairs: raw length must be at least two")
        return record
