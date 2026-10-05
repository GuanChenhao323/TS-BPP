"""Evaluation-only, reviewed TEST prompt time contracts; never training data.

This is a separate schema/parser from CausalReplayContract. Subclassing retains
the existing Hdf5ReplayView index API, not the training parser's permissions.
The caller pins the bundle SHA. A complete bundle binds the full source prompt
pool, per-UID lowdim/clock audits, exact reviewed source signatures, independent
review artefacts, and saved time arrays. Pending audits cannot be consumed.

The source review is an explicitly reviewed scientific premise: validating its hashes
does not independently establish its physical claims. Macro ordering is not a
per-frame RGB timestamp or semantic completion guarantee. No labels are made.
Canonical files are streamed through SHA256 once per selected task/contract;
images are never decoded or cached by this consumer.
"""

import copy
import hashlib
import io
import json
from pathlib import Path

import numpy as np

from tsbpp.causal_replay import (CausalEpisodeIndices, CausalReplayContract,
                                 _bundle_file, _verified_bytes)
from tsbpp.source_stratum_contract import check_lowdim_evidence, matching_strata


SCHEMA_VERSION = "tsbpp-causal-eval-time-indices-1"
SNAPSHOT_SCHEMA = "tsbpp-causal-eval-source-snapshot-1"
REVIEW_SCHEMA = "tsbpp-causal-eval-source-review-1"
PURPOSE = "held_out_prompt_evaluation_only"
EVIDENCE_TYPE = "reviewed_test_source_protocol_v1"
PROTOCOL_ASSUMPTION = (
    "Use reviewed TEST-source macro post-action ordering only for held-out "
    "evaluation prompts with matching complete source signatures and exact "
    "per-UID joint +1 and state-clock checks. This is a protocol assumption, "
    "not per-UID RGB timestamp verification or a success/completion label."
)


def _rows(raw, key):
    result = {}
    for line in raw.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        uid = row[key]
        if not isinstance(uid, str) or not uid or uid in result:
            raise ValueError("Duplicate or invalid evaluation evidence UID")
        result[uid] = (row, hashlib.sha256(line).hexdigest())
    return result


def _absolute(path):
    path = Path(path)
    if not path.is_absolute():
        raise ValueError("Evaluation source paths must be explicit absolute paths")
    return str(path.resolve())


def _source_manifest(item):
    """Bind the frozen task to its converter's entire original TEST demo pool."""
    record = json.loads(_verified_bytes(item["manifest_path"], item["manifest_sha256"]))
    if (item.get("split") != "test" or record.get("split") != "test"
            or record.get("status") != "success" or record.get("verified") is not True
            or record.get("canonical_published") is not True
            or record.get("task_uid") != item["task_uid"]
            or _absolute(record["canonical_path"]) != _absolute(item["path"])
            or record["canonical"]["sha256"] != item["canonical_sha256_recorded"]
            or record["canonical"]["bytes"] != item["source_stat"]["bytes"]):
        raise ValueError("Evaluation source differs from its verified TEST manifest")
    episodes, selection = record["episodes"], record["selection"]
    names = [e["demo_key"] for e in episodes]
    expected_names = selection["source_demo_names"]
    if (not episodes or any(e["role"] != "test" for e in episodes)
            or len(episodes) != selection["source_demo_count"]
            or len(expected_names) != len(set(expected_names))
            or len(names) != len(set(names)) or set(names) != set(expected_names)):
        raise ValueError("Evaluation requires the complete original TEST prompt pool")
    numeric = []
    for name in names:
        if not name.startswith("demo_") or not name[5:].isdigit():
            raise ValueError("TEST prompt order requires demo_<integer> keys")
        numeric.append(int(name[5:]))
    if len(set(numeric)) != len(numeric):
        raise ValueError("Repeated numeric TEST demo identity")
    fields = ("episode_uid", "demo_key", "role", "length")
    frozen = item["episodes"]
    by_uid = {e["episode_uid"]: e for e in episodes}
    if (len(by_uid) != len(episodes) or len(frozen) != len(episodes)
            or len({e["episode_uid"] for e in frozen}) != len(frozen)
            or {e["episode_uid"] for e in frozen} != by_uid.keys()
            or any(any(e[k] != by_uid[e["episode_uid"]][k] for k in fields) for e in frozen)):
        raise ValueError("Frozen evaluation UID pool differs from the full source pool")
    return record


def _indices(root, source):
    length = source["raw_length"]
    if type(length) is not int or not 2 <= length <= 1_000_000:
        raise ValueError("Evaluation R1 needs physical length 2..1000000")
    raw = _verified_bytes(_bundle_file(root, source["arrays_path"]), source["arrays_sha256"])
    with np.load(io.BytesIO(raw), allow_pickle=False) as stored:
        keys = {"obs_source_index", "act_source_index", "history_end_index",
                "action_has_stored_pre_obs", "terminal_obs_source_index"}
        if set(stored.files) != keys:
            raise ValueError("Unexpected evaluation time array schema")
        arrays = {key: stored[key].copy() for key in keys}
    obs = arrays["obs_source_index"]
    for key in ("obs_source_index", "act_source_index", "history_end_index"):
        if arrays[key].dtype != np.int64 or arrays[key].shape != (length - 1,):
            raise ValueError("Invalid evaluation index shape/dtype")
    terminal, available = arrays["terminal_obs_source_index"], arrays["action_has_stored_pre_obs"]
    if (not np.array_equal(obs, np.arange(length - 1, dtype=np.int64))
            or not np.array_equal(arrays["act_source_index"], obs + 1)
            or not np.array_equal(arrays["history_end_index"], obs)
            or terminal.shape != () or terminal.dtype != np.int64 or int(terminal) != length - 1
            or available.shape != (length,) or available.dtype != np.bool_
            or available[0] or not available[1:].all()
            or source["query_count"] != length - 1
            or source["terminal_obs_source_index"] != length - 1):
        raise ValueError("Evaluation arrays violate the reviewed post-action index contract")
    for array in arrays.values():
        array.setflags(write=False)
    return CausalEpisodeIndices(source, obs, arrays["act_source_index"],
                                arrays["history_end_index"], available, int(terminal))


class EvalCausalReplayContract(CausalReplayContract):
    """TEST-only sibling parser with the existing verified replay-view API.

    Bundle files use the schemas/constants above. ``source_snapshot_file`` has
    split=test, pool=full_source_prompt_pool and files with task_uid/split/path,
    manifest_path/manifest_sha256/canonical_sha256_recorded, source_stat
    {bytes,mtime_ns}, and the full episodes [{episode_uid,demo_key,role,length}].

    ``reviewed_sources_file`` has status=reviewed, source_snapshot_sha256 and
    metadata_strata [{group_index,signature,reviewed_task_uids,
    macro_post_action_supported:true,evidence_files:[{file,sha256}]}]. Signature
    uses the complete existing matching_strata schema, including the actual
    TEST source_directory. Evidence files must be nonempty bundle-local review
    artefacts. Per-UID time evidence uses the existing source-stratum row schema.
    Episodes use the existing pure-time source fields, but this eval schema,
    evidence_type, and split/role/canonical_source_split=test.
    """

    def __init__(self, manifest_path, *, expected_sha256):
        self.manifest_path = str(Path(manifest_path).resolve())
        self.sha256, self.evidence_type = expected_sha256, EVIDENCE_TYPE
        root = Path(self.manifest_path).parent
        manifest = json.loads(_verified_bytes(self.manifest_path, expected_sha256))
        if (manifest.get("schema_version") != SCHEMA_VERSION or manifest.get("purpose") != PURPOSE
                or manifest.get("status") != "complete" or manifest.get("evidence_type") != EVIDENCE_TYPE
                or manifest.get("time_convention") != "obs_after_action"
                or manifest.get("protocol_assumption") != PROTOCOL_ASSUMPTION
                or manifest.get("per_uid_rgb_verified") is not False
                or manifest.get("semantic_labels_generated") is not False):
            raise ValueError("Require a complete evaluation-only reviewed TEST time bundle")

        def read(name, digest):
            return _verified_bytes(_bundle_file(root, name), digest)

        snapshot = json.loads(read(manifest["source_snapshot_file"], manifest["source_snapshot_sha256"]))
        if (snapshot.get("schema_version") != SNAPSHOT_SCHEMA or snapshot.get("split") != "test"
                or snapshot.get("pool") != "full_source_prompt_pool"):
            raise ValueError("Require an evaluation-only full TEST source snapshot")
        self.source_snapshot_sha256 = manifest["source_snapshot_sha256"]
        self.tasks, expected = {}, {}
        physical = set()
        for item in snapshot["files"]:
            task = item["task_uid"]
            if not isinstance(task, str) or not task or task in self.tasks:
                raise ValueError("Duplicate or invalid frozen TEST task")
            _source_manifest(item)
            self.tasks[task] = item
            for episode in item["episodes"]:
                uid = episode["episode_uid"]
                physical_key = (_absolute(item["path"]), episode["demo_key"])
                if (uid in expected or uid != task + "::" + episode["demo_key"]
                        or episode["role"] != "test" or physical_key in physical):
                    raise ValueError("Invalid, duplicate or overlapping TEST episode UID")
                expected[uid] = (item, episode)
                physical.add(physical_key)
        if not expected:
            raise ValueError("The frozen TEST prompt pool is empty")

        reviewed = json.loads(read(manifest["reviewed_sources_file"], manifest["reviewed_sources_sha256"]))
        if (reviewed.get("schema_version") != REVIEW_SCHEMA or reviewed.get("status") != "reviewed"
                or reviewed.get("source_snapshot_sha256") != manifest["source_snapshot_sha256"]):
            raise ValueError("Require independent reviewed TEST sources, not a pending or TRAIN audit")
        groups = {}
        required = {"source_directory", "stored_bddl_parent", "env_bddl_parent", "libero_xml_asset_prefixes",
                    "control_hz", "initial_state_clocks", "seed_and_abs_actions_present"}
        for group in reviewed["metadata_strata"]:
            index, signature = group["group_index"], group["signature"]
            tasks = group["reviewed_task_uids"]
            if (type(index) is not int or index < 0 or index in groups
                    or not required <= signature.keys() or signature["control_hz"] != 20
                    or any(not signature[k] for k in required - {"control_hz"})
                    or not isinstance(tasks, list) or not tasks or len(set(tasks)) != len(tasks)
                    or not set(tasks) <= self.tasks.keys()
                    or group.get("macro_post_action_supported") is not True
                    or not group.get("evidence_files")):
                raise ValueError("Incomplete or unreviewed TEST source stratum")
            for evidence in group["evidence_files"]:
                if not read(evidence["file"], evidence["sha256"]).strip():
                    raise ValueError("Empty independent TEST source review evidence")
            groups[index] = group
        if not groups:
            raise ValueError("No independently reviewed TEST source strata")
        entries = _rows(read(manifest["episodes_jsonl"], manifest["episodes_jsonl_sha256"]), "source_uid")
        evidence = _rows(read(manifest["time_evidence_jsonl"], manifest["time_evidence_jsonl_sha256"]), "source_uid")
        if (entries.keys() != expected.keys() or evidence.keys() != expected.keys()
                or manifest["episode_count"] != len(expected)):
            raise ValueError("Evaluation entries/evidence must cover the complete fixed TEST UID pool")
        self.episodes = {}
        for uid, (source, _) in entries.items():
            item, episode = expected[uid]
            row, digest = evidence[uid]
            stat = item["source_stat"]
            if (source.get("schema_version") != SCHEMA_VERSION or source.get("evidence_type") != EVIDENCE_TYPE
                    or any(source.get(k) != "test" for k in ("split", "role", "canonical_source_split"))
                    or source.get("time_convention") != "obs_after_action"
                    or source.get("per_uid_rgb_verified") is not False
                    or source.get("effect_labels_generated") is not False
                    or source.get("imitation_quality_verified") is not False
                    or source.get("terminal_success") is not None
                    or source.get("terminal_action_source_index") is not None
                    or source.get("source_hash_kind") != "published_manifest_sha256"
                    or source.get("task_uid") != item["task_uid"]
                    or source.get("raw_length") != episode["length"]
                    or source.get("source_hash") != item["manifest_sha256"]
                    or source.get("manifest_path") != item["manifest_path"]
                    or source.get("source_path") != item["path"]
                    or source.get("canonical_sha256_recorded") != item["canonical_sha256_recorded"]
                    or source.get("source_stat") != {"size_bytes": stat["bytes"], "mtime_ns": stat["mtime_ns"]}
                    or source.get("time_evidence_sha256") != digest
                    or any(row.get(k) != source.get(k) for k in ("source_uid", "task_uid", "role", "raw_length", "source_hash"))):
                raise ValueError("Evaluation episode identity/evidence differs from its frozen TEST source")
            matches = matching_strata(row["source_signature"], reviewed)
            if (not matches or row.get("matching_stratum_ids") != matches
                    or row.get("source_stratum_id") != matches[0]
                    or source.get("source_stratum_id") != matches[0]
                    or item["task_uid"] not in groups[matches[0]]["reviewed_task_uids"]):
                raise ValueError("TEST signature/task is outside its independently reviewed source stratum")
            check_lowdim_evidence(row, source["raw_length"])
            self.episodes[uid] = _indices(root, source)
        if sum(r.logical_length for r in self.episodes.values()) != manifest["query_count"]:
            raise ValueError("Evaluation bundle query count mismatch")
        self._verified_canonical = set()

    @property
    def task_records(self):
        """Detached metadata for selecting all suite tasks from the pinned pool."""
        return tuple(copy.deepcopy(item) for item in self.tasks.values())

    def _validate_source(self, item):
        _source_manifest(item)  # Detect source-manifest changes after construction.
        path = Path(item["path"])
        expected = item["source_stat"]
        before = path.stat()
        if (before.st_size, before.st_mtime_ns) != (expected["bytes"], expected["mtime_ns"]):
            raise ValueError("TEST canonical source changed after its time audit")
        if item["task_uid"] not in self._verified_canonical:
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            after = path.stat()
            if (digest.hexdigest() != item["canonical_sha256_recorded"]
                    or (after.st_size, after.st_mtime_ns) != (before.st_size, before.st_mtime_ns)):
                raise ValueError("TEST canonical SHA256 mismatch or source changed during verification")
            self._verified_canonical.add(item["task_uid"])

    def validate_task_episodes(self, episodes):
        """Runner preflight: exactly one whole TEST task, with numeric demo order."""
        episodes = tuple(episodes)
        tasks = {e.task_uid for e in episodes}
        if len(tasks) != 1 or not tasks <= self.tasks.keys():
            raise ValueError("Evaluation runner requires exactly one reviewed TEST task")
        item = self.tasks[next(iter(tasks))]
        ordered = sorted(item["episodes"], key=lambda e: int(e["demo_key"][5:]))
        if [e.episode_uid for e in episodes] != [e["episode_uid"] for e in ordered]:
            raise ValueError("Evaluation runner requires the full TEST prompt pool in native numeric demo order")
        for episode in episodes:
            self.validate_episode(episode)

    def validate_episode(self, episode):
        if episode.role != "test" or episode.episode_uid not in self.episodes:
            raise ValueError("Evaluation-only contract rejects train/val or unreviewed TEST UID")
        record = self.episodes[episode.episode_uid]
        source = record.source
        if (source["task_uid"] != episode.task_uid or source["raw_length"] != episode.length
                or episode.episode_uid != episode.task_uid + "::" + episode.demo_key
                or _absolute(source["source_path"]) != _absolute(episode.path)):
            raise ValueError("Evaluation episode differs from its reviewed TEST identity")
        self._validate_source(self.tasks[episode.task_uid])
        return record
