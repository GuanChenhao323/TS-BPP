"""R1 post-action time sidecars for KSP-generated canonical episodes.

Generated episodes satisfy the ``obs_after_action`` convention BY CONSTRUCTION:
the recorder (recorder.py) stores states[k] before actions[k] and obs[k] as the
observation returned by env.step(actions[k]) -- the same layout create_dataset.py
produces, but recorded online instead of replayed. The reviewed natural-data
bundles (rgb_action_replay_suite_v1 / source_stratum_protocol_v1) cannot admit
these files, so this module defines a third evidence type
``ksp_generated_post_action_v1`` with identical arrays (post_action_indices).

``GeneratedPostActionContract`` and ``MultiCausalReplayContract`` subclass
``tsbpp.causal_replay.CausalReplayContract`` so ``Hdf5ReplayView`` accepts them
(it only uses ``validate_episode`` and ``sha256``). CanonicalLiberoDataset still
builds its own single contract from one manifest path; wiring the multi
contract into it is one of the required tsbpp changes listed in the README.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import io
import json
from numbers import Integral
from pathlib import Path
import sys
from typing import Iterable, Sequence

import numpy as np

from tsbpp.causal_replay import (SCHEMA_VERSION, CausalEpisodeIndices, CausalReplayContract,
                                 _bundle_file, _verified_bytes)

from .constants import TIME_EVIDENCE_TYPE


def post_action_indices(raw_length):
    """Identical to tools/causal_time_sidecar.post_action_indices (tested for equality)."""
    if isinstance(raw_length, bool) or not isinstance(raw_length, Integral) or not 1 <= raw_length <= 1_000_000:
        raise ValueError("raw_length must be an integer in 1..1000000")
    obs = np.arange(raw_length - 1, dtype=np.int64)
    return {"obs_source_index": obs,
            "act_source_index": obs + 1,
            "history_end_index": obs.copy(),
            "action_has_stored_pre_obs": np.arange(raw_length) > 0,
            "terminal_obs_source_index": np.asarray(raw_length - 1, dtype=np.int64)}


def _sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_generated_time_bundle(published: Sequence[dict], out_dir):
    """published: one dict per canonical episode with episode_uid, task_uid, demo_key,
    role ('train'), length, canonical_path, manifest_path, ksp_data_kind.
    Manifest SHA, canonical SHA and file stat are read now and pinned."""
    out_dir = Path(out_dir)
    uids = [p["episode_uid"] for p in published]
    if not published or len(set(uids)) != len(uids):
        raise ValueError("Require distinct, nonempty episode UIDs")
    manifest_cache = {}
    entries = []
    out_dir.mkdir(parents=True, exist_ok=False)
    for item in published:
        if item["role"] != "train":
            raise ValueError("Generated KSP episodes are train-role only")
        if item["episode_uid"] != item["task_uid"] + "::" + item["demo_key"]:
            raise ValueError("episode_uid must be task_uid::demo_key")
        mpath = str(Path(item["manifest_path"]).resolve())
        if mpath not in manifest_cache:
            raw = Path(mpath).read_bytes()
            manifest_cache[mpath] = (hashlib.sha256(raw).hexdigest(), json.loads(raw))
        msha, manifest = manifest_cache[mpath]
        canonical = Path(manifest["canonical_path"]).resolve()
        if canonical != Path(item["canonical_path"]).resolve() or not manifest.get("ksp_generated"):
            raise ValueError("Published item disagrees with its generated manifest")
        stat = canonical.stat()
        indices = post_action_indices(int(item["length"]))
        name = "episode_" + hashlib.sha256(item["episode_uid"].encode()).hexdigest()[:20] + ".npz"
        buf = io.BytesIO()
        np.savez_compressed(buf, **indices)
        data = buf.getvalue()
        with (out_dir / name).open("xb") as stream:
            stream.write(data)
        entries.append({"source_uid": item["episode_uid"], "task_uid": item["task_uid"],
                        "split": "train", "role": "train", "canonical_source_split": "train",
                        "raw_length": int(item["length"]), "evidence_type": TIME_EVIDENCE_TYPE,
                        "ksp_data_kind": item["ksp_data_kind"],
                        "source_path": str(canonical),
                        "source_stat": {"size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns},
                        "source_hash": msha, "source_hash_kind": "published_manifest_sha256",
                        "manifest_path": mpath, "canonical_sha256_recorded": manifest["canonical"]["sha256"],
                        "schema_version": SCHEMA_VERSION, "time_convention": "obs_after_action",
                        "arrays_path": name, "arrays_sha256": hashlib.sha256(data).hexdigest(),
                        "query_count": int(item["length"]) - 1,
                        "terminal_obs_source_index": int(item["length"]) - 1,
                        "terminal_action_source_index": None, "terminal_success": None,
                        "effect_labels_generated": False, "imitation_quality_verified": False})
    jsonl = "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in entries).encode()
    with (out_dir / "episodes.jsonl").open("xb") as stream:
        stream.write(jsonl)
    manifest = {"schema_version": SCHEMA_VERSION, "status": "complete", "evidence_type": TIME_EVIDENCE_TYPE,
                "created_utc": datetime.now(timezone.utc).isoformat(), "command": sys.argv,
                "role_counts": {"train": len(entries)}, "episode_count": len(entries),
                "query_count": sum(e["query_count"] for e in entries),
                "episodes_jsonl": "episodes.jsonl", "episodes_jsonl_sha256": hashlib.sha256(jsonl).hexdigest(),
                "protocol_assumption": ("Recorder stores states[k] before actions[k] and obs[k] returned by "
                                        "env.step(actions[k]) after dropping the first 5 steps, i.e. the "
                                        "create_dataset.py layout recorded online; post-action indices hold "
                                        "by construction. Not an RGB replay audit; no success labels."),
                "semantic_labels_generated": False}
    pending = out_dir / "manifest.pending.json"
    with pending.open("x") as stream:
        json.dump(manifest, stream, indent=2)
        stream.write("\n")
    pending.rename(out_dir / "manifest.json")
    return manifest


class GeneratedPostActionContract(CausalReplayContract):
    """Loads a ``ksp_generated_post_action_v1`` bundle (pinned by SHA256)."""

    def __init__(self, manifest_path, *, expected_sha256):  # noqa: D401 - deliberately not calling super
        self.manifest_path = str(Path(manifest_path).resolve())
        self.sha256 = expected_sha256
        self.evidence_type = TIME_EVIDENCE_TYPE
        root = Path(self.manifest_path).parent
        manifest = json.loads(_verified_bytes(self.manifest_path, expected_sha256))
        if (manifest.get("status") != "complete" or manifest.get("schema_version") != SCHEMA_VERSION
                or manifest.get("evidence_type") != TIME_EVIDENCE_TYPE
                or manifest.get("semantic_labels_generated") is not False):
            raise ValueError("Require a complete ksp_generated_post_action_v1 bundle")
        jsonl = _verified_bytes(_bundle_file(root, manifest["episodes_jsonl"]), manifest["episodes_jsonl_sha256"])
        entries = [json.loads(line) for line in jsonl.splitlines() if line.strip()]
        if not entries or len(entries) != manifest["episode_count"]:
            raise ValueError("Generated sidecar episode count mismatch")
        self.episodes = {}
        for source in entries:
            uid, length = source["source_uid"], source["raw_length"]
            if uid in self.episodes:
                raise ValueError("Duplicate episode UID in generated sidecar")
            if (source.get("split") != "train" or source.get("role") != "train"
                    or source.get("evidence_type") != TIME_EVIDENCE_TYPE
                    or source.get("schema_version") != SCHEMA_VERSION
                    or source.get("time_convention") != "obs_after_action"
                    or source.get("source_hash_kind") != "published_manifest_sha256"
                    or source.get("terminal_action_source_index") is not None
                    or source.get("terminal_success") is not None
                    or source.get("effect_labels_generated") is not False
                    or source.get("imitation_quality_verified") is not False):
                raise ValueError("Generated sidecar entry violates the post-action contract")
            if isinstance(length, bool) or not isinstance(length, int) or not 2 <= length <= 1_000_000:
                raise ValueError("Invalid generated episode length")
            data = _verified_bytes(_bundle_file(root, source["arrays_path"]), source["arrays_sha256"])
            expected = post_action_indices(length)
            with np.load(io.BytesIO(data), allow_pickle=False) as stored:
                if set(stored.files) != set(expected):
                    raise ValueError("Unexpected generated sidecar array schema")
                arrays = {k: stored[k].copy() for k in expected}
            for key, value in expected.items():
                if arrays[key].dtype != value.dtype or not np.array_equal(arrays[key], value):
                    raise ValueError("Generated sidecar arrays differ from post_action_indices")
            if source["query_count"] != length - 1 or source["terminal_obs_source_index"] != length - 1:
                raise ValueError("Generated sidecar counts inconsistent")
            for array in arrays.values():
                array.setflags(write=False)
            self.episodes[uid] = CausalEpisodeIndices(source, arrays["obs_source_index"], arrays["act_source_index"],
                                                      arrays["history_end_index"], arrays["action_has_stored_pre_obs"],
                                                      int(arrays["terminal_obs_source_index"]))
        if sum(r.logical_length for r in self.episodes.values()) != manifest["query_count"]:
            raise ValueError("Generated sidecar query count mismatch")

    def validate_episode(self, episode):
        if episode.episode_uid not in self.episodes:
            raise ValueError(f"No generated causal sidecar for episode {episode.episode_uid!r}")
        record = self.episodes[episode.episode_uid]
        source = record.source
        if (episode.role != "train" or source["task_uid"] != episode.task_uid
                or source["raw_length"] != episode.length
                or episode.episode_uid != episode.task_uid + "::" + episode.demo_key
                or Path(source["source_path"]).resolve() != Path(episode.path).resolve()):
            raise ValueError("Selected episode differs from the generated causal source identity")
        manifest = json.loads(_verified_bytes(source["manifest_path"], source["source_hash"]))
        if (manifest.get("status") != "success" or manifest.get("verified") is not True
                or manifest.get("canonical_published") is not True or manifest.get("ksp_generated") is not True
                or manifest.get("split") != "train" or manifest.get("task_uid") != episode.task_uid
                or manifest.get("canonical", {}).get("sha256") != source["canonical_sha256_recorded"]
                or Path(manifest["canonical_path"]).resolve() != Path(episode.path).resolve()):
            raise ValueError("Generated source manifest no longer matches the canonical file")
        matches = [e for e in manifest["episodes"] if e["episode_uid"] == episode.episode_uid]
        if (len(matches) != 1 or matches[0]["role"] != "train" or matches[0]["demo_key"] != episode.demo_key
                or matches[0]["length"] != episode.length):
            raise ValueError("Generated episode role/length differs from its manifest")
        stat, expected = Path(episode.path).stat(), source["source_stat"]
        if (stat.st_size, stat.st_mtime_ns) != (expected["size_bytes"], expected["mtime_ns"]):
            raise ValueError("Generated canonical file changed since sidecar creation")
        return record


class MultiCausalReplayContract(CausalReplayContract):
    """Union of disjoint contracts (e.g. natural source-stratum + generated)."""

    def __init__(self, contracts: Sequence[CausalReplayContract]):  # noqa: D401
        if not contracts or any(not isinstance(c, CausalReplayContract) for c in contracts):
            raise ValueError("Require one or more CausalReplayContract instances")
        self.contracts = tuple(contracts)
        self.sha256 = hashlib.sha256("\n".join(sorted(c.sha256 for c in contracts)).encode()).hexdigest()
        self.manifest_path = None
        self.evidence_type = "multi:" + ",".join(sorted({c.evidence_type for c in contracts}))
        self.episodes, self._owner = {}, {}
        for contract in self.contracts:
            for uid, record in contract.episodes.items():
                if uid in self.episodes:
                    raise ValueError(f"Episode {uid!r} appears in two causal contracts")
                self.episodes[uid] = record
                self._owner[uid] = contract

    def validate_episode(self, episode):
        owner = self._owner.get(episode.episode_uid)
        if owner is None:
            raise ValueError(f"R1 has no causal sidecar for episode {episode.episode_uid!r}")
        return owner.validate_episode(episode)
