"""R1 time indices of relocation-augmented episodes (tools/ksp11/gen_aug_demos.py). EXEC-FIX aug plumbing (Fable
2026-10-20 b).

The reviewed natural sidecar (CausalReplayContract) cannot admit these files, and the generated-data bundle
(ksp.datagen ksp_generated_post_action_v1) assumes the post-action layout. gen_aug_demos.rollout records obs[k]
BEFORE env.step(actions[k]) (states[k], obs[k], actions[k] at the same instant), i.e. 'obs_before_action'; the
natural canonical files store obs[k] AFTER actions[k] ('obs_after_action'). tools/ksp11/train_ksp11.py detects the
layout of every aug demo with the rule of tools/data256/render_core.post_action_mapping (joint_states[:-1] ==
states[1:, 1:8]) - the same rule render256 and gen_k11_labels used for the 256 frames and the labels of these files -
and writes a bundle {evidence_type k11_relocation_aug_time_v1, files: [{manifest_path, manifest_sha256,
canonical_path, source_stat, time_convention}]} into the run directory; CanonicalLiberoDataset loads it through
extra_causal_sidecars (build_causal_contract) next to the natural contract.

Logical step t of an episode pairs observation obs_source_index[t] with action act_source_index[t]:
  obs_after_action  (natural layout): obs t, action t + 1, L - 1 steps   (= post_action_indices)
  obs_before_action (aug layout):     obs t, action t,     L steps
so both pair an observation with the action taken FROM it. terminal_obs_source_index = L - 1 in both (for
obs_before_action that frame precedes the last action; R1 has no goal images, the field is only a receipt).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tsbpp.causal_replay import CausalEpisodeIndices, CausalReplayContract, _verified_bytes
from tsbpp.stat_identity import mtime_matches

AUG_TIME_EVIDENCE_TYPE = "k11_relocation_aug_time_v1"
AUG_TIME_SCHEMA = "tsbpp-aug-time-indices-1"
TIME_CONVENTIONS = ("obs_before_action", "obs_after_action")


def aug_time_indices(length, convention):
    if isinstance(length, bool) or not isinstance(length, (int, np.integer)) or not 2 <= int(length) <= 1_000_000:
        raise ValueError("Aug episode length must be an integer in 2..1000000")
    length = int(length)
    if convention == "obs_before_action":
        obs = np.arange(length, dtype=np.int64)
        act = obs.copy()
        available = np.ones(length, dtype=np.bool_)
    elif convention == "obs_after_action":
        obs = np.arange(length - 1, dtype=np.int64)
        act = obs + 1
        available = np.arange(length) > 0
    else:
        raise ValueError(f"time_convention must be one of {TIME_CONVENTIONS}")
    return dict(obs_source_index=obs, act_source_index=act, history_end_index=obs.copy(),
                action_has_stored_pre_obs=available, terminal_obs_source_index=length - 1)


class AugTimeContract(CausalReplayContract):
    """Loads a k11_relocation_aug_time_v1 bundle (pinned by SHA256); validate_episode / sha256 / episodes like the
    reviewed contract (Hdf5ReplayView and MultiCausalReplayContract use nothing else)."""

    def __init__(self, manifest_path, *, expected_sha256):  # noqa: D401 - deliberately not calling super
        self.manifest_path = str(Path(manifest_path).resolve())
        self.sha256 = expected_sha256
        self.evidence_type = AUG_TIME_EVIDENCE_TYPE
        bundle = json.loads(_verified_bytes(self.manifest_path, expected_sha256))
        if (bundle.get("status") != "complete" or bundle.get("schema_version") != AUG_TIME_SCHEMA
                or bundle.get("evidence_type") != AUG_TIME_EVIDENCE_TYPE
                or bundle.get("semantic_labels_generated") is not False):
            raise ValueError("Require a complete k11_relocation_aug_time_v1 bundle")
        self.episodes = {}
        for item in bundle["files"]:
            convention = item["time_convention"]
            record = json.loads(_verified_bytes(item["manifest_path"], item["manifest_sha256"]))
            canonical = Path(item["canonical_path"]).resolve()
            if Path(record.get("canonical_path") or record["canonical"]["path"]).resolve() != canonical:
                raise ValueError(f"Aug manifest {item['manifest_path']} names another canonical file")
            for episode in record["episodes"]:
                uid, length = episode["episode_uid"], episode["length"]
                if uid in self.episodes:
                    raise ValueError(f"Duplicate aug episode UID {uid!r}")
                if episode["role"] != "train" or uid != record["task_uid"] + "::" + episode["demo_key"]:
                    raise ValueError(f"Aug episode {uid!r} must be train-role task_uid::demo_key")
                arrays = aug_time_indices(length, convention)
                for value in arrays.values():
                    if isinstance(value, np.ndarray):
                        value.setflags(write=False)
                source = dict(source_uid=uid, task_uid=record["task_uid"], split="train", role="train",
                              raw_length=int(length), source_path=str(canonical), source_stat=item["source_stat"],
                              manifest_path=str(item["manifest_path"]), source_hash=item["manifest_sha256"],
                              source_hash_kind="published_manifest_sha256", canonical_sha256_recorded=None,
                              time_convention=convention, evidence_type=AUG_TIME_EVIDENCE_TYPE,
                              query_count=len(arrays["obs_source_index"]),
                              terminal_obs_source_index=arrays["terminal_obs_source_index"])
                self.episodes[uid] = CausalEpisodeIndices(
                    source, arrays["obs_source_index"], arrays["act_source_index"], arrays["history_end_index"],
                    arrays["action_has_stored_pre_obs"], int(arrays["terminal_obs_source_index"]))
        if not self.episodes or len(self.episodes) != bundle["episode_count"]:
            raise ValueError("Aug time bundle episode count mismatch")

    def validate_episode(self, episode):
        record = self.episodes.get(episode.episode_uid)
        if record is None:
            raise ValueError(f"No aug time indices for episode {episode.episode_uid!r}")
        source = record.source
        if (episode.role != "train" or source["task_uid"] != episode.task_uid
                or source["raw_length"] != episode.length
                or episode.episode_uid != episode.task_uid + "::" + episode.demo_key
                or Path(source["source_path"]).resolve() != Path(episode.path).resolve()):
            raise ValueError("Selected episode differs from the aug time-bundle identity")
        stat, expected = Path(episode.path).stat(), source["source_stat"]
        if stat.st_size != expected["size_bytes"] or not mtime_matches(stat.st_mtime_ns, expected["mtime_ns"]):
            raise ValueError(f"Aug canonical file changed since preparation: {episode.path}")
        return record


__all__ = ["AUG_TIME_EVIDENCE_TYPE", "AUG_TIME_SCHEMA", "TIME_CONVENTIONS", "aug_time_indices", "AugTimeContract"]
