"""Per-step action-feasibility sidecar aligned to canonical episodes.

Bundle layout (new directory, manifest published last, like the causal sidecar):
  manifest.json            schema, envelope, thresholds, x-range, counts, jsonl sha
  episodes.jsonl           one row per episode: uid, task, canonical path/sha, length,
                           npz name + sha, per-demo summary, far-target score
  episode_<sha20>.npz      action_feasible[T] bool (+ per-criterion bools, magnitudes)

``action_feasible[k]`` is indexed like the canonical ``actions`` dataset (raw
index k). How a dataset turns it into the batch key ``action_feasible`` of
shape (B, 16):

  1. Build one logical array per episode exactly like the replay's 'action'
     array: R0 (native) -> raw labels; R1 (r1_post_action) ->
     raw_labels[record.act_source_index] (raw indices 1..T-1).
  2. Concatenate in the replay's episode order (same as replay['action']).
  3. For a query sample whose sampler row gives logical start index
     s = task_data_ends[task] - task_lengths[task] + current_within_segment_idx
     and logical end e = task_data_ends[task], take
     logical[s : min(e, s + (16-1)*down + 1) : down] and, when shorter than 16,
     right-pad by repeating its LAST element (identical to the native action
     padding, which repeats the last action).
  4. Multiply the per-step diffusion loss by this mask (KSP v4 c: l_b sums
     m_{b,k} ||eps_hat - eps||^2 over k / max(sum_k m_{b,k}, 1)).
Episodes absent from the sidecar (e.g. Tier 1 runs) use all-True.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import sys
from datetime import datetime, timezone
from typing import Dict, Iterable, Mapping, Optional, Sequence

import numpy as np

from .constants import ACTION_HORIZON, FEASIBILITY_SCHEMA

LABEL_KEYS = ("action_feasible", "dpos_ok", "drot_ok", "box_ok")
FLOAT_KEYS = ("commanded_dpos_m", "commanded_drot_rad", "achieved_dpos_m", "achieved_drot_rad")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_feasibility_sidecar(out_dir, episodes: Sequence[dict], *, envelope: dict, provenance: dict):
    """episodes: dicts with episode_uid, task_uid, role, length, canonical_path,
    canonical_sha256 (recorded), labels (dict of arrays from envelope.label_steps),
    summary (envelope.demo_summary), far (envelope.far_target_score) and any extra JSON fields."""
    out_dir = Path(out_dir)
    uids = [e["episode_uid"] for e in episodes]
    if not episodes or len(set(uids)) != len(uids):
        raise ValueError("Require distinct, nonempty episode UIDs")
    out_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    for e in episodes:
        labels = e["labels"]
        T = int(e["length"])
        arrays = {}
        for key in LABEL_KEYS:
            arr = np.asarray(labels[key], dtype=np.bool_)
            if arr.shape != (T,):
                raise ValueError(f"{e['episode_uid']}: {key} must have shape ({T},)")
            arrays[key] = arr
        for key in FLOAT_KEYS:
            if key in labels:
                arrays[key] = np.asarray(labels[key], dtype=np.float32).reshape(T)
        name = "episode_" + _sha(e["episode_uid"].encode())[:20] + ".npz"
        buf = io.BytesIO()
        np.savez_compressed(buf, **arrays)
        raw = buf.getvalue()
        with (out_dir / name).open("xb") as stream:
            stream.write(raw)
        row = {k: v for k, v in e.items() if k != "labels"}
        row.update(schema=FEASIBILITY_SCHEMA, arrays_path=name, arrays_sha256=_sha(raw))
        rows.append(row)
    jsonl = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode()
    with (out_dir / "episodes.jsonl").open("xb") as stream:
        stream.write(jsonl)
    n_inf = sum(bool(r["summary"]["infeasible"]) for r in rows)
    manifest = {"schema": FEASIBILITY_SCHEMA, "status": "complete",
                "created_utc": datetime.now(timezone.utc).isoformat(), "command": sys.argv,
                "envelope": envelope, "provenance": provenance,
                "episode_count": len(rows), "infeasible_episode_count": n_inf,
                "infeasible_episode_fraction": n_inf / len(rows),
                "step_count": int(sum(r["length"] for r in rows)),
                "infeasible_step_count": int(sum(r["summary"]["n_infeasible_steps"] for r in rows)),
                "episodes_jsonl": "episodes.jsonl", "episodes_jsonl_sha256": _sha(jsonl),
                "index_convention": "action_feasible[k] aligns with canonical actions[k] (raw index).",
                "batch_key": {"name": "action_feasible", "shape": "(B, 16)",
                              "recipe": "see ksp.datagen.feasibility_sidecar module docstring"}}
    pending = out_dir / "manifest.pending.json"
    with pending.open("x") as stream:
        json.dump(manifest, stream, indent=2, sort_keys=True)
        stream.write("\n")
    pending.rename(out_dir / "manifest.json")
    return manifest


@dataclass
class FeasibilitySidecar:
    manifest: dict
    rows: Dict[str, dict]
    root: Path
    sha256: str

    def raw_labels(self, episode_uid: str, key: str = "action_feasible") -> np.ndarray:
        row = self.rows[episode_uid]
        raw = (self.root / row["arrays_path"]).read_bytes()
        if _sha(raw) != row["arrays_sha256"]:
            raise ValueError(f"Feasibility array hash mismatch: {episode_uid}")
        with np.load(io.BytesIO(raw), allow_pickle=False) as stored:
            arr = stored[key].copy()
        if arr.shape != (row["length"],):
            raise ValueError("Stored label length mismatch")
        arr.setflags(write=False)
        return arr


def load_feasibility_sidecar(manifest_path, expected_sha256: str) -> FeasibilitySidecar:
    manifest_path = Path(manifest_path)
    raw = manifest_path.read_bytes()
    if _sha(raw) != expected_sha256:
        raise ValueError("Feasibility manifest SHA256 mismatch")
    manifest = json.loads(raw)
    if manifest.get("schema") != FEASIBILITY_SCHEMA or manifest.get("status") != "complete":
        raise ValueError("Not a complete feasibility sidecar")
    root = manifest_path.parent
    jsonl = (root / manifest["episodes_jsonl"]).read_bytes()
    if _sha(jsonl) != manifest["episodes_jsonl_sha256"]:
        raise ValueError("Feasibility episodes.jsonl SHA256 mismatch")
    rows = {}
    for line in jsonl.splitlines():
        if line.strip():
            row = json.loads(line)
            if row["episode_uid"] in rows:
                raise ValueError("Duplicate episode in feasibility sidecar")
            rows[row["episode_uid"]] = row
    if len(rows) != manifest["episode_count"]:
        raise ValueError("Feasibility episode count mismatch")
    return FeasibilitySidecar(manifest, rows, root, expected_sha256)


# ----------------------------------------------------------------------------
# alignment with the replay view
# ----------------------------------------------------------------------------


def logical_labels(raw: np.ndarray, act_source_index: Optional[np.ndarray] = None) -> np.ndarray:
    raw = np.asarray(raw, dtype=np.bool_)
    if act_source_index is None:
        return raw.copy()
    idx = np.asarray(act_source_index, dtype=np.int64)
    if idx.size and (idx.min() < 0 or idx.max() >= len(raw)):
        raise IndexError("act_source_index outside the raw episode")
    return raw[idx]


def build_logical_feasibility(episodes: Sequence, sidecar: Optional[FeasibilitySidecar],
                              causal_records: Optional[Sequence] = None, *,
                              missing: str = "true") -> np.ndarray:
    """Concatenate logical labels in replay episode order.

    episodes: objects with ``episode_uid`` and ``length`` (EpisodeRef works);
    causal_records: parallel R1 records with ``act_source_index`` or None (R0).
    missing: 'true' -> all-True for episodes absent from the sidecar; 'error' -> raise.
    """
    parts = []
    for i, ep in enumerate(episodes):
        record = None if causal_records is None else causal_records[i]
        if sidecar is not None and ep.episode_uid in sidecar.rows:
            raw = sidecar.raw_labels(ep.episode_uid)
            if len(raw) != ep.length:
                raise ValueError(f"Sidecar length differs for {ep.episode_uid}")
        elif missing == "true":
            raw = np.ones(ep.length, dtype=np.bool_)
        else:
            raise KeyError(f"No feasibility labels for {ep.episode_uid}")
        parts.append(logical_labels(raw, None if record is None else record.act_source_index))
    out = np.concatenate(parts) if parts else np.zeros(0, np.bool_)
    out.setflags(write=False)
    return out


def feasibility_window(logical: np.ndarray, start: int, end: int, horizon: int = ACTION_HORIZON,
                       down_sample: int = 1) -> np.ndarray:
    """Mask for one query sample; mirrors the native action slice and edge padding."""
    if not 0 <= start < end <= len(logical):
        raise IndexError("Invalid window bounds")
    stop = min(end, start + (horizon - 1) * down_sample + 1)
    out = np.asarray(logical[start:stop:down_sample], dtype=np.bool_)
    if len(out) < horizon:
        out = np.concatenate([out, np.repeat(out[-1:], horizon - len(out))])
    return out


def batch_feasibility(logical: np.ndarray, sampler_rows: np.ndarray, task_data_ends, task_lengths,
                      horizon: int = ACTION_HORIZON, down_sample: int = 1) -> np.ndarray:
    """(B, horizon) masks from native sampler rows (current_within_segment_idx, episode_idx, task_idx)."""
    rows = np.asarray(sampler_rows, dtype=np.int64).reshape(-1, 3)
    ends = np.asarray(task_data_ends, dtype=np.int64)
    lengths = np.asarray(task_lengths, dtype=np.int64)
    out = np.empty((len(rows), horizon), dtype=np.bool_)
    for b, (within, _episode, task) in enumerate(rows):
        start = ends[task] - lengths[task] + within
        out[b] = feasibility_window(logical, int(start), int(ends[task]), horizon, down_sample)
    return out
