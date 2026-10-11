"""Pure helpers for wiring generated KSP data into the R1 dataset/batching.

These do not modify tsbpp; they implement the exact behaviour the README asks
the dataset owner to add (see "Required changes outside datagen"):

* ``is_task_error_correction`` (EC, query-only): upstream sampler semantics --
  never chosen as a prompt; R1 already filters prompts with
  ``replay.is_task_error_correction`` once the meta array exists.
* ``prompt_only`` (B2 detours, prompt-pool only): never a query. Remove their
  rows from ``sampler.indices`` (and hence from every query plan) while keeping
  them in the prompt candidate set; optionally reweight prompt choice so
  natural and detour prompts are each drawn with probability 1/2.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, Mapping, Sequence

import numpy as np

from .constants import FLAG_EC, FLAG_KIND, FLAG_PROMPT_ONLY, KIND_NATURAL


def episode_flags_from_manifests(manifests: Iterable) -> Dict[str, dict]:
    """episode_uid -> {is_task_error_correction, prompt_only, ksp_data_kind}.

    Natural manifests (no flags) give False/False/'natural'. A record that is
    both EC and prompt-only is rejected (it could never be sampled).
    """
    flags = {}
    for source in manifests:
        record = source if isinstance(source, Mapping) else json.loads(Path(source).read_text())
        for item in record["episodes"]:
            ec = bool(item.get(FLAG_EC, False))
            po = bool(item.get(FLAG_PROMPT_ONLY, False))
            if ec and po:
                raise ValueError(f"{item['episode_uid']}: EC and prompt-only are mutually exclusive")
            if (ec or po) and item["role"] != "train":
                raise ValueError(f"{item['episode_uid']}: generated episodes must be train-role")
            if item["episode_uid"] in flags:
                raise ValueError(f"Duplicate episode uid {item['episode_uid']}")
            flags[item["episode_uid"]] = {FLAG_EC: ec, FLAG_PROMPT_ONLY: po,
                                          FLAG_KIND: item.get(FLAG_KIND, KIND_NATURAL)}
    return flags


def meta_flag_arrays(episode_uids: Sequence[str], flags: Mapping[str, dict]) -> Dict[str, np.ndarray]:
    """Arrays in replay episode order (one canonical task segment per episode).

    Returns is_task_error_correction / is_episode_error_correction /
    is_task_prompt_only (bool). Put the EC arrays into ``replay.meta`` ONLY when
    any is True, so natural-only views keep ``is_task_error_correction is None``
    (bit-identical R0/R1 behaviour).
    """
    ec = np.array([flags.get(u, {}).get(FLAG_EC, False) for u in episode_uids], dtype=np.bool_)
    po = np.array([flags.get(u, {}).get(FLAG_PROMPT_ONLY, False) for u in episode_uids], dtype=np.bool_)
    return {"is_task_error_correction": ec, "is_episode_error_correction": ec.copy(),
            "is_task_prompt_only": po}


def filter_prompt_only_queries(indices: np.ndarray, is_task_prompt_only: np.ndarray) -> np.ndarray:
    """Drop native sampler rows (within_idx, episode_idx, task_idx) of prompt-only tasks."""
    rows = np.asarray(indices)
    if rows.ndim != 2 or rows.shape[1] != 3:
        raise ValueError("Expected native (N, 3) sampler indices")
    if not len(rows):
        return rows
    keep = ~np.asarray(is_task_prompt_only, dtype=np.bool_)[rows[:, 2].astype(np.int64)]
    return rows[keep]


def prompt_choice_probabilities(prompt_tasks: np.ndarray, is_task_prompt_only: np.ndarray,
                                detour_fraction: float = 0.5) -> np.ndarray:
    """Probabilities over eligible prompt candidates: natural vs detour pools at
    (1 - detour_fraction) : detour_fraction, uniform within each pool. Falls back
    to uniform when one pool is empty (e.g. B2 dropped by the probe)."""
    tasks = np.asarray(prompt_tasks, dtype=np.int64)
    po = np.asarray(is_task_prompt_only, dtype=np.bool_)[tasks]
    n_po, n_nat = int(po.sum()), int((~po).sum())
    if not len(tasks):
        return np.zeros(0)
    if n_po == 0 or n_nat == 0:
        return np.full(len(tasks), 1.0 / len(tasks))
    p = np.where(po, detour_fraction / n_po, (1.0 - detour_fraction) / n_nat)
    return p / p.sum()


def quota_counts(episode_roles: Sequence[str], flags: Sequence[dict]) -> Dict[str, int]:
    """Per-task counts for the 20/5 quota check: only natural episodes count."""
    out = {"train": 0, "val": 0, "test": 0, "ec": 0, "prompt_only": 0}
    for role, f in zip(episode_roles, flags):
        if f.get(FLAG_EC):
            out["ec"] += 1
        elif f.get(FLAG_PROMPT_ONLY):
            out["prompt_only"] += 1
        else:
            out[role] += 1
    return out
