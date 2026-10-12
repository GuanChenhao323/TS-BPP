"""Publish generated raw task files as canonical HDF5 + manifests + R1 time sidecar.

Canonical file per (mode, task):
  <canonical_root>/ksp_generated/<ec|b2_detour>/<natural relative_path>
  <same>.manifest.json  -- same schema as compact_libero_hdf5/acquire_libero manifests
                           (status/verified/canonical_published/task_uid/split/
                           canonical_path/canonical{path,bytes,sha256}/episodes[...]/
                           language/selection/output_bytes) plus:
     manifest:  ksp_generated=true, ksp_schema, ksp_mode, ksp_source_raw{path,sha256},
                ksp_natural_manifest{path,sha256}, ksp_ec_span_mode
     episodes:  role='train', is_task_error_correction (EC), prompt_only (B2),
                ksp_data_kind, ksp_span=[start, stop) in raw indices, ksp_raw_length
EC episodes are the recovery span by default (raw_io.ec_span); B2 episodes are
copied whole. Every copied array is verified bitwise against its raw slice.
task_uid equals the NATURAL task's uid so prompts/queries pair within a task;
demo keys (demo_1000xx / demo_2000xx) keep episode UIDs disjoint from natural ones.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from .constants import (CANONICAL_SCHEMA, FLAG_EC, FLAG_KIND, FLAG_PROMPT_ONLY, KIND_B2, KIND_EC_P1,
                        KIND_EC_P3)
from .raw_io import dataset_options, ec_span, read_attr_json
from .runner import KIND_DIRS, sha256_file

EC_KINDS = (KIND_EC_P1, KIND_EC_P3)


def episode_entry(task_uid: str, demo_key: str, kind: str, span, raw_length: int, extra: Optional[dict] = None) -> dict:
    start, stop = span
    entry = {"demo_key": demo_key, "episode_uid": f"{task_uid}::{demo_key}", "role": "train",
             "length": int(stop - start), FLAG_EC: kind in EC_KINDS, FLAG_PROMPT_ONLY: kind == KIND_B2,
             FLAG_KIND: kind, "ksp_span": [int(start), int(stop)], "ksp_raw_length": int(raw_length)}
    entry.update(extra or {})
    return entry


def build_manifest_record(*, task_uid, language, canonical_path, canonical_bytes, canonical_sha256, episodes,
                          mode, source_raw, natural_manifest, ec_span_mode, arrays=None) -> dict:
    keys = [e["demo_key"] for e in episodes]
    if len(set(keys)) != len(keys) or not episodes:
        raise ValueError("Require distinct, nonempty demo keys")
    if any(e["role"] != "train" for e in episodes):
        raise ValueError("Generated episodes are train-role only")
    if any(e[FLAG_EC] and e[FLAG_PROMPT_ONLY] for e in episodes):
        raise ValueError("EC and prompt-only are mutually exclusive")
    return {"status": "success", "verified": True, "canonical_published": True,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "task_uid": task_uid, "split": "train", "language": language,
            "scope": "KSP generated demonstrations (not a LIBERO-Gen source subset)",
            "canonical_path": str(canonical_path),
            "canonical": {"path": str(canonical_path), "bytes": int(canonical_bytes), "sha256": canonical_sha256,
                          "publish_method": "atomic no-replace hard-link, then remove owned partial"},
            "output_bytes": int(canonical_bytes), "episodes": episodes,
            "selection": {"algorithm": "all predicate-verified generated demos of this task and mode",
                          "partitions": {"train": keys, "val": [], "test": []}, "retained_demo_count": len(keys),
                          "episode_uids": {"train": [e["episode_uid"] for e in episodes], "val": [], "test": []}},
            "ksp_generated": True, "ksp_schema": CANONICAL_SCHEMA, "ksp_mode": mode,
            "ksp_source_raw": source_raw, "ksp_natural_manifest": natural_manifest,
            "ksp_ec_span_mode": ec_span_mode if mode == "ec" else None,
            "arrays": arrays or {}}


def _walk_datasets(group, prefix=""):
    import h5py
    for name, child in group.items():
        path = f"{prefix}{name}"
        if isinstance(child, h5py.Group):
            yield from _walk_datasets(child, path + "/")
        else:
            yield path, child


def publish_task(summary: dict, *, canonical_root, ec_span_mode: str = "recovery") -> dict:
    import h5py
    raw_path = Path(summary["raw_path"])
    mode = summary["mode"]
    out = Path(canonical_root) / "ksp_generated" / KIND_DIRS[mode] / summary["relative_path"]
    manifest_path = Path(str(out) + ".manifest.json")
    if out.exists() or manifest_path.exists():
        raise FileExistsError(f"Canonical output already exists: {out}")
    partial = out.with_name(out.name + ".partial")
    out.parent.mkdir(parents=True, exist_ok=True)
    partial.unlink(missing_ok=True)
    raw_sha = sha256_file(raw_path)
    if summary.get("raw_sha256") and raw_sha != summary["raw_sha256"]:
        raise ValueError(f"Raw file changed since generation: {raw_path}")
    natural = json.loads(Path(summary["natural_manifest"]).read_text())
    episodes, array_hashes, total = [], {}, 0
    try:
        with h5py.File(raw_path, "r") as src, h5py.File(partial, "x") as dst:
            sdata, ddata = src["data"], dst.create_group("data")
            for key, value in sdata.attrs.items():
                ddata.attrs[key] = value
            for demo_key in sorted(sdata, key=lambda k: int(k[5:])):
                demo = sdata[demo_key]
                kind = read_attr_json(demo.attrs, "ksp_kind")
                T = int(demo["actions"].shape[0])
                if kind in EC_KINDS:
                    span = ec_span(T, read_attr_json(demo.attrs, "ksp_perturbation") or {}, ec_span_mode)
                else:
                    span = (0, T)
                start, stop = span
                group = ddata.create_group(demo_key)
                for path, dataset in _walk_datasets(demo):
                    if dataset.shape and dataset.shape[0] == T:
                        values = dataset[start:stop]
                    else:
                        raise ValueError(f"{demo_key}/{path}: not time-aligned ({dataset.shape} vs T={T})")
                    group.create_dataset(path, data=values, **dataset_options(values))
                    array_hashes[f"/data/{demo_key}/{path}"] = hashlib.sha256(np.ascontiguousarray(values).view(np.uint8)).hexdigest()
                for key, value in demo.attrs.items():
                    group.attrs[key] = value
                group.attrs["num_samples"] = stop - start
                group.attrs["init_state"] = np.asarray(demo["states"][start])
                group.attrs["ksp_span"] = np.asarray([start, stop], dtype=np.int64)
                group.attrs["ksp_raw_length"] = T
                pert = read_attr_json(demo.attrs, "ksp_perturbation") or {}
                extra = {"ksp_attempt": int(demo.attrs.get("ksp_attempt", -1)),
                         "ksp_env_seed": int(demo.attrs.get("seed", -1)),
                         "ksp_initial_state_novel": bool(demo.attrs.get("ksp_initial_state_novel", False))}
                for name in ("grasp_seen", "trigger", "end"):
                    if pert.get(name + "_raw_index") is not None:
                        extra[f"ksp_{name}_raw_index"] = int(pert[name + "_raw_index"])
                if kind in EC_KINDS:
                    # KSP v5 label-free history belief: global arc fraction of the FULL raw episode
                    # (prefix before the recovery span included) for every canonical step.
                    from ..data.belief_align import history_arc_fraction
                    frac = history_arc_fraction(np.asarray(demo["actions"][()]), start, stop)
                    extra["ksp_hist_arc_frac"] = [round(float(x), 5) for x in frac]
                episodes.append(episode_entry(summary["task_uid"], demo_key, kind, span, T, extra))
                total += stop - start
            ddata.attrs["num_demos"] = len(episodes)
            ddata.attrs["total"] = total
        with h5py.File(partial, "r") as check, h5py.File(raw_path, "r") as src:
            for e in episodes:
                start, stop = e["ksp_span"]
                for path, dataset in _walk_datasets(check["data"][e["demo_key"]]):
                    original = src["data"][e["demo_key"]][path][start:stop]
                    if not np.array_equal(np.ascontiguousarray(original).view(np.uint8),
                                          np.ascontiguousarray(dataset[()]).view(np.uint8)):
                        raise ValueError(f"Bitwise verification failed: {e['demo_key']}/{path}")
        with partial.open("rb") as handle:
            os.fsync(handle.fileno())
        canonical_sha = sha256_file(partial)
        size = partial.stat().st_size
        os.link(partial, out)
        partial.unlink()
    finally:
        partial.unlink(missing_ok=True)
    record = build_manifest_record(
        task_uid=summary["task_uid"], language=natural.get("language"), canonical_path=out.resolve(),
        canonical_bytes=size, canonical_sha256=canonical_sha, episodes=episodes, mode=mode,
        source_raw={"path": str(raw_path.resolve()), "sha256": raw_sha},
        natural_manifest={"path": summary["natural_manifest"], "sha256": summary.get("natural_manifest_sha256")},
        ec_span_mode=ec_span_mode, arrays=array_hashes)
    with manifest_path.open("x") as stream:
        json.dump(record, stream, indent=2)
        stream.write("\n")
    return {"manifest_path": str(manifest_path.resolve()), "record": record}
