#!/usr/bin/env python3
"""Read-only, bounded inspection of concrete BPP Zarr v2/HDF5 datasets.

No RGB/depth payloads, simulator replay, package installation, or dataset writes.
The JSON report is exclusively created; sampled values are not an integrity scan.
"""

from __future__ import annotations

import sys
from pathlib import Path


import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import platform

import numpy as np


RECOVERY_FIELDS = (
    "obs_source_index", "act_source_index", "history_end_index",
    "boundary_target", "boundary_weight", "state_alignment",
    "transition_intervals", "interval_confidence", "completion_windows",
    "completion_target", "completion_weight", "required_transition_id",
    "attempt_id", "retry_marker", "valid_imitation_action",
    "manual_reset_mask", "visible_evidence_mask",
)
TIME_NAMES = {
    "time", "times", "timestamp", "timestamps", "control_hz", "control_freq",
    "fps", "dt", "time_convention", "obs_source_index", "act_source_index",
    "history_end_index", "source_index", "valid_index",
}
MAX_METADATA_BYTES = 32 * 1024 * 1024
MAX_CHUNK_BYTES = 16 * 1024 * 1024


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def json_value(value, limit=64):
    """Bound attribute/sample previews and represent nonfinite values explicitly."""
    if isinstance(value, np.ndarray):
        flat = value.reshape(-1)
        return {
            "shape": list(value.shape),
            "values": [json_value(x, limit) for x in flat[:limit]],
            "truncated": value.size > limit,
        }
    if isinstance(value, np.generic):
        return json_value(value.item(), limit)
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    if isinstance(value, str):
        return value if len(value) <= 4096 else {"preview": value[:4096], "truncated": True}
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, (list, tuple)):
        return {"values": [json_value(x, limit) for x in value[:limit]], "truncated": len(value) > limit}
    if isinstance(value, dict):
        return {str(k): json_value(v, limit) for k, v in value.items()}
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return str(value)[:4096]


def inventory_features(arrays, attrs):
    leaves = {name.rsplit("/", 1)[-1] for name in arrays}
    time_parameters = {}
    for group, values in attrs.items():
        for key, value in values.items():
            if key.lower() in TIME_NAMES:
                time_parameters[f"{group}@{key}"] = value
            if key in {"env_info", "env_args"} and isinstance(value, str):
                try:
                    parsed = json.loads(value)
                except (ValueError, TypeError):
                    continue
                if isinstance(parsed, dict):
                    for nested_key, nested_value in parsed.items():
                        if nested_key.lower() in TIME_NAMES:
                            time_parameters[f"{group}@{key}.{nested_key}"] = json_value(nested_value)
    return {
        "depth_arrays": [name for name in arrays if "depth" in name.lower()],
        "time_arrays": [name for name in arrays if name.rsplit("/", 1)[-1].lower() in TIME_NAMES],
        "time_attributes": [f"{group}@{key}" for group, values in attrs.items()
                            for key in values if key.lower() in TIME_NAMES],
        "recorded_time_parameters": time_parameters,
        "time_contract_verified": False,
        "reward_done_arrays": [name for name in arrays if name.rsplit("/", 1)[-1] in
                               {"reward", "rewards", "done", "dones", "terminated", "truncated"}],
        "native_error_correction_arrays": [name for name in arrays if "error_correction" in name],
        "sidecar_fields_present": sorted(leaves.intersection(RECOVERY_FIELDS)),
        "sidecar_fields_not_found": sorted(set(RECOVERY_FIELDS) - leaves),
        "interpretation": "Field presence only. External sidecars are not searched. End markers and error-correction flags do not establish successful recovery or valid effect labels.",
    }


def describe_array(name, shape, dtype, chunks, read, sample_rows, max_row_elements):
    shape = tuple(shape)
    dtype = np.dtype(dtype)
    item = {"shape": list(shape), "dtype": str(dtype),
            "chunks": list(chunks) if chunks is not None else None}
    lower = name.lower()
    if any(word in lower for word in ("rgb", "image", "depth")) or len(shape) >= 3:
        item["payload_read"] = "skipped_image_or_high_rank_array"
        return item
    if dtype.kind not in "biuf":
        item["payload_read"] = "skipped_nonnumeric"
        return item
    if (shape and not all(shape)) or math.prod(shape[1:]) > max_row_elements:
        item["payload_read"] = "skipped_empty_or_large_row"
        return item
    if chunks and math.prod(chunks) * dtype.itemsize > MAX_CHUNK_BYTES:
        item["payload_read"] = "skipped_large_storage_chunk"
        return item
    indices = sorted(set(np.linspace(0, shape[0] - 1, min(sample_rows, shape[0]), dtype=int).tolist())) if shape else [None]
    try:
        values = [np.asarray(read(index)) for index in indices]
        flat = np.concatenate([x.reshape(-1) for x in values])
        finite = np.isfinite(flat)
        item["sample"] = {
            "indices": indices, "elements_read": int(flat.size),
            "all_finite": bool(finite.all()),
            "nonfinite_count": int((~finite).sum()),
            "finite_min": float(flat[finite].min()) if finite.any() else None,
            "finite_max": float(flat[finite].max()) if finite.any() else None,
            "value_previews": [json_value(value) for value in values],
        }
        if name.rsplit("/", 1)[-1] in {"reward", "rewards", "done", "dones"}:
            item["sample"]["last_value"] = json_value(np.asarray(read(shape[0] - 1 if shape else None)))
            item["sample"]["warning"] = "An episode-end marker is not proof of simulator success."
    except Exception as exc:
        item["sample_error"] = f"{type(exc).__name__}: {exc}"
    return item


def episode_summary(ends):
    ends = np.asarray(ends)
    if ends.ndim != 1 or ends.dtype.kind not in "iu":
        return {"valid": False, "reason": "episode_ends must be a one-dimensional integer array"}
    lengths = np.diff(np.concatenate(([0], ends)))
    valid = bool(np.all(lengths > 0))
    return {
        "valid": valid, "count": len(ends),
        "ends_exclusive": ends.tolist(),
        "total_steps": int(ends[-1]) if len(ends) else 0,
        "length_min": int(lengths.min()) if len(lengths) else None,
        "length_max": int(lengths.max()) if len(lengths) else None,
        "length_mean": float(lengths.mean()) if len(lengths) else None,
        "nonpositive_length_indices": np.flatnonzero(lengths <= 0).tolist(),
    }


def zarr_metadata(path):
    """Stop at array directories: do not enumerate or decode image chunk trees."""
    arrays, attrs = {}, {}
    if not (path / ".zgroup").is_file():
        raise ValueError("Expected an unzipped Zarr v2 group (.zgroup); ZIP and Zarr v3 are unsupported")

    def visit(group, relative=""):
        attr_path = group / ".zattrs"
        if attr_path.is_file():
            if attr_path.stat().st_size > MAX_METADATA_BYTES:
                raise ValueError(f"Oversized metadata: {attr_path}")
            attrs[relative or "/"] = json_value(json.loads(attr_path.read_text()))
        array_path = group / ".zarray"
        if array_path.is_file():
            if array_path.stat().st_size > MAX_METADATA_BYTES:
                raise ValueError(f"Oversized metadata: {array_path}")
            arrays[relative] = json.loads(array_path.read_text())
            return
        for child in sorted(group.iterdir()):
            if child.is_dir() and not child.is_symlink():
                visit(child, f"{relative}/{child.name}".strip("/"))

    visit(path)
    return arrays, attrs


def inspect_zarr(path, sample_rows, max_row_elements, max_metadata_items):
    import zarr

    if int(zarr.__version__.split(".")[0]) != 2:
        raise RuntimeError("Use the existing BPP Zarr 2 environment; this tool does not install or migrate dependencies")
    metadata, attrs = zarr_metadata(path)
    arrays, small_meta, issues, skipped = {}, {}, [], []
    for name, spec in sorted(metadata.items()):
        def read(index, array_name=name):
            array = zarr.open_array(str(path / array_name), mode="r")
            return array[()] if index is None else array[index]

        arrays[name] = describe_array(name, spec["shape"], spec["dtype"], spec.get("chunks"), read, sample_rows, max_row_elements)
        if name.startswith("meta/") and name.split("/")[-1] in {
            "episode_ends", "episode_names", "task_names", "task_lengths",
            "task_data_ends", "task_labels_ends", "is_episode_error_correction",
            "is_task_error_correction",
        }:
            count = math.prod(spec["shape"])
            if count > max_metadata_items or count * max(np.dtype(spec["dtype"]).itemsize, 1) > MAX_METADATA_BYTES:
                skipped.append(name)
            else:
                try:
                    small_meta[name] = np.asarray(zarr.open_array(str(path / name), mode="r")[:])
                except Exception as exc:
                    issues.append(f"{name}: {type(exc).__name__}: {exc}")
    episodes = episode_summary(small_meta["meta/episode_ends"]) if "meta/episode_ends" in small_meta else None
    tasks = {"unique_task_name_count": None, "task_segment_count": None, "demo_counts_by_task": None}
    if episodes is None:
        issues.append("Episode boundaries could not be checked")
    elif not episodes["valid"]:
        issues.append("Invalid episode boundaries")
    else:
        for name, item in arrays.items():
            if name.startswith("data/") and item["shape"]:
                key = name.removeprefix("data/")
                mapping = f"meta/upsample_index_{key}"
                if mapping in arrays:
                    item["time_alignment"] = "alternate sampling rate; index mapping needs replay validation"
                    continue
                if item["shape"][0] != episodes["total_steps"]:
                    issues.append(f"{name}: rows differ from final episode end")
        if "meta/episode_names" in small_meta and len(small_meta["meta/episode_names"]) != episodes["count"]:
            issues.append("episode_names count differs from episode_ends")
    names = small_meta.get("meta/task_names")
    if names is not None:
        task_names = [str(json_value(x)) for x in names]
        tasks.update(unique_task_name_count=len(set(task_names)), task_segment_count=len(task_names),
                     segment_counts_by_task=dict(sorted(Counter(task_names).items())))
        lengths = small_meta.get("meta/task_lengths")
        data_ends = small_meta.get("meta/task_data_ends")
        label_ends = small_meta.get("meta/task_labels_ends")
        if lengths is not None and data_ends is not None and episodes and episodes["valid"]:
            if len(lengths) != len(task_names) or len(data_ends) != len(task_names):
                issues.append("Task metadata lengths disagree")
            else:
                starts = data_ends - lengths
                episode_ids = np.searchsorted(episodes["ends_exclusive"], starts, side="right")
                per_task_episodes = defaultdict(set)
                invalid_segments = []
                for index, (name, start, end, episode_id) in enumerate(zip(task_names, starts, data_ends, episode_ids)):
                    if start < 0 or end <= start or episode_id >= episodes["count"] or end > episodes["ends_exclusive"][episode_id]:
                        invalid_segments.append(index)
                    else:
                        per_task_episodes[name].add(int(episode_id))
                tasks["invalid_segment_indices"] = invalid_segments
                tasks["demo_counts_by_task"] = {name: len(ids) for name, ids in sorted(per_task_episodes.items())}
                if invalid_segments:
                    issues.append("Task segments cross or fall outside episode boundaries")
                if label_ends is not None:
                    if len(label_ends) != len(lengths) or not np.array_equal(label_ends, np.cumsum(lengths)):
                        issues.append("task_labels_ends differs from cumulative task_lengths")
                    elif len(label_ends):
                        for name, item in arrays.items():
                            if name.startswith("labels/") and item["shape"] and item["shape"][0] != int(label_ends[-1]):
                                issues.append(f"{name}: rows differ from final task label end")
    flag_counts = {name: dict(sorted(Counter(str(json_value(x)) for x in values.reshape(-1)).items()))
                   for name, values in small_meta.items() if "error_correction" in name}
    return {"kind": "zarr_v2", "arrays": arrays, "attributes": attrs, "episodes": episodes,
            "tasks": tasks, "native_error_correction_flag_counts": flag_counts,
            "metadata_payloads_skipped_by_limit": skipped, "issues": issues,
            "features": inventory_features(arrays, attrs)}


def inspect_hdf5(path, sample_rows, max_row_elements, max_metadata_items):
    import h5py

    arrays, attrs, demos, issues = {}, {}, [], []
    with h5py.File(path, "r") as source:
        def visit(name, obj):
            attrs[name or "/"] = {str(key): json_value(value) for key, value in obj.attrs.items()}
            if isinstance(obj, h5py.Dataset):
                if obj.shape is None:
                    arrays[name] = {"shape": None, "dtype": str(obj.dtype), "payload_read": "null_dataspace"}
                else:
                    arrays[name] = describe_array(name, obj.shape, obj.dtype, obj.chunks,
                                                  lambda index: obj[()] if index is None else obj[index],
                                                  sample_rows, max_row_elements)
        visit("", source)
        source.visititems(visit)
        if "data" not in source or not isinstance(source["data"], h5py.Group):
            issues.append("Missing LIBERO data group")
        else:
            for name, demo in sorted(source["data"].items()):
                if not name.startswith("demo_") or not isinstance(demo, h5py.Group):
                    continue
                action = demo.get("actions")
                length = int(action.shape[0]) if isinstance(action, h5py.Dataset) and action.shape else None
                demo_issues = []
                if length is None or length == 0:
                    demo_issues.append("Missing or empty actions")
                prefix = f"data/{name}/"
                for field, spec in arrays.items():
                    if field.startswith(prefix) and spec["shape"] and spec["shape"][0] != length:
                        demo_issues.append(f"{field}: rows differ from actions (may require explicit rate mapping)")
                demos.append({"name": name, "length": length, "issues": demo_issues})
                issues.extend(demo_issues)
            if not demos:
                issues.append("No demo_* groups found")
            for key, expected in (("num_demos", len(demos)), ("total", sum(x["length"] or 0 for x in demos))):
                if key in source["data"].attrs and int(source["data"].attrs[key]) != expected:
                    issues.append(f"data attribute {key} disagrees with observed demo/action counts")
    return {"kind": "hdf5", "arrays": arrays, "attributes": attrs,
            "episodes": {"count": len(demos), "total_steps": sum(x["length"] or 0 for x in demos), "demos": demos},
            "tasks": {"file_task_id": path.stem, "task_count_by_libero_file_convention": 1 if demos else 0,
                      "semantic_task_identity_verified": False},
            "issues": issues, "features": inventory_features(arrays, attrs)}


def audit_path(raw_path, **options):
    path = Path(raw_path).expanduser().resolve()
    result = {"requested_path": str(raw_path), "resolved_path": str(path), "started_at_utc": utc_now()}
    try:
        stat = path.stat()
        result["source_stat"] = {"size_bytes": stat.st_size if path.is_file() else None,
                                 "mtime_ns": stat.st_mtime_ns,
                                 "mtime_utc": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
                                 "note": "Directory mtime is not a recursive dataset version or content hash."}
        if path.is_dir() and path.suffix == ".zarr":
            result.update(inspect_zarr(path, **options))
        elif path.is_file() and path.suffix.lower() in {".h5", ".hdf5"}:
            result.update(inspect_hdf5(path, **options))
        else:
            raise ValueError("Pass concrete .h5/.hdf5 files or unzipped .zarr directories, not dataset roots or archives")
        for name, item in result["arrays"].items():
            if "sample_error" in item:
                result["issues"].append(f"{name}: {item['sample_error']}")
            elif item.get("sample", {}).get("all_finite") is False:
                result["issues"].append(f"{name}: sampled nonfinite values")
        result["status"] = "issues_found" if result["issues"] else "ok"
        inventory = json.dumps({"arrays": {name: {key: spec.get(key) for key in ("shape", "dtype", "chunks")}
                                          for name, spec in result["arrays"].items()},
                                "attributes": result["attributes"]}, sort_keys=True, allow_nan=False).encode()
        result["metadata_inventory_sha256"] = hashlib.sha256(inventory).hexdigest()
        result["hash_scope"] = "Array schema and bounded attribute previews only; not dataset content or a duplicate-data check."
    except Exception as exc:
        result.update(status="error", error=f"{type(exc).__name__}: {exc}")
    result["finished_at_utc"] = utc_now()
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--sample-rows", type=int, default=3)
    parser.add_argument("--max-row-elements", type=int, default=4096)
    parser.add_argument("--max-metadata-items", type=int, default=200000)
    args = parser.parse_args(argv)
    if not 1 <= args.sample_rows <= 16 or not 1 <= args.max_row_elements <= 4096 or not 1 <= args.max_metadata_items <= 200000:
        parser.error("Limits: sample rows 1..16, row elements 1..4096, metadata items 1..200000")
    output = args.out.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite report: {output}")
    for raw in args.paths:
        source = Path(raw).expanduser().resolve()
        if output == source or (source.is_dir() and source in output.parents):
            raise ValueError(f"Report must be outside the source dataset: {source}")
    versions = {}
    for name in ("numpy", "zarr", "h5py"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    report = {"schema_version": "tsbpp-dataset-audit-1", "started_at_utc": utc_now(),
              "environment": {"python": sys.executable, "python_version": platform.python_version(), "packages": versions},
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "argv": list(argv) if argv is not None else sys.argv[1:],
              "limits": {"sample_rows": args.sample_rows, "max_row_elements": args.max_row_elements,
                         "max_metadata_items": args.max_metadata_items, "max_storage_chunk_bytes": MAX_CHUNK_BYTES},
              "limitations": ["No image/depth payload is read, no simulator is run, and only bounded numeric samples are read.",
                              "No content hash, semantic duplicate check, full finite-value scan, split assignment, or pre/post-action time verification.",
                              "Missing labels apply only to inspected files, not unsearched external sidecars."],
              "datasets": []}
    for raw in args.paths:
        record = audit_path(raw, sample_rows=args.sample_rows, max_row_elements=args.max_row_elements,
                            max_metadata_items=args.max_metadata_items)
        report["datasets"].append(record)
        print(f"{record['status']}: {record['resolved_path']}", flush=True)
    report["finished_at_utc"] = utc_now()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Report: {output}", flush=True)
    return 0 if all(item["status"] == "ok" for item in report["datasets"]) else 2


if __name__ == "__main__":
    raise SystemExit(main())
