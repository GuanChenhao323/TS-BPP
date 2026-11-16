#!/usr/bin/env python3
"""Bounded read-only HDF5 samples; temporary lossless codec trials, never repack sources.

Results describe sampled arrays only, not full-file integrity or compression ratios.
Use the existing BPP Python environment with h5py and numpy; no packages are installed.
"""

from __future__ import annotations

import sys
from pathlib import Path


import argparse
from collections import defaultdict
from datetime import datetime, timezone
import io
import json
import math
import tempfile
import time

import h5py
import numpy as np


MIB = 1024 * 1024
MAX_SAMPLE_BYTES = 128 * MIB
MAX_TEMP_BYTES = 256 * MIB
MAX_ARRAY_BYTES = 4 * MIB
MAX_SOURCE_CHUNK_BYTES = 16 * MIB
MAX_VISITED_OBJECTS = 20000


class LimitedFile(io.BufferedRandom):
    """Enforce the temporary file's size before each HDF5 file-object write."""

    def write(self, data):
        if self.tell() + memoryview(data).nbytes > MAX_TEMP_BYTES:
            raise OSError("Temporary HDF5 exceeds the 256 MiB limit")
        return super().write(data)

    def truncate(self, size=None):
        size = self.tell() if size is None else size
        if size > MAX_TEMP_BYTES:
            raise OSError("Temporary HDF5 exceeds the 256 MiB limit")
        return super().truncate(size)


def evenly_spaced(length, count):
    return sorted(set(np.linspace(0, length - 1, count, dtype=np.int64).tolist()))


def source_identity(path):
    stat = path.stat()
    return {"size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def candidate_paths(handle, max_datasets):
    """Choose up to three spread-out episode paths per numeric field family."""
    families = defaultdict(list)
    visited = 0

    def visit(name, obj):
        nonlocal visited
        visited += 1
        if visited > MAX_VISITED_OBJECTS:
            raise ValueError("Metadata traversal exceeds 20,000 objects")
        if not isinstance(obj, h5py.Dataset):
            return
        if (not obj.shape or not all(obj.shape) or obj.dtype.kind not in "biufc"
                or obj.is_virtual or obj.external):
            return
        # No external storage, strings, variable-length data, or arbitrary high-rank tensors.
        is_rgb = len(obj.shape) == 4 and obj.shape[-1] in (3, 4)
        if not is_rgb and len(obj.shape) > 2:
            return
        parts = name.split("/")
        family = "/".join(parts[2:]) if len(parts) >= 3 and parts[1].startswith("demo_") else name
        families[(not is_rgb, family)].append(name)

    handle.visititems(visit)
    groups = []
    for _, names in sorted(families.items()):
        # HDF5 traversal is lexical: these are first/middle/last paths, not episode chronology.
        groups.append([names[i] for i in evenly_spaced(len(names), min(3, len(names)))])
    selected = [group[i] for i in range(3) for group in groups if i < len(group)]
    return selected[:max_datasets], {"visited_objects": visited, "candidate_families": len(groups),
                                    "candidate_datasets": sum(map(len, families.values()))}


def plan_sample(dataset, remaining):
    row_bytes = math.prod(dataset.shape[1:]) * dataset.dtype.itemsize
    if row_bytes > MAX_ARRAY_BYTES or row_bytes > remaining:
        return None, "one row exceeds the array or remaining budget"
    chunk_bytes = math.prod(dataset.chunks) * dataset.dtype.itemsize if dataset.chunks else 0
    if chunk_bytes > MAX_SOURCE_CHUNK_BYTES:
        return None, "source chunk exceeds 16 MiB decoded"
    count = min(5 if len(dataset.shape) == 4 else 64, dataset.shape[0],
                MAX_ARRAY_BYTES // row_bytes, remaining // row_bytes)
    while count:
        indices = evenly_spaced(dataset.shape[0], count)
        sample_bytes = row_bytes * len(indices)
        # A conservative payload bound for all source chunks intersecting the selected rows.
        if dataset.chunks:
            temporal_chunks = len({i // dataset.chunks[0] for i in indices})
            spatial_chunks = math.prod(math.ceil(n / c) for n, c in zip(dataset.shape[1:], dataset.chunks[1:]))
            decoded_bytes = temporal_chunks * spatial_chunks * chunk_bytes
        else:
            decoded_bytes = sample_bytes
        if max(sample_bytes, decoded_bytes) <= remaining:
            return {"indices": indices, "sample_bytes": sample_bytes,
                    "decoded_chunk_bytes_bound": decoded_bytes}, None
        count -= 1
    return None, "source chunks exceed the remaining decoded-payload budget"


def codec_trial(sample, codec, directory):
    """One temporary file at a time; deletion also happens if validation raises."""
    path = directory / "trial.hdf5"
    options = {} if codec == "none" else {"compression": codec, "shuffle": True}
    if codec == "gzip":
        options["compression_opts"] = 4
    result = {"codec": codec, "compression_options": options, "chunks": [1, *sample.shape[1:]]}
    created = False
    try:
        start = time.perf_counter()
        with io.FileIO(path, "x+") as backing:
            created = True
            with LimitedFile(backing) as raw, h5py.File(raw, "w") as handle:
                array = handle.create_dataset("sample", data=sample, chunks=tuple(result["chunks"]), **options)
                handle.flush()
                result["dataset_storage_bytes"] = int(array.id.get_storage_size())
        result["write_close_seconds"] = time.perf_counter() - start
        result["temporary_file_bytes"] = path.stat().st_size
        if result["temporary_file_bytes"] > MAX_TEMP_BYTES:
            raise RuntimeError("Temporary file budget exceeded")
        start = time.perf_counter()
        with h5py.File(path, "r") as handle:
            restored = handle["sample"][:]
        result["read_close_seconds"] = time.perf_counter() - start
        start = time.perf_counter()
        result["array_equal"] = bool(np.array_equal(sample, restored, equal_nan=True))
        result["bitwise_equal"] = bool(np.array_equal(sample.view(np.uint8), restored.view(np.uint8)))
        result["verify_seconds"] = time.perf_counter() - start
        if not result["array_equal"] or not result["bitwise_equal"]:
            raise RuntimeError("Lossless round-trip verification failed")
        result["file_over_sample_ratio"] = result["temporary_file_bytes"] / sample.nbytes
        result["payload_over_sample_ratio"] = result["dataset_storage_bytes"] / sample.nbytes
        return result
    finally:
        if created:
            path.unlink(missing_ok=True)


def probe_file(path, budget, max_datasets, directory):
    before = source_identity(path)
    result = {"path": str(path), "source_before": before, "datasets": [], "sample_bytes": 0,
              "decoded_chunk_bytes_bound": 0, "budget_charge_bytes": 0}
    with h5py.File(path, "r") as handle:
        names, metadata = candidate_paths(handle, max_datasets)
        result["selection"] = metadata
        for name in names:
            dataset = handle[name]
            item = {"path": name, "shape": list(dataset.shape), "dtype": str(dataset.dtype),
                    "chunks": list(dataset.chunks) if dataset.chunks else None,
                    "compression": dataset.compression, "compression_opts": dataset.compression_opts,
                    "shuffle": dataset.shuffle, "fletcher32": dataset.fletcher32,
                    "scaleoffset": dataset.scaleoffset,
                    "source_dataset_storage_bytes": int(dataset.id.get_storage_size())}
            result["datasets"].append(item)
            plan, reason = plan_sample(dataset, budget - result["budget_charge_bytes"])
            if plan is None:
                item["skipped"] = reason
                continue
            item["sample"] = plan
            start = time.perf_counter()
            sample = np.ascontiguousarray(dataset[plan["indices"]])
            item["source_read_seconds"] = time.perf_counter() - start
            if sample.nbytes != plan["sample_bytes"]:
                raise RuntimeError("Sample size differs from planned bound")
            result["sample_bytes"] += sample.nbytes
            result["decoded_chunk_bytes_bound"] += plan["decoded_chunk_bytes_bound"]
            result["budget_charge_bytes"] += max(sample.nbytes, plan["decoded_chunk_bytes_bound"])
            item["trials"] = []
            for codec, filter_id in [("none", None), ("gzip", h5py.h5z.FILTER_DEFLATE), ("lzf", h5py.h5z.FILTER_LZF)]:
                if filter_id is not None and not h5py.h5z.filter_avail(filter_id):
                    item["trials"].append({"codec": codec, "skipped": "filter unavailable"})
                    continue
                item["trials"].append(codec_trial(sample, codec, directory))
            del sample
    result["source_after"] = source_identity(path)
    result["source_size_mtime_unchanged"] = before == result["source_after"]
    if not result["sample_bytes"]:
        result["warning"] = "No eligible samples fit the limits; no compression conclusion is available"
    if not result["source_size_mtime_unchanged"]:
        raise RuntimeError("Source size or mtime changed during the read-only probe")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path, nargs="+", help="Concrete existing HDF5 file paths")
    parser.add_argument("--out", type=Path, required=True, help="New JSON path; existing output is never overwritten")
    parser.add_argument("--max-sample-mib", type=int, default=128, choices=range(1, 129), metavar="1..128")
    parser.add_argument("--max-datasets-per-file", type=int, default=36, choices=range(1, 65), metavar="1..64")
    args = parser.parse_args(argv)
    paths = [p.expanduser().resolve(strict=True) for p in args.sources]
    if len(set(paths)) != len(paths) or any(not p.is_file() or p.suffix.lower() not in {".h5", ".hdf5"} for p in paths):
        parser.error("Sources must be distinct concrete .h5/.hdf5 files")
    output = args.out.expanduser().resolve()
    if output in paths:
        parser.error("Output cannot be a source")
    report = {"scope": "sampled-not-full", "created_utc": datetime.now(timezone.utc).isoformat(),
              "versions": {"h5py": h5py.__version__, "numpy": np.__version__, "hdf5": h5py.version.hdf5_version},
              "limits": {"sample_and_decoded_payload_budget_bytes": args.max_sample_mib * MIB,
                         "sample_bytes_hard_max": MAX_SAMPLE_BYTES, "per_array_bytes": MAX_ARRAY_BYTES,
                         "temporary_file_bytes_max": MAX_TEMP_BYTES, "max_source_chunk_bytes": MAX_SOURCE_CHUNK_BYTES},
              "interpretation": "Deterministic sparse episode-path and time samples only. Ratios include tiny-file overhead; no whole-file size extrapolation. Codec timing includes local filesystem/cache and Python file-object overhead, and is not training throughput. Sources open read-only; size/mtime checks are not full integrity hashes.",
              "files": []}
    exit_code = 0
    temporary_path = None
    # Reserve the output before reading payloads; always leave valid JSON on probe errors.
    with output.open("x", encoding="utf-8") as destination:
        try:
            with tempfile.TemporaryDirectory(prefix="ts_bpp_hdf5_probe_") as temporary:
                temporary_path = Path(temporary)
                remaining = args.max_sample_mib * MIB
                for i, path in enumerate(paths):
                    item = probe_file(path, remaining // (len(paths) - i), args.max_datasets_per_file, temporary_path)
                    report["files"].append(item)
                    remaining -= item["budget_charge_bytes"]
            report["temporary_files_removed"] = True
        except Exception as exc:
            report["error"] = f"{type(exc).__name__}: {exc}"
            report["temporary_files_removed"] = temporary_path is None or not temporary_path.exists()
            report["totals_include_completed_files_only"] = True
            exit_code = 1
        report["sample_bytes"] = sum(item["sample_bytes"] for item in report["files"])
        report["status"] = "error" if exit_code else "ok"
        json.dump(report, destination, indent=2, ensure_ascii=False)
        destination.write("\n")
    print(f"{report['status']}: {output}; sampled {report['sample_bytes']} bytes (not full files)")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
