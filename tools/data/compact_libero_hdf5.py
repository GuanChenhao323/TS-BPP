#!/usr/bin/env python3
"""Create a verified, lossless LIBERO HDF5 subset without modifying its source.

One source at a time; fixed numeric/string datasets only. References, variable-length
datasets, soft/external links, aliases/cycles, VDS, and external storage fail closed.
Missing optional modalities are recorded, never synthesized. No BPP cache is built.
"""

from __future__ import annotations

import sys
from pathlib import Path


import argparse
import base64
from datetime import datetime, timezone
import hashlib
import json
import math
import os
import re

import h5py
import numpy as np


SLICE_BYTES = 8 * 1024 * 1024
MAX_SOURCE_CHUNK_BYTES = 16 * 1024 * 1024
MAX_ATTRIBUTE_BYTES = 8 * 1024 * 1024
SEED = 42
DEMO_PATTERN = re.compile(r"demo_[0-9]+\Z")
RECORDED_FIELDS = ("actions", "abs_actions", "states", "robot_states", "rewards", "dones",
                   "obs/agentview_rgb", "obs/eye_in_hand_rgb")


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(SLICE_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def identity(path):
    stat = path.stat()
    return {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns,
            "device": stat.st_dev, "inode": stat.st_ino}


def byte_view(value):
    return np.ascontiguousarray(value).view(np.uint8).reshape(-1)


def json_value(value):
    if isinstance(value, np.ndarray):
        return {"dtype": str(value.dtype), "shape": list(value.shape),
                "values": json_value(value.tolist())}
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, bytes):
        return {"base64": base64.b64encode(value).decode("ascii")}
    if isinstance(value, (list, tuple)):
        return [json_value(x) for x in value]
    if isinstance(value, complex):
        return {"real": json_value(value.real), "imag": json_value(value.imag)}
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    raise ValueError(f"Unsupported metadata value type: {type(value).__name__}")


def has_reference(dtype):
    if h5py.check_dtype(ref=dtype) is not None:
        return True
    if dtype.fields:
        return any(has_reference(field[0]) for field in dtype.fields.values())
    return bool(dtype.subdtype and has_reference(dtype.subdtype[0]))


def read_attribute(obj, key):
    attr = obj.attrs.get_id(key)
    if has_reference(attr.dtype) or attr.get_storage_size() > MAX_ATTRIBUTE_BYTES:
        raise ValueError(f"Unsupported reference or oversized attribute: {obj.name}@{key}")
    value = obj.attrs[key]
    encoded = json.dumps(json_value(value), ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
    if len(encoded) > MAX_ATTRIBUTE_BYTES:
        raise ValueError(f"Attribute exceeds bounded metadata size: {obj.name}@{key}")
    return value, encoded


def preflight(source):
    """Inspect every link, including unselected demos, without reading array payloads."""
    seen = set()

    def walk(obj):
        address = h5py.h5o.get_info(obj.id).addr
        if address in seen:
            raise ValueError(f"Unsupported hard-link alias or cycle: {obj.name}")
        seen.add(address)
        for key in obj.attrs:
            read_attribute(obj, key)
        if isinstance(obj, h5py.Dataset):
            if obj.is_virtual or obj.external:
                raise ValueError(f"VDS/external dataset storage is unsupported: {obj.name}")
            if obj.dtype.kind not in "biufcS" or obj.dtype.hasobject or has_reference(obj.dtype):
                raise ValueError(f"Unsupported non-fixed dataset dtype: {obj.name}: {obj.dtype}")
            if obj.chunks and math.prod(obj.chunks) * obj.dtype.itemsize > MAX_SOURCE_CHUNK_BYTES:
                raise ValueError(f"Source chunk exceeds 16 MiB decoded: {obj.name}")
            if obj.shape and all(obj.shape) and math.prod(obj.shape[1:]) * obj.dtype.itemsize > SLICE_BYTES:
                raise ValueError(f"One time row exceeds the 8 MiB slice limit: {obj.name}")
            return
        for name in obj:
            if not isinstance(obj.get(name, getlink=True), h5py.HardLink):
                raise ValueError(f"Soft/external link is unsupported: {obj.name}/{name}")
            walk(obj[name])

    walk(source)
    if "data" not in source or not isinstance(source["data"], h5py.Group):
        raise ValueError("Missing required group: /data")
    demos = sorted((name for name in source["data"] if DEMO_PATTERN.fullmatch(name)),
                   key=lambda name: int(name[5:]))
    if not demos:
        raise ValueError("Missing required /data/demo_<integer> groups")
    lengths = {}
    for name in demos:
        demo = source["data"][name]
        if not isinstance(demo, h5py.Group) or "actions" not in demo or not isinstance(demo["actions"], h5py.Dataset):
            raise ValueError(f"Missing required dataset: /data/{name}/actions")
        actions = demo["actions"]
        if not actions.shape or actions.shape[0] <= 0 or actions.dtype.kind not in "biufc":
            raise ValueError(f"Invalid or empty actions dataset: {actions.name}")
        lengths[name] = actions.shape[0]
    return demos, lengths


def select_demos(demos, task_uid, split, train_count, val_count):
    def key(name):
        payload = json.dumps([SEED, task_uid, name], ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()

    ranked = sorted(demos, key=key)
    if split == "test":
        return {"train": [], "val": [], "test": ranked}
    if train_count < 2 or val_count < 0 or val_count == 1:
        raise ValueError("Training subsets require at least 2 train and either 0 or at least 2 val demos")
    if len(demos) < train_count + val_count:
        raise ValueError(f"Insufficient demos: found {len(demos)}, require {train_count + val_count}")
    # Keep validation stable when the training-depth budget changes.
    return {"train": ranked[val_count:val_count + train_count], "val": ranked[:val_count], "test": []}


def slices(dataset):
    if dataset.shape is None or (dataset.shape and not all(dataset.shape)):
        return
    if not dataset.shape:
        yield ()
        return
    row_bytes = math.prod(dataset.shape[1:]) * dataset.dtype.itemsize
    rows = max(1, SLICE_BYTES // row_bytes)
    for start in range(0, dataset.shape[0], rows):
        yield slice(start, min(start + rows, dataset.shape[0]))


def copy_attributes(source, target):
    for key in source.attrs:
        value, _ = read_attribute(source, key)
        attr = source.attrs.get_id(key)
        target.attrs.create(key, value, shape=attr.shape, dtype=attr.dtype)


def copy_dataset(source, parent, name):
    options = {"shape": source.shape, "dtype": source.dtype}
    if source.shape is None:
        target = parent.create_dataset(name, data=h5py.Empty(source.dtype))
    else:
        if source.shape:
            if all(source.shape):
                row_bytes = math.prod(source.shape[1:]) * source.dtype.itemsize
                rgb = len(source.shape) == 4 and source.shape[-1] in (3, 4)
                rows = 1 if rgb else min(source.shape[0], max(1, 1024 * 1024 // row_bytes))
                chunks = (rows, *source.shape[1:])
            else:
                chunks = True
            options.update(chunks=chunks, compression="gzip", compression_opts=4, shuffle=True,
                           maxshape=source.maxshape)
        if source.fillvalue is not None:
            options["fillvalue"] = source.fillvalue
        target = parent.create_dataset(name, **options)
    digest = hashlib.sha256()
    for index in slices(source):
        value = source[index]
        digest.update(byte_view(value))
        target[index] = value
    copy_attributes(source, target)
    return digest.hexdigest()


def verify_attributes(source, target, expected_counts):
    if set(source.attrs) != set(target.attrs):
        raise ValueError(f"Attribute keys differ: {source.name}")
    summaries = {}
    for key in source.attrs:
        original, encoded = read_attribute(source, key)
        restored, restored_encoded = read_attribute(target, key)
        source_attr, target_attr = source.attrs.get_id(key), target.attrs.get_id(key)
        if source_attr.shape != target_attr.shape or not source_attr.get_type().equal(target_attr.get_type()):
            raise ValueError(f"Attribute shape/type differs: {source.name}@{key}")
        expected = expected_counts.get(source.name, {}).get(key)
        if expected is not None:
            if np.asarray(restored).shape != () or int(restored) != expected:
                raise ValueError(f"Subset counter differs: {source.name}@{key}")
        elif np.asarray(original).dtype.hasobject:
            if encoded != restored_encoded:
                raise ValueError(f"String/object attribute differs: {source.name}@{key}")
        elif not np.array_equal(byte_view(original), byte_view(restored)):
            raise ValueError(f"Attribute bits differ: {source.name}@{key}")
        summaries[key] = {"source_sha256": hashlib.sha256(encoded).hexdigest(),
                          "canonical_sha256": hashlib.sha256(restored_encoded).hexdigest()}
    return summaries


def convert(args, report):
    source_path = args.source.expanduser().resolve(strict=True)
    output = args.out.expanduser().absolute()
    partial = output.with_name(output.name + ".partial")
    if not source_path.is_file() or source_path == output.resolve():
        raise ValueError("Source must be a file distinct from the destination")
    if os.path.lexists(output) or os.path.lexists(partial):
        raise FileExistsError(f"Destination or partial already exists: {output}")
    before = identity(source_path)
    report["source"] = {"path": str(source_path), "revision": args.revision,
                        "expected_sha256": args.source_sha256, "identity_before": before}
    actual_hash = sha256_file(source_path)
    report["source"]["observed_sha256"] = actual_hash
    if actual_hash.lower() != args.source_sha256.lower():
        raise ValueError("Source SHA256 mismatch; no canonical file created")
    report["source_sha256"] = actual_hash
    created = False
    published = False
    try:
        with h5py.File(source_path, "r") as source:
            demos, lengths = preflight(source)
            chosen = select_demos(demos, args.task_uid, args.split, args.train_demos, args.val_demos)
            selected = set(chosen["train"] + chosen["val"] + chosen["test"])
            report["selection"] = {"algorithm": "SHA256 of JSON [42, task_uid, original_demo_name]; val first",
                                   "seed": SEED, "source_demo_count": len(demos), "source_demo_names": demos,
                                   "retained_demo_count": len(selected), "partitions": chosen,
                                   "episode_uids": {k: [f"{args.task_uid}::{name}" for name in v] for k, v in chosen.items()}}
            report["fields_by_demo"] = {name: {field: field in source["data"][name] for field in RECORDED_FIELDS}
                                       for name in sorted(selected)}
            report["episodes"] = [{"demo_key": name, "episode_uid": f"{args.task_uid}::{name}",
                                   "role": role, "length": lengths[name]}
                                  for role, names in chosen.items() for name in names]
            report["language"] = None
            report["language_source"] = "/data@problem_info.language_instruction"
            if "problem_info" in source["data"].attrs:
                try:
                    instruction = json.loads(source["data"].attrs["problem_info"])["language_instruction"]
                    if not isinstance(instruction, str):
                        raise ValueError("language_instruction is not a string")
                    report["language"] = instruction
                except (ValueError, TypeError, KeyError) as exc:
                    report["language_error"] = f"{type(exc).__name__}: {exc}"
            else:
                report["language_error"] = "Missing /data@problem_info; no language was fabricated"
            report["root_data_attributes_before"] = {path: {key: json_value(read_attribute(source[path], key)[0])
                                                            for key in source[path].attrs} for path in ("/", "/data")}
            counts = {"num_demos": len(selected), "total": sum(lengths[name] for name in selected)}
            expected_counts = {}
            copied_hashes = {}
            object_paths = []

            def copy_group(src, dst):
                object_paths.append(src.name)
                copy_attributes(src, dst)
                for name in src:
                    if src.name == "/data" and DEMO_PATTERN.fullmatch(name) and name not in selected:
                        continue
                    child = src[name]
                    if isinstance(child, h5py.Group):
                        copy_group(child, dst.create_group(name))
                    else:
                        object_paths.append(child.name)
                        copied_hashes[child.name] = copy_dataset(child, dst, name)

            with h5py.File(partial, "x") as target:
                created = True
                copy_group(source, target)
                for path in ("/", "/data"):
                    expected_counts[path] = {}
                    for key, value in counts.items():
                        if key in target[path].attrs:
                            original = np.asarray(target[path].attrs[key])
                            if original.shape != () or original.dtype.kind not in "iu":
                                raise ValueError(f"Unsupported non-integer scalar counter: {path}@{key}")
                            target[path].attrs.modify(key, np.asarray(value, dtype=original.dtype))
                            expected_counts[path][key] = value
                target.flush()
            report["updated_counters"] = expected_counts
            report["arrays"] = {}
            report["attribute_verification"] = {}
            with h5py.File(partial, "r") as canonical:
                for path in object_paths:
                    src, dst = source[path], canonical[path]
                    report["attribute_verification"][path] = verify_attributes(src, dst, expected_counts)
                    if not isinstance(src, h5py.Dataset):
                        if set(dst.keys()) != {name for name in src if not (path == "/data" and DEMO_PATTERN.fullmatch(name) and name not in selected)}:
                            raise ValueError(f"Group members differ: {path}")
                        continue
                    if src.shape != dst.shape or not src.id.get_type().equal(dst.id.get_type()):
                        raise ValueError(f"Dataset shape/type differs: {path}")
                    source_hash, canonical_hash = hashlib.sha256(), hashlib.sha256()
                    for index in slices(src):
                        original, restored = src[index], dst[index]
                        source_bits, target_bits = byte_view(original), byte_view(restored)
                        if not np.array_equal(source_bits, target_bits):
                            raise ValueError(f"Dataset bitwise verification failed: {path}, slice={index}")
                        source_hash.update(source_bits)
                        canonical_hash.update(target_bits)
                    if source_hash.hexdigest() != copied_hashes[path]:
                        raise ValueError(f"Source array changed during conversion: {path}")
                    report["arrays"][path] = {"shape": src.shape, "dtype": str(src.dtype),
                                               "source_sha256": source_hash.hexdigest(),
                                               "canonical_sha256": canonical_hash.hexdigest(),
                                               "logical_bytes": src.size * src.dtype.itemsize if src.shape is not None else 0,
                                               "canonical_storage_bytes": int(dst.id.get_storage_size()),
                                               "chunks": dst.chunks, "compression": dst.compression,
                                               "compression_opts": dst.compression_opts, "bitwise_verified": True}
        report["source"]["identity_after"] = identity(source_path)
        if before != report["source"]["identity_after"]:
            raise ValueError("Source identity/size/mtime changed during conversion")
        with partial.open("rb") as handle:
            os.fsync(handle.fileno())
        report["canonical"] = {"path": str(output), "bytes": partial.stat().st_size,
                               "sha256": sha256_file(partial),
                               "publish_method": "atomic no-replace hard-link, then remove owned partial"}
        report["canonical_path"] = str(output)
        report["output_bytes"] = report["canonical"]["bytes"]
        # os.rename can overwrite a concurrently created file on POSIX. link is atomic
        # and fails if the target exists; both paths are on the same filesystem.
        os.link(partial, output)
        published = True
        partial.unlink()
        created = False
        directory_fd = os.open(output.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
        report["verified"] = True
        report["status"] = "success"
    finally:
        if created:
            partial.unlink(missing_ok=True)
        # A successfully published canonical is never removed automatically.
        report["canonical_published"] = published


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("source", "out", "manifest-out"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--task-uid", required=True)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--split", choices=("train", "test"), required=True)
    parser.add_argument("--train-demos", type=int, default=20)
    parser.add_argument("--val-demos", type=int, default=5)
    args = parser.parse_args(argv)
    manifest = args.manifest_out.expanduser().absolute()
    destinations = [args.source.expanduser().resolve(), args.out.expanduser().resolve(),
                    args.out.expanduser().with_name(args.out.name + ".partial").resolve()]
    if manifest.resolve() in destinations:
        parser.error("Manifest must be distinct from source, output, and partial")
    report = {"status": "error", "verified": False, "created_utc": datetime.now(timezone.utc).isoformat(),
              "task_uid": args.task_uid, "split": args.split,
              "scope": "lossless selected-demo canonical; not a full-source copy or semantic-label audit",
              "versions": {"h5py": h5py.__version__, "numpy": np.__version__, "hdf5": h5py.version.hdf5_version},
              "limits": {"slice_bytes": SLICE_BYTES, "source_chunk_decoded_bytes": MAX_SOURCE_CHUNK_BYTES},
              "source_deleted": False}
    # Exclusive manifest reservation ensures errors are reviewable without replacing a prior report.
    with manifest.open("x", encoding="utf-8") as destination:
        try:
            if not re.fullmatch(r"[0-9a-fA-F]{64}", args.source_sha256):
                raise ValueError("source-sha256 must contain 64 hexadecimal characters")
            if not args.task_uid.strip() or not args.revision.strip():
                raise ValueError("task-uid and revision must be nonempty")
            convert(args, report)
        except Exception as exc:
            report["status"] = "error"
            report["error"] = f"{type(exc).__name__}: {exc}"
        json.dump(report, destination, indent=2, ensure_ascii=False, allow_nan=False)
        destination.write("\n")
        destination.flush()
        os.fsync(destination.fileno())
    print(f"{report['status']}: {manifest}", file=sys.stderr)
    return 0 if report["status"] == "success" else 2


if __name__ == "__main__":
    raise SystemExit(main())
