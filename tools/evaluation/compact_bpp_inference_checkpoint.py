"""Remove only native BPP optimizer state, preserving an inference checkpoint.

A trusted source path AND SHA256 are mandatory. This uses native dill loading
on CPU and never instantiates a policy, downloads weights, deletes the source,
or changes evaluation code. --inspect-only counts serialization bytes without
writing a checkpoint. Conversion publishes only after lossless verification.
"""
from __future__ import annotations

import sys
from pathlib import Path


import argparse
from collections import defaultdict
from dataclasses import fields, is_dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
import re
import struct
import tempfile
import time

import dill
import numpy as np
from omegaconf.base import Node
import torch


SCHEMA = "tsbpp-native-inference-checkpoint-1"


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for data in iter(lambda: stream.read(8 << 20), b""):
            result.update(data)
    return result.hexdigest()


def identity(path):
    stat = Path(path).stat()
    return {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns, "device": stat.st_dev, "inode": stat.st_ino}


def load_checkpoint(path):
    # mmap keeps optimizer tensors out of a second RAM-sized copy. CPU mapping
    # also prevents deserialization from allocating on stored CUDA devices.
    return torch.load(path, map_location="cpu", pickle_module=dill, weights_only=False, mmap=True)


def retain_inference_payload(source):
    if not isinstance(source, dict) or not {"state_dicts", "cfg", "pickles"} <= source.keys():
        raise ValueError("Require the native BPP cfg/state_dicts/pickles checkpoint schema")
    states = source["state_dicts"]
    if not isinstance(states, dict) or not isinstance(states.get("model"), dict) or "optimizer" not in states:
        raise ValueError("Require complete model state and a separate optimizer to remove")
    if not isinstance(source["pickles"], dict):
        raise ValueError("Native pickles must remain a mapping")
    if type(source) is not dict or type(states) is not dict:
        raise ValueError("Unexpected checkpoint-root/state-container subclass; review before conversion")
    # No tensor cloning, casting, model-key filtering, cfg editing, or unpickling
    # the native pickles. Unknown top-level/state keys are conservatively kept.
    retained = dict(source)
    retained["state_dicts"] = {key: value for key, value in states.items() if key != "optimizer"}
    return retained


class CountingWriter:
    """A serialization sink: consumes buffers but retains no byte payload."""
    def __init__(self, stream=None, max_bytes=None):
        self.stream, self.max_bytes, self.bytes = stream, max_bytes, 0

    def write(self, data):
        count = len(data)
        if self.max_bytes is not None and self.bytes + count > self.max_bytes:
            raise OSError("Explicit checkpoint output-byte limit exceeded")
        if self.stream is not None:
            written = self.stream.write(data)
            if written != count:
                raise OSError("Short checkpoint write")
        self.bytes += count
        return count

    def flush(self):
        if self.stream is not None:
            self.stream.flush()

    def tell(self):
        return self.bytes


def serialized_bytes(payload):
    counter = CountingWriter()
    torch.save(payload, counter, pickle_module=dill)
    return counter.bytes


def tensor_digest(value):
    if value.layout != torch.strided or value.is_quantized or value.device.type != "cpu":
        raise ValueError("Only dense unquantized CPU checkpoint tensors are supported")
    # Contiguous logical values, including NaN payload and signed zero bits.
    raw = value.detach().contiguous().reshape(-1).view(torch.uint8).numpy()
    result = hashlib.sha256()
    for start in range(0, raw.size, 8 << 20):
        result.update(raw[start:start + (8 << 20)])
    return result.hexdigest()


def verify_retained(left, right):
    """Strict tensor/value/config comparison; unknown metadata fails closed.

    Preserve tensor view layout/storage sharing as well as logical value bits.
    OmegaConf nodes are walked WITHOUT interpolation resolution, including their
    dataclass metadata; parent/cache links are derived and never evaluated.
    """
    receipts, aliases, reverse_aliases = {}, {}, {}
    counts = {"tensor_count": 0, "metadata_leaf_count": 0, "omegaconf_node_count": 0}

    def compare(a, b, path):
        if type(a) is not type(b):
            raise ValueError("Retained type differs: " + path)
        if isinstance(a, torch.Tensor):
            expected = (a.dtype, tuple(a.shape), tuple(a.stride()), a.storage_offset(), a.requires_grad)
            actual = (b.dtype, tuple(b.shape), tuple(b.stride()), b.storage_offset(), b.requires_grad)
            before_digest, after_digest = tensor_digest(a), tensor_digest(b)
            if expected != actual or before_digest != after_digest:
                raise ValueError("Retained tensor differs: " + path)
            first, second = a.untyped_storage()._cdata, b.untyped_storage()._cdata
            if aliases.setdefault(first, second) != second or reverse_aliases.setdefault(second, first) != first:
                raise ValueError("Retained tensor storage sharing differs: " + path)
            receipts[path] = {"dtype": str(a.dtype), "shape": list(a.shape), "stride": list(a.stride()),
                              "storage_offset": a.storage_offset(), "sha256": before_digest, "bitwise_verified": True}
            counts["tensor_count"] += 1
        elif isinstance(a, Node):
            counts["omegaconf_node_count"] += 1
            compare(a._metadata, b._metadata, path + "/@metadata")
            if hasattr(a, "_content"):
                compare(a.__dict__["_content"], b.__dict__["_content"], path + "/@content")
            else:
                compare(a._value(), b._value(), path + "/@value")
        elif isinstance(a, dict):
            if list(a) != list(b):
                raise ValueError("Retained mapping keys/order differ: " + path)
            for key in a:
                compare(a[key], b[key], path + "/" + repr(key))
            if isinstance(a, defaultdict):
                compare(a.default_factory, b.default_factory, path + "/@factory")
            if hasattr(a, "__dict__"):
                compare(vars(a), vars(b), path + "/@attrs")
        elif isinstance(a, (list, tuple)):
            if len(a) != len(b):
                raise ValueError("Retained sequence length differs: " + path)
            for index, (x, y) in enumerate(zip(a, b)):
                compare(x, y, path + "/" + str(index))
        elif is_dataclass(a) and not isinstance(a, type):
            for field in fields(a):
                compare(getattr(a, field.name), getattr(b, field.name), path + "/" + field.name)
        elif isinstance(a, np.ndarray):
            if a.dtype.hasobject:
                raise ValueError("Object-array metadata needs an explicit verifier: " + path)
            if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
                raise ValueError("Retained NumPy metadata differs: " + path)
            counts["metadata_leaf_count"] += 1
        elif isinstance(a, np.generic):
            if a.dtype != b.dtype or a.tobytes() != b.tobytes():
                raise ValueError("Retained NumPy scalar differs: " + path)
            counts["metadata_leaf_count"] += 1
        elif isinstance(a, float):
            if struct.pack("!d", a) != struct.pack("!d", b):
                raise ValueError("Retained float bits differ: " + path)
            counts["metadata_leaf_count"] += 1
        elif a is b or isinstance(a, (str, bytes, int, bool, type(None), Path, torch.dtype, torch.device)):
            if a != b:
                raise ValueError("Retained metadata differs: " + path)
            counts["metadata_leaf_count"] += 1
        else:
            raise ValueError(f"Unsupported retained metadata {type(a).__name__}: {path}")
    compare(left, right, "payload")
    return {**counts, "tensor_receipts": receipts, "all_retained_content_verified": True,
            "tensor_storage_aliases_verified": True, "cfg_interpolations_resolved": False}


def storage_summary(payload):
    """Unique serialized torch-storage bytes; tensors may share full storage."""
    unique, count = {}, 0
    def visit(value):
        nonlocal count
        if isinstance(value, torch.Tensor):
            unique[value.untyped_storage()._cdata] = value.untyped_storage().nbytes()
            count += 1
        elif isinstance(value, dict):
            for item in value.values():
                visit(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                visit(item)
    visit(payload)
    return {"tensor_count": count, "unique_storages": len(unique), "unique_storage_bytes": sum(unique.values())}


def process(args, report):
    source = args.source.absolute()
    before = identity(source)
    if source.is_symlink() or not source.is_file():
        raise ValueError("Require the explicit regular source checkpoint, not a symlink")
    if not re.fullmatch(r"[0-9a-f]{64}", args.expected_source_sha256):
        raise ValueError("Require an explicit lowercase source SHA256")
    actual = sha256(source)
    if actual != args.expected_source_sha256:
        raise ValueError("Source checkpoint SHA256 mismatch")
    report.update(source_path=str(source), source_sha256=actual, source_before=before)
    payload = load_checkpoint(source)
    retained = retain_inference_payload(payload)
    report.update(source_top_level_keys=list(payload), retained_top_level_keys=list(retained),
                  source_state_dict_keys=list(payload["state_dicts"]), retained_state_dict_keys=list(retained["state_dicts"]),
                  removed_keys=["state_dicts.optimizer"], retained_pickle_keys=list(retained["pickles"]),
                  model_storage=storage_summary(retained["state_dicts"]["model"]),
                  removed_optimizer_storage=storage_summary(payload["state_dicts"]["optimizer"]))
    report["counted_output_bytes"] = serialized_bytes(retained)
    report["counted_savings_after_separate_source_cleanup_bytes"] = before["bytes"] - report["counted_output_bytes"]
    report["peak_additional_checkpoint_bytes"] = report["counted_output_bytes"]
    if args.inspect_only:
        if identity(source) != before:
            raise ValueError("Source changed during inspection")
        report.update(status="inspected_only", source_unchanged=True, output_written=False,
                      retained_content_roundtrip_verified=False)
        return
    output = args.out.absolute()
    if output == source or os.path.lexists(output):
        raise FileExistsError("Never overwrite source or existing output")
    if not output.parent.is_dir():
        raise ValueError("Output parent must already exist")
    if args.max_output_bytes is not None and report["counted_output_bytes"] > args.max_output_bytes:
        raise ValueError("Counted output exceeds explicit byte limit")
    # mkstemp owns only its new inode. Existing files are never cleaned up.
    descriptor, temporary = tempfile.mkstemp(prefix=output.name + ".", suffix=".partial", dir=output.parent)
    temporary = Path(temporary)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            writer = CountingWriter(stream, args.max_output_bytes)
            torch.save(retained, writer, pickle_module=dill)
            stream.flush()
            os.fsync(stream.fileno())
        restored = load_checkpoint(temporary)
        report["verification"] = verify_retained(retained, restored)
        report["output_bytes"] = temporary.stat().st_size
        if report["output_bytes"] != report["counted_output_bytes"]:
            raise ValueError("Saved checkpoint size differs from dry serialization")
        report["output_sha256"] = sha256(temporary)
        if identity(source) != before:
            raise ValueError("Source changed during conversion")
        # Hard-link publication is atomic and fails even if a target appeared
        # after validation. It does not allocate a second payload-sized copy.
        os.link(temporary, output)
        report.update(status="verified", output_path=str(output), output_written=True, source_unchanged=True,
                      retained_content_roundtrip_verified=True, source_deleted=False,
                      publication="atomic no-replace hard link, then unlink owned temporary")
    finally:
        temporary.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--expected-source-sha256", required=True)
    parser.add_argument("--source-hf-repo", required=True)
    parser.add_argument("--source-hf-path", required=True)
    parser.add_argument("--source-hf-revision", required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--report", required=True, help="New JSON path, or '-' for stdout (read-only inspection)")
    parser.add_argument("--inspect-only", action="store_true")
    parser.add_argument("--max-output-bytes", type=int)
    args = parser.parse_args(argv)
    if args.inspect_only == (args.out is not None):
        parser.error("Use --inspect-only without --out, or conversion with --out")
    if args.max_output_bytes is not None and args.max_output_bytes < 1:
        parser.error("max-output-bytes must be positive")
    report_path = None if args.report == "-" else Path(args.report).absolute()
    if report_path is not None:
        if report_path == args.source.absolute() or report_path == (args.out.absolute() if args.out else None):
            raise ValueError("Report must differ from source/output")
        with report_path.open("x") as stream:
            stream.write('{}\n')
    started = time.perf_counter()
    report = {"schema": SCHEMA, "status": "starting", "created_utc": datetime.now(timezone.utc).isoformat(),
              "command": [sys.executable, str(Path(__file__).resolve())] + (sys.argv[1:] if argv is None else argv),
              "source_hf": {"repo": args.source_hf_repo, "path": args.source_hf_path, "revision": args.source_hf_revision},
              "source_expected_sha256": args.expected_source_sha256, "source_deleted": False,
              "output_written": False, "torch": torch.__version__, "dill": dill.__version__,
              "tool_sha256": sha256(__file__)}
    try:
        process(args, report)
        code = 0
    except Exception as exc:
        report.update(status="error", error={"type": type(exc).__name__, "message": str(exc)})
        code = 2
    report["elapsed_seconds"] = time.perf_counter() - started
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if report_path is not None:
        report_path.write_text(text)
        print(json.dumps({"status": report["status"], "report": str(report_path)}))
    else:
        print(text, end="")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
