#!/usr/bin/env python3
"""Merge independently verified R1 causal bundles without re-deriving indices.

Every input bundle is first parsed by CausalReplayContract, so its array hashes,
source manifests and causal index contract remain authoritative. The merged
bundle copies those exact NPZ arrays, records each parent-contract SHA256, and
normalizes only the *evidence type* to the explicit composite contract.

No RGB/action payload, success label, effect label or model output is read.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys

from tsbpp.causal_replay import (
    CausalReplayContract, SCHEMA_VERSION, COMPOSITE_EVIDENCE_TYPE,
)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def merge(inputs, hashes, output):
    if len(inputs) != len(hashes) or len(inputs) < 2:
        raise ValueError("Require matching paths/SHA256 values for at least two causal bundles")
    if len(set(hashes)) != len(hashes):
        raise ValueError("Parent causal contracts must be distinct")
    output = Path(output)
    if output.exists():
        raise ValueError("Refuse to overwrite a composite causal bundle")
    contracts = [CausalReplayContract(path, expected_sha256=digest)
                 for path, digest in zip(inputs, hashes)]
    uids = [uid for contract in contracts for uid in contract.episodes]
    if len(uids) != len(set(uids)):
        raise ValueError("The same episode UID appears in multiple parent causal contracts")

    output.mkdir(parents=True)
    entries = []
    query_count = 0
    role_counts = Counter()
    for contract, parent_path in zip(contracts, inputs):
        parent_root = Path(parent_path).resolve().parent
        for uid, record in sorted(contract.episodes.items()):
            source = dict(record.source)
            parent_arrays = parent_root / source["arrays_path"]
            if sha256(parent_arrays) != source["arrays_sha256"]:
                raise ValueError("Parent causal array changed")
            name = "episode_" + hashlib.sha256(uid.encode()).hexdigest()[:24] + ".npz"
            destination = output / name
            shutil.copyfile(parent_arrays, destination)
            source["arrays_path"] = name
            source["arrays_sha256"] = sha256(destination)
            source["evidence_type"] = COMPOSITE_EVIDENCE_TYPE
            source["evidence_suite_sha256"] = contract.sha256
            source["parent_causal_manifest"] = str(Path(parent_path).resolve())
            source["parent_causal_sha256"] = contract.sha256
            entries.append(source)
            query_count += int(source["query_count"])
            role_counts[source["split"]] += 1

    jsonl = output / "episodes.jsonl"
    with jsonl.open("x", encoding="utf-8") as stream:
        for row in entries:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "command": sys.argv,
        "evidence_type": COMPOSITE_EVIDENCE_TYPE,
        "evidence_suite_sha256s": list(hashes),
        "parent_contracts": [
            {"path": str(Path(path).resolve()), "sha256": digest,
             "evidence_type": contract.evidence_type,
             "episode_count": len(contract.episodes)}
            for path, digest, contract in zip(inputs, hashes, contracts)
        ],
        "episode_count": len(entries),
        "query_count": query_count,
        "role_counts": dict(role_counts),
        "episodes_jsonl": jsonl.name,
        "episodes_jsonl_sha256": sha256(jsonl),
        "semantic_labels_generated": False,
        "indices_rederived": False,
        "definitions": {
            "merge": "exact parent causal arrays copied byte-for-byte; only bundle-relative filenames and composite evidence provenance change",
            "recovery": "error-correction episodes retain their source manifest and query-only recovery semantics",
        },
    }
    pending = output / "manifest.pending.json"
    pending.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n",
                       encoding="ascii")
    pending.rename(output / "manifest.json")
    # Parse the newly published contract immediately; this is CPU-only and
    # catches any schema/provenance incompatibility before training.
    result_sha = sha256(output / "manifest.json")
    CausalReplayContract(output / "manifest.json", expected_sha256=result_sha)
    return manifest, result_sha


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, action="append", required=True)
    parser.add_argument("--sha256", action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest, digest = merge(args.manifest, args.sha256, args.output)
    print(json.dumps({
        "status": "composite_causal_contract_written",
        "path": str(args.output / "manifest.json"),
        "sha256": digest,
        "episodes": manifest["episode_count"],
        "queries": manifest["query_count"],
        "parents": manifest["evidence_suite_sha256s"],
    }, indent=2))


if __name__ == "__main__":
    main()
