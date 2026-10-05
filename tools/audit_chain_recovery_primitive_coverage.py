#!/usr/bin/env python3
"""Audit LIBERO-Gen Chain tasks against the approved recovery primitive protocols.

This is metadata-only.  It never labels a latent TS-BPP stage.  Native
execution_steps are used only to answer whether a task's *first requirement*
has an implemented recovery-data collector:
  Open -> under-act/retry replay
  TurnOn -> under-act/retry replay
  Touch->Place -> under-act/retry replay (push)
  Grasp->Place -> missed-grasp/drop collector

Any other first-step pattern is reported unsupported rather than guessed.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import yaml


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def classify(steps):
    if not steps:
        return "unsupported"
    parsed = [item.lower().split() for item in steps]
    head = parsed[0][0]
    if head == "open" and len(parsed[0]) == 2:
        return "open"
    if head == "turnon" and len(parsed[0]) == 2:
        return "turnon"
    if (head == "touch" and len(parsed) >= 2 and parsed[1][0] == "place"
            and len(parsed[0]) == 2 and len(parsed[1]) == 3
            and parsed[0][1] == parsed[1][1]):
        return "push"
    if (head == "grasp" and len(parsed) >= 2 and parsed[1][0] == "place"
            and len(parsed[0]) == 2 and len(parsed[1]) == 3
            and parsed[0][1] == parsed[1][1]):
        return "pick_place"
    return "unsupported"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bddl-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Refuse to overwrite a recovery coverage audit")
    groups = (
        "libero_goal_chain_firststep_view",
        "libero_goal_chain_secondstep_view",
        "libero_goal_chain_selected_inverse_view",
    )
    rows = []
    source_receipts = {}
    for group in groups:
        path = args.bddl_root / group / "task_metadata.yaml"
        if not path.is_file():
            raise FileNotFoundError(path)
        payload = yaml.safe_load(path.read_text())
        source_receipts[str(path.resolve())] = sha256(path)
        for name, metadata in payload["tasks"].items():
            steps = metadata.get("execution_steps", [])
            primitive = classify(steps)
            rows.append({
                "group": group,
                "task_name": name,
                "first_requirement_primitive": primitive,
                "execution_steps": steps,
                "collector": ({
                    "open": "chain-primitive-underact-retry-v1",
                    "turnon": "chain-primitive-underact-retry-v1",
                    "push": "chain-primitive-underact-retry-v1",
                    "pick_place": "missed-grasp-retry-v1 / transport-drop-retry-v1",
                }.get(primitive)),
                "metadata_only_classification": True,
                "latent_stage_label_generated": False,
            })
    counts = Counter(row["first_requirement_primitive"] for row in rows)
    unsupported = [row for row in rows if row["first_requirement_primitive"] == "unsupported"]
    result = {
        "schema": "tsbpp-chain-recovery-primitive-coverage-1",
        "source_receipts": source_receipts,
        "groups": list(groups),
        "task_count": len(rows),
        "primitive_counts": dict(counts),
        "unsupported_count": len(unsupported),
        "unsupported_tasks": unsupported,
        "rows": rows,
        "interpretation": (
            "Coverage of data-collection protocols over native declared first requirements only. "
            "It is not recovery success, model supervision, or a latent-stage annotation."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="ascii")
    print(json.dumps({
        "status": "coverage_audit_written",
        "tasks": len(rows),
        "primitive_counts": dict(counts),
        "unsupported": len(unsupported),
        "sha256": sha256(args.output),
    }))


if __name__ == "__main__":
    main()
