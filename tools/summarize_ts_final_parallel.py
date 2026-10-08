#!/usr/bin/env python3
"""Check exact task coverage and aggregate with original BPP task weighting."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    libero_config = args.root.resolve().parent / "libero_config"
    if not (libero_config / "config.yaml").is_file():
        raise ValueError("Require the run's frozen LIBERO configuration")
    os.environ["LIBERO_CONFIG_PATH"] = str(libero_config)
    manifests = sorted(args.root.glob("shard_*/shard_manifest.json"))
    if not manifests:
        raise ValueError("No initialized task shards")
    first = json.loads(manifests[0].read_text())
    expected = {(group, path) for group, paths in first["paths"].items() for path in paths}
    retained = ("seen", first["preserved_first_seen"])
    assigned = {retained}
    seen_shards = set()
    binding = (first["checkpoint_sha256"], first["policy_state_sha256"], first["calibration_sha256"])
    metrics = {"seen": {}, "unseen": {}}
    status = []
    completed_summaries = 1
    completed_trials = 0
    native_successes = 0
    retained_receipt = first["retained_first_task_receipt"]
    retained_path = Path(retained_receipt["directory"])
    if sha256(retained_path / "summary.json") != retained_receipt["summary_sha256"]:
        raise ValueError("Preserved serial summary changed")
    if sha256(retained_path.parents[2] / "VAL_runtime_calibration.json") != binding[2]:
        raise ValueError("Retained serial task and shards used different calibration receipts")
    summary = json.loads((retained_path / "summary.json").read_text())
    completed_trials += summary["recorded_trials"]
    native_successes += summary["native_successes"]

    from tsbpp.libero_epoch_evaluation import task_scores
    from behavior_prompting.train_network.utils.load_env import aggregate_metrics
    from libero.libero.benchmark import get_benchmark_dict
    from behavior_prompting.train_network.utils.libero_util import hdf5_to_bddl

    n_train = sum(row["uid"].startswith("train_") for row in summary["trials"])
    first_path = Path(first["preserved_first_seen"])
    prefix = f"{first_path.parent.name}/{Path(hdf5_to_bddl(str(first_path))).stem}_"
    metrics["seen"].update(task_scores(summary, n_train, prefix=prefix))
    for manifest_path in manifests:
        manifest = json.loads(manifest_path.read_text())
        if (manifest["checkpoint_sha256"], manifest["policy_state_sha256"], manifest["calibration_sha256"]) != binding:
            raise ValueError("Shard EMA/calibration mismatch")
        if manifest["paths"] != first["paths"] or manifest["shards"] != first["shards"]:
            raise ValueError("Shard task catalogue mismatch")
        if manifest["shard"] in seen_shards:
            raise ValueError("Duplicate shard identity")
        seen_shards.add(manifest["shard"])
        jobs = {(row["group"], row["path"]) for row in manifest["jobs"]}
        if len(jobs) != len(manifest["jobs"]) or assigned & jobs:
            raise ValueError("Duplicate task assignment")
        assigned |= jobs
        shard = manifest_path.parent
        progress_path = shard / "progress.json"
        progress = json.loads(progress_path.read_text()) if progress_path.exists() else {"status": "initializing"}
        if progress["status"] == "complete" and (
                progress["planned_tasks"] != len(jobs) or progress["completed_tasks"] != len(jobs)
                or progress["policy_state_sha256"] != binding[1]):
            raise ValueError("Completed shard has incomplete coverage or changed EMA tensors")
        status.append(dict(shard=manifest["shard"], physical_gpu=manifest["physical_gpu"], **progress))
        metric_file = shard / "task_metrics.json"
        if metric_file.exists():
            current = json.loads(metric_file.read_text())
            for group in metrics:
                if metrics[group].keys() & current[group].keys():
                    raise ValueError("Duplicate task metrics across workers")
                metrics[group].update(current[group])
        summaries = list(shard.glob("evaluation/epoch_*/rank*/*/*/summary.json"))
        completed_summaries += len(summaries)
        # Count recorded trial results from completed and active tasks separately
        # from completed task metrics; partial task scores never replace full ones.
        for result in shard.glob("evaluation/epoch_*/rank*/*/*/*/result.json"):
            row = json.loads(result.read_text())
            completed_trials += 1
            native_successes += int(row["native_success"] is True)
    exact_coverage = len(seen_shards) == first["shards"] and assigned == expected
    complete = exact_coverage and all(row["status"] == "complete" for row in status)
    if args.require_complete and not complete:
        raise ValueError("Final metrics require all task shards to finish with exact coverage")
    if complete:
        for group, paths in first["paths"].items():
            splits = ["test"]
            if group == "seen" and n_train:
                splits.append("train")
            expected_keys = {f"mean_score/{split}/{Path(path).parent.name}/{Path(hdf5_to_bddl(path)).stem}_"
                for path in paths for split in splits}
            if set(metrics[group]) != expected_keys:
                raise ValueError("Final task metric identities differ from the full catalogue")
    final = {}
    if complete:
        for group in metrics:
            merged = aggregate_metrics(metrics[group], None, list(get_benchmark_dict().keys()))
            final.update({f"{group}/{key}": value for key, value in merged.items()})
            for split in ("train", "test"):
                key = f"mean_scores/{split}/all"
                if key in merged:
                    final[f"{group}_{split}_mean_score"] = merged[key]
    receipt = dict(status="complete" if complete else "in_progress",
        created_utc=datetime.now(timezone.utc).isoformat(), exact_assignment_coverage=exact_coverage,
        planned_task_count=len(expected), completed_task_count=completed_summaries,
        completed_trial_count=completed_trials, native_successes_so_far=native_successes,
        partial_trial_totals_are_not_final_BPP_task_metrics=True, shards=status,
        checkpoint_sha256=binding[0], policy_state_sha256=binding[1], calibration_sha256=binding[2],
        final_metrics=final)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="ascii")
    temporary.replace(args.output)
    print(json.dumps(receipt, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
