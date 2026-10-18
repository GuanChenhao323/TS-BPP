#!/usr/bin/env python3
"""Tier 2 demo subset with ~30 % infeasible demos, correlated with far targets.

Reads a feasibility sidecar (gen_ksp_feasibility_labels.py) and, per task, keeps K TRAIN
demos of which round(0.3 K) are infeasible: the infeasible ones with the largest far-target
score (EE transport/reach distance) and the feasible ones with the smallest (--mode far), or
by uid order (--mode uid, score-agnostic control). Writes selection JSON with:
  train_episode_uids           BPP(all) / Ours (with per-step masks)
  feasible_train_episode_uids  BPP(filtered)
  per-task counts, achieved infeasible fraction, Spearman(infeasible, score), shortfalls.
Only natural TRAIN episodes are eligible by default (val stays the fixed natural split).
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "implementation"))

from ksp.datagen.envelope import select_infeasible_subset  # noqa: E402
from ksp.datagen.feasibility_sidecar import load_feasibility_sidecar  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sidecar", type=Path, required=True, help="feasibility manifest.json")
    parser.add_argument("--sidecar-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--target-fraction", type=float, default=0.3)
    parser.add_argument("--keep-per-task", type=int, default=None, help="Default: largest K meeting the fraction")
    parser.add_argument("--mode", choices=("far", "uid"), default="far")
    parser.add_argument("--include-generated", action="store_true", help="Also select among generated episodes")
    args = parser.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"Refusing to overwrite {args.out}")
    sidecar = load_feasibility_sidecar(args.sidecar, args.sidecar_sha256)
    per_task = {}
    for uid, row in sidecar.rows.items():
        if row["role"] != "train":
            continue
        if row.get("ksp_data_kind", "natural") != "natural" and not args.include_generated:
            continue
        per_task.setdefault(row["task_uid"], []).append(
            {"episode_uid": uid, "infeasible": bool(row["summary"]["infeasible"]), "score": float(row["score"])})
    result = select_infeasible_subset(per_task, target_fraction=args.target_fraction,
                                      keep_per_task=args.keep_per_task, mode=args.mode)
    kept = sorted(u for s in result["selection"].values() for u in s["kept"])
    feasible = sorted(u for s in result["selection"].values() for u in s["kept_feasible"])
    out = {"sidecar_manifest": str(args.sidecar.resolve()), "sidecar_sha256": args.sidecar_sha256,
           "envelope": sidecar.manifest["envelope"], "command": sys.argv,
           "train_episode_uids": kept, "feasible_train_episode_uids": feasible,
           "per_task_kept": {t: s["n_kept"] for t, s in result["selection"].items()},
           **{k: v for k, v in result.items() if k != "selection"}, "selection": result["selection"]}
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"tasks": len(per_task), "kept": len(kept), "feasible_kept": len(feasible),
                      "infeasible_fraction": result["infeasible_fraction"],
                      "spearman_infeasible_vs_score": result["spearman_infeasible_vs_score"],
                      "shortfall_tasks": len(result["shortfalls"]),
                      "sha256": hashlib.sha256(args.out.read_bytes()).hexdigest()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
