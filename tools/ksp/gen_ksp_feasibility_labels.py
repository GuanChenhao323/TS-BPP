#!/usr/bin/env python3
"""Per-step action-feasibility labels (constrained-executor proxy, Tier 2) as a sidecar.

Envelope (KSP v4 d): |dpos| <= 0.015 m/step, |drot| <= 0.05 rad/step (commanded OSC
set-point offsets by default), workspace z <= z_table + 0.35, |y| <= 0.30, and an x range
computed from the NATURAL demos in scope (train+val episodes of the natural manifests)
so it contains all of them. CPU only; reads canonical actions/ee_pos/ee_ori.

Outputs a new sidecar directory (manifest.json, episodes.jsonl, episode_*.npz) and prints
calibration statistics (fraction of infeasible demos per criterion, commanded/achieved
motion quantiles) so thresholds can be reviewed before Tier 2 training.

z_table: pass --z-table, or --z-table-from-gen-logs <generation dir> to use the median
table-top estimate the generator recorded (table box geom top) for the same suite.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "implementation"))

from ksp.datagen.envelope import (MOTION_SOURCES, Envelope, demo_summary, far_target_score,  # noqa: E402
                                  label_steps, x_range_from_episodes)
from ksp.datagen.feasibility_sidecar import write_feasibility_sidecar  # noqa: E402
from ksp.datagen.constants import OSC_POS_SCALE_M  # noqa: E402
from ksp.datagen.runner import resolve_task_scope  # noqa: E402


def z_table_from_logs(gen_dir):
    values = []
    for path in Path(gen_dir).rglob("*.attempts.jsonl"):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row.get("success") and row.get("table_top_z_est") is not None:
                values.append(float(row["table_top_z_est"]))
    if not values:
        raise SystemExit(f"No table_top_z_est in successful attempts under {gen_dir}")
    return float(np.median(values)), {"n": len(values), "min": min(values), "max": max(values)}


def load_manifest(path):
    raw = Path(path).read_bytes()
    record = json.loads(raw)
    if not (record.get("status") == "success" and record.get("verified") and record.get("canonical_published")):
        raise SystemExit(f"Unverified manifest {path}")
    return record, hashlib.sha256(raw).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan", type=Path, help="Formal data plan (natural manifests via --canonical-root)")
    parser.add_argument("--canonical-root", type=Path)
    parser.add_argument("--suites", nargs="+", choices=("chain", "combination"), default=["combination"])
    parser.add_argument("--extra-manifests", nargs="*", default=[], type=Path,
                        help="Generated (ksp_generated) manifests to label too; never used for the x range")
    parser.add_argument("--roles", nargs="+", default=["train", "val"], choices=("train", "val"))
    parser.add_argument("--out", type=Path, required=True, help="NEW sidecar directory")
    parser.add_argument("--z-table", type=float)
    parser.add_argument("--z-table-from-gen-logs", type=Path)
    parser.add_argument("--x-margin", type=float, default=0.0)
    parser.add_argument("--max-dpos", type=float, default=0.015)
    parser.add_argument("--max-drot", type=float, default=0.05)
    parser.add_argument("--z-above-table", type=float, default=0.35)
    parser.add_argument("--y-abs-max", type=float, default=0.30)
    parser.add_argument("--motion-source", choices=MOTION_SOURCES, default="commanded")
    args = parser.parse_args(argv)
    import h5py
    if (args.z_table is None) == (args.z_table_from_gen_logs is None):
        parser.error("Give exactly one of --z-table / --z-table-from-gen-logs")
    z_info = None
    z_table = args.z_table
    if z_table is None:
        z_table, z_info = z_table_from_logs(args.z_table_from_gen_logs)
    natural = []
    if args.plan:
        scopes = resolve_task_scope(args.plan, args.canonical_root, Path("/nonexistent"), args.suites)
        natural = [Path(s["natural_manifest"]) for s in scopes]
    manifests = [(p, False) for p in natural] + [(p, True) for p in args.extra_manifests]
    if not manifests:
        parser.error("No manifests in scope")
    episodes = []
    for path, generated in manifests:
        record, msha = load_manifest(path)
        if bool(record.get("ksp_generated")) != generated:
            raise SystemExit(f"{path}: ksp_generated flag disagrees with how it was passed")
        with h5py.File(record["canonical_path"], "r") as f:
            for e in record["episodes"]:
                if e["role"] not in args.roles:
                    continue
                demo = f["data"][e["demo_key"]]
                episodes.append({"episode_uid": e["episode_uid"], "task_uid": record["task_uid"], "role": e["role"],
                                 "length": int(e["length"]), "canonical_path": record["canonical_path"],
                                 "canonical_sha256": record["canonical"]["sha256"], "manifest_path": str(path),
                                 "manifest_sha256": msha, "ksp_data_kind": e.get("ksp_data_kind", "natural"),
                                 "actions": np.asarray(demo["actions"][()], dtype=float),
                                 "ee_pos": np.asarray(demo["obs/ee_pos"][()], dtype=float),
                                 "ee_ori": np.asarray(demo["obs/ee_ori"][()], dtype=float)})
    natural_eps = [e for e in episodes if e["ksp_data_kind"] == "natural"]
    if not natural_eps:
        raise SystemExit("The x range must be computed from natural demos; none in scope")
    # The commanded targets of natural demos are inside the range too.
    x_points = []
    for e in natural_eps:
        target = np.vstack([e["ee_pos"][:1], e["ee_pos"][:-1]]) + np.clip(e["actions"][:, :3], -1, 1) * OSC_POS_SCALE_M
        x_points += [e["ee_pos"], target]
    x_range = x_range_from_episodes(x_points, args.x_margin)
    envelope = Envelope(max_dpos_m=args.max_dpos, max_drot_rad=args.max_drot, z_table=z_table,
                        z_above_table_m=args.z_above_table, y_abs_max_m=args.y_abs_max, x_range=x_range)
    rows = []
    for e in episodes:
        labels = label_steps(e["actions"], e["ee_pos"], envelope, ee_ori=e["ee_ori"], source=args.motion_source)
        if len(labels["action_feasible"]) != e["length"]:
            raise SystemExit(f"Length mismatch for {e['episode_uid']}")
        far = far_target_score(e["ee_pos"], e["actions"][:, 6])
        rows.append({k: v for k, v in e.items() if k not in ("actions", "ee_pos", "ee_ori")}
                    | {"labels": labels, "summary": demo_summary(labels), "far": far, "score": far["score"]})
    manifest = write_feasibility_sidecar(args.out, rows, envelope=envelope.to_json() | {
        "motion_source": args.motion_source, "z_table_source": "cli" if args.z_table is not None else
        {"gen_logs": str(args.z_table_from_gen_logs), **z_info}, "x_range_from": "natural train+val episodes in scope"},
        provenance={"command": sys.argv, "manifests": [str(p) for p, _ in manifests]})
    nat = [r for r in rows if r["ksp_data_kind"] == "natural"]

    def frac(key):
        return float(np.mean([r["summary"][key] > 0 for r in nat])) if nat else None

    cmd = np.concatenate([r["labels"]["commanded_dpos_m"] for r in nat])
    ach = np.concatenate([r["labels"]["achieved_dpos_m"] for r in nat])
    rot = np.concatenate([r["labels"]["commanded_drot_rad"] for r in nat])
    q = [50, 90, 99, 100]
    report = {"episodes": len(rows), "natural_episodes": len(nat),
              "infeasible_fraction_all": manifest["infeasible_episode_fraction"],
              "natural_infeasible_fraction": float(np.mean([r["summary"]["infeasible"] for r in nat])),
              "natural_demo_fraction_with": {"dpos": frac("n_dpos_violations"), "drot": frac("n_drot_violations"),
                                             "box": frac("n_box_violations")},
              "natural_step_quantiles": {"commanded_dpos_m": np.percentile(cmd, q).tolist(),
                                         "achieved_dpos_m": np.percentile(ach, q).tolist(),
                                         "commanded_drot_rad": np.percentile(rot, q).tolist(), "q": q},
              "x_range": list(x_range), "z_max": envelope.z_max,
              "sidecar_manifest_sha256": hashlib.sha256((args.out / "manifest.json").read_bytes()).hexdigest()}
    (args.out / "calibration_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
