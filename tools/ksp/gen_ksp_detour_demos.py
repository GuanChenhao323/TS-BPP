#!/usr/bin/env python3
"""Generate KSP B2 detour demonstrations (prompt-pool only, never queries).

Per scripted move stage: 1-3 waypoints, lateral U(-0.25, 0.25) m, lift U(0, 0.30) m,
orientation +-30 deg, segment max_pos_speed U(0.2, 1.2) m/s nominal (= action-norm cap
with the default OSC scale 0.05 m/unit at 20 Hz; the controller clips each axis to 1),
dwell with p=0.3 for U(0.5, 2) s. Grasp/place poses, pregrasp approach (last 5 cm) and
target_pos_variation_range are upstream's, unchanged. New initial states; BDDL-verified.

--mode probe : 5 tasks x 20 demos (stratified, SHA-ordered), writes probe_report.json with
               success rate, seconds/demo/worker and the go flag (>=80 %, <=120 s/demo).
--mode full  : 10 per training task.

Example (server):
  LIBERO_CONFIG_PATH=... MUJOCO_GL=egl python tools/ksp/gen_ksp_detour_demos.py --mode probe \
      --bpp-root ~/BPP --plan .../libero_formal_data_plan_200gb_20260930.json \
      --canonical-root /data/.../data/canonical --out-dir /data/.../ksp_gen/b2_probe_v1 \
      --workers 5 --gpus 0 1 2 3 4
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "implementation"))

from ksp.datagen.cli_common import add_generation_args, base_job, execute, scopes_for  # noqa: E402
from ksp.datagen.runner import probe_report, write_json_atomic  # noqa: E402
from ksp.datagen.schedules import DEFAULT_PROBE_QUOTAS, DetourConfig, select_probe_tasks  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_generation_args(parser)
    parser.add_argument("--mode", choices=("probe", "full"), required=True)
    parser.add_argument("--n-per-task", type=int, default=None, help="Default: 20 (probe) / 10 (full)")
    parser.add_argument("--probe-min-success", type=float, default=0.80)
    parser.add_argument("--probe-max-seconds", type=float, default=120.0)
    defaults = DetourConfig()
    parser.add_argument("--lateral", type=float, nargs=2, default=list(defaults.lateral_m))
    parser.add_argument("--lift", type=float, nargs=2, default=list(defaults.lift_m))
    parser.add_argument("--rot-deg", type=float, default=defaults.rot_deg)
    parser.add_argument("--holding-rot-scale", type=float, default=defaults.holding_rot_scale)
    parser.add_argument("--speed", type=float, nargs=2, default=list(defaults.speed_mps))
    parser.add_argument("--dwell-p", type=float, default=defaults.dwell_p)
    parser.add_argument("--dwell-s", type=float, nargs=2, default=list(defaults.dwell_s))
    parser.add_argument("--waypoints", type=int, nargs=2, default=list(defaults.n_waypoints))
    args = parser.parse_args(argv)
    job = base_job(args, "b2")
    job["n_per_task"] = args.n_per_task or (20 if args.mode == "probe" else 10)
    job["detour"] = dict(n_waypoints=tuple(args.waypoints), lateral_m=tuple(args.lateral), lift_m=tuple(args.lift),
                         rot_deg=args.rot_deg, holding_rot_scale=args.holding_rot_scale,
                         speed_mps=tuple(args.speed), dwell_p=args.dwell_p, dwell_s=tuple(args.dwell_s))
    DetourConfig(**job["detour"]).validate()
    if args.mode == "probe":
        job["attempt_factor"] = max(args.attempt_factor, 2.0)
        job["min_success_rate"] = None  # the probe measures the rate; never abort early
    scopes = scopes_for(args)
    if args.mode == "probe" and not args.tasks:
        scopes = select_probe_tasks(scopes, DEFAULT_PROBE_QUOTAS)
    summaries = execute(args, job, scopes, run_name=f"b2_{args.mode}")
    if args.mode == "probe" and summaries:
        report = probe_report(summaries, min_success=args.probe_min_success,
                              max_seconds_per_demo=args.probe_max_seconds)
        report["n_per_task"] = job["n_per_task"]
        report["detour_config"] = job["detour"]
        write_json_atomic(args.out_dir / "probe_report.json", report)
        print(json.dumps({k: report[k] for k in ("tasks", "attempts", "successes", "success_rate",
                                                 "seconds_per_success_per_worker", "go")}, indent=2))
        return 0 if report["go"] else 3
    bad = [s for s in summaries if s.get("status") != "complete"]
    print(f"B2 generation: {len(summaries) - len(bad)}/{len(summaries)} tasks complete")
    return 0 if not bad else 2


if __name__ == "__main__":
    raise SystemExit(main())
