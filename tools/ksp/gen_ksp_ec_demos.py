#!/usr/bin/env python3
"""Generate KSP EC recovery demonstrations (query-only, is_task_error_correction=True).

P1 grasp slip: gripper forced open U(0.2, 0.5) s after it closes on the target;
the scripted planner replans from the current sim state (regrasp, place).
P3 transport drop: held object teleported to a free reachable table spot, gripper
opened; replan. 4 per task per type (default), new initial states, BDDL-verified.
Training tasks of the formal plan only (Chain 311 / Combination 164).

Example (server):
  LIBERO_CONFIG_PATH=... MUJOCO_GL=egl python tools/ksp/gen_ksp_ec_demos.py \
      --bpp-root ~/BPP --plan .../libero_formal_data_plan_200gb_20260930.json \
      --canonical-root /data/.../data/canonical --out-dir /data/.../ksp_gen/ec_v1 \
      --suites combination --workers 12 --gpus 0 1 2 3 4 5
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "implementation"))

from ksp.datagen.cli_common import add_generation_args, base_job, execute, scopes_for  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_generation_args(parser)
    parser.add_argument("--n-per-type", type=int, default=4)
    parser.add_argument("--p3-yaw-jitter-deg", type=float, default=0.0)
    args = parser.parse_args(argv)
    job = base_job(args, "ec")
    job["n_per_type"] = args.n_per_type
    job["p3_overrides"] = {"yaw_jitter_deg": args.p3_yaw_jitter_deg}
    scopes = scopes_for(args)
    summaries = execute(args, job, scopes, run_name="ec")
    bad = [s for s in summaries if s.get("status") != "complete"]
    print(f"EC generation: {len(summaries) - len(bad)}/{len(summaries)} tasks complete")
    return 0 if not bad else 2


if __name__ == "__main__":
    raise SystemExit(main())
