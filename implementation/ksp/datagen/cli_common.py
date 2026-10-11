"""Shared argument parsing / provenance for tools/ksp/gen_*.py generation CLIs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

from .runner import resolve_task_scope, run_pool, utc, write_json_atomic

PACKAGE_DIR = Path(__file__).resolve().parent


def add_generation_args(parser: argparse.ArgumentParser):
    parser.add_argument("--bpp-root", type=Path, required=True, help="Upstream BPP checkout (with deps/LIBERO)")
    parser.add_argument("--plan", type=Path, required=True, help="Formal data plan JSON (suite/split/task_uid/path)")
    parser.add_argument("--canonical-root", type=Path, required=True, help="Root of natural canonical HDF5 + manifests")
    parser.add_argument("--out-dir", type=Path, required=True, help="New or resumable generation directory")
    parser.add_argument("--suites", nargs="+", choices=("chain", "combination"), default=["chain", "combination"])
    parser.add_argument("--tasks", nargs="*", default=None, help="Restrict to these task UIDs or task names")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--gpus", type=int, nargs="*", default=[0], help="EGL device ids, assigned round-robin")
    parser.add_argument("--generator-config", type=Path, default=None,
                        help="Upstream generate_spec.yaml (default: BPP's generate_demonstrations_configs)")
    parser.add_argument("--grasp-reference", choices=("canonical", "native"), default="canonical")
    parser.add_argument("--prefix-source", choices=("auto", "native", "canonical"), default="auto",
                        help="actions_from replay: native base teleop (novel init) or canonical TRAIN demo")
    parser.add_argument("--resolution", type=int, default=128)
    parser.add_argument("--max-steps", type=int, default=3000, help="Per-episode rollout step budget")
    parser.add_argument("--attempt-factor", type=float, default=3.0, help="max attempts = factor * needed")
    parser.add_argument("--min-success-rate", type=float, default=0.15,
                        help="Abort a task when its success rate stays below this after 10 attempts (0 = never)")
    parser.add_argument("--global-seed", type=int, default=20261011)
    parser.add_argument("--seed-offset", type=int, default=0, help="Shift env seeds (re-generation rounds)")
    parser.add_argument("--allow-controller-mismatch", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Resolve scope and print the job; no simulation")


def _sha(path):
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return None


def provenance(args) -> dict:
    script_dir = args.bpp_root / "behavior_prompting/train_network/scripts/libero"
    files = {str(p): _sha(p) for p in sorted(PACKAGE_DIR.glob("*.py"))}
    for p in (script_dir / "generate_demonstrations.py", script_dir / "create_dataset.py",
              script_dir / "collect_demonstration.py", Path(job_generator_config(args)), args.plan):
        files[str(p)] = _sha(p)
    info = {"created_utc": utc(), "command": sys.argv, "python": sys.version.split()[0],
            "host": platform.node(), "files_sha256": files,
            "env": {k: os.environ.get(k) for k in ("LIBERO_CONFIG_PATH", "MUJOCO_GL", "PYOPENGL_PLATFORM")}}
    for repo in (args.bpp_root, PACKAGE_DIR):
        try:
            info.setdefault("git", {})[str(repo)] = subprocess.check_output(
                ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        except Exception:
            pass
    return info


def job_generator_config(args):
    return str(args.generator_config or args.bpp_root / "behavior_prompting/train_network/scripts/libero/"
               "generate_demonstrations_configs/generate_spec.yaml")


def base_job(args, mode) -> dict:
    return {"mode": mode, "out_dir": str(args.out_dir.resolve()), "bpp_root": str(args.bpp_root.resolve()),
            "generator_config": job_generator_config(args), "grasp_reference": args.grasp_reference,
            "prefix_source": args.prefix_source, "resolution": args.resolution, "max_steps": args.max_steps,
            "attempt_factor": args.attempt_factor, "min_success_rate": args.min_success_rate or None,
            "min_attempts_for_rate": 10, "global_seed": args.global_seed, "seed_offset": args.seed_offset,
            "require_controller_match": not args.allow_controller_mismatch}


def scopes_for(args, suites=None):
    bddl_root = args.bpp_root / "behavior_prompting/train_network/env/libero/bddl_files"
    scopes = resolve_task_scope(args.plan, args.canonical_root, bddl_root, suites or args.suites)
    if args.tasks:
        wanted = set(args.tasks)
        scopes = [s for s in scopes if s["task_uid"] in wanted or s["task"] in wanted]
        missing = wanted - {s["task_uid"] for s in scopes} - {s["task"] for s in scopes}
        if missing:
            raise SystemExit(f"Unknown task(s): {sorted(missing)}")
    for s in scopes:
        if not Path(s["bddl"]).is_file():
            raise SystemExit(f"Missing BDDL for {s['task_uid']}: {s['bddl']}")
    return scopes


def execute(args, job, scopes, *, run_name):
    if os.environ.get("LIBERO_CONFIG_PATH") is None:
        raise SystemExit("Set LIBERO_CONFIG_PATH (private LIBERO config) before generation")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    run_info = provenance(args)
    run_info["job"] = job
    run_info["task_uids"] = [s["task_uid"] for s in scopes]
    stamp = utc().replace(":", "").replace("-", "")[:15]
    write_json_atomic(args.out_dir / f"{run_name}.{stamp}.run.json", run_info)
    if args.dry_run:
        print(json.dumps({"dry_run": True, "tasks": len(scopes), "job": job}, indent=2))
        return []
    summaries = run_pool(scopes, job, {"run_name": run_name, "stamp": stamp,
                                       "files_sha256": run_info["files_sha256"]},
                         workers=max(1, min(args.workers, len(scopes))), gpus=args.gpus)
    write_json_atomic(args.out_dir / f"{run_name}.{stamp}.summaries.json", summaries)
    return summaries
