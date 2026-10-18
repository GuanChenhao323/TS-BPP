"""Task scope, per-task generation worker, multi-process pool and probe report.

Per task (one worker process owns one live env at a time):
  raw/<kind_dir>/<view>/<task>_demo.hdf5        successful demos only (RawTaskWriter)
  logs/<kind_dir>/<view>/<task>.attempts.jsonl  every attempt (params, outcome, timings,
                                                waypoint times/speeds, envelope flags)
  logs/<kind_dir>/<view>/<task>.summary.json    written last; status complete/partial/failed
Resumable: tasks with a complete summary are skipped; stale .partial files are removed.
"""

from __future__ import annotations

import contextlib
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import importlib
import json
import logging
import math
import os
from pathlib import Path
import sys
import time
import traceback
from typing import Dict, List, Optional, Sequence

import numpy as np

from .constants import (CAP_INDEX, CONTROL_HZ, KIND_B2, KIND_EC_P1, KIND_EC_P3, RAW_SCHEMA)
from .predicates import kind_ineligibility
from .schedules import (DetourConfig, choose_prefix_demo_indices, derive_seed, legacy_seed32, make_rng,
                        novel_env_seeds)

KIND_DIRS = {"ec": "ec", "b2": "b2_detour"}
SEED_BASE = {KIND_EC_P1: 10_000_000, KIND_EC_P3: 20_000_000, KIND_B2: 30_000_000}


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json_atomic(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp-{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=2, default=_json_default) + "\n")
    os.replace(tmp, path)


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


# ----------------------------------------------------------------------------
# scope (pure JSON)
# ----------------------------------------------------------------------------


def resolve_task_scope(plan_path, canonical_root, bddl_root, suites: Sequence[str],
                       require_manifest: bool = True) -> List[dict]:
    """Training tasks of the formal data plan with their BDDL and canonical manifest."""
    plan = json.loads(Path(plan_path).read_text())
    out = []
    for item in plan["files"]:
        if item["suite"] not in suites or item["split"] != "train":
            continue
        parts = Path(item["path"]).parts
        if len(parts) < 3 or not parts[-1].endswith("_demo.hdf5"):
            raise ValueError(f"Unexpected plan path {item['path']}")
        view, task = parts[-2], parts[-1][: -len("_demo.hdf5")]
        canonical = Path(canonical_root) / item["relative_path"]
        manifest_path = Path(str(canonical) + ".manifest.json")
        scope = {"suite": item["suite"], "view": view, "task": task, "task_uid": item["task_uid"],
                 "relative_path": item["relative_path"], "bddl": str(Path(bddl_root) / view / f"{task}.bddl"),
                 "natural_manifest": str(manifest_path)}
        if manifest_path.is_file():
            raw = manifest_path.read_bytes()
            record = json.loads(raw)
            if not (record.get("status") == "success" and record.get("verified") is True
                    and record.get("canonical_published") is True and record.get("task_uid") == item["task_uid"]):
                raise ValueError(f"Unverified natural manifest {manifest_path}")
            scope.update(natural_manifest_sha256=hashlib.sha256(raw).hexdigest(),
                         canonical_path=record["canonical_path"], language=record.get("language"),
                         train_demo_keys=[e["demo_key"] for e in record["episodes"] if e["role"] == "train"],
                         val_demo_keys=[e["demo_key"] for e in record["episodes"] if e["role"] == "val"])
        elif require_manifest:
            raise FileNotFoundError(manifest_path)
        out.append(scope)
    return out


def kind_counts(job: dict) -> Dict[str, int]:
    if job["mode"] == "ec":
        return {KIND_EC_P1: job["n_per_type"], KIND_EC_P3: job["n_per_type"]}
    return {KIND_B2: job["n_per_task"]}


def task_paths(out_dir, job, scope):
    kd = KIND_DIRS[job["mode"]]
    base = Path(out_dir)
    return {"raw": base / "raw" / kd / scope["view"] / f"{scope['task']}_demo.hdf5",
            "attempts": base / "logs" / kd / scope["view"] / f"{scope['task']}.attempts.jsonl",
            "summary": base / "logs" / kd / scope["view"] / f"{scope['task']}.summary.json"}


# ----------------------------------------------------------------------------
# probe report (pure)
# ----------------------------------------------------------------------------


def probe_report(summaries: Sequence[dict], *, min_success=0.80, max_seconds_per_demo=120.0) -> dict:
    attempts = sum(s.get("attempts", 0) for s in summaries)
    successes = sum(s.get("successes", 0) for s in summaries)
    worker_seconds = sum(s.get("worker_seconds", 0.0) for s in summaries)
    per_attempt = [a for s in summaries for a in s.get("attempt_seconds", [])]
    rate = successes / attempts if attempts else 0.0
    spd = worker_seconds / successes if successes else float("inf")
    reasons = {}
    for s in summaries:
        for k, v in s.get("failure_reasons", {}).items():
            reasons[k] = reasons.get(k, 0) + v
    seg = [r for s in summaries for r in s.get("segment_rows", [])]
    seg_summary = {}
    if seg:
        nominal = np.array([r["nominal_speed_mps"] for r in seg if r.get("steps")])
        achieved = np.array([r["achieved_speed_max"] for r in seg if r.get("steps")])
        if len(nominal):
            seg_summary = {"segments": len(seg), "nominal_speed_range": [float(nominal.min()), float(nominal.max())],
                           "achieved_over_nominal_median": float(np.median(achieved / nominal)),
                           "achieved_speed_max": float(achieved.max()),
                           "segments_with_axis_saturation": int(sum(r.get("axis_saturated_steps", 0) > 0 for r in seg)),
                           "segments_with_envelope_violation": int(sum(r.get("envelope_infeasible_steps", 0) > 0 for r in seg)),
                           "z_clipped_waypoints": int(sum(bool(r.get("z_clipped")) for r in seg)),
                           "unreached_waypoints": int(sum(r.get("reached") is False for r in seg))}
    bytes_per_demo = [s["raw_bytes"] / s["successes"] for s in summaries if s.get("successes") and s.get("raw_bytes")]
    return {"tasks": len(summaries), "attempts": attempts, "successes": successes, "success_rate": rate,
            "worker_seconds": worker_seconds, "seconds_per_success_per_worker": spd,
            "median_seconds_per_attempt": float(np.median(per_attempt)) if per_attempt else None,
            "p90_seconds_per_attempt": float(np.percentile(per_attempt, 90)) if per_attempt else None,
            "raw_bytes_per_demo_mean": float(np.mean(bytes_per_demo)) if bytes_per_demo else None,
            "per_task": [{k: s.get(k) for k in ("task_uid", "attempts", "successes", "status", "worker_seconds")}
                         for s in summaries],
            "failure_reasons": dict(sorted(reasons.items(), key=lambda kv: -kv[1])),
            "segment_summary": seg_summary,
            "criteria": {"min_success_rate": min_success, "max_seconds_per_demo": max_seconds_per_demo},
            "go": bool(rate >= min_success and spd <= max_seconds_per_demo)}


def reason_key(reason: str) -> str:
    return reason.split(":")[0] if reason else "unknown"


# ----------------------------------------------------------------------------
# server: native import, canonical references
# ----------------------------------------------------------------------------


@contextlib.contextmanager
def _avoid_shared_robosuite_log():
    original = logging.FileHandler.__init__

    def initialize(handler, filename, *args, **kwargs):
        return original(handler, os.devnull if str(filename) == "/tmp/robosuite.log" else filename, *args, **kwargs)

    logging.FileHandler.__init__ = initialize
    try:
        yield
    finally:
        logging.FileHandler.__init__ = original


def import_native(bpp_root):
    """Import upstream generate_demonstrations without touching shared robosuite logs."""
    config = os.environ.get("LIBERO_CONFIG_PATH")
    if not config or not (Path(config) / "config.yaml").is_file():
        raise RuntimeError("Set LIBERO_CONFIG_PATH to an existing private LIBERO config directory")
    bpp_root = Path(bpp_root)
    script_dir = bpp_root / "behavior_prompting/train_network/scripts/libero"
    for p in (str(script_dir), str(bpp_root / "deps/LIBERO"), str(bpp_root)):
        if p not in sys.path:
            sys.path.insert(0, p)
    package = importlib.import_module("behavior_prompting.train_network")
    original = package.fix_robosuite_log_permission_issue
    package.fix_robosuite_log_permission_issue = lambda: None
    try:
        with _avoid_shared_robosuite_log():
            return importlib.import_module("generate_demonstrations")
    finally:
        package.fix_robosuite_log_permission_issue = original


def load_canonical_task(scope, max_refs=None):
    """TRAIN demos (states, ee xy) for grasp references / reach box; seeds of train+val."""
    import h5py
    refs, ee_xy, seeds, init_states = [], [], [], []
    with h5py.File(scope["canonical_path"], "r") as f:
        for key in scope["train_demo_keys"] + scope["val_demo_keys"]:
            demo = f["data"][key]
            if "seed" in demo.attrs:
                seeds.append(int(demo.attrs["seed"]))
            init_states.append(np.asarray(demo["states"][0], dtype=float))
        for key in scope["train_demo_keys"][: max_refs or None]:
            demo = f["data"][key]
            refs.append({"demo_key": key, "states": np.asarray(demo["states"][()], dtype=float)})
            ee_xy.append(np.asarray(demo["obs/ee_pos"][()], dtype=float)[:, :2])
    ee = np.concatenate(ee_xy) if ee_xy else np.zeros((0, 2))
    reach = None
    if len(ee):
        reach = ((float(ee[:, 0].min()) + 0.03, float(ee[:, 0].max()) - 0.03),
                 (float(ee[:, 1].min()) + 0.03, float(ee[:, 1].max()) - 0.03))
    return {"refs": refs, "reach_box_xy": reach, "seeds": seeds, "init_states": init_states}


def plan_prefix(generator, scope, job, canonical, n_needed, rng):
    """Replay sources for actions_from tasks: native base teleop demos with indices
    unused by this task's canonical train/val demos (novel initial states), else
    canonical TRAIN demos (initial state reused, flagged not novel)."""
    if generator.actions_from is None:
        return [None] * n_needed
    source = job.get("prefix_source", "auto")
    base_path = getattr(generator, "actions_from_hdf5_path", None)
    if source in ("auto", "native") and base_path and Path(base_path).is_file():
        import h5py
        with h5py.File(base_path, "r") as f:
            keys = sorted((k for k in f["data"] if k.startswith("demo_")), key=lambda k: int(k[5:]))
        chosen = choose_prefix_demo_indices(len(keys), canonical["seeds"], n_needed, rng)
        return [{"source": "native_base_teleop", "path": str(base_path), "demo_key": keys[i], "base_index": i,
                 "novel": novel} for i, novel in chosen]
    if source == "native":
        raise FileNotFoundError(f"Native prefix source missing: {base_path}")
    keys = scope["train_demo_keys"]
    order = rng.permutation(len(keys))
    return [{"source": "canonical_train", "path": scope["canonical_path"], "demo_key": keys[order[i % len(keys)]],
             "novel": False} for i in range(n_needed)]


# ----------------------------------------------------------------------------
# server: one task
# ----------------------------------------------------------------------------


def _data_attrs(generator, scope, job, run_info):
    from robosuite import macros
    env_kwargs = json.loads(generator.env_info)
    env_kwargs.update(bddl_file_name=generator.bddl_file_path, has_renderer=False, has_offscreen_renderer=True,
                      ignore_done=True, use_camera_obs=True, camera_depths=False,
                      camera_names=["robot0_eye_in_hand", "agentview"], reward_shaping=True, control_freq=20,
                      camera_heights=job["resolution"], camera_widths=job["resolution"], camera_segmentations=None)
    problem = generator.problem_info
    env_name = type(generator.raw_env).__name__
    env_args = {"type": 1, "env_name": env_name, "problem_name": problem["problem_name"],
                "bddl_file": generator.bddl_file_path, "env_kwargs": env_kwargs}
    return {"env_name": env_name, "problem_info": json.dumps(problem),
            "macros_image_convention": macros.IMAGE_CONVENTION, "bddl_file_name": generator.bddl_file_path,
            "bddl_file_content": Path(generator.bddl_file_path).read_text(), "env_args": json.dumps(env_args),
            "ksp_schema": RAW_SCHEMA, "ksp_mode": job["mode"], "ksp_task_uid": scope["task_uid"],
            "ksp_natural_manifest": scope["natural_manifest"],
            "ksp_natural_manifest_sha256": scope.get("natural_manifest_sha256", ""),
            "ksp_run": json.dumps(run_info, default=_json_default)}


def run_task(scope, job, run_info):
    from .planner import EpisodeSpec, build_generator_class, generation_envelope_flags, segment_statistics
    from .raw_io import RawTaskWriter, demo_key_for

    paths = task_paths(job["out_dir"], job, scope)
    if paths["summary"].is_file():
        prior = json.loads(paths["summary"].read_text())
        if prior.get("status") in ("complete", "ineligible"):
            return prior
    if paths["raw"].exists():
        raise FileExistsError(f"Raw file exists without a complete summary (inspect manually): {paths['raw']}")
    paths["attempts"].parent.mkdir(parents=True, exist_ok=True)
    if paths["attempts"].exists():
        paths["attempts"].rename(paths["attempts"].with_name(paths["attempts"].name + f".stale-{int(time.time())}"))
    t_task = time.time()
    summary = {"task_uid": scope["task_uid"], "suite": scope["suite"], "view": scope["view"], "task": scope["task"],
               "relative_path": scope["relative_path"], "natural_manifest": scope["natural_manifest"],
               "natural_manifest_sha256": scope.get("natural_manifest_sha256"), "language": scope.get("language"),
               "mode": job["mode"], "started_utc": utc(), "status": "running", "attempts": 0, "successes": 0,
               "failure_reasons": {}, "attempt_seconds": [], "segment_rows": [], "demos": []}
    generator, writer = None, None
    try:
        native = import_native(job["bpp_root"])
        canonical = load_canonical_task(scope, job.get("max_grasp_refs"))
        Generator = build_generator_class(native)
        run_dir = Path(job["out_dir"]) / "tmp_native" / scope["view"] / scope["task"]
        run_dir.mkdir(parents=True, exist_ok=True)
        t_init = time.time()
        generator = Generator(scope["bddl"], run_dir=str(run_dir), config_path=job["generator_config"],
                              bddl_path=str(Path(scope["bddl"]).parent.parent), resolution=job["resolution"],
                              grasp_reference=job["grasp_reference"], canonical_refs=canonical["refs"],
                              detour_cfg=DetourConfig(**job.get("detour", {})), max_steps=job["max_steps"],
                              reach_box_xy=canonical["reach_box_xy"])
        summary["init_seconds"] = time.time() - t_init
        summary["controller"] = generator.controller_info
        summary["missing_grasp_refs"] = generator.ksp_missing_grasp_refs
        summary["n_prefix"] = generator.n_prefix
        if job.get("require_controller_match", True) and not generator.controller_info["matches_ksp_constants"]:
            raise RuntimeError(f"Controller limits differ from KSP constants: {generator.controller_info}")
        writer = RawTaskWriter(paths["raw"], _data_attrs(generator, scope, job, run_info))
        for kind, needed in kind_counts(job).items():
            why = kind_ineligibility(generator.execution_steps, generator.n_prefix, kind,
                                     generator.ksp_missing_grasp_refs)
            if why is not None:
                summary.setdefault("per_kind", {})[kind] = {"needed": needed, "got": 0, "ineligible": why}
                continue
            max_attempts = int(math.ceil(needed * job["attempt_factor"]))
            seeds = novel_env_seeds(canonical["seeds"], max_attempts, base=SEED_BASE[kind] + job["seed_offset"])
            prefix_rng = make_rng(job["global_seed"], scope["task_uid"], kind, "prefix")
            prefixes = plan_prefix(generator, scope, job, canonical, max_attempts, prefix_rng)
            got = 0
            for attempt in range(max_attempts):
                if got >= needed:
                    break
                spec = EpisodeSpec(kind=kind, attempt=attempt, seed=seeds[attempt],
                                   demo_idx=int(derive_seed(job["global_seed"], scope["task_uid"], kind, attempt, "idx") % 10_000),
                                   legacy_seed=legacy_seed32(job["global_seed"], scope["task_uid"], kind, attempt),
                                   rng_seed=derive_seed(job["global_seed"], scope["task_uid"], kind, attempt, "rng"),
                                   prefix=prefixes[attempt])
                t0 = time.time()
                result = generator.run_episode(spec, p3_overrides=job.get("p3_overrides"))
                seconds = time.time() - t0
                summary["attempts"] += 1
                summary["attempt_seconds"].append(seconds)
                row = dict(result.log, task_uid=scope["task_uid"], success=result.success, reason=result.reason,
                           seconds=seconds)
                if result.success:
                    arrays = result.arrays
                    flags, labels = generation_envelope_flags(arrays, result.log.get("table_top_z_est"))
                    row["envelope_generation_flags"] = flags
                    seg_rows = segment_statistics(arrays, result.log.get("detours"), labels)
                    row["segments"] = seg_rows
                    summary["segment_rows"].extend(seg_rows)
                    novelty = [float(np.linalg.norm(arrays["states"][0] - s)) for s in canonical["init_states"]
                               if len(s) == arrays["states"].shape[1]]
                    row["min_init_state_distance_to_canonical"] = min(novelty) if novelty else None
                    key = demo_key_for(kind, got)
                    attrs = dict(result.attrs, seed=int(spec.seed), ksp_demo_key=key,
                                 ksp_initial_state_novel=bool(spec.prefix is None or spec.prefix.get("novel")),
                                 ksp_envelope_generation_flags=json.dumps(flags))
                    writer.add_demo(key, arrays, attrs)
                    row["demo_key"] = key
                    row["length"] = int(len(arrays["actions"]))
                    summary["demos"].append({"demo_key": key, "kind": kind, "length": row["length"],
                                             "attempt": attempt})
                    got += 1
                    summary["successes"] += 1
                else:
                    k = reason_key(result.reason)
                    summary["failure_reasons"][k] = summary["failure_reasons"].get(k, 0) + 1
                with paths["attempts"].open("a") as stream:
                    stream.write(json.dumps(row, default=_json_default) + "\n")
                if (job.get("min_success_rate") and summary["attempts"] >= job.get("min_attempts_for_rate", 10)
                        and summary["successes"] / summary["attempts"] < job["min_success_rate"]):
                    break
            summary.setdefault("per_kind", {})[kind] = {"needed": needed, "got": got}
        eligible = {k: v for k, v in summary["per_kind"].items() if "ineligible" not in v}
        complete = all(v["got"] >= v["needed"] for v in eligible.values())
        published = writer.close(publish=summary["successes"] > 0)
        writer = None
        summary["raw_path"] = str(published) if published else None
        if published:
            summary["raw_bytes"] = published.stat().st_size
            summary["raw_sha256"] = sha256_file(published)
        if not eligible:
            summary["status"] = "ineligible"
        else:
            summary["status"] = "complete" if complete else "partial"
    except Exception as exc:
        summary["status"] = "failed"
        summary["error"] = f"{type(exc).__name__}: {exc}"
        summary["traceback"] = traceback.format_exc()
        if writer is not None:
            writer.close(publish=False)
    finally:
        if generator is not None:
            try:
                from .planner import close_render_environment
                close_render_environment(generator.raw_env)
            except Exception:
                pass
        summary["worker_seconds"] = time.time() - t_task
        summary["finished_utc"] = utc()
        write_json_atomic(paths["summary"], summary)
    return summary


# ----------------------------------------------------------------------------
# server: process pool (one EGL device per worker)
# ----------------------------------------------------------------------------


def _worker_main(worker_index, gpu, tasks, results, job, run_info):
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    if gpu is not None:
        os.environ["MUJOCO_EGL_DEVICE_ID"] = str(gpu)
    while True:
        scope = tasks.get()
        if scope is None:
            break
        try:
            summary = run_task(scope, job, run_info)
        except Exception as exc:
            summary = {"task_uid": scope["task_uid"], "status": "failed",
                       "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
        summary["worker_index"], summary["egl_device"] = worker_index, gpu
        results.put(summary)


def run_pool(scopes, job, run_info, *, workers: int, gpus: Sequence[int]):
    import multiprocessing as mp
    ctx = mp.get_context("spawn")
    tasks, results = ctx.Queue(), ctx.Queue()
    for scope in scopes:
        tasks.put(scope)
    for _ in range(workers):
        tasks.put(None)
    procs = []
    for w in range(workers):
        gpu = gpus[w % len(gpus)] if gpus else None
        p = ctx.Process(target=_worker_main, args=(w, gpu, tasks, results, job, run_info), daemon=False)
        p.start()
        procs.append(p)
    summaries = []
    for _ in range(len(scopes)):
        s = results.get()
        summaries.append(s)
        print(json.dumps({k: s.get(k) for k in ("task_uid", "status", "attempts", "successes", "worker_seconds",
                                                 "worker_index", "error")}, default=_json_default), flush=True)
    for p in procs:
        p.join()
    return summaries
