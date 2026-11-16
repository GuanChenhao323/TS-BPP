"""Evaluate the validation-selected EMA of a completed 13/7-epoch R1 BPP run.

Uses the native LIBERO runner and complete approved TEST prompt pools. A
separate reviewed eval-only time contract is mandatory. Test outcomes never
select a checkpoint. --check-only performs CPU strict loading, not rollouts.
"""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_root), str(_root / "implementation")]

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
import random
import re
import time

from tools.checks.check_native_policy import idle_gpu
from tools.evaluation.evaluate_author_bpp import read_test_records, sha256
from tools.ops.inspect_formal_training import inspect_one, state_identity


def utc():
    return datetime.now(timezone.utc).isoformat()


def choose_validation_checkpoint(run, cfg, progress, expected_epochs):
    """Only the saved validation manager chooses the epoch; filenames do not."""
    topk = cfg["checkpoint"]["topk"]
    if (topk["monitor_key"] != "val_loss" or topk["mode"] != "min" or topk["k"] != 1
            or cfg["training"]["use_ema"] is not True
            or cfg["training"]["num_epochs"] != expected_epochs
            or cfg["training"]["max_train_steps"] is not None
            or progress["counters"]["epoch"] != expected_epochs):
        raise ValueError("Require completed full-epoch validation-min selection with EMA")
    managers = progress["topk"]
    if len(managers) != 2 or not isinstance(managers[0], dict) or len(managers[0]) != 1:
        raise ValueError("Require the original one-entry validation checkpoint manager")
    name, score = next(iter(managers[0].items()))
    checkpoint = Path(name)
    if (checkpoint.is_symlink() or not checkpoint.is_file()
            or checkpoint.resolve().parent != (Path(run) / "checkpoints").resolve()
            or not isinstance(score, (int, float)) or isinstance(score, bool) or not math.isfinite(score)):
        raise ValueError("Validation checkpoint is missing, nonfinite or outside this run")
    match = re.fullmatch(r"epoch=(\d{4})-val_loss=[0-9.]+\.ckpt", checkpoint.name)
    if not match or not 0 <= int(match.group(1)) < expected_epochs:
        raise ValueError("Validation checkpoint epoch is outside the completed run")
    return checkpoint, float(score), int(match.group(1))


def bound_evaluation_plan(run, cfg, suite):
    """Recover the approved parent plan from the hash-bound training selection."""
    selection = json.loads((Path(run) / "selection.json").read_text())
    protocol = cfg["training_state"]["protocol"]
    digest = hashlib.sha256(json.dumps(selection, sort_keys=True).encode()).hexdigest()
    if digest != protocol["selection_sha256"]:
        raise ValueError("Frozen training selection changed")
    manifest_path = Path(selection["causal_sidecar_manifest"])
    if (sha256(manifest_path) != selection["causal_sidecar_sha256"]
            or selection["causal_sidecar_sha256"] != protocol["causal_sidecar_sha256"]):
        raise ValueError("Frozen training time contract changed")
    bundle = json.loads(manifest_path.read_text())
    name = Path(bundle["source_snapshot_file"])
    if name.is_absolute() or len(name.parts) != 1:
        raise ValueError("Training snapshot must stay inside its bundle")
    snapshot_path = manifest_path.parent / name
    if sha256(snapshot_path) != bundle["source_snapshot_sha256"]:
        raise ValueError("Training source snapshot changed")
    snapshot = json.loads(snapshot_path.read_text())
    training_plan = Path(snapshot["plan_path"])
    if (sha256(training_plan) != selection["plan_sha256"]
            or snapshot["plan_sha256"] != selection["plan_sha256"]):
        raise ValueError("Training plan identity differs from the frozen selection")
    scoped = json.loads(training_plan.read_text())
    if scoped.get("schema") == "tsbpp-derived-training-scope-1":
        parent_path = Path(scoped["parent_plan"])
        parent_sha = scoped["parent_plan_sha256"]
        if sha256(parent_path) != parent_sha:
            raise ValueError("Derived training scope's approved parent changed")
        parent = json.loads(parent_path.read_text())
        expected = [item for item in parent["files"] if item["suite"] == suite and item["split"] == "train"]
        if (scoped.get("not_a_download_plan") is not True or scoped.get("suite") != suite
                or scoped.get("split") != "train" or scoped["files"] != expected
                or scoped.get("task_count") != len(expected)):
            raise ValueError("Derived scope is not the exact approved suite TRAIN set")
    else:
        parent, parent_sha = scoped, selection["plan_sha256"]
    expected_train = {item["task_uid"] for item in parent["files"]
                      if item["suite"] == suite and item["split"] == "train"}
    if selection["suite"] != suite or set(selection["task_uids"]) != expected_train:
        raise ValueError("Run did not use the exact approved suite TRAIN task set")
    return parent_sha


def suite_test_inputs(plan_path, plan_sha256, canonical_root, suite, snapshot, *, approved_plan_sha256):
    if plan_sha256 != approved_plan_sha256 or sha256(plan_path) != approved_plan_sha256:
        raise ValueError("Approved complete evaluation plan changed")
    plan = json.loads(Path(plan_path).read_text())
    planned = [item for item in plan["files"] if item["suite"] == suite and item["split"] == "test"]
    expected = {item["task_uid"] for item in planned}
    if len(planned) != 10 or len(expected) != 10:
        raise ValueError("Evaluation needs all ten unique approved suite TEST tasks")
    all_items = snapshot["files"]
    if len({item["task_uid"] for item in all_items}) != len(all_items):
        raise ValueError("Duplicate task in eval time snapshot")
    available = {item["task_uid"]: item for item in all_items}
    manifests = []
    for item in planned:
        frozen = available.get(item["task_uid"])
        path = Path(canonical_root).resolve() / item["relative_path"]
        if (frozen is None or frozen.get("split") != "test"
                or Path(frozen["path"]).resolve() != path.resolve()
                or Path(frozen["manifest_path"]).resolve() != path.with_name(path.name + ".manifest.json").resolve()
                or sha256(frozen["manifest_path"]) != frozen["manifest_sha256"]):
            raise ValueError("Eval contract misses or changes an approved TEST task")
        record = json.loads(Path(frozen["manifest_path"]).read_text())
        if (record["source_sha256"] != item["source_sha256"]
                or record["source"]["revision"] != item["revision"]):
            raise ValueError("TEST publication no longer matches the approved official source")
        manifests.append(Path(frozen["manifest_path"]))
    return manifests, expected


def state_hash(state):
    value = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        tensor = tensor.detach().cpu().contiguous()
        value.update(name.encode())
        value.update(str((tensor.shape, tensor.dtype)).encode())
        value.update(tensor.numpy().tobytes())
    return value.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "plan", "canonical-root", "eval-time-bundle", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("plan-sha256", "eval-time-bundle-sha256"):
        parser.add_argument("--" + name, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-only", action="store_true")
    mode.add_argument("--gpu", type=int)
    args = parser.parse_args()
    if args.gpu is not None and args.gpu < 0:
        parser.error("GPU must identify one physical device")
    args.out.mkdir(parents=True, exist_ok=False)
    result = dict(status="starting", command=sys.argv, started_utc=utc(), tasks=[],
        purpose="strict_cpu_preparation" if args.check_only else "formal_r1_evaluation",
        checkpoint_selection="Saved minimum raw-model validation loss epoch; that epoch's EMA weights",
        time_protocol="r1_post_action", fitting=False, terminal_added_to_native_prompt=False,
        success_rate_measured=False, gpu_used=False)
    def save():
        (args.out / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    save()
    runner = None
    try:
        prep = json.loads((args.run / "preparation.json").read_text())
        completed = inspect_one(args.run, prep, {})
        result["completed_training"] = completed
        if completed["completion_validated"] is not True:
            raise ValueError("All formal epochs, process exit and final hashes must be verified first")
        import yaml
        prepared_cfg = yaml.safe_load((args.run / "resolved_config.yaml").read_text())
        approved_plan_sha256 = bound_evaluation_plan(args.run, prepared_cfg, prep["suite"])
        bpp_root = Path(prep["bpp_root"])
        os.environ.update(CUDA_VISIBLE_DEVICES="" if args.check_only else str(args.gpu),
            HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", WANDB_MODE="offline", MUJOCO_GL="egl")
        if not args.check_only:
            os.environ.update(MUJOCO_EGL_DEVICE_ID=str(args.gpu), PYOPENGL_PLATFORM="egl")
            result["gpu_before_import"] = idle_gpu(args.gpu)
        else:
            result["gpu_before_import"] = None
        import dill
        import hydra
        import numpy as np
        from omegaconf import OmegaConf
        import torch
        from tsbpp.causal_eval_replay import EvalCausalReplayContract
        from tsbpp.hdf5_replay import episode_refs_from_manifests
        torch.set_num_threads(4)
        random.seed(0); np.random.seed(0); torch.manual_seed(0)
        OmegaConf.register_new_resolver("eval", eval, replace=True)
        contract = EvalCausalReplayContract(args.eval_time_bundle,
                                          expected_sha256=args.eval_time_bundle_sha256)
        bundle = json.loads(args.eval_time_bundle.read_text())
        snapshot_path = args.eval_time_bundle.parent / bundle["source_snapshot_file"]
        if sha256(snapshot_path) != bundle["source_snapshot_sha256"]:
            raise ValueError("Eval source snapshot changed")
        manifests, expected_tasks = suite_test_inputs(args.plan, args.plan_sha256,
            args.canonical_root, prep["suite"], json.loads(snapshot_path.read_text()),
            approved_plan_sha256=approved_plan_sha256)
        records, receipts, dataset_root = read_test_records(manifests)
        if {r["task_uid"] for r in records} != expected_tasks:
            raise ValueError("Do not omit an approved TEST task")
        # Native discovery enumerates split directories directly under datasets.
        # Use the verified suite's demonstration_data root, before LIBERO imports.
        # This private config never rewrites shared/global LIBERO settings.
        config_dir = args.out / "libero_config"
        config_dir.mkdir()
        lib = bpp_root / "deps/LIBERO/libero/libero"
        native = bpp_root / "behavior_prompting/train_network/env/libero"
        (config_dir / "config.yaml").write_text(yaml.safe_dump(dict(benchmark_root=str(lib),
            assets=str(lib / "assets"), bddl_files=str(native / "bddl_files"),
            init_states=str(native / "init_files"), datasets=str(dataset_root))))
        os.environ["LIBERO_CONFIG_PATH"] = str(config_dir)
        if args.check_only:
            for episode in episode_refs_from_manifests(records):
                contract.validate_episode(episode)
        # In rollout mode each runner validates its full task through the same
        # pinned contract, avoiding a third full canonical hash in this driver.
        result.update(inputs=receipts, plan_sha256=args.plan_sha256,
            eval_time_bundle=str(args.eval_time_bundle), eval_time_bundle_sha256=args.eval_time_bundle_sha256,
            planned_tasks=len(expected_tasks), planned_trials=50 * len(expected_tasks))
        progress = torch.load(Path(completed["final_state"]) / "custom_checkpoint_0.pkl",
                              map_location="cpu", weights_only=False)
        checkpoint, score, epoch = choose_validation_checkpoint(args.run, prepared_cfg, progress,
                                                               completed["expected_epochs"])
        checkpoint_hash = sha256(checkpoint)
        payload = torch.load(checkpoint, map_location="cpu", pickle_module=dill)
        cfg = payload["cfg"]
        if state_identity(OmegaConf.to_container(cfg, resolve=True), completed["world_size"]) != state_identity(
                prepared_cfg, completed["world_size"]):
            raise ValueError("Selected checkpoint config differs from the frozen formal run")
        if dill.loads(payload["pickles"]["epoch"]) != epoch:
            raise ValueError("Selected checkpoint's stored epoch differs from manager path")
        policy = hydra.utils.instantiate(cfg.model)
        loaded = policy.load_state_dict(payload["state_dicts"]["model"], strict=True)
        del payload
        gc.collect()
        policy.eval()
        normalizer_before = state_hash(policy.normalizer.state_dict())
        result.update(checkpoint=str(checkpoint), checkpoint_sha256=checkpoint_hash,
            selected_epoch_zero_based=epoch, selection_validation_loss=score,
            strict_loading=dict(missing=loaded.missing_keys, unexpected=loaded.unexpected_keys),
            normalizer_sha256=normalizer_before, python=sys.version, torch=torch.__version__,
            bpp_root=str(bpp_root), dataset_root=str(dataset_root), seed=0,
            runner_settings=dict(n_test=50, n_envs=10, n_train=0, n_test_vis=1,
                max_steps=int(cfg.task.env_runner.max_steps),
                exec_action_horizon=int(cfg.task.env_runner.exec_action_horizon),
                native_environment_seed=7, native_prompt_sampler_seed=0))
        OmegaConf.save(cfg, args.out / "checkpoint_config.yaml", resolve=True)
        if args.check_only:
            if torch.cuda.is_initialized():
                raise ValueError("CPU preparation unexpectedly initialized CUDA")
            result["status"] = "prepared_not_evaluated"
            return
        from tsbpp.canonical_libero_runner import CanonicalLiberoRunner
        from behavior_prompting.train_network.utils.libero_util import discover_and_register_benchmarks
        result["gpu_before_inference"] = idle_gpu(args.gpu, allow_self=True)
        policy.to("cuda:0")
        result["gpu_used"] = True
        discover_and_register_benchmarks()
        torch.cuda.reset_peak_memory_stats()
        forbidden_cache = args.out / "forbidden_replay_cache"
        for record in records:
            started = time.monotonic()
            canonical = record["canonical_path"]
            task_out = args.out / Path(canonical).stem
            task_out.mkdir()
            runner = CanonicalLiberoRunner(manifest_paths=[record], task_uids=[record["task_uid"]],
                train_episode_uids=None, dataset_path=canonical, output_dir=str(task_out),
                shape_meta=cfg.shape_meta, is_seen=False, time_protocol="r1_post_action",
                eval_causal_sidecar_manifest=args.eval_time_bundle,
                eval_causal_sidecar_sha256=args.eval_time_bundle_sha256,
                cache_dir=str(forbidden_cache), n_train=0, n_train_vis=0, n_test=50, n_test_vis=1,
                n_envs=10, max_steps=int(cfg.task.env_runner.max_steps),
                exec_action_horizon=int(cfg.task.env_runner.exec_action_horizon),
                vis_attention_map=False, vis_prompt=False, vis_actions_rollout=False,
                vis_proprio_rollout=False, vis_trajectory_video=False, render_gpu_device_id=args.gpu)
            with torch.inference_mode():
                log = runner.run(policy, enable_expensive_vis=False)
            numeric = {key: float(value) for key, value in log.items() if np.isscalar(value)}
            scores = {key: value for key, value in numeric.items() if key.startswith("score/")}
            if len(scores) != 50 or any(value not in (0, 1) for value in scores.values()):
                raise ValueError("Need all 50 native binary initial-state scores")
            result["tasks"].append(dict(task_uid=record["task_uid"], metrics=numeric,
                successes=int(sum(scores.values())), trials=50, elapsed_seconds=time.monotonic() - started,
                media=[str(p) for p in task_out.rglob("*.mp4")]))
            runner.close(); runner.replay_buffer.close(); runner = None
            if forbidden_cache.exists():
                raise RuntimeError("Unexpected replay cache")
            result["status"] = "evaluating"
            save()
        if state_hash(policy.normalizer.state_dict()) != normalizer_before:
            raise ValueError("Evaluation changed the checkpoint normalizer")
        if {row["task_uid"] for row in result["tasks"]} != expected_tasks:
            raise ValueError("Incomplete TEST task result set")
        successes = sum(row["successes"] for row in result["tasks"])
        trials = sum(row["trials"] for row in result["tasks"])
        result.update(status="completed_evaluation", success_rate_measured=True,
            successes=successes, trials=trials, success_fraction=successes / trials,
            normalizer_unchanged=True, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved())
    except Exception as exc:
        result.update(status="failed", error=type(exc).__name__ + ": " + str(exc))
        raise
    finally:
        if runner is not None:
            runner.close(); runner.replay_buffer.close()
        result["finished_utc"] = utc()
        save()
        print(json.dumps({key: result.get(key) for key in ("status", "successes", "trials", "error")}), flush=True)


if __name__ == "__main__":
    main()
