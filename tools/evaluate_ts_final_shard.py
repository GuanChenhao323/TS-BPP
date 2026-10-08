#!/usr/bin/env python3
"""Run disjoint final-EMA task shards using one immutable VAL calibration.

Only evaluation scheduling changes. The frozen production _task implementation
owns prompts, initial states, controls, budgets, and trial denominators.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def assigned_jobs(paths, shard, shards):
    if shards < 1 or not 0 <= shard < shards:
        raise ValueError("Invalid task shard")
    # The first seen task is preserved from the original serial evaluator.
    # Scheduling unseen tasks first changes no task or trial selection.
    jobs = [("unseen", path) for path in paths["unseen"]]
    jobs.extend(("seen", path) for path in paths["seen"][1:])
    return jobs[shard::shards]


def task_seed(group, path, base_seed):
    key = f"{base_seed}:{group}:{Path(path).parent.name}/{Path(path).name}"
    return int.from_bytes(hashlib.sha256(key.encode("utf8")).digest()[:4], "big")


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="ascii")
    temporary.replace(path)


def verify_retained_task(directory, expected_task_uid, expected_trials):
    """Never exclude the serial task unless its entire original plan exists."""
    directory = Path(directory)
    if directory.name != hashlib.sha256(expected_task_uid.encode("utf8")).hexdigest()[:16]:
        raise ValueError("Retained task directory does not bind the expected first task")
    plan = json.loads((directory / "plan.json").read_text())
    summary = json.loads((directory / "summary.json").read_text())
    planned = [row["uid"] for row in plan["trials"]]
    recorded = [row["uid"] for row in summary["trials"]]
    if (len(planned) != expected_trials or planned != recorded or len(set(planned)) != expected_trials
            or summary["planned_trials"] != expected_trials or summary["recorded_trials"] != expected_trials):
        raise ValueError("Retained task is incomplete or differs from its native trial plan")
    hashes = {}
    for expected in summary["trials"]:
        result_path = directory / expected["uid"] / "result.json"
        if json.loads(result_path.read_text()) != expected:
            raise ValueError("Retained trial result differs from its completed summary")
        if expected["prompt_encoding_sha256"] != next(
                row["prompt"]["encoding_sha256"] for row in plan["trials"] if row["uid"] == expected["uid"]):
            raise ValueError("Retained trial prompt differs from its original plan")
        hashes[expected["uid"]] = sha256(result_path)
    return dict(directory=str(directory), plan_sha256=sha256(directory / "plan.json"),
        summary_sha256=sha256(directory / "summary.json"), result_sha256=hashes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--calibration-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--retained-first-task", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--shards", type=int, required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    prep = json.loads((run / "preparation.json").read_text())
    config = run / "resolved_config.yaml"
    checkpoint = run / "checkpoints/latest.ckpt"
    if prep["checkpoint_policy"] != "fixed_final_epoch_ema":
        raise ValueError("Require the fixed final EMA contract")
    if sha256(config) != prep["config_sha256"] or sha256(checkpoint) != args.checkpoint_sha256:
        raise ValueError("Frozen config/checkpoint hash mismatch")
    if sha256(args.calibration) != args.calibration_sha256:
        raise ValueError("Frozen calibration hash mismatch")
    calibration = json.loads(args.calibration.read_text())
    if calibration["status"] != "deployable" or calibration["source_role"] != "val":
        raise ValueError("Require the already fitted deployable VAL calibration")
    if calibration["test_or_success_used"] is not False:
        raise ValueError("TEST or success must not select thresholds")
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu), MUJOCO_GL="egl",
        HF_HOME="/data/guanchenhao/hf_cache", HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
        LIBERO_CONFIG_PATH=str(run / "libero_config"))

    import dill
    import hydra
    import numpy as np
    import torch
    from omegaconf import OmegaConf
    import tsbpp.libero_epoch_evaluation as production
    from tsbpp.libero_epoch_evaluation import LiberoEpochEvaluation, policy_state_sha256

    if not Path(production.__file__).resolve().is_relative_to(Path(prep["source_root"]).resolve()):
        raise ValueError("Production evaluator was not imported from the frozen run source")

    torch.set_num_threads(4)
    cfg = OmegaConf.load(config)
    payload = torch.load(checkpoint.open("rb"), pickle_module=dill, map_location="cpu")
    if OmegaConf.to_container(payload["cfg"], resolve=True) != OmegaConf.to_container(cfg, resolve=True):
        raise ValueError("Checkpoint and frozen run configs differ")
    epoch = dill.loads(payload["pickles"]["epoch"])
    if epoch != int(cfg.training.num_epochs) - 1 or calibration["epoch"] != epoch:
        raise ValueError("Require the final epoch and matching calibration")
    policy = hydra.utils.instantiate(cfg.model)
    policy.load_state_dict(payload["state_dicts"]["model"], strict=True)
    del payload
    policy.cuda().eval()
    before = policy_state_sha256(policy)
    if before != calibration["evaluated_weights_sha256"]:
        raise ValueError("Calibration belongs to different model tensors")
    policy.runtime_config = replace(policy.runtime_config, **calibration["settings"])
    if vars(policy.runtime_config) != calibration["runtime_settings"]:
        raise ValueError("Runtime settings differ from the frozen calibration")
    dataset = hydra.utils.instantiate(cfg.task.dataset)
    protocol = cfg.training_state.protocol
    evaluation = LiberoEpochEvaluation(cfg=cfg, output_dir=args.output, dataset=dataset,
        accelerator=None, eval_causal_sidecar_manifest=protocol.final_eval_causal_sidecar_path,
        eval_causal_sidecar_sha256=protocol.final_eval_causal_sidecar_sha256,
        quality_checker={"_target_": "tsbpp.observation_checks.NativeObservationIntegrityChecks"},
        quality_checker_id="final_R1_sensor_integrity_v1_not_semantic_oracle")
    jobs = assigned_jobs(evaluation.paths, args.shard, args.shards)
    if not evaluation.paths["seen"]:
        raise ValueError("Expected the preserved first seen task")
    first_uid = next(ref.task_uid for ref in evaluation.seen_refs
        if ref.path == evaluation.paths["seen"][0])
    counts = production.task_trial_counts(cfg.task.env_runner, seen=True)
    retained = verify_retained_task(args.retained_first_task, first_uid, counts[0] + counts[1])
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = dict(schema="tsbpp-final-task-shard-1", shard=args.shard, shards=args.shards,
        physical_gpu=args.gpu, checkpoint_sha256=args.checkpoint_sha256,
        policy_state_sha256=before, calibration_sha256=args.calibration_sha256,
        runtime_settings=vars(policy.runtime_config), paths=evaluation.paths,
        preserved_first_seen=evaluation.paths["seen"][0],
        retained_first_task_receipt=retained,
        jobs=[dict(group=group, path=path, seed=task_seed(group, path, prep["seed"]))
              for group, path in jobs],
        rng_rule="SHA256(base_seed,group,split/file) per task; original serial run was unseeded",
        frozen_source_root=prep["source_root"], launcher_sha256=sha256(__file__),
        started_utc=datetime.now(timezone.utc).isoformat())
    write_json(args.output / "shard_manifest.json", manifest)
    metrics = {"seen": {}, "unseen": {}}
    with torch.inference_mode():
        for index, (group, path) in enumerate(jobs):
            seed = task_seed(group, path, prep["seed"])
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            write_json(args.output / "progress.json", dict(status="running", index=index,
                completed_tasks=index, planned_tasks=len(jobs), group=group, path=path,
                updated_utc=datetime.now(timezone.utc).isoformat()))
            result = evaluation._task(policy, path, group=group, settings=cfg.task.env_runner,
                epoch=epoch, rank=args.shard, enable_expensive_vis=False)
            if metrics[group].keys() & result.keys():
                raise ValueError("Duplicate task metrics within shard")
            metrics[group].update(result)
            write_json(args.output / "task_metrics.json", metrics)
            print(json.dumps(dict(completed_tasks=index + 1, planned_tasks=len(jobs),
                group=group, path=path, metrics=result)), flush=True)
    after = policy_state_sha256(policy)
    if before != after:
        raise RuntimeError("Final EMA tensors changed during inference")
    write_json(args.output / "progress.json", dict(status="complete", completed_tasks=len(jobs),
        planned_tasks=len(jobs), policy_state_sha256=after,
        updated_utc=datetime.now(timezone.utc).isoformat()))
    dataset.replay_buffer.close()


if __name__ == "__main__":
    main()
