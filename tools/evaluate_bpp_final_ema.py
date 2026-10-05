#!/usr/bin/env python3
"""Evaluate exactly the final-epoch EMA BPP checkpoint under CVPR R1.

The final checkpoint is fixed before this tool runs.  No validation or TEST
success score selects an epoch.  This evaluator reuses the native BPP policy and
LiberoImageRunner, replacing only the replay source with the reviewed R1
canonical prompt views used by the fair baseline.

Recovery/error-correction episodes, when present in training, remain query-only
and never enter the evaluation prompt pool.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

import dill


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _runner_kwargs(cfg):
    from omegaconf import OmegaConf
    values = OmegaConf.to_container(cfg.task.env_runner, resolve=True)
    values.pop("_target_", None)
    # Supplied explicitly by this evaluator.
    for key in ("dataset_path", "output_dir", "shape_meta", "is_seen"):
        values.pop(key, None)
    # Visual diagnostics do not affect actions/success and make the fixed final
    # benchmark unnecessarily expensive. Prompt/action inference is unchanged.
    values["vis_attention_map"] = False
    values["vis_prompt"] = False
    values["vis_actions_rollout"] = False
    values["vis_proprio_rollout"] = False
    values["vis_trajectory_video"] = False
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    if args.output.exists():
        raise ValueError("Refuse to overwrite a final evaluation")
    preparation = json.loads((run / "preparation.json").read_text())
    if (preparation.get("checkpoint_policy") != "fixed_final_epoch_ema"
            or preparation.get("epoch_selection_metric") is not None
            or preparation.get("test_used_for_epoch_selection") is not False
            or preparation.get("validation_recovery_used_for_epoch_selection") is not False):
        raise ValueError("Run was not prepared under the fixed-final EMA CVPR R1 contract")

    config_path = run / "resolved_config.yaml"
    if sha256(config_path) != preparation["config_sha256"]:
        raise ValueError("Resolved training configuration changed")
    checkpoint = run / "checkpoints/latest.ckpt"
    if not checkpoint.is_file() or sha256(checkpoint) != args.checkpoint_sha256:
        raise ValueError("Final checkpoint SHA256 mismatch")

    os.environ.update(
        CUDA_VISIBLE_DEVICES=str(args.gpu),
        MUJOCO_GL="egl",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        LIBERO_CONFIG_PATH=str(run / "libero_config"),
        WANDB_MODE="disabled",
    )
    import hydra
    import torch
    from omegaconf import OmegaConf
    from libero.libero.benchmark import get_benchmark_dict
    from behavior_prompting.train_network.utils.load_env import aggregate_metrics
    from tsbpp.canonical_libero_runner import CanonicalLiberoRunner
    from tsbpp.causal_eval_replay import EvalCausalReplayContract
    from tsbpp.hdf5_replay import episode_refs_from_manifests
    from tsbpp.libero_epoch_evaluation import ordered_task_paths

    torch.set_num_threads(4)
    cfg = OmegaConf.load(config_path)
    if (cfg.training.rollout_every != -1 or cfg.checkpoint.topk.k != 0
            or cfg.checkpoint.topk.monitor_key != "val_loss" or not cfg.training.use_ema):
        raise ValueError("Configuration does not encode fixed-final EMA/no epoch selection")

    payload = torch.load(checkpoint.open("rb"), pickle_module=dill, map_location="cpu")
    if OmegaConf.to_container(payload["cfg"], resolve=True) != OmegaConf.to_container(cfg, resolve=True):
        raise ValueError("Checkpoint config differs from the frozen training config")
    epoch = dill.loads(payload["pickles"]["epoch"])
    if epoch != int(cfg.training.num_epochs) - 1:
        raise ValueError("latest.ckpt is not the final epoch")
    policy = hydra.utils.instantiate(cfg.model)
    loaded = policy.load_state_dict(payload["state_dicts"]["model"], strict=True)
    if loaded.missing_keys or loaded.unexpected_keys:
        raise ValueError("Strict final EMA model loading failed")
    if policy.get_training_split_info() is None:
        raise ValueError("Final BPP checkpoint lost the reviewed training split")
    policy.cuda().eval()

    selection = json.loads((run / "selection.json").read_text())
    protocol = cfg.training_state.protocol
    eval_contract = EvalCausalReplayContract(
        protocol.final_eval_causal_sidecar_path,
        expected_sha256=protocol.final_eval_causal_sidecar_sha256)

    seen_refs = episode_refs_from_manifests(selection["manifest_paths"])
    unseen_manifest_paths = [item["manifest_path"] for item in eval_contract.task_records]
    unseen_refs = episode_refs_from_manifests(unseen_manifest_paths)
    settings = cfg.task.env_runner
    paths = {
        "seen": ordered_task_paths(
            seen_refs, settings.dataset_splits, settings.include_file_filters,
            cfg.task.train_rollout_max_tasks) if settings.eval_seen else [],
        "unseen": ordered_task_paths(
            unseen_refs, settings.unseen_dataset_splits, settings.unseen_include_file_filters,
            cfg.task.unseen_rollout_max_tasks) if settings.eval_unseen else [],
    }
    if not paths["unseen"]:
        raise ValueError("Final R1 evaluation requires the pre-registered held-out task set")

    args.output.mkdir(parents=True, exist_ok=False)
    kwargs = _runner_kwargs(cfg)
    full_log = {}
    task_receipts = []
    for group in ("seen", "unseen"):
        group_log = {}
        for index, path_string in enumerate(paths[group]):
            path = Path(path_string).resolve()
            refs = tuple(ref for ref in (seen_refs if group == "seen" else unseen_refs)
                         if Path(ref.path).resolve() == path)
            task_uids = {ref.task_uid for ref in refs}
            if len(task_uids) != 1:
                raise ValueError("One canonical file must bind one task UID")
            task_uid = next(iter(task_uids))
            runner_dir = args.output / group / f"{index:04d}_{hashlib.sha256(task_uid.encode()).hexdigest()[:12]}"
            if group == "seen":
                runner = CanonicalLiberoRunner(
                    manifest_paths=selection["manifest_paths"],
                    task_uids=selection["task_uids"],
                    train_episode_uids=selection["train_episode_uids"],
                    dataset_path=str(path),
                    shape_meta=cfg.task.shape_meta,
                    is_seen=True,
                    time_protocol="r1_post_action",
                    causal_sidecar_manifest=selection["causal_sidecar_manifest"],
                    causal_sidecar_sha256=selection["causal_sidecar_sha256"],
                    output_dir=str(runner_dir),
                    **kwargs,
                )
            else:
                record = eval_contract.tasks[task_uid]
                if Path(record["path"]).resolve() != path:
                    raise ValueError("Held-out path differs from its frozen evaluation record")
                runner = CanonicalLiberoRunner(
                    manifest_paths=[record["manifest_path"]],
                    task_uids=[task_uid],
                    train_episode_uids=None,
                    dataset_path=str(path),
                    shape_meta=cfg.task.shape_meta,
                    is_seen=False,
                    time_protocol="r1_post_action",
                    eval_causal_sidecar_manifest=protocol.final_eval_causal_sidecar_path,
                    eval_causal_sidecar_sha256=protocol.final_eval_causal_sidecar_sha256,
                    output_dir=str(runner_dir),
                    **kwargs,
                )
            try:
                task_log = runner.run(policy, enable_expensive_vis=False)
            finally:
                runner.close()
                if runner.replay_buffer is not None:
                    runner.replay_buffer.close()
            overlap = set(group_log) & set(task_log)
            if overlap:
                raise ValueError("Duplicate final-evaluation metric keys: " + repr(sorted(overlap)[:5]))
            group_log.update(task_log)
            task_receipts.append({
                "group": group,
                "task_uid": task_uid,
                "path": str(path),
                "runner_output": str(runner_dir),
            })
        merged = aggregate_metrics(group_log, None, list(get_benchmark_dict().keys()))
        full_log.update({f"{group}/{key}": value for key, value in merged.items()})
        for split in ("train", "test"):
            key = f"mean_scores/{split}/all"
            if key in merged:
                full_log[f"{group}_{split}_mean_score"] = float(merged[key])

    result = {
        "schema": "bpp-fixed-final-ema-evaluation-1",
        "status": "complete",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "run": str(run),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": args.checkpoint_sha256,
        "checkpoint_epoch": epoch,
        "checkpoint_weights": "final_epoch_EMA",
        "epoch_selection": None,
        "validation_recovery_used_for_selection": False,
        "test_used_for_selection": False,
        "evaluation_contract": str(protocol.final_eval_causal_sidecar_path),
        "evaluation_contract_sha256": str(protocol.final_eval_causal_sidecar_sha256),
        "task_receipts": task_receipts,
        "metrics": full_log,
    }
    receipt = args.output / "final_evaluation.json"
    receipt.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="ascii")
    print(json.dumps({
        "status": "complete",
        "epoch": epoch,
        "seen_test": full_log.get("seen_test_mean_score"),
        "unseen_test": full_log.get("unseen_test_mean_score"),
        "receipt_sha256": sha256(receipt),
    }))


if __name__ == "__main__":
    main()
