#!/usr/bin/env python3
"""Evaluate exactly the final-epoch EMA TS-BPP checkpoint.

This is deliberately separate from training.  Validation is used only to fit
runtime score calibration for this ONE fixed model; no validation or TEST
success metric may choose an epoch or checkpoint.

The training launcher must have published:
  checkpoint_policy = fixed_final_epoch_ema
  checkpoint top-k k = 0
  no in-training task rollouts

If calibration is non-discriminative, the final model remains explicitly
non-deployable and TEST is not run under a fabricated fallback threshold.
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
    )
    import hydra
    import torch
    from omegaconf import OmegaConf
    from tsbpp.libero_epoch_evaluation import LiberoEpochEvaluation, policy_state_sha256

    torch.set_num_threads(4)
    cfg = OmegaConf.load(config_path)
    if (cfg.training.rollout_every != -1 or cfg.checkpoint.topk.k != 0
            or cfg.checkpoint.topk.monitor_key != "val_loss" or not cfg.training.use_ema):
        raise ValueError("Configuration does not encode fixed-final EMA/no epoch selection")

    payload = torch.load(checkpoint.open("rb"), pickle_module=dill, map_location="cpu")
    saved_cfg = payload["cfg"]
    if OmegaConf.to_container(saved_cfg, resolve=True) != OmegaConf.to_container(cfg, resolve=True):
        raise ValueError("Checkpoint config differs from the frozen run config")
    epoch = dill.loads(payload["pickles"]["epoch"])
    expected_final_epoch = int(cfg.training.num_epochs) - 1
    if epoch != expected_final_epoch:
        raise ValueError(
            f"latest.ckpt is epoch {epoch}, expected final epoch {expected_final_epoch}")
    if "model" not in payload["state_dicts"]:
        raise ValueError("Checkpoint does not contain the model state")

    policy = hydra.utils.instantiate(cfg.model)
    loaded = policy.load_state_dict(payload["state_dicts"]["model"], strict=True)
    if loaded.missing_keys or loaded.unexpected_keys:
        raise ValueError("Strict final EMA model loading failed")
    policy.cuda().eval()

    dataset = hydra.utils.instantiate(cfg.task.dataset)
    try:
        protocol = cfg.training_state.protocol
        evaluation = LiberoEpochEvaluation(
            cfg=cfg,
            output_dir=args.output,
            dataset=dataset,
            accelerator=None,
            eval_causal_sidecar_manifest=protocol.final_eval_causal_sidecar_path,
            eval_causal_sidecar_sha256=protocol.final_eval_causal_sidecar_sha256,
            quality_checker={
                "_target_": "tsbpp.observation_checks.NativeObservationIntegrityChecks"
            },
            quality_checker_id="final_R1_sensor_integrity_v1_not_semantic_oracle",
        )
        args.output.mkdir(parents=True, exist_ok=False)
        before = policy_state_sha256(policy)
        with torch.inference_mode():
            metrics = evaluation.run(
                policy, epoch=epoch, enable_expensive_vis=False,
                max_tasks=None, init_runner_kwargs=None)
        after = policy_state_sha256(policy)
        # Calibration updates runtime thresholds only; model tensors must remain
        # byte-identical throughout final evaluation.
        if before != after:
            raise RuntimeError("Final evaluation mutated final EMA model weights")
        result = {
            "schema": "tsbpp-fixed-final-ema-evaluation-1",
            "status": "complete",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "run": str(run),
            "run_config_sha256": preparation["config_sha256"],
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": args.checkpoint_sha256,
            "checkpoint_epoch": epoch,
            "checkpoint_weights": "final_epoch_EMA",
            "epoch_selection": None,
            "validation_use": "runtime_calibration_for_fixed_final_model_only",
            "test_used_for_selection": False,
            "policy_state_sha256": before,
            "runtime_calibration": evaluation.last_calibration,
            "metrics": metrics,
        }
        (args.output / "final_evaluation.json").write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="ascii")
        print(json.dumps({
            "status": "complete",
            "epoch": epoch,
            "calibration": evaluation.last_calibration["status"],
            "metrics": metrics,
            "receipt_sha256": sha256(args.output / "final_evaluation.json"),
        }))
    finally:
        dataset.replay_buffer.close()


if __name__ == "__main__":
    main()
