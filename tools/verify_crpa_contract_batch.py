#!/usr/bin/env python3
"""Real TRAIN backward and VAL receipt checks without an optimizer update."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import pickle
import subprocess
import time

from train_ts_crpa_fullscale import (
    _select_interface_batch, device_batch, gradient_groups, prepared_record,
    save_json, sha,
)


def verify(args):
    record = prepared_record(args.output)
    inventory = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,uuid,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits"], text=True)
    devices = {int(row.split(",")[0]): row.split(",")[1:]
               for row in inventory.splitlines()}
    uuid, memory, utilization = [value.strip() for value in devices[args.gpu]]
    processes = subprocess.check_output([
        "nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
        "--format=csv,noheader"], text=True)
    # An idle device can report one MiB of driver bookkeeping without a process.
    if int(memory) > 1 or int(utilization) != 0 or uuid in processes:
        raise ValueError("Selected physical GPU has an allocation or activity")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    import hydra
    import torch
    from omegaconf import OmegaConf
    from tsbpp.evaluation_receipts import write_calibration_receipts
    from tsbpp.libero_epoch_evaluation import policy_state_sha256
    from tsbpp.logical_batch_gradients import (
        backward_joint_logical_batch, evaluate_joint_logical_batch,
    )
    from tsbpp.runtime_calibration import (
        collect_runtime_calibration_rows, fit_runtime_thresholds,
    )

    torch.set_num_threads(4)
    torch.manual_seed(0)
    config = args.output / "resolved_config.yaml"
    if sha(config) != record["config_sha256"]:
        raise ValueError("Prepared configuration changed")
    if sha(args.normalizer) != args.normalizer_sha256:
        raise ValueError("TRAIN-only normalizer changed")
    cfg = OmegaConf.load(config)
    if (cfg.model.supervision_mode != "weak_progress"
            or cfg.model.loss_supervision_provider is not None
            or cfg.joint_data.supervision_provider is not None):
        raise ValueError("Require the approved W path without privileged targets")
    workspace = hydra.utils.get_class(cfg._target_)(cfg, output_dir=str(args.output))
    policy = workspace.model
    with args.normalizer.open("rb") as stream:
        policy.set_normalizer(pickle.load(stream))
    policy.cuda().train()
    dataset = hydra.utils.instantiate(cfg.task.dataset)
    validation = None
    results = {}
    try:
        validation = dataset.get_validation_dataset()
        for role, source in (("train", dataset), ("val", validation)):
            adapter = workspace._adapter(source)
            prompt, pair, third, query = _select_interface_batch(
                source, adapter, adapter.pair_provider)
            batch = device_batch(adapter.build_batch(
                prompt, [query], paired_prompt_uid=pair, third_prompt_uid=third))
            save_json(args.output / (role + '_batch_source_receipt.json'), dict(
                prompt_uid=prompt, paired_prompt_uid=pair, third_prompt_uid=third,
                query_uid=query.episode_uid, query_start=query.start_query,
                source_records=dict(batch['adapter_diagnostics'],
                    quality_known=batch['adapter_diagnostics']['quality_known'].detach().cpu().tolist())))
            policy.train(role == "train")
            policy.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            def autocast():
                return torch.autocast("cuda", dtype=torch.bfloat16)
            if role == "train":
                objective = backward_joint_logical_batch(
                    policy, policy, batch, microbatch_size=1, autocast=autocast,
                    visual_protocol=dict(global_seed=0, optimizer_step=0,
                                         deduplicate=True, checkpoint_frames=64))
            else:
                objective = evaluate_joint_logical_batch(
                    policy, policy, batch, microbatch_size=1, autocast=autocast)
            if not math.isfinite(objective["loss"]):
                raise RuntimeError("Nonfinite real W batch loss")
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            peak_bytes = torch.cuda.max_memory_allocated()
            if len(objective["microbatch_reports"]) != 1:
                raise RuntimeError("Require exactly one reported real query")
            report = objective["microbatch_reports"][0]
            gradients = gradient_groups(policy) if role == "train" else None
            if gradients is not None:
                if not all(group["finite"] for group in gradients.values()):
                    raise RuntimeError("Nonfinite real W gradients")
                for group in ("obs_encoder.progress_encoder", "model"):
                    if gradients.get(group, {}).get("nonzero", 0) < 1:
                        raise RuntimeError("Required branch received no gradient: " + group)
            if report["denominators"]["progress"] <= 0:
                raise RuntimeError("Real W progress objective lacks support")
            results[role] = dict(
                prompt_uid=prompt, paired_prompt_uid=pair, third_prompt_uid=third,
                query_uid=query.episode_uid, query_start=query.start_query,
                training_report=report, gradient_groups=gradients,
                logical_objective={key: value for key, value in objective.items()
                                   if key != "microbatch_reports"},
                forward_backward_seconds=elapsed,
                peak_allocated_bytes=peak_bytes)
            save_json(args.output / (role + "_zero_update_batch.json"), results[role])
            if role == "val":
                raw = collect_runtime_calibration_rows([report])
                fitted = fit_runtime_thresholds([report])
                fitted.update(
                    epoch=None, evaluated_weights_sha256=policy_state_sha256(policy),
                    source_role="val",
                    calibration_target_source="learned_CRPA_VAL_soft_targets_no_simulator_predicate",
                    label_source_sha256=record["pair_manifest_sha256"],
                    calibration_selection="single_real_VAL_interface_batch_not_formal_calibration",
                    weights="initialized_zero_update_model_not_trained_EMA")
                receipt = write_calibration_receipts(
                    args.output / "zero_update_calibration", fitted, raw, [report])
                stored = json.loads((args.output / "zero_update_calibration"
                                     / receipt["path"]).read_text())
                if stored["raw_rows"] != raw or stored["source_reports"] != [report]:
                    raise RuntimeError("Stored calibration rows differ from their producer")
                if fitted["settings"]:
                    from dataclasses import replace
                    replace(policy.runtime_config, **fitted["settings"])
                results["calibration"] = fitted
        save_json(args.output / "real_W_zero_update_receipt.json", dict(
            status="real_W_train_backward_and_VAL_receipts_passed",
            optimizer_steps=0, gpu=args.gpu, gpu_inventory=inventory,
            compute_process_inventory=processes,
            config_sha256=sha(config), normalizer_sha256=args.normalizer_sha256,
            results=results,
            scope="data/graph/numerical/record contracts only; not effect truth or task success"))
        print(json.dumps(dict(status="real_W_zero_update_passed", results=results)), flush=True)
    finally:
        if validation is not None:
            validation.replay_buffer.close()
        dataset.replay_buffer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--normalizer", type=Path, required=True)
    parser.add_argument("--normalizer-sha256", required=True)
    verify(parser.parse_args())
