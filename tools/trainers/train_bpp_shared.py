"""Exercise native BPP training on explicitly reviewed R1 canonical episodes.

This is an engineering run, not a benchmark or low-data performance result.
The original model, optimizer, EMA, loss, batching and training loop are reused.
Only the isolated R1 dataset/workspace adapters replace their native hooks.
No author policy checkpoint is used for initialization. Vision initialization
uses the native configuration and existing offline pretrained cache.
"""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_root), str(_root / "implementation")]


import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
import time

from tools.checks.check_native_policy import idle_gpu


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def read_selection(path):
    selection = json.loads(path.read_text())
    if selection.get("purpose") != "engineering_training_smoke":
        raise ValueError("This launcher accepts an explicit engineering selection only")
    for key in ("manifest_paths", "task_uids", "train_episode_uids"):
        entries = selection[key]
        if not isinstance(entries, list) or not entries or len(set(entries)) != len(entries):
            raise ValueError(f"Selection {key} must be a nonempty unique list")
    if len(selection["manifest_paths"]) != len(selection["task_uids"]):
        raise ValueError("Require one manifest per selected task")
    bundle = Path(selection["causal_sidecar_manifest"])
    if sha256(bundle) != selection["causal_sidecar_sha256"]:
        raise ValueError("Reviewed causal bundle hash changed")
    receipts = []
    chosen = set(selection["train_episode_uids"])
    observed = set()
    for path_string, task_uid in zip(selection["manifest_paths"], selection["task_uids"]):
        source = Path(path_string)
        record = json.loads(source.read_text())
        if (record.get("status") != "success" or not record.get("verified")
                or not record.get("canonical_published") or record.get("split") != "train"
                or record["task_uid"] != task_uid):
            raise ValueError("Require published, verified training-task manifests in selection order")
        selected_train = [e for e in record["episodes"] if e["episode_uid"] in chosen]
        val = [e for e in record["episodes"] if e["role"] == "val"]
        if (len(selected_train) != selection["expected_train_demos"]
                or any(e["role"] != "train" for e in selected_train)
                or len(val) != selection["expected_val_demos"]):
            raise ValueError("Selection violates explicit train/val quotas or roles")
        observed.update(e["episode_uid"] for e in selected_train)
        receipts.append(dict(path=str(source), sha256=sha256(source), task_uid=task_uid,
                             train_episode_uids=[e["episode_uid"] for e in selected_train],
                             val_episode_uids=[e["episode_uid"] for e in val]))
    if observed != chosen:
        raise ValueError("Unknown or wrong-role training episode UID")
    return selection, receipts


def compose_config(bpp_root, selection, out, *, steps, batch_size, seed):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf, open_dict

    OmegaConf.register_new_resolver("eval", eval, replace=True)
    with initialize_config_dir(version_base="1.2", config_dir=str(
            bpp_root / "behavior_prompting/train_network/config")):
        cfg = compose(config_name="libero_policy_dunetp", overrides=[
            "task=liberogen_spatial_combination", "+modifiers=libero/liberogen_spatial_combination"])
    with open_dict(cfg):
        cfg._target_ = "tsbpp.cross_episode_workspace.CrossEpisodeTrainPolicyWorkspace"
        cfg.exp_name = "r1_engineering_training_smoke"
        cfg.logging.mode = "disabled"
        cfg.logging.name = out.name
        cfg.logging.resume = False
        cfg.checkpoint.topk.monitor_key = "val_loss"
        cfg.checkpoint.topk.mode = "min"
        cfg.checkpoint.topk.k = 0
        cfg.checkpoint.save_train_loss_ckpt_every = None
        cfg.checkpoint.save_last_ckpt = False  # native loop still saves the final epoch
        cfg.checkpoint.save_last_snapshot = False
        cfg.training.seed = seed
        cfg.training.num_epochs = 1
        cfg.training.max_train_steps = steps
        cfg.training.max_val_steps = 2
        cfg.training.val_every = 1
        cfg.training.rollout_every = -1  # inference is checked separately, never selects this model
        cfg.training.sample_every = -1
        cfg.training.lr_scheduler = "constant"
        cfg.training.lr_warmup_proportion = 0.0
        cfg.training.use_cached_normalizer = False
        for name in ("dataloader", "val_dataloader"):
            cfg[name].batch_size = batch_size
            cfg[name].num_workers = 0
            cfg[name].persistent_workers = False
        dataset = cfg.task.dataset
        dataset._target_ = "tsbpp.cross_episode_batching.BatchPairedCanonicalDataset"
        dataset.manifest_paths = selection["manifest_paths"]
        dataset.task_uids = selection["task_uids"]
        dataset.role = "train"
        dataset.train_episode_uids = selection["train_episode_uids"]
        dataset.expected_train_demos = selection["expected_train_demos"]
        dataset.expected_val_demos = selection["expected_val_demos"]
        dataset.time_protocol = "r1_post_action"
        dataset.causal_sidecar_manifest = selection["causal_sidecar_manifest"]
        dataset.causal_sidecar_sha256 = selection["causal_sidecar_sha256"]
        dataset.cache_dir = str(out / "forbidden_replay_cache")
        dataset.use_cache = False
        dataset.val_ratio = 0.0
    OmegaConf.resolve(cfg)
    return cfg


def parameter_hashes(model):
    import torch
    return {name: hashlib.sha256(parameter.detach().cpu().contiguous().view(torch.uint8)
                                .numpy().tobytes()).hexdigest()
            for name, parameter in model.named_parameters() if parameter.requires_grad}


def check_reloaded_rollout(policy, cfg, selection, out, physical_gpu):
    """One reviewed training task, one init, 48 steps: execution plumbing only."""
    import numpy as np
    import torch
    from tsbpp.canonical_libero_runner import CanonicalLiberoRunner
    from behavior_prompting.train_network.utils.libero_util import discover_and_register_benchmarks

    discover_and_register_benchmarks()
    record = json.loads(Path(selection["manifest_paths"][0]).read_text())
    canonical = record.get("canonical_path") or record["canonical"]["path"]
    rollout_out = out / "reloaded_rollout"
    rollout_out.mkdir()
    runner = CanonicalLiberoRunner(
        manifest_paths=selection["manifest_paths"], task_uids=selection["task_uids"],
        train_episode_uids=selection["train_episode_uids"], dataset_path=canonical,
        expected_train_demos=selection["expected_train_demos"],
        expected_val_demos=selection["expected_val_demos"],
        time_protocol="r1_post_action", causal_sidecar_manifest=selection["causal_sidecar_manifest"],
        causal_sidecar_sha256=selection["causal_sidecar_sha256"],
        output_dir=str(rollout_out), shape_meta=cfg.shape_meta,
        cache_dir=str(out / "forbidden_replay_cache"), is_seen=True,
        n_train=0, n_train_vis=0, n_test=1, n_test_vis=1, n_envs=1,
        max_steps=48, exec_action_horizon=int(cfg.task.env_runner.exec_action_horizon),
        vis_attention_map=False, render_gpu_device_id=physical_gpu)
    try:
        policy.eval().to("cuda:0")
        with torch.inference_mode():
            log = runner.run(policy, enable_expensive_vis=False)
        metrics = {k: float(v) for k, v in log.items() if np.isscalar(v)}
        scores = {k: v for k, v in metrics.items() if k.startswith("score/")}
        if len(scores) != 1 or any(v not in (0, 1) for v in scores.values()):
            raise RuntimeError("Expected one native binary rollout outcome")
        return dict(task_uid=record["task_uid"], n_inits=1, max_control_steps=48,
                    native_open_gripper_settling_steps=12, metrics=metrics,
                    media=[str(p) for p in rollout_out.rglob("*.mp4")],
                    interpretation="Short training-task execution check; no success-rate conclusion")
    finally:
        runner.close()
        runner.replay_buffer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--bpp-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.out.exists() or args.steps < 1 or args.batch_size < 1 or args.gpu < 0:
        raise ValueError("Require a new output directory and positive run sizes")
    selection, receipts = read_selection(args.selection)
    gpu = idle_gpu(args.gpu)
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu), WANDB_MODE="disabled", MUJOCO_GL="egl",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(status="starting", started_utc=utc_now(), command=sys.argv,
                  selection=str(args.selection), selection_sha256=sha256(args.selection),
                  manifest_receipts=receipts, gpu_before_import=gpu,
                  purpose="engineering_training_smoke", author_checkpoint_initialization=False,
                  full_training_resume_supported=False,
                  terminal_obs_in_prompt=False,
                  prompt_note="Native chunking/padding over the R1 virtual pairs; independent real terminal is not yet added to either policy input",
                  initialization="Native random policy plus configured generic pretrained vision",
                  scheduler_note="Constant LR only for bounded engineering run, not formal training schedule")
    report_path = args.out / "result.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    workspace = None
    handle = None
    try:
        # Set the private LIBERO paths before the first native module import.
        import yaml
        private_config = args.out / "libero_config"
        private_config.mkdir()
        first_record = json.loads(Path(selection["manifest_paths"][0]).read_text())
        canonical = Path(first_record.get("canonical_path") or first_record["canonical"]["path"])
        libero = args.bpp_root.resolve() / "deps/LIBERO/libero/libero"
        native = args.bpp_root.resolve() / "behavior_prompting/train_network/env/libero"
        (private_config / "config.yaml").write_text(yaml.safe_dump(dict(
            benchmark_root=str(libero), assets=str(libero / "assets"),
            bddl_files=str(native / "bddl_files"), init_states=str(native / "init_files"),
            datasets=str(canonical.parent.parent))))
        os.environ["LIBERO_CONFIG_PATH"] = str(private_config)
        import dill
        import hydra
        import torch
        from omegaconf import OmegaConf
        torch.set_num_threads(4)
        cfg = compose_config(args.bpp_root.resolve(), selection, args.out,
                             steps=args.steps, batch_size=args.batch_size, seed=args.seed)
        OmegaConf.save(cfg, args.out / "resolved_config.yaml")
        report["resolved_config_sha256"] = sha256(args.out / "resolved_config.yaml")
        report["native_workspace_sha256"] = sha256(
            args.bpp_root / "behavior_prompting/train_network/workspace/train_policy_workspace.py")
        cls = hydra.utils.get_class(cfg._target_)
        workspace = cls(cfg, output_dir=str(args.out))
        before = parameter_hashes(workspace.model)
        losses = []

        def observe_loss(module, inputs, output):
            value = float(output.detach().float())
            if not torch.isfinite(output).all():
                raise RuntimeError("Nonfinite training/validation loss")
            item = dict(training=module.training, loss=value, sequence_index=len(losses))
            losses.append(item)
            with (args.out / "losses.jsonl").open("a") as stream:
                stream.write(json.dumps(item) + "\n")

        handle = workspace.model.register_forward_hook(observe_loss)
        report["gpu_before_training"] = idle_gpu(args.gpu, allow_self=True)
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        workspace.run()
        if workspace._saving_thread is not None:
            workspace._saving_thread.join()
        handle.remove()
        handle = None
        torch.cuda.synchronize()
        report["training_seconds"] = time.monotonic() - started
        report["training_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        report["training_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        after = parameter_hashes(workspace.model)
        changed = [name for name in before if before[name] != after[name]]
        train_losses = [e["loss"] for e in losses if e["training"]]
        val_losses = [e["loss"] for e in losses if not e["training"]]
        if len(train_losses) != args.steps or not val_losses or not changed:
            raise RuntimeError("Expected optimizer steps, validation losses and changed parameters")
        checkpoint = args.out / "checkpoints/latest.ckpt"
        payload = torch.load(checkpoint, map_location="cpu", pickle_module=dill)
        # Native checkpoints contain EMA inference weights when use_ema=True.
        # They do not contain a complete resumable RNG/scheduler/EMA training state.
        state = payload["state_dicts"]["model"]
        restored = hydra.utils.instantiate(payload["cfg"].model)
        loaded = restored.load_state_dict(dict(state), strict=True)
        optimizer_steps = sorted({int(value["step"]) for value in
                                  payload["state_dicts"]["optimizer"]["state"].values()
                                  if "step" in value})
        if optimizer_steps != [args.steps]:
            raise RuntimeError(f"Unexpected optimizer update counts: {optimizer_steps}")
        if (args.out / "forbidden_replay_cache").exists():
            raise RuntimeError("Unexpected duplicate replay cache")
        report.update(status="trained_and_reloaded", torch=torch.__version__,
                      training_steps=len(train_losses), validation_batches=len(val_losses),
                      train_loss_first=train_losses[0], train_loss_last=train_losses[-1],
                      val_loss_mean=sum(val_losses) / len(val_losses),
                      changed_parameter_tensors=len(changed),
                      changed_parameter_names=changed, parameter_sha256_before=before,
                      parameter_sha256_after=after, optimizer_step_counts=optimizer_steps,
                      checkpoint=str(checkpoint), checkpoint_bytes=checkpoint.stat().st_size,
                      checkpoint_sha256=sha256(checkpoint),
                      checkpoint_weights="native EMA inference weights",
                      strict_missing_keys=loaded.missing_keys, strict_unexpected_keys=loaded.unexpected_keys,
                      cache_created=False, rollout_tested=False)
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        report["rollout"] = check_reloaded_rollout(restored, cfg, selection, args.out, args.gpu)
        report.update(status="success", finished_utc=utc_now(), rollout_tested=True,
                      interpretation="Real native optimization, strict model reload and short training-task rollout; not a success-rate result")
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}", finished_utc=utc_now())
        raise
    finally:
        if handle is not None:
            handle.remove()
        if workspace is not None and workspace._saving_thread is not None:
            workspace._saving_thread.join()
        report_path.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({key: report.get(key) for key in
                          ("status", "training_steps", "validation_batches", "training_seconds",
                           "training_peak_allocated_bytes", "checkpoint", "error")}, indent=2))


if __name__ == "__main__":
    main()
