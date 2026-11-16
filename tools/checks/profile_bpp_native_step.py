"""Bounded native BPP per-rank compute profile on the reviewed full R1 source.

The original policy, prompt-first batch adapter, loss, optimizer, scheduler,
bf16 Accelerator and EMA are reused. This is not a rollout or success result.
Single-GPU timings exclude distributed gradient communication.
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
import pickle
import random
import subprocess
import threading
import time

from tools.checks.check_native_policy import idle_gpu


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="ascii")


class UtilizationSampler:
    def __init__(self, physical_gpu):
        self.gpu = physical_gpu
        self.stop = threading.Event()
        self.samples = []
        self.thread = threading.Thread(target=self.run, daemon=True)

    def run(self):
        while not self.stop.is_set():
            text = subprocess.check_output([
                "nvidia-smi", "-i", str(self.gpu),
                "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"
            ], text=True)
            utilization, memory = (int(value.strip()) for value in text.strip().split(","))
            self.samples.append(dict(wall_clock=time.perf_counter(),
                                     utilization_percent=utilization, memory_used_mib=memory))
            self.stop.wait(0.5)


class ModuleEvents:
    """Read-only forward hooks: no tensor outputs, random draws or parameters change."""

    def __init__(self, torch):
        self.torch = torch
        self.handles = []
        self.pending = {}
        self.calls = []

    def attach(self, module, name, *, classify_vision=False):
        def before(current, inputs, kwargs):
            label = name
            shapes = {}
            if classify_vision:
                label = "prompt_vision" if kwargs.get("is_prompt", False) else "current_vision"
                shapes = {key: list(value.shape) for key, value in inputs[0].items()
                          if self.torch.is_tensor(value)}
            start = self.torch.cuda.Event(enable_timing=True)
            start.record()
            self.pending.setdefault(id(current), []).append((label, shapes, start))

        def after(current, inputs, kwargs, output):
            label, shapes, start = self.pending[id(current)].pop()
            end = self.torch.cuda.Event(enable_timing=True)
            end.record()
            self.calls.append((label, shapes, start, end))

        self.handles.extend([
            module.register_forward_pre_hook(before, with_kwargs=True),
            module.register_forward_hook(after, with_kwargs=True)
        ])

    def read(self):
        values = [dict(phase=label, input_shapes=shapes,
                       cuda_seconds=start.elapsed_time(end) / 1000.0)
                  for label, shapes, start, end in self.calls]
        self.calls.clear()
        return values

    def close(self):
        for handle in self.handles:
            handle.remove()


def verify_hooks(torch):
    torch.manual_seed(17)
    torch.cuda.manual_seed_all(17)
    model = torch.nn.Linear(8, 3).cuda()
    inputs = torch.arange(32, device="cuda", dtype=torch.float32).reshape(4, 8) / 32
    original_rng = torch.get_rng_state()
    original_cuda_rng = torch.cuda.get_rng_state()
    plain = model(inputs).square().mean()
    plain.backward()
    gradients = [parameter.grad.clone() for parameter in model.parameters()]
    model.zero_grad(set_to_none=True)
    recorder = ModuleEvents(torch)
    recorder.attach(model, "equivalence")
    hooked = model(inputs).square().mean()
    hooked.backward()
    torch.cuda.synchronize()
    recorder.close()
    torch.testing.assert_close(plain, hooked, rtol=0, atol=0)
    errors = []
    for original, parameter in zip(gradients, model.parameters()):
        torch.testing.assert_close(original, parameter.grad, rtol=0, atol=0)
        errors.append(float((original - parameter.grad).abs().max()))
    if not torch.equal(original_rng, torch.get_rng_state()):
        raise RuntimeError("Forward hooks changed CPU RNG")
    if not torch.equal(original_cuda_rng, torch.cuda.get_rng_state()):
        raise RuntimeError("Forward hooks changed CUDA RNG")
    return dict(loss_absolute_error=float((plain - hooked).abs()),
                parameter_gradient_max_absolute_errors=errors, rng_unchanged=True,
                scope="Hook transparency on deterministic CUDA Linear; not a policy equivalence claim")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--optimizer-world-size", type=int, default=1)
    args = parser.parse_args()
    if args.out.exists() or args.gpu != 1 or args.optimizer_world_size < 1:
        raise ValueError("Require a new output directory and the explicitly allocated physical GPU1")
    permit = idle_gpu(args.gpu)
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu), WANDB_MODE="disabled",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      TOKENIZERS_PARALLELISM="false")
    args.out.mkdir(parents=True)
    report_path = args.out / "report.json"
    report = dict(status="initializing", pid=os.getpid(), gpu_permit=permit,
                  started_utc=datetime.now(timezone.utc).isoformat(),
                  purpose="Native BPP hardware and data-path profile, not a scientific experiment",
                  script_sha256=sha(__file__), baseline=str(args.baseline),
                  optimizer_world_size=args.optimizer_world_size, physical_world_size=1,
                  distributed_communication_measured=False, optimizer_updates=0, steps=[])
    write_json(report_path, report)
    sampler = None
    recorder = None
    try:
        import hydra
        import numpy as np
        import torch
        from accelerate import Accelerator
        from accelerate.utils import send_to_device
        from omegaconf import OmegaConf
        from torch.utils.data import DataLoader
        from tsbpp import cross_episode_batching, hdf5_replay
        from tsbpp.cross_episode_batching import CrossEpisodeBatchedByTaskDataset, shared_prompt_batch_scope
        from behavior_prompting.train_network.model.common.lr_scheduler import get_scheduler
        from behavior_prompting.train_network.utils.prompt_util import collate_prompts
        from behavior_prompting.train_network.utils.training_utils import validate_optimizer_parameters

        torch.set_num_threads(4)
        cfg_path = args.baseline / "resolved_config.yaml"
        preparation = json.loads((args.baseline / "preparation.json").read_text())
        if sha(cfg_path) != preparation["config_sha256"]:
            raise ValueError("Original prepared baseline configuration changed")
        cfg = OmegaConf.load(cfg_path)
        if cfg.model._target_ != "behavior_prompting.train_network.policy.diffusion_unet_policy.DiffusionUnetPolicy":
            raise ValueError("Require the native diffusion UNet policy")
        if cfg.dataloader.batch_size != 100 or cfg.training.mixed_precision != "bf16":
            raise ValueError("Require original per-rank batch100 and native bf16")
        if cfg.training.gradient_accumulate_every != 1 or not cfg.training.compilation_plugin.disable:
            raise ValueError("Require the pinned native accumulation1 and disabled-compilation recipe")
        selection = json.loads((args.baseline / "selection.json").read_text())
        if len(selection["task_uids"]) != 311 or len(selection["train_episode_uids"]) != 6220:
            raise ValueError("Require the complete reviewed 311-task Chain TRAIN source")
        report.update(config_sha256=sha(cfg_path), selection_sha256=sha(args.baseline / "selection.json"),
                      normalizer_sha256=sha(args.baseline / "normalizer.pkl"),
                      native_optimizer=OmegaConf.to_container(cfg.optimizer, resolve=True),
                      original_dataloader=OmegaConf.to_container(cfg.dataloader, resolve=True),
                      mixed_precision=str(cfg.training.mixed_precision), task_count=311,
                      train_episode_count=6220, native_current_horizon=2, temporal_unroll=1)
        source_root = Path(preparation["source_root"]).resolve()
        implementation_files = {}
        for module in (cross_episode_batching, hdf5_replay):
            path = Path(module.__file__).resolve()
            if not path.is_relative_to(source_root):
                raise ValueError("Native profile must use original frozen baseline dataset adapters")
            implementation_files[str(path)] = sha(path)
        report.update(imported_original_dataset_files=implementation_files,
                      original_baseline_world_size=preparation["world_size"],
                      lr_note="Profile executes explicit optimizer-world-size scaling on one physical device; no distributed communication or completed-baseline world-size throughput claim")
        report["hook_equivalence"] = verify_hooks(torch)
        seed = int(cfg.training.seed)
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        started = time.perf_counter()
        policy = hydra.utils.instantiate(cfg.model)
        report["model_initialization_seconds"] = time.perf_counter() - started
        accelerator = Accelerator(mixed_precision="bf16",
                                  gradient_accumulation_steps=int(cfg.training.gradient_accumulate_every),
                                  dynamo_plugin=hydra.utils.instantiate(cfg.training.compilation_plugin))
        optimizer_arguments = OmegaConf.to_container(cfg.optimizer, resolve=True)
        for key in ("lr", "obs_encoder_lr"):
            if key in optimizer_arguments:
                optimizer_arguments[key] *= args.optimizer_world_size
        optimizer = policy.get_optimizer(**optimizer_arguments)
        validate_optimizer_parameters(optimizer, policy)
        report["executed_optimizer"] = optimizer_arguments
        started = time.perf_counter()
        dataset = hydra.utils.instantiate(cfg.task.dataset)
        split = dataset.get_training_split_info()
        policy.register_training_split_info(split)
        prompt_cfg = OmegaConf.to_container(cfg.task.dataset, resolve=True)
        prompt_cfg.update(only_prompt=True, training_split_info=split,
                          replay_buffer=dataset.replay_buffer, dataset_path=None)
        prompts = hydra.utils.instantiate(prompt_cfg)
        report["dataset_and_shared_prompt_setup_seconds"] = time.perf_counter() - started
        with (args.baseline / "normalizer.pkl").open("rb") as stream:
            policy.set_normalizer(pickle.load(stream))
        with shared_prompt_batch_scope():
            dataset.set_ignore_prompt(True)
            loader_cfg = dict(OmegaConf.to_container(cfg.dataloader, resolve=True), collate_fn=collate_prompts)
            grouped = CrossEpisodeBatchedByTaskDataset(dataset, loader_cfg, cfg.task.shape_meta,
                                                       bool(cfg.training.group_dataloader_by_task.balanced), prompts)
            outer_cfg = dict(loader_cfg, batch_size=1, collate_fn=lambda batch: batch[0])
            loader = DataLoader(grouped, **outer_cfg)
            total_steps = len(loader) * int(cfg.training.num_epochs) // int(cfg.training.gradient_accumulate_every)
            scheduler = get_scheduler(cfg.training.lr_scheduler, optimizer=optimizer,
                                      num_warmup_steps=int(cfg.training.lr_warmup_proportion * total_steps),
                                      num_training_steps=total_steps, last_epoch=-1)
            policy, optimizer, scheduler = accelerator.prepare(policy, optimizer, scheduler)
            ema = hydra.utils.instantiate(cfg.ema, parameters=policy.parameters()) if cfg.training.use_ema else None
            if ema is not None:
                ema.to(policy.device)
            policy.train()
            report.update(native_query_position_count=len(dataset), grouped_epoch_batches=len(grouped),
                          profile_outer_workers=int(cfg.dataloader.num_workers),
                          scheduler_total_steps=total_steps, scheduler=str(cfg.training.lr_scheduler),
                          full_epoch_count=int(cfg.training.num_epochs),
                          cpu_phase_note="DataLoader wait fuses source I/O, decompression, CPU preprocessing, prompt/query sampling and collation. Worker subphases are not independently measured.")
            recorder = ModuleEvents(torch)
            native = accelerator.unwrap_model(policy)
            tokenizer = native.obs_encoder.obs_encoder
            recorder.attach(tokenizer.prompt_obs_encoder, "native_vision", classify_vision=True)
            if tokenizer.receding_obs_encoder is not tokenizer.prompt_obs_encoder:
                recorder.attach(tokenizer.receding_obs_encoder, "native_vision", classify_vision=True)
            recorder.attach(native.obs_encoder, "conditioning_fused")
            recorder.attach(native.obs_encoder.prompt_with_obs_decoder, "lookup")
            recorder.attach(native.model, "diffusion_single_noise_prediction")
            sampler = UtilizationSampler(args.gpu)
            sampler.thread.start()
            iterator = iter(loader)
            for index in range(4):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                step_start = time.perf_counter()
                started = time.perf_counter()
                batch = next(iterator)
                data_seconds = time.perf_counter() - started
                prompt_indices = batch["obs"]["prompt"]["metadata"]["task_indices"].reshape(-1).tolist()
                query_indices = batch["metadata"]["task_idx"].reshape(-1).tolist()
                prompt_uid = str(dataset.replay_buffer.meta["episode_uids"][dataset.sampler.task_to_episode_idxs[prompt_indices[0]]])
                query_uids = [str(dataset.replay_buffer.meta["episode_uids"][dataset.sampler.task_to_episode_idxs[item]])
                              for item in query_indices]
                if len(query_indices) != 100 or len(prompt_indices) != 1 or prompt_uid in query_uids:
                    raise RuntimeError("Real batch violates native full batch100 and R1 distinct prompt/query UID")
                started = time.perf_counter()
                batch = send_to_device(batch, native.device, non_blocking=True)
                torch.cuda.synchronize()
                h2d_seconds = time.perf_counter() - started
                with accelerator.accumulate(policy):
                    started = time.perf_counter()
                    loss = policy(batch)
                    torch.cuda.synchronize()
                    forward_seconds = time.perf_counter() - started
                    module_events = recorder.read()
                    if sum(item["phase"] == "diffusion_single_noise_prediction" for item in module_events) != 1:
                        raise RuntimeError("Native training must make one diffusion predictor call")
                    started = time.perf_counter()
                    accelerator.backward(loss)
                    torch.cuda.synchronize()
                    backward_seconds = time.perf_counter() - started
                    started = time.perf_counter()
                    grad_norm = accelerator.clip_grad_norm_(policy.parameters(), cfg.training.clip_grad_norm)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    torch.cuda.synchronize()
                    optimizer_seconds = time.perf_counter() - started
                started = time.perf_counter()
                if ema is not None:
                    ema.step(native.parameters())
                torch.cuda.synchronize()
                ema_seconds = time.perf_counter() - started
                step_end = time.perf_counter()
                if not torch.isfinite(loss) or not torch.isfinite(grad_norm):
                    raise RuntimeError("Nonfinite native loss or gradient norm")
                row = dict(index=index, warmup=index == 0, loss=float(loss),
                           total_seconds=step_end-step_start, dataloader_wait_fused_seconds=data_seconds,
                           h2d_seconds=h2d_seconds, forward_seconds=forward_seconds,
                           backward_seconds=backward_seconds, clip_optimizer_scheduler_zero_seconds=optimizer_seconds,
                           ema_seconds=ema_seconds, forward_modules=module_events,
                           peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                           peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
                           task_name=batch["metadata"]["task_name"], prompt_episode_uid=prompt_uid,
                           query_episode_uids=sorted(set(query_uids)), query_count=100,
                           utilization_samples=[item for item in sampler.samples
                                                if step_start <= item["wall_clock"] <= step_end])
                report["steps"].append(row)
                report.update(status="profiling", optimizer_updates=index + 1)
                write_json(report_path, report)
                print(json.dumps(row, allow_nan=False), flush=True)
                del batch, loss
            del iterator, loader
        report.update(status="complete", finished_utc=datetime.now(timezone.utc).isoformat(),
                      measured_optimizer_steps=3, warmup_optimizer_steps=1,
                      limitation="Different real native task batches; no fixed-task average, no rollout, no DDP communication, no task-success claim. CUDA module times are nested inclusive event durations and cannot be summed with forward wall time.")
        optimizer_step_counts = sorted({int(value["step"]) for value in optimizer.state.values()
                                        if "step" in value})
        if optimizer_step_counts != [4]:
            raise RuntimeError("Native optimizer state does not confirm exactly four updates")
        report["optimizer_state_step_counts"] = optimizer_step_counts
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        if sampler is not None:
            sampler.stop.set()
            sampler.thread.join()
        if recorder is not None:
            recorder.close()
        write_json(report_path, report)


if __name__ == "__main__":
    main()
