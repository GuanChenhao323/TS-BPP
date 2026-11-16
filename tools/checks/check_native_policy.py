"""Read-only native BPP checkpoint/batch smoke; no fitting, rollout or cache.

Use only a known project checkpoint. The checkpoint normalizer is restored, not
fitted to this smoke dataset. Numbers here are interface diagnostics, not metrics.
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
import random
import subprocess
import time
import xml.etree.ElementTree as ET


def idle_gpu(index, *, allow_self=False):
    # Include graphics and compute processes. Native imports leave 4 MiB on
    # this host before NVML lists a PID; allow at most 8 MiB only with no listed
    # process and zero utilization. Any foreign process still blocks the check.
    gpu = ET.fromstring(subprocess.check_output([
        "nvidia-smi", "-i", str(index), "-q", "-x"], text=True)).find("gpu")
    uuid = gpu.findtext("uuid")
    memory = int(gpu.findtext("fb_memory_usage/used").split()[0])
    utilization = int(gpu.findtext("utilization/gpu_util").split()[0])
    pids = sorted({int(p.findtext("pid")) for p in gpu.findall("processes/process_info")})
    own_context = allow_self and pids == [os.getpid()]
    if (pids and not own_context) or (not own_context and (memory > 8 or utilization != 0)):
        raise RuntimeError(f"Requested physical GPU is occupied: pids={pids}, memory={memory} MiB")
    return dict(physical_gpu=index, uuid=uuid, memory_used_mib=int(memory),
                utilization_percent=int(utilization), pids=pids, self_pid=os.getpid(),
                max_idle_driver_memory_mib=8, checked_utc=utc_now())


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-provenance", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.gpu < 0 or args.report.exists():
        raise ValueError("Require one physical GPU and a new report path")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["WANDB_MODE"] = "offline"
    report = dict(status="starting", started_utc=utc_now(), command=sys.argv,
                  checkpoint=str(args.checkpoint), checkpoint_provenance=args.checkpoint_provenance,
                  manifest=str(args.manifest), fitting=False, rollout_tested=False)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("x") as stream:
        json.dump(report, stream, indent=2)
    dataset = None
    try:
        # Check before importing native libraries: some initialize their own CUDA
        # context even while constructing an otherwise CPU-resident model.
        report["gpu_before_import"] = idle_gpu(args.gpu)
        import dill
        import hydra
        import numpy as np
        from omegaconf import OmegaConf
        import torch
        from tsbpp.canonical_libero_dataset import CanonicalLiberoDataset
        from behavior_prompting.common.pytorch_util import dict_apply
        from behavior_prompting.train_network.utils.prompt_util import collate_prompts

        torch.set_num_threads(4)
        torch.manual_seed(0)
        np.random.seed(0)
        random.seed(0)
        OmegaConf.register_new_resolver("eval", eval, replace=True)
        digest = hashlib.sha256()
        with args.checkpoint.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        payload = torch.load(args.checkpoint, map_location="cpu", pickle_module=dill)
        cfg = payload["cfg"]
        # Preserve the native initialization path; pretrained vision files must
        # already be in the existing offline HF cache. No model config overrides.
        policy = hydra.utils.instantiate(cfg.model)
        loaded = policy.load_state_dict(payload["state_dicts"]["model"], strict=True)
        del payload
        record = json.loads(args.manifest.read_text())
        if record["split"] != "train":
            raise ValueError("Interface smoke must use a train task, not held-out test data")
        shape = cfg.shape_meta
        forbidden_cache = args.report.parent / (args.report.stem + ".forbidden-cache")
        dataset = CanonicalLiberoDataset(
            manifest_paths=[args.manifest], task_uids=[record["task_uid"]],
            role="train", train_episode_uids=None, shape_meta=shape,
            sample_type="task", action_padding=True,
            dataset_name="native_policy_interface_smoke", cache_dir=str(forbidden_cache))
        batch = collate_prompts([dataset[0]])
        report["gpu_before_inference"] = idle_gpu(args.gpu, allow_self=True)
        policy.eval().to("cuda:0")
        batch = dict_apply(batch, lambda x: x.to("cuda:0") if torch.is_tensor(x) else x)
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            loss = policy.compute_loss(batch)
            prediction = policy.predict_action(batch["obs"])["action"]
        torch.cuda.synchronize()
        if not torch.isfinite(loss).all() or not torch.isfinite(prediction).all():
            raise ValueError("Native forward produced nonfinite outputs")
        if forbidden_cache.exists():
            raise RuntimeError("Unexpected replay cache creation")
        report.update(status="success", checkpoint_sha256=digest.hexdigest(),
                      checkpoint_bytes=args.checkpoint.stat().st_size,
                      checkpoint_task=str(cfg.task.name), task_uid=record["task_uid"],
                      torch=torch.__version__, python=sys.version.split()[0], seed=0,
                      policy_class=type(policy).__module__ + "." + type(policy).__name__,
                      strict_missing_keys=loaded.missing_keys, strict_unexpected_keys=loaded.unexpected_keys,
                      model_config_overrides=[], hub_offline=True, precision="bf16 autocast; fp32 weights",
                      input_action_shape=list(batch["action"].shape),
                      prediction_shape=list(prediction.shape), loss_diagnostic_only=float(loss),
                      forward_seconds=time.monotonic() - started,
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved(), cache_created=False,
                      native_time_convention_unchanged=True, finished_utc=utc_now())
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}", finished_utc=utc_now())
        raise
    finally:
        if dataset is not None:
            dataset.replay_buffer.close()
        args.report.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
