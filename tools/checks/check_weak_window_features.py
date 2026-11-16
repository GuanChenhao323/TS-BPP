"""One pinned real TRAIN engineering smoke of the frozen feature frontend.

Uses the exact frontend CLI, then compares its CLS path with the native BPP
encoder using the SAME cached generic model instance. No policy weights/fitting.
"""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_root), str(_root / "implementation")]

import argparse
import hashlib
import json
import os
import resource
import subprocess
import threading
import time
import traceback
from unittest.mock import patch

from tools.checks.check_native_policy import idle_gpu, utc_now


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--expected-plan-sha256", required=True)
    parser.add_argument("--time-sidecar", type=Path, required=True)
    parser.add_argument("--expected-time-sidecar-sha256", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--bpp-root", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    args = parser.parse_args()
    if args.out_dir.exists() or args.report.exists():
        raise FileExistsError("Smoke output and report must be new")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["WANDB_MODE"] = "disabled"
    report = {"status": "starting", "started_utc": utc_now(), "command": sys.argv,
              "python": sys.executable, "engineering_smoke_only": True,
              "optimizer_steps": 0, "policy_checkpoint_loaded": False,
              "completion_labels_generated": False, "formal_training_quality_verified": False,
              "environment": {key: os.environ.get(key) for key in ("CUDA_VISIBLE_DEVICES", "LIBERO_CONFIG_PATH",
                  "HF_HOME", "XDG_CACHE_HOME", "TORCH_HOME", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE",
                  "PYTHONPATH", "LD_LIBRARY_PATH")},
              "tool_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    with args.report.open("x") as stream:
        json.dump(report, stream, indent=2)
    started, samples, stop = time.perf_counter(), [], threading.Event()
    monitor = None
    try:
        report["gpu_before_import"] = idle_gpu(args.gpu)
        report["pmon_before_import"] = subprocess.check_output(["nvidia-smi", "pmon", "-i", str(args.gpu), "-c", "1"], text=True)
        sys.path.insert(0, str(args.bpp_root))
        import torch
        import timm
        import h5py
        import numpy as np
        from omegaconf import OmegaConf
        import tools.data.extract_weak_window_features as frontend
        from tools.checks.check_prompt_tokenizer import state_sha256
        torch.set_num_threads(4)
        torch.manual_seed(0)
        np.random.seed(0)
        report["torch"], report["torch_cuda"] = torch.__version__, torch.version.cuda
        report["frontend_sha256"] = frontend.sha256_file(frontend.__file__)
        rows = frontend.load_fixed_train_sources(args.plan, args.expected_plan_sha256,
                                                  args.time_sidecar, args.expected_time_sidecar_sha256)
        if (len(rows) != 1 or rows[0]["episode"]["demo_key"] != "demo_33"
                or rows[0]["episode"]["length"] != 79
                or Path(rows[0]["task"]["canonical_path"]).name != "turn_on_the_stove_demo.hdf5"):
            raise ValueError("This smoke is pinned to the reviewed 79-frame stove TRAIN demo_33")
        row = rows[0]
        report["source"] = {"episode": row["episode"], "task": row["task"],
                            "stat_before": frontend.source_stat(row["task"]["canonical_path"])}
        report["canonical_sha256_observed"] = frontend.sha256_file(row["task"]["canonical_path"])
        if report["canonical_sha256_observed"] != row["task"]["canonical_sha256_recorded"]:
            raise ValueError("Full source SHA mismatch before smoke")
        report["gpu_before_inference"] = idle_gpu(args.gpu)

        def sample_memory():
            while not stop.is_set():
                try:
                    value = subprocess.check_output(["nvidia-smi", "-i", str(args.gpu),
                        "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"], text=True)
                    memory, util = [int(item.strip()) for item in value.strip().split(",")]
                    samples.append({"elapsed_s": time.perf_counter() - started, "memory_mib": memory, "utilization_percent": util})
                except Exception as exc:
                    samples.append({"error_type": type(exc).__name__})
                stop.wait(0.5)
        monitor = threading.Thread(target=sample_memory, daemon=True)
        monitor.start()
        created = []
        original_encoder = frontend.NativeGenericVision
        def tracked_encoder(*values, **kwargs):
            model = original_encoder(*values, **kwargs)
            created.append(model)
            return model
        command = [str(Path(frontend.__file__).resolve()), "--plan", str(args.plan), "--expected-plan-sha256", args.expected_plan_sha256,
                   "--time-sidecar", str(args.time_sidecar), "--expected-time-sidecar-sha256", args.expected_time_sidecar_sha256,
                   "--out-dir", str(args.out_dir), "--bpp-root", str(args.bpp_root), "--window-radii", "2", "4", "8",
                   "--stride", "2", "--batch-frames", "8", "--device", "cuda"]
        report["frontend_command"] = [sys.executable] + command
        extraction_start = time.perf_counter()
        with patch.object(frontend, "NativeGenericVision", side_effect=tracked_encoder), patch.object(sys, "argv", command):
            frontend.main()
        torch.cuda.synchronize()
        report["extraction_wall_seconds"] = time.perf_counter() - extraction_start
        encoder = created[0]
        report["encoder"] = encoder.provenance
        before_state = state_sha256(encoder.model)
        from behavior_prompting.train_network.common.augmentation import ImageAugmentation
        from behavior_prompting.train_network.model.vision.transformer_obs_encoder import TransformerObsEncoder
        from behavior_prompting.train_network.dataset.libero_replay_image_dataset import _receding_rgb_numpy_thwc_to_float_chw
        shape = {"obs": {key: {"type": "rgb", "shape": [3, 224, 224]} for key in frontend.CAMERAS}}
        transforms = OmegaConf.load(args.bpp_root / "behavior_prompting/train_network/config/task/libero_defaults.yaml").eval_image_transforms.transforms
        augment = ImageAugmentation(shape, transforms)
        # Native ctor probes with CPU images. Reuse the exact generic model;
        # there is no second checkpoint load or differently initialized model.
        encoder.model.cpu()
        with patch.object(timm, "create_model", return_value=encoder.model):
            native = TransformerObsEncoder(shape, model_name=frontend.MODEL_NAME, n_emb=768,
                pretrained=True, frozen=True, global_pool="", share_rgb_model=True, use_vision_norm=True,
                concat_time_dimension=False, feature_aggregation="cls", eval_image_transforms=augment).eval().to("cuda")
        assert all(model is encoder.model for model in native.key_model_map.values())
        assert all(isinstance(layer, torch.nn.Identity) for layer in native.key_projection_map.values())
        indices = [0, 39, 78]
        with h5py.File(row["task"]["canonical_path"], "r") as file:
            raw = {key: file["data/demo_33/obs/" + key][indices] for key in frontend.CAMERAS}
        images = {key: torch.from_numpy(_receding_rgb_numpy_thwc_to_float_chw(value)).to("cuda")[:, None]
                  for key, value in raw.items()}
        with torch.inference_mode():
            expected, _ = native(images)
        comparisons = {}
        for i, key in enumerate(native.get_obs_names()):
            actual = encoder(raw[key], key)
            reference = expected[:, 0, i].float().cpu().numpy()
            comparisons[key] = {"raw_obs_indices": indices, "shape": list(actual.shape),
                                "bitwise_equal": bool(np.array_equal(actual, reference)),
                                "max_abs_error": float(np.max(np.abs(actual - reference))),
                                "atol": 1e-5, "rtol": 1e-5,
                                "within_tolerance": bool(np.allclose(actual, reference, atol=1e-5, rtol=1e-5))}
        report["native_cls_comparisons"] = comparisons
        report["native_cls_scope"] = "Same frozen generic model, real RGB and original native encoder; native eval crop on GPU, frontend crop currently on CPU"
        report["generic_model_state_sha256"] = before_state
        report["generic_model_state_unchanged"] = before_state == state_sha256(encoder.model)
        if not report["generic_model_state_unchanged"] or not all(item["within_tolerance"] for item in comparisons.values()):
            raise ValueError("Native CLS parity or unchanged-weight check failed; evidence preserved")
        manifest = json.loads((args.out_dir / "manifest.json").read_text())
        checks = []
        for name, expected_sha in manifest["sequence_metadata"].items():
            if frontend.sha256_file(args.out_dir / name) != expected_sha:
                raise ValueError("Output metadata SHA mismatch")
            sequence = frontend.load_window_sequence(args.out_dir / name)
            meta = json.loads((args.out_dir / name).read_text())
            if (sequence.success_evidence is not None or sequence.visibility.any()
                    or not all(np.isfinite(value).all() for value in sequence.features.values())):
                raise ValueError("Roundtrip changed unknown status or emitted invalid descriptors")
            checks.append({"metadata": name, "window_count": len(sequence.obs_intervals),
                           "channels": {key: list(value.shape) for key, value in sequence.features.items()},
                           "arrays_sha256": meta["arrays_sha256"], "visibility_status": meta["visibility_status"],
                           "success_evidence": sequence.success_evidence, "all_finite": True})
        report["npz_roundtrip"] = checks
        report["source"]["stat_after"] = frontend.source_stat(row["task"]["canonical_path"])
        report["source_unchanged"] = report["source"]["stat_before"] == report["source"]["stat_after"]
        if not report["source_unchanged"]:
            raise ValueError("Source changed during smoke")
        report["cuda_peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
        report["cuda_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        report["gpu_before_exit"] = idle_gpu(args.gpu, allow_self=True)
        report["status"] = "success"
    except Exception as exc:
        report["status"] = "failed_preserved"
        report["error"] = {"type": type(exc).__name__, "message": str(exc), "traceback": traceback.format_exc()}
    finally:
        stop.set()
        if monitor is not None:
            monitor.join(timeout=3)
        report["gpu_memory_samples"] = samples
        report["nvml_sampled_peak_memory_mib"] = max((item.get("memory_mib", 0) for item in samples), default=None)
        report["wall_seconds"] = time.perf_counter() - started
        report["process_peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report["finished_utc"] = utc_now()
        report["output_files"] = {path.name: {"bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                                  for path in args.out_dir.glob("*") if path.is_file()} if args.out_dir.exists() else {}
        report["output_total_bytes"] = sum(item["bytes"] for item in report["output_files"].values())
        args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(json.dumps({"status": report["status"], "report": str(args.report), "wall_seconds": report["wall_seconds"]}), flush=True)
    return 0 if report["status"] == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
