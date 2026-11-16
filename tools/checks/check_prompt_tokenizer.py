"""Bounded real-checkpoint/tokenizer engineering smoke; no fitting or labels.

Use only the audited Gen TRAIN demo named in --alignment-report. This reads a
short tail using obs[k-1] for action[k], k>=1, plus the REAL stored last obs.
Times are explicitly derived from saved simulator state times/control frequency:
the source observations do not have native timestamps. The last observation is
not a success label or a claim of exact simulator-state reconstruction.
"""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_root), str(_root / "implementation")]


import argparse
from contextlib import nullcontext
import hashlib
import json
import os
import random
import time

from tools.checks.check_native_policy import idle_gpu, utc_now


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def state_sha256(module):
    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        digest.update(name.encode())
        digest.update(str((tuple(tensor.shape), tensor.dtype)).encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--expected-checkpoint-sha256", required=True)
    parser.add_argument("--checkpoint-provenance", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--demo", required=True)
    parser.add_argument("--alignment-report", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.gpu < 0 or args.report.exists():
        raise ValueError("Require a physical GPU index and a new report path")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["WANDB_MODE"] = "offline"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    report = dict(status="starting", started_utc=utc_now(), command=sys.argv,
                  engineering_smoke_only=True, fitting=False, optimizer_steps=0,
                  labels_generated=False, rollout_tested=False, cache_created=False,
                  test_arrays_accessed=False, checkpoint=str(args.checkpoint),
                  checkpoint_provenance=args.checkpoint_provenance, manifest=str(args.manifest),
                  alignment_report=str(args.alignment_report), script_sha256=sha256(__file__))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("x") as stream:
        json.dump(report, stream, indent=2)
    replay = None
    try:
        report["gpu_before_import"] = idle_gpu(args.gpu)
        import dill
        import h5py
        import hydra
        import numpy as np
        from omegaconf import OmegaConf
        import torch
        from behavior_prompting.train_network.dataset.libero_replay_image_dataset import _receding_rgb_numpy_thwc_to_float_chw
        from tsbpp.canonical_libero_dataset import replay_options_from_shape_meta
        from tsbpp.hdf5_replay import Hdf5ReplayView, episode_refs_from_manifests
        from tsbpp.prompt_tokenizer import LocalPromptTokenizer
        import tsbpp.prompt_tokenizer as tokenizer_source
        import behavior_prompting.train_network.model.vision.transformer_obs_encoder as native_source

        torch.set_num_threads(4)
        torch.manual_seed(0)
        np.random.seed(0)
        random.seed(0)
        OmegaConf.register_new_resolver("eval", eval, replace=True)
        checkpoint_hash = sha256(args.checkpoint)
        if checkpoint_hash != args.expected_checkpoint_sha256:
            raise ValueError("Checkpoint SHA256 disagrees with the explicit approved artifact")
        record = json.loads(args.manifest.read_text())
        if record["split"] != "train":
            raise ValueError("Use a canonical TRAIN task, never a held-out test task")
        refs = [ref for ref in episode_refs_from_manifests([args.manifest])
                if ref.demo_key == args.demo and ref.role == "train"]
        if len(refs) != 1:
            raise ValueError("Exactly one explicit retained TRAIN demonstration is required")
        ref = refs[0]
        source = Path(ref.path)
        source_stat = (source.stat().st_size, source.stat().st_mtime_ns)
        canonical_hash = sha256(source)
        if canonical_hash != record["canonical"]["sha256"]:
            raise ValueError("Canonical SHA256 disagrees with the verified acquisition manifest")
        alignment = json.loads(args.alignment_report.read_text())
        if (Path(alignment["source_path"]).resolve() != source.resolve()
                or alignment["demo"] != args.demo
                or alignment["input_contract"]["demo_length"] != ref.length):
            raise ValueError("The alignment evidence must name this exact source and demonstration")
        hz = float(alignment["input_contract"]["control_hz"])
        if not np.isfinite(hz) or hz <= 0:
            raise ValueError("Audited control frequency must be finite and positive")
        with h5py.File(source, "r") as file:
            demo = file[f"data/{args.demo}"]
            states = demo["states"][:]
            joints = demo["obs/joint_states"][:]
            if states.shape[0] != ref.length or not np.allclose(np.diff(states[:, 0]), 1 / hz, atol=1e-8, rtol=0):
                raise ValueError("Saved state times disagree with audited control frequency")
            if not np.array_equal(joints[:-1], states[1:, 1:8]):
                raise ValueError("Exact previously audited Panda joint index relation no longer holds")
            raw_shapes = {key: list(demo[key].shape) for key in
                          ("actions", "obs/ee_pos", "obs/ee_ori", "obs/gripper_states",
                           "obs/agentview_rgb", "obs/eye_in_hand_rgb")}

        payload = torch.load(args.checkpoint, map_location="cpu", pickle_module=dill)
        cfg = payload["cfg"]
        # Keep the original pretrained=True instantiation and offline existing
        # cache. Restore project checkpoint values strictly before sharing them.
        policy = hydra.utils.instantiate(cfg.model)
        loaded = policy.load_state_dict(payload["state_dicts"]["model"], strict=True)
        del payload
        policy.eval()
        shared = policy.obs_encoder.obs_encoder.prompt_obs_encoder
        if not shared.pretrained:
            raise ValueError("This smoke requires the checkpoint's original pretrained visual configuration")
        before = state_sha256(shared)
        tokenizer = LocalPromptTokenizer(shared, cfg.shape_meta, region_grid=(4, 4)).eval()
        if state_sha256(shared) != before:
            raise ValueError("Tokenizer construction changed shared checkpoint weights")
        ca = tokenizer.chunk_n_actions
        if not 1 <= ca <= 32 or ref.length < ca + 2:
            raise ValueError("Need a bounded complete+partial tail with <=32 actions per native chunk")
        # Two real chunks (Ca actions, then one action), followed by one explicit
        # invalid chunk. k=0 is excluded. The terminal is always real obs[T-1].
        first_action = ref.length - (ca + 1)
        action_indices = np.arange(first_action, ref.length)
        obs_indices = np.asarray([first_action - 1, ref.length - 2, ref.length - 1])
        replay = Hdf5ReplayView(refs, roles=["train"], **replay_options_from_shape_meta(cfg.shape_meta, 1))
        action_key = "action" if cfg.shape_meta["action"]["rep"] == "delta" else "abs_action"
        observations = {}
        frame_hashes = {}
        for key in tokenizer.obs_keys:
            values = replay[key][obs_indices]
            frame_hashes[key] = hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()
            if key in tokenizer.rgb_keys:
                values = _receding_rgb_numpy_thwc_to_float_chw(values)
            observations[key] = torch.from_numpy(np.asarray(values).copy())
        prompt_normalizer = policy.normalizer.get_prompt_normalizer()
        observations = prompt_normalizer.normalize(observations)
        action_values = prompt_normalizer["action"].normalize(torch.from_numpy(replay[action_key][action_indices]))
        actions = torch.full((3, ca, tokenizer.action_dim), float("nan"))
        valid = torch.zeros(3, ca, dtype=torch.bool)
        actions[0], actions[1, 0] = action_values[:ca], action_values[-1]
        valid[0], valid[1, 0] = True, True
        times = torch.full((3, ca), float("nan"), dtype=torch.float64)
        times[0] = torch.from_numpy(states[action_indices[:ca], 0].copy())
        times[1, 0] = float(states[-1, 0])
        inputs = {
            "chunk_obs": {key: torch.stack((value[0], value[1], torch.full_like(value[0], float("nan"))))
                          for key, value in observations.items()},
            "actions": actions, "action_valid": valid,
            "chunk_valid": torch.tensor([True, True, False]),
            "obs_times": {key: torch.tensor([states[first_action, 0], states[-1, 0], float("nan")],
                                            dtype=torch.float64) for key in tokenizer.obs_keys},
            "action_times": times,
            "terminal_obs": {key: value[-1] for key, value in observations.items()},
            "terminal_time": torch.tensor(states[-1, 0] + 1 / hz, dtype=torch.float64),
        }
        report["gpu_before_inference"] = idle_gpu(args.gpu, allow_self=True)
        tokenizer.to("cuda:0")
        def device_copy(value):
            return {key: device_copy(item) for key, item in value.items()} if isinstance(value, dict) else value.to("cuda:0")
        inputs = device_copy(inputs)
        observations = device_copy(observations)
        torch.cuda.reset_peak_memory_stats()
        started = time.monotonic()
        cls_results = {}
        with torch.inference_mode():
            for precision in ("fp32", "bf16_autocast"):
                context = nullcontext() if precision == "fp32" else torch.autocast("cuda", dtype=torch.bfloat16)
                with context:
                    cls_results[precision] = {}
                    for key in tokenizer.rgb_keys:
                        frames = observations[key]
                        native, _ = shared({key: frames.unsqueeze(0)}, rgb_keys=[key], low_dim_keys=[], is_prompt=True)
                        expected = native[0, :, 0]
                        actual = tokenizer.encode_camera(key, frames)[:, 0]
                        exact = torch.equal(actual, expected)
                        close = torch.allclose(actual.float(), expected.float(), atol=1e-6, rtol=1e-5)
                        cls_results[precision][key] = dict(shape=list(actual.shape), dtype=str(actual.dtype),
                            bitwise_equal=exact, max_abs_error=float((actual.float() - expected.float()).abs().max()),
                            atol=1e-6, rtol=1e-5, within_tolerance=bool(close))
                        if not close:
                            raise ValueError(f"CLS disagrees with native checkpoint encoder: {precision}/{key}")
            result = tokenizer(**inputs)
            all_indices = torch.cat(result.action_indices)
            if not torch.equal(all_indices[all_indices >= 0], torch.arange(ca + 1, device="cuda:0")):
                raise ValueError("Valid action-token indices do not cover the exact retained actions")
            if not all(torch.isfinite(chunk).all() for chunk in result.chunks):
                raise ValueError("Invalid masked payload contaminated output tokens")
            if (result.terminal_chunk_index != len(result.chunks) - 1
                    or (result.action_indices[-1] != -1).any()
                    or not (result.token_times[-1] == inputs["terminal_time"]).all()):
                raise ValueError("Terminal must be a separate observation-only chunk with its explicit time")
            expected_times = times[valid].to("cuda:0")
            if not torch.equal(result.action_times, expected_times):
                raise ValueError("Action times were changed")
            altered = {**inputs, "actions": inputs["actions"].clone(),
                       "chunk_obs": {key: value.clone() for key, value in inputs["chunk_obs"].items()}}
            altered["actions"][~valid.to("cuda:0")] = 12345.
            for values in altered["chunk_obs"].values():
                values[2] = 54321.
            other = tokenizer(**altered)
            if not all(torch.equal(a, b) for a, b in zip(result.chunks, other.chunks)):
                raise ValueError("Changing invalid padding changed emitted tokens")
        torch.cuda.synchronize()
        if state_sha256(shared) != before:
            raise ValueError("Shared visual checkpoint state changed during inference")
        if (source.stat().st_size, source.stat().st_mtime_ns) != source_stat:
            raise ValueError("Read-only source size/mtime changed")
        report.update(status="success", finished_utc=utc_now(), torch=torch.__version__,
            python=sys.version.split()[0], seed=0, hub_offline=True,
            checkpoint_sha256=checkpoint_hash, checkpoint_bytes=args.checkpoint.stat().st_size,
            checkpoint_task=str(cfg.task.name), canonical_sha256=canonical_hash,
            manifest_sha256=sha256(args.manifest), alignment_report_sha256=sha256(args.alignment_report),
            task_uid=ref.task_uid, episode_uid=ref.episode_uid, role=ref.role, demo_length=ref.length,
            model_config_overrides=[], model_config_sha256=hashlib.sha256(OmegaConf.to_yaml(cfg.model, resolve=True).encode()).hexdigest(),
            strict_missing_keys=loaded.missing_keys, strict_unexpected_keys=loaded.unexpected_keys,
            vision_model_name=shared.model_name, pretrained_config=True, visual_checkpoint_state_sha256=before,
            shared_visual_parameters_unchanged=True, new_tokenizer_projection_weights="random_seed_0_unoptimized",
            tokenizer_source_sha256=sha256(tokenizer_source.__file__), native_encoder_source_sha256=sha256(native_source.__file__),
            cls_comparisons=cls_results, raw_field_shapes=raw_shapes,
            normalized_observation_shapes={key: list(value.shape) for key, value in observations.items()},
            action_input_shape=list(actions.shape), action_source_indices=action_indices.tolist(),
            chunk_observation_source_indices=obs_indices[:2].tolist(), terminal_observation_source_index=int(obs_indices[-1]),
            source_frame_hashes_before_image_preprocessing=frame_hashes,
            time_contract=dict(kind="derived_control_time_not_native_observation_timestamp", control_hz=hz,
                rule="obs[k-1] at saved states[k,0] precedes actions[k], k>=1; final stored obs[T-1] at states[T-1,0]+1/control_hz",
                action_times=result.action_times.cpu().tolist(), terminal_time=float(inputs["terminal_time"]),
                saved_native_sidecar_exists=False, terminal_success="unknown", global_dataset_time_contract_verified=False),
            output_chunk_shapes=[list(chunk.shape) for chunk in result.chunks],
            output_source_chunk_indices=result.source_chunk_indices.cpu().tolist(),
            terminal_chunk_index=result.terminal_chunk_index, terminal_has_action=False,
            invalid_payload_change_bitwise_invariant=True, source_size_mtime_unchanged=True,
            forward_seconds=time.monotonic() - started, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),
            limitations=["One audited Gen TRAIN demo and a bounded tail only; no dataset-wide timing or performance claim",
                         "New tokenizer projections are random, not trained; this does not validate TS-BPP policy quality",
                         "Native observation timestamps are absent; control times are explicitly derived",
                         "Real stored final observation is used, but success/exact simulator terminal state are not established"])
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}", finished_utc=utc_now())
        raise
    finally:
        if replay is not None:
            replay.close()
        args.report.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
