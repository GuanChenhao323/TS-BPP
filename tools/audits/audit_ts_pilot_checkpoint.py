"""Strict CPU model/optimizer loading audit for the completed original-data P pilot.

This does not resume training, execute inference, test EMA, or change calibration.
The checkpoint is trusted only after its recorded SHA256 and provenance match.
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


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    args = parser.parse_args()
    if not args.out.is_dir() or (args.out / "report.json").exists():
        raise ValueError("Require a fresh precreated output directory")
    report = json.loads((args.run / "report.json").read_text())
    checkpoint_path = args.run / "checkpoint.pt"
    checkpoint_sha = sha(checkpoint_path)
    if (checkpoint_sha != args.checkpoint_sha256
            or checkpoint_sha != report["checkpoint_sha256"]
            or report["status"] != "completed_diagnostic"
            or report["optimizer_steps"] != 100
            or report["supervision_mode"] != "privileged_diagnostic"
            or report["effects_trained"] or report["invariance_trained"]
            or report["runtime_calibrated"] or report["ema_used"]):
        raise ValueError("Require the recorded completed effect-zero P pilot")
    if any(sha(path) != expected for path, expected in report["code_sha256"].items()):
        raise ValueError("Training module source changed before load audit")
    losses_path = args.run / "losses.jsonl"
    if sha(losses_path) != "3a63c1f445df067e9a16a042bb8bf07c9a65b6f6589dccc30b8329c371a1145c":
        raise ValueError("Recorded diagnostic gradient evidence changed")
    rows = [json.loads(line) for line in losses_path.read_text().splitlines()]
    if [row["optimizer_step"] for row in rows] != list(range(1, 101)):
        raise ValueError("Require the complete 100-update diagnostic evidence")
    normalizer = Path(report["normalizer_path"])
    if sha(normalizer) != report["normalizer_sha256"]:
        raise ValueError("Recorded TRAIN normalizer changed")
    config = Path(report["libero_config_path"])
    if sha(config / "config.yaml") != report["libero_config_sha256"]:
        raise ValueError("Recorded native LIBERO config changed")
    os.environ.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1",
                      LIBERO_CONFIG_PATH=str(config))
    import hydra
    import numpy as np
    import torch
    from omegaconf import OmegaConf
    from tsbpp.belief import BeliefConfig
    from tsbpp.formal_training_protocol import load_official_protocol
    from tsbpp.structured_factory import build_structured_encoder
    from tsbpp.structured_training import JointLossWeights, JointStructuredDiffusionPolicy
    imported_sources = {}
    for module_name, module in tuple(sys.modules.items()):
        # The training receipt lists top-level TS Python files, not vendored
        # dependency files. This audit does not claim vendor-source attestation.
        if module_name == "tsbpp" or (module_name.startswith("tsbpp.")
                                     and module_name.count(".") == 1 and module_name != "tsbpp.vendor"):
            path = str(Path(module.__file__).resolve())
            if path not in report["code_sha256"] or sha(path) != report["code_sha256"][path]:
                raise ValueError("Imported TS module does not match training receipt: " + module_name)
            imported_sources[module_name] = path
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    cfg = load_official_protocol("/home/guanchenhao/BPP", "chain").cfg
    native = hydra.utils.instantiate(cfg.model.obs_encoder)
    encoder = build_structured_encoder(native, structure_config=dict(
        gradient_checkpointing=True, state_window_mode="nearest_observed",
        state_max_distance_seconds=1.0))
    runtime = BeliefConfig(min_quality=1.0, min_locator_probability=1.0,
        max_locator_entropy=0.0, min_completion_support=1.0, min_candidate_mass=1e-6,
        max_uncertain_steps=10, max_attempt_steps=100,
        max_elapsed_observations=1000, retry_budget=0)
    params = OmegaConf.to_container(cfg.model, resolve=True)
    for key in ("_target_", "shape_meta", "noise_scheduler", "obs_encoder"):
        params.pop(key)
    policy = JointStructuredDiffusionPolicy(shape_meta=cfg.shape_meta,
        noise_scheduler=hydra.utils.instantiate(cfg.model.noise_scheduler),
        obs_encoder=encoder, runtime_config=runtime,
        supervision_mode="privileged_diagnostic",
        loss_weights=JointLossWeights(match=0., invariance=0.), **params)
    policy.set_normalizer(pickle.loads(normalizer.read_bytes()))
    policy.eval()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", mmap=True, weights_only=False)
    if checkpoint["optimizer_step"] != 100:
        raise ValueError("Checkpoint update count differs from its completion receipt")
    saved = checkpoint["provenance"]
    for key in ("code_sha256", "trainer_sha256", "inputs", "normalizer_sha256",
                "time_contract_sha256", "model_parameter_count", "supervision_mode"):
        if saved[key] != report[key]:
            raise ValueError("Checkpoint provenance differs from completion receipt: " + key)
    policy.load_state_dict(checkpoint["model"], strict=True)
    if sum(p.numel() for p in policy.parameters()) != report["model_parameter_count"]:
        raise ValueError("Loaded model parameter count differs from the training receipt")
    for name, value in policy.state_dict().items():
        if (value.is_floating_point() or value.is_complex()) and not torch.isfinite(value).all():
            raise ValueError("Nonfinite loaded model tensor: " + name)
    optimizer = policy.get_optimizer(lr=5e-5, weight_decay=1e-6, betas=(.95, .999))
    optimizer.load_state_dict(checkpoint["optimizer"])
    owned = [p for group in optimizer.param_groups for p in group["params"]]
    expected = {id(p) for p in policy.parameters() if p.requires_grad}
    if len(owned) != len({id(p) for p in owned}) or not expected.issubset({id(p) for p in owned}):
        raise ValueError("Loaded optimizer misses or duplicates trainable parameters")
    names = {id(p): name for name, p in policy.named_parameters()}
    states_by_module = {}
    for parameter, state in optimizer.state.items():
        name = names[id(parameter)]
        for key in ("exp_avg", "exp_avg_sq"):
            if state[key].shape != parameter.shape or not torch.isfinite(state[key]).all():
                raise ValueError("Invalid optimizer moment for " + name + ": " + key)
        if (state["exp_avg_sq"] < 0).any():
            raise ValueError("Negative optimizer second moment for " + name)
        step = float(state["step"])
        if not np.isfinite(step) or not step.is_integer() or not 0 < step <= 100:
            raise ValueError("Invalid optimizer update count for " + name)
        module = ".".join(name.split(".")[:2]) if name.startswith("obs_encoder.") else name.split(".")[0]
        states_by_module[module] = states_by_module.get(module, 0) + 1
    required_states = {name: max(row["gradient_groups"][name]["nonzero"] for row in rows)
                       for name in rows[0]["gradient_groups"]}
    for module, minimum in required_states.items():
        if states_by_module.get(module, 0) < minimum:
            raise ValueError("Optimizer lacks states required by recorded gradients: " + module)
    torch.Generator(device="cpu").set_state(checkpoint["torch_rng_state"])
    np.random.RandomState().set_state(checkpoint["numpy_rng_state"])
    result = dict(status="strict_model_optimizer_load_verified",
        created_utc=datetime.now(timezone.utc).isoformat(), checkpoint=str(checkpoint_path),
        checkpoint_sha256=checkpoint_sha, optimizer_step=100,
        model_parameter_count=report["model_parameter_count"],
        model_state_tensors=len(policy.state_dict()), optimizer_state_tensors=len(optimizer.state),
        optimizer_states_by_module=states_by_module, cpu_numpy_rng_format_verified=True,
        imported_receipt_modules=imported_sources, required_optimizer_states_by_module=required_states,
        vendor_source_attestation_performed=False,
        cuda_rng_replay_tested=False, fixed_input_outputs_tested=False, ema_tested=False,
        training_resumed=False, inference_or_rollout_performed=False,
        source_sha256=sha(__file__),
        scope="Strict native model and optimizer loading; not full E7 checkpoint acceptance or task success")
    (args.out / "report.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
