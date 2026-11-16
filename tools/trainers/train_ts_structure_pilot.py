"""Full-size TS-BPP structure/localization pretraining on two real TRAIN demos.

This is the separately authorized P diagnostic, not a LIBERO-Gen benchmark.
The original native action objective is retained. Historical grasp positives
are NEVER copied into attempt-effect targets. Quality/calibration, effects,
recovery, invariance, EMA and held-out success remain outside this pilot.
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
import time

from tools.checks.check_native_policy import idle_gpu


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def checked(path, expected):
    if sha(path) != expected:
        raise ValueError("Pinned source changed: " + str(path))
    return json.loads(Path(path).read_text())


def compile_structure_labels(refs):
    """Known current hold/goal only; no time-percent stages or unknown negatives.

    Each state window is the complete contiguous known-positive physical span.
    Boundary positives are the first reviewed stable evidence endpoints. Known
    negative boundaries come only from the interior of continuous known hold.
    All matching and possible ambiguity masking remain prediction-owned.
    """
    import numpy as np
    times = refs["observation_time"]
    windows, spans, classes = [], [], []
    for name in ("current_hold", "stable_goal"):
        mask = (refs[name + "_weight"] > 0) & (refs[name + "_target"] == 1)
        indices = np.flatnonzero(mask)
        if not len(indices) or not np.all(np.diff(indices) == 1):
            raise ValueError("Pilot requires one explicitly contiguous positive " + name)
        windows.append([float(times[indices[0]]), float(times[indices[-1]])])
        spans.append((int(indices[0]), int(indices[-1])))
        classes.append(mask)
    # The producer's stable event endpoint is a completion boundary, not every
    # later historical positive. Retain unknown boundaries elsewhere.
    endpoints = [spans[0][0], spans[1][0]]
    boundary_windows = [[float(times[i]) - .024, float(times[i]) + .024] for i in endpoints]
    boundary_targets, boundary_weights = [1., 1.], [1., 1.]
    start, end = spans[0]
    if end - start > 20:
        boundary_windows.append([float(times[start + 10]), float(times[end - 10])])
        boundary_targets.append(0.)
        boundary_weights.append(1.)
        # Balance the two explicit completion endpoints against the annotated
        # continuous-hold interior. No unlabeled background enters this count.
        negative_count = int(((times >= times[start + 10]) & (times <= times[end - 10])).sum())
        boundary_weights[:2] = [negative_count / 2.] * 2
    return dict(state_windows=windows, classes=classes, boundary_windows=boundary_windows,
                boundary_targets=boundary_targets, boundary_weights=boundary_weights,
                effect_status="unknown_without_attempt_bound_annotation")


class PilotSupervision:
    def __init__(self, reports, references, bundle_sha256, protocol_sha256):
        self.reports, self.references = reports, references
        self.labels = {uid: compile_structure_labels(value) for uid, value in references.items()}
        self.bundle_sha256, self.protocol_sha256 = bundle_sha256, protocol_sha256

    def __call__(self, request):
        import torch
        from tsbpp.structured_supervision import PrivilegedObservationProvenance, TrustedWindowSupervision
        if request.role != "train":
            raise ValueError("This diagnostic provider is TRAIN-only")
        source = self.reports[request.prompt_uid]
        annotation = self.labels[request.prompt_uid]
        targets = torch.zeros(len(request.query_uids), 2)
        weights = torch.zeros(len(request.query_uids))
        for row, (uid, index) in enumerate(zip(request.query_uids, request.observation_indices)):
            ref = self.references[uid]
            if index < 0 or index >= len(ref["obs_source_index"]):
                continue
            if int(ref["obs_source_index"][index]) != index:
                raise ValueError("Physical reference index identity changed")
            for kind, name in enumerate(("current_hold", "stable_goal")):
                if ref[name + "_weight"][index] > 0 and ref[name + "_target"][index] == 1:
                    if weights[row] > 0:
                        raise ValueError("Pilot physical state labels conflict")
                    targets[row, kind] = 1.
                    weights[row] = float(ref[name + "_weight"][index])
        provenance = PrivilegedObservationProvenance(
            request.prompt_uid, request.query_uids, source["source_sha256"],
            tuple(self.reports[uid]["source_sha256"] for uid in request.query_uids),
            self.bundle_sha256, request.time_contract_sha256,
            "A03-user-20261002-P-diagnostic", "train", "obs_after_action",
            physical_reference_sha256=self.bundle_sha256,
            annotation_protocol_sha256=self.protocol_sha256,
            diagnostic_id="original_data_structure_localization_pilot")
        return TrustedWindowSupervision(provenance,
            torch.tensor(request.query_windows, dtype=torch.float64),
            torch.tensor(annotation["state_windows"], dtype=torch.float64), torch.ones(2),
            torch.empty(0, 2, dtype=torch.float64), torch.empty(0), targets, weights,
            torch.empty(len(request.query_uids), 0), torch.empty(len(request.query_uids), 0),
            torch.tensor(annotation["boundary_windows"], dtype=torch.float64),
            torch.tensor(annotation["boundary_targets"]), torch.tensor(annotation["boundary_weights"]),
            transition_state_pairs=torch.empty(0, 2, dtype=torch.long))


def device_batch(value):
    import torch
    if isinstance(value, torch.Tensor):
        return value.cuda()
    if isinstance(value, dict):
        return {k: device_batch(v) for k, v in value.items()}
    if isinstance(value, list):
        return [device_batch(v) for v in value]
    if isinstance(value, tuple):
        return tuple(device_batch(v) for v in value)
    return value


def gradient_groups(policy):
    import torch
    groups = {}
    for name, parameter in policy.named_parameters():
        key = name.split(".")[0] if not name.startswith("obs_encoder.") else ".".join(name.split(".")[:2])
        item = groups.setdefault(key, dict(trainable=0, nonzero=0, finite=True))
        item["trainable"] += int(parameter.requires_grad)
        if parameter.grad is not None:
            item["finite"] &= bool(torch.isfinite(parameter.grad).all())
            item["nonzero"] += int(bool(parameter.grad.any()))
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--libero-config", type=Path, required=True)
    args = parser.parse_args()
    if args.steps < 1 or not args.out.is_dir() or (args.out / "report.json").exists():
        raise ValueError("Require positive steps and a fresh precreated run directory")
    gpu = idle_gpu(args.gpu)
    if not (args.libero_config / "config.yaml").is_file():
        raise ValueError("Require the existing native LIBERO configuration directory")
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu), HF_HUB_OFFLINE="1",
                      TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1",
                      LIBERO_CONFIG_PATH=str(args.libero_config))
    import h5py
    import hydra
    import numpy as np
    import torch
    from omegaconf import OmegaConf
    from tsbpp.belief import BeliefConfig
    from tsbpp.canonical_joint_batch import CanonicalJointBatchAdapter, QueryStart, ReviewedEpisodeClock
    from tsbpp.canonical_libero_dataset import CanonicalLiberoDataset
    from tsbpp.formal_training_protocol import load_official_protocol
    from tsbpp.structured_factory import build_structured_encoder
    from tsbpp.structured_training import JointStructuredDiffusionPolicy, JointLossWeights
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    np.random.seed(0)
    base = Path("/data/guanchenhao/ts_bpp")
    specs = [("original_success_cream_cheese_20261002_v1", "306c367523ae5f13b3a3b059b08ecd944dac68924e6df7ce874b8f3e448c7671"),
             ("original_success_cream_cheese_demo23_20261002_v1", "a7de650004fce6c45b315e4685918d98d51fa8a2d9fbcaf7c30a7b827fea0851")]
    reports, references, inputs = {}, {}, []
    for name, expected in specs:
        directory = base / "labels_privileged_diagnostic" / name
        report = checked(directory / "report.json", expected)
        if (report["split"] != "train" or report["approval_id"] != "A03-user-20261002-P-diagnostic"
                or report["label_source"] != "privileged_offline" or report["joint_mapping_max_abs_error"] != 0):
            raise ValueError("Physical reference source/approval/clock mismatch")
        path = directory / "references.npz"
        if sha(path) != report["outputs"]["references.npz"]:
            raise ValueError("Physical references changed")
        with np.load(path, allow_pickle=False) as values:
            references[report["episode_uid"]] = {k: values[k].copy() for k in values.files}
        reports[report["episode_uid"]] = report
        inputs.append(dict(report_path=str(directory / "report.json"), report_sha256=expected,
                           references_path=str(path), references_sha256=sha(path)))
    uids = list(reports)
    source = reports[uids[0]]
    manifest_path = Path(source["source_path"] + ".manifest.json")
    manifest = checked(manifest_path, source["source_manifest_sha256"])
    if any(r["source_path"] != source["source_path"] or r["source_sha256"] != source["source_sha256"] for r in reports.values()):
        raise ValueError("Pilot prompt/query task sources differ")
    if sha(source["source_path"]) != source["source_sha256"]:
        raise ValueError("Canonical HDF5 changed")
    contract = base / "audit/source_protocol_chain311_20261001_v1/manifest.json"
    contract_sha = "a851de0daedec09aec3cfa0f401ac972b9cce60be9ed4a374ae58c479239e9ef"
    checked(contract, contract_sha)
    annotation_protocol = dict(schema="P-structure-localization-pilot-1",
        approval_id="A03-user-20261002-P-diagnostic", state_labels="known current_hold and stable_goal positive spans",
        boundary_labels="first stable positive endpoint and continuous hold interior only",
        boundary_class_weights="known hold-interior count / two endpoint positives",
        unknowns="masked, never negative", effect_labels="none; attempt semantics not established",
        stage_inputs=False, quality="unknown, conservative runtime blocking",
        actor_conditioning="predicted_soft_stage_training", inference_conditioning="runtime_confidence_gated", seed=0)
    protocol_path = args.out / "annotation_protocol.json"
    protocol_path.write_text(json.dumps(annotation_protocol, indent=2) + "\n")
    bundle_path = args.out / "physical_reference_manifest.json"
    bundle_path.write_text(json.dumps(dict(inputs=inputs, annotation_protocol_sha256=sha(protocol_path)), indent=2) + "\n")
    supervision = PilotSupervision(reports, references, sha(bundle_path), sha(protocol_path))
    cfg = load_official_protocol("/home/guanchenhao/BPP", "chain").cfg
    dataset = CanonicalLiberoDataset(manifest_paths=[str(manifest_path)], task_uids=[manifest["task_uid"]],
        role="train", train_episode_uids=uids, expected_train_demos=2, expected_val_demos=5,
        shape_meta=cfg.shape_meta, sample_type="task", action_padding=True,
        dataset_name="TS_original_data_P_structure_pilot", use_cache=False,
        cache_dir=str(args.out / "forbidden_cache"), time_protocol="r1_post_action",
        causal_sidecar_manifest=str(contract), causal_sidecar_sha256=contract_sha)
    clocks = {}
    for ref in dataset.replay_buffer.episodes:
        index = dataset.replay_buffer.get_causal_indices(ref.episode_uid)
        with h5py.File(ref.path, "r") as handle:
            clock = handle[f"data/{ref.demo_key}/states"][:, 0]
        p = next(item for item in inputs if checked(item["report_path"], item["report_sha256"])["episode_uid"] == ref.episode_uid)
        clocks[ref.episode_uid] = ReviewedEpisodeClock(ref.episode_uid, contract_sha,
            index.source["source_hash"], p["report_sha256"], np.r_[clock[1:], clock[-1] + .05],
            clock, clock + .05, np.ones(ref.length, dtype=bool), index.action_has_stored_pre_obs.copy(),
            np.zeros(ref.length, dtype=bool))
    adapter = CanonicalJointBatchAdapter(dataset, clock_provider=clocks.__getitem__,
        model_version="TS-P-structure-pilot-seed0",
        supervision_mode="privileged_diagnostic", query_stride=12)
    native = hydra.utils.instantiate(cfg.model.obs_encoder)
    encoder = build_structured_encoder(native, structure_config=dict(gradient_checkpointing=True,
        state_window_mode="nearest_observed", state_max_distance_seconds=1.0))
    runtime = BeliefConfig(min_quality=1.0, min_locator_probability=1.0, max_locator_entropy=0.0,
        min_completion_support=1.0, min_candidate_mass=1e-6, max_uncertain_steps=10,
        max_attempt_steps=100, max_elapsed_observations=1000, retry_budget=0)
    params = OmegaConf.to_container(cfg.model, resolve=True)
    for key in ("_target_", "shape_meta", "noise_scheduler", "obs_encoder"):
        params.pop(key)
    policy = JointStructuredDiffusionPolicy(shape_meta=cfg.shape_meta,
        noise_scheduler=hydra.utils.instantiate(cfg.model.noise_scheduler), obs_encoder=encoder,
        runtime_config=runtime, supervision_mode="privileged_diagnostic",
        loss_supervision_provider=supervision,
        approved_sidecars={sha(bundle_path): "A03-user-20261002-P-diagnostic"},
        loss_weights=JointLossWeights(match=0., invariance=0.), **params)
    normalizer_path = base / "runs/bpp_r1_chain311_7epochs_seed0_20261001/normalizer.pkl"
    if sha(normalizer_path) != "0a09e2a84dee9542e77485d619c878c49ee28f7a23ab65f8982151ef44376605":
        raise ValueError("TRAIN normalizer changed")
    policy.set_normalizer(pickle.loads(normalizer_path.read_bytes()))
    policy.cuda().train()
    optimizer = policy.get_optimizer(lr=5e-5, weight_decay=1e-6, betas=(.95, .999))
    owned = [id(p) for group in optimizer.param_groups for p in group["params"]]
    expected = {id(p) for p in policy.parameters() if p.requires_grad}
    if len(owned) != len(set(owned)) or not expected.issubset(set(owned)):
        raise ValueError("Native optimizer misses or duplicates model parameters")
    report = dict(status="training", pid=os.getpid(), created_utc=datetime.now(timezone.utc).isoformat(),
        gpu=gpu, target_optimizer_steps=args.steps, optimizer_steps=0, seed=0,
        supervision_mode="privileged_diagnostic", benchmark_training=False, formal_ready=False,
        stage="joint soft-stage prompt/action diagnostic", inputs=inputs, time_contract_sha256=contract_sha,
        actor_conditioning="predicted_soft_stage_training", inference_conditioning="runtime_confidence_gated",
        normalizer_path=str(normalizer_path), normalizer_sha256=sha(normalizer_path), actor_checkpoint_loaded=False,
        libero_config_path=str(args.libero_config), libero_config_sha256=sha(args.libero_config / "config.yaml"),
        prompt_query_distinct=True, original_action_horizon=16, query_stride=12, unroll_steps=4,
        unknown_quality_retained=True, effects_trained=False, invariance_trained=False, recovery_trained=False,
        runtime_calibrated=False, validation_performed=False, ema_used=False,
        model_parameter_count=sum(p.numel() for p in policy.parameters()),
        code_sha256={str(p):sha(p) for p in sorted((Path(__file__).parents[2]/"implementation/tsbpp").glob("*.py"))},
        trainer_sha256=sha(__file__))
    def save_report():
        path = args.out / "report.json.tmp"
        path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        path.replace(args.out / "report.json")
    save_report()
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    rows = []
    locator_updates = 0
    try:
        with (args.out / "losses.jsonl").open("x") as stream:
            for step in range(args.steps):
                prompt_uid, query_uid = uids[step % 2], uids[1 - step % 2]
                query_refs = references[query_uid]
                hold = np.flatnonzero((query_refs["current_hold_weight"] > 0) & (query_refs["current_hold_target"] == 1))
                goal = np.flatnonzero((query_refs["stable_goal_weight"] > 0) & (query_refs["stable_goal_target"] == 1))
                start = (max(0, int(hold[0]) - 24 + (step // 2 % 4) * 12)
                         if step // 8 % 2 == 0 else max(0, int(goal[0]) - 36))
                batch = device_batch(adapter.build_batch(prompt_uid, [QueryStart(query_uid, start)]))
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = policy(batch)
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite TS-BPP training loss")
                loss.backward()
                gradients = gradient_groups(policy)
                if not all(item["finite"] for item in gradients.values()):
                    raise RuntimeError("Nonfinite parameter gradients")
                training = policy.get_training_report()
                if gradients["model"]["nonzero"] == 0 or training["losses"]["boundary"] <= 0:
                    raise RuntimeError("Real action/boundary supervision is inactive")
                if (training["action_fraction_without_lookup"] != 0.
                        or gradients["obs_encoder.lookup"]["nonzero"] == 0
                        or gradients["obs_encoder.query_position"]["nonzero"] == 0):
                    raise RuntimeError("Soft-stage prompt/action learning route is inactive")
                locator_weight = sum(item["supervision_weight_sums"]["locator"] for item in training["steps"])
                locator_grad = gradients["obs_encoder.locator"]["nonzero"]
                if locator_weight > 0 and locator_grad == 0:
                    raise RuntimeError("Mapped locator supervision has no locator-head gradient")
                locator_updates += int(locator_weight > 0 and locator_grad > 0)
                if step >= min(args.steps, 16) - 1 and locator_updates == 0:
                    raise RuntimeError("Initial coverage window has no real locator supervision; pilot is incomplete")
                optimizer.step()
                torch.cuda.synchronize()
                row = dict(optimizer_step=step + 1, elapsed_seconds=time.monotonic()-started,
                    loss=float(loss.detach()), losses=training["losses"], prompt_uid=prompt_uid, query_uid=query_uid,
                    query_start=start, gradient_groups=gradients,
                    supervision_weight_sums={key:sum(item["supervision_weight_sums"][key] for item in training["steps"])
                                             for key in ("boundary", "locator", "match")},
                    action_fraction_without_lookup=training["action_fraction_without_lookup"])
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
                rows.append(row)
                report.update(optimizer_steps=step + 1, latest=row,
                    locator_supervised_updates=locator_updates,
                    peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                    elapsed_seconds=time.monotonic()-started)
                save_report()
                print(json.dumps(row, allow_nan=False), flush=True)
                if (step + 1) % 25 == 0 or step + 1 == args.steps:
                    checkpoint = args.out / "checkpoint.pt.tmp"
                    torch.save(dict(model=policy.state_dict(), optimizer=optimizer.state_dict(),
                        optimizer_step=step + 1, torch_rng_state=torch.get_rng_state(),
                        cuda_rng_state=torch.cuda.get_rng_state_all(), numpy_rng_state=np.random.get_state(),
                        provenance=report), checkpoint)
                    checkpoint.replace(args.out / "checkpoint.pt")
                    plot_losses(rows, args.out / "training_losses.png")
        report.update(status="completed_diagnostic", finished_utc=datetime.now(timezone.utc).isoformat(),
                      checkpoint_sha256=sha(args.out / "checkpoint.pt"))
    except Exception as error:
        report.update(status="failed", error=type(error).__name__ + ": " + str(error))
        raise
    finally:
        dataset.replay_buffer.close()
        save_report()


def plot_losses(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    steps = [row["optimizer_step"] for row in rows]
    for key in ("action", "boundary", "locator", "selection"):
        values = [row["losses"][key] if key != "locator" or row["supervision_weight_sums"][key] > 0
                  else float("nan") for row in rows]
        axes[0].plot(steps, values, label=key + (" (supervised only)" if key == "locator" else ""),
                     linestyle="none" if key == "locator" else "-",
                     marker="o" if key == "locator" else None, markersize=4)
    locator_axis = axes[1].twinx()
    axes[1].plot(steps, [row["supervision_weight_sums"]["boundary"] for row in rows], color="tab:blue")
    locator_axis.plot(steps, [row["supervision_weight_sums"]["locator"] for row in rows], color="tab:orange")
    axes[0].set_ylabel("Raw training loss")
    axes[1].set_ylabel("Boundary supervision weight", color="tab:blue")
    locator_axis.set_ylabel("Locator supervision weight", color="tab:orange")
    axes[1].text(.02, .04, "Effect supervision: inactive (0)", transform=axes[1].transAxes,
                 bbox=dict(facecolor="white", alpha=.9, edgecolor="none"))
    for axis in axes:
        axis.set_xlabel("Optimizer updates")
        axis.grid(alpha=.2)
    axes[0].legend()
    figure.suptitle("Real-data TS-BPP P structure pilot; no benchmark success claim")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


if __name__ == "__main__":
    main()
