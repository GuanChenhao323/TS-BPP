#!/usr/bin/env python3
"""Formal Chain W-CRPA training: learned progress, no privileged training targets.

This launcher is deliberately separate from train_ts_joint_fullscale.py, which
remains the P-I privileged diagnostic.  W-CRPA requires:
  * the frozen R1 Chain 20/5 normal-demo selection;
  * an approved same-task independent-success prompt-pair manifest;
  * sparse current/reference visual evidence and one native actor query;
  * no static W/P target provider;
  * all 7 native Chain epochs;
  * final-epoch EMA latest.ckpt only, with no rollout/VAL recovery/TEST epoch selection.

Recovery-augmented query-only data can be supplied through the same reviewed
selection extension used by the fair BPP control.  Recovery episodes never enter
the behavior-prompt pool.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil
import subprocess


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="ascii")
    temporary.replace(path)


def load_bound_json(path, expected_sha256):
    path = Path(path)
    if sha(path) != expected_sha256:
        raise ValueError("SHA256 mismatch: " + str(path))
    return json.loads(path.read_text())


def prepared_record(output):
    record = json.loads((Path(output) / "preparation.json").read_text())
    native_config = Path(record["libero_config_path"])
    if sha(native_config) != record["libero_config_sha256"]:
        raise ValueError("Prepared native LIBERO configuration changed")
    os.environ["LIBERO_CONFIG_PATH"] = str(native_config.parent)
    return record


def device_batch(value):
    import torch
    if isinstance(value, torch.Tensor):
        return value.cuda()
    if isinstance(value, dict):
        return {key: device_batch(item) for key, item in value.items()}
    if isinstance(value, list):
        return [device_batch(item) for item in value]
    if isinstance(value, tuple):
        return tuple(device_batch(item) for item in value)
    return value


def gradient_groups(policy):
    import torch
    groups = {}
    for name, parameter in policy.named_parameters():
        key = ".".join(name.split(".")[:2]) if name.startswith("obs_encoder.") else name.split(".")[0]
        group = groups.setdefault(key, dict(trainable=0, nonzero=0, finite=True))
        group["trainable"] += int(parameter.requires_grad)
        if parameter.grad is not None:
            group["finite"] &= bool(torch.isfinite(parameter.grad).all())
            group["nonzero"] += int(bool(parameter.grad.any()))
    return groups


def prepare(args):
    from omegaconf import OmegaConf, open_dict
    from tsbpp.formal_training_protocol import load_official_protocol
    from tsbpp.joint_configuration import compose_joint_training_config
    from tsbpp.prompt_pair_supervision import EquivalentPromptPairManifest
    from tsbpp.causal_eval_replay import EvalCausalReplayContract

    if args.output.exists():
        raise ValueError("Require a fresh W-CRPA run directory")
    if type(args.world_size) is not int or not 1 <= args.world_size <= 6:
        raise ValueError("Require one to six currently available GPUs")
    native_config = args.libero_config.resolve() / "config.yaml"
    if not native_config.is_file():
        raise FileNotFoundError("Require explicit native LIBERO config.yaml")
    os.environ["LIBERO_CONFIG_PATH"] = str(native_config.parent)
    catalogue = OmegaConf.load(native_config)
    for key in ("assets", "bddl_files", "benchmark_root", "datasets", "init_states"):
        if not Path(catalogue[key]).is_dir():
            raise FileNotFoundError("Missing native LIBERO catalogue directory: " + key)

    base_selection = load_bound_json(args.selection, args.selection_sha256)
    required = {
        "suite", "task_uids", "manifest_paths", "train_episode_uids",
        "validation_episode_uids", "expected_train_demos", "expected_val_demos",
        "time_protocol", "causal_sidecar_manifest", "causal_sidecar_sha256",
    }
    if not required <= set(base_selection):
        raise ValueError("R1 selection lacks required source/time fields")
    if (base_selection["suite"] != "chain" or len(base_selection["task_uids"]) != 311
            or base_selection["expected_train_demos"] != 20
            or base_selection["expected_val_demos"] != 5
            or len(base_selection["train_episode_uids"]) != 20 * 311
            or len(base_selection["validation_episode_uids"]) != 5 * 311
            or base_selection["time_protocol"] != "r1_post_action"):
        raise ValueError("W-CRPA formal run requires the frozen complete Chain R1 20/5 selection")
    selection = base_selection
    if args.data_selection is not None:
        if args.data_selection_sha256 is None:
            raise ValueError("Recovery-augmented selection requires exact SHA256")
        from tsbpp.recovery_selection import load_recovery_augmented_selection
        selection = load_recovery_augmented_selection(
            args.data_selection, args.data_selection_sha256, base_selection=base_selection)

    EvalCausalReplayContract(args.eval_contract, expected_sha256=sha(args.eval_contract))
    pair_payload = load_bound_json(args.equivalent_pairs, args.equivalent_pairs_sha256)
    pairs = EquivalentPromptPairManifest(
        args.equivalent_pairs, args.equivalent_pairs_sha256, args.equivalent_pairs_approval_id)
    if {row["split"] for row in pairs.rows} != {"train", "validation"}:
        raise ValueError("Equivalent prompt pairs must cover TRAIN and validation")
    if pair_payload.get("pairs_per_prompt", 0) < 2:
        raise ValueError("Formal W-CRPA manifest must request two alternates per primary for cycle supervision")
    if max((len(pairs.candidate_prompt_uids(uid)) for uid in pairs.by_source), default=0) < 2:
        raise ValueError("No triplet-capable independent successful prompt source is available")
    if pair_payload.get("triplet_capable_prompt_count", 0) < 1:
        raise ValueError("Pair manifest reports no triplet-capable prompt")
    pair_config = dict(
        _target_="tsbpp.prompt_pair_supervision.EquivalentPromptPairManifest",
        path=str(args.equivalent_pairs.resolve()),
        sha256=args.equivalent_pairs_sha256,
        approval_id=args.equivalent_pairs_approval_id)

    base = OmegaConf.load(args.method_config)
    crpa = OmegaConf.load(args.crpa_config)
    if (crpa.get("schema") != "tsbpp-crpa-method-config-2"
            or crpa.get("method_id") != "learned-cross-realization-progress-refscale-v2"):
        raise ValueError("New W runs require the explicit native-reference/interface-normalization v2 recipe")
    repair = OmegaConf.to_container(crpa.effect_repair, resolve=True)
    expected_repair = dict(contract_id="MCR-20261006-REFSCALE-01",
        reference_progress_view="native", verifier_interface_normalization="layer_norm",
        normalization_eps=1e-5, legacy_reference_diagnostic=False)
    if repair != expected_repair:
        raise ValueError("Formal W requires corrected reference semantics and the reviewed scale candidate; use a bounded diagnostic for other arms")
    contracts = OmegaConf.to_container(crpa.contracts, resolve=True)
    required_contracts = {
        "supervision_mode": "weak_progress",
        "actor_query_unroll_steps": 1,
        "visual_history": "sparse_reference_current",
        "forbid_progress_chunk_index": True,
        "forbid_progress_source_time": True,
        "forbid_progress_action_tokens": True,
        "privileged_training_targets": False,
        "recovery_episode_prompt_eligible": False,
        "checkpoint_policy": "fixed_final_epoch_ema",
    }
    if any(contracts.get(key) != value for key, value in required_contracts.items()):
        raise ValueError("CRPA config violates an approved method contract")

    official = load_official_protocol(args.bpp_root, "chain")
    encoder_config = OmegaConf.to_container(base.model.encoder_config, resolve=True)
    encoder_config["progress_config"] = OmegaConf.to_container(crpa.progress_encoder, resolve=True)
    encoder_config["locator_source"] = "native_current"
    verifier_config = dict(encoder_config.get("verifier_config") or {})
    verifier_config.update(interface_normalization=repair["verifier_interface_normalization"],
                           normalization_eps=repair["normalization_eps"])
    encoder_config["verifier_config"] = verifier_config
    runtime_config = OmegaConf.to_container(base.model.runtime_config, resolve=True)
    loss_weights = OmegaConf.to_container(crpa.loss_weights, resolve=True)
    progress_alignment = OmegaConf.to_container(crpa.progress_alignment, resolve=True)
    joint_data = OmegaConf.to_container(base.joint_data, resolve=True)
    joint_data.update(
        supervision_mode="weak_progress",
        unroll_steps=1,
        visual_history="sparse_reference_current",
        quality_provider=None,
        supervision_provider=None,
        pair_provider=pair_config,
        model_version=args.output.name,
    )
    joint_training = OmegaConf.to_container(base.joint_training, resolve=True)
    joint_training["microbatch_size"] = args.microbatch_size
    if "visual_protocol" not in joint_training:
        joint_training["visual_protocol"] = dict(
            name="episode-camera-view-temporally-consistent-v1",
            deduplicate=True, checkpoint_frames=args.visual_chunk_size)
    joint_training["visual_protocol"]["checkpoint_frames"] = args.visual_chunk_size
    if args.loader_workers < 0 or args.loader_workers > 8:
        raise ValueError("loader-workers must be 0..8")

    state = dict(
        from_state=None, stop_after_epoch=None, save_every=1, save_final=True, keep_last=1,
        storage_budget=dict(root="/data/guanchenhao/ts_bpp", total_bytes=400_000_000_000,
                            reserve_bytes=32_000_000_000),
        protocol=dict(
            experiment_name="TS-BPP(W-CRPA) Chain formal R1",
            method_id="learned-cross-realization-progress-refscale-v2",
            effect_repair=repair,
            previous_contract_affected_state_loaded=False,
            selection_sha256=(args.data_selection_sha256 if args.data_selection is not None
                              else args.selection_sha256),
            normal_selection_sha256=args.selection_sha256,
            causal_sidecar_sha256=selection["causal_sidecar_sha256"],
            equivalent_prompt_pair_sha256=args.equivalent_pairs_sha256,
            equivalent_prompt_pair_approval_id=args.equivalent_pairs_approval_id,
            crpa_config_path=str(args.crpa_config.resolve()),
            crpa_config_sha256=sha(args.crpa_config),
            privileged_training_targets=False,
            static_W_targets=False,
            recovery_query_only=True,
            training_organization="single_query_sparse_causal_crpa_v1",
            visual_evidence="native_current2_plus_one_causal_reference",
            locator_source="native_current",
            official_config_tree_sha256=official.provenance["config_tree_sha256"],
            final_eval_causal_sidecar_path=str(args.eval_contract.resolve()),
            final_eval_causal_sidecar_sha256=sha(args.eval_contract),
            native_libero_config=dict(
                path=str(args.output / "libero_config" / "config.yaml"),
                sha256=sha(native_config)),
        ))

    cfg = compose_joint_training_config(
        official, selection, run_name=args.output.name,
        encoder_config=encoder_config, runtime_config=runtime_config,
        loss_weights=loss_weights, joint_data=joint_data,
        joint_training=joint_training, training_state=state,
        approved_sidecars={},
        approved_prompt_pairs={args.equivalent_pairs_sha256: args.equivalent_pairs_approval_id},
        progress_alignment_config=progress_alignment,
        reference_progress_view=repair["reference_progress_view"],
        allow_legacy_reference_diagnostic=False,
        loss_supervision_provider=None, joint_evaluation=None,
        workers=args.loader_workers)
    with open_dict(cfg):
        cfg.logging.mode = "disabled"
        cfg.training.rollout_every = -1
        cfg.training.sample_every = -1
        cfg.checkpoint.topk.monitor_key = "val_loss"
        cfg.checkpoint.topk.mode = "min"
        cfg.checkpoint.topk.k = 0
        cfg.checkpoint.topk.format_str = "epoch={epoch:04d}-val_loss={val_loss:.6f}.ckpt"
        cfg.checkpoint.save_train_loss_ckpt_every = None
        cfg.checkpoint.save_last_ckpt = False
        cfg.checkpoint.save_last_snapshot = False
        cfg.task.dataset.cache_dir = str(args.output / "forbidden_replay_cache")
        cfg.training.seed = args.seed
        if args.loader_workers > 0:
            cfg.dataloader.prefetch_factor = 1
            cfg.val_dataloader.prefetch_factor = 1
            cfg.dataloader.multiprocessing_context = "spawn"
            cfg.val_dataloader.multiprocessing_context = "spawn"
    if (cfg.training.num_epochs != 7 or cfg.training.max_train_steps is not None
            or cfg.training.rollout_every != -1 or not cfg.training.use_ema
            or cfg.checkpoint.topk.k != 0
            or cfg.model.supervision_mode != "weak_progress"
            or cfg.model.unroll_steps != 1):
        raise ValueError("Formal W-CRPA must keep Chain7, U1, EMA, no epoch selection")

    code = Path(__file__).resolve().parents[1]
    frozen = code / "run_sources" / args.output.name
    frozen.mkdir(parents=True, exist_ok=False)
    shutil.copytree(code / "implementation/tsbpp", frozen / "implementation/tsbpp",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (frozen / "tools").mkdir()
    shutil.copy2(__file__, frozen / "tools" / Path(__file__).name)
    shutil.copy2(args.crpa_config, frozen / "crpa_config.yaml")
    receipts = {str(path.relative_to(frozen)): sha(path)
                for path in sorted(frozen.rglob("*")) if path.is_file()}
    with open_dict(cfg.training_state.protocol):
        cfg.training_state.protocol.implementation_files = receipts

    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "libero_config").mkdir()
    shutil.copyfile(native_config, args.output / "libero_config" / "config.yaml")
    from omegaconf import OmegaConf
    OmegaConf.save(cfg, args.output / "resolved_config.yaml")
    save_json(args.output / "selection.json", selection)
    save_json(args.output / "preparation.json", dict(
        status="prepared_not_optimizer_started",
        name="TS-BPP(W-CRPA-refscale-v2)",
        effect_repair=repair,
        initialization_contract="fresh_full_model_no_legacy_optimizer_or_EMA",
        final_W_method=True,
        P_inference_inputs=False,
        privileged_training_targets=False,
        static_W_targets=False,
        source_root=str(frozen),
        bpp_root=str(args.bpp_root.resolve()),
        config_sha256=sha(args.output / "resolved_config.yaml"),
        crpa_config_sha256=sha(args.crpa_config),
        pair_manifest_sha256=args.equivalent_pairs_sha256,
        triplet_capable_prompt_count=pair_payload.get("triplet_capable_prompt_count"),
        triplet_capable_task_count=pair_payload.get("triplet_capable_task_count"),
        world_size=args.world_size, seed=args.seed, epochs=7, tasks=311,
        train_episodes=len(selection["train_episode_uids"])
                       + len(selection.get("additional_train_episode_uids", [])),
        validation_episodes=len(selection["validation_episode_uids"])
                            + len(selection.get("additional_val_episode_uids", [])),
        recovery_trained=args.data_selection is not None,
        recovery_query_episodes=len(selection.get("additional_train_episode_uids", [])),
        checkpoint_policy="fixed_final_epoch_ema",
        epoch_selection_metric=None,
        test_used_for_epoch_selection=False,
        validation_recovery_used_for_epoch_selection=False,
        libero_config_path=str(args.output / "libero_config" / "config.yaml"),
        libero_config_sha256=sha(native_config),
        created_utc=datetime.now(timezone.utc).isoformat(),
        differences=dict(
            supervision="learned_cross_realization_progress_no_static_targets",
            actor_query_unroll_steps=1,
            progress_prompts="same_exact_task_independent_success_pair_or_triplet",
            visual_history="sparse_reference_current",
            execution_query_microbatch=args.microbatch_size,
            loader_workers_per_rank=args.loader_workers,
        )))
    print(json.dumps(dict(
        status="prepared_not_optimizer_started", output=str(args.output),
        frozen_source=str(frozen), epochs=7, world_size=args.world_size,
        supervision="weak_progress")), flush=True)


def _select_interface_batch(dataset, adapter, pair_provider):
    from tsbpp.canonical_joint_batch import QueryStart
    replay = dataset.replay_buffer
    refs = {ref.episode_uid: ref for ref in replay.episodes}
    positions = {ref.episode_uid: index for index, ref in enumerate(replay.episodes)}
    indices = dataset.sampler.indices
    correction = replay.is_task_error_correction
    mask = dataset.sampler.mask
    for prompt_uid in sorted(pair_provider.by_source):
        if prompt_uid not in refs or not mask[positions[prompt_uid]]:
            continue
        prompt = refs[prompt_uid]
        candidates = pair_provider.choose_independent_prompt_uids(
            prompt_uid,
            tuple(uid for uid, ref in refs.items()
                  if ref.task_uid == prompt.task_uid and ref.role == prompt.role
                  and uid != prompt_uid and mask[positions[uid]]
                  and (correction is None or not correction[positions[uid]])),
            count=2)
        if not candidates:
            continue
        excluded = {prompt_uid, *candidates}
        query_choices = [uid for uid, ref in refs.items()
                         if ref.task_uid == prompt.task_uid and ref.role == prompt.role
                         and uid not in excluded and mask[positions[uid]]]
        for query_uid in sorted(query_choices):
            position = positions[query_uid]
            starts = sorted(int(row[0]) for row in indices if int(row[1]) == position)
            starts = [value for value in starts if value >= 20]
            if not starts:
                continue
            query = QueryStart(query_uid, starts[len(starts) // 2])
            third = candidates[1] if len(candidates) > 1 else None
            return prompt_uid, candidates[0], third, query
    raise ValueError("Could not find one source-bound W-CRPA interface batch")


def interface(args):
    record = prepared_record(args.output)
    if args.gpu is None or args.normalizer is None or args.normalizer_sha256 is None:
        raise ValueError("Interface requires idle GPU and exact TRAIN-only normalizer")
    usage = subprocess.run([
        "nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True)
    devices = {int(row.split(",")[0]): tuple(int(value.strip()) for value in row.split(",")[1:])
               for row in usage.stdout.splitlines()}
    if args.gpu not in devices or devices[args.gpu] != (0, 0):
        raise ValueError("Requested physical GPU is not idle")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    import hydra
    import torch
    from omegaconf import OmegaConf
    torch.set_num_threads(4)
    if sha(args.normalizer) != args.normalizer_sha256:
        raise ValueError("TRAIN-only normalizer receipt changed")
    config = args.output / "resolved_config.yaml"
    if sha(config) != record["config_sha256"]:
        raise ValueError("Prepared W-CRPA configuration changed")
    cfg = OmegaConf.load(config)
    workspace = hydra.utils.get_class(cfg._target_)(cfg, output_dir=str(args.output))
    policy = workspace.model
    with args.normalizer.open("rb") as stream:
        policy.set_normalizer(pickle.load(stream))
    policy.cuda().train()
    dataset = hydra.utils.instantiate(cfg.task.dataset)
    try:
        adapter = workspace._adapter(dataset)
        provider = adapter.pair_provider
        prompt, pair, third, query = _select_interface_batch(dataset, adapter, provider)
        batch = adapter.build_batch(
            prompt, [query], paired_prompt_uid=pair, third_prompt_uid=third)
        batch = device_batch(batch)
        policy.zero_grad(set_to_none=True)
        # Production frame_pool preencoding and shared-frontier backward are
        # part of the actual interface. Calling policy(raw_batch) bypasses them.
        from tsbpp.logical_batch_gradients import backward_joint_logical_batch
        visual = OmegaConf.to_container(cfg.joint_training.visual_protocol, resolve=True)
        if visual.pop("name") != "episode-camera-view-temporally-consistent-v1":
            raise ValueError("Unknown visual execution protocol")
        visual.update(global_seed=int(cfg.training.seed), optimizer_step=0)
        logical = backward_joint_logical_batch(policy, policy, batch,
            microbatch_size=cfg.joint_training.microbatch_size,
            autocast=lambda: torch.autocast("cuda", dtype=torch.bfloat16), visual_protocol=visual)
        if not __import__("math").isfinite(logical["loss"]):
            raise RuntimeError("Nonfinite W-CRPA interface loss")
        report = policy.get_training_report()
        gradients = gradient_groups(policy)
        if not all(group["finite"] for group in gradients.values()):
            raise RuntimeError("Nonfinite W-CRPA gradients")
        required = ("action", "progress", "boundary", "locator", "match",
                    "selection", "invariance", "requirement_consistency")
        if any(name not in report["losses"] for name in required):
            raise RuntimeError("W-CRPA report is missing a required objective")
        if report["progress_alignment"]["status"] not in {"active_pair", "active_triplet"}:
            raise RuntimeError("Cross-realization progress branch did not activate")
        if report["denominators"]["progress"] <= 0:
            raise RuntimeError("CRPA objective has no support")
        progress_group = gradients.get("obs_encoder.progress_encoder")
        if progress_group is None or progress_group["nonzero"] < 1:
            raise RuntimeError("ProgressStateEncoder/content anchor received no gradient")
        if gradients.get("model", {}).get("nonzero", 0) < 1:
            raise RuntimeError("Native diffusion actor received no gradient")
        receipt = dict(
            status="single_real_W_CRPA_interface_passed",
            optimizer_steps=0, full_training_started=False,
            config_sha256=sha(config),
            normalizer_sha256=args.normalizer_sha256,
            gpu=args.gpu, prompt_uid=prompt, paired_prompt_uid=pair,
            third_prompt_uid=third, query_uid=query.episode_uid,
            query_start=query.start_query,
            training_report=report, gradient_groups=gradients,
            parameter_count=sum(parameter.numel() for parameter in policy.parameters()),
            scope=("one source-bound TRAIN query; validates data/graph/gradient "
                   "contracts only, not W semantic quality or task success"))
        save_json(args.output / "single_crpa_interface.json", receipt)
        print(json.dumps(dict(
            status=receipt["status"], losses=report["losses"],
            denominators=report["denominators"],
            progress_alignment=report["progress_alignment"]["status"])), flush=True)
    finally:
        dataset.replay_buffer.close()


def worker(args):
    record = prepared_record(args.output)
    native_config = Path(record["libero_config_path"])
    import hydra
    import torch
    from omegaconf import OmegaConf
    config = args.output / "resolved_config.yaml"
    if sha(config) != record["config_sha256"]:
        raise ValueError("Prepared configuration changed")
    if int(os.environ.get("WORLD_SIZE", "1")) != record["world_size"]:
        raise ValueError("Declared world size differs from preparation")
    cfg = OmegaConf.load(config)
    bound = cfg.training_state.protocol.native_libero_config
    if str(native_config) != bound.path or sha(native_config) != bound.sha256:
        raise ValueError("LIBERO catalogue differs from frozen protocol")
    frozen = Path(record["source_root"])
    for relative, expected in cfg.training_state.protocol.implementation_files.items():
        if sha(frozen / relative) != expected:
            raise ValueError("Frozen W-CRPA source changed")
    if args.resume_state is not None:
        cfg.training_state.from_state = str(args.resume_state)
    torch.set_num_threads(4)
    rank = int(os.environ.get("RANK", "0"))
    progress = args.output / f"progress.rank{rank}.json"
    status = dict(
        status="initializing_full_training", pid=os.getpid(), rank=rank,
        world_size=record["world_size"], epochs=7, completed_epochs=0,
        optimizer_steps=0, started_utc=datetime.now(timezone.utc).isoformat())
    save_json(progress, status)
    workspace = None
    try:
        workspace = hydra.utils.get_class(cfg._target_)(cfg, output_dir=str(args.output))
        workspace.run()
        if workspace.epoch != 7:
            raise RuntimeError("W-CRPA workspace returned before all seven epochs")
        status.update(
            status="complete_7_epochs", completed_epochs=workspace.epoch,
            optimizer_steps=workspace.num_grad_steps,
            finished_utc=datetime.now(timezone.utc).isoformat())
    except Exception as error:
        status.update(status="failed", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        if workspace is not None:
            status.update(completed_epochs=workspace.epoch,
                          optimizer_steps=getattr(workspace, "num_grad_steps", 0))
        save_json(progress, status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "interface", "worker"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--selection-sha256")
    parser.add_argument("--eval-contract", type=Path)
    parser.add_argument("--method-config", type=Path)
    parser.add_argument("--crpa-config", type=Path,
                        default=Path(__file__).resolve().parents[1] / "configs/ts_bpp_crpa_refscale_v2.yaml")
    parser.add_argument("--equivalent-pairs", type=Path)
    parser.add_argument("--equivalent-pairs-sha256")
    parser.add_argument("--equivalent-pairs-approval-id")
    parser.add_argument("--bpp-root", type=Path)
    parser.add_argument("--libero-config", type=Path)
    parser.add_argument("--world-size", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--microbatch-size", type=int, default=1)
    parser.add_argument("--visual-chunk-size", type=int, default=64)
    parser.add_argument("--loader-workers", type=int, default=0)
    parser.add_argument("--data-selection", type=Path)
    parser.add_argument("--data-selection-sha256")
    parser.add_argument("--resume-state", type=Path)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--normalizer", type=Path)
    parser.add_argument("--normalizer-sha256")
    args = parser.parse_args()
    if args.mode == "prepare":
        required = (
            args.selection, args.selection_sha256, args.eval_contract,
            args.method_config, args.crpa_config, args.equivalent_pairs,
            args.equivalent_pairs_sha256, args.equivalent_pairs_approval_id,
            args.bpp_root, args.libero_config, args.world_size)
        if any(value is None for value in required):
            parser.error("W-CRPA preparation requires selection/eval/method/CRPA/pair/native/world-size inputs")
        if args.microbatch_size < 1:
            parser.error("microbatch-size must be positive")
    {"prepare": prepare, "interface": interface, "worker": worker}[args.mode](args)


if __name__ == "__main__":
    main()
