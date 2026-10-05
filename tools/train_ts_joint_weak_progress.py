"""Formal CVPR R1 TS-BPP(W-CRPA) training launcher.

Final W uses learned cross-realization progress alignment.  It consumes no
simulator predicate/stage target.  Same-task successful prompt pairs/triplets
are hash-pinned and source-independent; recovery episodes remain query-only.

The launcher deliberately stays separate from train_ts_joint_fullscale.py,
which is the privileged P-I diagnostic.  Mixing the two supervision contracts
is an error.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess


METHOD_ID = "TS-BPP(W-CRPA)-v1"


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="ascii")
    temporary.replace(path)


def prepared_record(output):
    record = json.loads((output / "preparation.json").read_text())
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


def _load_selection(path, expected_sha256):
    if sha(path) != expected_sha256:
        raise ValueError("Base R1 selection SHA256 mismatch")
    selection = json.loads(path.read_text())
    tasks = selection.get("task_uids", [])
    train = selection.get("train_episode_uids", [])
    val = selection.get("validation_episode_uids", [])
    if (selection.get("suite") != "chain" or len(tasks) != 311
            or selection.get("expected_train_demos") != 20
            or selection.get("expected_val_demos") != 5
            or len(train) != 20 * len(tasks) or len(val) != 5 * len(tasks)
            or len(set(train + val)) != len(train) + len(val)
            or selection.get("time_protocol") != "r1_post_action"):
        raise ValueError("Final W requires the complete reviewed Chain311 20/5 R1 selection")
    return selection


def _pair_coverage(provider, selection):
    selected = set(selection["train_episode_uids"] + selection["validation_episode_uids"])
    missing, pair_only, triplet = [], 0, 0
    for uid in sorted(selected):
        candidates = tuple(x for x in provider.candidate_prompt_uids(uid) if x in selected)
        chosen = provider.choose_independent_prompt_uids(uid, candidates, count=2)
        if len(chosen) < 2:
            missing.append(uid)
            pair_only += int(len(chosen) == 1)
        else:
            triplet += 1
    if missing:
        raise ValueError(
            "CRPA needs two independent alternate successful prompts per selected prompt "
            "so TRAIN can form triplets and VAL can still form a pair after excluding its query; "
            f"insufficient={len(missing)}, examples={missing[:5]}")
    return dict(selected_prompts=len(selected), pair_only_prompts=pair_only,
                triplet_prompts=triplet, triplet_fraction=triplet / len(selected))


def prepare(args):
    native_config = args.libero_config.resolve() / "config.yaml"
    if not native_config.is_file():
        raise FileNotFoundError("Require the explicit native LIBERO catalogue configuration")
    os.environ["LIBERO_CONFIG_PATH"] = str(native_config.parent)

    from omegaconf import OmegaConf, open_dict
    from tsbpp.causal_eval_replay import EvalCausalReplayContract
    from tsbpp.formal_training_protocol import load_official_protocol
    from tsbpp.joint_configuration import compose_joint_training_config
    from tsbpp.prompt_pair_supervision import EquivalentPromptPairManifest

    if args.output.exists() or type(args.world_size) is not int or not 1 <= args.world_size <= 6:
        raise ValueError("Require a fresh W-CRPA run and one to six GPUs")
    catalogue = OmegaConf.load(native_config)
    for key in ("assets", "bddl_files", "benchmark_root", "datasets", "init_states"):
        if not Path(catalogue[key]).is_dir():
            raise FileNotFoundError("Missing native LIBERO catalogue directory: " + key)

    base_selection = _load_selection(args.selection, args.selection_sha256)
    selection = base_selection
    if args.data_selection is not None:
        if args.data_selection_sha256 is None:
            raise ValueError("Recovery-augmented selection requires exact SHA256")
        from tsbpp.recovery_selection import load_recovery_augmented_selection
        selection = load_recovery_augmented_selection(
            args.data_selection, args.data_selection_sha256, base_selection=base_selection)

    EvalCausalReplayContract(args.eval_contract, expected_sha256=args.eval_contract_sha256)
    if sha(args.eval_contract) != args.eval_contract_sha256:
        raise ValueError("Final TEST causal contract changed")

    if (args.equivalent_pairs is None or args.equivalent_pairs_sha256 is None
            or args.equivalent_pairs_approval_id is None):
        raise ValueError("Final W-CRPA requires the reviewed equivalent-prompt manifest")
    if sha(args.equivalent_pairs) != args.equivalent_pairs_sha256:
        raise ValueError("Equivalent prompt-pair manifest changed")
    pairs = EquivalentPromptPairManifest(
        args.equivalent_pairs, args.equivalent_pairs_sha256,
        args.equivalent_pairs_approval_id)
    if {row["split"] for row in pairs.rows} != {"train", "validation"}:
        raise ValueError("CRPA pairs must cover TRAIN and VAL independently")
    coverage = _pair_coverage(pairs, base_selection)
    pair_config = dict(
        _target_="tsbpp.prompt_pair_supervision.EquivalentPromptPairManifest",
        path=str(args.equivalent_pairs.resolve()),
        sha256=args.equivalent_pairs_sha256,
        approval_id=args.equivalent_pairs_approval_id)

    official = load_official_protocol(args.bpp_root, "chain")
    candidate = OmegaConf.load(args.base_method_config)
    crpa = OmegaConf.load(args.crpa_config)
    if (crpa.get("schema") != "tsbpp-crpa-method-config-1"
            or crpa.get("method_id") != "learned-cross-realization-progress-v1"):
        raise ValueError("Unexpected CRPA method configuration")
    contracts = OmegaConf.to_container(crpa.contracts, resolve=True)
    expected_contract = dict(
        supervision_mode="weak_progress",
        actor_query_unroll_steps=1,
        visual_history="sparse_reference_current",
        forbid_progress_chunk_index=True,
        forbid_progress_source_time=True,
        forbid_progress_action_tokens=True,
        privileged_training_targets=False,
        recovery_episode_prompt_eligible=False,
        checkpoint_policy="fixed_final_epoch_ema")
    if contracts != expected_contract:
        raise ValueError("CRPA method contract differs from the approved 2026-10-05 definition")

    encoder_config = OmegaConf.to_container(candidate.model.encoder_config, resolve=True)
    encoder_config["progress_config"] = OmegaConf.to_container(
        crpa.progress_encoder, resolve=True)
    progress_alignment = OmegaConf.to_container(crpa.progress_alignment, resolve=True)
    loss_weights = OmegaConf.to_container(crpa.loss_weights, resolve=True)
    if set(loss_weights) != {
        "progress", "match", "boundary", "locator", "selection",
        "invariance", "requirement_consistency"}:
        raise ValueError("CRPA loss-weight contract is incomplete")

    joint_data = OmegaConf.to_container(candidate.joint_data, resolve=True)
    if (joint_data.get("unroll_steps") != 1
            or joint_data.get("visual_history") != "sparse_reference_current"
            or not joint_data.get("clock_provider")):
        raise ValueError("Final W requires the reviewed single-query sparse causal organization")
    joint_data.update(
        supervision_mode="weak_progress",
        model_version=args.output.name,
        quality_provider=None,
        supervision_provider=None,
        pair_provider=pair_config)

    joint_training = OmegaConf.to_container(candidate.joint_training, resolve=True)
    if args.microbatch_size < 1:
        raise ValueError("Execution microbatch size must be positive")
    joint_training["microbatch_size"] = args.microbatch_size
    joint_training["validation_microbatch_size"] = max(
        1, min(int(joint_training.get("validation_microbatch_size", 1)),
               args.validation_microbatch_size))
    if "visual_protocol" in joint_training and not args.temporal_visual:
        raise ValueError("Reviewed sparse visual protocol requires --temporal-visual")
    if args.temporal_visual:
        joint_training["visual_protocol"] = dict(
            name="episode-camera-view-temporally-consistent-v1",
            deduplicate=True, checkpoint_frames=args.visual_chunk_size)

    state = dict(
        from_state=None, stop_after_epoch=None, save_every=1, save_final=True, keep_last=1,
        storage_budget=dict(root=str(args.storage_root),
                            total_bytes=args.storage_budget_bytes,
                            reserve_bytes=args.storage_reserve_bytes),
        protocol=dict(
            selection_sha256=(args.data_selection_sha256 if args.data_selection is not None
                              else args.selection_sha256),
            normal_selection_sha256=args.selection_sha256,
            causal_sidecar_sha256=selection["causal_sidecar_sha256"],
            official_config_tree_sha256=official.provenance["config_tree_sha256"],
            final_eval_causal_sidecar_path=str(args.eval_contract.resolve()),
            final_eval_causal_sidecar_sha256=args.eval_contract_sha256,
            experiment_name="TS-BPP(W-CRPA) final weak-observation method",
            method_id=METHOD_ID,
            CRPA_config_path=str(args.crpa_config.resolve()),
            CRPA_config_sha256=sha(args.crpa_config),
            equivalent_prompt_pair_sha256=args.equivalent_pairs_sha256,
            equivalent_prompt_pair_approval_id=args.equivalent_pairs_approval_id,
            privileged_training_targets=False,
            W_static_fallback=False,
            P_fallback=False,
            training_organization="single_query_sparse_causal_v1",
            visual_evidence="causal_reference_plus_native_current2",
            locator_source="native_current"))
    if hasattr(candidate, "training_state") and hasattr(candidate.training_state, "protocol"):
        receipt = candidate.training_state.protocol.get("reorganization_approval_sha256")
        if receipt is not None:
            state["protocol"]["reorganization_approval_sha256"] = receipt

    cfg = compose_joint_training_config(
        official, selection, run_name=args.output.name,
        encoder_config=encoder_config,
        runtime_config=OmegaConf.to_container(candidate.model.runtime_config, resolve=True),
        loss_weights=loss_weights,
        progress_alignment_config=progress_alignment,
        joint_data=joint_data, joint_training=joint_training, training_state=state,
        approved_sidecars={},
        approved_prompt_pairs={args.equivalent_pairs_sha256: args.equivalent_pairs_approval_id},
        loss_supervision_provider=None, joint_evaluation=None,
        workers=args.loader_workers)

    with open_dict(cfg):
        cfg.logging.mode = "disabled"
        cfg.training.rollout_every = -1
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
            or cfg.checkpoint.topk.monitor_key != "val_loss"
            or cfg.checkpoint.topk.mode != "min" or cfg.checkpoint.topk.k != 0
            or cfg.model.supervision_mode != "weak_progress"
            or cfg.model.loss_supervision_provider is not None):
        raise ValueError("Final W must be Chain7/final-EMA/weak-progress with no privileged provider")

    code = Path(__file__).resolve().parents[1]
    frozen = code / "run_sources" / args.output.name
    frozen.mkdir(parents=True, exist_ok=False)
    shutil.copytree(
        code / "implementation/tsbpp", frozen / "implementation/tsbpp",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (frozen / "tools").mkdir()
    shutil.copy2(__file__, frozen / "tools" / Path(__file__).name)
    (frozen / "configs").mkdir()
    shutil.copy2(args.crpa_config, frozen / "configs" / "ts_bpp_crpa_v1.yaml")
    receipts = {
        str(path.relative_to(frozen)): sha(path)
        for path in sorted(frozen.rglob("*")) if path.is_file()
    }
    with open_dict(cfg.training_state.protocol):
        cfg.training_state.protocol.implementation_files = receipts

    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "libero_config").mkdir()
    shutil.copyfile(native_config, args.output / "libero_config" / "config.yaml")
    OmegaConf.save(cfg, args.output / "resolved_config.yaml")
    save_json(args.output / "selection.json", selection)
    save_json(args.output / "preparation.json", dict(
        status="prepared_not_optimizer_started",
        name="TS-BPP(W-CRPA)", method_id=METHOD_ID, final_W_method=True,
        P_training_labels=False, P_inference_inputs=False, W_static_fallback=False,
        source_root=str(frozen), bpp_root=str(args.bpp_root),
        config_sha256=sha(args.output / "resolved_config.yaml"),
        world_size=args.world_size, seed=args.seed, epochs=7, tasks=311,
        train_episodes=len(selection["train_episode_uids"])
            + len(selection.get("additional_train_episode_uids", [])),
        validation_episodes=len(selection["validation_episode_uids"])
            + len(selection.get("additional_val_episode_uids", [])),
        recovery_query_episodes=len(selection.get("additional_train_episode_uids", [])),
        equivalent_prompt_pair_sha256=args.equivalent_pairs_sha256,
        CRPA_pair_coverage=coverage,
        CRPA_config_sha256=sha(args.crpa_config),
        checkpoint_policy="fixed_final_epoch_ema", epoch_selection_metric=None,
        test_used_for_epoch_selection=False,
        validation_recovery_used_for_epoch_selection=False,
        libero_config_path=str(args.output / "libero_config" / "config.yaml"),
        libero_config_sha256=sha(native_config),
        created_utc=datetime.now(timezone.utc).isoformat(),
        differences=dict(
            supervision="learned_cross_realization_progress_no_privileged_targets",
            actor_query_unroll_steps=1,
            execution_query_microbatch=joint_training["microbatch_size"],
            visual_history=joint_data["visual_history"],
            progress_prompt_count="2_or_3_independent_successful_prompts",
            progress_embedding_dim=int(crpa.progress_encoder.progress_dim),
            temporal_visual_protocol=joint_training.get("visual_protocol"),
            loader_workers_per_rank=args.loader_workers)))
    print(json.dumps(dict(
        status="prepared_not_optimizer_started", output=str(args.output),
        frozen_source=str(frozen), epochs=7, world_size=args.world_size,
        triplet_fraction=coverage["triplet_fraction"])), flush=True)


def worker(args):
    record = prepared_record(args.output)
    import hydra
    import torch
    from omegaconf import OmegaConf

    config = args.output / "resolved_config.yaml"
    if (sha(config) != record["config_sha256"]
            or int(os.environ.get("WORLD_SIZE", "1")) != record["world_size"]):
        raise ValueError("Prepared W-CRPA configuration/world size differs")
    cfg = OmegaConf.load(config)
    if cfg.model.supervision_mode != "weak_progress" or cfg.model.loss_supervision_provider is not None:
        raise ValueError("Worker refuses a non-W-CRPA model configuration")
    frozen = Path(record["source_root"])
    for relative, expected in cfg.training_state.protocol.implementation_files.items():
        if sha(frozen / relative) != expected:
            raise ValueError("Frozen W-CRPA source/config changed")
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
            raise RuntimeError("W-CRPA workspace returned before seven complete epochs")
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


def interface(args):
    preparation = prepared_record(args.output)
    if args.gpu is None or args.normalizer is None or args.normalizer_sha256 is None:
        raise ValueError("Interface requires one idle GPU and exact TRAIN-only normalizer")
    usage = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu",
         "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True)
    devices = {
        int(row.split(",")[0]): tuple(int(value.strip()) for value in row.split(",")[1:])
        for row in usage.stdout.splitlines()}
    if args.gpu not in devices or devices[args.gpu] != (0, 0):
        raise ValueError("Requested interface GPU is no longer idle")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    import hydra
    import pickle
    import torch
    from omegaconf import OmegaConf
    from tsbpp.joint_task_batching import JointBatchedByTaskDataset

    torch.set_num_threads(4)
    if sha(args.normalizer) != args.normalizer_sha256:
        raise ValueError("TRAIN-only normalizer differs from its receipt")
    config = args.output / "resolved_config.yaml"
    if sha(config) != preparation["config_sha256"]:
        raise ValueError("Prepared W-CRPA config changed")
    cfg = OmegaConf.load(config)
    workspace = hydra.utils.get_class(cfg._target_)(cfg, output_dir=str(args.output))
    policy = workspace.model
    with args.normalizer.open("rb") as stream:
        policy.set_normalizer(pickle.load(stream))
    policy.cuda().train()
    if policy.loss_supervision_provider is not None or policy.supervision_mode != "weak_progress":
        raise RuntimeError("Final W interface unexpectedly contains a privileged/static provider")

    dataset = hydra.utils.instantiate(cfg.task.dataset)
    try:
        adapter = workspace._adapter(dataset)
        logical = JointBatchedByTaskDataset(
            adapter, OmegaConf.to_container(cfg.dataloader, resolve=True), balanced=True)
        torch.manual_seed(0)
        batch = device_batch(logical[0])
        if "paired_prompt_uid" not in batch:
            raise RuntimeError("CRPA interface batch has no independent successful pair")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = policy(batch)
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite W-CRPA interface loss")
        loss.backward()
        gradients = gradient_groups(policy)
        if not all(group["finite"] for group in gradients.values()):
            raise RuntimeError("Nonfinite W-CRPA gradients")
        report = policy.get_training_report()
        progress_group = gradients.get("obs_encoder.progress_encoder")
        if (report["denominators"].get("progress", 0) <= 0
                or progress_group is None or progress_group["nonzero"] < 1):
            raise RuntimeError("CRPA progress objective has no real gradient/support")
        receipt = dict(
            status="single_real_W_CRPA_interface_passed",
            optimizer_steps=0, full_training_started=False,
            config_sha256=sha(config), normalizer_sha256=args.normalizer_sha256,
            gpu=args.gpu, prompt_uid=batch["prompt_uid"],
            paired_prompt_uid=batch.get("paired_prompt_uid"),
            third_prompt_uid=batch.get("third_prompt_uid"),
            query_uids=list(batch["query_uids"]),
            training_report=report, gradient_groups=gradients,
            privileged_training_provider_present=False,
            scope=("one real TRAIN task batch; verifies source contracts, CRPA losses and "
                   "gradients only; not recovery/task success or full-run convergence"))
        save_json(args.output / "single_interface.json", receipt)
        print(json.dumps(dict(
            status=receipt["status"], optimizer_steps=0,
            losses=report["losses"], denominators=report["denominators"])), flush=True)
    finally:
        dataset.replay_buffer.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "interface", "worker"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--selection-sha256")
    parser.add_argument("--eval-contract", type=Path)
    parser.add_argument("--eval-contract-sha256")
    parser.add_argument("--base-method-config", type=Path)
    parser.add_argument("--crpa-config", type=Path)
    parser.add_argument("--equivalent-pairs", type=Path)
    parser.add_argument("--equivalent-pairs-sha256")
    parser.add_argument("--equivalent-pairs-approval-id")
    parser.add_argument("--data-selection", type=Path)
    parser.add_argument("--data-selection-sha256")
    parser.add_argument("--bpp-root", type=Path)
    parser.add_argument("--libero-config", type=Path)
    parser.add_argument("--world-size", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--microbatch-size", type=int, default=100)
    parser.add_argument("--validation-microbatch-size", type=int, default=16)
    parser.add_argument("--loader-workers", type=int, default=2)
    parser.add_argument("--temporal-visual", action="store_true")
    parser.add_argument("--visual-chunk-size", type=int, default=64)
    parser.add_argument("--storage-root", type=Path, default=Path("/data/guanchenhao/ts_bpp"))
    parser.add_argument("--storage-budget-bytes", type=int, default=400_000_000_000)
    parser.add_argument("--storage-reserve-bytes", type=int, default=32_000_000_000)
    parser.add_argument("--resume-state", type=Path)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--normalizer", type=Path)
    parser.add_argument("--normalizer-sha256")
    args = parser.parse_args()

    if args.mode == "prepare":
        required = (
            args.selection, args.selection_sha256, args.eval_contract,
            args.eval_contract_sha256, args.base_method_config, args.crpa_config,
            args.equivalent_pairs, args.equivalent_pairs_sha256,
            args.equivalent_pairs_approval_id, args.bpp_root,
            args.libero_config, args.world_size)
        if any(value is None for value in required):
            parser.error("W-CRPA preparation requires selection/eval/base-method/CRPA/pairs/native/world inputs")
    {"prepare": prepare, "interface": interface, "worker": worker}[args.mode](args)


if __name__ == "__main__":
    main()
