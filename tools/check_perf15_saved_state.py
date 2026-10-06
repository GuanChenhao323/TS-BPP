"""PERF15 same-batch comparison starting from a complete saved raw state.

This isolated diagnostic does not advance or modify the production run.
Reference modules are locked parent Git blobs. All counters remain recorded.
"""
import argparse
import copy
from contextlib import contextmanager, ExitStack
import hashlib
import json
import pickle
import random
from pathlib import Path
import subprocess
import sys
import types
from types import SimpleNamespace
from unittest.mock import patch

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from accelerate.utils import send_to_device

from check_perf08_joint_reference import check_arrays, snapshot_gradients, rng_receipt
from train_ts_crpa_fullscale import prepared_record, save_json, sha
from tsbpp import temporal_visual, crpa_execution
from tsbpp.epoch_resume import verify_state_directory, configuration_identity
from tsbpp.joint_workspace import JointTrainPolicyWorkspace, joint_execution_source_receipt
from tsbpp.logical_batch_gradients import backward_joint_logical_batch
from tsbpp.joint_task_batching import JointSourcePlan
from tsbpp.canonical_joint_batch import QueryStart

REFERENCES = {
    "temporal_visual": "4acfba81268c2b5578eca4b8cd1bd4477de87847",
    "crpa_execution": "bc2e3c92103cb1cde1557e8fb64fc13c5db3b1b4",
}


def reference_module(name, blob):
    root = Path(__file__).resolve().parents[1]
    raw = subprocess.check_output(["git", "-C", str(root), "cat-file", "blob", blob])
    actual = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
    if actual != blob:
        raise ValueError("Reference blob differs")
    module = types.ModuleType("perf15_reference_" + name)
    module.__file__ = "git-blob:" + blob
    module.__package__ = "tsbpp"
    sys.modules[module.__name__] = module
    exec(compile(raw, module.__file__, "exec"), module.__dict__)
    return module


@contextmanager
def execution_modules(modules):
    import tsbpp
    old = {name: sys.modules["tsbpp." + name] for name in modules}
    for name, module in modules.items():
        sys.modules["tsbpp." + name] = module
        setattr(tsbpp, name, module)
    try:
        yield
    finally:
        for name, module in old.items():
            sys.modules["tsbpp." + name] = module
            setattr(tsbpp, name, module)


def restore_diagnostic_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    torch.cuda.set_rng_state(state["torch_cuda"][0])


def longest_native_triplet(source, replay):
    refs = replay.episodes
    lengths = {ref.episode_uid: int(length) for ref, length in zip(refs, replay.logical_episode_lengths)}
    choices = []
    for task_name, (positions, episodes, prompts) in source._plans.items():
        eligible = {refs[int(ep)].episode_uid for ep in prompts}
        for primary in prompts:
            uid = refs[int(primary)].episode_uid
            alternatives = source.adapter.pair_provider.choose_independent_prompt_uids(
                uid, eligible - {uid}, count=2)
            if len(alternatives) != 2:
                continue
            chunks = sum((lengths[x] + 19) // 20 for x in (uid, *alternatives))
            choices.append((chunks, task_name, uid, alternatives))
    if not choices:
        raise ValueError("No production-reachable independent prompt triplet")
    return max(choices)


def longest_triplet_batch(source, selection):
    _, task_name, primary, alternatives = selection
    positions, episodes, _ = source._plans[task_name]
    excluded = {primary, *alternatives}
    eligible = positions[np.asarray([source._episode_uids[int(ep)] not in excluded
                                    for ep in episodes], dtype=bool)]
    selected = eligible[torch.randperm(len(eligible))[:100].numpy()]
    if len(selected) != 100:
        raise ValueError("Longest triplet cannot supply a full batch100")
    queries = tuple(QueryStart(source._episode_uids[int(row[1])], int(row[0]))
                    for row in source._indices[selected])
    plan = JointSourcePlan(task_name, primary, queries, alternatives[0], alternatives[1],
                           tuple(int(x) for x in selected))
    batch = source.materialize_plan(plan)
    chunks = sum(int(batch[prefix + "prompt"]["chunk_valid"].sum())
                 for prefix in ("", "paired_", "third_"))
    if chunks != selection[0]:
        raise ValueError("Ranked logical prompt chunks differ from actual materialization")
    return batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batches-to-inspect", type=int, default=1)
    parser.add_argument("--longest-native-triplet", action="store_true")
    args = parser.parse_args()
    if args.batches_to_inspect < 1 or args.out.exists():
        raise ValueError("Require positive batch inspection count and fresh output")
    torch.set_num_threads(4)
    prepared = prepared_record(args.run)
    cfg = OmegaConf.load(args.run / "resolved_config.yaml")
    if sha(args.run / "resolved_config.yaml") != prepared["config_sha256"]:
        raise ValueError("Run config changed")
    # Exact saved identity is verified against the immutable original manifest;
    # the complete source package hashes are independently verified below.
    state_record = json.loads((args.state / "complete.json").read_text())
    old_root = Path(prepared["source_root"])
    for relative, expected in cfg.training_state.protocol.implementation_files.items():
        if sha(old_root / relative) != expected:
            raise ValueError("Original frozen source changed: " + relative)
    if configuration_identity(cfg, 6) != state_record["identity"]:
        raise ValueError("Original config/source identity differs from saved state")
    verify_state_directory(args.state, identity=configuration_identity(cfg, 6),
                           output_dir=args.run, world_size=6)
    saved = torch.load(args.state / "rng_rank_0.pt", map_location="cpu", weights_only=False)
    counters = saved["training_progress"]["counters"]
    if counters["epoch"] != state_record["next_epoch"]:
        raise ValueError("State counters disagree")
    args.out.mkdir()
    torch.manual_seed(int(cfg.training.seed))
    np.random.seed(int(cfg.training.seed))
    random.seed(int(cfg.training.seed))
    policy = hydra.utils.instantiate(cfg.model)
    policy.load_state_dict(torch.load(args.state / "pytorch_model.bin",
                                      map_location="cpu", weights_only=False))
    dataset = hydra.utils.instantiate(cfg.task.dataset)
    policy.register_training_split_info(dataset.get_training_split_info())
    with (args.run / "normalizer.pkl").open("rb") as stream:
        policy.set_normalizer(pickle.load(stream))
    initial = copy.deepcopy(policy.state_dict())
    adapter, loader_cfg = JointTrainPolicyWorkspace.make_train_batch_dataset(
        SimpleNamespace(cfg=cfg, _adapter=lambda ds: JointTrainPolicyWorkspace._adapter(
            SimpleNamespace(cfg=cfg), ds)), cfg, dataset,
        OmegaConf.to_container(cfg.dataloader, resolve=True), None)
    # Engineering source sampling is fixed and labeled; this is not claimed
    # to reproduce a historical update or the production distributed sampler.
    loader = DataLoader(adapter.source, **loader_cfg)
    longest = longest_native_triplet(adapter.source, dataset.replay_buffer) if args.longest_native_triplet else None
    batches = (longest_triplet_batch(adapter.source, longest) for _ in range(args.batches_to_inspect)) if longest is not None else loader
    selected, selected_score, scanned = None, -1, []
    for index, raw in enumerate(batches):
        probe = temporal_visual.StepVisualBatch(policy, raw,
            global_seed=int(cfg.training.seed), optimizer_step=counters["global_step"],
            deduplicate=True, checkpoint_frames=cfg.joint_training.visual_protocol.checkpoint_frames)
        score = sum(len({member[2] for member in members}) for members in probe.groups.values())
        # Actual visual report, not this source score, establishes unique frames.
        scanned.append(dict(batch=index, unique_augmented_frame_count=score,
                            prompt_uid=raw["prompt_uid"],
                            prompt_chunks=[int(raw[prefix+"prompt"]["chunk_valid"].sum())
                                for prefix in ("", "paired_", "third_")]))
        del probe
        if selected is None or score > selected_score:
            selected, selected_score = raw, score
        if index + 1 >= args.batches_to_inspect:
            break
    if len(selected["query_uids"]) != 100 or "third_pair_supervision" not in selected:
        raise ValueError("Require full real triplet batch100")
    batch = send_to_device(selected, "cuda")
    refs = {name: reference_module(name, blob) for name, blob in REFERENCES.items()}
    candidate = {"temporal_visual": temporal_visual, "crpa_execution": crpa_execution}
    summary = dict(scope="Same real batch100 at saved raw parameters, AdamW/EMA and rank-zero RNG. Isolated CUDA process; not six-rank resume or historical spike replay.",
                   state_identity=state_record["identity"], restored_counters=counters,
                   reference_blobs=REFERENCES, scanned_batches=scanned, cases={},
                   longest_native_triplet=longest,
                   query_unique_frame_scope="maximum observed among declared inspected batches; not exhaustive all query combinations",
                   diagnostic_sha256=sha(Path(__file__)),
                   executed_candidate_package=joint_execution_source_receipt(),
                   production_scheduler_updated=False)
    prior = None
    for mode, modules in (("reference", refs), ("candidate", candidate)):
        policy.load_state_dict(initial)
        policy.cuda().train()
        policy.zero_grad(set_to_none=True)
        options = OmegaConf.to_container(cfg.optimizer, resolve=True)
        for key in ("lr", "obs_encoder_lr"):
            if key in options:
                options[key] *= 6
        optimizer = policy.get_optimizer(**options)
        optimizer.load_state_dict(torch.load(args.state / "optimizer.bin",
                                             map_location="cpu", weights_only=False))
        ema = hydra.utils.instantiate(cfg.ema, parameters=policy.parameters())
        ema.load_state_dict(torch.load(args.state / "custom_checkpoint_1.pkl",
                                       map_location="cpu", weights_only=False))
        ema.to("cuda")
        if ema.optimization_step != counters["num_grad_steps"]:
            raise ValueError("Saved EMA counter differs")
        policy.runtime_config = type(policy.runtime_config)(
            **saved["training_progress"]["workspace_metadata"]["runtime_settings"])
        restore_diagnostic_rng(saved)
        torch.cuda.reset_peak_memory_stats()
        forward_calls = {}
        instrumentation = ExitStack()
        hooked = set()
        for name, model in policy.obs_encoder.current_encoder.key_model_map.items():
            if id(model) in hooked:
                continue
            hooked.add(id(model))
            forward_calls[name] = 0
            original = model.forward_features
            def count(*inputs, key=name, function=original, **kwargs):
                forward_calls[key] += 1
                return function(*inputs, **kwargs)
            instrumentation.enter_context(patch.object(model, "forward_features", count))
        with instrumentation, execution_modules(modules):
            visual = cfg.joint_training.visual_protocol
            result = backward_joint_logical_batch(
                policy, policy, batch, microbatch_size=100,
                autocast=lambda: torch.autocast("cuda", dtype=torch.bfloat16),
                visual_protocol=dict(global_seed=int(cfg.training.seed),
                    optimizer_step=counters["global_step"], deduplicate=visual.deduplicate,
                    checkpoint_frames=visual.checkpoint_frames))
        end_rng = rng_receipt()
        grads = snapshot_gradients(policy)
        norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), cfg.training.clip_grad_norm)
        clipped = snapshot_gradients(policy)
        optimizer.step()
        ema.step(policy.parameters())
        current = dict(raw=grads, clipped=clipped,
                       params={n:p.detach().cpu().clone() for n,p in policy.named_parameters()},
                       ema={str(i):p.detach().cpu().clone() for i,p in enumerate(ema.shadow_params)})
        report = dict(loss=result["loss"], losses=result["losses"],
                      denominators=result["denominators"], end_rng=end_rng,
                      visual=result["temporal_visual"], visual_forward_calls=forward_calls,
                      pre_clip_gradient_norm=float(norm), ema_step=ema.optimization_step,
                      peak_allocated=torch.cuda.max_memory_allocated(),
                      peak_reserved=torch.cuda.max_memory_reserved())
        summary["cases"][mode] = report
        save_json(args.out / (mode + ".json"), report)
        if mode == "reference":
            prior = current
        else:
            reference = summary["cases"]["reference"]
            if end_rng != reference["end_rng"] or result["denominators"] != reference["denominators"]:
                raise AssertionError("RNG or denominators differ")
            for key in ("forward_frame_references", "unique_augmented_frames", "groups", "branches"):
                if report["visual"][key] != reference["visual"][key]:
                    raise AssertionError("Physical sources/augmentation differ: " + key)
            for key, value in reference["losses"].items():
                if not np.isclose(value, report["losses"][key], atol=.02, rtol=.02):
                    raise AssertionError("Loss differs: " + key)
            comparisons = {k:check_arrays(prior[k], current[k], .02, .02)
                           for k in ("raw", "clipped")}
            comparisons.update({k:check_arrays(prior[k], current[k], 3e-4, .02)
                                for k in ("params", "ema")})
            summary["comparisons"] = comparisons
            save_json(args.out / "acceptance.json", summary)
            if any(item["mismatching_coordinates"] for item in comparisons.values()):
                raise AssertionError("Existing numerical tolerance exceeded")
            if (report["visual"]["visual_activation_storage"] != "retained"
                    or report["visual"]["visual_activation_checkpointing"] is not False):
                raise AssertionError("Visual recomputation was not disabled")
            expected_calls = sum(x["forward_calls"] for x in report["visual"]["backbone_batches"])
            if sum(forward_calls.values()) != expected_calls:
                raise AssertionError("Visual backward replay detected")
        del optimizer, ema, result, current, grads, clipped
        policy.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
    summary["status"] = "saved_raw_state_batch100_execution_equivalence_passed"
    save_json(args.out / "acceptance.json", summary)
    dataset.replay_buffer.close()
    print(summary["status"], flush=True)


if __name__ == "__main__":
    main()
