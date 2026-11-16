"""Evaluate one pinned author BPP checkpoint through the unchanged LIBERO runner.

Only held-out published task manifests are accepted. Canonical HDF5 contains
every source test demonstration. The source's numeric demo ordering is restored
in memory to match the native converter; no replay cache or dataset copy exists.
This reference track is separate from retraining under the shared data budget.
"""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_root), str(_root / "implementation")]


import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
import random
import time

from tools.checks.check_native_policy import idle_gpu


def author_model_config(model_config, state, bpp_root):
    """Restore the public paper setting omitted by an older serialized config.

    The upstream libero_policy_dunetp.yaml explicitly documents that the paper
    models were trained without pool modality position embeddings. Never make
    up a missing weight or relax strict loading of any remaining parameters.
    """
    model_config = copy.deepcopy(model_config)
    tokenizer = model_config["obs_encoder"]["obs_encoder"]
    overrides = []
    key = "use_pool_modality_pos_embed"
    weight = "obs_encoder.obs_encoder.pool_modality_pos_embed"
    if (tokenizer.get("_target_") ==
            "behavior_prompting.train_network.model.prompt.prompt_obs_encoder.PairPromptTransformerTokenizer"
            and key not in tokenizer and weight not in state):
        import yaml
        from omegaconf import OmegaConf, open_dict
        path = bpp_root / "behavior_prompting/train_network/config/libero_policy_dunetp.yaml"
        documented = yaml.safe_load(path.read_text())["model"]["obs_encoder"]["obs_encoder"][key]
        if documented is not False:
            raise ValueError("Upstream paper-setting compatibility evidence changed")
        if OmegaConf.is_config(tokenizer):
            # Checkpoint Hydra configs retain struct=True. Open only this copied
            # node while restoring the single documented omitted field.
            with open_dict(tokenizer):
                tokenizer[key] = False
        else:
            tokenizer[key] = False
        overrides.append(dict(path="model.obs_encoder.obs_encoder." + key, value=False,
                              reason="Older author config omits the documented paper setting; weight is absent",
                              evidence_file=str(path), evidence_sha256=sha256(path)))
    return model_config, overrides


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_test_records(paths):
    if not paths:
        raise ValueError("At least one test manifest is required")
    records, receipts = [], []
    for path in paths:
        record = json.loads(path.read_text())
        if (record.get("split") != "test" or record.get("status") != "success"
                or not record.get("verified") or not record.get("canonical_published")):
            raise ValueError("Author reference requires verified held-out test manifests")
        episodes = record["episodes"]
        if (not episodes or any(e["role"] != "test" for e in episodes)
                or len(episodes) != record["selection"]["source_demo_count"]):
            raise ValueError("Test prompt pool must retain every actual source demonstration")
        if ({e["demo_key"] for e in episodes}
                != set(record["selection"]["source_demo_names"])):
            raise ValueError("Test prompt identities differ from the full source pool")
        numbers = []
        for episode in episodes:
            name = episode["demo_key"]
            if not name.startswith("demo_") or not name[5:].isdigit():
                raise ValueError("Native demo ordering requires demo_<integer> names")
            numbers.append(int(name[5:]))
        if len(set(numbers)) != len(numbers):
            raise ValueError("Repeated numeric source demo index")
        record["episodes"] = [e for _, e in sorted(zip(numbers, episodes))]
        canonical = Path(record.get("canonical_path") or record["canonical"]["path"])
        if canonical.stat().st_size != record["canonical"]["bytes"]:
            raise ValueError("Canonical size differs from verified manifest")
        if sha256(canonical) != record["canonical"]["sha256"]:
            raise ValueError("Canonical SHA differs from verified manifest")
        records.append(record)
        receipts.append(dict(manifest=str(path), manifest_sha256=sha256(path),
                             canonical=str(canonical), canonical_sha256=record["canonical"]["sha256"],
                             task_uid=record["task_uid"],
                             ordered_prompt_episode_uids=[e["episode_uid"] for e in record["episodes"]]))
    if len({r["task_uid"] for r in records}) != len(records):
        raise ValueError("Repeated task UID")
    parents = {Path(r.get("canonical_path") or r["canonical"]["path"]).parent.parent for r in records}
    if len(parents) != 1:
        raise ValueError("One invocation must use one suite's demonstration_data root")
    return records, receipts, parents.pop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--checkpoint-revision", required=True)
    parser.add_argument("--bpp-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--purpose", choices=("interface_smoke", "reference_evaluation"), required=True)
    parser.add_argument("--n-inits", type=int, default=50)
    parser.add_argument("--n-envs", type=int, default=10)
    parser.add_argument("--max-steps", type=int, help="Smoke only; reference uses checkpoint suite horizon")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if min(args.n_inits, args.n_envs) < 1 or args.n_envs > args.n_inits or args.gpu < 0:
        parser.error("Require positive init/environment counts and one physical GPU")
    if args.purpose == "reference_evaluation" and (
            args.max_steps is not None or args.n_inits != 50 or args.n_envs != 10):
        parser.error("Reference retains 50 official initial states, 10 parallel environments and native horizon")
    records, receipts, dataset_root = read_test_records(args.manifest)
    args.out.mkdir(parents=True, exist_ok=False)
    output = args.out / "result.json"
    result = dict(status="starting", purpose=args.purpose, command=sys.argv,
                  started_utc=datetime.now(timezone.utc).isoformat(), inputs=receipts,
                  checkpoint=str(args.checkpoint), checkpoint_revision=args.checkpoint_revision,
                  checkpoint_expected_sha256=args.checkpoint_sha256, tasks=[],
                  policy_or_normalizer_fitting=False, model_config_overrides=[], precision="fp32",
                  native_time_convention_unchanged=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    runner = None
    try:
        result["gpu_before_import"] = idle_gpu(args.gpu)
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        os.environ["MUJOCO_GL"] = "egl"
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["WANDB_MODE"] = "offline"
        # One private config, pointing at existing assets and the single canonical
        # suite root. No global LIBERO configuration or data symlinks are changed.
        import yaml
        lib = args.bpp_root / "deps/LIBERO/libero/libero"
        native = args.bpp_root / "behavior_prompting/train_network/env/libero"
        config_dir = args.out / "libero_config"
        config_dir.mkdir()
        config = dict(benchmark_root=str(lib), assets=str(lib / "assets"),
                      bddl_files=str(native / "bddl_files"), init_states=str(native / "init_files"),
                      datasets=str(dataset_root))
        (config_dir / "config.yaml").write_text(yaml.safe_dump(config))
        os.environ["LIBERO_CONFIG_PATH"] = str(config_dir)

        import dill
        import hydra
        import numpy as np
        from omegaconf import OmegaConf
        import torch
        from tsbpp.canonical_libero_runner import CanonicalLiberoRunner
        from behavior_prompting.train_network.utils.libero_util import discover_and_register_benchmarks

        torch.set_num_threads(4)
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        OmegaConf.register_new_resolver("eval", eval, replace=True)
        observed_hash = sha256(args.checkpoint)
        if observed_hash != args.checkpoint_sha256:
            raise ValueError("Author checkpoint does not match the pinned public file")
        result["checkpoint_observed_sha256"] = observed_hash
        payload = torch.load(args.checkpoint, map_location="cpu", pickle_module=dill)
        cfg = payload["cfg"]
        OmegaConf.save(cfg, args.out / "checkpoint_config.yaml", resolve=True)
        result.update(checkpoint_task=str(cfg.task.name), python=sys.version.split()[0],
                      torch=torch.__version__, seed=args.seed, n_envs=args.n_envs, n_inits=args.n_inits)
        suite_roots = {"liberogen_spatial_combination": "libero_gen_spatial_combination_hdf5",
                       "liberogen_goal_chain": "libero_gen_goal_chain_hdf5"}
        if suite_roots.get(str(cfg.task.name)) != dataset_root.parent.name:
            raise ValueError("Author policy suite differs from the canonical test suite")
        model_config, overrides = author_model_config(cfg.model, payload["state_dicts"]["model"], args.bpp_root)
        result["model_config_overrides"] = overrides
        OmegaConf.save(model_config, args.out / "effective_model_config.yaml", resolve=True)
        policy = hydra.utils.instantiate(model_config)
        keys = policy.load_state_dict(payload["state_dicts"]["model"], strict=True)
        del payload
        result["strict_loading"] = dict(missing=keys.missing_keys, unexpected=keys.unexpected_keys)
        result["gpu_before_inference"] = idle_gpu(args.gpu, allow_self=True)
        policy.eval().to("cuda:0")
        discover_and_register_benchmarks()
        horizon = int(args.max_steps if args.max_steps is not None else cfg.task.env_runner.max_steps)
        if horizon < 1:
            raise ValueError("Rollout horizon must be positive")
        result["max_steps_before_native_gripper_settling"] = horizon
        result["runner_execution_settings"] = dict(
            is_seen=False, n_train=0, n_test=args.n_inits, n_test_vis=1,
            n_envs=args.n_envs, max_steps=horizon,
            exec_action_horizon=int(cfg.task.env_runner.exec_action_horizon),
            vis_attention_map=False, enable_expensive_vis=False,
            attention_note="Native decoder still requests attention weights internally; this flag disables returned visualization outputs",
            native_environment_seed=7, native_prompt_sampler_seed=0)
        forbidden_cache = args.out / "forbidden-replay-cache"
        torch.cuda.reset_peak_memory_stats()
        for record in records:
            task_start = time.monotonic()
            canonical = record.get("canonical_path") or record["canonical"]["path"]
            task_out = args.out / Path(canonical).stem
            task_out.mkdir()
            runner = CanonicalLiberoRunner(
                manifest_paths=[record], task_uids=[record["task_uid"]], train_episode_uids=None,
                dataset_path=canonical, output_dir=str(task_out), shape_meta=cfg.shape_meta,
                cache_dir=str(forbidden_cache), is_seen=False, n_train=0, n_train_vis=0,
                n_test=args.n_inits, n_test_vis=1, n_envs=args.n_envs,
                max_steps=horizon, exec_action_horizon=int(cfg.task.env_runner.exec_action_horizon),
                vis_attention_map=False, vis_prompt=False, vis_actions_rollout=False,
                vis_proprio_rollout=False, vis_trajectory_video=False, render_gpu_device_id=args.gpu)
            with torch.inference_mode():
                log = runner.run(policy, enable_expensive_vis=False)
            numeric = {key: float(value) for key, value in log.items() if np.isscalar(value)}
            scores = {key: value for key, value in numeric.items() if key.startswith("score/")}
            if len(scores) != args.n_inits or any(value not in (0, 1) for value in scores.values()):
                raise ValueError("Runner did not return one binary native success score per initial state")
            result["tasks"].append(dict(task_uid=record["task_uid"], metrics=numeric,
                                        successes=int(sum(scores.values())), trials=len(scores),
                                        elapsed_seconds=time.monotonic() - task_start,
                                        media=[str(p) for p in task_out.rglob("*.mp4")]))
            runner.close()
            runner.replay_buffer.close()
            runner = None
            if forbidden_cache.exists():
                raise RuntimeError("Unexpected duplicate replay cache")
            result["status"] = "running"
            output.write_text(json.dumps(result, indent=2) + "\n")
        successes = sum(t["successes"] for t in result["tasks"])
        trials = sum(t["trials"] for t in result["tasks"])
        result.update(status="success", successes=successes, trials=trials,
                      success_fraction=successes / trials,
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved(), cache_created=False)
    except Exception as exc:
        result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if runner is not None:
            runner.close()
            runner.replay_buffer.close()
        result["finished_utc"] = datetime.now(timezone.utc).isoformat()
        output.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
