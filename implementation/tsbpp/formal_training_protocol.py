"""CPU-only budget guard for the pinned original BPP LIBERO-Gen recipes.

Call before the native workspace multiplies learning rates by world size.
This validates configuration, not dataset coverage, actual loader length,
successful completion, or equivalence of different world sizes/data subsets.
It neither imports a policy nor starts training or downloads anything.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf


PINNED_BPP_COMMIT = "ec29e62dde999ac3423df7d99a773c1dd28b480e"
CONFIG_RELATIVE = "behavior_prompting/train_network/config"
SUITES = {"combination": "liberogen_spatial_combination", "chain": "liberogen_goal_chain"}
SCHEMA = "tsbpp-official-training-protocol-1"
WORKSPACE_ADAPTERS = {
    "tsbpp.cross_episode_workspace.CrossEpisodeTrainPolicyWorkspace",
    "tsbpp.resumable_workspace.ResumableCrossEpisodeTrainPolicyWorkspace",
}
DATASET_ADAPTERS = {
    "tsbpp.canonical_libero_dataset.CanonicalLiberoDataset",
    "tsbpp.cross_episode_batching.BatchPairedCanonicalDataset",
}
DATASET_ADAPTATION_KEYS = {
    "_target_", "manifest_paths", "task_uids", "role", "train_episode_uids",
    "expected_train_demos", "expected_val_demos", "path_overrides", "max_open_files",
    "strict_distinct_episode", "time_protocol", "causal_sidecar_manifest",
    "causal_sidecar_sha256", "cache_dir", "use_cache", "overwrite_cache", "val_ratio",
    "dataset_name", "name_suffix", "include_file_filters",
    "additional_manifest_paths", "additional_train_episode_uids",
    "additional_val_episode_uids",
}
TRAINING_STATE_KEYS = {"protocol", "save_every", "save_final", "from_state", "stop_after_epoch", "keep_last", "storage_budget"}


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _git(root, *args):
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True).stdout


def _official_sources(root):
    commit = _git(root, "rev-parse", "HEAD").decode().strip()
    if commit != PINNED_BPP_COMMIT:
        raise ValueError("BPP revision changed; explicitly review a new official protocol")
    names = _git(root, "ls-files", "--", CONFIG_RELATIVE).decode().splitlines()
    names = sorted(name for name in names if name.endswith((".yaml", ".yml")))
    actual = {str(path.relative_to(root)) for path in (root / CONFIG_RELATIVE).rglob("*")
              if path.is_file() and path.suffix in {".yaml", ".yml"}}
    if not names or actual != set(names):
        raise ValueError("Official configuration tree contains missing or untracked YAML files")
    files = {}
    for name in names:
        raw = (root / name).read_bytes()
        if raw != _git(root, "show", commit + ":" + name):
            raise ValueError("Official configuration source was modified: " + name)
        files[name] = {"sha256": _digest(raw), "bytes": len(raw)}
    return {"bpp_commit": commit, "config_root": str(root / CONFIG_RELATIVE),
            "config_tree_files": files,
            "scope": "All original config YAML files, including files unused by this composition",
            "config_tree_sha256": _digest(json.dumps(files, sort_keys=True).encode())}


@dataclass(frozen=True)
class OfficialProtocol:
    suite: str
    cfg: object
    provenance: dict


def load_official_protocol(bpp_root, suite):
    """Compose original Hydra task + modifier; reject edited official sources."""
    if suite not in SUITES:
        raise ValueError("suite must be combination or chain")
    root = Path(bpp_root).resolve()
    sources = _official_sources(root)
    task = SUITES[suite]
    overrides = ["task=" + task, "+modifiers=libero/" + task]
    # This is exactly the resolver registered by native train.py. Configs were
    # checked against the pinned Git revision before this trusted evaluation.
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    with initialize_config_dir(version_base="1.2", config_dir=str(root / CONFIG_RELATIVE)):
        cfg = compose(config_name="libero_policy_dunetp", overrides=overrides)
        OmegaConf.resolve(cfg)
    OmegaConf.set_readonly(cfg, True)
    return OfficialProtocol(suite, cfg, {**sources, "config_name": "libero_policy_dunetp",
                                        "hydra_overrides": overrides})


def _flatten(value, prefix=""):
    if isinstance(value, dict) and value:
        result = {}
        for key, item in value.items():
            result.update(_flatten(item, prefix + "." + key if prefix else key))
        return result
    return {prefix: value}


def _same(left, right):
    # Distinguish bool/int and int/float; reject NaN configuration values.
    return json.dumps(left, sort_keys=True, allow_nan=False) == json.dumps(right, sort_keys=True, allow_nan=False)


def _allowed_difference(path):
    """Only declared non-optimization adaptations; every accepted diff is logged."""
    if path == "_target_":
        return "reviewed native workspace adapter"
    if path.startswith("task.dataset.") and path.split(".")[2] in DATASET_ADAPTATION_KEYS:
        return "canonical data/split/cache adapter; selection requires its own audit"
    if path.startswith("task.env_runner.") or path.startswith("rollout."):
        return "evaluation plumbing, separate from training budget"
    if path.startswith("checkpoint."):
        return "checkpoint publication/validation selection"
    if path.startswith(("logging.", "multi_run.")) or path in {"name", "exp_name", "group_tag"}:
        return "run metadata"
    if path in {"task.include_file_filters", "task.unseen_include_file_filters",
                "task.train_rollout_max_tasks", "task.unseen_rollout_max_tasks"}:
        return "explicit data/evaluation selection requiring separate audit"
    if path.startswith("training.rollout.") or path in {
            "training.rollout_every", "training.sample_every",
            "training.tqdm_interval_sec", "training.group_dataloader_by_task.log_frequency"}:
        return "evaluation/reporting cadence"
    if path in {name + ".num_workers" for name in ("dataloader", "val_dataloader")}:
        return "per-process loader worker count"
    if path.startswith("training_state.") and path.split(".")[1] in TRAINING_STATE_KEYS:
        return "full epoch-boundary state persistence, without early stop"
    if path in {"debug", "training.debug", "stop_after_epoch", "training.stop_after_epoch"}:
        return "disabled engineering control"
    return None


def validate_formal_training_config(candidate, protocol, *, world_size, debug=False, stop_after_epoch=None):
    """Fail on budget drift; return exact official values and all accepted diffs.

    ``debug``/``stop_after_epoch`` must include external launcher controls too.
    This cannot detect a caller that truncates the loader outside configuration.
    """
    if type(world_size) is not int or not 1 <= world_size <= 8:
        raise ValueError("Require explicit world_size within the authorized 1..8 physical GPUs")
    if debug is not False or stop_after_epoch is not None:
        raise ValueError("Formal training forbids debug/stop_after_epoch truncation")
    expected = OmegaConf.to_container(protocol.cfg, resolve=True)
    actual = OmegaConf.to_container(candidate, resolve=True) if OmegaConf.is_config(candidate) else candidate
    if not isinstance(actual, dict):
        raise ValueError("Candidate must be a resolved configuration mapping")
    left, right = _flatten(expected), _flatten(actual)
    changes, errors = [], []
    for path in sorted(set(left) | set(right)):
        value = right.get(path)
        if path.rsplit(".", 1)[-1] in {"debug", "debug_mode"} and value not in (False, None):
            errors.append(path + ": debug is forbidden")
        if path.rsplit(".", 1)[-1] in {"stop_after_epoch", "stop_after_steps", "max_train_steps"} and value is not None:
            errors.append(path + ": truncation is forbidden")
        if path in left and path in right and _same(left[path], right[path]):
            continue
        category = _allowed_difference(path)
        if category is None or (path in left and path not in right):
            errors.append(path + ": differs from the original recipe")
        else:
            changes.append({"path": path, "official_present": path in left,
                            "official": left.get(path), "candidate": value, "category": category})
    if actual.get("_target_") not in {expected["_target_"], *WORKSPACE_ADAPTERS}:
        errors.append("_target_: unreviewed workspace")
    dataset = actual.get("task", {}).get("dataset", {})
    if dataset.get("_target_") not in {expected["task"]["dataset"]["_target_"], *DATASET_ADAPTERS}:
        errors.append("task.dataset._target_: unreviewed data adapter")
    if dataset.get("_target_") in DATASET_ADAPTERS:
        if dataset.get("use_cache") is not False or dataset.get("val_ratio") != 0.0 or dataset.get("role") != "train":
            errors.append("canonical adapter requires train role, fixed split val_ratio=0, use_cache=false")
    for name in ("dataloader", "val_dataloader"):
        workers = actual.get(name, {}).get("num_workers")
        if type(workers) is not int or not 0 <= workers <= 8:
            errors.append(name + ".num_workers: require 0..8 workers per process")
    training = actual.get("training", {})
    for name in ("rollout_every", "sample_every"):
        if training.get(name) not in {expected["training"][name], -1}:
            errors.append("training." + name + ": only original cadence or disabled diagnostics")
    if training.get("val_every") != expected["training"]["val_every"]:
        errors.append("training.val_every: require the original validation cadence")
    topk = actual.get("checkpoint", {}).get("topk", {})
    if topk.get("monitor_key") == "val_loss":
        if topk.get("mode") != "min" or type(topk.get("k")) is not int or topk["k"] < 0:
            errors.append("Validation monitor requires min val_loss and k>=0")
        # k==0 is the CVPR R1 fixed-final protocol: validation is reported
        # during training but never selects an epoch. The native workspace still
        # publishes latest.ckpt on the final epoch with EMA weights copied in.
    elif any(not _same(topk.get(key), expected["checkpoint"]["topk"][key]) for key in ("monitor_key", "mode", "k")):
        errors.append("Checkpoint selection may only retain the official rule or use min val_loss")
    if training.get("rollout_every") == -1 and topk.get("monitor_key") != "val_loss":
        errors.append("Disabling in-training rollouts requires the val_loss monitor namespace")
    if errors:
        raise ValueError("Formal BPP protocol rejected:\n" + "\n".join(errors))
    batch = expected["dataloader"]["batch_size"]
    base_lr = expected["optimizer"]["lr"]
    return {"schema": SCHEMA, "status": "validated_configuration_only", "suite": protocol.suite,
            "official_training": expected["training"], "official_optimizer": expected["optimizer"],
            "official_ema": expected["ema"], "official_dataloader": expected["dataloader"],
            "official_val_dataloader": expected["val_dataloader"], "world_size": world_size,
            "native_global_batch_size": batch * world_size,
            "native_global_batch_is_nominal": True,
            "native_scaled_lr_argument": base_lr * world_size,
            "accepted_changes": changes, "official_sources": protocol.provenance,
            "limits": ["Validate before native LR multiplication by world_size",
                       "Different data subsets/world sizes do not imply equal total steps or compute",
                       "Global batch above is configured nominal size; verify actual per-rank loader batches",
                       "Dataset identity/coverage, actual epoch completion and runtime launch flags need separate verification"]}


def write_official_audit(bpp_root, out_dir):
    """Write two small resolved originals plus their exact source SHA receipts."""
    protocols = [load_official_protocol(bpp_root, suite) for suite in SUITES]
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=False)
    records = {}
    for protocol in protocols:
        path = output / (protocol.suite + ".official.resolved.yaml")
        raw = OmegaConf.to_yaml(protocol.cfg, resolve=True).encode()
        with path.open("xb") as stream:
            stream.write(raw)
        records[protocol.suite] = {"resolved_path": str(path.resolve()), "resolved_sha256": _digest(raw),
                                  "resolved_bytes": len(raw),
                                  **validate_formal_training_config(protocol.cfg, protocol, world_size=1)}
    report = {"schema": SCHEMA, "created_utc": datetime.now(timezone.utc).isoformat(),
              "purpose": "Original configuration capture only; no training has been launched",
              "tool_sha256": _digest(Path(__file__).read_bytes()), "suites": records}
    with (output / "manifest.json").open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bpp-root", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    report = write_official_audit(args.bpp_root, args.out_dir)
    print(json.dumps({suite: {"epochs": item["official_training"]["num_epochs"],
                              "batch_size": item["official_dataloader"]["batch_size"],
                              "resolved_sha256": item["resolved_sha256"]}
                      for suite, item in report["suites"].items()}, indent=2))
