"""Explicit immutable PERF15 execution migration at a published boundary.

Model/AdamW/scheduler/EMA/progress/RNG payloads stay byte-identical. Only the
source/config/run binding is republished under a new identity with provenance.
This does not stop a process, launch training, or support mid-epoch recovery.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

from omegaconf import OmegaConf, open_dict
import torch

from train_ts_crpa_fullscale import prepared_record, save_json, sha
from tsbpp.epoch_resume import configuration_identity, verify_state_directory

APPROVED_COMMIT = "5eb08d662ee1f290de36b56471ad280c24ae5e58"
CHANGED = {"temporal_visual.py", "crpa_execution.py"}
ADDED = {"visual_feature_store.py", "crpa_index_cache.py"}


def require_disjoint_roots(destinations, protected):
    def overlaps(left, right):
        return left == right or left in right.parents or right in left.parents
    paths = [Path(p).resolve() for p in destinations]
    originals = [Path(p).resolve() for p in protected]
    if any(overlaps(a, b) for i, a in enumerate(paths) for b in paths[i+1:]):
        raise ValueError("New run and source directories overlap")
    if any(overlaps(a, b) for a in paths for b in originals):
        raise ValueError("Migration output overlaps a protected original directory")


def scientific_configuration(cfg):
    data = OmegaConf.to_container(cfg, resolve=True)
    data["training_state"].pop("from_state")
    protocol = data["training_state"]["protocol"]
    protocol.pop("implementation_files")
    protocol.pop("executed_ts_package")
    protocol["native_libero_config"].pop("path")
    return data


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args])


def locked_package(root):
    paths = git(root, "ls-tree", "-r", "--name-only", APPROVED_COMMIT,
                "--", "implementation/tsbpp").decode().splitlines()
    return {path: git(root, "show", APPROVED_COMMIT + ":" + path) for path in paths}


def preflight(old_run, state, new_run, frozen, repository):
    prepared = prepared_record(old_run)
    cfg = OmegaConf.load(old_run / "resolved_config.yaml")
    if prepared["world_size"] != 6 or cfg.training.num_epochs != 7:
        raise ValueError("Require the approved six-rank seven-total-epoch Chain run")
    if sha(old_run / "resolved_config.yaml") != prepared["config_sha256"]:
        raise ValueError("Original run config changed")
    identity = configuration_identity(cfg, 6)
    record = verify_state_directory(state, identity=identity, output_dir=old_run, world_size=6)
    pending = record["boundary"] == "training_updates_complete_evaluation_pending"
    if not (0 <= record["next_epoch"] < 7 and (pending or record["next_epoch"] > 0)):
        raise ValueError("State cannot continue the approved remaining epoch budget")
    old_root = Path(prepared["source_root"])
    require_disjoint_roots((new_run, frozen), (old_run, state, old_root))
    old_files = dict(cfg.training_state.protocol.implementation_files)
    for relative, expected in old_files.items():
        if sha(old_root / relative) != expected:
            raise ValueError("Original frozen file changed: " + relative)
    package = locked_package(repository)
    old_package = {p.removeprefix("implementation/tsbpp/"): h
                   for p, h in old_files.items() if p.startswith("implementation/tsbpp/")}
    new_package = {p.removeprefix("implementation/tsbpp/"): hashlib.sha256(b).hexdigest()
                   for p, b in package.items()}
    if set(new_package) - set(old_package) != ADDED or set(old_package) - set(new_package):
        raise ValueError("Unapproved package membership change")
    changed = {p for p in old_package if old_package[p] != new_package[p]}
    if changed != CHANGED:
        raise ValueError("Unapproved implementation changes: " + repr(changed))
    # The helper computing identity must itself be the unchanged production code.
    for name in ("epoch_resume.py", "native_training_workspace.py"):
        if sha(Path(__file__).resolve().parents[1] / "implementation/tsbpp" / name) != old_package[name]:
            raise ValueError("Migration is not using the original identity/loop implementation")
    if new_run.exists() or frozen.exists():
        raise FileExistsError("Require new immutable output/source directories")
    global_progress = torch.load(state / "custom_checkpoint_0.pkl", map_location="cpu", weights_only=False)
    if any(item for item in global_progress["topk"] if item is not None):
        raise ValueError("Migration requires the approved empty epoch-selection managers")
    ranks = []
    for rank in range(6):
        saved = torch.load(state / f"rng_rank_{rank}.pt", map_location="cpu", weights_only=False)
        progress = saved["training_progress"]
        if progress["counters"]["epoch"] != record["next_epoch"] or len(saved["torch_cuda"]) != 6:
            raise ValueError("Saved rank counters or CUDA RNG topology differ")
        if progress["topk"] != global_progress["topk"]:
            raise ValueError("Per-rank selection state differs")
        if progress["workspace_metadata"] != global_progress["workspace_metadata"]:
            raise ValueError("Per-rank runtime metadata differs")
        if record["boundary"] == "training_updates_complete_evaluation_pending":
            if saved["pending_evaluation_context"]["metrics"]["epoch"] != record["next_epoch"]:
                raise ValueError("Pending validation phase differs")
        ranks.append(progress["counters"])
    if any(p != ranks[0] for p in ranks) or global_progress["counters"] != ranks[0]:
        raise ValueError("Rank progress differs")
    return prepared, cfg, record, package, ranks[0]


def migrate(old_run, state, new_run, frozen, repository):
    prepared, cfg, record, package, counters = preflight(
        old_run, state, new_run, frozen, repository)
    original_semantics = scientific_configuration(cfg)
    frozen.mkdir(parents=True)
    old_root = Path(prepared["source_root"])
    for relative, data in package.items():
        path = frozen / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    for relative in cfg.training_state.protocol.implementation_files:
        if relative.startswith("implementation/tsbpp/"):
            continue
        path = frozen / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(old_root / relative, path)
    new_run.mkdir(parents=True)
    native = new_run / "libero_config/config.yaml"
    native.parent.mkdir()
    shutil.copy2(Path(prepared["libero_config_path"]), native)
    for name in ("normalizer.pkl", "selection.json"):
        os.link(old_run / name, new_run / name)
    destination = new_run / "training_state" / state.name
    with open_dict(cfg):
        cfg.training_state.from_state = str(destination)
        cfg.training_state.protocol.native_libero_config.path = str(native)
        cfg.training_state.protocol.implementation_files = {
            str(p.relative_to(frozen)): sha(p) for p in sorted(frozen.rglob("*")) if p.is_file()}
        cfg.training_state.protocol.executed_ts_package.files = {
            str(p.relative_to(frozen / "implementation/tsbpp")): sha(p)
            for p in sorted((frozen / "implementation/tsbpp").rglob("*.py"))}
    new_identity = configuration_identity(cfg, 6)
    if scientific_configuration(cfg) != original_semantics:
        raise AssertionError("Non-execution configuration changed")
    OmegaConf.save(cfg, new_run / "resolved_config.yaml")
    partial = destination.with_name(destination.name + ".migration-incomplete")
    partial.mkdir(parents=True)
    for name in record["files"]:
        if name == "resolved_config.yaml":
            shutil.copy2(new_run / name, partial / name)
        else:
            os.link(state / name, partial / name)
    new_record = dict(record, identity=new_identity, output_dir=str(new_run),
                     created_utc=datetime.now(timezone.utc).isoformat())
    new_record["files"] = {p.name: dict(bytes=p.stat().st_size, sha256=sha(p))
                           for p in partial.iterdir()}
    (partial / "complete.json").write_text(json.dumps(new_record, indent=2) + "\n")
    verify_state_directory(partial, identity=new_identity, output_dir=new_run,
                           world_size=6, allow_unpublished=True)
    partial.rename(destination)
    copied = [name for name in record["files"] if name != "resolved_config.yaml"]
    if any(record["files"][name] != new_record["files"][name] for name in copied):
        raise AssertionError("Training payload changed")
    receipt = dict(schema="tsbpp-perf15-explicit-execution-migration-1",
        approved_commit=APPROVED_COMMIT, tool_sha256=sha(Path(__file__)),
        old_run=str(old_run), old_state=str(state), new_run=str(new_run),
        new_state=str(destination), old_identity=record["identity"], new_identity=new_identity,
        old_complete_sha256=sha(state / "complete.json"),
        new_complete_sha256=sha(destination / "complete.json"),
        changed_package_files=sorted(CHANGED), added_package_files=sorted(ADDED),
        preserved_payload_files=copied, preserved_counters=counters,
        world_size=6, total_epochs=7, remaining_epoch_budget=7-counters["epoch"],
        remaining_optimizer_epochs=7-counters["epoch"]-int(
            record["boundary"] == "training_updates_complete_evaluation_pending"),
        boundary=record["boundary"], payload_storage="immutable_hardlinks",
        executed_package=OmegaConf.to_container(cfg.training_state.protocol.executed_ts_package),
        status="state_migrated_not_training_launched")
    save_json(new_run / "execution_migration.json", receipt)
    prepared.update(source_root=str(frozen), config_sha256=sha(new_run / "resolved_config.yaml"),
                    libero_config_path=str(native), libero_config_sha256=sha(native),
                    source_commit=APPROVED_COMMIT, migration_receipt_sha256=sha(new_run / "execution_migration.json"),
                    status="execution_state_migration_prepared")
    save_json(new_run / "preparation.json", prepared)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old-run", type=Path, required=True)
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--new-run", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--repository", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    values = [p.resolve() for p in (args.old_run, args.state, args.new_run, args.frozen, args.repository)]
    if args.apply:
        result = migrate(*values)
    else:
        _, _, record, _, counters = preflight(*values)
        result = dict(status="preflight_passed_no_changes", boundary=record["boundary"], counters=counters)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
