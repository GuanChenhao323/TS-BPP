"""Read-only audit of existing TRAIN prompt requirement declarations.

Enumerates distinct-UID prompt/query combinations without approving semantic
compatibility, path diversity or success. Reuses the exact native BDDL parser.
No HDF5 array payload, policy, simulation rollout or training label is produced.
"""

import sys
from pathlib import Path

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def native_parser(path):
    spec = importlib.util.spec_from_file_location("tsbpp_audit_native_bddl_parser", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canonical-root", required=True, type=Path)
    parser.add_argument("--bddl-root", required=True, type=Path)
    parser.add_argument("--native-parser", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError("Preserve prior audit evidence")
    official = native_parser(args.native_parser)
    summaries, rows, by_goal = {}, [], defaultdict(list)
    split_sources = {}
    excluded = Counter()
    seen_sources, seen_tasks = set(), set()
    for manifest in sorted(args.canonical_root.rglob("*.hdf5.manifest.json")):
        raw = manifest.read_bytes()
        m = json.loads(raw)
        if m["split"] != "train":
            excluded[m["split"]] += 1
            continue
        if m["status"] != "success" or not m["verified"] or not m["canonical_published"]:
            raise ValueError("Require verified published source metadata")
        source = Path(m["canonical"]["path"])
        if str(source) in seen_sources or m["task_uid"] in seen_tasks:
            raise ValueError("Duplicate task or canonical source manifest")
        seen_sources.add(str(source))
        seen_tasks.add(m["task_uid"])
        if source.resolve() != source or not source.is_relative_to(args.canonical_root.resolve()):
            raise ValueError("Canonical source escapes the named root")
        if source.stat().st_size != m["canonical"]["bytes"]:
            raise ValueError("Canonical size changed since publication")
        group = source.parent.name
        name = source.stem.removesuffix("_demo")
        bddl = args.bddl_root / group / (name + ".bddl")
        metadata = args.bddl_root / group / "task_metadata.yaml"
        if group not in split_sources:
            split_sources[group] = yaml.safe_load(metadata.read_text())
        declaration = split_sources[group]["tasks"][name]
        steps = declaration["execution_steps"]
        if not steps or any(not isinstance(x, str) or not x.strip() for x in steps):
            raise ValueError("Require explicit nonempty native execution steps")
        problem = official.robosuite_parse_problem(str(bddl))
        goals = sorted(problem["goal_state"], key=canonical_json)
        if not goals:
            raise ValueError("Require explicit native goal predicates")
        ids = m["selection"]["episode_uids"]["train"]
        names = m["selection"]["partitions"]["train"]
        if len(ids) != len(names) or len(set(ids)) != len(ids) or len(set(names)) != len(names):
            raise ValueError("Training UIDs and source demo names must be distinct and bound")
        episodes = {e["demo_key"]: e for e in m["episodes"]}
        if len(episodes) != len(m["episodes"]):
            raise ValueError("Duplicate source demo key")
        if any(episodes[n]["episode_uid"] != uid for n, uid in zip(names, ids)):
            raise ValueError("Training UID does not bind its declared source demo")
        if any(episodes[n]["role"] != "train" for n in names):
            raise ValueError("Manifest role disagreement")
        with h5py.File(source, "r") as f:
            actual = set(f["data"])
            if not set(names) <= actual:
                raise ValueError("Source is missing a declared training demo")
            attrs = {n: sorted(f["data"][n].attrs.keys()) for n in names}
            keys = {n: sorted(f["data"][n].keys()) for n in names}
        n = len(ids)
        total = n * max(0, n - 1) * max(0, n - 2)
        row = dict(task_uid=m["task_uid"], group=group, source_path=str(source),
                   source_manifest=str(manifest), source_manifest_sha256=hashlib.sha256(raw).hexdigest(),
                   published_source_sha256=m["canonical"]["sha256"],
                   source_sha256_recomputed=False, byte_size_verified=True,
                   native_bddl=str(bddl), bddl_sha256=digest(bddl),
                   metadata_path=str(metadata), metadata_sha256=digest(metadata),
                   train_episode_count=n, ordered_distinct_uid_triples=total,
                   execution_steps=steps, goal_state=goals,
                   object_of_interest=problem["obj_of_interest"],
                   actions_from=declaration.get("actions_from"),
                   actions_from_steps=declaration.get("actions_from_steps", []),
                   grasps_from=declaration.get("grasps_from", {}),
                   raw_demo_attribute_keys=sorted({k for v in attrs.values() for k in v}),
                   raw_demo_dataset_keys=sorted({k for v in keys.values() for k in v}),
                   success_semantically_verified=False, path_diversity_verified=False,
                   compatible_training_pairs_approved=0)
        rows.append(row)
        goal_key = canonical_json(goals)
        by_goal[goal_key].append(row)
        s = summaries.setdefault(group, dict(tasks=0, train_episodes=0, ordered_distinct_uid_triples=0,
                                            actions_from_tasks=0, grasps_from_tasks=0))
        s["tasks"] += 1
        s["train_episodes"] += n
        s["ordered_distinct_uid_triples"] += total
        s["actions_from_tasks"] += bool(row["actions_from"])
        s["grasps_from_tasks"] += bool(row["grasps_from"])
    collisions = []
    for members in by_goal.values():
        signatures = {canonical_json(r["execution_steps"]) for r in members}
        if len(signatures) > 1:
            collisions.append(dict(goal_state=members[0]["goal_state"],
                task_count=len(members), different_ordered_step_sequences=len(signatures),
                tasks=[dict(task_uid=r["task_uid"], execution_steps=r["execution_steps"]) for r in members]))
    implementation = Path(__file__).resolve().parents[2] / "implementation/tsbpp"
    report = dict(schema="original-train-prompt-requirement-support-1",
        created_utc=datetime.now(timezone.utc).isoformat(),
        scope="All existing TRAIN manifests and HDF5 metadata; no array payload or semantic label approval",
        groups=summaries, tasks_checked=len(rows), train_episodes=sum(r["train_episode_count"] for r in rows),
        ordered_distinct_uid_triples=sum(r["ordered_distinct_uid_triples"] for r in rows),
        excluded_manifest_counts=dict(excluded), test_hdf5_opened=0,
        same_goal_declaration_different_execution_groups=len(collisions),
        goal_collision_examples=collisions[:5],
        compatible_training_pairs_approved=0, arrays_read=0, formal_training_started=False,
        new_rollouts=0, production_architecture_changed=False,
        limits=["Distinct UIDs do not prove independent generation or valid alternative paths.",
                "Same task or goal predicate text does not qualify prompt compatibility for a fixed query.",
                "Goal-declaration collisions can have different region or scene geometry; no physical equivalence is claimed.",
                "Execution steps are native generation requirements, not model inputs or observed stage labels.",
                "Published data hashes are recorded, not recomputed over all array payloads.",
                "Endpoint and history input fairness, reviewed window labels and learned recovery remain unverified."],
        source_hashes={str(p): digest(p) for p in
            [Path(__file__), args.native_parser, implementation / "canonical_joint_batch.py",
             implementation / "structured_training.py", implementation / "structured_supervision.py"]})
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "tasks.json").write_text(json.dumps(rows, indent=2) + "\n")
    report["tasks_sha256"] = digest(args.output_dir / "tasks.json")
    labels = ["Chain first", "Chain second", "Chain composed", "Combination"]
    ordered_groups = ["libero_goal_chain_firststep_view", "libero_goal_chain_secondstep_view",
                      "libero_goal_chain_selected_inverse_view", "libero_spatial_selected_combinations_inverse_view"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    values = [summaries[g]["train_episodes"] for g in ordered_groups]
    axes[0].bar(labels, values, color="tab:blue")
    axes[0].set(title="Existing TRAIN demonstrations", ylabel="Count")
    for i, v in enumerate(values):
        axes[0].text(i, v, str(v), ha="center", va="bottom")
    axes[1].bar(["Distinct UID triples", "Approved compatible pairs"],
                [report["ordered_distinct_uid_triples"], 0], color=["tab:gray", "tab:orange"])
    axes[1].set(title="Structural possibilities are not semantic approvals", ylabel="Count")
    axes[1].text(0, report["ordered_distinct_uid_triples"], str(report["ordered_distinct_uid_triples"]),
                 ha="center", va="bottom")
    axes[1].text(1, 0, "0\nNot yet qualified", ha="center", va="bottom")
    for ax in axes:
        ax.tick_params(axis="x", labelrotation=15)
        ax.margins(y=0.2)
    fig.tight_layout()
    fig.savefig(args.output_dir / "prompt_requirement_support.png", dpi=150)
    plt.close(fig)
    report["plot_sha256"] = digest(args.output_dir / "prompt_requirement_support.png")
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("tasks_checked", "train_episodes",
        "ordered_distinct_uid_triples", "same_goal_declaration_different_execution_groups",
        "compatible_training_pairs_approved", "arrays_read", "test_hdf5_opened")}))


if __name__ == "__main__":
    main()
