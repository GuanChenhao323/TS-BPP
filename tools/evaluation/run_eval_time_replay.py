"""Prepare/execute fixed TEST timing diagnostics; never publish an R1 contract.

Prepare reads only the pinned lowdim audit metadata and small BPP source/BDDL
files. Execution alone reads the selected canonical files and invokes the
unchanged alignment probe. Selection is SHA256(episode_uid), two per exact
source group, fixed before any replay result. No failed sample is replaced.
"""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_root), str(_root / "implementation")]


import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
import resource
import subprocess

from tools.audits.libero_alignment_probe import DEFAULT_LIBERO_ASSET_MARKER, parse_indices
from tools.audits.run_libero_alignment_suite import gpu_check

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "implementation"))
from tsbpp.source_stratum_contract import check_lowdim_evidence


SCHEMA = "tsbpp-eval-time-replay-plan-1"
ANCHORS = "0,1,5,6,mid,last"
SOURCE_FILES = ("behavior_prompting/train_network/env/libero/env_wrapper.py",
                "deps/LIBERO/libero/libero/utils/utils.py")
METADATA_FILES = {"snapshot.json": "snapshot_sha256", "time_evidence.jsonl": "time_evidence_sha256",
                  "source_groups.json": "source_groups_sha256"}


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verified(path, expected):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Pinned input SHA256 changed: {path}")
    return raw


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def save_report(path, value):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def markers_for(signature):
    if signature["unclassified_asset_paths"]:
        raise ValueError("Unclassified XML asset paths require review before replay")
    markers = []
    for prefix in signature["libero_xml_asset_prefixes"]:
        known = next((suffix for suffix in (DEFAULT_LIBERO_ASSET_MARKER, "/chiliocosm/assets/")
                      if prefix.endswith(suffix)), None)
        if known is None:
            raise ValueError("Unreviewed historical XML asset prefix")
        markers.append(known)
    if not markers:
        raise ValueError("No reviewed LIBERO asset prefix in source signature")
    return sorted(set(markers))


def read_audit(metadata_dir, summary_sha256):
    root = Path(metadata_dir)
    summary = json.loads(verified(root / "summary.json", summary_sha256))
    if (summary.get("status") != "completed_pending_source_review"
            or summary.get("usable_causal_contract") is not False
            or summary.get("rejected_uids") != [] or summary.get("task_count") != 20
            or summary.get("episode_count") != 1000 or summary.get("source_group_count") != 7
            or summary.get("rgb_action_payload_read") is not False
            or summary.get("training_or_normalizer_fitting") is not False
            or summary.get("semantic_labels_generated") is not False):
        raise ValueError("Require the complete pending 20-task/1000-UID/7-group TEST audit")
    raw = {name: verified(root / name, summary[key]) for name, key in METADATA_FILES.items()}
    snapshot, grouped = json.loads(raw["snapshot.json"]), json.loads(raw["source_groups.json"])
    if (snapshot.get("schema_version") != "tsbpp-causal-eval-source-snapshot-1"
            or snapshot.get("split") != "test" or snapshot.get("pool") != "full_source_prompt_pool"
            or grouped.get("status") != "pending_independent_source_review"):
        raise ValueError("Require a frozen full TEST pool and pending source groups")
    episodes, tasks = {}, {}
    for task in snapshot["files"]:
        uid = task["task_uid"]
        if uid in tasks or task["split"] != "test" or not Path(task["path"]).is_absolute():
            raise ValueError("Duplicate/non-TEST task or nonabsolute canonical path")
        tasks[uid] = task
        for episode in task["episodes"]:
            key = episode["episode_uid"]
            if (key in episodes or episode["role"] != "test"
                    or key != uid + "::" + episode["demo_key"]):
                raise ValueError("Invalid or duplicate fixed TEST episode UID")
            episodes[key] = (task, episode)
    if len(tasks) != 20 or len(episodes) != 1000 or Counter(t["suite"] for t in tasks.values()) != {"chain": 10, "combination": 10}:
        raise ValueError("Frozen TEST pool does not contain both complete suites")
    groups = {g["group_index"]: g for g in grouped["groups"]}
    if len(grouped["groups"]) != 7 or set(groups) != set(range(7)):
        raise ValueError("Require all seven unique fixed source groups")
    rows = {}
    for line in raw["time_evidence.jsonl"].splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        uid = row["source_uid"]
        if uid in rows or uid not in episodes:
            raise ValueError("Duplicate/unknown per-UID time evidence")
        task, episode = episodes[uid]
        group = groups.get(row["pending_source_group_id"])
        if (group is None or row["source_signature"] != group["signature"]
                or row["task_uid"] != task["task_uid"] or row["role"] != "test"
                or row["raw_length"] != episode["length"] or row["source_hash"] != task["manifest_sha256"]
                or row.get("macro_protocol_reviewed") is not False):
            raise ValueError("Time evidence differs from the exact frozen source signature/UID")
        check_lowdim_evidence(row, episode["length"])
        rows[uid] = (row, hashlib.sha256(line).hexdigest())
    if rows.keys() != episodes.keys():
        raise ValueError("Time evidence omits part of the fixed TEST pool")
    for index, group in groups.items():
        members = [r for r, _ in rows.values() if r["pending_source_group_id"] == index]
        if (len(members) < 2 or len(members) != group["episode_count"]
                or set(group["task_uids"]) != {r["task_uid"] for r in members}):
            raise ValueError("Incomplete source-group membership or fewer than two candidates")
        markers_for(group["signature"])
    return summary, snapshot, groups, episodes, rows


def build_plan(metadata_dir, summary_sha256, *, runtime_metadata_dir, source_bpp_root, bpp_root):
    summary, snapshot, groups, episodes, rows = read_audit(metadata_dir, summary_sha256)
    source_bpp_root, bpp_root = Path(source_bpp_root).resolve(), Path(bpp_root)
    if not bpp_root.is_absolute() or not Path(runtime_metadata_dir).is_absolute():
        raise ValueError("Execution BPP/metadata paths must be explicit absolute paths")
    selected = []
    for index, group in sorted(groups.items()):
        candidates = sorted((uid for uid, (row, _) in rows.items() if row["pending_source_group_id"] == index),
                            key=lambda uid: (hashlib.sha256(uid.encode()).hexdigest(), uid))
        for rank, uid in enumerate(candidates[:2]):
            task, episode = episodes[uid]
            row, row_sha = rows[uid]
            name = Path(task["path"]).stem
            directory = task["source_directory"]
            if not name.endswith("_demo") or Path(directory).name != directory or directory in {".", ".."}:
                raise ValueError("Cannot derive the native task-specific BDDL identity")
            relative = Path("behavior_prompting/train_network/env/libero/bddl_files") / directory / (name[:-5] + ".bddl")
            anchors = parse_indices(ANCHORS, episode["length"])
            if len(anchors) != 6:
                raise ValueError("Chosen fixed UID cannot support all six distinct anchors; do not replace it")
            selected.append(dict(group_index=index, selection_rank=rank,
                uid_selection_sha256=hashlib.sha256(uid.encode()).hexdigest(),
                task_uid=task["task_uid"], episode_uid=uid, role="test", demo_key=episode["demo_key"],
                raw_length=episode["length"], canonical_path=task["path"], manifest_path=task["manifest_path"],
                manifest_sha256=task["manifest_sha256"], canonical_sha256_recorded=task["canonical_sha256_recorded"],
                source_stat=task["source_stat"], time_evidence_sha256=row_sha,
                model_xml_sha256=row["model_xml_sha256"], source_signature=group["signature"],
                bddl_relative_path=str(relative), bddl_path=str(bpp_root / relative),
                bddl_sha256=sha(source_bpp_root / relative), libero_asset_markers=markers_for(group["signature"]),
                anchors=anchors))
    return dict(schema=SCHEMA, status="prepared_not_executed", split="test",
        selection_rule="Per exact source group, lowest two (SHA256(episode_uid UTF-8), episode_uid), before replay",
        group_count=7, episode_count=14, anchors=ANCHORS, steps=2, settle_steps=0, rgb=True,
        action_rep="delta", fallback_seed=0, control_hz=20, selected=selected,
        metadata_dir=str(runtime_metadata_dir), audit_summary_sha256=summary_sha256,
        metadata_sha256={name: summary[key] for name, key in METADATA_FILES.items()},
        parent_plan_sha256=snapshot["plan_sha256"], bpp_root=str(bpp_root),
        bpp_source_sha256={name: sha(source_bpp_root / name) for name in SOURCE_FILES},
        tool_sha256=sha(__file__), probe_sha256=sha((Path(__file__).resolve().parents[2] / 'tools/audits/libero_alignment_probe.py')),
        gpu_check_module_sha256=sha((Path(__file__).resolve().parents[2] / 'tools/audits/run_libero_alignment_suite.py')),
        usable_causal_contract=False, semantic_labels_generated=False, training_or_normalizer_fitting=False,
        preparation_scope="Metadata and small code/BDDL hashes only; remote canonical checks deferred to execute",
        limitations=["Fourteen fixed UIDs sample seven source groups, not per-UID RGB verification of all 1000 prompts.",
                    "Restored simulator state omits controller history; preserve all offset disagreements and ties.",
                    "No automatic review approval, contract publication, success label or sample replacement."])


def validate_source(item):
    record = json.loads(verified(item["manifest_path"], item["manifest_sha256"]))
    path = Path(item["canonical_path"])
    stat = path.stat()
    if (path.is_symlink() or record.get("split") != "test" or record.get("status") != "success"
            or record.get("verified") is not True or record.get("canonical_published") is not True
            or record["task_uid"] != item["task_uid"] or Path(record["canonical_path"]).resolve() != path.resolve()
            or record["canonical"]["sha256"] != item["canonical_sha256_recorded"]
            or record["canonical"]["bytes"] != stat.st_size
            or {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns} != item["source_stat"]):
        raise ValueError("Selected TEST canonical changed since the fixed audit")
    matches = [e for e in record["episodes"] if e["episode_uid"] == item["episode_uid"]]
    if matches != [dict(demo_key=item["demo_key"], episode_uid=item["episode_uid"], role="test", length=item["raw_length"])]:
        raise ValueError("Selected episode is not the exact published TEST UID/length")
    if sha(item["bddl_path"]) != item["bddl_sha256"]:
        raise ValueError("Native BDDL differs from the prepared source")
    import h5py
    with h5py.File(path, "r") as source:
        demo = source[f"data/{item['demo_key']}"]
        xml = demo.attrs["model_file"]
        if isinstance(xml, bytes):
            xml = xml.decode()
        if hashlib.sha256(xml.encode()).hexdigest() != item["model_xml_sha256"]:
            raise ValueError("Stored model XML differs from the fixed lowdim evidence")
        for key in ("actions", "states", "obs/agentview_rgb", "obs/eye_in_hand_rgb", "obs/joint_states"):
            if demo[key].shape[0] != item["raw_length"]:
                raise ValueError("Selected physical array length changed")


def offset_summary(report):
    """Keep every raw/flip RGB offset; descriptive first steps, never labels."""
    output = []
    for window in report["windows"]:
        first = window["steps"][0]
        row = dict(anchor=window["anchor"], steps_retained_in_probe=len(window["steps"]), rgb={})
        for timing in ("before_vs_source", "after_vs_source"):
            row["rgb"][timing] = {}
            for camera in ("agentview_rgb", "eye_in_hand_rgb"):
                values = {offset: comp["errors"][camera] for offset, comp in first[timing].items()}
                row["rgb"][timing][camera] = values
        output.append(row)
    return output


def command_for(plan, item, output):
    command = [sys.executable, "-B", str((Path(__file__).resolve().parents[2] / 'tools/audits/libero_alignment_probe.py')),
        item["canonical_path"], "--bddl", item["bddl_path"], "--bpp-root", plan["bpp_root"],
        "--demo", item["demo_key"], "--indices", ANCHORS, "--steps", "2", "--settle-steps", "0",
        "--seed", "0", "--control-hz", "20", "--action-rep", "delta", "--rgb", "--out", str(output)]
    for marker in item["libero_asset_markers"]:
        command.extend(["--libero-asset-marker", marker])
    return command


def execute(plan_path, plan_sha256, out_dir, gpu, libero_config):
    if type(gpu) is not int or not 0 <= gpu <= 7:
        raise ValueError("Require one explicit physical GPU 0..7")
    plan = json.loads(verified(plan_path, plan_sha256))
    if plan.get("schema") != SCHEMA or plan.get("status") != "prepared_not_executed":
        raise ValueError("Require the fixed TEST replay plan")
    rebuilt = build_plan(plan["metadata_dir"], plan["audit_summary_sha256"],
        runtime_metadata_dir=plan["metadata_dir"], source_bpp_root=plan["bpp_root"], bpp_root=plan["bpp_root"])
    if rebuilt != plan:
        raise ValueError("Plan changed from the full deterministic selection or code/BDDL provenance")
    config_file = Path(libero_config).resolve() / "config.yaml"
    if not config_file.is_file():
        raise ValueError("Require an existing private LIBERO config; do not create global config")
    for item in plan["selected"]:
        validate_source(item)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    report = dict(schema="tsbpp-eval-time-replay-suite-1", status="running", started_utc=now(),
        command=sys.argv, plan_path=str(plan_path), plan_sha256=plan_sha256, plan=plan,
        physical_gpu=gpu, libero_config=str(config_file), libero_config_sha256=sha(config_file),
        runs=[dict(episode_uid=item["episode_uid"], group_index=item["group_index"], role="test", status="not_executed")
              for item in plan["selected"]], usable_causal_contract=False,
        semantic_labels_generated=False, training_or_normalizer_fitting=False,
        source_validation="Pinned metadata/manifest/XML/BDDL SHA and canonical size/mtime; no fresh full-file canonical SHA",
        offset_summary_scope="First step per independently restored anchor; all steps/offsets remain in probe reports; no approval threshold")
    summary_path = out_dir / "suite.json"
    save_report(summary_path, report)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), MUJOCO_EGL_DEVICE_ID=str(gpu), MUJOCO_GL="egl",
               PYOPENGL_PLATFORM="egl", LIBERO_CONFIG_PATH=str(config_file.parent), PYTHONDONTWRITEBYTECODE="1",
               PYTHONFAULTHANDLER="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    try:
        for index, (item, run) in enumerate(zip(plan["selected"], report["runs"])):
            validate_source(item)
            if sha(config_file) != report["libero_config_sha256"]:
                raise ValueError("Private LIBERO config changed during replay")
            run.update(status="checking_gpu", started_utc=now())
            save_report(summary_path, report)
            run["gpu_before_use"] = gpu_check(gpu)
            output, log = out_dir / f"replay_{index:02d}.json", out_dir / f"replay_{index:02d}.log"
            command = command_for(plan, item, output)
            run.update(status="running", command=command, output=str(output), log=str(log))
            save_report(summary_path, report)
            try:
                with log.open("x") as stream:
                    finished = subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=600)
                run["exit_code"] = finished.returncode
                if finished.returncode:
                    raise RuntimeError(f"Probe exited {finished.returncode}; original output/log retained")
                result = json.loads(output.read_text())
                contract = result["input_contract"]
                if (result["status"] != "completed_diagnostic_only" or result.get("source_stat_unchanged") is not True
                        or result["source_path"] != item["canonical_path"] or result["demo"] != item["demo_key"]
                        or result["bddl_sha256"] != item["bddl_sha256"] or contract["demo_length"] != item["raw_length"]
                        or contract["anchors"] != item["anchors"] or contract["stored_xml_sha256"] != item["model_xml_sha256"]
                        or contract["action_key"] != "actions" or contract["control_hz"] != 20
                        or [w["anchor"] for w in result["windows"]] != item["anchors"]
                        or any(w["settle_steps"] != 0 or [s["action_index"] for s in w["steps"]] !=
                               list(range(w["anchor"], min(w["anchor"] + 2, item["raw_length"])))
                               for w in result["windows"])):
                    raise ValueError("Probe result differs from its fixed source/extent")
                run.update(status="completed_diagnostic_only", report_sha256=sha(output), offsets=offset_summary(result))
            except (subprocess.TimeoutExpired, RuntimeError, ValueError, KeyError) as exc:
                run.update(status="probe_error", error=f"{type(exc).__name__}: {exc}")
                if output.is_file():
                    run["report_sha256"] = sha(output)
            run["finished_utc"] = now()
            save_report(summary_path, report)
        report["status"] = ("completed_diagnostic_only" if all(r["status"] == "completed_diagnostic_only" for r in report["runs"])
                            else "completed_with_probe_errors")
    except Exception as exc:
        report.update(status="blocked_or_error", error=f"{type(exc).__name__}: {exc}")
        if "run" in locals() and run["status"] in {"not_executed", "checking_gpu", "running"}:
            run.update(status="blocked_or_error", error=report["error"], finished_utc=now())
        raise
    finally:
        report["finished_utc"] = now()
        save_report(summary_path, report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--execute", action="store_true")
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--metadata-dir", type=Path)
    parser.add_argument("--audit-summary-sha256")
    parser.add_argument("--runtime-metadata-dir", type=Path)
    parser.add_argument("--source-bpp-root", type=Path)
    parser.add_argument("--bpp-root", type=Path)
    parser.add_argument("--plan-sha256")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--libero-config", type=Path)
    args = parser.parse_args(argv)
    if args.prepare_only:
        if (any(v is None for v in (args.metadata_dir, args.audit_summary_sha256, args.runtime_metadata_dir,
                                   args.source_bpp_root, args.bpp_root)) or args.gpu is not None
                or args.plan_sha256 is not None or args.out_dir is not None or args.libero_config is not None):
            parser.error("Prepare requires pinned metadata and source/runtime BPP paths, with no execution arguments")
        plan = build_plan(args.metadata_dir, args.audit_summary_sha256, runtime_metadata_dir=args.runtime_metadata_dir,
                          source_bpp_root=args.source_bpp_root, bpp_root=args.bpp_root)
        write_new(args.plan, plan)
        print(json.dumps(dict(status=plan["status"], plan=str(args.plan), plan_sha256=sha(args.plan),
                              groups=7, episodes=14, gpu_used=False)), flush=True)
        return 0
    if (any(v is None for v in (args.plan_sha256, args.out_dir, args.gpu, args.libero_config))
            or any(v is not None for v in (args.metadata_dir, args.audit_summary_sha256,
                                           args.runtime_metadata_dir, args.source_bpp_root, args.bpp_root))):
        parser.error("Execute requires only the pinned plan, new output directory, GPU and existing private config")
    report = execute(args.plan, args.plan_sha256, args.out_dir, args.gpu, args.libero_config)
    return 0 if report["status"] == "completed_diagnostic_only" else 2


if __name__ == "__main__":
    raise SystemExit(main())
