"""Freeze published TRAIN metadata and first-state clocks to stratify RGB replay.

No RGB/action payloads, val/test groups, simulator, labels or source writes.
Exact saved BDDL parent paths are retained; they do not prove producer commits.
"""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_root), str(_root / "implementation")]

import argparse
from collections import defaultdict
import hashlib
import json
import xml.etree.ElementTree as ET

import h5py

from tools.audits.audit_canonical_train_joint_time import freeze_train_sources, identity, now, save_json


def text(value):
    return value.decode() if isinstance(value, bytes) else str(value)


def inspect_source(record):
    path = Path(record["path"])
    if identity(path) != record["source_stat"]:
        raise ValueError("Source stat changed after freeze")
    episodes = sorted(record["train_episodes"], key=lambda e: hashlib.sha256(e["episode_uid"].encode()).hexdigest())
    with h5py.File(path, "r") as source:
        data = source["data"]
        env = json.loads(text(data.attrs["env_args"]))
        bddl = text(data.attrs.get("bddl_file_name", ""))
        env_bddl = env.get("env_kwargs", {}).get("bddl_file_name", env.get("bddl_file", ""))
        clocks, signatures = set(), set()
        for episode in episodes:
            demo = data[episode["demo_key"]]
            clocks.add(round(float(demo["states"][0, 0]), 8))
            signatures.add(("seed" in demo.attrs, "abs_actions" in demo))
        # XML is scalar metadata, inspected only for one selected train demo.
        xml = ET.fromstring(text(data[episodes[0]["demo_key"]].attrs["model_file"]))
        prefixes = set()
        for node in xml.iter():
            file = node.get("file", "")
            if node.tag in ("mesh", "texture"):
                for marker in ("/libero/libero/assets/", "/chiliocosm/assets/"):
                    if marker in file:
                        prefixes.add(file.split(marker, 1)[0] + marker)
        signature = {"source_directory": record["source_directory"],
                     "stored_bddl_parent": str(Path(bddl).parent),
                     "env_bddl_parent": str(Path(env_bddl).parent),
                     "initial_state_clocks": sorted(clocks),
                     "seed_and_abs_actions_present": [list(value) for value in sorted(signatures)],
                     "libero_xml_asset_prefixes": sorted(prefixes),
                     "control_hz": env.get("env_kwargs", {}).get("control_freq")}
    if (identity(path) != record["source_stat"]
            or hashlib.sha256(Path(record["manifest_path"]).read_bytes()).hexdigest() != record["manifest_sha256"]):
        raise ValueError("Source or published manifest changed during metadata audit")
    return {"task_uid": record["task_uid"], "signature": signature,
            "stored_bddl_path": bddl, "env_bddl_path": env_bddl,
            "train_demo_count": len(episodes), "selected_episodes": episodes[:2],
            "source_stat_unchanged": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--canonical-root", required=True, type=Path)
    parser.add_argument("--prior-replay-plan", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=False)
    snapshot = freeze_train_sources(args.plan, args.canonical_root)
    save_json(args.out_dir / "snapshot.json", snapshot)
    prior = json.loads(args.prior_replay_plan.read_text())
    covered = {task["task_uid"] for task in prior["tasks"]}
    report = {"started_utc": now(), "snapshot_sha256": hashlib.sha256((args.out_dir / "snapshot.json").read_bytes()).hexdigest(),
              "records": [], "exceptions": [], "groups": [], "array_payloads_read": ["TRAIN states[0,0] only"],
              "test_or_val_groups_accessed": False, "labels_generated": False,
              "producer_commit_known": False}
    groups = defaultdict(list)
    for record in snapshot["files"]:
        try:
            result = inspect_source(record)
            report["records"].append(result)
            groups[json.dumps(result["signature"], sort_keys=True)].append(result)
        except Exception as exc:
            report["exceptions"].append({"task_uid": record["task_uid"], "error": f"{type(exc).__name__}: {exc}"})
    for signature, records in sorted(groups.items()):
        records.sort(key=lambda r: hashlib.sha256(r["task_uid"].encode()).hexdigest())
        report["groups"].append({"signature": json.loads(signature), "task_count": len(records),
                                 "task_uids": [record["task_uid"] for record in records],
                                 "prior_replayed_tasks": [record["task_uid"] for record in records if record["task_uid"] in covered],
                                 "deterministically_selected_task": records[0]["task_uid"],
                                 "selected_episodes": records[0]["selected_episodes"]})
    report["finished_utc"] = now()
    save_json(args.out_dir / "inventory.json", report)
    print(json.dumps({"published_train_files": len(snapshot["files"]), "unpublished": snapshot["unpublished_at_start"],
                      "groups": len(report["groups"]), "exceptions": len(report["exceptions"]),
                      "uncovered_groups": sum(not group["prior_replayed_tasks"] for group in report["groups"])}))


if __name__ == "__main__":
    main()
