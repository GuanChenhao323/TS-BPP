"""Publish hash-bound P diagnostic references; never register policy training."""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_root), str(_root / "implementation")]


import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tools.data.collect_libero_recovery import Protocol, sha256, validate_stages
from tools.data.privileged_recovery_supervision import AUDIT_KEYS, build_privileged_recovery_targets


def load_verified_trial(manifest_path, manifest_sha, validation_path, validation_sha):
    if sha256(manifest_path) != manifest_sha or sha256(validation_path) != validation_sha:
        raise ValueError("Pinned manifest or independent validation changed")
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    validation = json.loads(Path(validation_path).read_text(encoding="utf-8"))
    if (manifest["schema"] != "tsbpp-recovery-trial-1" or manifest["status"] != "completed"
            or manifest["role"] != "train" or manifest["control_frequency_hz"] != 20
            or manifest["result"]["reset_during_episode"] is not False
            or validation["schema"] != "tsbpp-recovery-postflight-2"
            or validation["status"] != "passed_recording_and_audit_contracts"
            or not validation["checks"] or not all(c["passed"] is True for c in validation["checks"])):
        raise ValueError("Require an independently checked continuous TRAIN trial")
    validate_stages({"execution_steps": manifest["execution_steps"]})
    if validation["inputs"]["manifest"]["sha256"] != manifest_sha:
        raise ValueError("Validation does not bind this manifest")
    if Path(validation["inputs"]["manifest"]["path"]).resolve() != Path(manifest_path).resolve():
        raise ValueError("Validation names a different manifest path")
    protocol = Protocol(**manifest["protocol"])
    protocol.validate()
    inputs = {}
    for name in ("audit", "trajectory", "events"):
        item = validation["inputs"][name]
        p = Path(item["path"]).resolve()
        if (str(p) not in manifest["outputs"] or manifest["outputs"][str(p)] !=
                {"bytes": item["bytes"], "sha256": item["sha256"]}
                or p.stat().st_size != item["bytes"] or sha256(p) != item["sha256"]):
            raise ValueError("Source is not bound by both receipts: " + name)
        inputs[name] = p
    events = [json.loads(line) for line in inputs["events"].read_text().splitlines()]
    references = [e for e in events if e["event"] == "attempt_start" and e["attempt"] == 0]
    if len(references) != 1 or references[0]["observation_index"] != references[0]["action_index"]:
        raise ValueError("Require the single recorded pre-closure reference")
    n = manifest["executed_steps"] + 1
    with h5py.File(inputs["audit"], "r") as f:
        if f.attrs["model_input_allowed"] != False:
            raise ValueError("Hidden audit must be explicitly excluded from model inputs")
        if f.attrs["parent_episode_uid"] != manifest["parent_episode_uid"]:
            raise ValueError("Audit and manifest parent episode identities differ")
        audit = {key: np.asarray(f[key]) for key in AUDIT_KEYS}
    with h5py.File(inputs["trajectory"], "r") as f:
        if f.attrs["schema"] != "tsbpp-continuous-preaction-1":
            raise ValueError("Require the native continuous pre-action recording schema")
        times = np.asarray(f["observation_times"])
        action_times = np.asarray(f["action_times"])
        actions = f["actions"]
        if (times.shape != (n,) or action_times.shape != (n - 1,) or actions.shape != (n - 1, 7)
                or not np.isfinite(times).all() or not np.isfinite(action_times).all()
                or not np.allclose(np.diff(times), 0.05, rtol=0, atol=1e-9)
                or not np.array_equal(action_times, times[:-1])):
            raise ValueError("Actual T+1 observation/pre-action clocks disagree")
    if any(len(x) != n for x in audit.values()):
        raise ValueError("Audit and policy recording have different observation counts")
    return manifest, validation, protocol, audit, times, references[0]["observation_index"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "validation", "out-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("manifest-sha256", "validation-sha256", "approval-id"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    if not args.approval_id.strip():
        raise ValueError("An explicit A03 authorization receipt is required")
    manifest, validation, protocol, audit, times, reference = load_verified_trial(
        args.manifest, args.manifest_sha256, args.validation, args.validation_sha256)
    arrays = build_privileged_recovery_targets(audit, protocol=protocol, reference_index=reference)
    args.out_dir.mkdir(parents=True, exist_ok=False)
    arrays["observation_time"] = times
    np.savez_compressed(args.out_dir / "references.npz", **arrays)
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True, constrained_layout=True)
    for axis, name in zip(axes, ("grasp_event", "current_hold", "stable_goal")):
        values = np.where(arrays[name + "_weight"] > 0, arrays[name + "_target"], np.nan)
        axis.step(times - times[0], values, where="post")
        axis.set_ylabel(name.replace("_", " "))
        axis.set_ylim(-0.1, 1.1)
        axis.grid(alpha=0.2)
    axes[-1].set_xlabel("Elapsed observed time (s)")
    fig.suptitle("P diagnostic: an achieved grasp event can persist while holding is lost\n"
                 "Simulator supervision only; gaps are unknown; no policy success claimed")
    fig.savefig(args.out_dir / "event_condition_reference.png", dpi=140)
    plt.close(fig)
    counts = {}
    for name in ("grasp_event", "current_hold", "stable_goal"):
        weight, target = arrays[name + "_weight"], arrays[name + "_target"]
        counts[name] = {"positive_queries": int(((weight > 0) & (target == 1)).sum()),
                        "negative_queries": int(((weight > 0) & (target == 0)).sum()),
                        "unknown_queries": int((weight == 0).sum())}
    report = {"schema": "tsbpp-privileged-recovery-diagnostic-1",
              "created_utc": datetime.now(timezone.utc).isoformat(), "approval_id": args.approval_id,
              "label_source": "privileged_offline", "source_uid": manifest["episode_uid"],
              "parent_uid": manifest["parent_episode_uid"], "split": "train",
              "task_requirements": manifest["execution_steps"], "protocol": asdict(protocol),
              "threshold_status": "collector_engineering_rules_not_universal_physical_truth",
              "inputs": validation["inputs"], "manifest_sha256": args.manifest_sha256,
              "validation_sha256": args.validation_sha256, "counts": counts,
              "preclosure_reference_observation_index": reference,
              "query_counts_are_independent_samples": False,
              "first_grasp_evidence_end_index": int(arrays["first_grasp_evidence_end_index"].max()),
              "visual_observability_validated": False, "weak_labels_generated": False,
              "valid_imitation_actions": 0, "training_registered": False,
              "formal_training_ready": False, "original_outcome": manifest["result"]["outcome"],
              "tool_sha256": sha256(__file__),
              "label_module_sha256": sha256(Path(__file__).with_name("privileged_recovery_supervision.py")),
              "classifier_sha256": sha256(Path(__file__).with_name("collect_libero_recovery.py")),
              "outputs": {p.name: sha256(p) for p in args.out_dir.iterdir() if p.is_file()}}
    (args.out_dir / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": "P_diagnostic_references_published", "counts": counts,
                      "formal_training_ready": False}))


if __name__ == "__main__":
    main()
