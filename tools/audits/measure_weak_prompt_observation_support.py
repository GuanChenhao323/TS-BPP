"""Read-only source availability on the genuine pre-gate trial lattice.

No network is instantiated. Token metadata follows LocalPromptTokenizer's
configured source order and multiplicities; no feature tensor is fabricated.
Appearance references are evaluated only after all metadata window selections.
Learned gates, predicted boundaries and final state admission remain unknown.
"""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_root), str(_root / "implementation")]

import argparse
from datetime import datetime, timezone
import json

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml
from omegaconf import OmegaConf

from tools.data.extract_weak_window_features import load_fixed_train_sources, sha256_file
from tools.data.prepare_weak_stove_review import read_verified
from tsbpp.canonical_clock_registry import ReviewedCanonicalClockProvider
from tsbpp.canonical_joint_batch import build_canonical_prompt
from tsbpp.state_evidence_windows import select_state_evidence_windows


PLAN = Path("/data/guanchenhao/ts_bpp/audit/weak_stove_three_demo_pilot_20261001/selection.json")
PLAN_SHA = "d48e70e61c50ce5393a0346298b194fb34999f146be659c6d62609dbd1f234c3"
TIME = Path("/data/guanchenhao/ts_bpp/audit/source_protocol_snapshot_20261001_v1/manifest.json")
TIME_SHA = "c6886e014c3be0492382089ac45d75aacff020835265cdf24d17381ff7ad12dd"
REFERENCE_SHA = "de00ad32b0eccfb63ae1b7ffd49ed37103c8647d55f292ee1217a51019b3e46e"
CONFIG_SHA = "dec37b427e84733553a0f97f7a75527b9706003a806482b5644b7b511136cc3f"


def verified_json(path, digest):
    if sha256_file(path) != digest:
        raise ValueError("Pinned JSON changed: " + str(path))
    return json.loads(Path(path).read_bytes())


def metadata(prompt, rgb_keys, proprio_keys, grid, raw_indices):
    """Build only the exact configured per-token clocks/IDs, never encodings."""
    names = rgb_keys + proprio_keys
    times, mods, sources, terminals, raw = [], [], [], [], []
    count = len(prompt["chunk_valid"])
    for chunk in range(count + 1):
        terminal = chunk == count
        for source, key in enumerate(names):
            copies = 1 + int(np.prod(grid)) if key in rgb_keys else 1
            stamp = prompt["terminal_time"] if terminal else prompt["obs_times"][key][chunk]
            times.extend([float(stamp)] * copies)
            mods.extend([0 if key in rgb_keys else 1] * copies)
            sources.extend([source] * copies)
            terminals.extend([terminal] * copies)
            raw.extend([int(raw_indices[chunk])] * copies)
        if not terminal:
            for stamp in prompt["action_times"][chunk][prompt["action_valid"][chunk]]:
                times.append(float(stamp))
                mods.append(2)
                sources.append(-1)
                terminals.append(False)
                raw.append(-1)
    return (torch.tensor(times, dtype=torch.float64), torch.tensor(mods),
            torch.tensor(sources), torch.tensor(terminals), np.asarray(raw), names)


def appearance(raw_index, key, reference):
    if key != "agentview_rgb":
        return "unknown_unreviewed_camera"
    for name in ("visible_off_interval", "visible_on_interval"):
        lo, hi = reference[name]
        if lo <= raw_index <= hi:
            return "reviewed_" + name.removesuffix("_interval")
    return "unknown_outside_reviewed_interval"


def selection_record(first, distance, raw, names, reference):
    result = {}
    for source, key in enumerate(names):
        sides = {}
        for side, name in enumerate(("pre", "post")):
            token = int(first[source, side])
            sides[name] = None if token < 0 else dict(
                raw_obs_index=int(raw[token]), distance_seconds=float(distance[source, side]),
                appearance_evaluation=appearance(int(raw[token]), key, reference))
        result[key] = sides
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    from tsbpp.canonical_libero_dataset import CanonicalLiberoDataset
    from behavior_prompting.train_network.utils.shape_meta_utils import get_obs_keys_from_shape_meta
    if args.out.exists():
        raise FileExistsError("Output must be a fresh reporting directory")
    if sha256_file(args.config) != CONFIG_SHA:
        raise ValueError("Frozen configuration SHA changed")
    config = yaml.safe_load(args.config.read_bytes())
    reference = verified_json(args.reference, REFERENCE_SHA)
    if (reference["qualifies_training_source"] is not False
            or reference["usage"] != "quality_diagnostic_only"
            or reference["reviewer_kind"] != "model_visual_review"):
        raise ValueError("Require the existing evaluation-only model visual reference")
    rows = load_fixed_train_sources(PLAN, PLAN_SHA, TIME, TIME_SHA)
    by_uid = {entry["source_uid"]: entry for entry in reference["entries"]}
    if len(rows) != 3 or len(by_uid) != 3 or set(by_uid) != {r["episode"]["episode_uid"] for r in rows}:
        raise ValueError("Require exactly the three already selected TRAIN episodes")
    for row in rows:
        ref = by_uid[row["episode"]["episode_uid"]]
        if (ref["source_hash"] != row["task"]["manifest_sha256"]
                or ref["time_source_id"] != row["time_source_id"]
                or ref["raw_length"] != row["episode"]["length"] or ref["role"] != "train"):
            raise ValueError("Visual reference does not bind this source and clock")
        verified_json(ref["review_report_path"], ref["review_report_sha256"])
        if sha256_file(ref["review_material_path"]) != ref["review_material_sha256"]:
            raise ValueError("Reviewed image sheet changed")
    task = rows[0]["task"]
    dataset_args = dict(config["task"]["dataset"])
    dataset_args.pop("_target_")
    dataset_args.update(manifest_paths=[task["manifest_path"]], task_uids=[task["task_uid"]],
        train_episode_uids=[uid for uid in dataset_args["train_episode_uids"]
                            if uid.startswith(task["task_uid"] + "::")])
    dataset_args["shape_meta"] = OmegaConf.create(dataset_args["shape_meta"])
    dataset = CanonicalLiberoDataset(**dataset_args)
    clock_args = dict(config["joint_data"]["clock_provider"])
    clock_args.pop("_target_")
    clock_provider = ReviewedCanonicalClockProvider(dataset, **clock_args)
    shape = dataset_args["shape_meta"]
    keys = get_obs_keys_from_shape_meta(shape, for_policy=True)
    rgb_keys, proprio_keys = tuple(sorted(keys["prompt_rgb"])), tuple(sorted(keys["prompt_low_dim"]))
    structure = config["model"]["encoder_config"]["structure_config"]
    if structure["state_window_mode"] != "nearest_observed" or shape["prompt_chunk_n_actions"] != 20:
        raise ValueError("Expected the frozen nearest-observed/20-action configuration")
    radius = structure["state_max_distance_seconds"]
    grid = config["model"]["encoder_config"]["region_grid"]
    args.out.mkdir(parents=True)
    report = dict(schema="tsbpp-W-prompt-observation-source-support-1", status="complete",
        scope="genuine pre-gate trial lattice; no predicted boundaries or learned gates evaluated",
        semantic_references="prior model visual review, not held-out ground truth or physical task success",
        learned_gate_support="unknown", final_predicted_boundary_admission="unknown",
        new_training_labels=False, eligibility_changes=False, simulator_used=False,
        new_actions=False, original_prompt_actions_read=True, action_derived_semantics=False,
        model_instantiated=False, GPU_used=False, state_window_mode=structure["state_window_mode"],
        max_distance_seconds=radius, region_grid=grid, config_sha256=CONFIG_SHA,
        reference_sha256=REFERENCE_SHA, selection_sha256=PLAN_SHA,
        old_review_time_bundle_sha256=TIME_SHA, clock_registry=clock_args,
        current_time_contract_sha256=dataset.replay_buffer.causal_contract.sha256,
        tool_sha256=sha256_file(__file__), episodes=[])
    base = Path(__file__).resolve().parents[2] / "implementation/tsbpp"
    report["source_code_sha256"] = {name: sha256_file(base / name) for name in (
        "canonical_joint_batch.py", "canonical_clock_registry.py", "causal_replay.py",
        "hdf5_replay.py", "prompt_tokenizer.py", "prompt_structure.py", "state_evidence_windows.py")}
    for row in rows:
        uid, demo = row["episode"]["episode_uid"], row["episode"]["demo_key"]
        ref = by_uid[uid]
        clock = clock_provider(uid)
        indices = dataset.replay_buffer.causal_contract.episodes[uid]
        prompt = build_canonical_prompt(dataset.replay_buffer, uid, vars(clock), indices,
            rgb_keys=rgb_keys, obs_keys=rgb_keys + proprio_keys)
        starts = np.arange(0, indices.logical_length, 20)
        retained = np.r_[indices.obs_source_index[starts], indices.terminal_obs_source_index]
        t, m, s, terminal, raw, names = metadata(prompt, rgb_keys, proprio_keys, grid, retained)
        start, end = t.min(), t[terminal][0]
        actions = prompt["action_times"][prompt["action_valid"]]
        trial = torch.cat((start.reshape(1), actions[(actions > start) & (actions < end)], end.reshape(1)))
        windows = select_state_evidence_windows(trial, t, m, s, terminal, max_distance_seconds=radius)
        diagnostics = windows.diagnostics
        # Appearance anchors are first read here, after metadata selections finish.
        verified = {}
        with h5py.File(task["canonical_path"], "r") as handle:
            for key in names:
                _, receipt = read_verified(handle, row, key, selected=retained.tolist())
                verified[key] = receipt
        if verified["agentview_rgb"]["sha256"] != ref["observation_array_receipt"]["sha256"]:
            raise ValueError("Observed RGB differs from the pinned visual review")
        selections = [dict(trial_index=i, time_seconds=float(boundary),
            sources=selection_record(diagnostics["selected_first_token_indices"][i],
                diagnostics["selected_distances"][i], raw, names, ref)) for i, boundary in enumerate(trial)]
        anchors = []
        for raw_index in ref["onset_obs_interval"]:
            time = float(clock.obs_time[raw_index])
            nearest = int(torch.argmin((trial - time).abs()))
            anchors.append(dict(raw_obs_index=raw_index, time_seconds=time,
                nearest_genuine_trial_time_error_seconds=float(abs(trial[nearest] - time)),
                selection=selections[nearest]))
        cameras = {}
        for source, key in enumerate(rgb_keys):
            reuse = [int(windows.candidate_mask[:, (s == source) & torch.from_numpy(raw == index)].any(-1).sum())
                     for index in retained]
            statuses = [appearance(int(index), key, ref) for index in retained]
            cameras[key] = dict(retained_raw_obs_indices=retained.tolist(),
                retained_times_seconds=[float(clock.obs_time[index]) for index in retained],
                appearance_evaluations=statuses, selected_trial_window_counts=reuse,
                terminal_reuse_count=reuse[-1],
                retained_reviewed_off_count=statuses.count("reviewed_visible_off"),
                retained_reviewed_on_count=statuses.count("reviewed_visible_on"))
            frames = torch.cat((prompt["chunk_obs"][key], prompt["terminal_obs"][key][None])).numpy()
            fig, axes = plt.subplots(1, len(frames), figsize=(3 * len(frames), 3.9), dpi=105)
            for axis, frame, index, status, count in zip(axes, frames, retained, statuses, reuse):
                axis.imshow(np.moveaxis(frame, 0, -1), interpolation="nearest")
                axis.axis("off")
                axis.set_title(f"raw obs {index}; t={clock.obs_time[index]:.3f}s\n{status}\nused by {count} trial windows", fontsize=8)
            fig.suptitle(f"{demo} | {key} | canonical builder RGB (pre augmentation)\nAppearance evaluation only; learned gates/boundaries UNKNOWN", fontsize=11)
            fig.tight_layout(rect=(0, 0, 1, .83))
            sheet = args.out / f"{demo}_{key}.png"
            fig.savefig(sheet)
            plt.close(fig)
            cameras[key]["sheet"] = dict(name=sheet.name, sha256=sha256_file(sheet))
        report["episodes"].append(dict(episode_uid=uid, role="train", raw_length=row["episode"]["length"],
            current_source_indices_sha256=indices.source["arrays_sha256"],
            old_reference_time_source_id=row["time_source_id"], clock_receipt_sha256=clock.receipt_sha256,
            clock_entry=clock_provider.registry["entries"][uid], observation_array_receipts=verified,
            trial_state_count=len(trial), trial_token_count=len(t), cameras=cameras,
            appearance_anchor_evaluation=anchors, all_trial_selections=selections))
        dataset.replay_buffer.causal_contract.validate_episode(clock_provider.refs[uid])
    dataset.replay_buffer.close()
    if torch.cuda.is_initialized():
        raise RuntimeError("Read-only CPU measurement must not initialize CUDA")
    report["finished_utc"] = datetime.now(timezone.utc).isoformat()
    (args.out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="ascii")
    print(json.dumps(dict(status=report["status"], episodes=len(report["episodes"]), report=str(args.out / "report.json"))))


if __name__ == "__main__":
    main()
