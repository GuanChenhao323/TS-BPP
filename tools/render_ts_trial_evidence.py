#!/usr/bin/env python3
"""Render recorded rollout RGB and prediction traces beside the exact prompt.

No policy rollout is repeated. Prompt encoding is recomputed with the fixed EMA
and must match the encoding hash saved by the actual rollout.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--task-directory", type=Path, required=True)
    parser.add_argument("--trials", nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu), MUJOCO_GL="egl",
        HF_HOME="/data/guanchenhao/hf_cache", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
        LIBERO_CONFIG_PATH=str(run / "libero_config"))
    import cv2
    import dill
    import h5py
    import hydra
    import imageio.v2 as imageio
    import numpy as np
    import torch
    from omegaconf import OmegaConf
    import tsbpp.libero_epoch_evaluation as production
    from tsbpp.libero_joint_runner import encoding_sha256, POLICY_KEYS

    torch.set_num_threads(4)
    cfg = OmegaConf.load(run / "resolved_config.yaml")
    prep = json.loads((run / "preparation.json").read_text())
    if file_sha(run / "resolved_config.yaml") != prep["config_sha256"]:
        raise ValueError("Frozen config mismatch")
    plan = json.loads((args.task_directory / "plan.json").read_text())
    calibration = json.loads((run / "final_evaluation/evaluation/epoch_000006/VAL_runtime_calibration.json").read_text())
    payload = torch.load(run / "checkpoints/latest.ckpt", pickle_module=dill, map_location="cpu")
    policy = hydra.utils.instantiate(cfg.model)
    policy.load_state_dict(payload["state_dicts"]["model"], strict=True)
    del payload
    policy.cuda().eval()
    if production.policy_state_sha256(policy) != calibration["evaluated_weights_sha256"]:
        raise ValueError("Visualization model is not the calibrated final EMA")
    dataset = hydra.utils.instantiate(cfg.task.dataset)
    shape = OmegaConf.to_container(cfg.task.shape_meta, resolve=True)
    args.output.mkdir(parents=True, exist_ok=True)
    cache = {}
    receipts = []

    for trial_uid in args.trials:
        entry = next(row for row in plan["trials"] if row["uid"] == trial_uid)
        uid = entry["prompt"]["prompt_uid"]
        if uid not in cache:
            refs = [ref for ref in dataset._experiment_refs if ref.episode_uid == uid]
            if len(refs) != 1:
                raise ValueError("Prompt must bind exactly one actual source")
            ref = refs[0]
            replay = production.Hdf5ReplayView(refs, roles=("train",), task_uids=(ref.task_uid,),
                **production.replay_options_from_shape_meta(shape), time_protocol="r1_post_action",
                causal_contract=dataset.replay_buffer.causal_contract)
            record = dataset.replay_buffer.causal_contract.validate_episode(ref)
            if record.source["canonical_sha256_recorded"] != entry["prompt"]["source_sha256"]:
                raise ValueError("Prompt source hash mismatch")
            with h5py.File(ref.path, "r") as source:
                times = np.asarray(source[f"data/{ref.demo_key}/states"][:, 0])
            clock = dict(obs_time=times + .05, action_time=times,
                execution_valid=np.ones(ref.length, dtype=bool), manual_reset=np.zeros(ref.length, dtype=bool))
            prompt = production.build_canonical_prompt(replay, uid, clock, record,
                rgb_keys=tuple(key for key in replay.rgb_keys if key in POLICY_KEYS), obs_keys=POLICY_KEYS)
            with torch.inference_mode():
                encoding = policy.encode_training_prompt(production._to_device(prompt, policy.device))
            actual_hash = encoding_sha256(encoding)
            if actual_hash != entry["prompt"]["encoding_sha256"]:
                raise ValueError("Recomputed prompt does not match actual rollout encoding")
            diagnostic = encoding.diagnostics
            if "per_prompt" in diagnostic:
                diagnostic = diagnostic["per_prompt"][0]
            boundaries = diagnostic["boundary_times"].detach().cpu().numpy()
            selected_bounds = diagnostic["state_selected_time_bounds"].detach().cpu().numpy()
            frames = np.concatenate((prompt["chunk_obs"]["agentview_rgb"].numpy(),
                prompt["terminal_obs"]["agentview_rgb"].numpy()[None]), axis=0)
            frames = np.rint(np.clip(frames.transpose(0, 2, 3, 1), 0, 1) * 255).astype(np.uint8)
            frame_times = np.concatenate((prompt["obs_times"]["agentview_rgb"].numpy(),
                prompt["terminal_time"].numpy().reshape(1)))
            state_frame_indices = np.abs(frame_times[None] - selected_bounds.mean(1)[:, None]).argmin(1)
            cache[uid] = dict(frames=frames, frame_times=frame_times, boundaries=boundaries,
                state_frame_indices=state_frame_indices, encoding_sha256=actual_hash)
            replay.close()
        prompt_view = cache[uid]
        trial = args.task_directory / trial_uid
        result = json.loads((trial / "result.json").read_text())
        decisions = [json.loads(line) for line in (trial / "events.jsonl").read_text().splitlines()
                     if json.loads(line)["kind"] == "decision"]
        with h5py.File(trial / "trace.hdf5", "r") as trace:
            if not trace.attrs["rgb_recorded"]:
                raise ValueError("Requested trial has no recorded RGB")
            rgb = trace["observations/agentview_image"][:]
            wrist = trace["observations/robot0_eye_in_hand_image"][:]
            times = trace["observations/control_time"][:]
            reward = trace["evaluator/reward"][:]
        frames = prompt_view["frames"]
        boundaries = prompt_view["boundaries"]
        state_indices = prompt_view["state_frame_indices"]
        cols, cell_w, cell_h = 6, 248, 184
        rows = (len(frames) + cols - 1) // cols
        width, top = 1536, 680
        height = top + rows * cell_h + 56
        if height % 2:
            height += 1
        movie = args.output / f"{trial_uid}_{result['status']}.mp4"
        writer = imageio.get_writer(str(movie), fps=20, codec="libx264", quality=8,
            macro_block_size=1, ffmpeg_params=["-pix_fmt", "yuv420p"])
        cursor = -1
        latest = None
        poster = None
        for index in range(len(rgb) + 20):
            observation_index = min(index, len(rgb) - 1)
            while cursor + 1 < len(decisions) and decisions[cursor + 1]["observation_index"] <= observation_index:
                cursor += 1
                latest = decisions[cursor]
            canvas = np.full((height, width, 3), 246, dtype=np.uint8)

            def text(message, x, y, size=.62, color=(35, 35, 35)):
                cv2.putText(canvas, str(message), (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    size, color, 1, cv2.LINE_AA)

            def picture(image, x, y, w, h):
                canvas[y:y+h, x:x+w] = cv2.resize(image, (w, h), interpolation=cv2.INTER_NEAREST)

            text("TS-BPP Chain D | fixed final EMA | recorded closed-loop inference", 20, 30, .8)
            text(entry["task_name"], 20, 61, .64)
            picture(rgb[observation_index], 20, 88, 540, 540)
            picture(wrist[observation_index], 580, 88, 280, 280)
            text("Current agent view", 22, 653)
            text("Current wrist view", 582, 393)
            text(f"Trial: {trial_uid} | obs {observation_index}/{len(rgb)-1}", 890, 104)
            text(f"Simulation time: {times[observation_index]-times[0]:.2f} s", 890, 136)
            native_success = bool(observation_index > 0 and reward[:observation_index].max(initial=0) >= 1)
            text(f"LIBERO native success: {native_success}", 890, 174, .7,
                 (30, 140, 30) if native_success else (200, 45, 45))
            if latest is not None:
                state = latest["runtime_state"]
                location = int(np.argmax(latest["locator_probabilities"]))
                active = state["active_transition"]
                lines = [f"Locator: s{location} | p={max(latest['locator_probabilities']):.3f}",
                    f"Committed state: {state['committed_state']}",
                    f"Active requirement: {('g'+str(active)) if active is not None else 'none'}",
                    f"Runtime status: {state['status']}",
                    f"Action allowed: {latest['action_allowed']}",
                    f"Effect threshold: {calibration['settings']['min_completion_support']:.4f}"]
                for i, line in enumerate(lines):
                    text(line, 890, 220 + i * 32)
                if active is not None and active < len(latest["effect_probabilities"]):
                    text(f"g{active} effect score: {latest['effect_probabilities'][active]:.4f}", 890, 426)
                    text(f"Valid: {latest['effect_valid'][active]} | eligible: {latest['effect_eligible'][active]}", 890, 457)
                text("Actor lookup weights: " + ", ".join(f"{v:.2f}" for v in latest["actor_beta"][:8]), 890, 490, .52)
                reason = state["reason"] or "none"
                for i in range(0, len(reason), 45):
                    text(reason[i:i+45], 890, 528 + (i // 45) * 25, .52)
            else:
                location, active = None, None
                text("Native settling; no model decision yet", 890, 225)
            if observation_index == len(rgb) - 1:
                text(f"Recorded outcome: {result['status']}", 580, 570, .58)
                text("Native task success" if result["native_success"] else "Native task FAILED", 580, 606, .7,
                     (30, 140, 30) if result["native_success"] else (200, 45, 45))
            for j, image in enumerate(frames):
                x, y = 20 + (j % cols) * cell_w, top + (j // cols) * cell_h
                t = float(prompt_view["frame_times"][j])
                in_active = active is not None and boundaries[active] <= t and (
                    t < boundaries[active+1] or (active == len(boundaries)-2 and t == boundaries[active+1]))
                color = (240, 205, 145) if in_active else (223, 230, 226)
                canvas[y:y+cell_h-6, x:x+cell_w-8] = color
                picture(image, x+4, y+24, cell_w-16, cell_h-42)
                labels = [f"s{k}" for k, f in enumerate(state_indices) if f == j]
                text(f"Prompt {j} | t={t:.2f} " + "/".join(labels), x+4, y+18, .42)
                if location is not None and state_indices[location] == j:
                    cv2.rectangle(canvas, (x, y), (x+cell_w-9, y+cell_h-7), (0, 165, 205), 5)
            text("Cyan: representative frame for predicted state | orange: active requirement interval | s/g: model predictions", 20, height-18, .54)
            writer.append_data(canvas)
            if observation_index == len(rgb)-1:
                poster = canvas
        writer.close()
        cv2.imwrite(str(movie.with_suffix(".png")), cv2.cvtColor(poster, cv2.COLOR_RGB2BGR))
        receipts.append(dict(trial_uid=trial_uid, result=result, movie=str(movie),
            movie_sha256=file_sha(movie), trace_sha256=file_sha(trial / "trace.hdf5"),
            events_sha256=file_sha(trial / "events.jsonl"), prompt=entry["prompt"],
            prompt_encoding_sha256_verified=prompt_view["encoding_sha256"],
            predicted_boundary_times=boundaries.tolist(),
            representative_state_prompt_frame_indices=state_indices.tolist(),
            recorded_RGB=True, policy_rollout_repeated=False, fps=20))
        print(json.dumps(dict(trial=trial_uid, movie=str(movie), status=result["status"])), flush=True)
    dataset.replay_buffer.close()
    (args.output / "visualization_receipt.json").write_text(
        json.dumps(receipts, indent=2, allow_nan=False) + "\n", encoding="ascii")


if __name__ == "__main__":
    main()
