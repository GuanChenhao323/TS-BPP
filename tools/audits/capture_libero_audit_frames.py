"""Save bounded train source contact sheets using native BPP flip/resize rules."""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_root), str(_root / "implementation")]


import argparse
from datetime import datetime, timezone
import hashlib
import json
import os

from tools.audits.run_libero_alignment_suite import verify_task


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import h5py
    import numpy as np
    from PIL import Image, ImageDraw
    import torch
    import torch.nn.functional as F

    torch.set_num_threads(2)
    plan = json.loads(args.plan.read_text())
    if len(plan["tasks"]) > 8:
        raise ValueError("Bounded source-frame audit allows at most eight tasks")
    for task in plan["tasks"]:
        verify_task(task)
    args.out_dir.mkdir(parents=True, exist_ok=False)
    report = {"created_utc": datetime.now(timezone.utc).isoformat(), "command_scope": "CPU only, read-only train source frames",
              "preprocessing": "Native dataset: THWC uint8 -> TCHW float32/255, vertical flip, torch bilinear resize to 224 with align_corners=False; rounded uint8 only for PNG visualization",
              "plan_sha256": hashlib.sha256(args.plan.read_bytes()).hexdigest(), "episodes": []}
    for index, task in enumerate(plan["tasks"]):
        source_path = Path(task["canonical_path"])
        before = source_path.stat()
        with h5py.File(source_path, "r") as source:
            for episode in task["episodes"]:
                demo = source["data"][episode["demo_key"]]
                length = len(demo["actions"])
                anchors = sorted({0, 1, 5, 6, length // 2, length - 1})
                if length != episode["length"] or length < 7:
                    raise ValueError("Unexpected demo length")
                canvas = Image.new("RGB", (224 * len(anchors), 505), "white")
                draw = ImageDraw.Draw(canvas)
                draw.text((4, 3), f"task{index} {episode['demo_key']}: train source observations; final stored frame is not a success label", fill="black")
                for row, field in enumerate(("agentview_rgb", "eye_in_hand_rgb")):
                    raw = np.stack([demo["obs"][field][anchor] for anchor in anchors])
                    if raw.shape[1:] != (128, 128, 3) or raw.dtype != np.uint8:
                        raise ValueError("This fixed audit expects the observed 128x128 uint8 RGB schema")
                    x = np.moveaxis(raw, -1, 1).astype(np.float32) / 255.0
                    x = F.interpolate(torch.from_numpy(x[:, :, ::-1].copy()), size=(224, 224), mode="bilinear", align_corners=False)
                    images = (x.permute(0, 2, 3, 1).numpy() * 255).round().clip(0, 255).astype(np.uint8)
                    for column, (anchor, pixels) in enumerate(zip(anchors, images)):
                        top = 25 + row * 240
                        draw.text((column * 224 + 4, top), f"{field} [{anchor}]", fill="black")
                        canvas.paste(Image.fromarray(pixels), (column * 224, top + 16))
                output = args.out_dir / f"task{index}_{episode['demo_key']}.png"
                with output.open("xb") as stream:
                    canvas.save(stream, format="PNG")
                actions = np.stack([demo["actions"][anchor] for anchor in anchors])
                report["episodes"].append({"task_uid": task["task_uid"], "episode_uid": episode["episode_uid"],
                    "role": "train", "length": length, "anchors": anchors,
                    "actions_shape": list(demo["actions"].shape), "states_shape": list(demo["states"].shape),
                    "obs_shapes": {key: list(value.shape) for key, value in demo["obs"].items()},
                    "raw_action_norms_at_anchors": np.linalg.norm(actions, axis=1).tolist(),
                    "raw_action_min_at_anchors": float(actions.min()), "raw_action_max_at_anchors": float(actions.max()),
                    "state_time_at_anchors": [float(demo["states"][anchor, 0]) for anchor in anchors],
                    "seed": int(demo.attrs["seed"]) if "seed" in demo.attrs else None,
                    "abs_actions_present": "abs_actions" in demo,
                    "last_stored_obs_source_index": length - 1,
                    "stored_final_flags_not_success_labels": {key: int(demo[key][-1]) for key in ("rewards", "dones") if key in demo},
                    "source_macros_image_convention": str(source["data"].attrs.get("macros_image_convention", "unknown")),
                    "png": str(output), "png_sha256": hashlib.sha256(output.read_bytes()).hexdigest(), "png_bytes": output.stat().st_size})
        after = source_path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError("Source file changed during bounded frame capture")
    with (args.out_dir / "source_frames.json").open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(json.dumps({"episodes": len(report["episodes"]), "png_bytes": sum(e["png_bytes"] for e in report["episodes"])}))


if __name__ == "__main__":
    main()
