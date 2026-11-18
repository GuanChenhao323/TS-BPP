"""Run with the jumpbox BPP Python, passing Chain or Combination."""

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path


def check_suite(suite):
    root = Path("/data/guanchenhao/dataset") / suite / "debug8"
    if not (root / "config.yaml").is_file():
        raise FileNotFoundError(root / "config.yaml")
    manifest = json.loads((root / "manifest.json").read_text())
    os.environ["LIBERO_CONFIG_PATH"] = str(root)

    from libero.libero import get_libero_path
    from omegaconf import OmegaConf
    from torch.utils.data import DistributedSampler

    from behavior_prompting.train_network.dataset.libero_replay_image_dataset import (
        LiberoReplayImageDataset,
    )
    from behavior_prompting.train_network.utils.libero_util import (
        discover_and_register_benchmarks,
        get_hdf5_files,
        hdf5_to_task,
    )

    discover_and_register_benchmarks()
    config = Path("/home/guanchenhao/BPP/behavior_prompting/train_network/config/task")
    task_config = OmegaConf.load(config / "libero_defaults.yaml")
    shape_meta = OmegaConf.create({"task": task_config}).task.shape_meta
    task_names = {"Chain": "liberogen_goal_chain", "Combination": "liberogen_spatial_combination"}
    splits = OmegaConf.load(config / (task_names[suite] + ".yaml"))
    expected = {("train", view) for view in splits.dataset_splits}
    expected.update(("test", view) for view in splits.unseen_dataset_splits)
    actual = [(record["split"], Path(record["path"]).parent.name) for record in manifest["files"]]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError(f"Manifest splits {actual} do not match the BPP task configuration {expected}")
    cache_parent = os.environ.get("BPP_DEBUG_CACHE_PARENT", "/dev/shm")

    with tempfile.TemporaryDirectory(prefix="bpp-debug8-", dir=cache_parent) as cache:
        for record in manifest["files"]:
            path = root / record["path"]
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() != record["subset_sha256"]:
                raise ValueError(f"Subset hash mismatch: {path}")

            view = path.parent.name
            paths = get_hdf5_files(get_libero_path("datasets"), [view])
            if set(map(Path, paths)) != {path}:
                raise ValueError(f"Unexpected task files in {view}: {paths}")
            task = hdf5_to_task(str(path))
            for key, filename in (("bddl_files", task.bddl_file), ("init_states", task.init_states_file)):
                companion = Path(get_libero_path(key)) / task.problem_folder / filename
                if not companion.is_file():
                    raise FileNotFoundError(companion)

            dataset = LiberoReplayImageDataset(
                shape_meta=shape_meta, dataset_splits=[view], dataset_name=view,
                cache_dir=cache, val_ratio=0, sample_type="task", action_padding=True,
            )
            indices = []
            for rank in range(8):
                sampler = DistributedSampler(dataset, num_replicas=8, rank=rank, shuffle=False)
                index = next(iter(sampler))
                indices.append(index)
                sample = dataset[index]
                cameras = sample["obs"]
                action = sample["action"]
                camera_shapes = {
                    key: tuple(cameras[key].shape) for key in ("agentview_rgb", "eye_in_hand_rgb")
                }
            if len(set(indices)) != 8:
                raise ValueError(f"Expected distinct first samples across ranks in {view}: {indices}")
            print(f"PASS {record['split']} {view}: windows={len(dataset)} "
                  f"obs={camera_shapes} action={tuple(action.shape)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("Chain", "Combination"))
    check_suite(parser.parse_args().suite)
