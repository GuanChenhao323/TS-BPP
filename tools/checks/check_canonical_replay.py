#!/usr/bin/env python3
"""CPU minibatch/normalizer smoke check; no simulation or replay cache creation."""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_root), str(_root / "implementation")]


import argparse
from collections import Counter
import json
import os
import tempfile

from omegaconf import OmegaConf
import torch
from torch.utils.data import DataLoader
import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, nargs="+", required=True)
    parser.add_argument("--bpp-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--relocated-next-to-manifest", action="store_true",
                        help="Use already verified <stem>.hdf5 beside each <stem>.manifest.json")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    bpp = args.bpp_root.resolve()
    data_root = args.data_root.resolve()
    temp_root = data_root / "tmp"
    temp_root.mkdir(parents=True, exist_ok=True)
    records = [json.loads(path.read_text()) for path in args.manifest]
    task_uids = [record["task_uid"] for record in records]
    overrides = None
    if args.relocated_next_to_manifest:
        overrides = {}
        for manifest, record in zip(args.manifest, records):
            if not manifest.name.endswith(".manifest.json"):
                raise ValueError("Relocation expects <stem>.manifest.json filenames")
            name = manifest.name.removesuffix(".manifest.json")
            if not name.endswith(".hdf5"):
                name += ".hdf5"
            path = manifest.with_name(name).resolve()
            if not path.is_file():
                raise FileNotFoundError(path)
            overrides[record["task_uid"]] = str(path)
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory(prefix="canonical-cpu-check-", dir=temp_root) as temporary:
        lib = bpp / "deps/LIBERO/libero/libero"
        config = dict(benchmark_root=str(lib), bddl_files=str(lib / "bddl_files"),
                      init_states=str(lib / "init_files"), datasets=str(data_root),
                      assets=str(lib / "assets"))
        Path(temporary, "config.yaml").write_text(yaml.safe_dump(config))
        os.environ["LIBERO_CONFIG_PATH"] = temporary
        from tsbpp.canonical_libero_dataset import CanonicalLiberoDataset
        from behavior_prompting.train_network.utils.prompt_util import collate_prompts

        defaults = OmegaConf.load(bpp / "behavior_prompting/train_network/config/task/libero_defaults.yaml")
        config = OmegaConf.create({"task": defaults})
        shape = OmegaConf.create(OmegaConf.to_container(config.task.shape_meta, resolve=True))
        shape.use_prompting = True
        forbidden_cache = Path(temporary, "forbidden-cache")
        train = CanonicalLiberoDataset(
            manifest_paths=args.manifest, path_overrides=overrides, task_uids=task_uids,
            train_episode_uids=None, role="train", expected_train_demos=20, expected_val_demos=5,
            shape_meta=shape, sample_type="task", action_padding=True,
            dataset_name="canonical_cpu_check", cache_dir=str(forbidden_cache), use_cache=True)
        val = None
        try:
            val = train.get_validation_dataset()
            normalizer = train.get_normalizer()
            batch = next(iter(DataLoader(train, batch_size=2, num_workers=0, collate_fn=collate_prompts)))
            assert batch["action"].shape == (2, int(shape.action.horizon), 10)
            assert torch.isfinite(batch["action"]).all()
            assert set(train.replay_buffer.meta["episode_roles"]) == {"train"}
            assert set(val.replay_buffer.meta["episode_roles"]) == {"val"}
            assert not forbidden_cache.exists(), "Unexpected replay cache creation"
            result = dict(status="success", command=sys.argv, python=sys.version.split()[0],
                          torch=torch.__version__, device="cpu", task_uids=task_uids,
                          train_episodes=train.replay_buffer.n_episodes, val_episodes=val.replay_buffer.n_episodes,
                          train_tasks=dict(Counter(train.replay_buffer.meta["task_uids"])),
                          action_shape=list(batch["action"].shape),
                          image_shape=list(batch["obs"]["agentview_rgb"].shape),
                          prompt_present="prompt" in batch["obs"], cache_created=False,
                          normalizer_ee_pos_max=normalizer["ee_pos"].get_input_stats()["max"].detach().tolist(),
                          time_alignment="native_unchanged", rollout_tested=False)
        finally:
            train.replay_buffer.close()
            if val is not None:
                val.replay_buffer.close()
    encoded = json.dumps(result, ensure_ascii=False, indent=2)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("x") as stream:
            stream.write(encoded + "\n")
    print(encoded)


if __name__ == "__main__":
    main()
