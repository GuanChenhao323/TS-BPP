"""Native minibatch tests; runner constructor tests do not launch simulation."""

import ast
import importlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np
from omegaconf import OmegaConf
import torch
from torch.utils.data import DataLoader
import yaml

from behavior_prompting.common.replay_buffer import ReplayBuffer
from tsbpp.hdf5_replay import Hdf5ReplayView, episode_refs_from_manifests


class CanonicalHookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config_tmp = tempfile.TemporaryDirectory(prefix="tsbpp-libero-config-test-")
        cls.previous_config = os.environ.get("LIBERO_CONFIG_PATH")
        os.environ["LIBERO_CONFIG_PATH"] = cls.config_tmp.name
        root = Path(__file__).resolve().parents[3] / "BPP/deps/LIBERO/libero/libero"
        paths = {"benchmark_root": str(root), "bddl_files": str(root / "bddl_files"),
                 "init_states": str(root / "init_files"), "datasets": cls.config_tmp.name,
                 "assets": str(root / "assets")}
        config_file = Path(cls.config_tmp.name, "config.yaml")
        config_file.write_text(yaml.safe_dump(paths))
        # LIBERO reads the environment only at import and get_libero_path later
        # opens that cached module-global filename. A previous test class may
        # already have imported it using a temporary directory now removed.
        # Patch only this process's globals, never a production config file.
        libero = importlib.import_module("libero.libero")
        cls.libero_config_patch = patch.multiple(libero, libero_config_path=cls.config_tmp.name,
                                                 config_file=str(config_file))
        cls.libero_config_patch.start()
        try:
            cls.module = importlib.import_module("tsbpp.canonical_libero_dataset")
        except Exception:
            cls.tearDownClass()
            raise

    @classmethod
    def tearDownClass(cls):
        cls.libero_config_patch.stop()
        if cls.previous_config is None:
            os.environ.pop("LIBERO_CONFIG_PATH", None)
        else:
            os.environ["LIBERO_CONFIG_PATH"] = cls.previous_config
        cls.config_tmp.cleanup()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="tsbpp-native-hook-test-")
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.records = []
        for uid, base_value, demos in (("suite/a", 10, [(0, "train"), (1, "train"), (7, "val")]),
                                       ("suite/other", 500, [(0, "train"), (1, "train"), (7, "val")]),
                                       ("heldout/c", 900, [(0, "test"), (3, "test")])):
            path = self.base / (uid.replace("/", "_") + ".hdf5")
            episodes = []
            with h5py.File(path, "w") as file:
                for demo, role in demos:
                    length = 6
                    group = file.create_group(f"data/demo_{demo}")
                    value = base_value + (1000 if role == "val" else demo)
                    pos = np.arange(length * 3, dtype=np.float32).reshape(length, 3) / 100 + value
                    ori = np.full((length, 3), 0.1, dtype=np.float32)
                    actions = np.concatenate((pos, ori, np.zeros((length, 1), dtype=np.float32)), axis=-1)
                    rgb = np.arange(length * 3 * 4 * 3, dtype=np.uint8).reshape(length, 3, 4, 3)
                    for key, arr in {"actions": actions, "obs/ee_pos": pos, "obs/ee_ori": ori,
                                     "obs/gripper_states": np.zeros((length, 2), dtype=np.float32),
                                     "obs/agentview_rgb": rgb, "obs/eye_in_hand_rgb": 255 - rgb}.items():
                        group.create_dataset(key, data=arr, compression="gzip")
                    episodes.append(dict(demo_key=f"demo_{demo}", episode_uid=f"{uid}::demo_{demo}",
                                         role=role, length=length))
            self.records.append(dict(status="success", verified=True, canonical_published=True,
                                     task_uid=uid, language="same task text", canonical_path=str(path),
                                     episodes=episodes))
        obs = {key: {"type": "rgb" if key.endswith("rgb") else "low_dim", "horizon": 2,
                     "down_sample_steps": 1, "prompt_type": "observation" if key.endswith("rgb") else "proprioception",
                     "ignore_by_policy": False}
               for key in ("agentview_rgb", "eye_in_hand_rgb", "ee_pos", "ee_ori", "gripper_states")}
        obs["task_language"] = dict(type="low_dim", horizon=1, in_replay_buffer=False,
                                    prompt_type="ignore", ignore_by_policy=True)
        self.shape = OmegaConf.create(dict(use_prompting=False, prompt_sample_mode="pair",
                                          prompt_chunk_n_actions=2, pad_end_prompt_actions="zeros",
                                          action=dict(horizon=3, down_sample_steps=1, shape=[10], rep="delta"), obs=obs))
        self.args = dict(manifest_paths=self.records, task_uids=["suite/a"], role="train",
                         train_episode_uids=None, expected_train_demos=2, expected_val_demos=1,
                         shape_meta=self.shape, sample_type="task", action_padding=True,
                         dataset_name="synthetic", cache_dir=str(self.base / "cache"), use_cache=True,
                         val_ratio=0.95)

    def dataset(self, **changes):
        dataset = self.module.CanonicalLiberoDataset(**(self.args | changes))
        self.addCleanup(dataset.replay_buffer.close)
        return dataset

    def add_demo(self, record, demo, role):
        """Add a distinct-UID demonstration only inside this test's temp HDF5."""
        with h5py.File(record["canonical_path"], "a") as file:
            file.copy("data/demo_0", file["data"], name=f"demo_{demo}")
        record["episodes"].append(dict(demo_key=f"demo_{demo}", role=role, length=6,
                                       episode_uid=f"{record['task_uid']}::demo_{demo}"))

    def assert_distinct_pairs(self, dataset):
        sampler, replay = dataset.sampler, dataset.replay_buffer
        query_episodes = sampler.indices[:, 1].astype(np.int64)
        prompt_episodes = sampler.task_to_episode_idxs[sampler.prompt_indices]
        for field in ("task_uids", "episode_roles"):
            np.testing.assert_array_equal(replay.meta[field][query_episodes], replay.meta[field][prompt_episodes])
        self.assertTrue((replay.meta["episode_roles"][prompt_episodes] == dataset.role).all())
        self.assertTrue((replay.meta["episode_uids"][query_episodes] != replay.meta["episode_uids"][prompt_episodes]).all())
        self.assertTrue(sampler.mask[sampler.prompt_indices].all())
        if replay.is_task_error_correction is not None:
            self.assertFalse(replay.is_task_error_correction[sampler.prompt_indices].any())

    def assert_nested_equal(self, a, b):
        if isinstance(a, dict):
            self.assertEqual(set(a), set(b))
            for key in a:
                self.assert_nested_equal(a[key], b[key])
        elif isinstance(a, torch.Tensor):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
        else:
            self.assertEqual(a, b)

    def test_native_minibatch_matches_and_no_cache_is_created(self):
        dataset = self.dataset()
        eager = ReplayBuffer({"data": {k: v[:] for k, v in dataset.replay_buffer.items()},
                              "meta": dataset.replay_buffer.meta, "labels": {}})
        native = self.module.LiberoReplayImageDataset(
            shape_meta=self.shape, replay_buffer=eager, sample_type="task", action_padding=True)
        actual = next(iter(DataLoader(dataset, batch_size=2, shuffle=False)))
        expected = next(iter(DataLoader(native, batch_size=2, shuffle=False)))
        self.assert_nested_equal(actual, expected)
        self.assertEqual(actual["action"].shape, (2, 3, 10))
        self.assertEqual(actual["obs"]["agentview_rgb"].shape, (2, 2, 3, 224, 224))
        self.assertFalse((self.base / "cache").exists())

    def test_fixed_validation_and_normalizer_exclude_other_tasks_and_test(self):
        # Inaccessible held-out and unused tasks make accidental reads fail.
        for record in self.records[1:]:
            Path(record["canonical_path"]).unlink()
        dataset = self.dataset()
        val = dataset.get_validation_dataset()
        self.addCleanup(val.replay_buffer.close)
        self.assertEqual(dataset.replay_buffer.n_episodes, 2)
        self.assertEqual(val.replay_buffer.n_episodes, 1)
        self.assertEqual(set(val.replay_buffer.meta["episode_roles"]), {"val"})
        self.assertEqual(list(dataset.get_training_split_info().values()), [True, True, False])
        self.assertEqual(len(dataset), 12)
        self.assertEqual(len(val), 6)
        with patch("tsbpp.hdf5_replay.h5py.File", side_effect=AssertionError("unexpected file read")):
            normalizer = dataset.get_normalizer()
        val_normalizer = val.get_normalizer()
        for normal in (normalizer, val_normalizer):
            stats = normal["ee_pos"].get_input_stats()
            self.assertLess(float(stats["max"].detach().max()), 12)
            self.assertGreaterEqual(float(stats["min"].detach().min()), 10)
        for key, value in normalizer.state_dict().items():
            torch.testing.assert_close(value, val_normalizer.state_dict()[key])
        self.assertFalse((self.base / "cache").exists())

    def test_explicit_train_subset_and_reused_prompt_buffer(self):
        self.shape.use_prompting = True
        chosen = ["suite/a::demo_1"]
        dataset = self.dataset(train_episode_uids=chosen, expected_train_demos=1)
        prompt = self.dataset(train_episode_uids=chosen, expected_train_demos=1, only_prompt=True,
                              replay_buffer=dataset.replay_buffer,
                              training_split_info=dataset.get_training_split_info())
        self.assertIs(prompt.replay_buffer, dataset.replay_buffer)
        self.assertEqual(prompt.replay_buffer.meta["episode_uids"].tolist(), chosen)
        self.assertIn("prompt", prompt[0]["obs"])
        with self.assertRaises(ValueError):
            self.dataset(train_episode_uids=["suite/a::demo_7"], expected_train_demos=1)
        with self.assertRaises(ValueError):
            self.dataset(replay_buffer=dataset.replay_buffer)
        with self.assertRaises(ValueError):
            self.dataset(training_split_info={})
        self.assertFalse((self.base / "cache").exists())

    def test_default_pairing_remains_native_including_epoch_shuffle(self):
        self.shape.use_prompting = True
        dataset = self.dataset(seed=31)
        eager = ReplayBuffer({"data": {k: v[:] for k, v in dataset.replay_buffer.items()},
                              "meta": dataset.replay_buffer.meta, "labels": {}})
        native = self.module.LiberoReplayImageDataset(
            shape_meta=self.shape, replay_buffer=eager, sample_type="task", action_padding=True, seed=31)
        self.assertFalse(dataset.strict_distinct_episode)
        for seed in (None, 7, 21):
            if seed is not None:
                dataset.shuffle_data_ordering(seed)
                native.shuffle_data_ordering(seed)
            np.testing.assert_array_equal(dataset.sampler.indices, native.sampler.indices)
            np.testing.assert_array_equal(dataset.sampler.prompt_indices, native.sampler.prompt_indices)
            self.assert_nested_equal(dataset[0], native[0])
        # The default deliberately retains the upstream self-pair possibility.
        self.assertTrue((dataset.sampler.indices[:, 1] == dataset.sampler.prompt_indices).any())

    def test_strict_pairs_are_task_role_and_episode_uid_scoped(self):
        self.shape.use_prompting = True
        for record in self.records[:2]:
            self.add_demo(record, 8, "val")
        Path(self.records[2]["canonical_path"]).unlink()  # Held-out data must never be read.
        dataset = self.dataset(task_uids=["suite/a", "suite/other"], expected_val_demos=2,
                               strict_distinct_episode=True)
        self.assert_distinct_pairs(dataset)
        sample = dataset[0]
        self.assertNotEqual(sample["metadata"]["episode_idx"],
                            sample["obs"]["prompt"]["metadata"]["episode_indices"].item())
        validation = dataset.get_validation_dataset()
        self.addCleanup(validation.replay_buffer.close)
        self.assertTrue(validation.strict_distinct_episode)
        self.assert_distinct_pairs(validation)
        for seed in (1, 2, 11):
            dataset.shuffle_data_ordering(seed)
            validation.shuffle_data_ordering(seed)
            self.assert_distinct_pairs(dataset)
            self.assert_distinct_pairs(validation)
        self.assertFalse((self.base / "cache").exists())

    def test_strict_pair_seed_reproducibility_and_epoch_refresh(self):
        self.shape.use_prompting = True
        self.add_demo(self.records[0], 2, "train")
        first = self.dataset(expected_train_demos=3, strict_distinct_episode=True, seed=19)
        second = self.dataset(expected_train_demos=3, strict_distinct_episode=True, seed=19)
        original_queries = first.sampler.indices.copy()
        initial_pairs = first.sampler.prompt_indices.copy()
        np.testing.assert_array_equal(initial_pairs, second.sampler.prompt_indices)
        first.shuffle_data_ordering(seed=20)
        second.shuffle_data_ordering(seed=20)
        np.testing.assert_array_equal(first.sampler.prompt_indices, second.sampler.prompt_indices)
        np.testing.assert_array_equal(first.sampler.indices, original_queries)
        self.assertFalse(np.array_equal(first.sampler.prompt_indices, initial_pairs))
        first.shuffle_data_ordering(seed=19)
        np.testing.assert_array_equal(first.sampler.prompt_indices, initial_pairs)
        self.assertTrue(first.requires_epoch_shuffle())
        self.assert_distinct_pairs(first)

    def test_explicit_recovery_episode_is_query_data_but_never_a_prompt(self):
        self.shape.use_prompting = True
        recovery_path = self.base / "suite_a_recovery.hdf5"
        with h5py.File(self.records[0]["canonical_path"], "r") as source, h5py.File(recovery_path, "w") as target:
            source.copy("data/demo_0", target.require_group("data"), name="recovery_0")
        recovery_uid = "suite/a::recovery::0"
        recovery_record = dict(
            status="success", verified=True, canonical_published=True,
            task_uid="suite/a", language="same task text",
            canonical_path=str(recovery_path),
            episodes=[dict(demo_key="recovery_0", episode_uid=recovery_uid,
                           role="train", length=6, is_error_correction=True)])
        dataset = self.dataset(
            additional_manifest_paths=[recovery_record],
            additional_train_episode_uids=[recovery_uid])
        replay, sampler = dataset.replay_buffer, dataset.sampler
        self.assertEqual(replay.n_episodes, 3)
        self.assertEqual(replay.meta["is_episode_error_correction"].tolist(),
                         [False, False, True])
        self.assertTrue(replay.is_task_error_correction[-1])
        query_task_indices = sampler.indices[:, 2].astype(np.int64)
        self.assertTrue(np.isin(2, query_task_indices))
        self.assertFalse(replay.is_task_error_correction[sampler.prompt_indices].any())
        validation = dataset.get_validation_dataset()
        self.addCleanup(validation.replay_buffer.close)
        self.assertEqual(validation.replay_buffer.n_episodes, 1)
        self.assertFalse(validation.replay_buffer.is_task_error_correction.any())

    def test_strict_pairing_keeps_mask_and_non_ec_prompt_constraints(self):
        self.shape.use_prompting = True
        for demo in (2, 3):
            self.add_demo(self.records[0], demo, "train")
        dataset = self.dataset(expected_train_demos=4, strict_distinct_episode=True)
        # Exercise the sampler's actual native segment eligibility, without
        # altering data files or broadening the canonical training selection.
        dataset.sampler.mask[1] = False
        dataset.replay_buffer.meta["is_task_error_correction"] = np.array([False, False, True, False])
        dataset.shuffle_data_ordering(seed=5)
        self.assert_distinct_pairs(dataset)
        self.assertFalse(np.isin(dataset.sampler.prompt_indices, [1, 2]).any())
        self.assertFalse((dataset.sampler.indices[:, 2] == 1).any())
        self.assertTrue((dataset.sampler.indices[:, 2] == 2).any())  # EC queries remain legitimate.

    def test_strict_missing_candidates_and_shared_prompt_bypass_are_rejected(self):
        self.shape.use_prompting = True
        with self.assertRaisesRegex(ValueError, "suite/a.*train.*demo_1.*no different-UID prompt"):
            self.dataset(train_episode_uids=["suite/a::demo_1"], expected_train_demos=1,
                         strict_distinct_episode=True)
        dataset = self.dataset(strict_distinct_episode=True)
        with self.assertRaisesRegex(ValueError, "role 'val'.*no different-UID prompt"):
            dataset.get_validation_dataset()  # This fixture has only one validation episode.
        with self.assertRaisesRegex(ValueError, "batch-aware adapter"):
            self.dataset(strict_distinct_episode=True, only_prompt=True)
        with self.assertRaisesRegex(ValueError, "batch-aware adapter"):
            dataset.set_ignore_prompt(True)
        self.assertFalse(dataset.get_ignore_prompt())
        dataset.set_ignore_prompt(False)
        with self.assertRaisesRegex(ValueError, "requires task sampling with pair prompting"):
            self.dataset(strict_distinct_episode=True, sample_type="episode")
        with self.assertRaisesRegex(ValueError, "explicit bool"):
            self.dataset(strict_distinct_episode="true")
        # A later epoch cannot silently fall back to the query's own episode.
        dataset.sampler.mask[1] = False
        with self.assertRaisesRegex(ValueError, "no different-UID prompt"):
            dataset.shuffle_data_ordering(seed=2)
        with self.assertRaises(IndexError):
            dataset[0]  # No stale or self-paired sample remains usable after failure.

    def test_language_tokenizer_receives_source_text_and_parent_getitem_is_inherited(self):
        texts = []

        def tokenize(text, **kwargs):
            texts.append(text)
            return {"input_ids": np.zeros((1, 77), dtype=np.int64)}

        self.shape.obs.task_language.ignore_by_policy = False
        with patch.object(self.module, "LiberoReplayImageDataset", wraps=self.module.LiberoReplayImageDataset):
            with patch("behavior_prompting.train_network.dataset.libero_replay_image_dataset.CLIPTokenizer.from_pretrained",
                       return_value=tokenize):
                dataset = self.dataset(text_encoder_model_name="unused-test-model")
                data = dataset[0]
        self.assertEqual(texts, ["same task text"])
        self.assertEqual(data["obs"]["task_language"].shape, (1, 77))
        self.assertNotIn("__getitem__", self.module.CanonicalLiberoDataset.__dict__)

    def test_runner_constructor_selects_exact_task_role_and_does_not_override_run(self):
        # Execute the real subclass constructor against a no-environment parent.
        # This verifies storage wiring only; simulation remains a remote smoke test.
        source = Path(__file__).resolve().parents[1] / "tsbpp/canonical_libero_runner.py"
        node = next(n for n in ast.parse(source.read_text()).body if isinstance(n, ast.ClassDef))

        class Parent:
            def __init__(self, **kwargs):
                self.replay_buffer = None
                self.received_args = kwargs

        namespace = dict(LiberoImageRunner=Parent, Path=Path, Hdf5ReplayView=Hdf5ReplayView,
                         episode_refs_from_manifests=episode_refs_from_manifests,
                         select_experiment_episodes=self.module.select_experiment_episodes,
                         replay_options_from_shape_meta=self.module.replay_options_from_shape_meta)
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), namespace)
        cls = namespace["CanonicalLiberoRunner"]
        common = dict(manifest_paths=self.records, task_uids=["suite/a", "heldout/c"],
                      train_episode_uids=["suite/a::demo_1"], expected_train_demos=1,
                      expected_val_demos=1, shape_meta=self.shape)
        for seen, record, count in ((True, self.records[0], 1), (False, self.records[2], 2)):
            runner = cls(dataset_path=record["canonical_path"], is_seen=seen, **common)
            self.addCleanup(runner.replay_buffer.close)
            self.assertEqual(runner.canonical_task_uid, record["task_uid"])
            self.assertEqual(runner.replay_buffer.n_episodes, count)
            self.assertEqual(set(runner.replay_buffer.meta["episode_roles"]), {"train" if seen else "test"})
        self.assertNotIn("run", cls.__dict__)
        with self.assertRaises(ValueError):
            cls(dataset_path=self.records[1]["canonical_path"], is_seen=True, **common)
        with self.assertRaises(ValueError):
            cls(dataset_path=self.records[0]["canonical_path"], is_seen=False, **common)
        self.assertFalse((self.base / "cache").exists())


if __name__ == "__main__":
    unittest.main()
