"""Numeric and worker-process contracts for the canonical HDF5 backend."""

import ast
from dataclasses import replace
import json
import multiprocessing as mp
import os
from pathlib import Path
import pickle
import tempfile
import unittest

import h5py
import numpy as np

from behavior_prompting.common.replay_buffer import ReplayBuffer
from behavior_prompting.train_network.common.sampler import SequenceSampler, get_train_mask
from behavior_prompting.train_network.model.common.rotation_transformer import RotationTransformer
from tsbpp.hdf5_replay import EpisodeRef, Hdf5ReplayView, episode_refs_from_manifests


def native_action_converter():
    # Import just the original pure function, avoiding unrelated LIBERO config,
    # tokenizer, and environment initialization needed by the full dataset module.
    path = Path(__file__).resolve().parents[3] / "BPP/behavior_prompting/train_network/dataset/libero_replay_image_dataset.py"
    node = next(n for n in ast.parse(path.read_text()).body
                if isinstance(n, ast.FunctionDef) and n.name == "_convert_actions")
    namespace = {"np": np}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["_convert_actions"]


def worker_read(connection, view):
    try:
        before = (view._pool.pid, len(view._pool.handles))
        frames = view["agentview_rgb"][[0, -1, 0]]
        connection.send((os.getpid(), view._pool.pid, len(view._pool.handles), before, frames))
        view.close()
    finally:
        connection.close()


class Hdf5ReplayTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="tsbpp-hdf5-test-")
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.refs, self.raw = [], {}
        specifications = [
            ("suite/a", [("demo_0", "train", 2), ("demo_7", "val", 3)]),
            ("suite/b", [("demo_4", "train", 5), ("demo_9", "val", 1), ("demo_8", "test", 4)]),
        ]
        rng = np.random.default_rng(28)
        for task_i, (uid, demos) in enumerate(specifications):
            path = self.base / f"task_{task_i}.hdf5"
            with h5py.File(path, "w") as file:
                for demo_i, (demo_key, role, length) in enumerate(demos):
                    group = file.create_group(f"data/{demo_key}")
                    actions = rng.normal(size=(length, 7))  # float64 tests cast-before-transform parity
                    ori = rng.normal(size=(length, 3))
                    pos = rng.normal(size=(length, 3))
                    gripper = rng.normal(size=(length, 2))
                    offset = 50 * task_i + 10 * demo_i
                    rgb = np.arange(length * 2 * 3 * 3, dtype=np.uint8).reshape(length, 2, 3, 3) + offset
                    arrays = {"actions": actions, "abs_actions": actions + 0.2,
                              "obs/ee_ori": ori, "obs/ee_pos": pos, "obs/gripper_states": gripper,
                              "obs/agentview_rgb": rgb, "obs/eye_in_hand_rgb": 255 - rgb}
                    for name, value in arrays.items():
                        group.create_dataset(name, data=value, chunks=(1, *value.shape[1:]), compression="gzip")
                    ref = EpisodeRef(str(path), uid, demo_key, f"{uid}::{demo_key}", role, length,
                                     "identical language on different tasks")
                    self.refs.append(ref)
                    self.raw[ref.episode_uid] = arrays
        self.view = Hdf5ReplayView(self.refs, roles=("train", "val"), max_open_files=1,
                                   include_abs_actions=True)
        self.addCleanup(self.view.close)

    def eager_data(self, view):
        transform = RotationTransformer(from_rep="axis_angle", to_rep="rotation_6d")
        convert = native_action_converter()
        parts = {key: [] for key in view.keys()}
        for ref in view.episodes:
            raw = self.raw[ref.episode_uid]
            for key in parts:
                if key in {"action", "abs_action"}:
                    path = "actions" if key == "action" else "abs_actions"
                    value = convert(raw[path].astype(np.float32), transform)
                else:
                    value = raw[f"obs/{key}"]
                    if key not in view.rgb_keys:
                        value = value.astype(np.float32)
                    if key == "ee_ori":
                        value = transform.forward(value).astype(np.float32)
                parts[key].append(value)
        return {key: np.concatenate(values) for key, values in parts.items()}

    def test_native_numeric_parity_all_keys_and_episode_boundaries(self):
        expected = self.eager_data(self.view)
        self.assertEqual(self.view.episode_ends.tolist(), [2, 5, 10, 11])
        self.assertEqual(self.view.get_task_to_episode_idxs().tolist(), [0, 1, 2, 3])
        for key, value in expected.items():
            np.testing.assert_array_equal(self.view[key][:], value)
            if key not in self.view.rgb_keys:
                self.assertEqual(self.view[key].dtype, np.float32)
        self.assertEqual(self.view["action"].shape, (11, 10))
        self.assertEqual(self.view["ee_ori"].shape, (11, 6))
        # Samples must own writable memory, just like original disk-Zarr reads.
        sample = self.view["ee_pos"][:2]
        sample[0, 0] = 12345
        self.assertNotEqual(self.view["ee_pos"][0, 0], 12345)
        episode = self.view.get_episode(2)["data"]
        for key, value in expected.items():
            np.testing.assert_array_equal(episode[key], value[5:10])

    def test_rgb_fancy_indices_restore_duplicates_order_and_cross_file_boundaries(self):
        expected = self.eager_data(self.view)["agentview_rgb"]
        arr = self.view["agentview_rgb"]
        for index in ([10, 0, 6, 1, 6, -1, 2], slice(None, None, -2),
                      slice(1, 10, 3), -1, 5, [], np.arange(11) % 3 == 0):
            np.testing.assert_array_equal(arr[index], expected[index])
        self.assertEqual(arr[[]].shape, (0, 2, 3, 3))
        for index in (11, -12, [1.5], True, [[1, 2]], np.array([2**64 - 1], dtype=np.uint64)):
            with self.assertRaises(IndexError):
                arr[index]
        with self.assertRaises(TypeError):
            np.asarray(arr)

    def test_roles_filtered_before_any_file_open_and_training_mask_is_fixed(self):
        missing_test = replace(self.refs[-1], path=str(self.base / "does-not-exist.hdf5"))
        train = Hdf5ReplayView([*self.refs[:-1], missing_test], roles=("train",))
        self.addCleanup(train.close)
        self.assertEqual(train.n_episodes, 2)
        self.assertEqual(train.n_steps, 7)
        self.assertEqual(set(train.meta["episode_roles"]), {"train"})
        split = self.view.fixed_training_split_info()
        mask = get_train_mask(self.view, "task", val_ratio=0.99, training_split_info=split, seed=999)
        np.testing.assert_array_equal(mask, [True, False, True, False])
        self.view.validate_role_counts({"train": 1, "val": 1})
        with self.assertRaises(ValueError):
            self.view.validate_role_counts({"train": 20, "val": 5})
        narrowed = self.view.select(roles=("val",), task_uids=("suite/a",))
        self.addCleanup(narrowed.close)
        self.assertEqual(narrowed.meta["episode_uids"].tolist(), ["suite/a::demo_7"])
        with self.assertRaises(ValueError):
            train.select(roles=("test",))
        test = Hdf5ReplayView(self.refs, roles=("test",))
        self.addCleanup(test.close)
        with self.assertRaises(ValueError):
            test.fixed_training_split_info()

    def test_native_sampler_matches_eager_buffer_and_keeps_task_uid_groups(self):
        shape_meta = {"use_prompting": False, "action": {"horizon": 3, "down_sample_steps": 1},
                      "obs": {key: {"type": "rgb" if key in self.view.rgb_keys else "low_dim",
                                    "horizon": 2, "down_sample_steps": 1}
                              for key in (*self.view.rgb_keys, *self.view.lowdim_keys)}}
        eager = ReplayBuffer({"data": self.eager_data(self.view), "meta": self.view.meta, "labels": {}})
        mask = np.array([True, False, True, False])
        lazy_sampler = SequenceSampler(shape_meta, self.view, mask, sample_type="task", action_padding=True)
        eager_sampler = SequenceSampler(shape_meta, eager, mask, sample_type="task", action_padding=True)
        self.assertEqual(len(lazy_sampler), 7)
        self.assertEqual(len(lazy_sampler.get_unique_task_name_to_dataset_indices()), 2)
        self.assertTrue(all(":" not in name for name in self.view.episode_names))
        for i in range(len(lazy_sampler)):
            actual, expected = lazy_sampler.sample_sequence(i), eager_sampler.sample_sequence(i)
            for key in actual:
                if key == "metadata":
                    self.assertEqual(actual[key], expected[key])
                else:
                    np.testing.assert_array_equal(actual[key], expected[key])

    def test_native_pair_prompts_and_prompt_only_match_eager_buffer(self):
        shape_meta = {"use_prompting": True, "prompt_sample_mode": "pair",
                      "prompt_chunk_n_actions": 2, "pad_end_prompt_actions": "zeros",
                      "action": {"horizon": 3, "down_sample_steps": 1},
                      "obs": {key: {"type": "rgb" if key in self.view.rgb_keys else "low_dim",
                                    "prompt_type": "observation" if key in self.view.rgb_keys else "proprioception",
                                    "horizon": 2, "down_sample_steps": 1}
                              for key in (*self.view.rgb_keys, *self.view.lowdim_keys)}}
        eager = ReplayBuffer({"data": self.eager_data(self.view), "meta": self.view.meta, "labels": {}})
        mask = np.array([True, False, True, False])

        def assert_nested_equal(actual, expected):
            if isinstance(actual, dict):
                self.assertEqual(set(actual), set(expected))
                for key in actual:
                    assert_nested_equal(actual[key], expected[key])
            elif isinstance(actual, (list, tuple)):
                self.assertEqual(len(actual), len(expected))
                for a, b in zip(actual, expected):
                    assert_nested_equal(a, b)
            else:
                np.testing.assert_array_equal(actual, expected)

        for only_prompt in (False, True):
            kwargs = dict(sample_type="task", action_padding=True, only_prompt=only_prompt, seed=7)
            lazy_sampler = SequenceSampler(shape_meta, self.view, mask, **kwargs)
            eager_sampler = SequenceSampler(shape_meta, eager, mask, **kwargs)
            for index in range(len(lazy_sampler)):
                assert_nested_equal(lazy_sampler.sample_sequence(index), eager_sampler.sample_sequence(index))

    def test_lru_and_pickle_do_not_keep_open_handles(self):
        self.assertEqual(len(self.view._pool.handles), 0)
        self.view["agentview_rgb"][0]
        old_handle = next(iter(self.view._pool.handles.values()))
        self.view["agentview_rgb"][-1]
        self.assertEqual(len(self.view._pool.handles), 1)
        self.assertFalse(old_handle.id.valid)
        restored = pickle.loads(pickle.dumps(self.view))
        self.addCleanup(restored.close)
        self.assertEqual(len(restored._pool.handles), 0)
        self.assertIs(restored["agentview_rgb"].pool, restored._pool)
        np.testing.assert_array_equal(restored["agentview_rgb"][[0, -1]], self.view["agentview_rgb"][[0, -1]])
        self.assertEqual(len(self.view._pool.handles), 1)

    def test_fork_and_spawn_workers_open_independent_bounded_handles(self):
        self.view["agentview_rgb"][0]  # Deliberately fork with a parent handle already open.
        expected = self.view["agentview_rgb"][[0, -1, 0]]
        parent_pid = self.view._pool.pid
        for method in ("fork", "spawn"):
            if method not in mp.get_all_start_methods():
                continue
            with self.subTest(method=method):
                context = mp.get_context(method)
                receive, send = context.Pipe(duplex=False)
                process = context.Process(target=worker_read, args=(send, self.view))
                process.start()
                send.close()
                try:
                    self.assertTrue(receive.poll(20), "HDF5 worker timed out")
                    pid, pool_pid, count, before, actual = receive.recv()
                    self.assertNotEqual(pid, parent_pid)
                    self.assertEqual(pid, pool_pid)
                    self.assertEqual(count, 1)
                    if method == "spawn":
                        self.assertEqual(before[1], 0)
                    np.testing.assert_array_equal(actual, expected)
                finally:
                    receive.close()
                    process.join(10)
                    if process.is_alive():
                        process.terminate()
                        process.join()
                self.assertEqual(process.exitcode, 0)
        np.testing.assert_array_equal(self.view["agentview_rgb"][[0, -1, 0]], expected)
        self.assertEqual(self.view._pool.pid, parent_pid)

    def test_converter_manifest_schema_and_explicit_path_override(self):
        task_refs = self.refs[:2]
        record = {"status": "success", "verified": True, "canonical_published": True,
                  "task_uid": "suite/a", "language": task_refs[0].language,
                  "canonical_path": "moved-away.hdf5",
                  "episodes": [{"demo_key": r.demo_key, "episode_uid": r.episode_uid,
                                "role": r.role, "length": r.length} for r in task_refs]}
        path = self.base / "manifest.json"
        path.write_text(json.dumps(record))
        refs = episode_refs_from_manifests([path], path_overrides={"suite/a": task_refs[0].path})
        self.assertEqual(refs, tuple(task_refs))
        view = Hdf5ReplayView.from_manifests([record], roles=("val",),
                                            path_overrides={"suite/a": task_refs[0].path})
        self.addCleanup(view.close)
        self.assertEqual(view.episodes, (task_refs[1],))
        record["status"] = "partial"
        with self.assertRaises(ValueError):
            episode_refs_from_manifests([record])
        record["status"] = "success"
        record["verified"] = False
        with self.assertRaises(ValueError):
            episode_refs_from_manifests([record])

    def test_readonly_and_invalid_metadata_fail_explicitly(self):
        with self.assertRaises(TypeError):
            self.view.drop_episode()
        with self.assertRaises(ValueError):
            self.view["action"][0, 0] = 12
        for refs, kwargs in (([self.refs[0], self.refs[0]], {}),
                             ([replace(self.refs[0], length=7)], {}),
                             (self.refs, {"task_uids": ["missing"]}),
                             (self.refs, {"max_open_files": 0})):
            with self.assertRaises(ValueError):
                Hdf5ReplayView(refs, roles=("train",), **kwargs)
        with self.assertRaises(ValueError):
            Hdf5ReplayView(self.refs, roles="train")


if __name__ == "__main__":
    unittest.main()
