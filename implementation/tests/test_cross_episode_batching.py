"""Tiny canonical HDF5 integration; no model, training, or simulation launch."""

import importlib
import pickle
import unittest
from unittest.mock import patch

import h5py
import numpy as np
from omegaconf import OmegaConf
import torch

import test_canonical_libero_hooks as fixtures
from behavior_prompting.train_network.dataset.batched_dataset import BatchedByTaskDataset
from behavior_prompting.train_network.utils.prompt_util import collate_prompts


class CrossEpisodeBatchingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.CanonicalHookTests.setUpClass()
        # unittest runs class cleanups even when a later import in setUpClass
        # fails, whereas it would skip tearDownClass in that case.
        cls.addClassCleanup(fixtures.CanonicalHookTests.tearDownClass)
        cls.canonical = fixtures.CanonicalHookTests.module
        cls.batching = importlib.import_module("tsbpp.cross_episode_batching")
        cls.workspace = importlib.import_module("tsbpp.cross_episode_workspace")
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        cls.addClassCleanup(torch.set_num_threads, cls.previous_threads)

    def setUp(self):
        fixtures.CanonicalHookTests.setUp(self)
        self.shape.use_prompting = True
        self.loader_config = dict(batch_size=4, num_workers=2, pin_memory=True,
                                  persistent_workers=True, prefetch_factor=2, drop_last=False,
                                  collate_fn=collate_prompts)

    assert_nested_equal = fixtures.CanonicalHookTests.assert_nested_equal
    add_demo = fixtures.CanonicalHookTests.add_demo

    def dataset(self, **changes):
        dataset = self.batching.BatchPairedCanonicalDataset(**(self.args | changes))
        self.addCleanup(dataset.replay_buffer.close)
        return dataset

    def views(self, **changes):
        query = self.dataset(**changes)
        prompt = self.dataset(**(changes | dict(only_prompt=True, replay_buffer=query.replay_buffer,
                                                training_split_info=query.get_training_split_info())))
        with self.batching.shared_prompt_batch_scope():
            query.set_ignore_prompt(True)
        return query, prompt

    def batched(self, query, prompt, *, balanced=True, **loader_changes):
        return self.batching.CrossEpisodeBatchedByTaskDataset(
            query, self.loader_config | loader_changes, self.shape, balanced, prompt)

    def assert_batch_contract(self, batch, query):
        replay = query.replay_buffer
        q_episodes = batch["metadata"]["episode_idx"].numpy()
        prompt = batch["obs"]["prompt"]
        p_episode = prompt["metadata"]["episode_indices"].item()
        self.assertEqual(prompt["action"].shape[0], 1)
        for tensor in prompt["obs"].values():
            self.assertEqual(tensor.shape[0], 1)
        self.assertTrue((replay.meta["episode_uids"][q_episodes] != replay.meta["episode_uids"][p_episode]).all())
        self.assertTrue((replay.meta["task_uids"][q_episodes] == replay.meta["task_uids"][p_episode]).all())
        self.assertTrue((replay.meta["episode_roles"][q_episodes] == query.role).all())
        self.assertEqual(replay.meta["episode_roles"][p_episode], query.role)
        self.assertEqual(batch["metadata"]["task_name"], replay.task_names[p_episode])
        return q_episodes, p_episode

    def test_shared_prompt_dimension_one_and_every_query_has_different_uid(self):
        query, prompt = self.views(task_uids=["suite/a", "suite/other"])
        batches = self.batched(query, prompt)
        torch.manual_seed(11)
        for index in range(len(batches)):
            batch = batches[index]
            self.assertEqual(batch["action"].shape, (4, 3, 10))
            self.assert_batch_contract(batch, query)
        self.assertEqual(batches.dataloader_config["num_workers"], 0)
        self.assertFalse(batches.dataloader_config["persistent_workers"])
        self.assertNotIn("prefetch_factor", batches.dataloader_config)
        self.assertFalse((self.base / "cache").exists())

    def test_seed_reproducibility_and_pickle_preserves_plan_references(self):
        self.add_demo(self.records[0], 2, "train")
        query, prompt = self.views(expected_train_demos=3)
        first = self.batched(query, prompt)
        second = self.batched(query, prompt)
        torch.manual_seed(31)
        expected = first[0]
        torch.manual_seed(31)
        self.assert_nested_equal(second[0], expected)
        restored = pickle.loads(pickle.dumps(first))
        self.addCleanup(restored.dataset.replay_buffer.close)
        torch.manual_seed(31)
        self.assert_nested_equal(restored[0], expected)
        self.assertTrue(query.requires_epoch_shuffle())
        query.shuffle_data_ordering(seed=4)
        with self.assertRaisesRegex(ValueError, "recreate the batched dataset"):
            first[0]
        refreshed = self.batched(query, prompt)
        self.assert_batch_contract(refreshed[0], query)

    def test_prompt_is_selected_before_any_query_load(self):
        query, prompt = self.views()
        batches = self.batched(query, prompt)
        events = []
        original = self.batching.BatchPairedCanonicalDataset.__getitem__

        def record(dataset, index):
            events.append("prompt" if dataset.only_prompt else "query")
            return original(dataset, index)

        with patch.object(self.batching.BatchPairedCanonicalDataset, "__getitem__", record):
            self.assert_batch_contract(batches[0], query)
        self.assertEqual(events, ["prompt", "query", "query", "query", "query"])

    def test_query_and_prompt_masks_and_ec_rules_are_preserved(self):
        for demo in (2, 3):
            self.add_demo(self.records[0], demo, "train")
        query, prompt = self.views(expected_train_demos=4)
        query.sampler.mask[1] = False
        query.replay_buffer.meta["is_task_error_correction"] = np.array([False, False, True, False])
        query.shuffle_data_ordering(seed=1)
        prompt.sampler.mask[3] = False
        prompt.shuffle_data_ordering(seed=1)
        batches = self.batched(query, prompt)
        seen_queries = set()
        torch.manual_seed(7)
        for _ in range(6):
            q_episodes, p_episode = self.assert_batch_contract(batches[0], query)
            self.assertEqual(p_episode, 0)  # Both masks + non-EC intersection.
            self.assertNotIn(1, q_episodes)
            seen_queries.update(q_episodes.tolist())
        self.assertIn(2, seen_queries)  # Recovery queries are allowed, recovery prompts are not.
        query.sampler.mask[1] = True
        with self.assertRaisesRegex(ValueError, "recreate the batched dataset"):
            batches[0]

    def test_action_mse_and_validation_keep_strict_individual_pairs(self):
        self.add_demo(self.records[0], 8, "val")
        query, prompt = self.views(expected_val_demos=2)
        self.assertTrue(query.strict_distinct_episode)
        with self.assertRaisesRegex(ValueError, "not directly"):
            query[0]
        query.set_ignore_prompt(False)
        sample = query[0]
        self.assertNotEqual(sample["metadata"]["episode_idx"],
                            sample["obs"]["prompt"]["metadata"]["episode_indices"].item())
        with self.assertRaisesRegex(ValueError, "shared_prompt_batch_scope"):
            query.set_ignore_prompt(True)
        with self.batching.shared_prompt_batch_scope():
            query.set_ignore_prompt(True)
        self.assert_batch_contract(self.batched(query, prompt)[0], query)
        validation = query.get_validation_dataset()
        self.addCleanup(validation.replay_buffer.close)
        self.assertIs(type(validation), self.canonical.CanonicalLiberoDataset)
        self.assertTrue(validation.strict_distinct_episode)
        self.assertEqual(set(validation.replay_buffer.meta["episode_roles"]), {"val"})
        for seed in (3, 4):
            validation.shuffle_data_ordering(seed)
            for index in range(len(validation)):
                sample = validation[index]
                self.assertNotEqual(sample["metadata"]["episode_idx"],
                                    sample["obs"]["prompt"]["metadata"]["episode_indices"].item())
        with self.assertRaisesRegex(ValueError, "batch-aware adapter"):
            validation.set_ignore_prompt(True)

    def test_insufficient_queries_or_mismatched_views_fail_before_sampling(self):
        query, prompt = self.views()
        before = torch.get_rng_state().clone()
        with self.assertRaisesRegex(ValueError, "only 6 different-UID query samples; need 7"):
            self.batched(query, prompt, batch_size=7, drop_last=True)
        torch.testing.assert_close(before, torch.get_rng_state(), rtol=0, atol=0)
        partial = self.batched(query, prompt, batch_size=7, drop_last=False)[0]
        self.assertEqual(partial["action"].shape[0], 6)  # Preserve native incomplete-batch behavior.
        self.assert_batch_contract(partial, query)
        validation_prompt = self.dataset(role="val", only_prompt=True)
        with self.assertRaisesRegex(ValueError, "same canonical role-filtered replay buffer"):
            self.batched(query, validation_prompt)
        query.replay_buffer.meta["is_task_error_correction"] = np.ones(2, dtype=bool)
        with self.assertRaisesRegex(ValueError, "no complete non-EC prompt"):
            self.batched(query, prompt)

    def test_balanced_and_unbalanced_lengths_match_native_task_mapping(self):
        record = self.records[1]
        with h5py.File(record["canonical_path"], "a") as file:
            for episode in record["episodes"]:
                group = file["data/" + episode["demo_key"]]
                paths = ["actions"] + ["obs/" + key for key in group["obs"]]
                for path in paths:
                    value = group[path][:3]
                    del group[path]
                    group.create_dataset(path, data=value, compression="gzip")
                episode["length"] = 3
        query, prompt = self.views(task_uids=["suite/a", "suite/other"])
        for balanced in (False, True):
            actual = self.batched(query, prompt, balanced=balanced)
            native = BatchedByTaskDataset(query, self.loader_config, self.shape, balanced, prompt)
            self.assertEqual(len(actual), len(native))
            self.assertEqual(actual.dataset_index_to_task_name, native.dataset_index_to_task_name)
            for index in range(len(actual)):
                self.assert_batch_contract(actual[index], query)

    def test_native_r0_entry_and_random_outputs_are_unmodified(self):
        query = self.canonical.CanonicalLiberoDataset(**self.args)
        self.addCleanup(query.replay_buffer.close)
        prompt = self.canonical.CanonicalLiberoDataset(**(self.args | dict(only_prompt=True,
            replay_buffer=query.replay_buffer, training_split_info=query.get_training_split_info())))
        query.set_ignore_prompt(True)
        native = BatchedByTaskDataset(query, self.loader_config, self.shape, True, prompt)
        torch.manual_seed(13)
        before = native[0]
        with self.workspace.cross_episode_workspace_scope():
            self.assertIs(self.workspace.native_workspace.BatchedByTaskDataset,
                          self.batching.CrossEpisodeBatchedByTaskDataset)
        self.assertIs(self.workspace.native_workspace.BatchedByTaskDataset, BatchedByTaskDataset)
        torch.manual_seed(13)
        self.assert_nested_equal(native[0], before)

    def test_workspace_run_scope_restores_symbols_on_success_error_and_nested_attempt(self):
        cfg = OmegaConf.create(dict(training=dict(group_dataloader_by_task=dict(enabled=True)),
            task=dict(dataset={"_target_": "tsbpp.cross_episode_batching.BatchPairedCanonicalDataset"},
                      shape_meta=dict(use_prompting=True, prompt_sample_mode="pair"))))
        workspace = object.__new__(self.workspace.CrossEpisodeTrainPolicyWorkspace)
        workspace.cfg = cfg

        def native_run():
            self.assertIs(self.workspace.native_workspace.BatchedByTaskDataset,
                          self.batching.CrossEpisodeBatchedByTaskDataset)
            with self.assertRaisesRegex(RuntimeError, "Concurrent/nested"):
                with self.workspace.cross_episode_workspace_scope():
                    self.fail("Nested scope was accepted")
            return "native-run-return"

        parent = self.workspace.native_workspace.TrainPolicyWorkspace
        with patch.object(parent, "run", side_effect=native_run) as called:
            self.assertEqual(workspace.run(), "native-run-return")
            called.assert_called_once_with()
        self.assertIs(self.workspace.native_workspace.BatchedByTaskDataset, BatchedByTaskDataset)
        with patch.object(parent, "run", side_effect=RuntimeError("synthetic native failure")):
            with self.assertRaisesRegex(RuntimeError, "synthetic native failure"):
                workspace.run()
        self.assertIs(self.workspace.native_workspace.BatchedByTaskDataset, BatchedByTaskDataset)
        cfg.training.group_dataloader_by_task.enabled = False
        with patch.object(parent, "run") as called:
            with self.assertRaisesRegex(ValueError, "requires native task grouping"):
                workspace.run()
            called.assert_not_called()
        # Foreign injection is preserved, never silently overwritten.
        marker = object()
        with patch.object(self.workspace.native_workspace, "BatchedByTaskDataset", marker):
            with self.assertRaisesRegex(RuntimeError, "already replaced"):
                with self.workspace.cross_episode_workspace_scope():
                    self.fail("Foreign scope was overwritten")
            self.assertIs(self.workspace.native_workspace.BatchedByTaskDataset, marker)
        with self.workspace.cross_episode_workspace_scope():
            pass  # Lock was released after all error paths.


if __name__ == "__main__":
    unittest.main()
