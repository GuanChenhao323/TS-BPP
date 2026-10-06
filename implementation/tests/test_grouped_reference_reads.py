"""Grouped reference reads preserve physical inputs, row masks and RNG."""
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import unittest

import torch

import test_canonical_joint_batch as fixtures
from tsbpp.canonical_joint_batch import QueryStart
from tsbpp.causal_history import read_native_history, read_native_histories
from tsbpp.joint_task_batching import (
    JointBatchedByTaskDataset, JointMaterializationDataset, MaterializedJointLoader,
    take_single_joint_batch,
)


class GroupedReferenceReadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.CanonicalJointBatchTests.setUpClass()

    @classmethod
    def tearDownClass(cls):
        fixtures.CanonicalJointBatchTests.tearDownClass()

    def setUp(self):
        self.fixture = fixtures.CanonicalJointBatchTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)

    def assert_tree_equal(self, left, right, path=()):
        self.assertEqual(type(left), type(right))
        if isinstance(left, torch.Tensor):
            self.assertEqual(left.dtype, right.dtype)
            torch.testing.assert_close(left, right, rtol=0, atol=0,
                                       equal_nan=bool(path and path[-1] == "action_times"))
        elif isinstance(left, dict):
            self.assertEqual(left.keys(), right.keys())
            if "action_times" in left and "action_valid" in left:
                for item in (left, right):
                    self.assertTrue(torch.equal(torch.isnan(item["action_times"]),
                                                ~item["action_valid"]))
            for key in left:
                self.assert_tree_equal(left[key], right[key], (*path, key))
        elif isinstance(left, (tuple, list)):
            self.assertEqual(len(left), len(right))
            for a, b in zip(left, right):
                self.assert_tree_equal(a, b, path)
        else:
            self.assertEqual(left, right)

    def compare_read_routes(self, mode):
        adapter = self.fixture.adapter(unroll_steps=1, visual_history=mode)
        queries = [
            QueryStart("train/a::demo_2", 5),
            QueryStart("train/a::demo_1", 0),
            QueryStart("train/a::demo_2", 1),
            QueryStart("train/a::demo_1", 4),
        ]
        loaded = {q.episode_uid: adapter._clock(q.episode_uid) for q in queries}
        calls = []

        def grouped(refs, plans, **kwargs):
            calls.append((tuple(ref.episode_uid for ref in refs), len(plans)))
            return read_native_histories(refs, plans, **kwargs)

        def serial(refs, plans, **kwargs):
            return [read_native_history(ref, plan, **kwargs)
                    for ref, plan in zip(refs, plans)]

        state = torch.get_rng_state().clone()
        with patch("tsbpp.canonical_joint_batch.read_native_histories", grouped):
            actual = adapter._comparison_reference(queries, loaded)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertEqual(calls, [(tuple(q.episode_uid for q in queries), 4)])
        with patch("tsbpp.canonical_joint_batch.read_native_histories", serial):
            expected = adapter._comparison_reference(queries, loaded)
        self.assert_tree_equal(actual, expected)
        self.assertEqual(actual["valid"].tolist(), [True, False, True, True])
        self.assertIsNone(actual["identities"][1])
        self.assertFalse(bool(actual["history"]["history_pair_valid"][1].any()))
        self.assertFalse(bool(actual["history"]["history_action_valid"][1].any()))

    def test_dense_mixed_missing_reference_and_shuffled_sources(self):
        self.compare_read_routes("dense")

    def test_sparse_mixed_missing_reference_and_shuffled_sources(self):
        self.compare_read_routes("sparse_reference_current")

    def test_source_plan_materialization_is_rng_free_and_thread_order_independent(self):
        data = JointBatchedByTaskDataset(self.fixture.adapter(unroll_steps=1,
            visual_history="sparse_reference_current"), dict(batch_size=3, drop_last=False),
            balanced=False)
        torch.manual_seed(193)
        plans = [data.plan_batch(index) for index in range(2)]
        rng = torch.get_rng_state().clone()
        serial = [data.materialize_plan(plan) for plan in plans]
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [executor.submit(data.materialize_plan, plan) for plan in plans]
            concurrent = [future.result() for future in futures]
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        for first, second in zip(serial, concurrent):
            self.assert_tree_equal(first, second)
        corrupted = replace(plans[0], queries=plans[1].queries)
        with self.assertRaisesRegex(ValueError, 'query identities disagree'):
            data.materialize_plan(corrupted)

    def test_prepared_loader_preserves_sources_rng_and_last_batch_state(self):
        from accelerate import Accelerator
        from torch.utils.data import DataLoader
        accelerator = Accelerator(cpu=True)
        data = JointBatchedByTaskDataset(self.fixture.adapter(unroll_steps=1,
            visual_history="sparse_reference_current"), dict(batch_size=3, drop_last=False),
            balanced=False)
        options = dict(batch_size=1, sampler=range(4), num_workers=0,
                       collate_fn=take_single_joint_batch)
        original = accelerator.prepare(DataLoader(data, **options))
        view = JointMaterializationDataset(data)
        grouped = MaterializedJointLoader(accelerator.prepare(DataLoader(view, **options)),
                                           view, accelerator.device)

        def collect(loader):
            torch.manual_seed(277)
            batches, states, final_flags = [], [], []
            for batch in loader:
                batches.append(batch)
                states.append(torch.get_rng_state().clone())
                final_flags.append(accelerator.gradient_state.end_of_dataloader)
            return batches, states, final_flags

        expected = collect(original)
        actual = collect(grouped)
        self.assert_tree_equal(expected, actual)
        self.assertEqual(actual[2], [False, False, False, True])
        self.assertIsNone(view.executor)


if __name__ == "__main__":
    unittest.main()
