"""Native evaluation protocol parity without external data or task claims."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import torch
from omegaconf import OmegaConf
from behavior_prompting.train_network.model.common.base_policy import BasePolicy

from tsbpp.libero_epoch_evaluation import (LiberoEpochEvaluation, ordered_task_paths,
    task_trial_counts, task_scores, policy_state_sha256, native_episode_order)


class LiberoEpochEvaluationTests(unittest.TestCase):
    def test_native_episode_order_uses_numeric_demos_not_manifest_order(self):
        refs = [SimpleNamespace(path='/task/a.hdf5', demo_key='demo_' + str(index))
            for index in (8, 26, 3, 10, 0, 2, 1)]
        self.assertEqual([ref.demo_key for ref in native_episode_order(refs)],
            ['demo_0', 'demo_1', 'demo_2', 'demo_3', 'demo_8', 'demo_10', 'demo_26'])

    def test_native_state_hash_includes_split_metadata_and_tensor_values(self):
        policy = BasePolicy()
        policy.register_buffer('value', torch.tensor([1., 2.], dtype=torch.bfloat16))
        policy.register_training_split_info({'train/a': True, 'val/b': False})
        original = policy_state_sha256(policy)
        policy.register_training_split_info({'val/b': False, 'train/a': True})
        self.assertEqual(original, policy_state_sha256(policy))
        policy.register_training_split_info({'val/b': True, 'train/a': True})
        self.assertNotEqual(original, policy_state_sha256(policy))
        policy.register_training_split_info({'train/a': True, 'val/b': False})
        policy.value[0] = 3
        self.assertNotEqual(original, policy_state_sha256(policy))
        policy.value = torch.tensor([1., 2.], dtype=torch.float32)
        self.assertNotEqual(original, policy_state_sha256(policy))
        policy.value = torch.tensor([[1., 2.]], dtype=torch.bfloat16)
        self.assertNotEqual(original, policy_state_sha256(policy))

    def test_state_hash_rejects_unsupported_or_nonfinite_metadata(self):
        policy = BasePolicy()
        policy.register_training_split_info({'bad': object()})
        with self.assertRaises(TypeError):
            policy_state_sha256(policy)
        policy.register_training_split_info({'bad': float('nan')})
        with self.assertRaises(ValueError):
            policy_state_sha256(policy)

    def test_native_order_limits_and_file_filters(self):
        refs = [SimpleNamespace(path=path) for path in (
            '/root/b/B_demo.hdf5', '/root/a/Z_demo.hdf5', '/root/a/A_demo.hdf5', '/root/b/C_demo.hdf5')]
        self.assertEqual(ordered_task_paths(refs, ['b', 'a'], [], 3),
            ['/root/a/A_demo.hdf5', '/root/b/B_demo.hdf5', '/root/a/Z_demo.hdf5'])
        self.assertEqual(ordered_task_paths(refs, ['b', 'a'], ['Z', 'B_demo']),
            ['/root/a/Z_demo.hdf5', '/root/b/B_demo.hdf5'])
        with self.assertRaisesRegex(ValueError, 'file filters'):
            ordered_task_paths(refs, ['a'], ['missing'])

    def test_native_final_and_intermediate_trial_counts(self):
        settings = OmegaConf.create(dict(n_train=10, n_test=50, n_train_vis=10,
            n_test_vis=10, n_envs=10, unseen_max_n=50))
        self.assertEqual(task_trial_counts(settings, seen=True), (10, 50, 10, 10, 10))
        self.assertEqual(task_trial_counts(settings, seen=False), (0, 50, 0, 20, 10))
        settings.n_train = settings.n_test = settings.n_train_vis = settings.n_test_vis = 5
        self.assertEqual(task_trial_counts(settings, seen=False), (0, 10, 0, 10, 10))

    def test_error_and_blocked_trials_remain_in_success_denominator(self):
        report = dict(planned_trials=4, trials=[dict(native_max_reward=value) for value in (1., 0., None, 1.)])
        scores = task_scores(report, 1, prefix='suite/task_')
        self.assertEqual(scores['mean_score/train/suite/task_'], 1.)
        self.assertAlmostEqual(scores['mean_score/test/suite/task_'], 1/3)
        report['trials'].pop()
        with self.assertRaisesRegex(ValueError, 'denominator'):
            task_scores(report, 1, prefix='suite/task_')

    def test_each_rank_gets_native_prefix_subset_and_unseen_metric_uses_task_mean(self):
        evaluator = object.__new__(LiberoEpochEvaluation)
        evaluator.accelerator = None
        evaluator.cfg = OmegaConf.create({'task': {'env_runner': {}}})
        evaluator.paths = {'seen': ['s0', 's1', 's2'], 'unseen': ['u0', 'u1', 'u2']}
        calls = []
        def task(policy, path, **kwargs):
            calls.append((policy, path, kwargs['epoch']))
            return {f'mean_score/test/suite/{path}_': {'s0': 1., 's1': 0., 'u0': .2, 'u1': .8}[path]}
        with tempfile.TemporaryDirectory() as directory:
            evaluator.output = Path(directory)
            policy = SimpleNamespace(training=False)
            with patch.object(evaluator, '_task', side_effect=task), \
                    patch.object(evaluator, '_calibrate'), \
                    patch('tsbpp.libero_epoch_evaluation.get_benchmark_dict', return_value={}):
                result = evaluator.run(policy, epoch=2, enable_expensive_vis=False,
                    max_tasks=2, init_runner_kwargs=None)
            self.assertEqual([row[1] for row in calls], ['s0', 's1', 'u0', 'u1'])
            self.assertTrue(all(row[0] is policy and row[2] == 2 for row in calls))
            self.assertEqual(result['unseen_test_mean_score'], .5)
            self.assertTrue((evaluator.output / 'evaluation/epoch_000002/metrics_rank0.json').is_file())


if __name__ == '__main__':
    unittest.main()
