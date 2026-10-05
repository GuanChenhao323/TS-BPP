"""Actual two-rank odd validation shards: no padding or repeated query starts."""
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import yaml

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.data import DataLoader, TensorDataset


def _validation_rank(rank, root):
    from tsbpp.joint_workspace import JointTrainPolicyWorkspace

    dist.init_process_group('gloo', init_method='file://' + str(Path(root) / 'rendezvous'),
                            world_size=2, rank=rank)
    accelerator = SimpleNamespace(num_processes=2, process_index=rank,
                                  device=torch.device('cpu'), rng_types=[], prepare=lambda loader: loader)
    loader = DataLoader(TensorDataset(torch.arange(5)), batch_size=1, shuffle=False)
    _, validation = JointTrainPolicyWorkspace.prepare_epoch_dataloaders(None, accelerator, loader, loader)
    seen = [int(batch[0].item()) for batch in validation]
    support = torch.tensor([sum((index + 1) ** 2 for index in seen),
                            sum(index + 1 for index in seen)], dtype=torch.float64)
    dist.all_reduce(support)
    def reduce_sum(value, reduction):
        if reduction != 'sum':
            raise ValueError('This regression requires sum reduction')
        dist.all_reduce(value)
        return value

    accelerator.reduce = reduce_sum
    workspace = SimpleNamespace(_validation_objectives=[dict(losses={'action': float(index + 1)},
        denominators={'action': float(index + 1)}, weights={'action': 1.}) for index in seen],
        cfg=SimpleNamespace(training=SimpleNamespace(use_ema=True)))
    metric = JointTrainPolicyWorkspace.aggregate_validation_losses(workspace, accelerator, [])
    Path(root, f'rank{rank}.json').write_text(json.dumps(dict(seen=seen, support=support.tolist(),
        metric=metric, summary=workspace._validation_summary)),
                                          encoding='ascii')
    dist.destroy_process_group()


class JointValidationShardTests(unittest.TestCase):
    def test_two_rank_odd_batch_count_preserves_exact_once_and_weighted_support(self):
        self.assertTrue(os.environ.get('LIBERO_CONFIG_PATH'), 'Provide the existing native LIBERO config')
        with tempfile.TemporaryDirectory(prefix='tsbpp-validation-shards-') as root:
            config_root = Path(root, 'config')
            config_root.mkdir()
            libero_root = Path(__file__).resolve().parents[3] / 'BPP/deps/LIBERO/libero/libero'
            paths = dict(benchmark_root=str(libero_root), bddl_files=str(libero_root / 'bddl_files'),
                         init_states=str(libero_root / 'init_files'), assets=str(libero_root / 'assets'), datasets=root)
            (config_root / 'config.yaml').write_text(yaml.safe_dump(paths), encoding='ascii')
            from unittest.mock import patch
            with patch.dict(os.environ, {'LIBERO_CONFIG_PATH': str(config_root)}):
                mp.spawn(_validation_rank, args=(root,), nprocs=2, join=True)
            results = [json.loads(Path(root, f'rank{rank}.json').read_text()) for rank in range(2)]
            self.assertEqual([len(item['seen']) for item in results], [3, 2])
            self.assertEqual(sorted(index for item in results for index in item['seen']), list(range(5)))
            self.assertEqual([item['support'] for item in results], [[55., 15.], [55., 15.]])
            for item in results:
                self.assertAlmostEqual(item['metric'], 55. / 15.)
                self.assertEqual(item['summary']['supervision_denominators']['action'], 15.)
                self.assertEqual(item['summary']['weights'], 'raw')
                self.assertEqual(item['summary']['checkpoint_weights'], 'complete_model_ema')


if __name__ == '__main__':
    unittest.main()
