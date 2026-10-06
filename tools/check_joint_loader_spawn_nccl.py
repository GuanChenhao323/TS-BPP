"""Compare spawned sources/RNG/pinning/refreshed epochs on six NCCL ranks."""
import argparse
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import torch
from accelerate import Accelerator
import accelerate.utils
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'implementation/tests'))
import test_canonical_joint_batch as fixtures
from test_grouped_reference_reads import GroupedReferenceReadTests
from tsbpp.joint_task_batching import (
    JointBatchedByTaskDataset,
    JointMaterializationDataset,
    MaterializedJointLoader, take_single_joint_batch,
)


def tensor_leaves(value):
    if isinstance(value, torch.Tensor):
        return [value]
    if isinstance(value, dict):
        return [leaf for child in value.values() for leaf in tensor_leaves(child)]
    if isinstance(value, (tuple, list)):
        return [leaf for child in value for leaf in tensor_leaves(child)]
    return []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    accelerator = Accelerator()
    assert accelerator.num_processes == 6
    assert torch.distributed.get_backend() == 'nccl'
    assert accelerator.device.index == int(os.environ['LOCAL_RANK'])
    fixtures.CanonicalJointBatchTests.setUpClass()
    fixture = fixtures.CanonicalJointBatchTests()
    fixture.setUp()
    compare = GroupedReferenceReadTests()
    options = dict(batch_size=1, sampler=range(13), num_workers=0,
                   pin_memory=True, collate_fn=take_single_joint_batch)

    pinned = []
    send = accelerate.utils.send_to_device

    def inspect(value, device, **kwargs):
        leaves = tensor_leaves(value)
        assert leaves and all(t.device.type == 'cpu' and t.is_pinned() for t in leaves)
        pinned.append(len(leaves))
        return send(value, device, **kwargs)

    def collect(loader, seed):
        torch.manual_seed(seed)
        records = []
        for batch in loader:
            assert batch['steps'][0]['action'].device == accelerator.device
            draws = (torch.rand(3), torch.rand(3, device=accelerator.device))
            records.append((batch, torch.get_rng_state().clone(),
                            torch.cuda.get_rng_state().clone(), draws,
                            accelerator.gradient_state.end_of_dataloader))
        return records

    epochs = []
    for epoch in range(2):
        seed = 277 + epoch + accelerator.process_index
        previous_indices = fixture.dataset.sampler.indices
        fixture.dataset.shuffle_data_ordering(seed)
        assert fixture.dataset.sampler.indices is not previous_indices
        data = JointBatchedByTaskDataset(fixture.adapter(unroll_steps=1,
            visual_history='sparse_reference_current'), dict(batch_size=3, drop_last=False),
            balanced=False)
        serial = accelerator.prepare(DataLoader(data, **options))
        view = JointMaterializationDataset(data)
        spawned = MaterializedJointLoader(accelerator.prepare(DataLoader(view, **options)),
                                          view, accelerator.device, pin_memory=True)
        expected = collect(serial, seed)
        with patch('accelerate.utils.send_to_device', inspect):
            actual = collect(spawned, seed)
        compare.assert_tree_equal(expected, actual)
        assert len(actual) == 3 and [row[-1] for row in actual] == [False, False, True]
        assert view.executor is None
        epochs.append(dict(epoch=epoch, batches=len(actual), final_flags=[row[-1] for row in actual]))
    partial_view = JointMaterializationDataset(data)
    partial_loader = MaterializedJointLoader(
        accelerator.prepare(DataLoader(partial_view, **options)),
        partial_view, accelerator.device, pin_memory=True)
    iterator = iter(partial_loader)
    next(iterator)
    worker_processes = tuple(partial_view.executor._processes.values())
    assert 1 <= len(worker_processes) <= 2
    assert partial_view.executor._max_workers == 2
    iterator.close()
    assert partial_view.executor is None
    assert all(not worker.is_alive() and worker.exitcode == 0 for worker in worker_processes)
    fixture.doCleanups()
    fixtures.CanonicalJointBatchTests.tearDownClass()
    args.out.mkdir(parents=True, exist_ok=True)
    result = dict(status='six_rank_spawn_refreshed_epoch_source_rng_pin_contract_passed',
                  rank=accelerator.process_index, epochs=epochs,
                  outer_source_batches=13, padded_global_batches=18,
                  pinned_tensor_leaf_counts=pinned, executor_closed=True,
                  partial_iterator_explicitly_closed=True,
                  partial_worker_exitcodes=[worker.exitcode for worker in worker_processes],
                  native_sampler_snapshot_refreshed=True)
    (args.out / f'rank{accelerator.process_index}.json').write_text(json.dumps(result, indent=2))
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        print(json.dumps(dict(status='all_six_ranks_passed', out=str(args.out))), flush=True)
    accelerator.end_training()


if __name__ == '__main__':
    main()
