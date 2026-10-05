"""Numerical execution checks, without datasets, pretrained weights or rollouts."""
from contextlib import nullcontext
from dataclasses import replace
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import torch.distributed as distributed
import torch.multiprocessing as multiprocessing

from test_structured_training import make_joint, batch_for
from tsbpp.structured_training import DiffusionRandomness
from tsbpp.logical_batch_gradients import backward_joint_logical_batch


def _fixed_prediction(policy):
    original = policy.diffusion_prediction

    def call(condition, actions, **kwargs):
        randomness = DiffusionRandomness(torch.zeros_like(actions), torch.zeros_like(actions),
            torch.zeros(len(actions), dtype=torch.long, device=actions.device))
        return original(condition, actions, randomness=randomness)
    return call


def _batch(meta, policy, seed, rank=None):
    torch.manual_seed(seed)
    batch = batch_for(meta, policy, supervised=True, padding=True)
    batch['steps'] = [replace(step, supervision=replace(step.supervision,
        locator_weights=step.supervision.locator_weights * torch.tensor([.25, 2.]),
        effect_weights=step.supervision.effect_weights * torch.tensor([[1.], [0.]])))
        for step in batch['steps']]
    if rank == 1:
        batch['steps'] = [replace(step, action_valid=torch.zeros_like(step.action_valid))
                          for step in batch['steps']]
    return batch


def _distributed_worker(rank, rendezvous, directory):
    torch.set_num_threads(1)
    distributed.init_process_group('gloo', rank=rank, world_size=2,
                                   init_method=Path(rendezvous).as_uri())
    try:
        torch.manual_seed(49)
        meta, policy = make_joint()
        reference = copy.deepcopy(policy)
        model = torch.nn.parallel.DistributedDataParallel(policy, static_graph=False,
                                                         find_unused_parameters=True)
        actual_optimizer = torch.optim.SGD(policy.parameters(), lr=.01)
        reference_optimizer = torch.optim.SGD(reference.parameters(), lr=.01)
        receipts = []
        for iteration in range(2):
            actual_optimizer.zero_grad(set_to_none=True)
            reference_optimizer.zero_grad(set_to_none=True)
            whole = _batch(meta, reference, 118 + rank + iteration, rank)
            split = _batch(meta, policy, 118 + rank + iteration, rank)
            with patch.object(reference, 'diffusion_prediction', side_effect=_fixed_prediction(reference)):
                reference(whole).backward()
            local = {name: None if parameter.grad is None else parameter.grad.detach().clone()
                     for name, parameter in reference.named_parameters()}
            gathered = [None, None]
            distributed.all_gather_object(gathered, local)
            expected = {}
            for name in local:
                used = [item[name] for item in gathered if item[name] is not None]
                expected[name] = None if not used else sum(used) / 2
            with patch.object(policy, 'diffusion_prediction', side_effect=_fixed_prediction(policy)):
                result = backward_joint_logical_batch(model, policy, split,
                    microbatch_size=1, autocast=nullcontext)
            maximum = 0.
            checked = 0
            for name, parameter in policy.named_parameters():
                target = expected[name]
                if (parameter.grad is None) != (target is None):
                    raise AssertionError('Gradient presence mismatch: ' + name)
                if target is not None:
                    torch.testing.assert_close(parameter.grad, target, rtol=3e-4, atol=3e-5, msg=name)
                    maximum = max(maximum, float((parameter.grad - target).abs().max()))
                    checked += 1
            for name, parameter in reference.named_parameters():
                parameter.grad = expected[name]
            actual_optimizer.step()
            reference_optimizer.step()
            for (name, parameter), (_, target) in zip(policy.named_parameters(), reference.named_parameters()):
                torch.testing.assert_close(parameter, target, rtol=3e-4, atol=3e-5, msg=name)
            receipts.append(dict(iteration=iteration, checked_parameters=checked,
                                 maximum_gradient_absolute_error=maximum,
                                 prompt_backward_calls=result['prompt_backward_calls']))
        Path(directory, 'rank' + str(rank) + '.json').write_text(json.dumps(receipts), encoding='ascii')
    finally:
        distributed.destroy_process_group()


class JointGradientExecutionTests(unittest.TestCase):
    def test_two_rank_mean_matches_independent_serial_gradients_for_two_updates(self):
        with tempfile.TemporaryDirectory() as directory:
            multiprocessing.spawn(_distributed_worker,
                args=(str(Path(directory, 'rendezvous')), directory), nprocs=2, join=True)
            for rank in range(2):
                receipt = json.loads(Path(directory, 'rank' + str(rank) + '.json').read_text())
                self.assertEqual(len(receipt), 2)
                self.assertTrue(all(item['checked_parameters'] > 0 for item in receipt))
                print('DDP_GRADIENT_EQUIVALENCE ' + json.dumps(dict(rank=rank, updates=receipt)))

    def test_bfloat16_whole_and_frontier_report_all_parameter_errors(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)
        try:
            torch.manual_seed(49)
            meta, policy = make_joint()
            reference = copy.deepcopy(policy)
            precision = lambda: torch.autocast('cpu', dtype=torch.bfloat16)
            with precision():
                whole = _batch(meta, reference, 118)
                split = _batch(meta, policy, 118)
            with patch.object(reference, 'diffusion_prediction', side_effect=_fixed_prediction(reference)):
                with precision():
                    loss = reference(whole)
                loss.backward()
            with patch.object(policy, 'diffusion_prediction', side_effect=_fixed_prediction(policy)):
                result = backward_joint_logical_batch(policy, policy, split,
                    microbatch_size=1, autocast=precision)
            rows = []
            for (name, actual), (other, expected) in zip(policy.named_parameters(), reference.named_parameters()):
                self.assertEqual(name, other)
                self.assertEqual(actual.grad is None, expected.grad is None, name)
                if actual.grad is not None:
                    error = actual.grad.float() - expected.grad.float()
                    rows.append(dict(parameter=name, maximum_absolute_error=float(error.abs().max()),
                        normalized_l2_error=float(error.norm() / expected.grad.float().norm().clamp_min(1e-12)),
                        reference_norm=float(expected.grad.float().norm())))
                    self.assertTrue(torch.isfinite(error).all(), name)
            print('BF16_GRADIENT_COMPARISON ' + json.dumps(dict(loss_whole=float(loss.detach()),
                loss_split=result['loss'], parameters=rows)))
            self.assertGreater(len(rows), 0)
        finally:
            torch.set_num_threads(previous_threads)


if __name__ == '__main__':
    unittest.main()
