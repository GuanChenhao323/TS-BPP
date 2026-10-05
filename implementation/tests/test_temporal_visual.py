"""Approved temporal protocol versus repeated-reference numerical checks."""
import copy
from contextlib import nullcontext
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
import torch.distributed as distributed
import torch.multiprocessing as multiprocessing
from torch import nn
from torchvision.transforms import RandomCrop, Resize, ColorJitter
from accelerate.utils import send_to_device

from test_structured_training import make_joint
from test_joint_workspace import TinyJointRawDataset
from test_joint_gradient_execution import _fixed_prediction
from tsbpp.temporal_visual import sample_parameters, apply_parameters, StepVisualBatch
from tsbpp.logical_batch_gradients import backward_joint_logical_batch


def physical_fixture():
    torch.manual_seed(118)
    batch = TinyJointRawDataset()[0]
    uids = ('source_A', 'source_A')
    batch['query_uids'] = uids
    banks = {key:torch.rand(20, 3, 16, 16) for key in ('agentview_rgb', 'eye_in_hand_rgb')}
    for step, raw in enumerate(batch['steps']):
        indices = torch.tensor([[step + 2, step + 3]]).expand(2, -1).clone()
        history_indices = torch.tensor([[step, step + 1], [step + 1, step + 2],
                                        [step + 2, step + 3]]).expand(2, -1, -1).clone()
        raw['meta']['source_uids'] = uids
        raw['meta']['current_obs_source_index'] = indices
        raw['history']['history_obs_source_index'] = history_indices
        for camera, bank in banks.items():
            raw['obs'][camera] = bank[indices]
            raw['history']['history_obs'][camera] = bank[history_indices]
    prompt = batch['prompt']
    count = len(prompt['chunk_valid'])
    batch['adapter_diagnostics'].update(prompt_raw_obs_indices=list(range(count)),
                                        prompt_terminal_raw_obs_index=count)
    history = copy.deepcopy(batch['steps'][0]['history'])
    history = {key:({name:value[:, :1] for name,value in item.items()} if isinstance(item, dict)
                    else item[:, :1]) for key,item in history.items()}
    batch['comparison_reference'] = dict(history=history, observation_index=torch.ones(2, dtype=torch.long),
        observation_time=torch.full((2,), .8, dtype=torch.float64), valid=torch.ones(2, dtype=torch.bool),
        source_uids=uids)
    return batch


def configure_augmentation(policy):
    encoder = policy.obs_encoder.current_encoder
    encoder.train()
    for camera in encoder.ordered_rgb_keys:
        encoder.key_train_transform_map[camera] = nn.Sequential(RandomCrop(15), Resize(16, antialias=True),
            ColorJitter(brightness=.3, contrast=.4, saturation=.5, hue=.08))


def _temporal_distributed_worker(rank, rendezvous, directory, precision_name):
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_device(rank)
    device = torch.device('cuda', rank)
    distributed.init_process_group('nccl', rank=rank, world_size=2,
                                   init_method=Path(rendezvous).as_uri())
    try:
        torch.manual_seed(49)
        _, policy = make_joint()
        configure_augmentation(policy)
        policy.to(device)
        reference = copy.deepcopy(policy)
        model = torch.nn.parallel.DistributedDataParallel(policy, device_ids=[rank],
            static_graph=False, find_unused_parameters=True)
        precision = (lambda:torch.autocast('cuda', dtype=torch.bfloat16)) if precision_name == 'bf16' else nullcontext
        actual_optimizer = torch.optim.SGD(policy.parameters(), lr=.01)
        reference_optimizer = torch.optim.SGD(reference.parameters(), lr=.01)
        records = []
        for iteration in range(2):
            actual_optimizer.zero_grad(set_to_none=True)
            reference_optimizer.zero_grad(set_to_none=True)
            batch = send_to_device(physical_fixture(), device)
            if rank == 1:
                for raw in batch['steps']:
                    raw['action_valid'].zero_()
            settings = dict(global_seed=0, optimizer_step=iteration, checkpoint_frames=3)
            torch.manual_seed(902)
            with precision():
                repeated, _ = StepVisualBatch(reference, batch, **settings, deduplicate=False).encode()
                encoding = reference.encode_training_prompt(repeated['prompt'])
                whole = reference.prepare_training_batch(repeated, encoding=encoding)
                with patch.object(reference, 'diffusion_prediction', side_effect=_fixed_prediction(reference)):
                    loss = reference(whole)
            loss.backward()
            local = {name:None if parameter.grad is None else parameter.grad.detach().cpu().clone()
                     for name,parameter in reference.named_parameters()}
            gathered = [None, None]
            distributed.all_gather_object(gathered, local)
            expected = {}
            for name in local:
                used = [item[name] for item in gathered if item[name] is not None]
                expected[name] = None if not used else (sum(used) / 2).to(device)
            torch.manual_seed(902)
            with patch.object(policy, 'diffusion_prediction', side_effect=_fixed_prediction(policy)):
                # Formal BF16 training uses the complete per-rank query batch.
                # FP32 additionally checks split-query execution without TF32.
                result = backward_joint_logical_batch(model, policy, batch,
                    microbatch_size=1 if precision_name == 'fp32' else len(batch['query_uids']),
                    autocast=precision, visual_protocol=dict(settings, deduplicate=True))
            maximum = numerator = denominator = 0.
            count = 0
            for name,parameter in policy.named_parameters():
                target = expected[name]
                if (parameter.grad is None) != (target is None):
                    raise AssertionError('Gradient presence mismatch: ' + name)
                if target is not None:
                    tolerance = dict(rtol=3e-4, atol=3e-5) if precision_name == 'fp32' else dict(rtol=.03, atol=.0005)
                    torch.testing.assert_close(parameter.grad, target, **tolerance, msg=name)
                    error = parameter.grad - target
                    maximum = max(maximum, float(error.abs().max()))
                    numerator += float(error.square().sum())
                    denominator += float(target.square().sum())
                    count += 1
            relative_error = (numerator / max(denominator, 1e-24))**.5
            if relative_error >= (3e-5 if precision_name == 'fp32' else .005):
                raise AssertionError('Distributed global gradient error exceeds precision tolerance')
            for name,parameter in reference.named_parameters():
                parameter.grad = expected[name]
            actual_optimizer.step()
            reference_optimizer.step()
            for (name,parameter),(_,target) in zip(policy.named_parameters(),reference.named_parameters()):
                torch.testing.assert_close(parameter, target, rtol=3e-4, atol=3e-5, msg=name)
            records.append(dict(iteration=iteration, checked_parameters=count,
                maximum_absolute_error=maximum, global_relative_l2=relative_error,
                execution_microbatch=result['query_rows'] if precision_name == 'bf16' else 1,
                tf32_enabled=False,
                prompt_backward_calls=result['prompt_backward_calls']))
        Path(directory, 'rank' + str(rank) + '.json').write_text(json.dumps(records), encoding='ascii')
    finally:
        distributed.destroy_process_group()


class TemporalVisualTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_explicit_groups_refresh_and_do_not_consume_global_rng(self):
        transform = nn.Sequential(RandomCrop(15), Resize(16), ColorJitter(.3, .4, .5, .08))
        arguments = dict(global_seed=0, optimizer_step=2, source_uid='source_A',
                         camera='agentview_rgb', view='query', shape=(3, 16, 16))
        before = torch.get_rng_state().clone()
        parameters = sample_parameters(transform, **arguments)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertEqual(parameters, sample_parameters(transform, **arguments))
        for change in (dict(source_uid='source_B'), dict(camera='eye_in_hand_rgb'),
                       dict(view='prompt'), dict(optimizer_step=3)):
            other = sample_parameters(transform, **{**arguments, **change})
            self.assertNotEqual(parameters.sha256, other.sha256)
            self.assertNotEqual(parameters.operations, other.operations)
        images = torch.rand(2, 3, 16, 16)
        duplicate = torch.stack((images[0], images[0]))
        result = apply_parameters(duplicate, parameters)
        self.assertTrue(torch.equal(result[0], result[1]))
        torch.testing.assert_close(result[0], apply_parameters(duplicate[:1], parameters)[0], rtol=0, atol=0)

    def test_physical_duplicates_and_views_have_identical_augmented_inputs(self):
        torch.manual_seed(49)
        _, policy = make_joint()
        configure_augmentation(policy)
        raw = physical_fixture()
        shared = StepVisualBatch(policy, raw, global_seed=0, optimizer_step=1,
                                  deduplicate=True, checkpoint_frames=3)
        repeated = StepVisualBatch(policy, raw, global_seed=0, optimizer_step=1,
                                    deduplicate=False, checkpoint_frames=3)
        prepared, report = shared.encode()
        reference, reference_report = repeated.encode()
        self.assertEqual(shared.parameters, repeated.parameters)
        self.assertGreater(report['deduplication_ratio'], 1)
        self.assertEqual(report['groups'], reference_report['groups'])
        for branch, entries in shared.features.items():
            for position, feature in entries.items():
                torch.testing.assert_close(feature, repeated.features[branch][position], rtol=2e-5, atol=2e-6)
        current = prepared['steps'][0]['rgb_features']['agentview_rgb']
        history = prepared['steps'][0]['history']['rgb_features']['agentview_rgb']
        self.assertTrue(torch.equal(current[:, -1], history[:, -1]))
        self.assertTrue(torch.equal(current[0], current[1]))
        torch.testing.assert_close(current, reference['steps'][0]['rgb_features']['agentview_rgb'])
        corrupted = physical_fixture()
        corrupted['steps'][1]['obs']['agentview_rgb'][0, 0, 0, 0, 0] += .1
        with self.assertRaisesRegex(ValueError, 'inconsistent source pixels'):
            StepVisualBatch(policy, corrupted, global_seed=0, optimizer_step=1,
                            deduplicate=True, checkpoint_frames=3).encode()

    def test_crpa_third_prompt_uses_explicit_prompt_augmentation_protocol(self):
        torch.manual_seed(49)
        _, policy = make_joint()
        configure_augmentation(policy)
        batch = physical_fixture()
        # This is a visual-protocol unit fixture only; semantic pair provenance
        # is tested separately by canonical/prompt-pair tests.
        batch['paired_prompt'] = copy.deepcopy(batch['prompt'])
        batch['paired_prompt_uid'] = 'prompt_B'
        batch['third_prompt'] = copy.deepcopy(batch['prompt'])
        batch['third_prompt_uid'] = 'prompt_C'
        diag = batch['adapter_diagnostics']
        sources = dict(prompt_raw_obs_indices=list(diag['prompt_raw_obs_indices']),
                       prompt_terminal_raw_obs_index=diag['prompt_terminal_raw_obs_index'])
        diag['paired_prompt_visual_sources'] = copy.deepcopy(sources)
        diag['third_prompt_visual_sources'] = copy.deepcopy(sources)
        visual = StepVisualBatch(policy, batch, global_seed=2, optimizer_step=7,
                                 deduplicate=True, checkpoint_frames=3)
        prepared, report = visual.encode()
        self.assertIn('visual_tokens', prepared['paired_prompt'])
        self.assertIn('visual_tokens', prepared['third_prompt'])
        groups = {(row['source_uid'], row['view']) for row in report['groups']}
        self.assertTrue(any(uid == 'prompt_B' and view == 'prompt' for uid, view in groups))
        self.assertTrue(any(uid == 'prompt_C' and view == 'prompt' for uid, view in groups))
        # Different source IDs intentionally get different augmentation draws.
        for camera in policy.obs_encoder.tokenizer.rgb_keys:
            self.assertNotEqual(visual.parameters[('prompt_B', camera, 'prompt')].sha256,
                                visual.parameters[('prompt_C', camera, 'prompt')].sha256)
    def _numerical_equivalence(self, dtype):
        device = os.environ.get('TEMPORAL_TEST_DEVICE', 'cpu')
        torch.manual_seed(49)
        _, original = make_joint()
        configure_augmentation(original)
        models = [copy.deepcopy(original).to(device) for _ in range(2)]
        batch = send_to_device(physical_fixture(), torch.device(device))
        precision = ((lambda:torch.autocast(device.split(':')[0], dtype=dtype)) if dtype is not None
                     else nullcontext)
        results, gradients = [], []
        for deduplicate, policy in zip((False, True), models):
            torch.manual_seed(902)
            with patch.object(policy, 'diffusion_prediction', side_effect=_fixed_prediction(policy)):
                result = backward_joint_logical_batch(policy, policy, batch, microbatch_size=1,
                    autocast=precision, visual_protocol=dict(global_seed=0, optimizer_step=2,
                        deduplicate=deduplicate, checkpoint_frames=3))
            results.append(result)
            gradients.append({name:None if parameter.grad is None else parameter.grad.detach().float().clone()
                              for name,parameter in policy.named_parameters()})
        self.assertEqual(results[0]['denominators'], results[1]['denominators'])
        self.assertEqual(results[0]['prompt_forward_calls'], 1)
        self.assertEqual(results[1]['prompt_backward_calls'], 1)
        self.assertAlmostEqual(results[0]['loss'], results[1]['loss'], places=5 if dtype is None else 3)
        maximum, numerator, denominator, count = 0., 0., 0., 0
        for name, expected in gradients[0].items():
            actual = gradients[1][name]
            self.assertEqual(expected is None, actual is None, name)
            if actual is not None:
                tolerance = dict(rtol=3e-4, atol=3e-5) if dtype is None else dict(rtol=.02, atol=.0002)
                torch.testing.assert_close(actual, expected, **tolerance, msg=name)
                error = actual - expected
                maximum = max(maximum, float(error.abs().max()))
                numerator += float(error.square().sum())
                denominator += float(expected.square().sum())
                count += 1
        relative_error = (numerator / max(denominator, 1e-24))**.5
        self.assertLess(relative_error, 3e-5 if dtype is None else .005)
        optimizers = [torch.optim.AdamW(policy.parameters(), lr=1e-4) for policy in models]
        for optimizer in optimizers:
            optimizer.step()
        for (name,actual),(_,expected) in zip(models[1].named_parameters(), models[0].named_parameters()):
            torch.testing.assert_close(actual, expected, rtol=3e-4, atol=2e-4, msg=name)
        print('TEMPORAL_VISUAL_EQUIVALENCE ' + json.dumps(dict(device=device, precision=str(dtype),
            checked_parameters=count, maximum_gradient_absolute_error=maximum,
            global_gradient_relative_l2=relative_error,
            losses=[result['loss'] for result in results], visual=results[1]['temporal_visual'])))

    def test_repeated_and_deduplicated_loss_gradient_update_full_precision(self):
        self._numerical_equivalence(None)

    def test_repeated_and_deduplicated_loss_gradient_update_bfloat16(self):
        self._numerical_equivalence(torch.bfloat16)


class TemporalVisualNCCLTests(unittest.TestCase):
    def _check(self, precision):
        with tempfile.TemporaryDirectory() as directory:
            multiprocessing.spawn(_temporal_distributed_worker,
                args=(str(Path(directory, 'rendezvous')), directory, precision), nprocs=2, join=True)
            for rank in range(2):
                records = json.loads(Path(directory, 'rank' + str(rank) + '.json').read_text())
                self.assertEqual(len(records), 2)
                self.assertTrue(all(record['prompt_backward_calls'] == 1 for record in records))
                print('TEMPORAL_NCCL_EQUIVALENCE ' + json.dumps(dict(precision=precision, rank=rank, updates=records)))

    def test_two_updates_fp32_against_independent_monolithic_reference(self):
        self._check('fp32')

    def test_two_updates_bf16_against_independent_monolithic_reference(self):
        self._check('bf16')


if __name__ == '__main__':
    unittest.main()
