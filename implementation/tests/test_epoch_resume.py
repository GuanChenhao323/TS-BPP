"""Execute the original training loop with stochastic tiny CPU data/model.

Compare uninterrupted optimization to a new workspace resumed after epoch one.
No pretrained downloads, images, simulator launches or global config changes.
"""
import copy
import importlib
import json
import os
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from omegaconf import OmegaConf
import torch
from torch import nn
from torch.utils.data import Dataset


class TinyPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3, 5), nn.Dropout(.2), nn.Linear(5, 1))
        self.register_buffer('normalizer', torch.tensor(1.0))
        self.losses = []
        self.split = None

    @property
    def device(self):
        return next(self.parameters()).device

    def forward(self, batch):
        loss = (self.net(batch['obs']['x'])[:, 0] * self.normalizer - batch['action']).square().mean()
        self.losses.append((self.training, loss.detach().item()))
        return loss

    def get_optimizer(self, lr):
        return torch.optim.AdamW(self.parameters(), lr=lr)

    def register_training_split_info(self, value):
        self.split = value

    def set_normalizer(self, value):
        self.normalizer.copy_(value)

    def state_dict(self, *args, **kwargs):
        state = super().state_dict(*args, **kwargs)
        state['_extra_training_split_info'] = self.split
        return state

    def load_state_dict(self, state, strict=True):
        state = dict(state)
        self.split = state.pop('_extra_training_split_info')
        return super().load_state_dict(state, strict=strict)


class TinyDataset(Dataset):
    def __init__(self, validation=False):
        self.validation = validation
        self.order = np.arange(4 if validation else 8)

    def __len__(self):
        return len(self.order)

    def __getitem__(self, index):
        x = torch.randn(3)
        target = float(self.order[index]) / 10 + random.random() + np.random.random()
        return {'obs': {'x': x}, 'action': torch.tensor(target, dtype=torch.float32)}

    def get_training_split_info(self):
        return {'tiny_train': True, 'tiny_validation': False}

    def get_validation_dataset(self):
        return TinyDataset(validation=True)

    def requires_epoch_shuffle(self):
        return True

    def shuffle_data_ordering(self, seed):
        self.order = np.random.RandomState(seed).permutation(len(self))

    def get_normalizer(self):
        return torch.tensor(.7)


class EpochResumeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import test_canonical_libero_hooks as fixtures
        fixtures.CanonicalHookTests.setUpClass()
        cls.addClassCleanup(fixtures.CanonicalHookTests.tearDownClass)
        cls.module = importlib.import_module('tsbpp.epoch_resume')
        native = importlib.import_module('tsbpp.native_training_workspace')
        cls.Workspace = type('TinyResumableWorkspace', (cls.module.EpochResumeMixin, native.TrainPolicyWorkspace), {})

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='tsbpp-resume-test-')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.env = patch.dict(os.environ, {'ACCELERATE_USE_CPU': 'true', 'WANDB_MODE': 'disabled'})
        self.env.start()
        self.addCleanup(self.env.stop)
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)

    def config(self, *, stop=None, resume=None):
        return OmegaConf.create(dict(
            model={'_target_': 'test_epoch_resume.TinyPolicy'}, optimizer={'lr': .005},
            task={'dataset': {'_target_': 'test_epoch_resume.TinyDataset'}, 'eval_dataset_path': None,
                  'shape_meta': {'use_prompting': False}},
            dataloader={'batch_size': 2, 'num_workers': 0, 'persistent_workers': False, 'shuffle': True},
            val_dataloader={'batch_size': 2, 'num_workers': 0, 'persistent_workers': False, 'shuffle': False},
            training={'seed': 71, 'compilation_plugin': None, 'mixed_precision': 'no',
                      'gradient_accumulate_every': 1, 'group_dataloader_by_task': {'enabled': False},
                      'rollout_every': -1, 'max_val_steps': None, 'max_train_steps': None,
                      'repeat_dataset_n_times': 1, 'num_epochs': 3, 'lr_scheduler': 'cosine',
                      'lr_warmup_proportion': .1, 'sample_every': -1, 'use_cached_normalizer': False,
                      'use_ema': True, 'freeze_encoder': False, 'clip_grad_norm': .3,
                      'tqdm_interval_sec': 1000, 'val_every': 1},
            ema={'_target_': 'diffusers.training_utils.EMAModel', 'decay': .95},
            rollout={'distribute': False},
            checkpoint={'topk': {'monitor_key': 'val_loss', 'mode': 'min', 'k': 1,
                                 'format_str': 'epoch={epoch:04d}-val={val_loss:.4f}.ckpt'},
                        'save_last_ckpt': True, 'save_last_snapshot': False, 'save_train_loss_ckpt_every': None},
            logging={'project': 'tsbpp-cpu-resume-test', 'mode': 'disabled'},
            training_state={'from_state': resume, 'stop_after_epoch': stop,
                            'save_every': 1, 'save_final': True,
                            'protocol': {'source': 'synthetic-independent-cpu-regression'}}))

    def run_workspace(self, path, cfg):
        path.mkdir(parents=True, exist_ok=True)
        workspace = self.Workspace(cfg, output_dir=str(path))
        workspace.run()
        return workspace

    def assert_tree_equal(self, left, right):
        if isinstance(left, torch.Tensor):
            self.assertTrue(torch.equal(left, right))
        elif isinstance(left, dict):
            self.assertEqual(set(left), set(right))
            for key in left:
                self.assert_tree_equal(left[key], right[key])
        elif isinstance(left, (tuple, list)):
            self.assertEqual(len(left), len(right))
            for a, b in zip(left, right):
                self.assert_tree_equal(a, b)
        else:
            self.assertEqual(left, right)

    def test_retention_keeps_new_verified_state_and_partial_attempt(self):
        cfg = self.config()
        cfg.training_state.keep_last = 1
        output = self.root / 'retained'
        partial = output / 'training_state/epoch_000001.incomplete-existing'
        partial.mkdir(parents=True)
        (partial / 'partial.bin').write_bytes(b'incomplete')
        workspace = self.run_workspace(output, cfg)
        state_root = output / 'training_state'
        self.assertEqual([p.name for p in state_root.glob('epoch_*') if '.incomplete' not in p.name],
                         ['epoch_000003'])
        self.assertTrue((partial / 'partial.bin').exists())
        self.assertEqual(len(list(state_root.glob('retention_*.json'))), 3)
        self.module.verify_state_directory(state_root / 'epoch_000003',
            identity=workspace._state_identity, output_dir=str(output), world_size=1)

    def test_storage_reserve_rejects_over_budget_without_writing(self):
        (self.root / 'data').write_bytes(b'x' * 100)
        runtime = OmegaConf.create({'storage_budget': {'root': str(self.root),
                                   'total_bytes': 199, 'reserve_bytes': 100}})
        with self.assertRaisesRegex(RuntimeError, 'Insufficient space'):
            self.module.check_state_storage_budget(runtime)
        self.assertEqual([p.name for p in self.root.iterdir()], ['data'])
        runtime.storage_budget.total_bytes = 200
        self.module.check_state_storage_budget(runtime)

    def test_storage_budget_accepts_exact_400gb_and_rejects_one_byte_excess(self):
        (self.root / 'data').write_bytes(b'x' * 100)
        runtime = OmegaConf.create({'storage_budget': {'root': str(self.root),
            'total_bytes': 400_000_000_000, 'reserve_bytes': 399_999_999_900}})
        available = self.module.shutil.disk_usage(self.root)._replace(free=400_000_000_000)
        with patch.object(self.module.shutil, 'disk_usage', return_value=available):
            self.module.check_state_storage_budget(runtime)
            runtime.storage_budget.reserve_bytes += 1
            with self.assertRaisesRegex(RuntimeError, 'Insufficient space'):
                self.module.check_state_storage_budget(runtime)
            runtime.storage_budget.reserve_bytes -= 1
            runtime.storage_budget.total_bytes += 1
            with self.assertRaisesRegex(ValueError, 'Invalid explicit'):
                self.module.check_state_storage_budget(runtime)
        self.assertEqual([p.name for p in self.root.iterdir()], ['data'])

    def test_storage_budget_still_requires_actual_filesystem_reserve(self):
        runtime = OmegaConf.create({'storage_budget': {'root': str(self.root),
            'total_bytes': 400_000_000_000, 'reserve_bytes': 100}})
        available = self.module.shutil.disk_usage(self.root)._replace(free=99)
        with patch.object(self.module.shutil, 'disk_usage', return_value=available):
            with self.assertRaisesRegex(RuntimeError, 'Insufficient space'):
                self.module.check_state_storage_budget(runtime)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_native_loop_restart_matches_model_optimizer_scheduler_ema_and_losses(self):
        full = self.run_workspace(self.root / 'full', self.config())
        interrupted = self.run_workspace(self.root / 'split', self.config(stop=1))
        self.assertEqual(interrupted.epoch, 1)
        checkpoint = self.root / 'split/training_state/epoch_000001'
        # A prior interrupted publication must not prevent the next complete
        # attempt, nor be mistaken for a published state.
        failed_attempt = self.root / 'split/training_state/epoch_000002.incomplete-crashed'
        failed_attempt.mkdir()
        (failed_attempt / 'pytorch_model.bin').write_bytes(b'interrupted')
        resumed = self.run_workspace(self.root / 'split', self.config(resume=str(checkpoint)))
        self.assertEqual(resumed.epoch, 3)
        self.assertEqual(full.num_grad_steps, resumed.num_grad_steps)
        self.assertEqual(resumed.num_grad_steps, 12)
        self.assertEqual(full.global_step, resumed.global_step)
        self.assertEqual(full.model.losses, interrupted.model.losses + resumed.model.losses)
        self.assert_tree_equal(full.model.state_dict(), resumed.model.state_dict())
        self.assert_tree_equal(full.optimizer.state_dict(), resumed.optimizer.state_dict())
        for filename in ('scheduler.bin', 'custom_checkpoint_1.pkl'):
            a = torch.load(self.root / 'full/training_state/epoch_000003' / filename, weights_only=False)
            b = torch.load(self.root / 'split/training_state/epoch_000003' / filename, weights_only=False)
            self.assert_tree_equal(a, b)
        import dill
        prediction_ckpt = torch.load(self.root / 'split/checkpoints/latest.ckpt', pickle_module=dill)
        self.assertEqual(set(prediction_ckpt['state_dicts']), {'model'})
        ema_state = torch.load(self.root / 'split/training_state/epoch_000003/custom_checkpoint_1.pkl', weights_only=False)
        saved = prediction_ckpt['state_dicts']['model']
        for (name, _), shadow in zip(resumed.model.named_parameters(), ema_state['shadow_params']):
            self.assertTrue(torch.equal(saved[name], shadow))
        self.assertEqual((failed_attempt / 'pytorch_model.bin').read_bytes(), b'interrupted')

    def test_pending_validation_failure_restores_exact_optimizer_ema_and_next_updates(self):
        full = self.run_workspace(self.root / 'full', self.config())
        class FailingWorkspace(self.Workspace):
            def validation_batch_loss(self, accelerator, batch):
                raise RuntimeError('injected validation failure')

        failing = FailingWorkspace(self.config(), output_dir=str(self.root / 'split'))
        Path(failing.output_dir).mkdir()
        with self.assertRaisesRegex(RuntimeError, 'injected validation failure'):
            failing.run()
        self.assertEqual(failing.num_grad_steps, 4)
        self.assertEqual(failing.epoch, 0)
        state = self.root / 'split/training_state/epoch_000000_evaluation_pending'
        record = self.module.verify_state_directory(state, identity=failing._state_identity,
                                                   output_dir=failing.output_dir, world_size=1)
        self.assertEqual(record['boundary'], 'training_updates_complete_evaluation_pending')
        self.assertFalse((self.root / 'split/checkpoints/latest.ckpt').exists())
        resumed = self.run_workspace(self.root / 'split', self.config(resume=str(state)))
        self.assertEqual(resumed.num_grad_steps, 12)
        self.assertEqual(full.global_step, resumed.global_step)
        self.assertEqual(full.model.losses, failing.model.losses + resumed.model.losses)
        self.assert_tree_equal(full.model.state_dict(), resumed.model.state_dict())
        self.assert_tree_equal(full.optimizer.state_dict(), resumed.optimizer.state_dict())
        for filename in ('scheduler.bin', 'custom_checkpoint_1.pkl'):
            left = torch.load(self.root / 'full/training_state/epoch_000003' / filename, weights_only=False)
            right = torch.load(self.root / 'split/training_state/epoch_000003' / filename, weights_only=False)
            self.assert_tree_equal(left, right)

    def test_final_epoch_pending_validation_can_resume_without_repeating_updates(self):
        full = self.run_workspace(self.root / 'full', self.config())
        class FailingFinalWorkspace(self.Workspace):
            def validation_batch_loss(self, accelerator, batch):
                if self.epoch == 2:
                    raise RuntimeError('injected final evaluation failure')
                return super().validation_batch_loss(accelerator, batch)

        failed = FailingFinalWorkspace(self.config(), output_dir=str(self.root / 'split'))
        Path(failed.output_dir).mkdir()
        with self.assertRaisesRegex(RuntimeError, 'injected final evaluation failure'):
            failed.run()
        self.assertEqual(failed.num_grad_steps, 12)
        state = self.root / 'split/training_state/epoch_000002_evaluation_pending'
        resumed = self.run_workspace(self.root / 'split', self.config(resume=str(state)))
        self.assertEqual(resumed.num_grad_steps, 12)
        self.assertEqual(resumed.epoch, 3)
        self.assertEqual(full.model.losses, failed.model.losses + resumed.model.losses)
        self.assert_tree_equal(full.model.state_dict(), resumed.model.state_dict())
        self.assert_tree_equal(full.optimizer.state_dict(), resumed.optimizer.state_dict())

    def test_pending_failure_after_ema_swap_restores_raw_training_and_finishes_once(self):
        class RolloutWorkspace(self.Workspace):
            def make_evaluation_runners(self, cfg, dataset, accelerator):
                return None

            fail_rollout = False

            def evaluate_task_rollouts(self, cfg, runners, policy, **kwargs):
                if self.fail_rollout:
                    raise RuntimeError('injected rollout failure')
                # Deliberately stochastic, after validation and the EMA swap.
                return {'unseen_test_mean_score': float(torch.rand(())),
                        'random_python': random.random(), 'random_numpy': float(np.random.rand())}

        def cfg(resume=None):
            value = self.config(resume=resume)
            value.training.rollout_every = 1
            value.training.rollout = dict(enable_expensive_vis_every=-1,
                enable_expensive_vis_last_epoch=False, intermediate_max_tasks=1,
                intermediate_init_runner_kwargs=None)
            value.checkpoint.topk.monitor_key = 'unseen_test_mean_score'
            value.checkpoint.topk.mode = 'max'
            value.checkpoint.topk.format_str = 'epoch={epoch:04d}-score={unseen_test_mean_score:.4f}.ckpt'
            return value

        full_path, split_path = self.root / 'full', self.root / 'split'
        full_path.mkdir()
        split_path.mkdir()
        full = RolloutWorkspace(cfg(), output_dir=str(full_path))
        full.run()
        failed = RolloutWorkspace(cfg(), output_dir=str(split_path))
        failed.fail_rollout = True
        with self.assertRaisesRegex(RuntimeError, 'injected rollout failure'):
            failed.run()
        state = split_path / 'training_state/epoch_000000_evaluation_pending'
        resumed = RolloutWorkspace(cfg(resume=str(state)), output_dir=str(split_path))
        resumed.run()
        self.assertEqual(resumed.num_grad_steps, 12)
        self.assertEqual(resumed.num_rollout_completed, 3)
        # Validation happened once before the failed rollout and is rerun from
        # the pre-evaluation RNG. Only successfully committed epochs count.
        self.assertEqual([loss for train, loss in full.model.losses if train],
                         [loss for train, loss in failed.model.losses + resumed.model.losses if train])
        self.assert_tree_equal(full.model.state_dict(), resumed.model.state_dict())
        self.assert_tree_equal(full.optimizer.state_dict(), resumed.optimizer.state_dict())
        for filename in ('scheduler.bin', 'custom_checkpoint_1.pkl'):
            self.assert_tree_equal(torch.load(full_path / 'training_state/epoch_000003' / filename,
                                              weights_only=False),
                                   torch.load(split_path / 'training_state/epoch_000003' / filename,
                                              weights_only=False))
        full_scores = sorted(path.name for path in (full_path / 'checkpoints').glob('*score*'))
        resumed_scores = sorted(path.name for path in (split_path / 'checkpoints').glob('*score*'))
        self.assertEqual(full_scores, resumed_scores)

    def test_mismatched_configuration_and_corrupt_checkpoint_fail_before_load(self):
        run = self.run_workspace(self.root / 'split', self.config(stop=1))
        path = self.root / 'split/training_state/epoch_000001'
        verify = self.module.verify_state_directory
        with self.assertRaisesRegex(ValueError, 'differs'):
            verify(path, identity='wrong', output_dir=run.output_dir, world_size=1)
        partial = path.with_name(path.name + '.incomplete-unpublished')
        path.rename(partial)
        with self.assertRaisesRegex(ValueError, 'published'):
            verify(partial, identity=run._state_identity, output_dir=run.output_dir, world_size=1)
        partial.rename(path)
        with (path / 'optimizer.bin').open('ab') as stream:
            stream.write(b'corrupt')
        with self.assertRaisesRegex(ValueError, 'integrity'):
            verify(path, identity=run._state_identity, output_dir=run.output_dir, world_size=1)
        protected = [Path(run.output_dir) / name for name in ('normalizer.pkl', 'checkpoints/latest.ckpt')]
        before = [(p.read_bytes(), p.stat().st_mtime_ns) for p in protected]
        workspace = self.Workspace(self.config(resume=str(path)), output_dir=run.output_dir)
        with self.assertRaisesRegex(ValueError, 'integrity'):
            workspace.run()
        self.assertEqual(before, [(p.read_bytes(), p.stat().st_mtime_ns) for p in protected])

    def test_stop_before_restored_epoch_fails_before_normalizer_write(self):
        run = self.run_workspace(self.root / 'split', self.config(stop=1))
        path = self.root / 'split/training_state/epoch_000001'
        normalizer = Path(run.output_dir) / 'normalizer.pkl'
        before = normalizer.stat().st_mtime_ns
        resumed = self.Workspace(self.config(stop=1, resume=str(path)), output_dir=run.output_dir)
        with self.assertRaisesRegex(ValueError, 'Stop epoch'):
            resumed.run()
        self.assertEqual(normalizer.stat().st_mtime_ns, before)

    def test_recreated_dataloader_worker_randomness_matches_restart(self):
        def cfg(**kwargs):
            value = self.config(**kwargs)
            value.dataloader.num_workers = 2
            value.val_dataloader.num_workers = 2
            return value
        full = self.run_workspace(self.root / 'full', cfg())
        first = self.run_workspace(self.root / 'split', cfg(stop=1))
        path = self.root / 'split/training_state/epoch_000001'
        resumed = self.run_workspace(self.root / 'split', cfg(resume=str(path)))
        self.assertEqual(full.model.losses, first.model.losses + resumed.model.losses)
        self.assert_tree_equal(full.model.state_dict(), resumed.model.state_dict())
        self.assert_tree_equal(full.optimizer.state_dict(), resumed.optimizer.state_dict())

    def test_resume_config_excludes_only_operational_changes(self):
        original = self.config()
        changed = self.config(stop=1, resume='/explicit/checkpoint')
        identity = self.module.configuration_identity
        self.assertEqual(identity(original, 1), identity(changed, 1))
        changed.optimizer.lr *= 2
        self.assertNotEqual(identity(original, 1), identity(changed, 1))
        self.assertNotEqual(identity(original, 1), identity(original, 2))


def run_distributed_worker():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--ddp-run', action='store_true')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--stop', type=int)
    parser.add_argument('--resume')
    parser.add_argument('--fail-evaluation-epoch', type=int)
    parser.add_argument('--fail-rollout-epoch', type=int)
    parser.add_argument('--with-rollouts', action='store_true')
    parser.add_argument('--tag', required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    EpochResumeTests.setUpClass()
    try:
        test = EpochResumeTests()
        cfg = test.config(stop=args.stop, resume=args.resume)
        if args.fail_rollout_epoch is not None and not args.with_rollouts:
            parser.error('--fail-rollout-epoch requires --with-rollouts for an identical full/resumed config')
        if args.with_rollouts:
            cfg.training.rollout_every = 1
            cfg.training.rollout = dict(enable_expensive_vis_every=-1,
                enable_expensive_vis_last_epoch=False, intermediate_max_tasks=1,
                intermediate_init_runner_kwargs=None)
            cfg.rollout.distribute = True
            cfg.checkpoint.topk.monitor_key = 'unseen_test_mean_score'
            cfg.checkpoint.topk.mode = 'max'
            cfg.checkpoint.topk.format_str = 'epoch={epoch:04d}-score={unseen_test_mean_score:.4f}.ckpt'

        class WorkerWorkspace(test.Workspace):
            def make_evaluation_runners(self, cfg, dataset, accelerator):
                return None

            def validation_batch_loss(self, accelerator, batch):
                if self.epoch == args.fail_evaluation_epoch:
                    raise RuntimeError('injected distributed pending evaluation failure')
                return super().validation_batch_loss(accelerator, batch)

            def evaluate_task_rollouts(self, cfg, runners, policy, **kwargs):
                # Every rank calls this distributed toy rollout after EMA swap.
                if self.epoch == args.fail_rollout_epoch:
                    raise RuntimeError('injected distributed pending rollout failure')
                return {'unseen_test_mean_score': float(torch.rand((), device=policy.device)),
                        'random_python': random.random(), 'random_numpy': float(np.random.rand())}

        args.out.mkdir(parents=True, exist_ok=True)
        run = WorkerWorkspace(cfg, output_dir=str(args.out))
        expected_fault = args.fail_rollout_epoch if args.fail_rollout_epoch is not None else args.fail_evaluation_epoch
        if expected_fault is None:
            run.run()
        else:
            phase = 'rollout' if args.fail_rollout_epoch is not None else 'evaluation'
            with test.assertRaisesRegex(RuntimeError, f'injected distributed pending {phase} failure'):
                run.run()
            test.assertEqual(run.epoch, expected_fault)
        model = run.model.module if hasattr(run.model, 'module') else run.model
        rank = int(os.environ.get('RANK', 0))
        torch.save({'model': model.state_dict(), 'optimizer': run.optimizer.state_dict(),
                    'losses': model.losses, 'epoch': run.epoch, 'global_step': run.global_step,
                    'num_grad_steps': run.num_grad_steps,
                    'num_rollout_completed': run.num_rollout_completed,
                    'next_rng': {'torch': torch.rand(4), 'numpy': np.random.rand(4), 'python': random.random()}},
                   args.out / f'{args.tag}.rank{rank}.pt')
    finally:
        EpochResumeTests.doClassCleanups()


if __name__ == '__main__':
    import sys
    if '--ddp-run' in sys.argv:
        run_distributed_worker()
    else:
        unittest.main()
