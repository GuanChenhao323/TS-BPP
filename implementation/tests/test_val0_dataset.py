"""Train-only selections (expected_val_demos == 0): typed empty validation view, CPU only.

Covers selection quotas, both R1 dataset classes on the KSP7 path, native/accelerate loaders over
the empty view (incl. a 6-rank shard) and the actual native BPP TrainPolicyWorkspace +
EpochResumeMixin loop (the base of KSP7TrainPolicyWorkspace) through epochs, state save and resume.
"""
import importlib
import os
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from omegaconf import OmegaConf
import torch
from torch.utils.data import DataLoader

import test_canonical_libero_hooks as fixtures
import test_epoch_resume as resume_fixtures
from behavior_prompting.train_network.dataset.base_dataset import BaseDataset
from behavior_prompting.train_network.utils.prompt_util import collate_prompts
from tsbpp.hdf5_replay import episode_refs_from_manifests


def drop_val(records):
    for record in records:
        record["episodes"] = [e for e in record["episodes"] if e["role"] != "val"]


class Val0DatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.CanonicalHookTests.setUpClass()
        cls.addClassCleanup(fixtures.CanonicalHookTests.tearDownClass)
        cls.canonical = fixtures.CanonicalHookTests.module
        cls.batching = importlib.import_module("tsbpp.cross_episode_batching")

    def setUp(self):
        fixtures.CanonicalHookTests.setUp(self)

    def test_selection_accepts_zero_val_only_when_no_val_episodes(self):
        select = self.canonical.select_experiment_episodes
        refs = episode_refs_from_manifests(self.records)
        with self.assertRaisesRegex(ValueError, "expected 0 val episodes, found 1"):
            select(refs, task_uids=["suite/a"], train_episode_uids=None, expected_train_demos=2, expected_val_demos=0)
        drop_val(self.records)
        chosen = select(episode_refs_from_manifests(self.records), task_uids=["suite/a"], train_episode_uids=None,
                        expected_train_demos=2, expected_val_demos=0)
        self.assertEqual({e.role for e in chosen}, {"train"})
        for bad in (-1, True, 0.0):
            with self.assertRaisesRegex(ValueError, "positive integers"):
                select(refs, task_uids=["suite/a"], train_episode_uids=None, expected_train_demos=2,
                       expected_val_demos=bad)
        with self.assertRaisesRegex(ValueError, "positive integers"):
            select(refs, task_uids=["suite/a"], train_episode_uids=None, expected_train_demos=0, expected_val_demos=0)

    def assert_empty_validation(self, dataset):
        val = dataset.get_validation_dataset()
        self.assertIs(type(val), self.canonical.EmptyCanonicalValidationDataset)
        self.assertIsInstance(val, BaseDataset)
        self.assertEqual((len(val), val.role, val.replay_buffer), (0, "val", None))
        self.assertEqual(val.get_training_split_info(), dataset.get_training_split_info())
        self.assertFalse(val.requires_epoch_shuffle())
        self.assertIsNone(val.shuffle_data_ordering(3))
        self.assertEqual(val.get_unique_task_name_to_dataset_indices(), {})
        self.assertIs(val.get_validation_dataset(), val)
        with self.assertRaises(IndexError):
            val[0]
        with self.assertRaises(ValueError):
            val.get_normalizer()
        loader = DataLoader(val, batch_size=4, num_workers=0, shuffle=False, collate_fn=collate_prompts)
        self.assertEqual((len(loader), list(loader)), (0, []))
        from accelerate.data_loader import prepare_data_loader
        for rank in (0, 5):
            shard = prepare_data_loader(loader, num_processes=6, process_index=rank, put_on_device=False)
            self.assertEqual((len(shard), list(shard)), (0, []))
        return val

    def test_canonical_dataset_val0_returns_typed_empty_validation(self):
        drop_val(self.records)
        dataset = self.canonical.CanonicalLiberoDataset(**(self.args | dict(expected_val_demos=0)))
        self.addCleanup(dataset.replay_buffer.close)
        self.assertEqual(len(dataset.replay_buffer.episodes), 2)
        self.assert_empty_validation(dataset)
        with self.assertRaisesRegex(ValueError, "empty replay view"):
            self.canonical.CanonicalLiberoDataset(**(self.args | dict(expected_val_demos=0, role="val")))

    def test_batch_paired_dataset_val0_returns_typed_empty_validation(self):
        drop_val(self.records)
        self.shape.use_prompting = True
        dataset = self.batching.BatchPairedCanonicalDataset(**(self.args | dict(expected_val_demos=0)))
        self.addCleanup(dataset.replay_buffer.close)
        self.assert_empty_validation(dataset)

    def test_val_ge_1_is_unchanged(self):
        dataset = self.canonical.CanonicalLiberoDataset(**self.args)
        self.addCleanup(dataset.replay_buffer.close)
        val = dataset.get_validation_dataset()
        self.addCleanup(val.replay_buffer.close)
        self.assertIs(type(val), self.canonical.CanonicalLiberoDataset)
        self.assertEqual(set(val.replay_buffer.meta["episode_roles"]), {"val"})


class TinyTrainOnlyDataset(resume_fixtures.TinyDataset):
    def get_validation_dataset(self):
        from tsbpp.canonical_libero_dataset import EmptyCanonicalValidationDataset
        train = SimpleNamespace(role="train", time_protocol="r1_post_action", strict_distinct_episode=True,
                                _task_uids=("tiny",), _fixed_split=self.get_training_split_info())
        return EmptyCanonicalValidationDataset(train)


class Val0NativeWorkspaceTests(unittest.TestCase):
    """The actual BPP native loop + EpochResumeMixin (KSP7's base chain) with an empty val set."""

    @classmethod
    def setUpClass(cls):
        resume_fixtures.EpochResumeTests.setUpClass()
        cls.addClassCleanup(resume_fixtures.EpochResumeTests.doClassCleanups)
        native = importlib.import_module("behavior_prompting.train_network.workspace.train_policy_workspace")
        mixin = importlib.import_module("tsbpp.epoch_resume").EpochResumeMixin
        cls.Workspace = type("TinyVal0Workspace", (mixin, native.TrainPolicyWorkspace), {})

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="tsbpp-val0-test-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        env = patch.dict(os.environ, {"ACCELERATE_USE_CPU": "true", "WANDB_MODE": "disabled"})
        env.start()
        self.addCleanup(env.stop)
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, threads)

    def config(self, *, val_every, monitor, stop=None, resume=None):
        cfg = resume_fixtures.EpochResumeTests.config(self, stop=stop, resume=resume)
        cfg.task.dataset._target_ = "test_val0_dataset.TinyTrainOnlyDataset"
        cfg.training.val_every = val_every
        cfg.checkpoint.topk.monitor_key = monitor
        cfg.checkpoint.topk.format_str = "epoch={epoch:04d}-" + monitor + "={" + monitor + ":.4f}.ckpt"
        return cfg

    def run_workspace(self, path, cfg):
        path.mkdir(parents=True, exist_ok=True)
        workspace = self.Workspace(cfg, output_dir=str(path))
        workspace.run()
        return workspace

    def test_ksp7_policy_val_disabled_train_loss_monitor(self):
        # train_ksp7.py: val_every=-1, apply_checkpoint_policy monitors train_loss.
        run = self.run_workspace(self.root / "ksp7", self.config(val_every=-1, monitor="train_loss"))
        self.assertEqual((run.epoch, run.num_grad_steps), (3, 12))
        self.assertTrue(all(training for training, _ in run.model.losses))
        self.assertTrue((self.root / "ksp7/checkpoints/latest.ckpt").is_file())

    def test_val_every_with_empty_val_falls_back_and_resume_matches(self):
        full = self.run_workspace(self.root / "full", self.config(val_every=1, monitor="val_loss"))
        self.assertTrue(all(training for training, _ in full.model.losses))   # no validation forward
        part = self.run_workspace(self.root / "split", self.config(val_every=1, monitor="val_loss", stop=1))
        state = self.root / "split/training_state/epoch_000001"
        resumed = self.run_workspace(self.root / "split",
                                     self.config(val_every=1, monitor="val_loss", resume=str(state)))
        self.assertEqual(full.num_grad_steps, resumed.num_grad_steps)
        self.assertEqual(full.model.losses, part.model.losses + resumed.model.losses)
        self.assert_tree_equal(full.model.state_dict(), resumed.model.state_dict())

    assert_tree_equal = resume_fixtures.EpochResumeTests.assert_tree_equal


if __name__ == "__main__":
    unittest.main()
