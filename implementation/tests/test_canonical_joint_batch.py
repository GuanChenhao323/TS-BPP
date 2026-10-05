"""Actual tiny HDF5/native-reader contracts; all receipts are synthetic fixtures.

No real quality decisions, W labels, weights, GPU, download or simulator.
"""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import pickle

import h5py
import numpy as np
from omegaconf import OmegaConf
import torch

import test_canonical_libero_hooks as hook_fixtures
from test_causal_replay import fixture_bundle
from tsbpp.canonical_joint_batch import (
    CanonicalJointBatchAdapter, QueryStart, ReviewedEpisodeClock, ReviewedQueryQuality,
)
from tsbpp.hdf5_replay import episode_refs_from_manifests
from tsbpp.joint_task_batching import JointBatchedByTaskDataset, JointValidationDataset, take_single_joint_batch


def summarize_joint_worker_batch(items):
    batch = take_single_joint_batch(items)
    return dict(prompt_uid=batch['prompt_uid'], query_uids=batch['query_uids'],
                role=batch['adapter_diagnostics']['role'],
                action_shapes=[tuple(step['action'].shape) for step in batch['steps']],
                valid_action_targets=batch['sampling']['valid_action_targets'])


class CanonicalJointBatchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        hook_fixtures.CanonicalHookTests.setUpClass.__func__(cls)
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)
        hook_fixtures.CanonicalHookTests.tearDownClass.__func__(cls)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="tsbpp-joint-batch-test-")
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        records = []
        self.raw = {}
        for task in ("train/a", "train/b", "test/c"):
            path = self.base / (task.replace("/", "_") + ".hdf5")
            demos = [(0, "train", 45), (1, "train", 8), (2, "train", 11),
                     (7, "val", 24), (8, "val", 9), (9, "val", 15)] if task != "test/c" else [(0, "test", 8)]
            episodes = []
            with h5py.File(path, "w") as handle:
                for demo, role, length in demos:
                    uid = f"{task}::demo_{demo}"
                    group = handle.create_group(f"data/demo_{demo}")
                    pos = np.arange(length * 3, dtype=np.float32).reshape(length, 3) / 100 + demo
                    ori = np.full((length, 3), .1, dtype=np.float32)
                    actions = np.concatenate((pos, ori, np.full((length, 1), -.5, dtype=np.float32)), axis=-1)
                    rgb = np.broadcast_to(np.arange(length, dtype=np.uint8)[:, None, None, None],
                                          (length, 4, 5, 3)).copy()
                    arrays = {"actions": actions, "states": (np.arange(length) * .05)[:, None],
                        "obs/agentview_rgb": rgb, "obs/eye_in_hand_rgb": 255 - rgb,
                        "obs/ee_pos": pos, "obs/ee_ori": ori,
                        "obs/gripper_states": np.full((length, 2), .02, dtype=np.float32)}
                    for key, value in arrays.items():
                        group.create_dataset(key, data=value, compression="gzip")
                    self.raw[uid] = arrays
                    episodes.append(dict(demo_key=f"demo_{demo}", episode_uid=uid, role=role, length=length))
            records.append(dict(status="success", verified=True, canonical_published=True,
                                task_uid=task, canonical_path=str(path), language="identical language",
                                episodes=episodes))
        self.records = records
        refs = episode_refs_from_manifests(records)
        sidecar, digest = fixture_bundle(self.base / "time", refs, mixed=True)
        obs = {key: dict(type="rgb" if key.endswith("rgb") else "low_dim", horizon=2, down_sample_steps=1,
                        prompt_type="observation" if key.endswith("rgb") else "proprioception",
                        ignore_by_policy=False, shape=shape)
               for key, shape in {"agentview_rgb": [3, 224, 224], "eye_in_hand_rgb": [3, 224, 224],
                    "ee_pos": [3], "ee_ori": [6], "gripper_states": [2]}.items()}
        obs["task_language"] = dict(type="low_dim", horizon=1, in_replay_buffer=False,
                                    prompt_type="ignore", ignore_by_policy=True)
        shape = OmegaConf.create(dict(use_prompting=True, prompt_sample_mode="pair",
            prompt_chunk_n_actions=20, pad_end_prompt_actions="zeros", max_sequence_length=12,
            action=dict(horizon=16, down_sample_steps=1, shape=[10], rep="delta"), obs=obs))
        self.args = dict(manifest_paths=records, task_uids=["train/a", "train/b"], role="train",
            train_episode_uids=None, expected_train_demos=3, expected_val_demos=3,
            shape_meta=shape, sample_type="task", action_padding=True,
            dataset_name="synthetic", cache_dir=str(self.base / "no_cache"), use_cache=False,
            time_protocol="r1_post_action", causal_sidecar_manifest=str(sidecar), causal_sidecar_sha256=digest)
        self.dataset = self.module.CanonicalLiberoDataset(**self.args)
        self.addCleanup(self.dataset.replay_buffer.close)
        self.clocks = {}
        for uid, index in self.dataset.replay_buffer.causal_contract.episodes.items():
            t = self.raw[uid]["states"][:, 0].copy()
            self.clocks[uid] = ReviewedEpisodeClock(uid, digest, index.source["source_hash"], "a" * 64,
                t + .05, t, t + .05, np.ones(len(t), dtype=bool), np.ones(len(t), dtype=bool),
                np.zeros(len(t), dtype=bool))

    def adapter(self, dataset=None, **kwargs):
        return CanonicalJointBatchAdapter(dataset or self.dataset, clock_provider=self.clocks.__getitem__,
                                         model_version="synthetic-fixture-only", **kwargs)

    def batch(self, **kwargs):
        return self.adapter(**kwargs).build_batch("train/a::demo_0", [QueryStart("train/a::demo_1", 2)])

    def clock_provider(self, dataset=None, mutate=None):
        from tsbpp.canonical_clock_registry import build_clock_registry, ReviewedCanonicalClockProvider
        dataset = self.dataset if dataset is None else dataset
        registry = build_clock_registry(dataset.replay_buffer.causal_contract)
        if mutate is not None:
            mutate(registry)
        path = self.base / 'clock_registry.json'
        payload = json.dumps(registry, allow_nan=False).encode('ascii')
        path.write_bytes(payload)
        return ReviewedCanonicalClockProvider(dataset, registry_path=path,
            registry_sha256=hashlib.sha256(payload).hexdigest()), registry

    def test_clock_registry_reads_bound_clock_preserves_R1_masks_and_real_terminal(self):
        provider, registry = self.clock_provider()
        self.assertEqual(registry['role_counts'], {'train': 6, 'val': 6})
        self.assertFalse(registry['semantic_labels_generated'])
        clock = provider('train/a::demo_0')
        np.testing.assert_array_equal(clock.action_time, self.raw['train/a::demo_0']['states'][:, 0])
        np.testing.assert_array_equal(clock.obs_time, clock.action_time + .05)
        self.assertFalse(clock.imitation_valid[0])
        self.assertTrue(clock.imitation_valid[1:].all())
        adapter = CanonicalJointBatchAdapter(self.dataset, clock_provider=provider, model_version='registry-fixture')
        batch = adapter.build_batch('train/a::demo_0', [QueryStart('train/a::demo_1', 2)])
        self.assertEqual(float(batch['prompt']['terminal_time']), float(clock.obs_time[-1]))
        self.assertEqual(len(batch['steps']), 4)

    def test_clock_provider_validation_role_pickle_and_source_receipt_binding(self):
        dataset = self.dataset.get_validation_dataset()
        self.addCleanup(dataset.replay_buffer.close)
        provider, _ = self.clock_provider(dataset)
        restored = pickle.loads(pickle.dumps(provider))
        self.addCleanup(restored.dataset.replay_buffer.close)
        left, right = provider('train/a::demo_7'), restored('train/a::demo_7')
        np.testing.assert_array_equal(left.obs_time, right.obs_time)
        self.assertEqual(left.receipt_sha256, right.receipt_sha256)
        with self.assertRaisesRegex(ValueError, 'selected dataset role'):
            provider('train/a::demo_0')

    def test_clock_registry_refuses_digest_contract_coverage_and_clock_drift(self):
        from tsbpp.canonical_clock_registry import ReviewedCanonicalClockProvider
        provider, _ = self.clock_provider()
        with self.assertRaisesRegex(ValueError, 'registry changed'):
            ReviewedCanonicalClockProvider(self.dataset, registry_path=self.base / 'clock_registry.json',
                                           registry_sha256='f' * 64)
        with self.assertRaisesRegex(ValueError, 'dataset contract'):
            self.clock_provider(mutate=lambda registry: registry.update(time_contract_sha256='f' * 64))
        def remove_row(registry):
            del registry['entries']['train/a::demo_0']
            registry['episode_count'] -= 1
            registry['role_counts']['train'] -= 1
        with self.assertRaisesRegex(ValueError, 'episode coverage'):
            self.clock_provider(mutate=remove_row)
        provider, _ = self.clock_provider(mutate=lambda registry:
            registry['entries']['train/a::demo_0'].update(clock_sha256='f' * 64))
        with self.assertRaisesRegex(ValueError, 'control clock differs'):
            provider('train/a::demo_0')

    def test_clock_registry_rejects_nonfinite_irregular_and_reset_clocks(self):
        from tsbpp.canonical_clock_registry import _read_clock
        from tsbpp.hdf5_replay import EpisodeRef
        path = self.base / 'invalid_clock.hdf5'
        for times in ([0., .05, float('nan')], [0., .04, .10], [0., .05, 0.]):
            with h5py.File(path, 'w') as handle:
                handle.create_dataset('data/demo_0/states', data=np.array(times)[:, None])
            ref = EpisodeRef(str(path), 'invalid', 'demo_0', 'invalid::demo_0', 'train', 3)
            with self.assertRaisesRegex(ValueError, '20Hz control clock'):
                _read_clock(ref)

    def test_joint_epoch_batches_preserve_native_quotas_and_causal_pairing(self):
        from behavior_prompting.train_network.dataset.batched_dataset import BatchedByTaskDataset
        config = dict(batch_size=2, shuffle=False, drop_last=False, num_workers=0)
        native = BatchedByTaskDataset(self.dataset, config, self.dataset.shape_meta, True)
        joint = JointBatchedByTaskDataset(self.adapter(), config, balanced=True)
        self.assertEqual(joint.dataset_index_to_task_name, native.dataset_index_to_task_name)
        self.assertEqual(len(joint), len(native))
        task_uids = set()
        for index in range(len(joint)):
            batch = joint[index]
            task_uids.add(batch['adapter_diagnostics']['task_uid'])
            self.assertNotIn(batch['prompt_uid'], batch['query_uids'])
            self.assertTrue(all(uid.split('::')[0] == batch['prompt_uid'].split('::')[0]
                                for uid in batch['query_uids']))
            self.assertEqual(batch['adapter_diagnostics']['role'], 'train')
            self.assertEqual(len(batch['steps']), 4)
            self.assertEqual(batch['steps'][0]['action'].shape, (2, 16, 10))
            self.assertIs(take_single_joint_batch([batch]), batch)
        self.assertEqual(task_uids, {'train/a', 'train/b'})
        with self.assertRaisesRegex(ValueError, 'batch_size=1'):
            take_single_joint_batch([batch, batch])

    def test_joint_epoch_rng_is_repeatable_and_native_masks_require_refresh(self):
        joint = JointBatchedByTaskDataset(self.adapter(), dict(batch_size=3, drop_last=False), balanced=False)
        torch.manual_seed(271)
        first = joint[0]
        torch.manual_seed(271)
        second = joint[0]
        self.assertEqual(first['prompt_uid'], second['prompt_uid'])
        self.assertEqual(first['query_uids'], second['query_uids'])
        self.assertEqual(first['sampling'], second['sampling'])
        self.dataset.sampler.mask[0] = False
        with self.assertRaisesRegex(ValueError, 'epoch selection changed'):
            joint[0]

    def test_joint_epoch_rejects_single_episode_prompt_and_short_drop_last_pool(self):
        arguments = {**self.args, 'task_uids': ['train/a'], 'train_episode_uids': ['train/a::demo_0'],
                     'expected_train_demos': 1}
        dataset = self.module.CanonicalLiberoDataset(**arguments)
        self.addCleanup(dataset.replay_buffer.close)
        with self.assertRaisesRegex(ValueError, 'insufficient different-UID'):
            JointBatchedByTaskDataset(self.adapter(dataset), dict(batch_size=2, drop_last=True), balanced=True)

    def test_joint_validation_batches_keep_the_validation_role(self):
        dataset = self.dataset.get_validation_dataset()
        self.addCleanup(dataset.replay_buffer.close)
        joint = JointBatchedByTaskDataset(self.adapter(dataset), dict(batch_size=2, drop_last=False), balanced=False)
        for index in range(len(joint)):
            batch = joint[index]
            self.assertEqual(batch['adapter_diagnostics']['role'], 'val')
            self.assertNotIn(batch['prompt_uid'], batch['query_uids'])
            self.assertTrue(all(uid.endswith(('demo_7', 'demo_8', 'demo_9'))
                                for uid in (batch['prompt_uid'], *batch['query_uids'])))

    def pair_provider(self, dataset):
        from tsbpp.prompt_pair_supervision import ReviewedPromptPairManifest
        rows = []
        contract = dataset.replay_buffer.causal_contract
        first, second, query = (0, 1, 2) if dataset.role == 'train' else (7, 8, 9)
        for task in ('train/a', 'train/b'):
            a, b, q = (f'{task}::demo_{index}' for index in (first, second, query))
            for index in contract.episodes[q].obs_source_index:
                rows.append(dict(schema='tsbpp-prompt-pair-1', prompt_uids=[a, b],
                    prompt_source_sha256=[contract.episodes[u].source['canonical_sha256_recorded'] for u in (a, b)],
                    query_uid=q, query_source_sha256=contract.episodes[q].source['canonical_sha256_recorded'],
                    observation_index=int(index), observation_time=float(self.clocks[q].obs_time[index]),
                    prompt_a_window=[float(self.clocks[a].obs_time[0]), float(self.clocks[a].obs_time[-1])],
                    prompt_b_window=[float(self.clocks[b].obs_time[0]), float(self.clocks[b].obs_time[-1])],
                    role_compatible=True, process_compatible=True, condition_compatible=True, confidence=.5,
                    time_audit_sha256=contract.sha256,
                    split='train' if dataset.role == 'train' else 'validation', label_source='weak_obs',
                    approval_id='synthetic-pair-only'))
        path = self.base / f'{dataset.role}_pair_map.jsonl'
        path.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='ascii')
        return ReviewedPromptPairManifest(path, hashlib.sha256(path.read_bytes()).hexdigest(), 'synthetic-pair-only')

    def test_actual_pair_adapter_loads_complete_alternate_and_reserves_two_train_UIDs(self):
        from unittest.mock import patch
        provider = self.pair_provider(self.dataset)
        adapter = self.adapter(pair_provider=provider)
        batch = adapter.build_batch('train/a::demo_0', [QueryStart('train/a::demo_2', 2)],
                                    paired_prompt_uid='train/a::demo_1')
        self.assertEqual(batch['paired_prompt_uid'], 'train/a::demo_1')
        self.assertEqual(batch['pair_supervision'].confidence.tolist(), [[.5]] * 4)
        self.assertEqual(int(batch['paired_prompt']['action_valid'].sum()), 7)
        joint = JointBatchedByTaskDataset(adapter, dict(batch_size=2, drop_last=True), balanced=True)
        with patch('torch.randint', return_value=torch.tensor([0])):
            sampled = joint[0]
        self.assertIn('pair_supervision', sampled)
        self.assertEqual(len(sampled['query_uids']), 2)
        excluded = {sampled['prompt_uid'], sampled['paired_prompt_uid']}
        self.assertFalse(excluded.intersection(sampled['query_uids']))
        self.assertEqual(set(sampled['sampling']['prompt_uids_excluded_from_queries']), excluded)

    def test_pair_request_cannot_mutate_independent_adapter_source_receipts(self):
        provider = self.pair_provider(self.dataset)
        owner = self

        class MutationCounterexample:
            candidate_prompt_uids = provider.candidate_prompt_uids
            choose_prompt_uid = provider.choose_prompt_uid

            def __call__(self, request):
                with owner.assertRaises(TypeError):
                    request.source_sha256['train/a::demo_0'] = '0' * 64
                return provider(request)

        batch = self.adapter(pair_provider=MutationCounterexample()).build_batch(
            'train/a::demo_0', [QueryStart('train/a::demo_2', 2)], paired_prompt_uid='train/a::demo_1')
        expected = self.dataset.replay_buffer.causal_contract.episodes['train/a::demo_0'].source['canonical_sha256_recorded']
        self.assertEqual(batch['adapter_diagnostics']['prompt_source_sha256'], expected)

    def test_paired_validation_preserves_each_query_and_support_independent_of_batch_size(self):
        dataset = self.dataset.get_validation_dataset()
        self.addCleanup(dataset.replay_buffer.close)
        adapter = self.adapter(dataset, pair_provider=self.pair_provider(dataset))
        results = []
        for size in (1, 5):
            grouped = JointValidationDataset(adapter, batch_size=size, seed=39)
            seen, support = [], {}
            for index in range(len(grouped)):
                batch = grouped[index]
                positions = batch['sampling']['native_query_indices']
                seen.extend(positions)
                pair = batch.get('pair_supervision')
                for column, position in enumerate(positions):
                    support[position] = (None if pair is None else batch['paired_prompt_uid'],
                                         0. if pair is None else float(pair.confidence[:, column].sum()))
            self.assertEqual(sorted(seen), list(range(len(dataset.sampler.indices))))
            self.assertEqual(len(seen), len(set(seen)))
            results.append(support)
        self.assertEqual(results[0], results[1])
        self.assertTrue(any(value[1] > 0 for value in results[0].values()))

    def test_deterministic_validation_covers_each_native_query_and_exact_R1_pair_once(self):
        dataset = self.dataset.get_validation_dataset()
        self.addCleanup(dataset.replay_buffer.close)
        adapter = self.adapter(dataset)
        grouped = JointValidationDataset(adapter, batch_size=3, seed=39)
        expected = self.module._distinct_episode_prompt_indices(dataset.sampler, role='val', seed=39)
        refs = dataset.replay_buffer.episodes
        seen = []
        for batch_index in range(len(grouped)):
            batch = grouped[batch_index]
            positions = batch['sampling']['native_query_indices']
            self.assertLessEqual(len(positions), 3)
            self.assertEqual(batch['adapter_diagnostics']['role'], 'val')
            for position, query_uid in zip(positions, batch['query_uids']):
                self.assertEqual(batch['prompt_uid'], refs[int(expected[position])].episode_uid)
                self.assertEqual(query_uid, refs[int(dataset.sampler.indices[position, 1])].episode_uid)
                self.assertNotEqual(batch['prompt_uid'], query_uid)
            seen.extend(positions)
        self.assertEqual(sorted(seen), list(range(len(dataset.sampler.indices))))
        self.assertEqual(len(set(seen)), len(seen))

    def test_native_capped_validation_subset_keeps_exact_queries_and_prompt_assignments(self):
        from types import SimpleNamespace
        from torch.utils.data import Subset
        from tsbpp.joint_workspace import JointTrainPolicyWorkspace
        dataset = self.dataset.get_validation_dataset()
        self.addCleanup(dataset.replay_buffer.close)
        selected = np.asarray([len(dataset) - 1, 0, 5, 8], dtype=np.int64)
        workspace = SimpleNamespace(epoch=0, _adapter=self.adapter)
        cfg = SimpleNamespace(val_dataloader=SimpleNamespace(batch_size=3))
        grouped, settings = JointTrainPolicyWorkspace.make_validation_batch_dataset(
            workspace, cfg, Subset(dataset, selected), dict(batch_size=3, shuffle=True, drop_last=True))
        expected = self.module._distinct_episode_prompt_indices(dataset.sampler, role='val',
                                                              seed=int(dataset.sampler_kwargs['seed']))
        seen = []
        for index in range(len(grouped)):
            batch = grouped[index]
            positions = batch['sampling']['native_query_indices']
            seen.extend(positions)
            for position in positions:
                self.assertEqual(batch['prompt_uid'], dataset.replay_buffer.episodes[
                    int(expected[position])].episode_uid)
            self.assertEqual(batch['adapter_diagnostics']['role'], 'val')
        self.assertEqual(sorted(seen), sorted(selected.tolist()))
        self.assertEqual(len(set(seen)), len(selected))
        self.assertFalse(settings['drop_last'])
        self.assertFalse(settings['shuffle'])

    def test_epoch_refresh_requires_new_training_and_validation_batches(self):
        training = JointBatchedByTaskDataset(self.adapter(), dict(batch_size=2, drop_last=False), balanced=True)
        validation = self.dataset.get_validation_dataset()
        self.addCleanup(validation.replay_buffer.close)
        grouped = JointValidationDataset(self.adapter(validation), batch_size=3, seed=0)
        self.dataset.shuffle_data_ordering(seed=1)
        validation.shuffle_data_ordering(seed=1)
        with self.assertRaisesRegex(ValueError, 'epoch selection changed'):
            training[0]
        with self.assertRaisesRegex(ValueError, 'epoch selection changed'):
            grouped[0]
        new_train = JointBatchedByTaskDataset(self.adapter(), dict(batch_size=2, drop_last=False), balanced=True)
        new_val = JointValidationDataset(self.adapter(validation), batch_size=3, seed=1)
        self.assertEqual(len(new_train), len(training))
        self.assertEqual(new_train[0]['adapter_diagnostics']['role'], 'train')
        self.assertEqual(new_val[0]['adapter_diagnostics']['role'], 'val')

    def test_joint_batch_pickling_and_spawned_reader_keep_causal_identity(self):
        from torch.utils.data import DataLoader, Subset
        joint = JointBatchedByTaskDataset(self.adapter(), dict(batch_size=1, drop_last=False), balanced=True)
        restored = pickle.loads(pickle.dumps(joint))
        self.addCleanup(restored.dataset.replay_buffer.close)
        self.assertEqual(restored.dataset_index_to_task_name, joint.dataset_index_to_task_name)
        loader = DataLoader(Subset(restored, [0]), batch_size=1, num_workers=1,
                            multiprocessing_context='spawn', persistent_workers=False,
                            collate_fn=summarize_joint_worker_batch)
        values = list(loader)
        self.assertEqual(len(values), 1)
        result = values[0]
        self.assertEqual(result['role'], 'train')
        self.assertNotIn(result['prompt_uid'], result['query_uids'])
        self.assertTrue(result['prompt_uid'].startswith('train/a::'))
        self.assertEqual(result['action_shapes'], [(1, 16, 10)] * 4)
        self.assertGreater(result['valid_action_targets'], 0)

    def test_actual_native_chunks_contiguous_unroll_and_unknown_quality(self):
        result = self.batch()
        from behavior_prompting.train_network.model.common.rotation_transformer import RotationTransformer
        from tsbpp.hdf5_replay import _native_lowdim_values
        expected = _native_lowdim_values("action", self.raw["train/a::demo_1"]["actions"],
                    RotationTransformer(from_rep="axis_angle", to_rep="rotation_6d"))
        self.assertEqual(result["query_uids"], ("train/a::demo_1",))
        self.assertEqual(len(result["steps"]), 4)
        for u, step in enumerate(result["steps"]):
            self.assertEqual(step["meta"]["observation_index"].tolist(), [2 + u])
            self.assertEqual(step["meta"]["action_index"].tolist(), [3 + u])
            self.assertEqual(step["action"].shape, (1, 16, 10))
            mask = step["action_valid"][0]
            torch.testing.assert_close(step["action"][0, mask], torch.from_numpy(expected[3 + u:]))
            torch.testing.assert_close(step["obs"]["ee_pos"][0, -1],
                                       torch.from_numpy(self.raw["train/a::demo_1"]["obs/ee_pos"][2 + u]))
            self.assertFalse((step["history"]["history_action_source_index"] >= 3 + u).any())
        self.assertFalse(result["observation_quality"].any())
        self.assertFalse(result["history_sufficient"].any())
        self.assertFalse(result["adapter_diagnostics"]["quality_known"].any())
        self.assertFalse(result["adapter_diagnostics"]["formal_ready"])
        self.assertEqual(result["supervision"], [None] * 4)
        self.assertFalse((self.base / "no_cache").exists())

    def test_prompt_full_20hz_actions_1hz_frames_and_real_independent_endpoint(self):
        result = self.batch()
        prompt = result["prompt"]
        self.assertEqual(prompt["actions"].shape, (3, 20, 10))
        self.assertEqual(prompt["action_valid"].sum(-1).tolist(), [20, 20, 4])
        self.assertEqual(result["adapter_diagnostics"]["prompt_raw_obs_indices"], [0, 20, 40])
        torch.testing.assert_close(prompt["chunk_obs"]["agentview_rgb"][:, 0, 0, 0],
                                   torch.tensor([0., 20., 40.]) / 255)
        self.assertAlmostEqual(float(prompt["terminal_obs"]["agentview_rgb"][0, 0, 0]), 44 / 255)
        self.assertAlmostEqual(float(prompt["terminal_time"]), 2.25)
        self.assertEqual(result["adapter_diagnostics"]["prompt_terminal_raw_obs_index"], 44)
        torch.testing.assert_close(prompt["action_times"][prompt["action_valid"]],
                                   torch.arange(1, 45, dtype=torch.float64) * .05)
        self.assertTrue(torch.isnan(prompt["action_times"][~prompt["action_valid"]]).all())
        self.assertEqual(set(prompt), {"chunk_obs", "actions", "action_valid", "chunk_valid", "obs_times",
                                      "action_times", "terminal_obs", "terminal_time"})

    def test_tail_and_reset_mask_without_borrowing_last_frame_as_future(self):
        result = self.adapter().build_batch("train/a::demo_0", [QueryStart("train/a::demo_1", 5)])
        self.assertEqual([bool(s["meta"]["query_valid"][0]) for s in result["steps"]], [True, True, False, False])
        for step in result["steps"][2:]:
            self.assertFalse(step["action_valid"].any())
            self.assertFalse(step["action"].any())
            self.assertLessEqual(int(step["meta"]["current_obs_source_index"].max()), 6)
            self.assertFalse(step["history"]["history_pair_valid"].any())
        uid = "train/a::demo_1"
        self.clocks[uid].manual_reset[4] = True
        result = self.batch()
        self.assertEqual([bool(s["meta"]["query_valid"][0]) for s in result["steps"]], [True, True, False, False])
        self.assertEqual(result["steps"][0]["action_valid"].sum().item(), 2)

    def test_uid_task_role_masks_ec_and_native_query_padding_are_not_relaxed(self):
        adapter = self.adapter()
        for uid in ("train/a::demo_0", "train/a::demo_7", "train/b::demo_1", "test/c::demo_0"):
            with self.subTest(uid=uid), self.assertRaises(ValueError):
                adapter.build_batch("train/a::demo_0", [QueryStart(uid, 0)])
        self.dataset.sampler.mask[1] = False
        with self.assertRaisesRegex(ValueError, "permitted task"):
            self.batch()
        self.dataset.sampler.mask[1] = True
        self.dataset.replay_buffer.meta["is_task_error_correction"] = np.array([True, False, False] * 2)
        with self.assertRaisesRegex(ValueError, "error-correction"):
            self.batch()
        self.dataset.replay_buffer.meta.pop("is_task_error_correction")
        indices = self.dataset.sampler.indices
        self.dataset.sampler.indices = indices[~((indices[:, 1] == 1) & (indices[:, 0] == 3))]
        with self.assertRaisesRegex(ValueError, "continuous unroll"):
            self.batch()

    def test_source_clock_contract_rejects_post_action_query_and_wrong_uid(self):
        uid = "train/a::demo_1"
        original = self.clocks[uid]
        for modified in (replace(original, episode_uid="other"),
                         replace(original, time_contract_sha256="b" * 64),
                         replace(original, obs_time=original.obs_time + .05),
                         replace(original, action_time=original.action_time + .05)):
            self.clocks[uid] = modified
            with self.assertRaises(ValueError):
                self.batch()
        self.clocks[uid] = original

    def test_quality_provider_only_observes_its_causal_query_and_distinguishes_measured_zero(self):
        seen = []
        def quality(request):
            seen.append(request)
            self.assertNotIn("action", request.history)
            self.assertTrue((request.history["history_obs_source_index"] <= request.observation_index).all())
            self.assertTrue((request.history["history_action_source_index"] <= request.observation_index).all())
            # Provider mutation cannot change the model batch; only copies are exposed.
            request.current_obs["ee_pos"].fill_(999)
            return ReviewedQueryQuality(request.episode_uid, request.observation_index,
                request.time_contract_sha256, "c" * 64, 0., False)
        result = self.batch(quality_provider=quality)
        self.assertEqual(len(seen), 4)
        self.assertTrue(result["adapter_diagnostics"]["quality_known"].all())
        self.assertFalse(result["observation_quality"].any())
        self.assertLess(float(result["steps"][0]["obs"]["ee_pos"].max()), 999)
        self.assertFalse(result["adapter_diagnostics"]["formal_ready"])

    def test_unbound_quality_and_reset_prompt_fail_instead_of_becoming_labels(self):
        def bad_quality(request):
            return ReviewedQueryQuality(request.episode_uid, request.observation_index + 1,
                request.time_contract_sha256, "c" * 64, 1., True)
        with self.assertRaisesRegex(ValueError, "current-query evidence"):
            self.batch(quality_provider=bad_quality)
        self.clocks["train/a::demo_0"].manual_reset[10] = True
        with self.assertRaisesRegex(ValueError, "Complete prompt"):
            self.batch()

    def test_future_action_mutation_changes_only_target_not_current_or_history(self):
        # Rebuild independent fixtures/contracts after changing one future command.
        first = self.batch()
        uid = "train/a::demo_1"
        ref = next(r for r in self.dataset.replay_buffer.episodes if r.episode_uid == uid)
        self.dataset.replay_buffer.close()
        with h5py.File(ref.path, "r+") as handle:
            handle[f"data/{ref.demo_key}/actions"][7, :3] = [7., 8., 9.]
        # Old pinned contract must reject changed source, not silently read it.
        with self.assertRaisesRegex(ValueError, "Canonical source changed"):
            self.batch()
        path, digest = fixture_bundle(self.base / "time_revision", episode_refs_from_manifests(self.records), mixed=True)
        dataset = self.module.CanonicalLiberoDataset(**(self.args | dict(causal_sidecar_manifest=str(path),
                                                                       causal_sidecar_sha256=digest)))
        self.addCleanup(dataset.replay_buffer.close)
        for key, clock in self.clocks.items():
            record = dataset.replay_buffer.causal_contract.episodes[key]
            self.clocks[key] = replace(clock, time_contract_sha256=digest, source_manifest_sha256=record.source["source_hash"])
        second = self.adapter(dataset).build_batch("train/a::demo_0", [QueryStart(uid, 2)])
        for old, new in zip(first["steps"], second["steps"]):
            for key in old["obs"]:
                torch.testing.assert_close(old["obs"][key], new["obs"][key], rtol=0, atol=0)
                torch.testing.assert_close(old["history"]["history_obs"][key], new["history"]["history_obs"][key], rtol=0, atol=0)
            torch.testing.assert_close(old["history"]["history_action_exec"], new["history"]["history_action_exec"], rtol=0, atol=0)
            self.assertFalse(torch.equal(old["action"], new["action"]))

    def test_execution_and_imitation_masks_remain_distinct_and_val_stays_val(self):
        uid = "train/a::demo_1"
        self.clocks[uid].imitation_valid[:] = False
        result = self.batch()
        self.assertFalse(any(s["action_valid"].any() for s in result["steps"]))
        self.assertTrue(result["steps"][0]["history"]["history_action_valid"].any())
        val = self.dataset.get_validation_dataset()
        self.addCleanup(val.replay_buffer.close)
        batch = self.adapter(val).build_batch("train/a::demo_7", [QueryStart("train/a::demo_8", 1)])
        self.assertEqual(batch["adapter_diagnostics"]["role"], "val")
        with self.assertRaises(ValueError):
            self.adapter(val).build_batch("train/a::demo_7", [QueryStart("train/a::demo_1", 1)])

    def test_supervision_provider_receives_identity_and_past_window_not_network_or_hidden_state(self):
        seen = []
        def supervision(request):
            seen.append(request)
            self.assertEqual(request.role, "train")
            self.assertEqual(request.prompt_uid, "train/a::demo_0")
            self.assertEqual(request.query_uids, ("train/a::demo_1",))
            return None  # No synthetic completion labels invented by this test.
        result = self.batch(supervision_provider=supervision)
        self.assertEqual(len(seen), 4)
        self.assertEqual(seen[0].observation_indices, (2,))
        self.assertAlmostEqual(seen[0].query_windows[0][1], .15)
        self.assertEqual(result["supervision"], [None] * 4)

    def test_privileged_labels_require_explicit_diagnostic_mode(self):
        from tsbpp.structured_supervision import PrivilegedObservationProvenance, TrustedWindowSupervision
        def provider(request):
            provenance = PrivilegedObservationProvenance(request.prompt_uid, request.query_uids,
                "a" * 64, ("a" * 64,), "b" * 64, request.time_contract_sha256,
                "approved-P-fixture", "train", "obs_after_action",
                physical_reference_sha256="c" * 64, annotation_protocol_sha256="d" * 64,
                diagnostic_id="synthetic-contract-test")
            return TrustedWindowSupervision(provenance,
                torch.tensor(request.query_windows, dtype=torch.float64), torch.empty(0, 2), torch.empty(0),
                torch.empty(0, 2), torch.empty(0), torch.empty(1, 0), torch.zeros(1),
                torch.empty(1, 0), torch.empty(1, 0), torch.empty(0, 2), torch.empty(0), torch.empty(0),
                transition_state_pairs=torch.empty(0, 2, dtype=torch.long))
        with self.assertRaisesRegex(ValueError, "binding mismatch"):
            self.batch(supervision_provider=provider)
        result = self.batch(supervision_provider=provider, supervision_mode="privileged_diagnostic")
        self.assertEqual(result["adapter_diagnostics"]["supervision_mode"], "privileged_diagnostic")
        self.assertFalse(result["adapter_diagnostics"]["quality_known"].any())
        self.assertTrue(all(item is not None for item in result["supervision"]))


if __name__ == "__main__":
    unittest.main()
