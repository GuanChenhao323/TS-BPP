"""R1 index/normalizer/native-sampler parity over tiny compressed HDF5 files."""

import ast
import hashlib
import json
from numbers import Integral
from pathlib import Path
import pickle
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader

import test_canonical_libero_hooks as dataset_fixtures
import test_hdf5_replay as replay_fixtures
from behavior_prompting.common.replay_buffer import ReplayBuffer
from behavior_prompting.train_network.common.sampler import SequenceSampler
from behavior_prompting.train_network.utils.prompt_util import collate_prompts
from tsbpp.causal_replay import CausalReplayContract, SCHEMA_VERSION
from tsbpp.hdf5_replay import Hdf5ReplayView, episode_refs_from_manifests


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def original_post_action_indices(length):
    # Exercise the existing authoritative definition without importing its CLI
    # orchestration dependencies or duplicating the mapping in fixture code.
    path = Path(__file__).resolve().parents[2] / "tools/data/causal_time_sidecar.py"
    node = next(n for n in ast.parse(path.read_text()).body
                if isinstance(n, ast.FunctionDef) and n.name == "post_action_indices")
    scope = {"np": np, "Integral": Integral}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)
    return scope["post_action_indices"](length)


def fixture_bundle(base, refs, *, only_uids=None, mixed=False):
    base.mkdir()
    manifests = {}
    for ref in refs:
        if ref.task_uid in manifests:
            continue
        related = [e for e in refs if e.task_uid == ref.task_uid]
        path = base / (hashlib.sha256(ref.task_uid.encode()).hexdigest()[:12] + ".source.json")
        record = dict(status="success", verified=True, canonical_published=True, task_uid=ref.task_uid,
                      canonical_path=ref.path, canonical={"path": ref.path, "sha256": sha(ref.path)},
                      episodes=[dict(episode_uid=e.episode_uid, demo_key=e.demo_key, role=e.role,
                                     length=e.length) for e in related])
        path.write_text(json.dumps(record))
        manifests[ref.task_uid] = (path, record)
    entries = []
    for i, ref in enumerate(refs):
        if ref.role == "test" or (only_uids is not None and ref.episode_uid not in only_uids):
            continue
        npz = base / f"episode_{i}.npz"
        np.savez_compressed(npz, **original_post_action_indices(ref.length))
        path, record = manifests[ref.task_uid]
        stat = Path(ref.path).stat()
        entry = dict(source_uid=ref.episode_uid, task_uid=ref.task_uid, split=ref.role,
                     raw_length=ref.length, source_path=ref.path,
                     source_stat={"size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns},
                     source_hash=sha(path), source_hash_kind="published_manifest_sha256",
                     manifest_path=str(path), canonical_sha256_recorded=record["canonical"]["sha256"],
                     schema_version=SCHEMA_VERSION, time_convention="obs_after_action",
                     arrays_path=npz.name, arrays_sha256=sha(npz), query_count=ref.length - 1,
                     terminal_obs_source_index=ref.length - 1, terminal_action_source_index=None,
                     terminal_success=None, effect_labels_generated=False, imitation_quality_verified=False)
        if mixed:
            entry.update(role=ref.role, evidence_suite_sha256=("a" if ref.role == "train" else "b") * 64)
        entries.append(entry)
    jsonl = base / "episodes.jsonl"
    jsonl.write_text("".join(json.dumps(entry) + "\n" for entry in entries))
    manifest = dict(schema_version=SCHEMA_VERSION, status="complete", episode_count=len(entries),
                    query_count=sum(e["query_count"] for e in entries), episodes_jsonl=jsonl.name,
                    episodes_jsonl_sha256=sha(jsonl))
    manifest.update({"evidence_suite_sha256s": ["a" * 64, "b" * 64]} if mixed else
                    {"evidence_suite_sha256": "a" * 64})
    path = base / "manifest.json"
    path.write_text(json.dumps(manifest))
    return path, sha(path)


class CausalReplayTests(unittest.TestCase):
    def setUp(self):
        replay_fixtures.Hdf5ReplayTests.setUp(self)
        path, digest = fixture_bundle(self.base / "sidecar", self.refs)
        self.contract = CausalReplayContract(path, expected_sha256=digest)

    def causal(self, **kwargs):
        view = Hdf5ReplayView(self.refs, roles=("train",), time_protocol="r1_post_action",
                              causal_contract=self.contract, max_open_files=1, **kwargs)
        self.addCleanup(view.close)
        return view

    def test_physical_length_preserved_and_every_virtual_key_has_correct_offset(self):
        view = self.causal(include_abs_actions=True)
        self.assertEqual([e.length for e in view.episodes], [2, 5])
        self.assertEqual(view.logical_episode_lengths.tolist(), [1, 4])
        self.assertEqual(view.episode_ends.tolist(), [1, 5])
        self.assertEqual(view.task_lengths.tolist(), [1, 4])
        self.assertEqual(view.get_task_to_episode_idxs().tolist(), [0, 1])
        for key in view.keys():
            expected = []
            for ref in view.episodes:
                raw = self.view.select(roles=(ref.role,), task_uids=(ref.task_uid,))
                self.addCleanup(raw.close)
                expected.append(raw[key][1:] if key in {"action", "abs_action"} else raw[key][:-1])
            np.testing.assert_array_equal(view[key][:], np.concatenate(expected))
        physical_before = tuple(self.refs)
        child = view.select(roles=("train",), task_uids=("suite/b",))
        self.addCleanup(child.close)
        self.assertEqual(child.n_steps, 4)
        self.assertEqual(child.time_protocol, "r1_post_action")
        self.assertEqual(tuple(self.refs), physical_before)

    def test_rgb_fancy_indices_pickle_and_terminal_never_enter_query_axis(self):
        view = self.causal()
        expected = np.concatenate([self.raw[e.episode_uid]["obs/agentview_rgb"][:-1] for e in view.episodes])
        np.testing.assert_array_equal(view["agentview_rgb"][[4, 0, -1, 1, 0]], expected[[4, 0, -1, 1, 0]])
        restored = pickle.loads(pickle.dumps(view))
        self.addCleanup(restored.close)
        self.assertEqual(len(restored._pool.handles), 0)
        np.testing.assert_array_equal(restored["agentview_rgb"][:], expected)
        for ref in view.episodes:
            endpoint = view.get_terminal_observation(ref.episode_uid)
            self.assertEqual(endpoint.obs_source_index, ref.length - 1)
            self.assertIsNone(endpoint.action_source_index)
            self.assertIsNone(endpoint.success)
            np.testing.assert_array_equal(endpoint.obs["agentview_rgb"], self.raw[ref.episode_uid]["obs/agentview_rgb"][-1])
            mapping = view.get_causal_indices(ref.episode_uid)
            self.assertEqual(mapping.act_source_index[-1], ref.length - 1)
            self.assertEqual(mapping.obs_source_index[-1], ref.length - 2)
            self.assertFalse(mapping.action_has_stored_pre_obs[0])
        with self.assertRaises(KeyError):
            view.get_terminal_observation("unselected::uid")

    def test_native_query_sampler_no_cross_episode_future_and_padding_parity(self):
        view = self.causal()
        shape = {"use_prompting": False, "action": {"horizon": 3, "down_sample_steps": 1},
                 "obs": {key: {"type": "rgb" if key in view.rgb_keys else "low_dim",
                               "horizon": 2, "down_sample_steps": 1} for key in (*view.rgb_keys, *view.lowdim_keys)}}
        mask = np.ones(view.n_tasks, dtype=bool)
        sampler = SequenceSampler(shape, view, mask, sample_type="task", action_padding=True)
        self.assertEqual(len(sampler), 5)
        first = sampler.sample_sequence(0)
        np.testing.assert_array_equal(first["action"], np.repeat(view["action"][:1], 3, axis=0))
        np.testing.assert_array_equal(first["agentview_rgb"], np.repeat(view["agentview_rgb"][:1], 2, axis=0))
        second_episode_start = sampler.sample_sequence(1)
        np.testing.assert_array_equal(second_episode_start["agentview_rgb"], np.repeat(view["agentview_rgb"][1:2], 2, axis=0))
        unpadded = SequenceSampler(shape, view, mask, sample_type="task", action_padding=False)
        self.assertEqual(len(unpadded), 2)
        self.assertTrue((unpadded.indices[:, 1] == 1).all())

    def test_tampering_unknown_uid_test_and_length_one_rejected_before_hdf5_open(self):
        with patch("tsbpp.hdf5_replay.h5py.File", side_effect=AssertionError("must reject before HDF5")):
            with self.assertRaisesRegex(ValueError, "no supervised pairs"):
                Hdf5ReplayView(self.refs, roles=("val",), task_uids=("suite/b",),
                               time_protocol="r1_post_action", causal_contract=self.contract)
            with self.assertRaisesRegex(ValueError, "no reviewed causal sidecar"):
                Hdf5ReplayView(self.refs, roles=("test",), time_protocol="r1_post_action", causal_contract=self.contract)
        manifest = Path(self.contract.manifest_path)
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            CausalReplayContract(manifest, expected_sha256="0" * 64)
        first = next(iter(self.contract.episodes.values())).source
        Path(first["manifest_path"]).write_text("{}")
        with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
            self.causal()

    def test_rehashed_but_wrong_npz_indices_are_still_rejected(self):
        manifest_path = Path(self.contract.manifest_path)
        base = manifest_path.parent
        jsonl = base / "episodes.jsonl"
        entries = [json.loads(line) for line in jsonl.read_text().splitlines()]
        path = base / entries[0]["arrays_path"]
        with np.load(path, allow_pickle=False) as stored:
            arrays = {key: stored[key] for key in stored.files}
        arrays["act_source_index"] = arrays["act_source_index"] + 1
        np.savez_compressed(path, **arrays)
        entries[0]["arrays_sha256"] = sha(path)
        jsonl.write_text("".join(json.dumps(entry) + "\n" for entry in entries))
        manifest = json.loads(manifest_path.read_text())
        manifest["episodes_jsonl_sha256"] = sha(jsonl)
        manifest_path.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "reviewed post-action index contract"):
            CausalReplayContract(manifest_path, expected_sha256=sha(manifest_path))


class CausalDatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        dataset_fixtures.CanonicalHookTests.setUpClass()
        cls.addClassCleanup(dataset_fixtures.CanonicalHookTests.tearDownClass)
        cls.module = dataset_fixtures.CanonicalHookTests.module

    def setUp(self):
        dataset_fixtures.CanonicalHookTests.setUp(self)
        self.refs = episode_refs_from_manifests(self.records)
        path, digest = fixture_bundle(self.base / "sidecar", self.refs, mixed=True)
        self.causal_args = dict(time_protocol="r1_post_action", causal_sidecar_manifest=str(path),
                                causal_sidecar_sha256=digest)

    dataset = dataset_fixtures.CanonicalHookTests.dataset
    assert_nested_equal = dataset_fixtures.CanonicalHookTests.assert_nested_equal

    def test_native_minibatch_normalizer_and_val_use_the_same_virtual_contract(self):
        dataset = self.dataset(**self.causal_args)
        val = dataset.get_validation_dataset()
        self.addCleanup(val.replay_buffer.close)
        self.assertEqual((len(dataset), len(val)), (10, 5))
        self.assertEqual(val.time_protocol, "r1_post_action")
        self.assertTrue(all(e.length == 6 for e in dataset.replay_buffer.episodes))
        eager = ReplayBuffer({"data": {k: v[:] for k, v in dataset.replay_buffer.items()},
                              "meta": dataset.replay_buffer.meta, "labels": {}})
        native = self.module.LiberoReplayImageDataset(shape_meta=self.shape, replay_buffer=eager,
                    sample_type="task", action_padding=True)
        actual = next(iter(DataLoader(dataset, batch_size=2, shuffle=False)))
        expected = next(iter(DataLoader(native, batch_size=2, shuffle=False)))
        self.assert_nested_equal(actual, expected)
        normalizer, val_normalizer = dataset.get_normalizer(), val.get_normalizer()
        for key, value in normalizer.state_dict().items():
            torch.testing.assert_close(value, val_normalizer.state_dict()[key], rtol=0, atol=0)
        self.assertAlmostEqual(float(normalizer["action"].get_input_stats()["min"][0].detach()), 10.03, places=5)
        self.assertAlmostEqual(float(normalizer["ee_pos"].get_input_stats()["max"][0].detach()), 11.12, places=5)
        self.assertFalse((self.base / "cache").exists())

    def test_native_prompt_chunker_shifts_actions_once_and_retains_terminal_separately(self):
        self.shape.use_prompting = True
        query = self.dataset(**self.causal_args, strict_distinct_episode=True)
        sample = query[0]
        prompt = sample["obs"]["prompt"]
        prompt_episode = prompt["metadata"]["episode_indices"].item()
        replay = query.replay_buffer
        index = replay.get_episode_slice(prompt_episode)
        raw_actions = replay["action"][index]
        self.assertEqual(prompt["action"].shape, (3, 2, 10))
        np.testing.assert_array_equal(prompt["action"].reshape(-1, 10)[:5], raw_actions)
        self.assertTrue((prompt["action"][-1, -1] == 0).all())
        terminal = replay.get_terminal_observation(replay.episodes[prompt_episode].episode_uid)
        self.assertEqual(terminal.obs_source_index, 5)
        self.assertNotIn("terminal_obs", sample["obs"])
        batch = next(iter(DataLoader(query, batch_size=2, collate_fn=collate_prompts)))
        self.assertEqual(batch["action"].shape, (2, 3, 10))

    def test_default_r0_unchanged_and_reuse_cannot_cross_time_protocols(self):
        r0 = self.dataset()
        self.assertEqual(len(r0), 12)
        self.assertEqual(r0.replay_buffer.episode_ends.tolist(), [6, 12])
        with self.assertRaisesRegex(ValueError, "time protocol"):
            self.dataset(**self.causal_args, replay_buffer=r0.replay_buffer)
        with self.assertRaisesRegex(ValueError, "explicitly selecting"):
            self.dataset(causal_sidecar_manifest=self.causal_args["causal_sidecar_manifest"])
        r1 = self.dataset(**self.causal_args)
        with self.assertRaisesRegex(ValueError, "time protocol"):
            self.dataset(replay_buffer=r1.replay_buffer)

    def test_r1_shared_batch_keeps_one_prompt_and_distinct_episodes(self):
        from tsbpp.cross_episode_batching import (BatchPairedCanonicalDataset,
            CrossEpisodeBatchedByTaskDataset, shared_prompt_batch_scope)
        self.shape.use_prompting = True
        query = BatchPairedCanonicalDataset(**(self.args | self.causal_args))
        self.addCleanup(query.replay_buffer.close)
        prompt = BatchPairedCanonicalDataset(**(self.args | self.causal_args | dict(
            only_prompt=True, replay_buffer=query.replay_buffer,
            training_split_info=query.get_training_split_info())))
        with shared_prompt_batch_scope():
            query.set_ignore_prompt(True)
        batches = CrossEpisodeBatchedByTaskDataset(query,
            dict(batch_size=2, num_workers=0, drop_last=False, collate_fn=collate_prompts),
            self.shape, True, prompt)
        torch.manual_seed(12)
        batch = batches[0]
        self.assertEqual(batch["obs"]["prompt"]["action"].shape, (1, 3, 2, 10))
        p = batch["obs"]["prompt"]["metadata"]["episode_indices"].item()
        self.assertTrue((batch["metadata"]["episode_idx"] != p).all())
        self.assertTrue(all(e.length == 6 for e in query.replay_buffer.episodes))
        self.assertEqual(query.replay_buffer.task_lengths.tolist(), [5, 5])

    def test_train_only_evidence_cannot_silently_enable_val_and_unselected_files_unread(self):
        uids = {e.episode_uid for e in self.refs if e.task_uid == "suite/a" and e.role == "train"}
        path, digest = fixture_bundle(self.base / "train_only", self.refs, only_uids=uids)
        for record in self.records[1:]:
            Path(record["canonical_path"]).unlink()
        dataset = self.dataset(time_protocol="r1_post_action", causal_sidecar_manifest=str(path),
                               causal_sidecar_sha256=digest)
        with self.assertRaisesRegex(ValueError, "no reviewed causal sidecar"):
            dataset.get_validation_dataset()
        with patch("tsbpp.hdf5_replay.h5py.File", side_effect=AssertionError("normalizer should read only selected memory")):
            dataset.get_normalizer()


if __name__ == "__main__":
    unittest.main()
