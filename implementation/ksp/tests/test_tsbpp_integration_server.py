"""Server-only round trips of the opt-in KSP data hooks (skip without h5py/torch/BPP/LIBERO).

Tiny canonical HDF5 fixtures from implementation/tests (no simulation, no model):
natural-only views unchanged; EC query-only / prompt-only prompt-only in R0 and R1
(generated time sidecar via MultiCausalReplayContract); weighted prompt choice in the
R1 shared-prompt batching; the (B, horizon) action_feasible key; natural-only normalizer.

Run: cd implementation/ksp/tests && python -m pytest -q test_tsbpp_integration_server.py
(PYTHONPATH must contain implementation, tools, the BPP checkout, LIBERO, robomimic).
"""
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import sys
import unittest

import numpy as np

_TESTS = Path(__file__).resolve().parents[2] / "tests"


def _available():
    for name in ("h5py", "torch", "omegaconf", "behavior_prompting", "libero"):
        try:
            if importlib.util.find_spec(name) is None:
                return False
        except (ImportError, ValueError):
            return False
    return _TESTS.is_dir()


HAVE_SERVER = _available()
if HAVE_SERVER:
    sys.path.insert(0, str(_TESTS))
    import h5py
    import torch
    from torch.utils.data import DataLoader
    import test_canonical_libero_hooks as fixtures
    import test_causal_replay as causal_fixtures
    from behavior_prompting.train_network.utils.prompt_util import collate_prompts
    from tsbpp.hdf5_replay import episode_refs_from_manifests


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


GENERATED_META = {"is_task_error_correction", "is_episode_error_correction", "is_task_prompt_only"}
NEW_DEFAULTS = dict(generated_manifest_paths=None, generated_train_episode_uids=None, extra_causal_sidecars=None,
                    prompt_only_prompt_prob=None, feasibility_sidecar_manifest=None,
                    feasibility_sidecar_sha256=None, normalizer_episodes="all")


@unittest.skipUnless(HAVE_SERVER, "server-only: needs h5py, torch, omegaconf, BPP and LIBERO")
class KspIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.CanonicalHookTests.setUpClass()
        cls.addClassCleanup(fixtures.CanonicalHookTests.tearDownClass)
        cls.module = fixtures.CanonicalHookTests.module
        cls.batching = importlib.import_module("tsbpp.cross_episode_batching")

    def setUp(self):
        fixtures.CanonicalHookTests.setUp(self)
        # A second validation demo so strict (different-UID) validation pairs exist.
        fixtures.CanonicalHookTests.add_demo(self, self.records[0], 8, "val")
        self.args["expected_val_demos"] = 2
        self.natural_refs = episode_refs_from_manifests(self.records)
        self.ec = self.write_generated("ec", ["ec_p1_grasp_slip", "ec_p3_transport_drop"])
        self.b2 = self.write_generated("b2", ["b2_detour", "b2_detour"], action_offset=100.0)
        self.generated = [self.ec["pin"], self.b2["pin"]]

    def assert_nested_equal(self, a, b):
        fixtures.CanonicalHookTests.assert_nested_equal(self, a, b)

    # ------------------------------------------------------------------ fixtures

    def write_generated(self, mode, kinds, action_offset=0.0):
        natural = self.records[0]
        task = natural["task_uid"]
        path = self.base / "ksp_generated" / mode / "suite_a.hdf5"
        path.parent.mkdir(parents=True)
        episodes = []
        with h5py.File(natural["canonical_path"], "r") as src, h5py.File(path, "w") as dst:
            data = dst.create_group("data")
            for i, kind in enumerate(kinds):
                key = f"demo_{(200000 if kind == 'b2_detour' else 100000) + i}"
                src.copy(src["data/demo_0"], data, name=key)
                data[key]["actions"][:, :3] = data[key]["actions"][:, :3] + action_offset
                episodes.append({"demo_key": key, "episode_uid": f"{task}::{key}", "role": "train", "length": 6,
                                 "is_task_error_correction": kind.startswith("ec"),
                                 "prompt_only": kind == "b2_detour", "ksp_data_kind": kind})
        record = dict(status="success", verified=True, canonical_published=True, ksp_generated=True,
                      split="train", task_uid=task, language=natural["language"], canonical_path=str(path),
                      canonical={"path": str(path), "sha256": sha(path)}, episodes=episodes)
        manifest = Path(str(path) + ".manifest.json")
        manifest.write_text(json.dumps(record))
        from ksp.datagen.generated_time_contract import write_generated_time_bundle
        items = [dict(e, task_uid=task, canonical_path=str(path), manifest_path=str(manifest)) for e in episodes]
        write_generated_time_bundle(items, self.base / f"time_{mode}")
        time_manifest = self.base / f"time_{mode}" / "manifest.json"
        return {"pin": {"path": str(manifest), "sha256": sha(manifest)}, "episodes": episodes,
                "time": {"manifest": str(time_manifest), "sha256": sha(time_manifest)}}

    def r1_args(self, generated=True):
        path, digest = causal_fixtures.fixture_bundle(self.base / f"natural_time_{generated}", self.natural_refs,
                                                      mixed=True)
        args = dict(time_protocol="r1_post_action", causal_sidecar_manifest=str(path), causal_sidecar_sha256=digest)
        if generated:
            args["extra_causal_sidecars"] = [self.ec["time"], self.b2["time"]]
        return args

    def dataset(self, cls=None, **changes):
        cls = cls or self.module.CanonicalLiberoDataset
        dataset = cls(**(self.args | changes))
        self.addCleanup(dataset.replay_buffer.close)
        return dataset

    def views(self, **changes):
        query = self.dataset(self.batching.BatchPairedCanonicalDataset, **changes)
        prompt = self.dataset(self.batching.BatchPairedCanonicalDataset,
                              **(changes | dict(only_prompt=True, replay_buffer=query.replay_buffer,
                                                training_split_info=query.get_training_split_info())))
        with self.batching.shared_prompt_batch_scope():
            query.set_ignore_prompt(True)
        return query, prompt

    def batched(self, query, prompt, cls=None):
        cls = cls or self.batching.CrossEpisodeBatchedByTaskDataset
        config = dict(batch_size=4, num_workers=0, pin_memory=False, persistent_workers=False, drop_last=False)
        return cls(query, config, self.shape, True, prompt)

    def flags(self, replay):
        uids = list(replay.meta["episode_uids"])
        ec = {e["episode_uid"] for e in self.ec["episodes"]}
        po = {e["episode_uid"] for e in self.b2["episodes"]}
        return np.array([u in ec for u in uids]), np.array([u in po for u in uids])

    def assert_pools(self, dataset, strict=True):
        sampler, replay = dataset.sampler, dataset.replay_buffer
        ec, po = self.flags(replay)
        np.testing.assert_array_equal(replay.is_task_error_correction, ec)
        np.testing.assert_array_equal(replay.meta["is_task_prompt_only"], po)
        query_tasks = sampler.indices[:, 2].astype(np.int64)
        self.assertFalse(po[query_tasks].any())                      # prompt-only: never a query
        self.assertTrue(ec[query_tasks].any())                       # EC: queries
        self.assertFalse(ec[sampler.prompt_indices].any())           # EC: never a prompt
        if strict:
            fixtures.CanonicalHookTests.assert_distinct_pairs(self, dataset)
        return po[sampler.prompt_indices]

    # ------------------------------------------------------------------ tests

    def test_natural_only_views_are_unchanged(self):
        self.shape.use_prompting = True
        for extra in ({}, self.r1_args(generated=False)):
            for strict in (False, True):
                base = self.dataset(strict_distinct_episode=strict, seed=5, **extra)
                explicit = self.dataset(strict_distinct_episode=strict, seed=5, **extra, **NEW_DEFAULTS)
                self.assertFalse(GENERATED_META & set(base.replay_buffer.meta))
                self.assertIsNone(base.replay_buffer.is_task_error_correction)
                np.testing.assert_array_equal(base.sampler.indices, explicit.sampler.indices)
                np.testing.assert_array_equal(base.sampler.prompt_indices, explicit.sampler.prompt_indices)
                for seed in (3, 4):
                    base.shuffle_data_ordering(seed)
                    explicit.shuffle_data_ordering(seed)
                    np.testing.assert_array_equal(base.sampler.prompt_indices, explicit.sampler.prompt_indices)
                first = next(iter(DataLoader(base, batch_size=3, shuffle=False, collate_fn=collate_prompts)))
                second = next(iter(DataLoader(explicit, batch_size=3, shuffle=False, collate_fn=collate_prompts)))
                self.assert_nested_equal(first, second)
                self.assertNotIn("action_feasible", first)
        query, prompt = self.views()
        batches = self.batched(query, prompt)
        self.assertEqual(batches._prompt_weights, {})
        torch.manual_seed(9)
        expected = [torch.randint(0, len(batches._plans[name][2]), (1,)).item() for name in batches._plans]
        torch.manual_seed(9)
        self.assertEqual([batches._choose_prompt(name) for name in batches._plans], expected)

    def test_ec_and_prompt_only_pools_r0_and_r1(self):
        self.shape.use_prompting = True
        for extra in ({}, self.r1_args()):
            for strict in (True, False):
                dataset = self.dataset(strict_distinct_episode=strict, generated_manifest_paths=self.generated,
                                       seed=1, **extra)
                self.assertEqual(dataset.replay_buffer.n_episodes, 6)  # 2 natural + 2 EC + 2 B2
                prompt_only_seen = self.assert_pools(dataset, strict)
                for seed in range(2, 8):
                    dataset.shuffle_data_ordering(seed)
                    prompt_only_seen = prompt_only_seen | self.assert_pools(dataset, strict).any()
                self.assertTrue(np.any(prompt_only_seen))            # prompt-only segments do serve as prompts
                # Upstream: EC segments use action_padding_error_correction (False): no padded windows.
                ec, _ = self.flags(dataset.replay_buffer)
                horizon = self.shape.action.horizon
                rows = dataset.sampler.indices[:, 2].astype(np.int64)
                for task in np.flatnonzero(ec):
                    self.assertEqual((rows == task).sum(), dataset.replay_buffer.task_lengths[task] - horizon + 1)
                validation = dataset.get_validation_dataset()
                self.addCleanup(validation.replay_buffer.close)
                self.assertFalse(GENERATED_META & set(validation.replay_buffer.meta))
        with self.assertRaisesRegex(ValueError, "expected 3 train"):
            self.dataset(generated_manifest_paths=self.generated, expected_train_demos=3)
        subset = self.dataset(generated_manifest_paths=self.generated,
                              generated_train_episode_uids=[self.ec["episodes"][0]["episode_uid"]])
        self.assertEqual(subset.replay_buffer.n_episodes, 3)
        self.assertNotIn("is_task_prompt_only", subset.replay_buffer.meta)
        with self.assertRaisesRegex(ValueError, "causal sidecar"):
            self.dataset(generated_manifest_paths=self.generated, **self.r1_args(generated=False))

    def test_shared_prompt_batching_weights_and_subclass_guard(self):
        self.shape.use_prompting = True
        for extra in ({}, self.r1_args()):
            for probability, expected_share in ((None, 0.5), (0.8, 0.8)):
                query, prompt = self.views(generated_manifest_paths=self.generated,
                                           prompt_only_prompt_prob=probability, **extra)
                batches = self.batched(query, prompt)
                (task_name,) = batches._plans
                prompt_tasks = batches._prompt_indices[batches._plans[task_name][2]]
                ec, po = self.flags(query.replay_buffer)
                self.assertFalse(ec[prompt_tasks].any())
                self.assertEqual(po[prompt_tasks].sum(), 2)
                self.assertEqual(task_name in batches._prompt_weights, probability is not None)
                torch.manual_seed(2)
                draws = np.array([batches._choose_prompt(task_name) for _ in range(4000)])
                share = po[prompt_tasks[draws]].mean()  # 2 natural + 2 B2 candidates: uniform gives 0.5
                self.assertLess(abs(share - expected_share), 0.03)
                torch.manual_seed(3)
                for index in range(len(batches)):
                    batch = batches[index]
                    q_tasks = batch["metadata"]["task_idx"].numpy()
                    p_task = batch["obs"]["prompt"]["metadata"]["task_indices"].item()
                    self.assertFalse(po[q_tasks].any())
                    self.assertFalse(ec[p_task])
                    p_uid = query.replay_buffer.meta["episode_uids"][p_task]
                    self.assertTrue((query.replay_buffer.meta["episode_uids"][q_tasks] != p_uid).all())

        class CopiedGetitem(self.batching.CrossEpisodeBatchedByTaskDataset):
            def __getitem__(self, idx):
                return super().__getitem__(idx)

        query, prompt = self.views(generated_manifest_paths=self.generated, prompt_only_prompt_prob=0.5)
        with self.assertRaisesRegex(ValueError, "supports_weighted_prompt_choice"):
            self.batched(query, prompt, CopiedGetitem)
        CopiedGetitem.supports_weighted_prompt_choice = True
        self.batched(query, prompt, CopiedGetitem)
        plain_query, plain_prompt = self.views(generated_manifest_paths=self.generated)
        CopiedGetitem.supports_weighted_prompt_choice = False
        self.batched(plain_query, plain_prompt, CopiedGetitem)  # no weighting configured: allowed

    def write_feasibility(self, refs):
        from ksp.datagen.envelope import demo_summary
        from ksp.datagen.feasibility_sidecar import write_feasibility_sidecar
        rows = []
        for ref in refs:
            ok = np.arange(ref.length) % 2 == 0  # raw action k feasible iff k even
            ones = np.ones(ref.length, bool)
            zeros = np.zeros(ref.length)
            labels = dict(action_feasible=ok, dpos_ok=ok, drot_ok=ones, box_ok=ones, commanded_dpos_m=zeros,
                          commanded_drot_rad=zeros, achieved_dpos_m=zeros, achieved_drot_rad=zeros)
            rows.append(dict(episode_uid=ref.episode_uid, task_uid=ref.task_uid, role=ref.role, length=ref.length,
                             canonical_path=ref.path, canonical_sha256=sha(ref.path), labels=labels,
                             summary=demo_summary(labels)))
        write_feasibility_sidecar(self.base / "feasibility", rows, envelope={}, provenance={})
        path = self.base / "feasibility" / "manifest.json"
        return dict(feasibility_sidecar_manifest=str(path), feasibility_sidecar_sha256=sha(path))

    def assert_feasibility_matches_actions(self, batch):
        mask, action = batch["action_feasible"], batch["action"]
        self.assertEqual(mask.dtype, torch.float32)
        self.assertEqual(tuple(mask.shape), tuple(action.shape[:2]))
        # Fixture x positions are 3k/100 + even/100 (k = raw index), so parity of round(100 x) is parity of k;
        # this also holds for R1 (raw act_source_index) and for repeated end padding.
        expected = (torch.round(action[..., 0] * 100).long() % 2 == 0).float()
        torch.testing.assert_close(mask, expected, rtol=0, atol=0)

    def test_action_feasible_batch_key_r0_and_r1(self):
        generated = episode_refs_from_manifests([json.loads(Path(p["path"]).read_text()) for p in self.generated])
        feasibility = self.write_feasibility([r for r in self.natural_refs if r.role != "test"] + list(generated))
        for extra in ({}, self.r1_args()):
            dataset = self.dataset(generated_manifest_paths=self.generated, **feasibility, **extra)
            batch = next(iter(DataLoader(dataset, batch_size=len(dataset), shuffle=False)))
            self.assert_feasibility_matches_actions(batch)
            self.assertEqual(batch["action_feasible"].shape, (len(dataset), self.shape.action.horizon))
            self.assertTrue((batch["action_feasible"] == 0).any())
            validation = dataset.get_validation_dataset()
            self.addCleanup(validation.replay_buffer.close)
            self.assert_feasibility_matches_actions(next(iter(DataLoader(validation, batch_size=4))))
            self.shape.use_prompting = True
            query, prompt = self.views(generated_manifest_paths=self.generated, **feasibility, **extra)
            batches = self.batched(query, prompt)
            torch.manual_seed(4)
            for index in range(len(batches)):
                self.assert_feasibility_matches_actions(batches[index])
            self.assertNotIn("action_feasible", prompt[0])
            self.shape.use_prompting = False

    def test_normalizer_episodes_natural_excludes_generated(self):
        natural = self.dataset().get_normalizer().state_dict()
        everything = self.dataset(generated_manifest_paths=self.generated).get_normalizer().state_dict()
        restricted = self.dataset(generated_manifest_paths=self.generated,
                                  normalizer_episodes="natural").get_normalizer().state_dict()
        self.assertEqual(set(natural), set(restricted))
        for key, value in natural.items():
            torch.testing.assert_close(value, restricted[key], rtol=0, atol=0)
        self.assertTrue(any(not torch.equal(value, everything[key]) for key, value in natural.items()))
        val = self.dataset(role="val", generated_manifest_paths=self.generated, normalizer_episodes="natural")
        for key, value in val.get_normalizer().state_dict().items():
            torch.testing.assert_close(value, natural[key], rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "normalizer_episodes"):
            self.dataset(normalizer_episodes="generated")


if __name__ == "__main__":
    unittest.main()
