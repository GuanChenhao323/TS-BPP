"""CPU synthetic source/descriptor tests; no download or pretrained-quality claim."""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(_root), str(_root / "implementation")]

import copy
import hashlib
import json
import os
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np

import tools.data.extract_weak_window_features as frontend


def write_json(path, value):
    path.write_text(json.dumps(value))
    return frontend.sha256_file(path)


class FakeVision:
    output_dim = 3
    provenance = {"kind": "synthetic_test_only"}

    def __init__(self):
        self.calls = []

    def __call__(self, raw, camera):
        self.calls.append((camera, len(raw)))
        # Distinct camera content yields distinct visual descriptors.
        return np.stack((np.ones(len(raw)), raw[:, 0, 0, 0], raw[:, -1, 0, 1]), axis=1)


def fixture(root, length=9):
    source, manifest_path = root / "source.hdf5", root / "source.manifest.json"
    arrays = {}
    with h5py.File(source, "x") as file:
        demo = file.create_group("data/demo_3")
        for index, camera in enumerate(frontend.CAMERAS):
            rgb = np.zeros((length, 5, 6, 3), dtype=np.uint8)
            rgb[:, 0, 0, 0] = np.arange(length) + index * 10
            rgb[:, -1, 0, 1] = np.arange(length) * 2 + index
            demo.create_dataset("obs/" + camera, data=rgb)
        for key in frontend.PROPRIO:
            demo.create_dataset("obs/" + key, data=np.arange(length * 3, dtype=np.float64).reshape(length, 3))
        demo.create_dataset("actions", data=np.zeros((length, 7), dtype=np.float64))
        # Privileged labels/states have poison values. They must never be read.
        for key in ("states", "robot_states", "rewards", "dones"):
            demo.create_dataset(key, data=np.full((length, 4), np.nan))
        def receipt(name, obj):
            if isinstance(obj, h5py.Dataset):
                value = obj[:]
                sha = hashlib.sha256(np.ascontiguousarray(value).view(np.uint8)).hexdigest()
                arrays["/data/demo_3/" + name] = {"shape": list(value.shape), "dtype": str(value.dtype),
                    "source_sha256": sha, "canonical_sha256": sha, "bitwise_verified": True}
        demo.visititems(receipt)
    episode = {"episode_uid": "fixed_task::demo_3", "demo_key": "demo_3", "role": "train", "length": length}
    canonical_sha = frontend.sha256_file(source)
    manifest = {"status": "success", "verified": True, "canonical_published": True, "split": "train",
                "task_uid": "fixed_task", "canonical_path": str(source), "canonical": {"sha256": canonical_sha},
                "episodes": [episode], "arrays": arrays}
    manifest_sha = write_json(manifest_path, manifest)
    task = {"task_uid": "fixed_task", "split": "train", "canonical_path": str(source),
            "manifest_path": str(manifest_path), "manifest_sha256": manifest_sha,
            "canonical_sha256_recorded": canonical_sha, "episodes": [episode]}
    plan_path = root / "plan.json"
    plan_sha = write_json(plan_path, {"tasks": [task]})
    indices = root / "indices.npz"
    obs = np.arange(length - 1)
    np.savez(indices, obs_source_index=obs, act_source_index=obs + 1, history_end_index=obs,
             action_has_stored_pre_obs=np.arange(length) > 0, terminal_obs_source_index=length - 1)
    entry = {"source_uid": episode["episode_uid"], "task_uid": task["task_uid"], "split": "train",
             "raw_length": length, "source_path": str(source), "source_hash": manifest_sha,
             "source_hash_kind": "published_manifest_sha256", "source_stat": frontend.source_stat(source),
             "manifest_path": str(manifest_path), "canonical_sha256_recorded": canonical_sha,
             "time_convention": "obs_after_action", "effect_labels_generated": False,
             "arrays_path": indices.name, "arrays_sha256": frontend.sha256_file(indices)}
    entries_path = root / "episodes.jsonl"
    entries_path.write_text(json.dumps(entry) + "\n")
    time_path = root / "time.json"
    time_sha = write_json(time_path, {"schema_version": "tsbpp-causal-time-indices-1", "status": "complete",
             "episodes_jsonl": entries_path.name, "episodes_jsonl_sha256": frontend.sha256_file(entries_path), "episode_count": 1})
    return plan_path, plan_sha, time_path, time_sha


class WindowFrontendTests(unittest.TestCase):
    def test_patch_regions_are_disjoint_exhaustive_and_keep_spatial_order(self):
        import torch
        bounds = frontend.patch_grid_bounds((14, 14), (4, 4))
        coverage = np.zeros((14, 14), dtype=int)
        for r0, r1, c0, c1 in bounds:
            coverage[r0:r1, c0:c1] += 1
        np.testing.assert_array_equal(coverage, 1)
        self.assertEqual(bounds[0], [0, 3, 0, 3])
        self.assertEqual(bounds[1], [0, 3, 3, 7])
        self.assertEqual(bounds[-1], [10, 14, 10, 14])
        # A spatial ramp distinguishes row-major pooling from CLS/global mean.
        patches = torch.arange(196, dtype=torch.float32).reshape(1, 196, 1)
        tokens = torch.cat((torch.full((1, 1, 1), -999.), patches), dim=1)
        actual = frontend.patch_grid_descriptor(tokens, (14, 14), (4, 4))
        expected = torch.tensor([[15., 18.5, 22., 25.5, 64., 67.5, 71., 74.5,
                                  113., 116.5, 120., 123.5, 162., 165.5, 169., 172.5]])
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        swapped = tokens.clone()
        swapped[:, 1:] = patches.flip(1)
        self.assertEqual(tokens[:, 1:].mean().item(), swapped[:, 1:].mean().item())
        self.assertFalse(torch.equal(actual, frontend.patch_grid_descriptor(swapped, (14, 14), (4, 4))))
        # Changing global CLS cannot change patch descriptors.
        swapped[:, 1:] = patches
        swapped[:, :1] = 999.
        torch.testing.assert_close(actual, frontend.patch_grid_descriptor(swapped, (14, 14), (4, 4)))
        torch.testing.assert_close(frontend.patch_grid_descriptor(tokens, (14, 14), (14, 14)), patches.flatten(1))

    def test_patch_grid_invalid_layout_or_missing_tokens_reject(self):
        import torch
        for grid in ((15, 4), (4, 15), (0, 4), (True, 4), (4.0, 4), (4,), None):
            with self.subTest(grid=grid), self.assertRaises(ValueError):
                frontend.patch_grid_bounds((14, 14), grid)
        for shape in ((2, 196, 8), (2, 198, 8), (2, 8), (2, 197, 0)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                frontend.patch_grid_descriptor(torch.zeros(shape), (14, 14), (4, 4))

    def test_patch_dimensions_roundtrip_and_respect_existing_memory_limit(self):
        class GridVision(FakeVision):
            output_dim = 3 * 16
            provenance = {"kind": "synthetic_patch_grid", "region_grid": [4, 4]}
            def __call__(self, raw, camera):
                return np.tile(super().__call__(raw, camera), (1, 16))

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            row = frontend.load_fixed_train_sources(*fixture(root))[0]
            encoder = GridVision()
            # Budget rejects by output_dim before reading/allocating first RGB.
            with self.assertRaisesRegex(ValueError, "budget"):
                frontend.extract_episode(row, encoder, max_feature_bytes=9 * encoder.output_dim * 4 - 1)
            self.assertEqual(encoder.calls, [])
            frames, receipts = frontend.extract_episode(row, encoder, batch_frames=2)
            np.testing.assert_allclose(np.linalg.norm(frames["vision/agentview_rgb"], axis=1), 1, atol=1e-7)
            out = root / "grid"
            out.mkdir()
            name = frontend.write_sequence(out, row, frames, receipts, encoder.provenance, 2, 2)
            sequence = frontend.load_window_sequence(out / name)
            self.assertEqual(sequence.features["vision/agentview_rgb"].shape, (3, 3, 48))
            self.assertIsNone(sequence.success_evidence)
            self.assertFalse(sequence.visibility.any())

    def test_window_means_change_and_absolute_intervals(self):
        frames = {"vision/a": np.arange(9, dtype=np.float32)[:, None],
                  "proprio/joint": np.zeros((9, 2), dtype=np.float32)}
        intervals, values, norms = frontend.window_descriptors(frames, radius=2, stride=3)
        np.testing.assert_array_equal(intervals, [[0, 3], [3, 6]])
        np.testing.assert_allclose(values["vision/a"][:, :, 0], [[.5, 2., 2.5], [3.5, 2., 5.5]])
        np.testing.assert_array_equal(values["proprio/joint"], 0)
        np.testing.assert_array_equal(norms["proprio/joint"], 0)
        short, _, _ = frontend.window_descriptors(frames, radius=5, stride=1)
        self.assertEqual(short.shape, (0, 2))

    def test_no_percentages_prefix_grid_is_stable(self):
        short = {"vision/a": np.arange(10, dtype=np.float32)[:, None]}
        long = {"vision/a": np.arange(40, dtype=np.float32)[:, None]}
        a, x, _ = frontend.window_descriptors(short, 2, 2)
        b, y, _ = frontend.window_descriptors(long, 2, 2)
        np.testing.assert_array_equal(a, b[:len(a)])
        np.testing.assert_array_equal(x["vision/a"], y["vision/a"][:len(a)])
        for radius, stride in ((0, 1), (1, 0), (True, 1), (1, 2.5)):
            with self.assertRaises(ValueError):
                frontend.window_descriptors(short, radius, stride)

    def test_streaming_checks_hashes_keeps_cameras_separate_and_never_reads_states(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            row = frontend.load_fixed_train_sources(*fixture(root))[0]
            source = Path(row["task"]["canonical_path"])
            before = frontend.source_stat(source), frontend.sha256_file(source)
            getitem, accessed = h5py.Dataset.__getitem__, []
            def observed_getitem(dataset, key):
                accessed.append((dataset.name, key))
                self.assertTrue(dataset.name.startswith("/data/demo_3/obs/"))
                self.assertIsInstance(key, slice)
                self.assertLessEqual(key.stop - key.start, 3)
                return getitem(dataset, key)
            encoder = FakeVision()
            with patch.object(h5py.Dataset, "__getitem__", observed_getitem):
                frames, receipts = frontend.extract_episode(row, encoder, batch_frames=3)
            self.assertEqual(len(accessed), 18)
            self.assertEqual(len(receipts), 6)
            self.assertEqual(len(encoder.calls), 6)
            self.assertFalse(np.array_equal(frames["vision/agentview_rgb"], frames["vision/eye_in_hand_rgb"]))
            np.testing.assert_allclose(np.linalg.norm(frames["vision/agentview_rgb"], axis=1), 1, atol=1e-7)
            self.assertEqual(before, (frontend.source_stat(source), frontend.sha256_file(source)))
            self.assertTrue(row["source_group_id"].startswith("actions_robot_proprio:"))

    def test_batch_partition_does_not_change_descriptors(self):
        with tempfile.TemporaryDirectory() as temp:
            row = frontend.load_fixed_train_sources(*fixture(Path(temp)))[0]
            a, _ = frontend.extract_episode(row, FakeVision(), batch_frames=2)
            b, _ = frontend.extract_episode(row, FakeVision(), batch_frames=7)
            for key in a:
                np.testing.assert_array_equal(a[key], b[key])

    def test_npz_roundtrip_preserves_unknown_and_scales_are_not_independent_sources(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            row = frontend.load_fixed_train_sources(*fixture(root))[0]
            encoder = FakeVision()
            frames, receipts = frontend.extract_episode(row, encoder)
            out = root / "features"
            out.mkdir()
            metadata = frontend.write_sequence(out, row, frames, receipts, encoder.provenance, 2, 2)
            sequence = frontend.load_window_sequence(out / metadata)
            self.assertIsNone(sequence.success_evidence)
            self.assertFalse(sequence.visibility.any())
            self.assertEqual(sequence.split, "train")
            meta = json.loads((out / metadata).read_text())
            self.assertEqual(meta["visibility_status"], "unreviewed")
            self.assertFalse(meta["completion_labels_generated"])
            another = frontend.write_sequence(out, row, frames, receipts, encoder.provenance, 3, 2)
            other = frontend.load_window_sequence(out / another)
            self.assertEqual(other.source_group_id, sequence.source_group_id)
            self.assertEqual(other.realization_uid, sequence.realization_uid)
            self.assertNotEqual(other.feature_source_id, sequence.feature_source_id)
            with self.assertRaises(FileExistsError):
                frontend.write_sequence(out, row, frames, receipts, encoder.provenance, 2, 2)
            arrays = out / meta["arrays_path"]
            arrays.write_bytes(arrays.read_bytes() + b"corrupted")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                frontend.load_window_sequence(out / metadata)

    def test_test_val_roles_bad_sha_and_duplicate_uids_reject(self):
        with tempfile.TemporaryDirectory() as temp:
            paths = fixture(Path(temp))
            plan_path, _, time_path, time_sha = paths
            original = json.loads(plan_path.read_text())
            for change in ("test", "val", "duplicate", "task_test"):
                plan = copy.deepcopy(original)
                if change == "duplicate":
                    plan["tasks"][0]["episodes"] *= 2
                elif change == "task_test":
                    plan["tasks"][0]["split"] = "test"
                else:
                    plan["tasks"][0]["episodes"][0]["role"] = change
                sha = write_json(plan_path, plan)
                with self.subTest(change=change), self.assertRaises(ValueError):
                    frontend.load_fixed_train_sources(plan_path, sha, time_path, time_sha)
            with self.assertRaisesRegex(ValueError, "SHA256"):
                frontend.load_fixed_train_sources(plan_path, "0" * 64, time_path, time_sha)

    def test_missing_source_fingerprint_stays_unsupported(self):
        with tempfile.TemporaryDirectory() as temp:
            paths = fixture(Path(temp))
            plan_path, _, time_path, _ = paths
            plan = json.loads(plan_path.read_text())
            task = plan["tasks"][0]
            manifest_path = Path(task["manifest_path"])
            manifest = json.loads(manifest_path.read_text())
            del manifest["arrays"]["/data/demo_3/actions"]
            task["manifest_sha256"] = write_json(manifest_path, manifest)
            entries_path = time_path.parent / "episodes.jsonl"
            entry = json.loads(entries_path.read_text())
            entry["source_hash"] = task["manifest_sha256"]
            entries_path.write_text(json.dumps(entry) + "\n")
            timing = json.loads(time_path.read_text())
            timing["episodes_jsonl_sha256"] = frontend.sha256_file(entries_path)
            row = frontend.load_fixed_train_sources(plan_path, write_json(plan_path, plan), time_path, write_json(time_path, timing))[0]
            self.assertIsNone(row["source_group_id"])
            self.assertIsNone(row["independence_evidence_id"])

    def test_source_mutation_memory_budget_and_nonfinite_descriptors(self):
        with tempfile.TemporaryDirectory() as temp:
            row = frontend.load_fixed_train_sources(*fixture(Path(temp)))[0]
            with self.assertRaisesRegex(ValueError, "budget"):
                frontend.extract_episode(row, FakeVision(), max_feature_bytes=1)
            source = row["task"]["canonical_path"]
            with h5py.File(source, "r+") as file:
                file["data/demo_3/obs/ee_pos"][0, 0] = 123.
            with self.assertRaisesRegex(ValueError, "changed"):
                frontend.extract_episode(row, FakeVision())
            row["timing"]["source_stat"] = frontend.source_stat(source)
            with self.assertRaisesRegex(ValueError, "SHA256"):
                frontend.extract_episode(row, FakeVision())
        frames = {"vision/a": np.array([[1., 2.], [1., np.nan], [3., 4.], [4., 5.]], dtype=np.float32)}
        _, values, _ = frontend.window_descriptors(frames, 2, 1)
        self.assertTrue(np.isnan(values["vision/a"]).any())


class NativePreprocessingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(2)
        cls.temp = tempfile.TemporaryDirectory()
        root = Path(cls.temp.name)
        # Local fixture only; native import is prevented from creating ~/.libero.
        (root / "config.yaml").write_text("\n".join(f"{key}: {root}" for key in
            ("benchmark_root", "bddl_files", "init_states", "datasets", "assets")))
        cls.env = patch.dict(os.environ, {"LIBERO_CONFIG_PATH": str(root)})
        cls.env.start()
        cls.bpp_root = Path(os.environ.get('BPP_ROOT', Path(__file__).resolve().parents[4] / 'BPP'))

    @classmethod
    def tearDownClass(cls):
        import torch
        cls.env.stop()
        cls.temp.cleanup()
        torch.set_num_threads(cls.threads)

    def test_native_config_preprocessing_and_cls_parity_on_tiny_random_backbone(self):
        import torch
        import timm
        from omegaconf import OmegaConf
        from behavior_prompting.train_network.common.augmentation import ImageAugmentation
        from behavior_prompting.train_network.model.vision.transformer_obs_encoder import TransformerObsEncoder
        convert, provenance = frontend.native_preprocessing(self.bpp_root)
        from behavior_prompting.train_network.dataset.libero_replay_image_dataset import _receding_rgb_numpy_thwc_to_float_chw
        shape = {"obs": {key: {"shape": [3, 224, 224], "type": "rgb"} for key in frontend.CAMERAS}}
        augment = ImageAugmentation(shape, OmegaConf.create([{"type": "CenterCrop", "ratio": .95}]))
        raw = np.random.default_rng(42).integers(0, 256, (2, 16, 17, 3), dtype=np.uint8)
        expected = augment.get_transform(frontend.CAMERAS[0])(torch.from_numpy(_receding_rgb_numpy_thwc_to_float_chw(raw)))
        torch.testing.assert_close(convert(raw, frontend.CAMERAS[0]), expected, rtol=0, atol=0)
        self.assertEqual(provenance["model_name"], frontend.MODEL_NAME)
        tiny = timm.create_model(frontend.MODEL_NAME, pretrained=False, global_pool="", num_classes=0,
                                 depth=1, embed_dim=32, num_heads=4).eval()
        checkpoint = Path(self.temp.name) / "synthetic_weights.not_a_checkpoint"
        checkpoint.write_bytes(b"Test stubs cached weight lookup; all model weights remain random.")
        with patch("huggingface_hub.try_to_load_from_cache", return_value=str(checkpoint)), \
             patch("timm.create_model", side_effect=lambda **kwargs: copy.deepcopy(tiny)) as factory:
            vision = frontend.NativeGenericVision(self.bpp_root)
            call = factory.call_args.kwargs
            self.assertTrue(call["pretrained"])
            self.assertEqual(call["pretrained_cfg_overlay"], {"file": str(checkpoint), "hf_hub_id": "", "url": ""})
            native = TransformerObsEncoder(shape, n_emb=32, pretrained=True, frozen=True,
                feature_aggregation="cls", share_rgb_model=True, use_vision_norm=True,
                concat_time_dimension=False, eval_image_transforms=augment).eval()
        images = torch.from_numpy(_receding_rgb_numpy_thwc_to_float_chw(raw))
        with torch.inference_mode():
            encoded, _ = native({key: images[:, None] for key in frontend.CAMERAS})
        actual = vision(raw, frontend.CAMERAS[0])
        np.testing.assert_allclose(actual, encoded[:, 0, 0].numpy(), atol=1e-6, rtol=1e-6)
        self.assertTrue(all(not parameter.requires_grad for parameter in vision.model.parameters()))
        self.assertFalse(vision.model.training)
        self.assertEqual(vision.provenance["preprocessing"]["normalization"]["mean"], list(native.model_normalization_transform.mean))
        self.assertEqual(vision.provenance["preprocessing"]["normalization"]["std"], list(native.model_normalization_transform.std))

    def test_missing_cached_generic_weights_never_constructs_model(self):
        with patch("huggingface_hub.try_to_load_from_cache", return_value=None), patch("timm.create_model") as factory:
            with self.assertRaisesRegex(FileNotFoundError, "downloads are disabled"):
                frontend.NativeGenericVision(self.bpp_root)
            factory.assert_not_called()

    def test_real_random_timm_patch_readout_and_unchanged_cls_contract(self):
        import torch
        import timm
        torch.manual_seed(0)
        tiny = timm.create_model(frontend.MODEL_NAME, pretrained=False, global_pool="", num_classes=0,
                                 depth=1, embed_dim=32, num_heads=4).eval()
        checkpoint = Path(self.temp.name) / "patch_test.random_not_pretrained"
        checkpoint.write_bytes(b"No real checkpoint loaded: CPU random timm implementation parity only.")
        with patch("huggingface_hub.try_to_load_from_cache", return_value=str(checkpoint)), \
             patch("timm.create_model", side_effect=lambda **kwargs: copy.deepcopy(tiny)):
            default = frontend.NativeGenericVision(self.bpp_root)
            explicit = frontend.NativeGenericVision(self.bpp_root, descriptor="cls")
            grid = frontend.NativeGenericVision(self.bpp_root, descriptor="patch_grid")
            other = frontend.NativeGenericVision(self.bpp_root, descriptor="patch_grid", region_grid=(7, 7))
        self.assertEqual(default.provenance, explicit.provenance)
        self.assertNotIn("patch_descriptor", default.provenance["preprocessing"])
        self.assertEqual(set(default.provenance["preprocessing"]),
                         {"source_files", "raw_conversion", "eval_transforms", "model_name",
                          "feature_aggregation", "normalization", "descriptor"})
        self.assertNotEqual(frontend.digest(default.provenance), frontend.digest(grid.provenance))
        self.assertNotEqual(frontend.digest(grid.provenance), frontend.digest(other.provenance))
        protocol = grid.provenance["preprocessing"]["patch_descriptor"]
        self.assertEqual(protocol["patch_grid"], [14, 14])
        self.assertEqual(protocol["output_dim"], 16 * 32)
        self.assertFalse(protocol["cls_included"])
        self.assertEqual(protocol["source_sha256"]["extract_weak_window_features.py"],
                         frontend.sha256_file(frontend.__file__))
        raw = np.random.default_rng(3).integers(0, 256, (2, 23, 17, 3), dtype=np.uint8)
        camera = frontend.CAMERAS[0]
        with torch.inference_mode():
            images = default.normalize(default.convert(raw, camera))
            # Exercise real timm forward(), including post-feature norm/head.
            tokens = default.model(images)
            via_head = default.model.forward_head(default.model.forward_features(images))
        self.assertEqual(tokens.shape, (2, 197, 32))
        torch.testing.assert_close(tokens, via_head, rtol=0, atol=0)
        np.testing.assert_allclose(default(raw, camera), tokens[:, 0].numpy(), rtol=0, atol=0)
        np.testing.assert_allclose(explicit(raw, camera), default(raw, camera), rtol=0, atol=0)
        patches = tokens[:, 1:].reshape(2, 14, 14, 32)
        expected = torch.stack([patches[:, r0:r1, c0:c1].mean(dim=(1, 2))
                                for r0, r1, c0, c1 in protocol["region_bounds"]], dim=1).flatten(1)
        np.testing.assert_allclose(grid(raw, camera), expected.numpy(), rtol=0, atol=0)
        self.assertEqual(grid(raw, camera).shape, (2, 512))
        self.assertTrue(all(not p.requires_grad for p in grid.model.parameters()))

    def test_patch_mode_rejects_unsupported_backbone_layout(self):
        import timm
        tiny = timm.create_model(frontend.MODEL_NAME, pretrained=False, global_pool="", num_classes=0,
                                 depth=1, embed_dim=32, num_heads=4).eval()
        checkpoint = Path(self.temp.name) / "invalid_layout.random_not_pretrained"
        checkpoint.write_bytes(b"synthetic")
        for attr, value in (("global_pool", "avg"), ("num_prefix_tokens", 2),
                            ("num_classes", 10), ("dynamic_img_size", True)):
            model = copy.deepcopy(tiny)
            setattr(model, attr, value)
            with self.subTest(attr=attr), \
                 patch("huggingface_hub.try_to_load_from_cache", return_value=str(checkpoint)), \
                 patch("timm.create_model", return_value=model), self.assertRaisesRegex(ValueError, "native fixed"):
                frontend.NativeGenericVision(self.bpp_root, descriptor="patch_grid")


if __name__ == "__main__":
    unittest.main()
