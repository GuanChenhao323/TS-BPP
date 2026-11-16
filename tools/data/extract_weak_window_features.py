"""Frozen observation descriptors for a hash-bound selection of TRAIN episodes.

Offline W candidate frontend, not a boundary detector or completion labeler.
No policy checkpoint, simulator state, action payload, reward, or done is read.
The CLI uses only an already cached generic visual checkpoint and never downloads.
"""
from __future__ import annotations

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_root), str(_root / "implementation")]


import argparse
from datetime import datetime, timezone
import hashlib
import json
import os

import h5py
import numpy as np

from tools.audits.audit_canonical_duplicates import TIERS, digest, episode_fingerprint

SCHEMA = "tsbpp-weak-window-features-1"
CAMERAS = ("agentview_rgb", "eye_in_hand_rgb")
PROPRIO = ("ee_pos", "ee_ori", "gripper_states", "joint_states")
MODEL_NAME = "vit_base_patch16_clip_224.openai"


def sha256_file(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            result.update(block)
    return result.hexdigest()


def checked_json(path, expected_sha):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha:
        raise ValueError(f"JSON SHA256 mismatch: {path}")
    return json.loads(raw)


def bundle_path(parent, name):
    # Small array/JSON receipts must stay inside their published bundle.
    result = (parent / name).resolve()
    if Path(name).is_absolute() or result.parent != parent.resolve():
        raise ValueError("Bundle member must be a basename in the bundle directory")
    return result


def source_stat(path):
    stat = Path(path).stat()
    return {"size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def load_fixed_train_sources(plan_path, plan_sha, time_path, time_sha):
    """Bind fixed selection, canonical manifests and audited observation indices.

    No discovery, outcome-dependent selection, role fallback or time inference.
    The full HDF5 SHA is recorded, not reread here; selected observation arrays
    are independently hashed while streaming and checked against the converter.
    """
    plan = checked_json(plan_path, plan_sha)
    time_path = Path(time_path)
    temporal = checked_json(time_path, time_sha)
    if temporal.get("schema_version") != "tsbpp-causal-time-indices-1" or temporal.get("status") != "complete":
        raise ValueError("Require a completed audited time-index bundle")
    entries_path = bundle_path(time_path.parent, temporal["episodes_jsonl"])
    if sha256_file(entries_path) != temporal["episodes_jsonl_sha256"]:
        raise ValueError("Time-index JSONL SHA256 mismatch")
    entries = [json.loads(line) for line in entries_path.read_text().splitlines() if line.strip()]
    by_uid = {entry["source_uid"]: entry for entry in entries}
    if len(by_uid) != len(entries) or len(entries) != temporal["episode_count"]:
        raise ValueError("Duplicated or missing time-index entries")
    rows, seen = [], set()
    for task in plan["tasks"]:
        if task["split"] != "train":
            raise ValueError("Only fixed TRAIN task selection is allowed")
        manifest = checked_json(task["manifest_path"], task["manifest_sha256"])
        canonical = manifest.get("canonical", {})
        if (manifest.get("status") != "success" or manifest.get("verified") is not True
                or manifest.get("canonical_published") is not True or manifest.get("split") != "train"
                or manifest.get("task_uid") != task["task_uid"]
                or canonical.get("sha256") != task["canonical_sha256_recorded"]
                or manifest.get("canonical_path") != task["canonical_path"]):
            raise ValueError("Canonical publication/identity differs from fixed TRAIN plan")
        retained = {episode["episode_uid"]: episode for episode in manifest["episodes"]}
        if len(retained) != len(manifest["episodes"]):
            raise ValueError("Duplicate canonical episode UID")
        for episode in task["episodes"]:
            uid = episode["episode_uid"]
            if uid in seen or episode["role"] != "train":
                raise ValueError("Require distinct fixed TRAIN episode UIDs")
            seen.add(uid)
            actual, timing = retained[uid], by_uid[uid]
            if any(actual[key] != episode[key] for key in ("demo_key", "episode_uid", "role", "length")):
                raise ValueError("Selected episode differs from canonical manifest")
            expected = {"split": "train", "task_uid": task["task_uid"], "raw_length": episode["length"],
                        "source_path": task["canonical_path"], "source_hash": task["manifest_sha256"],
                        "source_hash_kind": "published_manifest_sha256", "manifest_path": task["manifest_path"],
                        "canonical_sha256_recorded": task["canonical_sha256_recorded"],
                        "time_convention": "obs_after_action", "effect_labels_generated": False}
            if any(timing.get(key) != value for key, value in expected.items()):
                raise ValueError("Selected episode lacks its exact audited time/source contract")
            if source_stat(task["canonical_path"]) != timing["source_stat"]:
                raise ValueError("Canonical source changed since temporal audit")
            indices_path = bundle_path(time_path.parent, timing["arrays_path"])
            if sha256_file(indices_path) != timing["arrays_sha256"]:
                raise ValueError("Time-index array SHA256 mismatch")
            length = episode["length"]
            with np.load(indices_path, allow_pickle=False) as indices:
                obs = np.arange(length - 1, dtype=np.int64)
                for key, value in {"obs_source_index": obs, "act_source_index": obs + 1,
                                   "history_end_index": obs, "terminal_obs_source_index": length - 1,
                                   "action_has_stored_pre_obs": np.arange(length) > 0}.items():
                    if not np.array_equal(indices[key], value):
                        raise ValueError("Audited time arrays violate their declared contract")
            prefix = "/data/" + episode["demo_key"] + "/"
            arrays = {key[len(prefix):]: value for key, value in manifest["arrays"].items() if key.startswith(prefix)}
            fingerprint = episode_fingerprint(arrays, length, TIERS["actions_robot_proprio"])
            rows.append({"task": task, "episode": episode, "timing": timing, "arrays": arrays,
                         "source_group_id": "actions_robot_proprio:" + fingerprint if fingerprint else None,
                         "independence_evidence_id": "verified-manifest-exact-motion-fingerprint:" + task["manifest_sha256"] if fingerprint else None,
                         "time_source_id": "time-bundle-sha256:" + time_sha + ":" + timing["arrays_sha256"]})
    if not rows:
        raise ValueError("Empty fixed selection")
    return rows


def native_preprocessing(bpp_root):
    """Reuse the actual BPP conversion/augmentation, guarded against config writes."""
    import torch
    from omegaconf import OmegaConf
    from behavior_prompting.train_network.common.augmentation import ImageAugmentation

    libero_config = Path(os.environ.get("LIBERO_CONFIG_PATH", str(Path.home() / ".libero"))) / "config.yaml"
    if not libero_config.is_file():
        raise RuntimeError("Existing LIBERO_CONFIG_PATH/config.yaml required: native dataset import must not create global config")
    from behavior_prompting.train_network.dataset.libero_replay_image_dataset import _receding_rgb_numpy_thwc_to_float_chw

    bpp_root = Path(bpp_root)
    base = bpp_root / "behavior_prompting/train_network"
    vision_config = base / "config/model/obs_encoder/pair_prompt_encoder.yaml"
    task_config = base / "config/task/libero_defaults.yaml"
    config = OmegaConf.load(vision_config).obs_encoder.obs_encoder
    transforms = OmegaConf.load(task_config).eval_image_transforms.transforms
    if (config.model_name != MODEL_NAME or config.feature_aggregation != "cls" or not config.pretrained
            or not config.use_vision_norm or config.global_pool != ""
            or OmegaConf.to_container(transforms) != [{"type": "CenterCrop", "ratio": 0.95}]):
        raise ValueError("Native BPP visual/eval config changed; explicitly review before extraction")
    shape_meta = {"obs": {key: {"type": "rgb", "shape": [3, 224, 224]} for key in CAMERAS}}
    augment = ImageAugmentation(shape_meta, transforms)
    paths = [vision_config, task_config, base / "common/augmentation.py",
             base / "dataset/libero_replay_image_dataset.py", base / "model/vision/transformer_obs_encoder.py"]
    provenance = {"source_files": {str(path.relative_to(bpp_root)): sha256_file(path) for path in paths},
                  "raw_conversion": "native uint8 THWC /255, vertical flip, bilinear224 align_corners=False",
                  "eval_transforms": OmegaConf.to_container(transforms),
                  "model_name": config.model_name, "feature_aggregation": config.feature_aggregation}

    def convert(raw, camera):
        return augment.get_transform(camera)(torch.from_numpy(_receding_rgb_numpy_thwc_to_float_chw(raw)))

    return convert, provenance


def patch_grid_bounds(patch_grid, region_grid):
    """Disjoint, exhaustive [row_start,row_stop,col_start,col_stop] regions.

    Coordinates refer to the backbone lattice AFTER native flip/resize/crop.
    Uneven divisions use floor boundaries, matching LocalPromptTokenizer;
    adaptive average pooling would overlap regions for a 14 -> 4 division.
    """
    for grid in (patch_grid, region_grid):
        if (not isinstance(grid, (tuple, list)) or len(grid) != 2
                or any(isinstance(x, bool) or not isinstance(x, int) or x < 1 for x in grid)):
            raise ValueError("Patch and region grids must contain two positive integers")
    gh, gw = patch_grid
    rh, rw = region_grid
    if rh > gh or rw > gw:
        raise ValueError("Region grid cannot exceed the backbone patch grid")
    return [[r * gh // rh, (r + 1) * gh // rh, c * gw // rw, (c + 1) * gw // rw]
            for r in range(rh) for c in range(rw)]


def patch_grid_descriptor(tokens, patch_grid, region_grid):
    """Actual post-head CLS+patch tokens -> row-major region concatenation.

    No CLS, projection, fitted scaling or region-wise L2 is added. The existing
    extractor subsequently applies one L2 normalization to the whole frame.
    Patches have already interacted through ViT attention: these are spatial
    descriptors, not independent receptive fields or object correspondences.
    """
    import torch

    bounds = patch_grid_bounds(patch_grid, region_grid)
    gh, gw = patch_grid
    if tokens.ndim != 3 or tokens.shape[1] != 1 + gh * gw or tokens.shape[2] < 1:
        raise ValueError("Expected full post-head CLS plus ordered spatial patch tokens")
    patches = tokens[:, 1:].reshape(tokens.shape[0], gh, gw, tokens.shape[2])
    regions = torch.stack([patches[:, r0:r1, c0:c1].mean(dim=(1, 2))
                           for r0, r1, c0, c1 in bounds], dim=1)
    return regions.flatten(1)


class NativeGenericVision:
    """One shared frozen generic CLIP vision model; no trainable projection.

    timm loads an explicit file located in the official model's existing HF
    cache. Passing file=... disables URL/HF loading, including fallback paths.
    Model construction and Normalize use BPP's actual TransformerObsEncoder
    arguments; a separate CPU test checks output parity with that encoder.
    """
    def __init__(self, bpp_root, *, device="cpu", descriptor="cls", region_grid=(4, 4)):
        import inspect
        import torch
        import timm
        import torchvision
        from huggingface_hub import try_to_load_from_cache

        if descriptor not in ("cls", "patch_grid"):
            raise ValueError("Descriptor must be cls or patch_grid")
        if descriptor == "cls" and region_grid != (4, 4):
            raise ValueError("A non-default region grid requires patch_grid mode")
        self.descriptor = descriptor
        self.convert, preprocessing = native_preprocessing(bpp_root)
        cfg = timm.models.get_pretrained_cfg(MODEL_NAME)
        if cfg.hf_hub_id != "timm/" + MODEL_NAME:
            raise ValueError("Unexpected generic pretrained source")
        cached = [(name, try_to_load_from_cache(cfg.hf_hub_id, name))
                  for name in ("model.safetensors", "pytorch_model.bin")]
        found = [(name, path) for name, path in cached if isinstance(path, str) and Path(path).is_file()]
        if not found:
            raise FileNotFoundError("Generic CLIP weights are not already cached; downloads are disabled")
        filename, checkpoint = found[0]
        self.device = torch.device(device)
        self.model = timm.create_model(model_name=MODEL_NAME, pretrained=True, global_pool="", num_classes=0,
                                      pretrained_cfg_overlay={"file": checkpoint, "hf_hub_id": "", "url": ""})
        self.model.requires_grad_(False).eval().to(self.device)
        data_config = timm.data.resolve_data_config(self.model.pretrained_cfg)
        self.normalize = torchvision.transforms.Normalize(mean=data_config["mean"], std=data_config["std"])
        self.token_dim = self.model.num_features
        self.output_dim = self.token_dim
        preprocessing.update(normalization={"mean": list(data_config["mean"]), "std": list(data_config["std"])},
                             descriptor="native model(img) CLS; per-frame L2, finite zero stays zero")
        if descriptor == "patch_grid":
            if (self.model.global_pool != "" or self.model.num_prefix_tokens != 1
                    or self.model.num_classes != 0 or getattr(self.model, "dynamic_img_size", False)
                    or getattr(self.model.patch_drop, "prob", 0) != 0
                    or not getattr(self.model.patch_embed, "flatten", False)):
                raise ValueError("Patch descriptors require the native fixed, unpooled, one-CLS timm ViT")
            self.patch_grid = tuple(self.model.patch_embed.grid_size)
            bounds = patch_grid_bounds(self.patch_grid, region_grid)
            self.region_grid = tuple(region_grid)
            self.output_dim = len(bounds) * self.token_dim
            # Keep the old CLS feature contract byte-for-byte unchanged. New
            # readout parameters and source hashes belong only to this protocol.
            preprocessing["descriptor"] = "native model(img) post-head patches; disjoint region means concatenated; per-frame L2, finite zero stays zero"
            preprocessing["patch_descriptor"] = {
                "protocol": "native-clip-patch-grid-concat-1", "patch_grid": list(self.patch_grid),
                "region_grid": list(self.region_grid), "region_bounds": bounds,
                "bounds_convention": "half-open rows/columns; row-major; post native preprocessing",
                "flatten_order": "region row, region column, feature coordinate",
                "prefix_tokens_removed": 1, "cls_included": False,
                "token_dim": self.token_dim, "output_dim": self.output_dim,
                "region_normalization": "none", "frame_normalization": "whole concatenation L2",
                "source_sha256": {
                    "extract_weak_window_features.py": sha256_file(__file__),
                    "timm_vision_transformer": sha256_file(inspect.getfile(type(self.model))),
                    "timm_patch_embed": sha256_file(inspect.getfile(type(self.model.patch_embed)))},
                "limitations": "ViT patches contain global attention context; fixed image regions are not object-aligned; pooling can lose small contacts"}
        self.provenance = {"kind": "generic_pretrained_vision_only", "model_name": MODEL_NAME,
                           "hub_repo": cfg.hf_hub_id, "cached_filename": filename, "cached_path": checkpoint,
                           "checkpoint_sha256": sha256_file(checkpoint), "pretrained": True, "frozen": True,
                           "eval": True, "policy_checkpoint_loaded": False, "camera_weights_shared": True,
                           "preprocessing": preprocessing, "preprocessing_sha256": digest(preprocessing),
                           "software": {"torch": torch.__version__, "torchvision": torchvision.__version__,
                                        "timm": timm.__version__}, "device": str(self.device), "dtype": "float32"}

    def __call__(self, raw, camera):
        import torch
        with torch.inference_mode():
            images = self.normalize(self.convert(raw, camera).to(self.device))
            tokens = self.model(images)
            if tokens.ndim != 3 or tokens.shape[-1] != self.token_dim:
                raise ValueError("Generic backbone no longer returns native unpooled tokens")
            value = (tokens[:, 0] if self.descriptor == "cls" else
                     patch_grid_descriptor(tokens, self.patch_grid, self.region_grid))
            return value.float().cpu().numpy()


def extract_episode(row, encoder, *, batch_frames=8, max_feature_bytes=64 << 20):
    """Single read of each required observation array; never retains raw RGB."""
    if not 1 <= batch_frames <= 64:
        raise ValueError("batch_frames must be in 1..64")
    path, length = row["task"]["canonical_path"], row["episode"]["length"]
    before = source_stat(path)
    if before != row["timing"]["source_stat"]:
        raise ValueError("Canonical source changed before feature extraction")
    result, receipts, allocated = {}, {}, 0
    with h5py.File(path, "r") as file:
        for key in (*CAMERAS, *PROPRIO):
            relative = "obs/" + key
            name = "/data/" + row["episode"]["demo_key"] + "/" + relative
            # Reject symbolic/external redirection at every path component.
            current = file
            for component in name.strip("/").split("/"):
                if not isinstance(current.get(component, getlink=True), h5py.HardLink):
                    raise ValueError("Only internal hard-linked datasets are allowed")
                current = current[component]
            dataset, expected = current, row["arrays"][relative]
            if (not isinstance(dataset, h5py.Dataset) or dataset.is_virtual or dataset.external
                    or list(dataset.shape) != expected["shape"] or str(dataset.dtype) != expected["dtype"]
                    or dataset.shape[0] != length or expected.get("bitwise_verified") is not True
                    or expected["source_sha256"] != expected["canonical_sha256"]):
                raise ValueError("Observation dataset differs from verified converter receipt")
            camera = key in CAMERAS
            if camera:
                if dataset.dtype != np.uint8 or dataset.ndim != 4 or dataset.shape[-1] != 3:
                    raise ValueError("Expected uint8 THWC source camera")
                width = encoder.output_dim
            else:
                if dataset.ndim != 2 or not np.issubdtype(dataset.dtype, np.number):
                    raise ValueError("Expected numeric [T,D] observed proprioception")
                width = dataset.shape[1]
            allocated += length * width * 4
            if allocated > max_feature_bytes or np.prod(dataset.shape[1:]) * dataset.dtype.itemsize * batch_frames > 64 << 20:
                raise ValueError("Explicit feature/raw-batch memory budget exceeded")
            features = np.empty((length, width), dtype=np.float32)
            source_hash = hashlib.sha256()
            for start in range(0, length, batch_frames):
                stop = min(start + batch_frames, length)
                raw = dataset[start:stop]
                source_hash.update(np.ascontiguousarray(raw).view(np.uint8))
                value = np.asarray(encoder(raw, key) if camera else raw, dtype=np.float32)
                if value.shape != (stop - start, width):
                    raise ValueError("Encoder output shape changed")
                if camera:
                    # This is per-frame normalization, not fitted train/test statistics.
                    norm = np.linalg.norm(value.astype(np.float64), axis=1, keepdims=True)
                    value = np.divide(value, norm, out=np.zeros_like(value), where=norm > 1e-12)
                    value[~np.isfinite(norm[:, 0])] = np.nan
                features[start:stop] = value
            if source_hash.hexdigest() != expected["canonical_sha256"]:
                raise ValueError("Streamed observation array SHA256 mismatch: " + name)
            result[("vision/" if camera else "proprio/") + key] = features
            receipts[name] = {"sha256": source_hash.hexdigest(), "shape": list(dataset.shape), "dtype": str(dataset.dtype)}
    if source_stat(path) != before:
        raise ValueError("Canonical source changed during feature extraction")
    return result, receipts


def window_descriptors(frame_features, radius, stride):
    """Absolute-index grid: r frames BEFORE and r AFTER, no gap or overlap.

    Each proposal spans [start,start+2*r-1], split between start+r-1/start+r.
    It is an OFFLINE full-episode candidate, not an online feature at start.
    No percentage, time interpolation, endpoint success, or change threshold.
    """
    if isinstance(radius, bool) or isinstance(stride, bool) or not isinstance(radius, int) or not isinstance(stride, int) or radius < 1 or stride < 1:
        raise ValueError("radius and stride must be positive integers")
    length = len(next(iter(frame_features.values())))
    if any(value.ndim != 2 or len(value) != length for value in frame_features.values()):
        raise ValueError("Per-frame observation channels must share the raw observation axis")
    starts = np.arange(0, max(0, length - 2 * radius + 1), stride, dtype=np.int64)
    intervals = np.stack((starts, starts + 2 * radius - 1), axis=1)
    features, change_norms = {}, {}
    for key, frames in frame_features.items():
        values = np.empty((len(starts), 3, frames.shape[1]), dtype=np.float32)
        for i, start in enumerate(starts):
            before = frames[start:start + radius].mean(axis=0, dtype=np.float64)
            after = frames[start + radius:start + 2 * radius].mean(axis=0, dtype=np.float64)
            values[i] = np.stack((before, after - before, after))
        features[key] = values
        change_norms[key] = np.linalg.norm(values[:, 1].astype(np.float64), axis=1).astype(np.float32)
    return intervals, features, change_norms


def write_sequence(output_dir, row, frames, receipts, encoder_provenance, radius, stride):
    intervals, features, norms = window_descriptors(frames, radius, stride)
    uid = row["episode"]["episode_uid"]
    stem = "episode_" + hashlib.sha256(uid.encode()).hexdigest()[:20] + f"_r{radius}"
    arrays_path = output_dir / (stem + ".npz")
    # Unknown visibility is stored separately. Zero here is solely a conservative
    # matcher eligibility mask; it is NOT an observed occlusion/visibility label.
    arrays = {"obs_intervals": intervals, "visibility": np.zeros(len(intervals), dtype=np.float32),
              "visibility_reviewed": np.zeros(len(intervals), dtype=bool)}
    channels = {}
    for i, key in enumerate(sorted(features)):
        channels[key] = {"features": f"features_{i}", "change_norm": f"change_norm_{i}"}
        arrays[f"features_{i}"], arrays[f"change_norm_{i}"] = features[key], norms[key]
    feature_contract = {"vision": encoder_provenance,
                        "proprio": {"fields": list(PROPRIO), "transform": "identity; observed source coordinates, no fitted standardization",
                                    "units": "native source units; ee_ori remains stored axis-angle, no wrap correction",
                                    "semantic_scale_calibrated": False},
                        "window": {"radius_frames": radius, "stride_frames": stride, "parts": "mean(before), mean(after)-mean(before), mean(after)"}}
    with arrays_path.open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    metadata = {"schema_version": SCHEMA, "source_uid": uid, "realization_uid": uid,
                "source_hash": row["task"]["manifest_sha256"], "source_hash_kind": "published_manifest_sha256",
                "split": "train", "task_group": row["task"]["task_uid"],
                "feature_source_id": digest(feature_contract), "feature_contract": feature_contract,
                "time_convention": row["timing"]["time_convention"], "time_source_id": row["time_source_id"],
                "raw_length": row["episode"]["length"], "success_evidence": None,
                "source_group_id": row["source_group_id"], "independence_evidence_id": row["independence_evidence_id"],
                "independence_scope": "exact whole-trajectory actions+robot-proprio duplicate guard, not approximate/semantic independence proof",
                "source_path": row["task"]["canonical_path"], "source_stat": row["timing"]["source_stat"],
                "source_manifest": row["task"]["manifest_path"], "canonical_sha256_recorded": row["task"]["canonical_sha256_recorded"],
                "observation_array_receipts": receipts, "fresh_full_hdf5_hash": False,
                "arrays_path": arrays_path.name, "arrays_sha256": sha256_file(arrays_path), "channels": channels,
                "window_count": len(intervals), "candidate_kind": "absolute_observation_index_grid_not_detected_boundaries",
                "interval_definition": "inclusive raw obs [start,start+2*r-1]; before=[start,start+r-1], after=[start+r,start+2*r-1]",
                "visibility_status": "unreviewed", "visibility_values": "conservative matcher mask, not measured visibility",
                "completion_labels_generated": False, "formal_training_quality_verified": False}
    with (output_dir / (stem + ".json")).open("x") as stream:
        json.dump(metadata, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return stem + ".json"


def load_window_sequence(metadata_path):
    """Read the emitted observation descriptor contract without pickle."""
    from tsbpp.weak_alignment import WindowSequence
    metadata_path = Path(metadata_path)
    meta = json.loads(metadata_path.read_text())
    if meta["schema_version"] != SCHEMA or meta["split"] != "train" or meta["completion_labels_generated"]:
        raise ValueError("Require this frontend's TRAIN observation descriptor schema")
    path = bundle_path(metadata_path.parent, meta["arrays_path"])
    if sha256_file(path) != meta["arrays_sha256"]:
        raise ValueError("Window arrays SHA256 mismatch")
    with np.load(path, allow_pickle=False) as arrays:
        features = {key: arrays[value["features"]].copy() for key, value in meta["channels"].items()}
        intervals, visibility = arrays["obs_intervals"].copy(), arrays["visibility"].copy()
        if np.any(arrays["visibility_reviewed"]) or np.any(visibility) or meta["visibility_status"] != "unreviewed":
            raise ValueError("Visibility review requires a separate provenance-bearing audit interface")
    fields = {key: meta[key] for key in ("source_uid", "realization_uid", "source_hash", "split", "task_group",
              "feature_source_id", "time_convention", "time_source_id", "raw_length", "success_evidence",
              "source_group_id", "independence_evidence_id")}
    return WindowSequence(**fields, obs_intervals=intervals, visibility=visibility, features=features)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--expected-plan-sha256", required=True)
    parser.add_argument("--time-sidecar", type=Path, required=True)
    parser.add_argument("--expected-time-sidecar-sha256", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--bpp-root", type=Path, default=Path(__file__).resolve().parents[3] / "BPP")
    parser.add_argument("--window-radii", type=int, nargs="+", required=True)
    parser.add_argument("--stride", type=int, required=True)
    parser.add_argument("--batch-frames", type=int, default=8)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--vision-descriptor", choices=("cls", "patch_grid"), default="cls")
    parser.add_argument("--region-grid", type=int, nargs=2, metavar=("ROWS", "COLS"),
                        help="Patch-grid region count; default 4 4, only with patch_grid mode")
    args = parser.parse_args()
    if args.region_grid is not None and args.vision_descriptor != "patch_grid":
        raise ValueError("--region-grid requires --vision-descriptor patch_grid")
    if (args.out_dir.exists() or min(args.window_radii) < 1 or len(set(args.window_radii)) != len(args.window_radii)
            or args.stride < 1 or not 1 <= args.batch_frames <= 64):
        raise ValueError("Require a new output directory and positive, distinct window scales")
    rows = load_fixed_train_sources(args.plan, args.expected_plan_sha256, args.time_sidecar, args.expected_time_sidecar_sha256)
    # No requests or downloads: only explicit locally cached generic weights.
    sys.path.insert(0, str(args.bpp_root.resolve()))
    encoder = NativeGenericVision(args.bpp_root, device=args.device, descriptor=args.vision_descriptor,
                                  region_grid=tuple(args.region_grid) if args.region_grid is not None else (4, 4))
    args.out_dir.mkdir(parents=True, exist_ok=False)
    outputs = []
    for row in rows:
        frames, receipts = extract_episode(row, encoder, batch_frames=args.batch_frames)
        for radius in args.window_radii:
            outputs.append(write_sequence(args.out_dir, row, frames, receipts, encoder.provenance, radius, args.stride))
        print(json.dumps({"episode_uid": row["episode"]["episode_uid"], "status": "observation_features_written"}), flush=True)
    manifest = {"schema_version": SCHEMA, "status": "complete", "created_utc": datetime.now(timezone.utc).isoformat(),
                "command": sys.argv, "python": sys.executable, "tool_sha256": sha256_file(__file__),
                "plan": str(args.plan.resolve()), "plan_sha256": args.expected_plan_sha256,
                "time_sidecar": str(args.time_sidecar.resolve()), "time_sidecar_sha256": args.expected_time_sidecar_sha256,
                "episodes": len(rows), "sequence_metadata": {name: sha256_file(args.out_dir / name) for name in outputs},
                "batch_frames": args.batch_frames, "max_frame_feature_bytes": 64 << 20,
                "encoder": encoder.provenance, "completion_labels_generated": False, "formal_training_quality_verified": False}
    with (args.out_dir / "manifest.json").open("x") as stream:
        json.dump(manifest, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
