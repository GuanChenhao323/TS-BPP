"""KSP v9 training batches (server only): R1 shared-prompt batching by task (one prompt D per batch, 100 query rows from
OTHER episodes of the same task) + a PARTNER demonstration D' of the same task (spec §3.3 / §4), prompt tempo
augmentation on D only (spec §5.2, ksp9.augment), and robot masks for the world branch (canonical_256 `*_robot_mask`).

Batch additions (all tensors):
    obs.prompt.metadata.ksp9_mask        (n, h, w) uint8 robot mask of every prompt chunk frame (world_mask on)
    obs.prompt.metadata.ksp9_inserted    (n,) bool: chunk is mostly inserted redundancy (pause / retry), diagnostics
    obs.prompt.metadata.ksp9_src_chunk   (n,) original chunk index of the shown frame (boundary Jaccard)
    obs.prompt.metadata.ksp9_aug         (1,) int: 0 none, 1 pause, 2 speed, 3 retry, 4 mixed
    ksp9_partner = {<world camera>: (n', 3, H, W) float, mask: (n', h, w) uint8}   D' chunk-start frames (no aug)
    ksp9_query_mask                      (B, h, w) uint8 mask of each query row's LAST current agentview frame
    ksp9_query                           {t (B,), episode (B,)} logical step / episode of every query row
Identity prompts (no augmentation drawn) are the NATIVE prompt items, so the degenerate configuration with
augmentation off is the R1 batch stream (plus side inputs the native loss ignores).
Masks are read directly from the canonical HDF5 (data/<demo>/obs/<mask_key>) at the R1 logical -> stored frame map
(causal contract obs_source_index), never through the replay buffer (it would load every mask into memory).
"""

from __future__ import annotations

import weakref
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from behavior_prompting.common.pytorch_util import add_batch_dim, remove_batch_dim
from behavior_prompting.common.np_util import add_batch_dim as np_add_batch_dim, remove_batch_dim as np_remove_batch_dim
from tsbpp import cross_episode_batching as r1
from tsbpp.cross_episode_batching import CrossEpisodeBatchedByTaskDataset

from ksp.data.ksp_batching import _TaggedSubset, segment_raw_actions

from . import augment as A
from .imagesrc import image_root_maps, map_path, root_map_for, swap_rgb_source  # noqa: F401  (re-exported)

AUG_CODES = dict(none=0, pause=1, speed=2, retry=3, mixed=4)

DEFAULT_DATA9 = dict(
    # canonical_256 (results/data256_report.md): the same HDF5 files re-rendered at 256 under a parallel root, rgb in
    # obs/<key>_256, masks in obs/<camera>_robot_mask. Actions / low-dim / R1 causal indices stay on the canonical files
    # (identical content); only the RGB arrays and the masks are read from the 256 files. None = canonical (128) images.
    image_root_map=None,           # {'from': '/data/.../canonical', 'to': '/data/.../canonical_256'}
    rgb_suffix='_256',
    aug=dict(A.DEFAULT_AUG),       # prompt tempo augmentation (p_aug 0.5); p_aug 0 = off
    partner=True,                  # load D' (needed for L_inv / L_loc; off only for the BPP regression / M0_tempo)
    masks=True,                    # read robot masks (world_mask on)
    query_masks=True,              # masks of the query rows' current frames (Stage 1 with bias on; off in Stage 0)
    # v9.2 world image (spec §15.3.1): 'invisible' = robot-invisible renders (prompt, partner and - with query_masks -
    # query frames); missing key -> LOUD warning and the mask path. 'masked' = v9.0/v9.1 masks only.
    world_image='invisible', world_hdf5_key='agentview_world_256',
    plate_hdf5_key='agentview_plate_256',   # §16.1.2 world_image masked_plate (tools/ksp9/make_plate_world.py)
    # logical frame of a query row's CURRENT (last) obs frame = sampler row 'within' + query_frame_offset; measured
    # deterministically by tools/ksp9/checks/k9_p0_data_checks.py check q (spec §14.5), which fails on a mismatch
    query_frame_offset=0,
    phase_stride_steps=20,         # §15.11: the query row's previous-chunk world view (online phase of the localiser)
    world_source='cache',          # §15.13.4: 'cache' = precomputed world features when a valid cache exists under
    world_cache_root=None,         #   world_cache_root (else LOUD fallback to online); 'online' = frozen ViT per batch
    static_dedup=None,             # §16.2.1 baseline: 'pixel' | 'robot' - at most one chunk per static run in the prompt
    static_dedup_thr=None,         #   (None = ksp9.baselines.DEFAULT_THR)
    partner_diag_prob=0.0,         # §15.15: Stage 1 (partner: false) - fraction of batches with a partner demo for the
                                   # no-grad localisation diagnostics only
    object_sidecar=None,           # §15.12.D: object-state sidecar dir -> geo_dp_within_obj in the train log (LOGGING
                                   # ONLY: the partner's object track never reaches a model input)
    mask_key='agentview_robot_mask',   # FABLE-REVIEW: confirm the data256 HDF5 key
    world_key='agentview_rgb',
    max_open_files=16,
)


def mask_to_image_orientation(m: np.ndarray) -> np.ndarray:
    """Stored canonical_256 masks keep the raw robosuite (upside-down) orientation of the stored rgb; BPP's dataset
    loader flips the images upright (behavior_prompting libero_replay_image_dataset.py: x[:, :, ::-1]), so the
    masks must be flipped vertically to stay pixel-aligned with the training / prompt images (Phase-0 check m)."""
    return np.ascontiguousarray(np.asarray(m)[..., ::-1, :])


class MaskReader:
    """Robot masks straight from the canonical_256 HDF5 files (small LRU of open handles; fork-safe: reopened lazily)."""

    def __init__(self, replay, mask_key: str, max_open: int = 16, root_map: Optional[dict] = None):
        self.replay, self.key, self.max_open, self.root_map = replay, mask_key, int(max_open), root_map
        self._files: Dict[str, object] = {}
        self._order = []
        self._pid = None
        self.uid_to_pos = {e.episode_uid: i for i, e in enumerate(replay.episodes)}

    def _file(self, path):
        import os
        import h5py
        if self._pid != os.getpid():
            self._files, self._order, self._pid = {}, [], os.getpid()
        f = self._files.get(path)
        if f is None:
            f = h5py.File(path, 'r')
            self._files[path] = f
            self._order.append(path)
            if len(self._order) > self.max_open:
                old = self._order.pop(0)
                try:
                    self._files.pop(old).close()
                except Exception:
                    pass
        return f

    def stored_index(self, uid: str, logical: np.ndarray) -> np.ndarray:
        logical = np.asarray(logical, np.int64)
        try:
            rec = self.replay.get_causal_indices(uid)
        except (ValueError, AttributeError):
            return logical
        src = np.asarray(rec.obs_source_index, np.int64)
        return src[np.clip(logical, 0, len(src) - 1)]

    def read(self, uid: str, logical_frames) -> np.ndarray:
        """(F, h, w) uint8 masks at logical frames of episode `uid` (order and duplicates preserved)."""
        ep = self.replay.episodes[self.uid_to_pos[uid]]
        idx = self.stored_index(uid, logical_frames)
        ds = self._file(map_path(ep.path, self.root_map))[f'data/{ep.demo_key}/obs/{self.key}']
        uniq, inv = np.unique(idx, return_inverse=True)
        vals = np.asarray(ds[uniq])
        if vals.ndim == 4:                      # (F, h, w, 1)
            vals = vals[..., 0]
        return mask_to_image_orientation((vals[inv] > 0).astype(np.uint8))


class WorldImageReader(MaskReader):
    """v9.2 robot-invisible world images (obs/agentview_world_256, tools/data256/render256.py --robot-invisible) at
    logical frames -> (F, 3, H, W) uint8, flipped to the loader orientation like the masks (the policy converts to
    float / 255 and applies the prompt normaliser)."""

    def read(self, uid: str, logical_frames) -> np.ndarray:
        ep = self.replay.episodes[self.uid_to_pos[uid]]
        idx = self.stored_index(uid, logical_frames)
        ds = self._file(map_path(ep.path, self.root_map))[f'data/{ep.demo_key}/obs/{self.key}']
        uniq, inv = np.unique(idx, return_inverse=True)
        vals = np.asarray(ds[uniq])[inv]                                      # (F, H, W, 3) raw convention
        vals = mask_to_image_orientation(vals.transpose(0, 3, 1, 2))           # flip H like the loader, CHW
        return np.ascontiguousarray(vals.astype(np.uint8))

    def available(self) -> bool:
        """The key exists in the file of the first episode (rendering is per task file)."""
        try:
            ep = self.replay.episodes[0]
            return f'data/{ep.demo_key}/obs/{self.key}' in self._file(map_path(ep.path, self.root_map))
        except Exception:
            return False


class WorldCacheReader(MaskReader):
    """§15.13.4 precomputed world features (tools/ksp9/cache_world_features.py): (W, Wp) float16 at logical frames,
    read from <world_cache_root>/<canonical_256 relative path> with the same stored-index mapping as the image
    readers. `has(uid)` = a complete cache file exists for the episode's task file; `sig(uid)` = the sha256 digest of
    that file's signature (the policy refuses a digest different from its own)."""

    def __init__(self, replay, cache_root: str, max_open: int = 16, root_map: Optional[dict] = None):
        super().__init__(replay, 'W', max_open, root_map)
        self.cache_root = str(cache_root)
        # EXEC-FIX aug plumbing (Fable 2026-10-20 b): with a list of maps (originals + relocation-aug) the cache covers
        # the FIRST map's files only; an aug file mirrors an original's relative path, so it must never hit that cache
        self.primary_map = root_map[0] if isinstance(root_map, (list, tuple)) else root_map
        self.root_256 = (self.primary_map or {}).get('to')
        self._ok: Dict[str, object] = {}

    def cache_file(self, uid: str):
        from .world_cache import cache_path
        ep = self.replay.episodes[self.uid_to_pos[uid]]
        if isinstance(self.root_map, (list, tuple)) and root_map_for(ep.path, self.root_map) is not self.primary_map:
            return None, ep                   # EXEC-FIX aug plumbing (Fable 2026-10-20 b): aug file -> no cache
        src = map_path(ep.path, self.root_map)
        return cache_path(src, self.root_256 or str(Path(src).parent), self.cache_root), ep

    def has(self, uid: str) -> bool:
        from .world_cache import read_signature
        path, _ = self.cache_file(uid)
        if path is None:                      # EXEC-FIX aug plumbing (Fable 2026-10-20 b)
            return False
        key = str(path)
        if key not in self._ok:
            sig = read_signature(path) if path.exists() else None
            self._ok[key] = sig
        return self._ok[key] is not None

    def sig(self, uid: str) -> np.ndarray:
        import hashlib
        import json as _json
        path, _ = self.cache_file(uid)
        sig = self._ok.get(str(path))
        return np.frombuffer(hashlib.sha256(_json.dumps(sig, sort_keys=True).encode()).digest(), np.uint8).copy()

    def read(self, uid: str, logical_frames):
        from .world_cache import read_frames
        path, ep = self.cache_file(uid)
        idx = self.stored_index(uid, logical_frames)
        return read_frames(self._file(str(path)), ep.demo_key, idx)


def chunk_images(sampler, task_idx: int, cp, key: str) -> np.ndarray:
    """Images (n, ...) of the camera `key` at the chunk frames of cp (static_dedup pixel variant)."""
    rb = sampler.replay_buffer
    length = int(rb.task_lengths[task_idx])
    start = int(rb.task_data_ends[task_idx]) - length
    lstart = int(rb.task_labels_ends[task_idx]) - length
    frames = np.asarray(cp.frames, np.int64)
    at = sampler.sample_prompting_data(start + frames, lstart + frames, None, multi_step=False,
                                       trim_to_sequence_length=False, downsample_obs_by_chunk=False)
    return np.asarray(at['obs'][key])


def augmented_prompt(sampler, task_idx: int, cp) -> dict:
    """Prompt dict of a ChunkedPrompt (mirror of ksp.data.ksp_batching.warped_pair_prompt with an explicit cp)."""
    rb = sampler.replay_buffer
    length = int(rb.task_lengths[task_idx])
    start = int(rb.task_data_ends[task_idx]) - length
    lstart = int(rb.task_labels_ends[task_idx]) - length
    frames = np.asarray(cp.frames, np.int64)
    n = len(frames)
    chunk_n = int(sampler.shape_meta['prompt_chunk_n_actions'])
    at = sampler.sample_prompting_data(start + frames, lstart + frames, None, multi_step=False,
                                       trim_to_sequence_length=False, downsample_obs_by_chunk=False)
    prompt = {'obs': at['obs'], 'action': np.asarray(cp.actions, np.float32).reshape(n * chunk_n, -1)}
    if 'labels' in at:
        prompt['labels'] = at['labels']
    prompt['metadata'] = {'task_indices': np.array([task_idx]),
                          'episode_indices': np.array([sampler.task_to_episode_idxs[task_idx]])}
    # numpy batch dim (as the native sampler, common/np_util): pytorch_util.add_batch_dim is a no-op on the numpy arrays
    # returned by sample_prompting_data, which made chunk_prompt mis-read (B, T) and scramble every key
    prompt = np_add_batch_dim(prompt)
    prompt = sampler.prompt_action_chunker.chunk_prompt(prompt, obs_predownsampled=True)
    return np_remove_batch_dim(prompt)


class KSP9CrossEpisodeBatchedByTaskDataset(CrossEpisodeBatchedByTaskDataset):
    """Set `data_config` (class attribute) through ksp9.workspace before construction."""

    data_config: Optional[dict] = None
    supports_weighted_prompt_choice = True
    supports_aug_query_choice = True          # EXEC-FIX aug plumbing (Fable 2026-10-20 b): rows via _choose_queries
    _live_ref = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        cfg = dict(DEFAULT_DATA9)
        cfg.update(self.data_config or {})
        aug = dict(A.DEFAULT_AUG)
        aug.update(cfg.get('aug') or {})
        cfg['aug'] = aug
        self.cfg9 = cfg
        self.rgb_swap = None
        # EXEC-FIX aug plumbing (Fable 2026-10-20 b): image_root_map alone (the unchanged dict) or, with
        # aug_image_root_map, [originals map, relocation-aug map] (ksp9.imagesrc.map_path picks per file)
        root_map = image_root_maps(cfg)
        if root_map:
            # the query and prompt views share ONE replay buffer (R1 adapter invariant)
            holders = [self.dataset.sampler, self.prompt_dataset.sampler]
            self.rgb_swap = swap_rgb_source(self.dataset.replay_buffer, holders, root_map, cfg['rgb_suffix'])
        self._masks = (MaskReader(self.dataset.replay_buffer, cfg['mask_key'], cfg['max_open_files'],
                                  root_map) if cfg['masks'] else None)
        self._world = None
        if cfg['masks'] and cfg.get('world_image', 'masked') in ('invisible', 'masked_plate'):
            # §16.1.2: masked_plate reads the precomputed non-privileged view (tools/ksp9/make_plate_world.py)
            key = cfg['world_hdf5_key'] if cfg['world_image'] == 'invisible' else cfg.get('plate_hdf5_key',
                                                                                          'agentview_plate_256')
            reader = WorldImageReader(self.dataset.replay_buffer, key, cfg['max_open_files'], root_map)
            if reader.available():
                self._world = reader
            else:
                import warnings
                msg = (f"KSP9 world_image=invisible but obs/{cfg['world_hdf5_key']} is missing in the canonical_256 "
                       "files: FALLING BACK to robot masks + fill (render with tools/data256/render256.py "
                       "--robot-invisible)")
                warnings.warn(msg)
                print('!' * 20 + ' ' + msg, flush=True)
        self.world_image_effective = cfg.get('world_image') if self._world is not None else 'masked'
        # §15.13.4: precomputed world features (world_source: cache) - prompt, partner, query and query_prev world
        # vectors are read instead of running the frozen world ViT; missing files fall back to online LOUDLY
        self._wcache = None
        self.cache_fallbacks = 0
        if self._world is not None and cfg.get('world_source', 'cache') == 'cache':
            root = cfg.get('world_cache_root')
            if root and (Path(root) / 'manifest.json').exists():
                self._wcache = WorldCacheReader(self.dataset.replay_buffer, root, cfg['max_open_files'], root_map)
            else:
                msg = (f'KSP9 world_source=cache but no world-feature cache manifest under {root!r}: the world '
                       'branch runs ONLINE (tools/ksp9/cache_world_features.py builds it)')
                import warnings
                warnings.warn(msg)
                print('!' * 20 + ' ' + msg, flush=True)
        self.world_source_effective = 'cache' if self._wcache is not None else 'online'
        self._obj_sidecar = None
        if self.cfg9.get('object_sidecar'):
            from ksp7.world import WorldSidecar
            self._obj_sidecar = WorldSidecar(self.cfg9['object_sidecar'])
        KSP9CrossEpisodeBatchedByTaskDataset._live_ref = weakref.ref(self)

    @classmethod
    def live(cls):
        ref = cls._live_ref
        return ref() if ref is not None else None

    # ------------------------------------------------------------------------------------------- pieces
    def _rng(self) -> np.random.Generator:
        return np.random.default_rng(int(torch.randint(0, 2 ** 31 - 1, (1,)).item()))

    def _prompt(self, prompt_index: int, rng: np.random.Generator):
        """-> (prompt dict, logical chunk frames (n,), meta dict)."""
        sampler = self.prompt_dataset.sampler
        task_idx = int(self._prompt_indices[prompt_index])
        cp, rec = (None, dict(kind='none'))
        if rng is not None:
            cp, rec = A.sample(segment_raw_actions(sampler, task_idx), rng, self.cfg9['aug'])
        dd = self.cfg9.get('static_dedup')
        if dd:
            # §16.2.1 baseline (BPP + static-chunk de-duplication) on the FINAL prompt (after any tempo augmentation)
            from ksp.eval import prompt_transforms as _pt
            from . import baselines as BL
            if cp is None:
                cp = _pt.chunk_identity(segment_raw_actions(sampler, task_idx),
                                        int(sampler.shape_meta['prompt_chunk_n_actions']))
            imgs = chunk_images(sampler, task_idx, cp, self.cfg9['world_key']) if dd == 'pixel' else None
            cp = BL.dedup_static(cp, dd, images=imgs, thr=self.cfg9.get('static_dedup_thr'))
        if cp is None:
            prompt = self.prompt_dataset[int(prompt_index)]['obs']['prompt']
            n = int(np.asarray(prompt['action']).reshape(-1, int(sampler.shape_meta['prompt_chunk_n_actions']),
                                                           10).shape[0])
            frames = np.arange(n, dtype=np.int64) * int(sampler.shape_meta['prompt_chunk_n_actions'])
            inserted = np.zeros(n, bool)
            src = np.arange(n, dtype=np.int64)
        else:
            # route the augmented prompt through the prompt dataset's __getitem__ (image transforms, channel order,
            # dtype) exactly like the native / KSP warped prompts; the raw sampler dict has HWC uint8 images and
            # mis-ordered dims (normalizer crash 'shape [-1, 3] is invalid' at the first augmented batch)
            native_fn = sampler.sample_sequence_with_pair_prompting
            sampler.sample_sequence_with_pair_prompting = lambda idx: {'prompt': augmented_prompt(sampler, task_idx, cp)}
            try:
                prompt = self.prompt_dataset[int(prompt_index)]['obs']['prompt']
            finally:
                sampler.sample_sequence_with_pair_prompting = native_fn
            frames = np.asarray(cp.frames, np.int64)
            inserted = A.inserted_chunk_mask(cp)
            src = A.chunk_source_chunks(cp)
        meta = prompt.setdefault('metadata', {})
        meta['ksp9_inserted'] = torch.as_tensor(inserted)
        static = np.zeros(len(inserted), bool)
        if cp is not None:
            static[A.static_chunk_indices(cp)] = True                          # v9.2 L_static labels (pauses)
        meta['ksp9_static'] = torch.as_tensor(static)
        meta['ksp9_src_chunk'] = torch.as_tensor(src)
        meta['ksp9_aug'] = torch.as_tensor([AUG_CODES[rec['kind']]])
        return prompt, frames, rec

    def _cached(self, uid: str) -> bool:
        if self._wcache is None:
            return False
        if self._wcache.has(uid):
            return True
        self.cache_fallbacks += 1
        if self.cache_fallbacks in (1, 10, 100, 1000, 10000):
            print('!' * 20 + f' KSP9 world cache has no file for episode {uid}: online world branch '
                  f'({self.cache_fallbacks} times)', flush=True)
        return False

    def _put_world(self, out: dict, stem: str, uid: str, frames) -> None:
        """out[stem + '_W' / '_Wp' / '_sig'] from the cache, else out[stem] = robot-invisible images."""
        if self._cached(uid):
            W, Wp = self._wcache.read(uid, frames)
            out[stem + '_W'], out[stem + '_Wp'] = torch.as_tensor(W), torch.as_tensor(Wp)
            out[stem + '_sig'] = torch.as_tensor(self._wcache.sig(uid))
        else:
            out[stem] = torch.as_tensor(self._world.read(uid, frames))

    def _partner(self, task_name, prompt_episode: int):
        """D': another prompt demonstration of the same task (different episode UID), native chunk frames."""
        _, _, prompt_indices, prompt_episodes = self._plans[task_name]
        uid = self._episode_uids[prompt_episode]
        others = np.flatnonzero(self._episode_uids[prompt_episodes] != uid)
        if len(others) == 0:
            return None
        j = int(others[torch.randint(0, len(others), (1,)).item()])
        item = self.prompt_dataset[int(prompt_indices[j])]['obs']['prompt']
        img = item['obs'][self.cfg9['world_key']]
        img = torch.as_tensor(np.asarray(img)) if not isinstance(img, torch.Tensor) else img
        n = int(img.shape[0])
        frames = np.arange(n, dtype=np.int64) * int(self.prompt_dataset.sampler.shape_meta['prompt_chunk_n_actions'])
        out = {self.cfg9['world_key']: img}
        uid_j = str(self._episode_uids[prompt_episodes[j]])
        if self._world is not None:
            self._put_world(out, 'world', uid_j, frames)
        elif self._masks is not None:
            out['mask'] = torch.as_tensor(self._masks.read(uid_j, frames))
        if self._obj_sidecar is not None and uid_j in self._obj_sidecar:
            # §15.12.D LOGGING ONLY (object-state reference of the localiser metric, never a model input)
            tr = self._obj_sidecar.track(uid_j)
            out['track_obj_pos'] = torch.as_tensor(np.asarray(tr.obj_pos, np.float32))
            out['track_joints'] = torch.as_tensor(np.asarray(tr.joints, np.float32).reshape(tr.T, -1))
            out['track_frames'] = torch.as_tensor(frames)
        return out

    # ------------------------------------------------------------------------------------------- item
    def __getitem__(self, idx):
        self._check_snapshot()
        task_name = self.dataset_index_to_task_name[idx]
        query_indices, query_episodes, prompt_indices, prompt_episodes = self._plans[task_name]
        choice = self._choose_prompt(task_name)
        prompt_episode = prompt_episodes[choice]
        prompt_uid = self._episode_uids[prompt_episode]
        same_uid = self._episode_uids == prompt_uid
        # EXEC-FIX aug plumbing (Fable 2026-10-20 b): the native eligible rows + loader config without aug keys
        eligible, loader_config = self._choose_queries(task_name, ~same_uid[query_episodes])
        self._log_aug_sample(task_name, prompt_indices[choice], eligible if loader_config.get('shuffle') is False else [])
        # draw only when augmenting: with p_aug = 0, no partner and no masks the torch RNG stream (and therefore the
        # batch stream) is exactly R1's (bpp_r1_regression)
        rng = self._rng() if float(self.cfg9['aug']['p_aug']) > 0 else None
        prompt, frames, _ = self._prompt(int(prompt_indices[choice]), rng)
        if self._world is not None:
            self._put_world(prompt['metadata'], 'ksp9_world', str(prompt_uid), frames)
        elif self._masks is not None:
            prompt['metadata']['ksp9_mask'] = torch.as_tensor(self._masks.read(str(prompt_uid), frames))
        prompt_dataset_index = int(prompt_indices[choice])
        token = r1._query_batch_read.set(True)
        try:
            batch = next(iter(DataLoader(_TaggedSubset(self.dataset, eligible.tolist()), **loader_config)))
        finally:
            r1._query_batch_read.reset(token)
        if 'prompt' in batch['obs']:
            raise ValueError('Shared batch received an unexpected per-sample prompt')
        rows = batch['metadata']['ksp_query_index']
        rows = rows.tolist() if hasattr(rows, 'tolist') else list(rows)
        trip = np.asarray([self._query_indices[r][:3] for r in rows], dtype=np.int64)
        batch['ksp9_query'] = {'t': torch.as_tensor(trip[:, 0]), 'episode': torch.as_tensor(trip[:, 1])}
        if self._masks is not None and self.cfg9['query_masks']:
            # the LAST current frame of query row (t, episode) is logical frame t + query_frame_offset (check q)
            off = int(self.cfg9.get('query_frame_offset', 0))
            lengths = np.asarray(self.dataset.replay_buffer.task_lengths, np.int64)
            reader = self._world if self._world is not None else self._masks
            uids = [str(self._episode_uids[int(ep)]) for _, ep, _ in trip]
            cur = np.asarray([min(int(t) + off, int(lengths[tk]) - 1) for t, ep, tk in trip], np.int64)
            stride = int(self.cfg9.get('phase_stride_steps', 20))
            if self._world is not None and all(self._cached(u) for u in uids):
                # §15.13.4: query and query_prev world features from the cache (no ViT, no image decode)
                rows = [self._wcache.read(u, [int(f), max(int(f) - stride, 0)]) for u, f in zip(uids, cur)]
                batch['ksp9_query_world_W'] = torch.as_tensor(np.stack([r[0][0] for r in rows]))
                batch['ksp9_query_world_Wp'] = torch.as_tensor(np.stack([r[1][0] for r in rows]))
                batch['ksp9_query_world_prev_W'] = torch.as_tensor(np.stack([r[0][1] for r in rows]))
                batch['ksp9_query_world_prev_Wp'] = torch.as_tensor(np.stack([r[1][1] for r in rows]))
                batch['ksp9_query_world_sig'] = batch['ksp9_query_world_prev_sig'] = \
                    torch.as_tensor(self._wcache.sig(uids[0]))
                batch['ksp9_query_has_prev'] = torch.as_tensor(cur - stride >= 0)
                qm = None
            else:
                qm = [reader.read(u, [int(f)])[0] for u, f in zip(uids, cur)]
            if qm is not None:
                batch['ksp9_query_world' if self._world is not None else 'ksp9_query_mask'] = torch.as_tensor(np.stack(qm))
            if self._world is not None and qm is not None:
                # §15.11 online phase: the same row's world view one chunk (20 steps) earlier; rows without one are
                # treated as still (episode start)
                stride = int(self.cfg9.get('phase_stride_steps', 20))
                cur = np.asarray([min(int(t) + off, int(lengths[tk]) - 1) for t, ep, tk in trip], np.int64)
                prev = cur - stride
                qp = [self._world.read(str(self._episode_uids[int(ep)]), [max(int(f), 0)])[0]
                      for f, (_, ep, _) in zip(prev, trip)]
                batch['ksp9_query_world_prev'] = torch.as_tensor(np.stack(qp))
                batch['ksp9_query_has_prev'] = torch.as_tensor(prev >= 0)
        p_diag = float(self.cfg9.get('partner_diag_prob', 0.0))
        if self.cfg9['partner'] or (p_diag > 0 and float(torch.rand(())) < p_diag):
            # §15.15: Stage 1 has no partner (no L_inv); a small fraction of batches carries one for the no-grad
            # localisation diagnostics (geo_dp_within, G-a')
            part = self._partner(task_name, prompt_episode)
            if part is not None:
                batch['ksp9_partner'] = part
        batch['obs']['prompt'] = add_batch_dim(prompt)
        batch['metadata']['task_name'] = task_name
        return batch


__all__ = ['mask_to_image_orientation', 'DEFAULT_DATA9', 'AUG_CODES', 'map_path', 'swap_rgb_source', 'MaskReader', 'augmented_prompt', 'KSP9CrossEpisodeBatchedByTaskDataset']
