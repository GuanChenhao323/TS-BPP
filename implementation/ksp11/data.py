"""KSP v11 training batches (agent B): the ksp9 batches (R1 shared-prompt batching by task, prompt tempo augmentation
of D, world images / masks, partner D') + the ksp11_kf key-frame block on every prompt (brief §6, spec §1.2 / §3.2).

prompt['metadata']['ksp11_kf'] = ksp11.keyframes.pack_events dict, built by ksp11.eval.keyframe_block - the SAME builder
as the evaluation side (ksp11.eval.attach_keyframes), so training and evaluation detect events and pack them identically:
    steps / src_chunk / kind / valid (8,)  gripper close / open onsets of the SOURCE demo (the prompt's own episode,
                                           un-augmented): replay key `gripper_states` (T, 2) finger qpos -> opening
                                           width q0 - q1 -> oracle_events hysteresis kf_grip_delta; steps in the
                                           source demo's (R1 logical) timeline; events beyond 8 dropped in time order
    agentview / wrist (8, 3, H, W) float32 native frames at those steps, read through the prompt sampler's replay
                                           arrays (sample_prompting_data; canonical_256 after ksp9's image-root swap,
                                           the R1 logical -> stored frame map of the replay view) and decoded by the
                                           prompt dataset's own __getitem__ (BPP: flip upright, CHW, / 255, bilinear
                                           224) = the 1 Hz prompt frames' source and decode. NO image augmentation, NO
                                           normalisation (KSP11Policy normalises; spatial.prepare applies BPP's camera
                                           transform inside the encoder)
    src_map (n,)                           = ksp9_src_chunk of the (augmented) prompt: prompt chunk -> source chunk
    seed (8,) uint8                        random-control seed: 8 bytes of the item's dataset rng, drawn after the tempo
                                           augmentation; p_aug 0 (no rng) -> sha256(prompt episode uid) (eval rule)
    n_events (1,)                          events detected (before the truncation to 8)
The block's tensors have no batch dim; ksp9's __getitem__ adds it (add_batch_dim) like every prompt entry -> (1, 8, ...).
No torch random number is drawn here, so the batch stream is exactly the ksp9 dataset's (the L2 regression compares the
two on the same batches).
Knobs: self.cfg9['ksp11'] (set by ksp11.workspace.data_config from the resolved encoder config: kf_grip_delta,
kf_random, kf_wrist, world_key, wrist_key, n_kf_max, slow); slow off -> no block (the encoder never reads it).
Set `data_config` (class attribute) through ksp11.workspace before construction, exactly as ksp9.
KSP11Dataset needs torch + behavior_prompting (server); the helpers above it are pure (CPU tests with a fake sampler).
"""

from __future__ import annotations

import warnings
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from . import config as C
from . import keyframes as KF
from .eval import KF_META, WIDTH_KEY, block_seed, keyframe_block

try:                                    # server: torch + behavior_prompting (the dataset class below)
    from ksp9.data import KSP9CrossEpisodeBatchedByTaskDataset as _KSP9Dataset
    _BASE_ERROR = None
except ImportError as _exc:             # CPU tests: the pure helpers stay importable, KSP11Dataset does not exist
    _KSP9Dataset, _BASE_ERROR = None, f'{type(_exc).__name__}: {_exc}'

SRC_META = 'ksp9_src_chunk'


# ------------------------------------------------------------------------------------------------ configuration
def ksp11_data_defaults() -> dict:
    """The 'ksp11' entry of the data config from DEFAULT_KSP11 (= ksp11.workspace.data_config of a default encoder)."""
    cfg = C.DEFAULT_KSP11
    return dict(kf_grip_delta=float(cfg['kf_grip_delta']), kf_random=int(cfg['kf_random']), kf_wrist=cfg['kf_wrist'],
                world_key=cfg['world_key'], wrist_key=cfg['ego_key'], n_kf_max=int(KF.N_KF_MAX), slow=cfg['slow'])


def ksp11_data_config(user: Optional[dict]) -> dict:
    """Defaults updated with the workspace's 'ksp11' entry; invalid values are errors. Keys this dataset does not use
    (a later workspace addition) are ignored with a loud warning, so the producer may grow the entry without breaking
    training.                                                                                       # FABLE-REVIEW"""
    out = ksp11_data_defaults()
    user = dict(user or {})
    unknown = sorted(set(user) - set(out))
    if unknown:
        _loud(f'KSP11Dataset: ignoring unknown ksp11 data keys {unknown}')
    out.update({k: v for k, v in user.items() if k in out})
    if out['slow'] not in ('on', 'off'):
        raise ValueError(f"ksp11 data slow must be 'on' or 'off', got {out['slow']!r}")
    if out['kf_wrist'] not in C.SWITCH_VALUES11['kf_wrist']:
        raise ValueError(f"ksp11 data kf_wrist must be one of {C.SWITCH_VALUES11['kf_wrist']}, got {out['kf_wrist']!r}")
    if not float(out['kf_grip_delta']) > 0 or int(out['n_kf_max']) < 1:
        raise ValueError('ksp11 data needs kf_grip_delta > 0 and n_kf_max >= 1')
    if out['world_key'] == out['wrist_key']:
        raise ValueError('ksp11 data: the wrist camera must differ from the world camera')
    return out


def _loud(msg: str) -> None:
    warnings.warn(msg)
    print('!' * 20 + ' ' + msg, flush=True)


# ------------------------------------------------------------------------------------------------ replay access (pure)
def segment_bounds(sampler, task_idx: int) -> Tuple[int, int, int]:
    """(data start, labels start, length) of replay segment task_idx (as ksp9.data.augmented_prompt)."""
    rb = sampler.replay_buffer
    length = int(rb.task_lengths[task_idx])
    return int(rb.task_data_ends[task_idx]) - length, int(rb.task_labels_ends[task_idx]) - length, length


def source_lowdim(sampler, task_idx: int, key: str) -> Optional[np.ndarray]:
    """Full-rate low-dim obs `key` (T, ...) of segment task_idx from the sampler's prepared replay buffer (raw values in
    the segment's logical timeline = that of its RGB frames and actions); None when the replay has no such key."""
    prepared = sampler.prepared_replay_buffer
    if key not in prepared:
        return None
    rb = sampler.replay_buffer
    if callable(getattr(rb, 'is_key_upsampled', None)) and rb.is_key_upsampled(key):
        raise ValueError(f'upsampled replay key {key} unsupported (ksp11 needs the full-rate {key})')
    start, _, length = segment_bounds(sampler, task_idx)
    return np.asarray(prepared[key][start:start + length])


def source_command(sampler, task_idx: int) -> np.ndarray:
    """(T,) commanded gripper channel of segment task_idx through the sampler's native reader with RGB ignored (pure
    twin of ksp.data.ksp_batching.segment_raw_actions(...)[:, -1], which imports torch); the no-width fallback."""
    start, lstart, length = segment_bounds(sampler, task_idx)
    previous = sampler.ignore_rgb_is_applied
    sampler.ignore_rgb(True)
    try:
        at = sampler.sample_prompting_data(np.arange(start, start + length, dtype=np.int64),
                                           np.arange(lstart, lstart + length, dtype=np.int64), None, multi_step=False,
                                           trim_to_sequence_length=False, downsample_obs_by_chunk=False)
    finally:
        sampler.ignore_rgb(previous)
    acts = np.asarray(at['action'])
    if acts.ndim != 2 or acts.shape[0] != length:
        raise ValueError(f'expected raw (T, A) actions of length {length}, got {acts.shape}')
    return acts[:, -1]


def native_raw_frames(sampler, task_idx: int, steps) -> Dict[str, np.ndarray]:
    """Raw replay obs {key: (E, ...)} of segment task_idx at logical steps (order / duplicates kept) through the sampler's
    native reader, exactly as ksp9.data.augmented_prompt / chunk_images read the prompt chunk frames."""
    start, lstart, length = segment_bounds(sampler, task_idx)
    s = np.asarray(steps, np.int64).reshape(-1)
    if s.size and (int(s.min()) < 0 or int(s.max()) >= length):
        raise IndexError(f'event step outside the source demo (length {length}): {s.tolist()}')
    at = sampler.sample_prompting_data(start + s, lstart + s, None, multi_step=False, trim_to_sequence_length=False,
                                       downsample_obs_by_chunk=False)
    return at['obs']


def decode_like_prompt(prompt_dataset, prompt_index: int, raw_obs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Raw replay images -> the prompt dataset's __getitem__ output (decode, channel order, dtype), by routing them
    through __getitem__ as ksp9.data does for augmented prompts (the sampler's pair-prompt method is replaced for this
    one call and restored). -> {key: (E, 3, H, W) float32}."""
    sampler = prompt_dataset.sampler
    item = {'prompt': {'obs': {k: np.asarray(v) for k, v in raw_obs.items()}, 'metadata': {}}}
    native_fn = sampler.sample_sequence_with_pair_prompting
    sampler.sample_sequence_with_pair_prompting = lambda idx: item
    try:
        obs = prompt_dataset[int(prompt_index)]['obs']['prompt']['obs']
    finally:
        sampler.sample_sequence_with_pair_prompting = native_fn
    out = {}
    for key in raw_obs:
        v = obs[key]
        out[key] = np.asarray(v.detach().cpu().numpy() if hasattr(v, 'detach') else v, np.float32)
    return out


def prompt_episode_uid(ds, prompt_index: int) -> str:
    """Episode uid of prompt dataset item prompt_index (= the prompt_uid of ksp9's __getitem__)."""
    task_idx = int(ds._prompt_indices[int(prompt_index)])
    return str(ds._episode_uids[int(ds._task_to_episode[task_idx])])


def _np1(x) -> np.ndarray:
    a = x.detach().cpu().numpy() if hasattr(x, 'detach') else np.asarray(x)
    return np.asarray(a, np.int64).reshape(-1)


def training_keyframes(ds, prompt: dict, prompt_index: int, rng: Optional[np.random.Generator]) -> dict:
    """The (numpy) ksp11_kf block of one training prompt (see the module docstring). ds: the dataset (cfg11,
    prompt_dataset, _prompt_indices, _task_to_episode, _episode_uids); prompt: ksp9's prompt dict (obs (n, ...),
    metadata ksp9_src_chunk); rng: the item's dataset rng (None with p_aug 0)."""
    c = ds.cfg11
    sampler = ds.prompt_dataset.sampler
    task_idx = int(ds._prompt_indices[int(prompt_index)])
    chunk_n = int(sampler.shape_meta['prompt_chunk_n_actions'])
    ref = prompt['obs'][c['world_key']]
    n = int(ref.shape[-4])
    src = (prompt.get('metadata') or {}).get(SRC_META)
    src = np.arange(n, dtype=np.int64) if src is None else _np1(src)
    if len(src) != n:
        raise ValueError(f'{SRC_META} has {len(src)} entries for {n} prompt chunks')
    qpos = source_lowdim(sampler, task_idx, WIDTH_KEY)
    command = None if qpos is not None else source_command(sampler, task_idx)   # spec §1.2 no-width fallback

    def read(steps, keys: Sequence[str]) -> Dict[str, np.ndarray]:
        raw = native_raw_frames(sampler, task_idx, steps)
        missing = [k for k in keys if k not in raw]
        if missing:
            raise ValueError(f'ksp11: the prompt sampler returned no {missing} frames (RGB ignored?)')
        return decode_like_prompt(ds.prompt_dataset, prompt_index, {k: raw[k] for k in keys})
    return keyframe_block(qpos, read, delta=float(c['kf_grip_delta']),
                          seed=block_seed(rng, prompt_episode_uid(ds, prompt_index)), src_map=src, chunk_n=chunk_n,
                          n_max=int(c['n_kf_max']), world_key=c['world_key'], wrist_key=c['wrist_key'],
                          read_wrist=c['kf_wrist'] != 'none', frame_shape=tuple(int(x) for x in ref.shape[-3:]),
                          command=command)


# ------------------------------------------------------------------------------------------------ dataset (server)
if _KSP9Dataset is not None:
    class KSP11Dataset(_KSP9Dataset):
        """KSP9CrossEpisodeBatchedByTaskDataset + the ksp11_kf block on every prompt. Set `data_config` (class
        attribute) through ksp11.workspace before construction (DEFAULT_DATA9 + cfg.ksp9_data + 'ksp11')."""

        data_config: Optional[dict] = None

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            user = self.cfg9.get('ksp11')
            if user is None:
                _loud("KSP11Dataset: data_config has no 'ksp11' entry (ksp11.workspace.data_config sets it from the "
                      'encoder config); using the DEFAULT_KSP11 key-frame settings')            # FABLE-REVIEW
            self.cfg11 = ksp11_data_config(user)
            sampler = self.prompt_dataset.sampler
            if self.cfg11['slow'] == 'on':
                for key in (self.cfg11['world_key'], self.cfg11['wrist_key']):
                    if key not in sampler.rgb_keys:
                        raise ValueError(f'ksp11: camera {key!r} is not a prompt camera {list(sampler.rgb_keys)}')
                if WIDTH_KEY not in sampler.prepared_replay_buffer:
                    _loud(f'KSP11Dataset: the replay has no {WIDTH_KEY!r}; gripper events from the commanded gripper '
                          'channel of the prompt actions (spec §1.2 fallback)')

        def _prompt(self, prompt_index: int, rng: Optional[np.random.Generator]):
            """ksp9's (prompt dict, logical chunk frames, augmentation record) + metadata['ksp11_kf'] (slow on)."""
            prompt, frames, rec = super()._prompt(prompt_index, rng)
            if self.cfg11['slow'] == 'on':
                import torch
                blk = training_keyframes(self, prompt, int(prompt_index), rng)
                prompt['metadata'][KF_META] = {k: torch.as_tensor(v) for k, v in blk.items()}
            return prompt, frames, rec
else:
    def __getattr__(name):
        if name == 'KSP11Dataset':
            raise ImportError(f'ksp11.data.KSP11Dataset needs torch + behavior_prompting ({_BASE_ERROR})')
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


__all__ = ['SRC_META', 'ksp11_data_defaults', 'ksp11_data_config', 'segment_bounds', 'source_lowdim', 'source_command',
           'native_raw_frames', 'decode_like_prompt', 'prompt_episode_uid', 'training_keyframes', 'KSP11Dataset']
