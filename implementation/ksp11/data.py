"""KSP v11 training batches (agent B): the ksp9 batches (R1 shared-prompt batching by task, prompt tempo augmentation
of D, world images / masks, partner D') + the ksp11_kf key-frame block on every prompt (brief §6, spec §1.2 / §3.2).

prompt['metadata']['ksp11_kf'] = ksp11.keyframes.pack_events dict, built by ksp11.eval.keyframe_block - the SAME builder
as the evaluation side (ksp11.eval.attach_keyframes), so training and evaluation detect events and pack them identically:
    steps / src_chunk / kind / valid (8,)  gripper close / open onsets of the SOURCE demo (the prompt's own episode,
                                           un-augmented): replay key `gripper_states` (T, 2) finger qpos -> opening
                                           width q0 - q1 -> the encoder's kf_event_rule (v11_1: keyframes.
                                           gripper_events_v111 with kf_grip_open_frac / kf_grip_min_dwell; v11_0: the
                                           oracle_events hysteresis kf_grip_delta); steps in the source demo's (R1
                                           logical) timeline; events beyond 8 dropped in time order
    event_rule (4,) float64                v11.1b: the rule the events were detected with (keyframes.event_rule_record;
                                           the encoder refuses a block whose rule is not its own)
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
    v11.1 (spec §2.9; contract in ksp11.keyframes.pack_events):
    agentview_world (8, 3, H, W) float32 [0, 1] + has_world (8,) bool   the robot-free world view at each native event
                                           step: the dataset's world image reader (ksp9 `_world` = WorldImageReader of
                                           obs/agentview_world_256, or of the plate key for world_image masked_plate)
                                           .read(prompt uid, event steps) -> upright uint8 -> eval.world_like_prompt (the
                                           agentview frames' size / orientation / range). No world image reader (world_image
                                           masked, render missing) -> zeros, has_world False (one loud warning at init)
    with data_config['ksp11']['labels_root'] (simulator labels, tools/ksp11/labels.py; None = no label keys anywhere):
    obj_idx (8,) / obj_pos_chunks (n, n_obj, 3) / ee_pos_chunks (n, 3) / n_obj (1,)   of the prompt demo: the object
                                           nearest the end effector at each event step; positions at the prompt's chunk
                                           frames (ksp9 _prompt's logical frames of the shown images, so augmented prompts
                                           stay aligned), logical -> stored through the world / mask reader's map
Batch additions with labels_root (per QUERY row, the R1 rows of ksp9_query):
    ksp11_corr_px  (B, n_obj_max, 2) float32   agentview pixel (u col, v row, upright 256 frame) of every object at the
                                               row's LAST current frame (logical t + query_frame_offset, clamped to the
                                               segment: ksp9's rule for the query world images); NaN = missing / invisible
    ksp11_corr_vis (B, n_obj_max) bool         visible
    ksp11_corr_px_dst (B, n_obj_max, 2) float32 / ksp11_corr_vis_dst (B, n_obj_max) bool   v11.1b: the same at each
                                               object's NEXT REST from that frame (tools/ksp11/labels.py
                                               DemoLabels.px_dst_at, corr_rest_window / corr_rest_eps): the destination
                                               target of release / transit_end candidates (corr_dst_target next_rest)
    ksp11_ee_px (B, 2) float32 / ksp11_ee_vis (B,) bool   v11.2 (readout_offset): the end effector's agentview pixel
                                               (upright 256 frame, NaN = missing) at the same stored frame
                                               (query_label_step; DemoLabels.ee_px_at), whatever corr_dst_target; the
                                               encoder's training e when readout_offset is on, stripped otherwise
    Object order = the task's obj_names order of the label files (the prompt demo's; every query demo of the batch must
    agree, else ValueError); n_obj_max = the batch maximum (padding NaN / False). The names never enter the batch: they
    are the dataset attribute ksp11_obj_names {task name: [names]}.
The block's tensors have no batch dim; ksp9's __getitem__ adds it (add_batch_dim) like every prompt entry -> (1, 8, ...).
No torch random number is drawn here, so the batch stream is exactly the ksp9 dataset's (the L2 regression compares the
two on the same batches).
Knobs: self.cfg9['ksp11'] (set by ksp11.workspace.data_config = ksp11_data_entry of the resolved encoder config:
kf_grip_delta, kf_random, kf_wrist, world_key, wrist_key, n_kf_max, slow; v11.1b kf_event_rule, kf_grip_open_frac,
kf_grip_min_dwell, corr_rest_window, corr_rest_eps) + labels_root (from cfg.ksp9_data.ksp11_labels_root, i.e.
self.cfg9['ksp11_labels_root'], which tools/ksp11/train_ksp11.py --labels-root writes); slow off -> no block (the encoder
never reads it) and no label keys. Set `data_config` (class attribute) through ksp11.workspace before construction,
exactly as ksp9.
KSP11Dataset needs torch + behavior_prompting (server); the helpers above it are pure (CPU tests with a fake sampler).
"""

from __future__ import annotations

import warnings
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import config as C
from . import keyframes as KF
from .history import HISTORY_KEY, history_steps
from .eval import KF_META, WIDTH_KEY, block_seed, keyframe_block, labels_module

try:                                    # server: torch + behavior_prompting (the dataset class below)
    from ksp9.data import KSP9CrossEpisodeBatchedByTaskDataset as _KSP9Dataset
    _BASE_ERROR = None
except ImportError as _exc:             # CPU tests: the pure helpers stay importable, KSP11Dataset does not exist
    _KSP9Dataset, _BASE_ERROR = None, f'{type(_exc).__name__}: {_exc}'

SRC_META = 'ksp9_src_chunk'
LABELS_ROOT_KEY9 = 'ksp11_labels_root'   # cfg.ksp9_data key (the workspace copies cfg.ksp9_data into the data config)
# EXEC-FIX aug plumbing (Fable 2026-10-20 b): the label root of the relocation-aug episodes (train_ksp11.py
# --aug-labels-root); with it the store is labels.MultiRootLabelStore([labels root, aug labels root])
AUG_LABELS_ROOT_KEY9 = 'ksp11_aug_labels_root'
CORR_PX, CORR_VIS = 'ksp11_corr_px', 'ksp11_corr_vis'
CORR_PX_DST, CORR_VIS_DST = 'ksp11_corr_px_dst', 'ksp11_corr_vis_dst'      # v11.1b: the objects' next-rest pixels
EE_PX, EE_VIS = 'ksp11_ee_px', 'ksp11_ee_vis'          # v11.2: the end effector's pixel (readout_offset, training)


# ------------------------------------------------------------------------------------------------ configuration
def ksp11_data_entry(enc: dict) -> dict:
    """The 'ksp11' entry of the data config of a RESOLVED encoder config (ksp11.config.resolve): what
    ksp11.workspace.data_config writes - one source of truth for the event detection and the label rows the encoder
    expects (v11.1b: kf_event_rule / kf_grip_open_frac / kf_grip_min_dwell, corr_rest_window / corr_rest_eps)."""
    return dict(kf_grip_delta=float(enc['kf_grip_delta']), kf_random=int(enc['kf_random']), kf_wrist=enc['kf_wrist'],
                world_key=enc['world_key'], wrist_key=enc['ego_key'], n_kf_max=int(KF.N_KF_MAX), slow=enc['slow'],
                kf_event_rule=str(enc['kf_event_rule']), kf_grip_open_frac=float(enc['kf_grip_open_frac']),
                kf_grip_min_dwell=int(enc['kf_grip_min_dwell']), corr_rest_window=int(enc['corr_rest_window']),
                corr_rest_eps=float(enc['corr_rest_eps']), r_selection=enc.get('r_selection', 'hard'),
                r_history_frames=int(enc.get('r_history_frames', 4)),
                r_history_seconds=float(enc.get('r_history_seconds', 1.0)),
                r_history_dt=float(enc.get('r_history_dt', 0.05)))


def ksp11_data_defaults() -> dict:
    """The 'ksp11' entry of the data config from DEFAULT_KSP11 (= ksp11.workspace.data_config of a default encoder)."""
    return dict(ksp11_data_entry(C.DEFAULT_KSP11), labels_root=None)


def ksp11_data_config(user: Optional[dict]) -> dict:
    """Defaults updated with the workspace's 'ksp11' entry; invalid values are errors. Keys this dataset does not use
    (a later workspace addition) are ignored with a loud warning, so the producer may grow the entry without breaking
    training.                                                                                       # FABLE-REVIEW
    labels_root: None (no simulator labels) or the label root directory (tools/ksp11/labels.py layout)."""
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
    # v11.1b: the event rule (keyframes' own range checks) and the next-rest label parameters
    if out['kf_event_rule'] not in KF.EVENT_RULES:
        raise ValueError(f"ksp11 data kf_event_rule must be one of {KF.EVENT_RULES}, got {out['kf_event_rule']!r}")
    _, out['kf_grip_open_frac'], out['kf_grip_min_dwell'], _ = KF._event_args(
        out['kf_grip_delta'], out['kf_grip_open_frac'], out['kf_grip_min_dwell'], KF.OPEN_ONSET_WINDOW)
    win, eps = out['corr_rest_window'], out['corr_rest_eps']
    if isinstance(win, bool) or int(win) != win or int(win) < 1:
        raise ValueError(f'ksp11 data corr_rest_window must be an integer >= 1, got {win!r}')
    if isinstance(eps, bool) or not float(eps) > 0:
        raise ValueError(f'ksp11 data corr_rest_eps must be > 0, got {eps!r}')
    out['corr_rest_window'], out['corr_rest_eps'] = int(win), float(eps)
    root = out['labels_root']
    if root is not None and (not isinstance(root, str) or not root.strip()):
        raise ValueError(f'ksp11 data labels_root must be None or a directory path, got {root!r}')
    return out


def ksp11_user_config(cfg9: dict) -> dict:
    """The dataset's 'ksp11' entry: data_config['ksp11'] (the workspace's, from the encoder config) + labels_root from
    cfg.ksp9_data.ksp11_labels_root (= cfg9['ksp11_labels_root']; the launcher's --labels-root). Both given and
    different -> ValueError."""
    user = dict(cfg9.get('ksp11') or {})
    root9 = cfg9.get(LABELS_ROOT_KEY9)
    if root9 is not None:
        root9 = str(root9)
        if user.get('labels_root') not in (None, root9):
            raise ValueError(f"ksp11 labels root given twice: data_config['ksp11']['labels_root'] = "
                             f"{user['labels_root']!r}, ksp9_data.{LABELS_ROOT_KEY9} = {root9!r}")
        user['labels_root'] = root9
    return user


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


def stored_index(replay, uid: str, logical) -> np.ndarray:
    """Logical -> stored frame of episode uid: pure twin of ksp9.data.MaskReader.stored_index (the replay's causal
    obs_source_index; identity when the replay has no causal record). The dataset uses its world / mask reader's own
    method when it has one; this twin only when it has neither."""
    logical = np.asarray(logical, np.int64)
    try:
        rec = replay.get_causal_indices(uid)
    except (ValueError, AttributeError):
        return logical
    src = np.asarray(rec.obs_source_index, np.int64)
    return src[np.clip(logical, 0, len(src) - 1)]


def training_keyframes(ds, prompt: dict, prompt_index: int, rng: Optional[np.random.Generator], frames=None, *,
                       world_reader=None, labels=None, stored: Optional[Callable] = None) -> dict:
    """The (numpy) ksp11_kf block of one training prompt (see the module docstring). ds: the dataset (cfg11,
    prompt_dataset, _prompt_indices, _task_to_episode, _episode_uids); prompt: ksp9's prompt dict (obs (n, ...),
    metadata ksp9_src_chunk); rng: the item's dataset rng (None with p_aug 0); frames: ksp9 _prompt's logical frames of
    the chunks' shown images (None: the first step of each source chunk).
    v11.1: world_reader.read(uid, logical steps) -> (E, 3, h, w) upright uint8 (ksp9.data.WorldImageReader; None = no
    world view); labels = the prompt demo's tools/ksp11/labels.DemoLabels (None = no label fields); stored(uid, logical)
    -> stored frames (the reader's map; identity when None) indexes the label arrays. obj_pos_chunks / ee_pos_chunks
    are sampled at `frames` (the shown image of each chunk), not at src_map * chunk_n.             # FABLE-REVIEW"""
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
    if frames is not None and len(_np1(frames)) != n:
        raise ValueError(f'{len(_np1(frames))} chunk frames for {n} prompt chunks')
    uid = prompt_episode_uid(ds, prompt_index)
    qpos = source_lowdim(sampler, task_idx, WIDTH_KEY)
    command = None if qpos is not None else source_command(sampler, task_idx)   # spec §1.2 no-width fallback

    def read(steps, keys: Sequence[str]) -> Dict[str, np.ndarray]:
        raw = native_raw_frames(sampler, task_idx, steps)
        missing = [k for k in keys if k not in raw]
        if missing:
            raise ValueError(f'ksp11: the prompt sampler returned no {missing} frames (RGB ignored?)')
        return decode_like_prompt(ds.prompt_dataset, prompt_index, {k: raw[k] for k in keys})
    read_world = None if world_reader is None else (lambda steps: world_reader.read(uid, steps))
    label_index = None if stored is None else (lambda f: stored(uid, f))
    return keyframe_block(qpos, read, delta=float(c['kf_grip_delta']), seed=block_seed(rng, uid), src_map=src,
                          chunk_n=chunk_n, n_max=int(c['n_kf_max']), world_key=c['world_key'],
                          wrist_key=c['wrist_key'], read_wrist=c['kf_wrist'] != 'none',
                          frame_shape=tuple(int(x) for x in ref.shape[-3:]), command=command, read_world=read_world,
                          labels=labels, label_index=label_index, chunk_frames=None if frames is None else _np1(frames),
                          events=C.event_config(c))


def query_rows(ds, query_index) -> np.ndarray:
    """(B, 3) int64 (logical t, episode, replay segment) of the batch's query rows (batch metadata ksp_query_index ->
    ds._query_indices, exactly as ksp9's __getitem__)."""
    rows = query_index.tolist() if hasattr(query_index, 'tolist') else list(query_index)
    return np.asarray([ds._query_indices[int(r)][:3] for r in rows], np.int64).reshape(-1, 3)


def query_history(ds, batch: dict, trip: np.ndarray, prompt_index: int) -> dict:
    """Read only actual past query observations through the existing replay decoder.

    Group source reads by replay segment; use the shared prompt decoder solely
    for RGB orientation/resize and low-dimensional conversion, never its demo.
    """
    import torch
    cfg = ds.cfg11
    frames = int(cfg['r_history_frames'])
    keys = (cfg['world_key'], cfg['wrist_key'], 'ee_pos', 'ee_ori', 'gripper_states')
    lengths = ds.dataset.replay_buffer.task_lengths
    plans, masks, offsets = [], [], []
    for t, _, seg in trip:
        cur = min(int(t) + int(ds.cfg9.get('query_frame_offset', 0)), int(lengths[int(seg)]) - 1)
        indices, valid, times = history_steps(cur, frames, cfg['r_history_seconds'], cfg['r_history_dt'])
        plans.append(indices)
        masks.append(valid)
        offsets.append(times)
    plans, masks = np.stack(plans), np.stack(masks)
    obs = {key: np.zeros((len(trip), frames, *batch['obs'][key].shape[2:]), np.float32) for key in keys}
    for seg in np.unique(trip[:, 2]):
        rows = np.flatnonzero(trip[:, 2] == seg)
        wanted = np.unique(plans[rows][masks[rows]])
        raw = native_raw_frames(ds.prompt_dataset.sampler, int(seg), wanted)
        decoded = decode_like_prompt(ds.prompt_dataset, prompt_index, {key: raw[key] for key in keys})
        for row in rows:
            cols = np.flatnonzero(masks[row])
            source = np.searchsorted(wanted, plans[row, cols])
            for key in keys:
                obs[key][row, cols] = decoded[key][source]
    # Reuse the exact current input of this batch; prior frames use the same decoder.
    for key in keys:
        current = batch['obs'][key][:, -1]
        obs[key][:, -1] = current.numpy() if hasattr(current, 'numpy') else np.asarray(current)
    return dict(obs={key: torch.as_tensor(value) for key, value in obs.items()},
                valid=torch.as_tensor(masks), offsets=torch.as_tensor(np.stack(offsets)))


def query_label_step(t: int, seg: int, uid: str, lengths, offset: int, stored: Optional[Callable]) -> int:
    """The STORED label frame of a query row's LAST current frame: logical min(t + offset, segment length - 1) (ksp9's
    rule for the query world images) through stored(uid, [logical]) (None = identity). One rule for every label row
    (query_corr_labels, query_ee_labels)."""
    cur = min(int(t) + int(offset), int(np.asarray(lengths, np.int64).reshape(-1)[int(seg)]) - 1)
    return cur if stored is None else int(np.asarray(stored(uid, [cur]), np.int64).reshape(-1)[0])


def query_ee_labels(trip, episode_uids, lengths, offset: int, load: Callable,
                    stored: Optional[Callable]) -> Tuple[np.ndarray, np.ndarray]:
    """v11.2 readout_offset label rows (ksp11_ee_px (B, 2) float32, ksp11_ee_vis (B,) bool) of the query rows trip (B, 3)
    = (t, episode, segment): the end effector's agentview pixel (u col, v row, upright 256 frame; NaN = missing /
    invisible) at the row's stored current frame (query_label_step = the frame of ksp11_corr_px) from
    labels.ee_px_at. load(uid) -> DemoLabels."""
    trip = np.asarray(trip, np.int64).reshape(-1, 3)
    px = np.full((len(trip), 2), np.nan, np.float32)
    vis = np.zeros(len(trip), bool)
    for b, (t, ep, seg) in enumerate(trip):
        uid = str(episode_uids[int(ep)])
        p, v = load(uid).ee_px_at(query_label_step(t, seg, uid, lengths, offset, stored))
        px[b], vis[b] = p, bool(v)
    return px, vis


def query_corr_labels(trip, episode_uids, lengths, offset: int, load: Callable, stored: Optional[Callable],
                      names: Sequence[str], prompt_uid: Optional[str] = None, *, rest_window: Optional[int] = None,
                      rest_eps: Optional[float] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(ksp11_corr_px (B, n_obj_max, 2) float32, ksp11_corr_vis (B, n_obj_max) bool, ksp11_corr_px_dst (B, n_obj_max, 2)
    float32, ksp11_corr_vis_dst (B, n_obj_max) bool) of the query rows trip (B, 3) = (t, episode, segment): the
    agentview pixels / visibility of every object at the row's LAST current frame = logical min(t + offset, segment
    length - 1) (ksp9's rule for the query world images), mapped to the stored frame s by stored(uid, logical) (None =
    identity) -> labels.px_at(s) (NaN where invisible / missing); v11.1b the _dst rows = labels.px_dst_at(s, window =
    rest_window, eps = rest_eps) = each object's pixel at its NEXT REST from s (where a carried object will be put down;
    defaults: DEFAULT_KSP11 corr_rest_window / corr_rest_eps). load(uid) -> DemoLabels (FileNotFoundError naming the
    uid). names: the prompt demo's (the task's) obj_names order; a query demo with another order is a ValueError (no
    silent re-indexing). n_obj_max = the batch maximum (padding NaN / False), the same for all four rows. # FABLE-REVIEW"""
    window = int(C.DEFAULT_KSP11['corr_rest_window'] if rest_window is None else rest_window)
    eps = float(C.DEFAULT_KSP11['corr_rest_eps'] if rest_eps is None else rest_eps)
    trip = np.asarray(trip, np.int64).reshape(-1, 3)
    names = [str(x) for x in names]
    lengths = np.asarray(lengths, np.int64).reshape(-1)
    rows = []
    for t, ep, seg in trip:
        uid = str(episode_uids[int(ep)])
        lab = load(uid)
        if [str(x) for x in lab.names] != names:
            raise ValueError(f'ksp11 labels: the object order of query demo {uid!r} {list(lab.names)} differs from '
                             f'that of the prompt demo {prompt_uid!r} {names} (same task; tools/ksp11/labels.py check)')
        s = query_label_step(t, seg, uid, lengths, offset, stored)
        rows.append(lab.px_at(s) + lab.px_dst_at(s, window=window, eps=eps))
    n_max = max([len(names)] + [len(v) for _, v, _, _ in rows])
    px = np.full((len(rows), n_max, 2), np.nan, np.float32)
    vis = np.zeros((len(rows), n_max), bool)
    px_dst, vis_dst = px.copy(), vis.copy()
    for b, (p, v, pd, vd) in enumerate(rows):
        px[b, :len(v)], vis[b, :len(v)] = p, v
        px_dst[b, :len(vd)], vis_dst[b, :len(vd)] = pd, vd
    return px, vis, px_dst, vis_dst


# ------------------------------------------------------------------------------------------------ dataset (server)
if _KSP9Dataset is not None:
    class KSP11Dataset(_KSP9Dataset):
        """KSP9CrossEpisodeBatchedByTaskDataset + the ksp11_kf block on every prompt. Set `data_config` (class
        attribute) through ksp11.workspace before construction (DEFAULT_DATA9 + cfg.ksp9_data + 'ksp11')."""

        data_config: Optional[dict] = None

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if self.cfg9.get('ksp11') is None:
                _loud("KSP11Dataset: data_config has no 'ksp11' entry (ksp11.workspace.data_config sets it from the "
                      'encoder config); using the DEFAULT_KSP11 key-frame settings')            # FABLE-REVIEW
            self.cfg11 = ksp11_data_config(ksp11_user_config(self.cfg9))
            sampler = self.prompt_dataset.sampler
            if self.cfg11['slow'] == 'on':
                for key in (self.cfg11['world_key'], self.cfg11['wrist_key']):
                    if key not in sampler.rgb_keys:
                        raise ValueError(f'ksp11: camera {key!r} is not a prompt camera {list(sampler.rgb_keys)}')
                if WIDTH_KEY not in sampler.prepared_replay_buffer:
                    _loud(f'KSP11Dataset: the replay has no {WIDTH_KEY!r}; gripper events from the commanded gripper '
                          'channel of the prompt actions (spec §1.2 fallback)')
            # v11.1 world view of the native event frames: ksp9's world IMAGE reader (never the feature cache _wcache)
            from ksp9.data import WorldImageReader
            reader = getattr(self, '_world', None)
            self.ksp11_world_reader = reader if isinstance(reader, WorldImageReader) else None
            if self.cfg11['slow'] == 'on' and self.ksp11_world_reader is None:
                _loud('KSP11Dataset: no world image reader (world_image masked or the robot-free render missing): '
                      'ksp11_kf agentview_world is zeros and has_world False for every event')   # FABLE-REVIEW
            # logical -> stored frames of the label files: the readers' map (= the world images' frames)  # FABLE-REVIEW
            base = reader if reader is not None else getattr(self, '_masks', None)
            if base is not None and callable(getattr(base, 'stored_index', None)):
                self.ksp11_stored_index = base.stored_index
            else:
                import functools
                self.ksp11_stored_index = functools.partial(stored_index, self.dataset.replay_buffer)
            self.ksp11_obj_names: Dict[str, List[str]] = {}     # task name -> obj_names order (labels)  # FABLE-REVIEW
            self._ksp11_root = None                             # labels on <=> a root (slow on)
            self._ksp11_store = None                            # created lazily per process (_ksp11_labels)
            self._ksp11_item = None
            root = self.cfg11['labels_root']
            aug_root = self.cfg9.get(AUG_LABELS_ROOT_KEY9)      # EXEC-FIX aug plumbing (Fable 2026-10-20 b)
            if aug_root is not None and root is None:
                raise ValueError(f'ksp9_data.{AUG_LABELS_ROOT_KEY9} without a labels root')
            self._ksp11_aug_root = None if aug_root is None else str(aug_root)
            if root is not None and self.cfg11['slow'] == 'on':
                store = self._ksp11_new_store(root)              # FileNotFoundError: not a directory
                uids = np.asarray(self._episode_uids)
                meta = getattr(self.dataset.replay_buffer, 'meta', None) or {}
                roles = np.asarray(meta.get('episode_roles', []))
                if len(roles) == len(uids) and getattr(self.dataset, 'role', None) is not None:
                    uids = uids[roles == self.dataset.role]     # the batches' episodes (the replay is role-filtered)
                uids = [str(u) for u in uids]
                missing = store.missing(uids)
                if missing:                                     # FABLE-REVIEW: every episode, before the first batch
                    raise FileNotFoundError(f'ksp11 labels: {len(missing)} of {len(uids)} episodes have no label file '
                                            f'under {root} (e.g. {missing[:3]}); tools/ksp11/labels.py check')
                self._ksp11_root = str(root)
                print(f'KSP11Dataset: simulator labels from {root} ({len(uids)} episodes): block obj_idx / '
                      f'obj_pos_chunks / ee_pos_chunks / n_obj, batch {CORR_PX} / {CORR_VIS} / {CORR_PX_DST} / '
                      f'{CORR_VIS_DST}', flush=True)
            elif root is not None:
                _loud(f'KSP11Dataset: labels_root {root} ignored (slow off)')                    # FABLE-REVIEW

        def __getstate__(self):
            """Pickled without the label store (tools/ksp11/labels.py is loaded by path, so a fresh process may not
            import its class by name): each process re-creates it from _ksp11_root on first use."""
            base = getattr(super(), '__getstate__', None)
            state = base() if base is not None else self.__dict__
            state = dict(state if state is not None else self.__dict__)
            state['_ksp11_store'] = None
            return state

        def _ksp11_new_store(self, root):
            """LabelStore(root), or with an aug labels root the two-root store (each uid in exactly one root)."""
            if getattr(self, '_ksp11_aug_root', None) is None:
                return labels_module().LabelStore(root)
            return labels_module().MultiRootLabelStore([root, self._ksp11_aug_root])

        def _ksp11_labels(self, uid: str):
            if self._ksp11_store is None:
                self._ksp11_store = self._ksp11_new_store(self._ksp11_root)
            return self._ksp11_store.load(str(uid))

        def _prompt(self, prompt_index: int, rng: Optional[np.random.Generator]):
            """ksp9's (prompt dict, logical chunk frames, augmentation record) + metadata['ksp11_kf'] (slow on)."""
            prompt, frames, rec = super()._prompt(prompt_index, rng)
            if self.cfg11['slow'] == 'on':
                import torch
                uid = prompt_episode_uid(self, int(prompt_index))
                labels = None if self._ksp11_root is None else self._ksp11_labels(uid)
                blk = training_keyframes(self, prompt, int(prompt_index), rng, frames,
                                         world_reader=self.ksp11_world_reader, labels=labels,
                                         stored=self.ksp11_stored_index)
                prompt['metadata'][KF_META] = {k: torch.as_tensor(v) for k, v in blk.items()}
                self._ksp11_item = dict(uid=uid, names=None if labels is None else list(labels.names),
                                       prompt_index=int(prompt_index))
            return prompt, frames, rec

        def __getitem__(self, idx):
            """ksp9's batch + (labels) ksp11_corr_px / ksp11_corr_vis of its query rows (module docstring)."""
            import torch
            self._ksp11_item = None
            batch = super().__getitem__(idx)
            if self.cfg11['r_selection'] == 'short_history':
                trip = query_rows(self, batch['metadata']['ksp_query_index'])
                batch[HISTORY_KEY] = query_history(self, batch, trip, self._ksp11_item['prompt_index'])
                flags = getattr(self, '_is_aug', None)
                batch['metadata']['ksp11_query_is_aug'] = torch.as_tensor(
                    np.zeros(len(trip), bool) if flags is None else flags[trip[:, 2].astype(np.int64)])
            if self._ksp11_root is None:
                return batch
            item = self._ksp11_item
            if item is None or item['names'] is None:
                raise RuntimeError('KSP11Dataset: the prompt of this batch carried no labels (ksp9 _prompt not called?)')
            trip = query_rows(self, batch['metadata']['ksp_query_index'])
            px, vis, px_dst, vis_dst = query_corr_labels(
                trip, self._episode_uids, self.dataset.replay_buffer.task_lengths,
                int(self.cfg9.get('query_frame_offset', 0)), self._ksp11_labels, self.ksp11_stored_index,
                item['names'], prompt_uid=item['uid'], rest_window=int(self.cfg11['corr_rest_window']),
                rest_eps=float(self.cfg11['corr_rest_eps']))
            batch[CORR_PX], batch[CORR_VIS] = torch.as_tensor(px), torch.as_tensor(vis)
            batch[CORR_PX_DST], batch[CORR_VIS_DST] = torch.as_tensor(px_dst), torch.as_tensor(vis_dst)
            # v11.2: the end effector's pixel at the same stored frame, whenever labels are present (consumed by the
            # encoder under readout_offset on, stripped by KSP11Policy otherwise)
            ee_px, ee_vis = query_ee_labels(trip, self._episode_uids, self.dataset.replay_buffer.task_lengths,
                                            int(self.cfg9.get('query_frame_offset', 0)), self._ksp11_labels,
                                            self.ksp11_stored_index)
            batch[EE_PX], batch[EE_VIS] = torch.as_tensor(ee_px), torch.as_tensor(ee_vis)
            self.ksp11_obj_names[str(batch['metadata']['task_name'])] = list(item['names'])
            return batch
else:
    def __getattr__(name):
        if name == 'KSP11Dataset':
            raise ImportError(f'ksp11.data.KSP11Dataset needs torch + behavior_prompting ({_BASE_ERROR})')
        raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


__all__ = ['SRC_META', 'LABELS_ROOT_KEY9', 'AUG_LABELS_ROOT_KEY9', 'CORR_PX', 'CORR_VIS', 'CORR_PX_DST', 'CORR_VIS_DST',
           'EE_PX', 'EE_VIS',
           'ksp11_data_entry', 'ksp11_data_defaults', 'ksp11_data_config',
           'ksp11_user_config', 'segment_bounds', 'source_lowdim', 'source_command', 'native_raw_frames',
           'decode_like_prompt', 'prompt_episode_uid', 'stored_index', 'training_keyframes', 'query_rows',
           'query_label_step', 'query_ee_labels', 'query_corr_labels', 'KSP11Dataset']
