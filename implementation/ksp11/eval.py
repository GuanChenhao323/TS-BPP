"""KSP v11 evaluation integration for tools/ksp/eval_run.py (--policy-kind ksp11; agent B), and the ksp11_kf block
builder shared with the training dataset (ksp11.data imports it: train and eval build the block with ONE code path).

The ksp11_kf key-frame block (ksp11.keyframes.pack_events; contract with ksp11.policy, brief §6 / §7):
    events    gripper close / open onsets (grasp / release) of the SOURCE demo, detected on its full-rate gripper width
              (obs `gripper_states` = (T, 2) finger qpos -> width q0 - q1, keyframes.gripper_event_steps = ksp.eval.
              oracle_events with hysteresis kf_grip_delta); without a width the commanded gripper channel (spec §1.2)
    frames    the native 20 Hz frames of agentview / wrist at the first N_KF_MAX event steps, read through the SAME image
              source and decode as the prompt's 1 Hz frames (eval: the rollout's prompt accessor, canonical_256 via
              --image-root; training: the prompt sampler's replay arrays) -> CHW float32 in [0, 1], 224 px.
              NO image transform and NO normalisation (KSP11Policy normalises, spatial.prepare applies BPP's transform)
    src_map   prompt chunk -> source chunk of its shown frame (ksp9.augment.chunk_source_chunks of the transformed
              ChunkedPrompt, = the training metadata ksp9_src_chunk; identity without a transform; -1 for a chunk taken
              from a second source demo (surgery transforms): no event of the primary demo maps there)
    seed      evaluation: sha256(prompt episode uid)[:8] (keyframes.seed_from_uid, brief §0); training: the dataset rng
Pure (numpy; CPU tests): source_events, source_chunk_map, keyframe_block, kf_summary, SourceAccessor, attach_keyframes,
choose_state_key, check_target. Server (lazy torch / LIBERO imports): peek_checkpoint, make_engine (the ksp10 engine =
ksp9 recorder + ksp10 trace, plus res['ksp11'] = trace.summarize_trace11 per trial). The trace summaries are agent A's
(ksp11/trace.py), re-exported here.
"""

from __future__ import annotations

import warnings
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ksp.eval import oracle_events as OE
from ksp9 import augment as A9

from . import keyframes as KF

try:                                    # agent A's slow-path trace summaries; eval imports cleanly without trace.py
    from .trace import summarize_trace11, trace_summary11
except ImportError as _exc:
    _TRACE_ERROR = f'{type(_exc).__name__}: {_exc}'

    def summarize_trace11(*args, **kwargs):
        raise ImportError(f'ksp11.trace is required for the ksp11 rollout trace ({_TRACE_ERROR})')

    def trace_summary11(*args, **kwargs):
        raise ImportError(f'ksp11.trace is required for the ksp11 trial summary ({_TRACE_ERROR})')

KF_META = 'ksp11_kf'                    # prompt metadata key of the block (= ksp11.policy.KF_META)
WIDTH_KEY = 'gripper_states'            # BPP LIBERO shape_meta obs key: finger qpos [x, -y] (robot0_gripper_qpos)
WORLD_KEY = 'agentview_rgb'             # = ksp11 config world_key (ksp9) default
WRIST_KEY = 'eye_in_hand_rgb'           # = ksp11 config ego_key (ksp10) default = KSP11ObsEncoder.wrist_key
STATE_KEYS = ('ema_model', 'model')


def _numpy(x) -> np.ndarray:
    """torch tensor (any device) or array-like -> numpy (no torch import: duck-typed)."""
    if hasattr(x, 'detach'):
        return x.detach().cpu().numpy()
    return np.asarray(x)


# ------------------------------------------------------------------------------------------------ the block (pure)
def source_events(qpos=None, delta: float = 0.01, *, command=None) -> List[Tuple[int, str]]:
    """[(source step, 'grasp' | 'release')] of one source demo, in time order: the gripper width events
    (keyframes.gripper_event_steps on keyframes.gripper_width(qpos); qpos (T, 2) finger positions, (T, 1) or (T,) a
    width); without a width the commanded gripper channel (> 0 closed; oracle_events.gripper_events_from_command, spec
    §1.2 fallback - LIBERO always has the width, both sides use the same rule)."""
    if qpos is not None:
        return KF.gripper_event_steps(KF.gripper_width(np.asarray(qpos)), float(delta))
    if command is not None:
        evs = OE.gripper_events_from_command(np.asarray(command, np.float64).reshape(-1))
        return [(int(e['step']), KF.EVENT_KIND[e['kind']]) for e in evs]
    raise ValueError("ksp11 gripper events need the source demo's gripper width (gripper_states) or its command")


def block_seed(rng: Optional[np.random.Generator], prompt_uid) -> np.ndarray:
    """Seed bytes (8,) uint8 of the random control candidates. Evaluation (rng None): sha256(prompt episode uid)[:8]
    (keyframes.seed_from_uid, brief §0). Training: 8 bytes drawn from the item's dataset rng (brief §0, as ksp9's tempo
    augmentation) AFTER the augmentation has drawn (its draws are unchanged); a training item without an rng (p_aug 0:
    ksp9 then draws no torch number, the batch stream stays R1's) gets the evaluation rule.          # FABLE-REVIEW"""
    if rng is None:
        return KF.seed_from_uid(str(prompt_uid))
    return np.asarray(rng.integers(0, 256, size=8, dtype=np.uint8), np.uint8)


def source_chunk_map(n_chunks: int, cp=None, chunk_n: int = 20) -> np.ndarray:
    """(n,) int64 source chunk of every prompt chunk: identity without a transform, else
    ksp9.augment.chunk_source_chunks(cp) (= cp.frames // chunk_n, the training metadata ksp9_src_chunk). Chunks of a
    second source demo (cp.sources != 0, prompt surgery) -> -1: the block's events are the PRIMARY demo's, so they
    never map onto another demo's chunk.                                                            # FABLE-REVIEW"""
    n = int(n_chunks)
    if cp is None:
        return np.arange(n, dtype=np.int64)
    src = np.asarray(A9.chunk_source_chunks(cp, int(chunk_n)), np.int64).reshape(-1).copy()
    sources = getattr(cp, 'sources', None)
    if sources is not None:
        src[np.asarray(sources, np.int64).reshape(-1) != 0] = -1
    if len(src) != n:
        raise ValueError(f'transformed prompt has {len(src)} chunks, the prompt dict {n}')
    return src


def keyframe_block(qpos, read_frames: Callable, *, delta: float, seed, src_map=None, chunk_n: int = 20,
                   n_max: int = KF.N_KF_MAX, world_key: str = WORLD_KEY, wrist_key: str = WRIST_KEY,
                   read_wrist: bool = True, frame_shape: Sequence[int] = (3, 224, 224), command=None) -> dict:
    """The ksp11_kf block of one prompt (numpy, keyframes.pack_events): events of the source demo (source_events), the
    native frames of the first n_max of them via read_frames(steps (E,) int64, keys) -> {key: (E, 3, H, W) float32}
    (the caller's reader = the prompt frames' own source and decode), seed bytes, src_map, n_events = all detected.
    Events beyond n_max are dropped in time order (pack_events' fixed slots).
    kf_wrist 'none' (read_wrist False): the wrist slots stay zero, no wrist read (the encoder never reads them).
                                                                                                    # FABLE-REVIEW"""
    events = source_events(qpos, delta, command=command)
    use = events[:int(n_max)]
    if use:
        steps = np.asarray([s for s, _ in use], np.int64)
        keys = (world_key, wrist_key) if read_wrist else (world_key,)
        got = read_frames(steps, keys)
        av = np.asarray(got[world_key], np.float32)
        wr = np.asarray(got[wrist_key], np.float32) if read_wrist else np.zeros_like(av)
        if av.ndim != 4 or av.shape[0] != len(use) or wr.shape != av.shape:
            raise ValueError(f'native frames {av.shape} / {wr.shape} for {len(use)} events (expected (E, 3, H, W))')
    else:
        # no event: one zero row only carries the frame shape into pack_events (it reads no row without events)
        av = wr = np.zeros((1,) + tuple(int(x) for x in frame_shape), np.float32)
    return KF.pack_events(use, av, wr, seed=seed, src_map=src_map, chunk_n=int(chunk_n), n_max=int(n_max),
                          n_detected=len(events))


def kf_summary(blk: dict) -> dict:
    """JSON record of a ksp11_kf block (numpy or torch, with or without a leading batch dim): detected and packed event
    counts, (step, kind) and source chunk of the packed events, whether src_map is the identity, the seed (hex)."""
    b = {k: _numpy(v) for k, v in blk.items() if k not in ('agentview', 'wrist')}
    ev = KF.unpack_events(b)
    valid = np.asarray(b['valid']).reshape(-1).astype(bool)
    out = dict(n_events=int(np.asarray(b['n_events']).reshape(-1)[0]), n_packed=len(ev),
               events=[[int(s), k] for s, k in ev],
               src_chunks=[int(x) for x in np.asarray(b['src_chunk']).reshape(-1)[valid]],
               seed=bytes(np.asarray(b['seed'], np.uint8).reshape(-1).tolist()).hex())
    src = b.get('src_map')
    if src is not None:
        s = np.asarray(src, np.int64).reshape(-1)
        out.update(n_chunks=int(len(s)), src_map_identity=bool(np.array_equal(s, np.arange(len(s)))),
                   src_map_other_source=int((s < 0).sum()))
    return out


# ------------------------------------------------------------------------------------------------ eval side (pure)
class SourceAccessor:
    """One prompt demo of a ksp.eval.libero_rollout.PromptSource: get(frames) = the rollout's frame accessor
    (PromptSource.accessor: the prompt's replay arrays, canonical_256 after --image-root, BPP's decode), lowdim(key) =
    the full-rate low-dim obs (PromptSource.raw_lowdim; the same logical timeline as get and raw_actions under both
    time protocols), raw_actions(), episode_uid."""

    def __init__(self, psource, prompt_index: int):
        self.source, self.prompt_index = psource, int(prompt_index)
        self.get = psource.accessor(self.prompt_index)
        self.episode_uid = str(psource.episode_uid(self.prompt_index))

    def lowdim(self, key: str) -> np.ndarray:
        return np.asarray(self.source.raw_lowdim(self.prompt_index, key))

    def raw_actions(self) -> np.ndarray:
        return np.asarray(self.source.raw_actions(self.prompt_index))


def source_accessor(psource, prompt_index: int) -> SourceAccessor:
    return SourceAccessor(psource, prompt_index)


def _accessor_gripper(accessor, width_key: str):
    """(qpos or None, command or None) of the accessor's source demo (width first; the command channel otherwise)."""
    low = getattr(accessor, 'lowdim', None)
    if callable(low):
        try:
            q = low(width_key)
        except KeyError:
            q = None
        if q is not None:
            return np.asarray(q), None
    ra = getattr(accessor, 'raw_actions', None)
    acts = ra() if callable(ra) else ra
    if acts is None:
        raise ValueError(f'ksp11 attach_keyframes: the accessor has neither {width_key!r} nor raw actions')
    warnings.warn(f'ksp11 attach_keyframes: no {width_key!r} for the prompt demo; gripper events from the commanded '
                  'gripper channel (spec §1.2 fallback)')
    return None, np.asarray(acts)[:, -1]


def _like(blk: dict, ref) -> dict:
    """numpy block -> torch tensors on ref's device when the prompt dict holds torch tensors (eval_run's collated prompt
    on the GPU); numpy otherwise. torch is imported only then (CPU tests stay torch-free)."""
    if type(ref).__module__.split('.')[0] != 'torch':
        return blk
    import torch
    return {k: torch.as_tensor(v, device=ref.device) for k, v in blk.items()}


def attach_keyframes(prompt_dict: dict, accessor, *, chunk_n: int, delta: float, prompt_uid: Optional[str] = None,
                     transform_cp=None, n_max: int = KF.N_KF_MAX, world_key: str = WORLD_KEY,
                     wrist_key: str = WRIST_KEY, read_wrist: bool = True, width_key: str = WIDTH_KEY) -> dict:
    """The eval prompt dict (as built for KSP10Policy.prompt: obs {key: ([1,] n, ...)}, action, metadata) + the
    ksp11_kf block of its source demo under metadata['ksp11_kf'] (a NEW dict; the input is not mutated).
    accessor: get(frames) -> {key: images decoded like the prompt's 1 Hz frames} (required), lowdim(key) (the source
    demo's full-rate low-dim obs) and/or raw_actions() / raw_actions (command fallback), episode_uid (seed when
    prompt_uid is None) - SourceAccessor(psource, prompt_index) in eval_run. transform_cp: the final ChunkedPrompt of the
    trial (transform, static dedup, overlength handling applied) -> src_map; None = identity. seed =
    sha256(prompt_uid)[:8]. The block has no batch dim (the policy accepts both); torch on the prompt's device when the
    prompt is torch.                                                                                 # FABLE-REVIEW"""
    uid = prompt_uid if prompt_uid is not None else getattr(accessor, 'episode_uid', None)
    if uid is None:
        raise ValueError('attach_keyframes needs the prompt episode uid (seed of the random control candidates)')
    if not callable(getattr(accessor, 'get', None)):
        raise TypeError('attach_keyframes needs an accessor object with get(frames) (ksp11.eval.SourceAccessor('
                        'psource, prompt_index)), not the bare PromptSource.accessor function')
    ref = prompt_dict['obs'][world_key]
    shape = tuple(int(x) for x in ref.shape)
    if len(shape) not in (4, 5):
        raise ValueError(f'prompt obs {world_key!r} has shape {shape}; expected ([1,] n, 3, H, W)')
    n = shape[-4]
    src = source_chunk_map(n, transform_cp, chunk_n)
    qpos, command = _accessor_gripper(accessor, width_key)

    def read(steps, keys):
        got = accessor.get(np.asarray(steps, np.int64))
        return {k: _numpy(got[k]) for k in keys}
    blk = keyframe_block(qpos, read, delta=delta, seed=block_seed(None, uid), src_map=src, chunk_n=chunk_n,
                         n_max=n_max, world_key=world_key, wrist_key=wrist_key, read_wrist=read_wrist,
                         frame_shape=shape[-3:], command=command)
    out = dict(prompt_dict)
    out['metadata'] = dict(prompt_dict.get('metadata') or {}, **{KF_META: _like(blk, ref)})
    return out


# ------------------------------------------------------------------------------------------------ checkpoint (pure)
def choose_state_key(requested: str, available: Sequence[str]) -> Tuple[str, str]:
    """state_dicts key for a ksp11 checkpoint: libero_rollout.load_policy resolves 'auto' to the EMA weights only for
    ksp / ksp7 / ksp9 / ksp10 (and may not be edited), so eval_run resolves it here: 'auto' -> 'ema_model' when present
    (per-epoch EMA checkpoints hold only it), else 'model'; an explicit key must exist. -> (key, reason)."""
    keys = [str(k) for k in available]
    if requested != 'auto':
        if requested not in keys:
            raise ValueError(f'--state-key {requested!r} is not in the checkpoint state_dicts {keys}')
        return requested, 'requested'
    for key in STATE_KEYS:
        if key in keys:
            return key, f'auto: {key} present'
    raise ValueError(f'checkpoint state_dicts {keys} have neither ema_model nor model')


def check_target(target: str) -> None:
    if not str(target).startswith('ksp11.'):
        raise ValueError(f'--policy-kind ksp11 but the checkpoint model targets {target!r} '
                         '(expected ksp11.policy.KSP11Policy)')


# ------------------------------------------------------------------------------------------------ server side
def peek_checkpoint(checkpoint) -> dict:
    """cfg.model._target_ and the state_dicts keys of a checkpoint, without materialising its tensors (torch.load with
    mmap; a full load for legacy formats / old torch)."""
    import dill
    import torch
    try:                                  # mmap: no tensor is read (zipfile checkpoints, torch >= 2.1)  # FABLE-REVIEW
        payload = torch.load(str(checkpoint), map_location='cpu', pickle_module=dill, weights_only=False, mmap=True)
    except Exception:                     # legacy format / old torch / no mmap on the filesystem: a full CPU load
        payload = torch.load(str(checkpoint), map_location='cpu', pickle_module=dill, weights_only=False)
    model = payload['cfg'].model
    target = str(model.get('_target_', '')) if hasattr(model, 'get') else ''
    keys = sorted(str(k) for k in payload['state_dicts'].keys())
    del payload
    return dict(target=target, state_dicts=keys)


def make_engine(runner, policy, **kwargs):
    """The ksp10 rollout engine (ksp9 recorder: world view per control step, v9 trace; + res['ksp10']) + res['ksp11'] =
    summarize_trace11(t, rows, b) per trial (mirror of ksp10.eval.make_engine)."""
    from ksp10 import eval as k10e
    engine = k10e.make_engine(runner, policy, **kwargs)
    inner = engine.run_batch

    def run_batch(init_indices, prompt_batch, trial_cfgs, **kw):
        results = inner(init_indices, prompt_batch, trial_cfgs, **kw)
        rows = engine.recorder.__dict__.get('calls') or []
        H = runner.exec_action_horizon
        t = [i * H for i in range(len(rows))]
        for b, res in enumerate(results):
            if rows:
                res['ksp11'] = summarize_trace11(t, rows, b)
        return results
    engine.run_batch = run_batch
    return engine


__all__ = ['KF_META', 'WIDTH_KEY', 'WORLD_KEY', 'WRIST_KEY', 'source_events', 'block_seed', 'source_chunk_map',
           'keyframe_block', 'kf_summary', 'SourceAccessor', 'source_accessor', 'attach_keyframes', 'choose_state_key',
           'check_target', 'peek_checkpoint', 'make_engine', 'summarize_trace11', 'trace_summary11']
