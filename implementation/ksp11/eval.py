"""KSP v11 evaluation integration for tools/ksp/eval_run.py (--policy-kind ksp11; agent B), and the ksp11_kf block
builder shared with the training dataset (ksp11.data imports it: train and eval build the block with ONE code path).

The ksp11_kf key-frame block (ksp11.keyframes.pack_events; contract with ksp11.policy, brief §6 / §7):
    events    gripper close / open onsets (grasp / release) of the SOURCE demo, detected on its full-rate gripper width
              (obs `gripper_states` = (T, 2) finger qpos -> width q0 - q1, keyframes.gripper_event_steps with the
              encoder's kf_event_rule: v11_1 = keyframes.gripper_events_v111 (kf_grip_open_frac, kf_grip_min_dwell),
              v11_0 = ksp.eval.oracle_events with hysteresis kf_grip_delta); without a width the commanded gripper
              channel (spec §1.2). v11.1b: event_rule (4,) float64 = the rule used (keyframes.event_rule_record; the
              encoder checks it); training passes the rule from the workspace data config, evaluation registers the
              evaluated policy's rule in make_engine (attach_keyframes without events)
    frames    the native 20 Hz frames of agentview / wrist at the first N_KF_MAX event steps, read through the SAME image
              source and decode as the prompt's 1 Hz frames (eval: the rollout's prompt accessor, canonical_256 via
              --image-root; training: the prompt sampler's replay arrays) -> CHW float32 in [0, 1], 224 px.
              NO image transform and NO normalisation (KSP11Policy normalises, spatial.prepare applies BPP's transform)
    src_map   prompt chunk -> source chunk of its shown frame (ksp9.augment.chunk_source_chunks of the transformed
              ChunkedPrompt, = the training metadata ksp9_src_chunk; identity without a transform; -1 for a chunk taken
              from a second source demo (surgery transforms): no event of the primary demo maps there)
    seed      evaluation: sha256(prompt episode uid)[:8] (keyframes.seed_from_uid, brief §0); training: the dataset rng
    v11.1 (spec §2.9; keyframes.pack_events documents every field):
    agentview_world / has_world   the robot-free world view (the prompt's ksp9 world key: obs/agentview_world_256 for
              world_image invisible, obs/agentview_plate_256 for masked_plate) at each native event step, through the
              caller's read_world(steps) -> (E, 3, h, w) upright uint8 (training: ksp9.data.WorldImageReader.read of the
              dataset; evaluation: eval_run.ksp9_prompt_world at those frames) or None (no world view: has_world False)
              -> world_like_prompt: [0, 1] float32 at the agentview frame size. Present in every block of this builder.
    obj_idx / obj_pos_chunks / ee_pos_chunks / n_obj   TRAINING ONLY (keyframe_block(labels=...)): simulator labels
              (tools/ksp11/labels.py) of the prompt demo; evaluation never puts them in the block (assert_no_label_inputs)
              - eval_run's --ksp11-labels writes them to the trial record only (label_record)
    v14 servo_z_at event (brief M11): ee_events (8, 3) float32 = the prompt demo's OWN full-rate proprioceptive ee_pos
              (obs `ee_pos`, EE_KEY) at the packed native event steps - keyframe_block(ee_pos=(T, 3)): training
              ksp11.data.source_lowdim(sampler, task_idx, EE_KEY), evaluation accessor.lowdim(EE_KEY) (the same
              logical timeline as the width that detects the events); present in every block (all NaN without ee_pos).
              Not a label. ee_pos_events (8, 3): the labels' ee at those steps, TRAINING ONLY (LABEL_FIELDS: the
              encoder's 1e-3 check)
Pure (numpy; CPU tests): source_events, source_chunk_map, keyframe_block, world_like_prompt, label_fields, kf_summary,
SourceAccessor, attach_keyframes, prompt_chunk_frames, label_record, assert_no_label_inputs, labels_module,
choose_state_key, check_target. Server (lazy torch / LIBERO imports): peek_checkpoint, make_engine (the ksp10 engine =
ksp9 recorder + ksp10 trace, plus res['ksp11'] = trace.summarize_trace11 per trial). The trace summaries are agent A's
(ksp11/trace.py), re-exported here.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ksp.eval import oracle_events as OE
from ksp9 import augment as A9

from . import config as C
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
EE_KEY = 'ee_pos'                       # v14 (brief M11): the proprioceptive end effector (= ksp11.policy.EE_KEY)
WORLD_KEY = 'agentview_rgb'             # = ksp11 config world_key (ksp9) default
WRIST_KEY = 'eye_in_hand_rgb'           # = ksp11 config ego_key (ksp10) default = KSP11ObsEncoder.wrist_key
STATE_KEYS = ('ema_model', 'model')
LABEL_FIELDS = ('obj_idx', 'obj_pos_chunks', 'ee_pos_chunks', 'n_obj',     # block fields from simulator labels
                'ee_pos_events')                                            # (v14 brief M11: the ee_events check)
CORR_PREFIX = 'ksp11_corr'              # training batch keys ksp11_corr_px / ksp11_corr_vis (ksp11.data)
EE_PREFIX = 'ksp11_ee_'                 # v11.2 training batch keys ksp11_ee_px / ksp11_ee_vis (ksp11.data)  # FABLE-REVIEW
LABELS_FILE = Path(__file__).resolve().parents[2] / 'tools' / 'ksp11' / 'labels.py'
LABELS_MODULE = 'ksp11_labels'          # sys.modules name of tools/ksp11/labels.py (tools/ksp11 is not a package)
_WARNED: set = set()


def _numpy(x) -> np.ndarray:
    """torch tensor (any device) or array-like -> numpy (no torch import: duck-typed)."""
    if hasattr(x, 'detach'):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def warn_once(key: str, msg: str) -> None:
    """A loud warning (stdout + warnings) the first time `key` is seen in this process."""
    if key in _WARNED:
        return
    _WARNED.add(key)
    warnings.warn(msg)
    print('!' * 20 + ' ' + msg, flush=True)


def labels_module():
    """tools/ksp11/labels.py (the simulator-label reader; pure numpy), loaded by path under sys.modules['ksp11_labels']
    (implementation/ksp11 shadows tools/ksp11 as the package `ksp11`). Works in the repository and in a run's frozen
    sources (train_ksp11.py copies tools/ksp11 next to implementation/)."""
    mod = sys.modules.get(LABELS_MODULE)
    if mod is not None:
        return mod
    import importlib.util
    if not LABELS_FILE.is_file():
        raise ImportError(f'ksp11 labels reader {LABELS_FILE} not found')
    spec = importlib.util.spec_from_file_location(LABELS_MODULE, LABELS_FILE)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[LABELS_MODULE] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(LABELS_MODULE, None)
        raise
    return mod


# ------------------------------------------------------------------------------------------------ the block (pure)
def source_events(qpos=None, delta: float = 0.01, *, rule: str = 'v11_0', open_frac: float = 0.5,
                  min_dwell: int = 10, command=None) -> List[Tuple[int, str]]:
    """[(source step, 'grasp' | 'release')] of one source demo, in time order: the gripper width events
    (keyframes.gripper_event_steps(width, delta, rule=, open_frac=, min_dwell=) on keyframes.gripper_width(qpos); qpos
    (T, 2) finger positions, (T, 1) or (T,) a width; rule 'v11_0' = this function's default, the v11.1b config default
    is 'v11_1'); without a width the commanded gripper channel (> 0 closed; oracle_events.gripper_events_from_command,
    spec §1.2 fallback - LIBERO always has the width, both sides use the same rule). The command fallback is the
    oracle's command rule under both event rules (no re-open fraction on a binary channel, no pair filter).
                                                                                                    # FABLE-REVIEW"""
    if qpos is not None:
        return KF.gripper_event_steps(KF.gripper_width(np.asarray(qpos)), float(delta), rule=rule,
                                      open_frac=open_frac, min_dwell=min_dwell)
    if command is not None:
        if rule not in KF.EVENT_RULES:
            raise ValueError(f'gripper event rule must be one of {KF.EVENT_RULES}, got {rule!r}')
        evs = OE.gripper_events_from_command(np.asarray(command, np.float64).reshape(-1))
        return [(int(e['step']), KF.EVENT_KIND[e['kind']]) for e in evs]
    raise ValueError("ksp11 gripper events need the source demo's gripper width (gripper_states) or its command")


EVENTS_V110 = dict(rule='v11_0', open_frac=0.5, min_dwell=10)     # keyframe_block(events=None): the pre-v11.1b events
_EVAL_EVENTS: Dict[str, dict] = {}       # attach_keyframes(events=None) at evaluation: the rule of the policy under
                                         # evaluation (make_engine -> set_eval_events); empty = DEFAULT_KSP11's rule


def events_dict(events: Optional[dict]) -> dict:
    """A validated keyframe_block `events` dict(rule, open_frac, min_dwell) (missing entries: EVENTS_V110's)."""
    ev = dict(EVENTS_V110, **dict(events or {}))
    unknown = sorted(set(ev) - set(EVENTS_V110))
    if unknown:
        raise ValueError(f'ksp11 gripper events: unknown keys {unknown} (rule, open_frac, min_dwell)')
    KF.event_rule_record(ev['rule'], 0.01, ev['open_frac'], ev['min_dwell'])          # rule name
    KF._event_args(0.01, ev['open_frac'], ev['min_dwell'], KF.OPEN_ONSET_WINDOW)        # ranges
    return dict(rule=str(ev['rule']), open_frac=float(ev['open_frac']), min_dwell=int(ev['min_dwell']))


def set_eval_events(events: Optional[dict]) -> None:
    """The gripper-event rule attach_keyframes uses when its caller passes none (tools/ksp/eval_run.py passes only
    kf_grip_delta): make_engine sets it from the policy's encoder config; None clears it.          # FABLE-REVIEW"""
    _EVAL_EVENTS.clear()
    if events is not None:
        _EVAL_EVENTS['events'] = events_dict(events)


def eval_events(events: Optional[dict] = None) -> dict:
    """The rule of an evaluation block: `events` when given, else the one make_engine registered (the policy's), else
    DEFAULT_KSP11's (loudly; the encoder refuses a block whose event_rule record is not its own rule)."""
    if events is not None:
        return events_dict(events)
    if 'events' in _EVAL_EVENTS:
        return dict(_EVAL_EVENTS['events'])
    warn_once('ksp11_eval_default_events', 'ksp11 attach_keyframes: no gripper-event rule given and none registered '
                                           '(ksp11.eval.make_engine registers the policy\'s): DEFAULT_KSP11\'s rule')
    return events_dict(C.event_config(C.DEFAULT_KSP11))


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


def _resize_axis(x: np.ndarray, out: int, axis: int) -> np.ndarray:
    """Linear resampling of one axis exactly as torch F.interpolate(mode='bilinear', align_corners=False,
    antialias=False): source coordinate (i + 0.5) * in / out - 0.5, clamped at 0, neighbours floor / floor + 1 (clamped
    at the last index)."""
    n = int(x.shape[axis])
    if n == int(out):
        return x
    src = np.maximum((np.arange(int(out), dtype=np.float64) + 0.5) * (n / float(out)) - 0.5, 0.0)
    i0 = np.minimum(np.floor(src).astype(np.int64), n - 1)
    i1 = np.minimum(i0 + 1, n - 1)
    w1 = src - i0
    shape = [1] * x.ndim
    shape[axis] = int(out)
    return np.take(x, i0, axis=axis) * (1.0 - w1).reshape(shape) + np.take(x, i1, axis=axis) * w1.reshape(shape)


def resize_bilinear(x, H: int, W: int) -> np.ndarray:
    """(..., h, w) -> (..., H, W) float64, the numpy twin of torch's bilinear interpolation without antialiasing (the
    resize of BPP's prompt decode and of ksp9.policy._world_images)."""
    a = np.asarray(x, np.float64)
    return _resize_axis(_resize_axis(a, int(H), a.ndim - 2), int(W), a.ndim - 1)


def world_like_prompt(world, frame_shape: Sequence[int]) -> np.ndarray:
    """World-view frames (E, 3, h, w) - UPRIGHT already (ksp9.data.WorldImageReader.read and eval_run.ksp9_prompt_world
    flip the stored renders with ksp9.data.mask_to_image_orientation, the vertical flip BPP's loader applies to
    agentview_rgb), uint8 or float in [0, 1] - -> (E, 3, H, W) float32 in [0, 1] at the agentview prompt frame size
    (frame_shape[-2:]) with BPP's decode resize (bilinear, align_corners False, no antialias; = the 1 Hz world frames
    resized by ksp9.policy._world_images). No flip here (the readers did it); no normalisation (the policy's).
                                                                                                    # FABLE-REVIEW"""
    x = np.asarray(world)
    if x.ndim != 4 or x.shape[1] != 3:
        raise ValueError(f'world-view frames {x.shape}: expected (E, 3, h, w) upright CHW (WorldImageReader layout)')
    x = x.astype(np.float32) / 255.0 if x.dtype == np.uint8 else x.astype(np.float32)
    H, W = (int(v) for v in tuple(frame_shape)[-2:])
    if x.shape[-2:] != (H, W):
        x = resize_bilinear(x, H, W).astype(np.float32)
    return np.ascontiguousarray(x)


def world_frames(read_world: Optional[Callable], steps, frame_shape) -> Tuple[Optional[np.ndarray], np.ndarray]:
    """(world frames (E, 3, H, W) float32 or None, has_world (E,) bool) of the native event steps: read_world(steps)
    -> upright (E, 3, h, w) or None (no world view for this prompt)."""
    s = np.asarray(steps, np.int64).reshape(-1)
    if read_world is None or not len(s):
        return None, np.zeros(len(s), bool)
    got = read_world(s)
    if got is None:
        return None, np.zeros(len(s), bool)
    x = world_like_prompt(got, frame_shape)
    if len(x) != len(s):
        raise ValueError(f'{len(x)} world-view frames for {len(s)} event steps')
    return x, np.ones(len(s), bool)


def default_chunk_frames(n: Optional[int], src_map=None, chunk_n: int = 20) -> Optional[np.ndarray]:
    """Chunk frames when the caller has none: the first step of each chunk's source chunk (src_map * chunk_n; -1 for a
    chunk of another demo), identity chunks without a src_map; None when the prompt length is unknown."""
    if src_map is not None:
        s = np.asarray(src_map, np.int64).reshape(-1)
        return np.where(s >= 0, s * int(chunk_n), -1)
    return None if n is None else np.arange(int(n), dtype=np.int64) * int(chunk_n)


def label_fields(labels, steps, chunk_frames=None, src_map=None, label_index: Optional[Callable] = None) -> dict:
    """Block label fields of one prompt demo (keyframes.pack_events: obj_idx, obj_pos_chunks, ee_pos_chunks, n_obj;
    v14 brief M11: ee_pos_events). labels: its tools/ksp11/labels.DemoLabels (nearest_at / pos_at / ee_at / n_obj,
    STORED frames); steps (E,) the native event steps; chunk_frames (n,) the logical frame of every prompt chunk's shown
    image (-1 = unknown) with src_map < 0 marking chunks of another demo (NaN rows); label_index(logical frames) ->
    stored frames (the dataset's logical -> stored map; identity at evaluation). obj_idx = the object nearest the end
    effector at the event step; ee_pos_events (E, 3) float32 = labels.ee_at(label_index(steps)) (TRAINING ONLY: the
    encoder checks the block's ee_events against it). A step outside the label file raises (labels and replay disagree
    on the demo length).                                                                              # FABLE-REVIEW"""
    idx = (lambda f: np.asarray(f, np.int64)) if label_index is None else label_index
    st = np.asarray(steps, np.int64).reshape(-1)
    sst = np.asarray(idx(st), np.int64).reshape(-1) if len(st) else st
    out = dict(obj_idx=np.asarray([labels.nearest_at(int(s)) for s in sst], np.int64), n_obj=int(labels.n_obj),
               ee_pos_events=np.asarray(labels.ee_at(sst), np.float32).reshape(-1, 3))
    if chunk_frames is None:
        return out
    cf = np.asarray(chunk_frames, np.int64).reshape(-1)
    ok = cf >= 0
    if src_map is not None:
        sm = np.asarray(src_map, np.int64).reshape(-1)
        if len(sm) != len(cf):
            raise ValueError(f'{len(cf)} chunk frames for a src_map of {len(sm)} chunks')
        ok &= sm >= 0
    pos = np.full((len(cf), int(labels.n_obj), 3), np.nan, np.float32)
    ee = np.full((len(cf), 3), np.nan, np.float32)
    if ok.any():
        sc = np.asarray(idx(cf[ok]), np.int64).reshape(-1)
        pos[ok] = labels.pos_at(sc)
        ee[ok] = labels.ee_at(sc)
    out.update(obj_pos_chunks=pos, ee_pos_chunks=ee)
    return out


def keyframe_block(qpos, read_frames: Callable, *, delta: float, seed, src_map=None, chunk_n: int = 20,
                   n_max: int = KF.N_KF_MAX, world_key: str = WORLD_KEY, wrist_key: str = WRIST_KEY,
                   read_wrist: bool = True, frame_shape: Sequence[int] = (3, 224, 224), command=None,
                   read_world: Optional[Callable] = None, labels=None, label_index: Optional[Callable] = None,
                   chunk_frames=None, events: Optional[dict] = None, ee_pos=None) -> dict:
    """The ksp11_kf block of one prompt (numpy, keyframes.pack_events): events of the source demo (source_events), the
    native frames of the first n_max of them via read_frames(steps (E,) int64, keys) -> {key: (E, 3, H, W) float32}
    (the caller's reader = the prompt frames' own source and decode), seed bytes, src_map, n_events = all detected.
    Events beyond n_max are dropped in time order (pack_events' fixed slots).
    kf_wrist 'none' (read_wrist False): the wrist slots stay zero, no wrist read (the encoder never reads them).
    v11.1: agentview_world / has_world from read_world(steps) (world_frames; None reader -> has_world False), always
    present; with labels (training only): label_fields at the event steps and at chunk_frames (None: the src_map rule
    of default_chunk_frames).                                                                         # FABLE-REVIEW
    v11.1b: events = dict(rule, open_frac, min_dwell) of the gripper-event rule (ksp11.config.event_config of the
    encoder config; training: the workspace data config, evaluation: attach_keyframes); None = EVENTS_V110 (the
    pre-v11.1b events: a caller that passes no rule gets the old events, and a v11_1 encoder refuses them loudly).
    Every block records it: event_rule (4,) float64 = keyframes.event_rule_record(rule, delta, open_frac, min_dwell);
    the encoder refuses a block whose record is not its own rule.                                   # FABLE-REVIEW
    v14 servo_z_at event (brief M11): ee_pos = the source demo's full-rate proprioceptive end effector (T, 3) on the
    timeline of qpos (training: data.source_lowdim(..., EE_KEY), evaluation: accessor.lowdim(EE_KEY)) -> ee_events[i] =
    ee_pos[steps[i]] for the packed events (a step outside the array raises IndexError, as the labels do); None ->
    ee_events all NaN (the field is in every block)."""
    ev = events_dict(events)
    events = source_events(qpos, delta, rule=ev['rule'], open_frac=ev['open_frac'], min_dwell=ev['min_dwell'],
                           command=command)
    use = events[:int(n_max)]
    steps = np.asarray([s for s, _ in use], np.int64)
    if use:
        keys = (world_key, wrist_key) if read_wrist else (world_key,)
        got = read_frames(steps, keys)
        av = np.asarray(got[world_key], np.float32)
        wr = np.asarray(got[wrist_key], np.float32) if read_wrist else np.zeros_like(av)
        if av.ndim != 4 or av.shape[0] != len(use) or wr.shape != av.shape:
            raise ValueError(f'native frames {av.shape} / {wr.shape} for {len(use)} events (expected (E, 3, H, W))')
    else:
        # no event: one zero row only carries the frame shape into pack_events (it reads no row without events)
        av = wr = np.zeros((1,) + tuple(int(x) for x in frame_shape), np.float32)
    world, has_world = world_frames(read_world, steps, av.shape[1:])
    ee_ev = None
    if ee_pos is not None:                       # v14 (brief M11): the demo's own proprioception at the event steps
        ep = np.asarray(ee_pos, np.float64)
        ep = ep.reshape(len(ep), -1) if ep.ndim else ep
        if ep.ndim != 2 or ep.shape[1] != 3:
            raise ValueError(f'ksp11 keyframe_block: ee_pos {np.asarray(ee_pos).shape} (expected the full-rate (T, 3))')
        if len(steps) and (int(steps.min()) < 0 or int(steps.max()) >= len(ep)):
            raise IndexError(f'ksp11 keyframe_block: ee_pos has T = {len(ep)} steps; event step(s) '
                             f'{steps[(steps < 0) | (steps >= len(ep))].tolist()} requested (ee_pos and the gripper '
                             'width disagree on the demo length)')
        ee_ev = ep[steps]
    lab = {}
    if labels is not None:
        n = None if src_map is None else len(np.asarray(src_map).reshape(-1))
        cf = chunk_frames if chunk_frames is not None else default_chunk_frames(n, src_map, chunk_n)
        lab = label_fields(labels, steps, cf, src_map, label_index)
    blk = KF.pack_events(use, av, wr, seed=seed, src_map=src_map, chunk_n=int(chunk_n), n_max=int(n_max),
                         n_detected=len(events), world=world, has_world=has_world, ee_events=ee_ev, **lab)
    blk['event_rule'] = KF.event_rule_record(ev['rule'], float(delta), ev['open_frac'], ev['min_dwell'])
    return blk


def kf_summary(blk: dict) -> dict:
    """JSON record of a ksp11_kf block (numpy or torch, with or without a leading batch dim): detected and packed event
    counts, (step, kind) and source chunk of the packed events, whether src_map is the identity, the seed (hex); v11.1:
    has_world per packed event + n_has_world, obj_idx per packed event and n_obj when the block carries them; v14 (brief
    M11) n_ee_events = the packed events with a finite ee_events row (the block's own proprioception)."""
    b = {k: _numpy(v) for k, v in blk.items() if k not in ('agentview', 'wrist', 'agentview_world')}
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
    if b.get('has_world') is not None:
        hw = np.asarray(b['has_world']).reshape(-1).astype(bool)[valid]
        out.update(has_world=[bool(x) for x in hw], n_has_world=int(hw.sum()))
    if b.get('obj_idx') is not None:
        out['obj_idx'] = [int(x) for x in np.asarray(b['obj_idx']).reshape(-1)[valid]]
    if b.get('n_obj') is not None:
        out['n_obj'] = int(np.asarray(b['n_obj']).reshape(-1)[0])
    if b.get('ee_events') is not None:                                  # v14 (brief M11)
        ee = np.asarray(b['ee_events'], np.float64).reshape(-1, 3)[valid]
        out['n_ee_events'] = int(np.isfinite(ee).all(-1).sum())
    if b.get('event_rule') is not None:                                 # v11.1b: the rule the events were detected with
        r = np.asarray(b['event_rule'], np.float64).reshape(-1)
        out['event_rule'] = dict(rule=KF.EVENT_RULES[int(r[0])], delta=float(r[1]), open_frac=float(r[2]),
                                 min_dwell=int(r[3]))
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


def _accessor_lowdim(accessor, key: str) -> Optional[np.ndarray]:
    """The accessor's full-rate low-dim obs `key` (lowdim(key)), or None when it has no lowdim / no such key (KeyError)."""
    low = getattr(accessor, 'lowdim', None)
    if not callable(low):
        return None
    try:
        v = low(key)
    except KeyError:
        return None
    return None if v is None else np.asarray(v)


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
                     wrist_key: str = WRIST_KEY, read_wrist: bool = True, width_key: str = WIDTH_KEY,
                     read_world: Optional[Callable] = None, events: Optional[dict] = None) -> dict:
    """The eval prompt dict (as built for KSP10Policy.prompt: obs {key: ([1,] n, ...)}, action, metadata) + the
    ksp11_kf block of its source demo under metadata['ksp11_kf'] (a NEW dict; the input is not mutated).
    accessor: get(frames) -> {key: images decoded like the prompt's 1 Hz frames} (required), lowdim(key) (the source
    demo's full-rate low-dim obs) and/or raw_actions() / raw_actions (command fallback), episode_uid (seed when
    prompt_uid is None) - SourceAccessor(psource, prompt_index) in eval_run. transform_cp: the final ChunkedPrompt of the
    trial (transform, static dedup, overlength handling applied) -> src_map; None = identity. seed =
    sha256(prompt_uid)[:8]. The block has no batch dim (the policy accepts both); torch on the prompt's device when the
    prompt is torch.                                                                                 # FABLE-REVIEW
    read_world(steps) -> (E, 3, h, w) upright world-view frames of the source demo at its native steps, or None (no
    world view: has_world False, a loud warning once); None reader = no world view (world_image masked). The block never
    carries simulator labels at evaluation (eval_run records them separately: label_record).
    v11.1b events: the gripper-event rule dict(rule, open_frac, min_dwell) = ksp11.config.event_config(encoder config);
    None (tools/ksp/eval_run.py passes none) = the rule make_engine registered from the evaluated policy (eval_events),
    so training and evaluation detect events with one rule; the block records it (event_rule).
    v14 (brief M11): ee_events from accessor.lowdim(EE_KEY) (the prompt demo's own full-rate ee_pos; all NaN when the
    accessor has no lowdim or no such key - a servo_z_at event encoder then refuses the block)."""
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
    ee_pos = _accessor_lowdim(accessor, EE_KEY)

    def read(steps, keys):
        got = accessor.get(np.asarray(steps, np.int64))
        return {k: _numpy(got[k]) for k in keys}

    def read_w(steps):
        got = read_world(steps)
        if got is None:
            warn_once('ksp11_eval_no_world', 'ksp11 attach_keyframes: the prompt file has no world-view key for the '
                                             'native event frames: agentview_world zeros, has_world False')
        return got
    blk = keyframe_block(qpos, read, delta=delta, seed=block_seed(None, uid), src_map=src, chunk_n=chunk_n,
                         n_max=n_max, world_key=world_key, wrist_key=wrist_key, read_wrist=read_wrist,
                         frame_shape=shape[-3:], command=command, read_world=None if read_world is None else read_w,
                         events=eval_events(events), ee_pos=ee_pos)
    out = dict(prompt_dict)
    out['metadata'] = dict(prompt_dict.get('metadata') or {}, **{KF_META: _like(blk, ref)})
    return out


def prompt_chunk_frames(n_chunks: int, cp=None, chunk_n: int = 20) -> np.ndarray:
    """(n,) logical frame of the PRIMARY prompt demo shown by every prompt chunk: cp.frames (the trial's final
    ChunkedPrompt) with -1 where cp.sources != 0 (a chunk of a second demo); identity chunks without a transform."""
    n = int(n_chunks)
    if cp is None:
        return np.arange(n, dtype=np.int64) * int(chunk_n)
    f = np.asarray(cp.frames, np.int64).reshape(-1).copy()
    sources = getattr(cp, 'sources', None)
    if sources is not None:
        f[np.asarray(sources, np.int64).reshape(-1) != 0] = -1
    if len(f) != n:
        raise ValueError(f'transformed prompt has {len(f)} chunks, the prompt dict {n}')
    return f


def _rounded(a, decimals: int = 4):
    """Nested lists of an array, NaN -> None (strict JSON)."""
    a = np.asarray(a, np.float64)
    r = np.round(a, int(decimals)).astype(object)
    r[~np.isfinite(a)] = None
    return r.tolist()


def label_record(labels, blk: dict, chunk_frames, label_index: Optional[Callable] = None) -> dict:
    """Trial-record diagnostics of the prompt demo's simulator labels (eval_run --ksp11-labels; NEVER a policy input):
    the file, the task's obj_names order, label_fields of the block's packed events and chunks (obj_idx, the object
    names, end-effector distance of the chosen object, obj_pos_chunks / ee_pos_chunks rounded to 0.1 mm, NaN -> null).
                                                                                                    # FABLE-REVIEW"""
    b = {k: _numpy(v) for k, v in blk.items() if k not in ('agentview', 'wrist', 'agentview_world')}
    ev = KF.unpack_events(b)
    steps = [s for s, _ in ev]
    src = b.get('src_map')
    f = label_fields(labels, steps, chunk_frames, src, label_index)
    idx = (lambda x: np.asarray(x, np.int64)) if label_index is None else label_index
    names = [str(x) for x in labels.names]
    dist = []
    for s, j in zip(np.asarray(idx(np.asarray(steps, np.int64)), np.int64).reshape(-1) if steps else [], f['obj_idx']):
        dist.append(None if j < 0 else round(float(np.linalg.norm(labels.pos_at(int(s))[int(j)]
                                                                   - labels.ee_at(int(s)))), 4))
    out = dict(file=getattr(labels, 'path', None), obj_names=names, n_obj=int(f['n_obj']),
               obj_idx=[int(j) for j in f['obj_idx']], obj=[names[j] if j >= 0 else None for j in f['obj_idx']],
               ee_obj_dist_m=dist)
    if 'obj_pos_chunks' in f:
        out.update(chunk_frames=[int(x) for x in np.asarray(chunk_frames).reshape(-1)],
                   obj_pos_chunks=_rounded(f['obj_pos_chunks']), ee_pos_chunks=_rounded(f['ee_pos_chunks']))
    return out


def assert_no_label_inputs(prompt_dict: dict) -> None:
    """Evaluation guard (spec §2.9: inference sees images only): no ksp11_corr_* (v11.2: nor ksp11_ee_*) key anywhere
    in what the policy receives and no simulator-label field in its ksp11_kf block. Raises AssertionError (not a bare
    assert: kept under python -O)."""
    def walk(d, path):
        for k, v in d.items():
            if str(k).startswith(CORR_PREFIX) or str(k).startswith(EE_PREFIX):
                raise AssertionError(f'ksp11 evaluation: the policy input carries {"/".join(path + [str(k)])}')
            if isinstance(v, dict):
                walk(v, path + [str(k)])
    walk(prompt_dict, [])
    blk = (prompt_dict.get('metadata') or {}).get(KF_META)
    bad = [k for k in LABEL_FIELDS if isinstance(blk, dict) and k in blk]
    if bad:
        raise AssertionError(f'ksp11 evaluation: the ksp11_kf block carries simulator labels {bad}')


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
    summarize_trace11(t, rows, b) per trial (mirror of ksp10.eval.make_engine).
    v11.1b: registers the policy's gripper-event rule (its encoder's ksp11_cfg, ksp11.config.event_config) for the
    ksp11_kf blocks eval_run builds afterwards (attach_keyframes without events): one rule for training and evaluation
    without an eval_run change. A policy without a ksp11 encoder config leaves the registry alone.   # FABLE-REVIEW"""
    from ksp10 import eval as k10e
    cfg = getattr(getattr(policy, 'obs_encoder', None), 'ksp11_cfg', None)
    if isinstance(cfg, dict) and 'kf_event_rule' in cfg:
        set_eval_events(C.event_config(cfg))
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


__all__ = ['KF_META', 'WIDTH_KEY', 'EE_KEY', 'WORLD_KEY', 'WRIST_KEY', 'LABEL_FIELDS', 'CORR_PREFIX', 'EE_PREFIX', 'warn_once',
           'labels_module', 'source_events', 'EVENTS_V110', 'events_dict', 'set_eval_events', 'eval_events',
           'block_seed', 'source_chunk_map', 'resize_bilinear', 'world_like_prompt',
           'world_frames', 'default_chunk_frames', 'label_fields', 'keyframe_block', 'kf_summary', 'SourceAccessor',
           'source_accessor', 'attach_keyframes', 'prompt_chunk_frames', 'label_record', 'assert_no_label_inputs',
           'choose_state_key', 'check_target', 'peek_checkpoint', 'make_engine', 'summarize_trace11',
           'trace_summary11']
