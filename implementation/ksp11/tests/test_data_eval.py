"""ksp11_kf block on the data side (ksp11.data) and the evaluation side (ksp11.eval.attach_keyframes): gripper width ->
events -> pack_events -> unpack_events, the augmentation map under duplicated / skipped / foreign chunks, the native
frames through the prompt's own reader and decode, seeds, the engine wrapper and the checkpoint key rule.
Numpy only (fake samplers / accessors); the KSP11Dataset class itself is checked when torch + BPP are installed."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from ksp.data import timewarp as tw
from ksp.eval import prompt_transforms as pt
from ksp9 import augment as A9
from ksp11 import config as C
from ksp11 import data as D
from ksp11 import eval as E
from ksp11 import keyframes as KF

H = W = 8
EVENTS = [(60, 'grasp'), (150, 'release'), (230, 'grasp')]           # source chunks 3, 7, 11


def width_profile(T=300):
    """Opening width (T,): close 60-70, open 150-160, close 230-240 (onsets 60 / 150 / 230 at delta 0.01)."""
    w = np.full(T, 0.08)
    w[61:71] = np.linspace(0.08, 0.01, 11)[1:]
    w[71:151] = 0.01
    w[151:161] = np.linspace(0.01, 0.08, 11)[1:]
    w[161:231] = 0.08
    w[231:241] = np.linspace(0.08, 0.01, 11)[1:]
    w[241:] = 0.01
    return w


def qpos_of(w):
    return np.stack([w / 2, -w / 2], 1)                              # gripper_states [x, -y]: width = q0 - q1


def coded(step, cam, shape=(3, H, W)):
    """Decoded frame of `step` of camera `cam` (CHW float in [0, 1], decodable)."""
    return np.full(shape, (step + 1) / 1000.0 + 0.1 * cam, np.float32)


class FakeAccessor:
    """ksp11.eval.SourceAccessor stand-in: get(frames) decodes like the prompt (coded frames + a low-dim key)."""

    def __init__(self, T=300, uid='chain::task_a::demo_7', width=True):
        self.T, self.episode_uid, self.width = T, uid, width
        self.calls = []
        w = width_profile(T)
        self.q = qpos_of(w)
        self.acts = np.zeros((T, 10), np.float32)
        self.acts[:, -1] = np.where(w < 0.05, 1.0, -1.0)            # commanded gripper: > 0 closed

    def get(self, frames):
        f = np.asarray(frames, np.int64)
        self.calls.append(f.tolist())
        if f.size and (f.min() < 0 or f.max() >= self.T):
            raise IndexError('prompt frame outside its episode')
        return {'agentview_rgb': np.stack([coded(s, 0) for s in f]) if f.size else np.zeros((0, 3, H, W), np.float32),
                'eye_in_hand_rgb': np.stack([coded(s, 1) for s in f]) if f.size else np.zeros((0, 3, H, W),
                                                                                             np.float32),
                'ee_pos': np.zeros((len(f), 3), np.float32)}

    def lowdim(self, key):
        if key != 'gripper_states' or not self.width:
            raise KeyError(key)
        return self.q

    def raw_actions(self):
        return self.acts


def eval_prompt(n, batch=True):
    shape = ((1, n) if batch else (n,)) + (3, H, W)
    return {'obs': {'agentview_rgb': np.random.default_rng(0).random(shape).astype(np.float32),
                    'eye_in_hand_rgb': np.random.default_rng(1).random(shape).astype(np.float32)},
            'action': np.zeros(((1, n) if batch else (n,)) + (20, 10), np.float32),
            'metadata': {'task_indices': np.array([[0]])}}


def chain_layout(n):
    """phase / k / rho of an n-chunk prompt with two transits (only used to drive keyframes.candidates)."""
    phase = np.zeros(n, np.int64)
    phase[n // 4:n // 4 + 2] = 1
    phase[n // 2 + 2:n // 2 + 4] = 1
    kk = np.zeros(n, np.int64)
    kk[n // 4 + 2:] = 1
    kk[n // 2 + 4:] = 2
    rho = np.where(phase == 1, 0.5, 0.0)
    return phase, kk, rho


# ------------------------------------------------------------------------------------------------ width -> block
def test_width_events_pack_unpack_round_trip():
    q = qpos_of(width_profile())
    assert E.source_events(q, 0.01) == EVENTS
    assert E.source_events(width_profile(), 0.01) == EVENTS          # a width directly
    reads = []

    def read(steps, keys):
        reads.append((np.asarray(steps).tolist(), tuple(keys)))
        return {k: np.stack([coded(int(s), c) for s in steps]) for c, k in enumerate(keys)}
    blk = E.keyframe_block(q, read, delta=0.01, seed=KF.seed_from_uid('u'), src_map=np.arange(15), chunk_n=20,
                           frame_shape=(3, H, W))
    assert reads == [([60, 150, 230], ('agentview_rgb', 'eye_in_hand_rgb'))]   # one read, both cameras
    assert set(blk) == {'steps', 'src_chunk', 'kind', 'valid', 'agentview', 'wrist', 'seed', 'n_events', 'src_map',
                        'agentview_world', 'has_world', 'event_rule',    # v11.1: world view; v11.1b: the event rule
                        'ee_events'}                                     # v14 (brief M11): in every block, NaN here
    assert blk['ee_events'].shape == (KF.N_KF_MAX, 3) and blk['ee_events'].dtype == np.float32
    assert np.isnan(blk['ee_events']).all()                              # built without ee_pos
    assert np.array_equal(blk['event_rule'], KF.event_rule_record('v11_0', 0.01, 0.5, 10))     # events=None: v11_0
    assert not blk['has_world'].any() and not blk['agentview_world'].any()  # no reader: zeros / False
    assert blk['agentview_world'].shape == blk['agentview'].shape and blk['has_world'].dtype == bool
    assert blk['agentview'].shape == (KF.N_KF_MAX, 3, H, W) and blk['agentview'].dtype == np.float32
    assert blk['wrist'].shape == (KF.N_KF_MAX, 3, H, W)
    assert blk['valid'].tolist() == [True] * 3 + [False] * 5
    assert blk['steps'][:3].tolist() == [60, 150, 230] and blk['steps'][3:].tolist() == [-1] * 5
    assert blk['src_chunk'][:3].tolist() == [3, 7, 11]
    assert blk['kind'][:3].tolist() == [KF.type_index('grasp'), KF.type_index('release'), KF.type_index('grasp')]
    assert int(blk['n_events'][0]) == 3 and blk['seed'].dtype == np.uint8 and blk['seed'].shape == (8,)
    assert KF.unpack_events(blk) == EVENTS
    for j, (s, _) in enumerate(EVENTS):                              # the native frame of each event, no transform
        assert np.array_equal(blk['agentview'][j], coded(s, 0)) and np.array_equal(blk['wrist'][j], coded(s, 1))
    assert not blk['agentview'][3:].any() and not blk['wrist'][3:].any()
    # a batch dim of 1 (the shared-prompt batch) is dropped by the encoder: same events
    batched = {k: v[None] for k, v in blk.items()}
    assert KF.unpack_events({k: batched[k][0] for k in ('steps', 'kind', 'valid')}) == EVENTS


def test_block_truncation_no_events_and_command_fallback():
    T = 400
    w = np.full(T, 0.08)
    for i in range(10):                                              # 10 close / open pairs -> 20 events
        a = 10 + 38 * i
        w[a + 1:a + 6] = np.linspace(0.08, 0.02, 6)[1:]
        w[a + 6:a + 19] = 0.02
        w[a + 19:a + 24] = np.linspace(0.02, 0.08, 6)[1:]
    ev = E.source_events(w, 0.01)
    assert len(ev) == 20 and [k for _, k in ev[:2]] == ['grasp', 'release']

    def read(steps, keys):
        return {k: np.stack([coded(int(s), c) for s in steps]) for c, k in enumerate(keys)}
    blk = E.keyframe_block(w, read, delta=0.01, seed=np.zeros(8, np.uint8), frame_shape=(3, H, W))
    assert blk['valid'].all() and int(blk['n_events'][0]) == 20      # first 8 in time order, all 20 counted
    assert KF.unpack_events(blk) == ev[:8] and 'src_map' not in blk
    assert np.array_equal(blk['agentview'][7], coded(ev[7][0], 0))
    flat = E.keyframe_block(np.full(50, 0.08), read, delta=0.01, seed=np.zeros(8, np.uint8), frame_shape=(3, H, W))
    assert not flat['valid'].any() and int(flat['n_events'][0]) == 0 and flat['agentview'].shape == (8, 3, H, W)
    # no width: the commanded gripper channel (spec §1.2) gives the same grasp / release order
    acc = FakeAccessor()
    cmd = E.source_events(None, command=acc.acts[:, -1])
    assert [k for _, k in cmd] == ['grasp', 'release', 'grasp']
    assert all(abs(s - t) <= 10 for (s, _), (t, _) in zip(cmd, EVENTS))
    with pytest.raises(ValueError):
        E.source_events(None)
    with pytest.raises(ValueError, match='native frames'):
        E.keyframe_block(qpos_of(width_profile()), lambda s, k: {kk: np.zeros((1, 3, H, W)) for kk in k},
                         delta=0.01, seed=np.zeros(8, np.uint8))


def slip_profile(T=300):
    """width_profile with a 1.6 cm slip during the first hold (the width rises 0.01 -> 0.026 at 100 and stays until the
    real opening at 150): v11_0 releases at the slip and misses the opening, v11_1 keeps EVENTS."""
    w = width_profile(T)
    w[101:103] = np.linspace(0.01, 0.026, 3)[1:]
    w[103:151] = 0.026
    w[151:161] = np.linspace(0.026, 0.08, 11)[1:]
    return w


SLIP_V110 = [(60, 'grasp'), (100, 'release'), (230, 'grasp')]


def test_keyframe_block_events_pick_the_rule():
    """v11.1b (brief M2 1(g)): the rule threads to the block: keyframe_block(events=dict(rule, open_frac, min_dwell)) ->
    source_events(rule=...) -> keyframes.gripper_event_steps; the native frames follow the events; the block records
    the rule; events None = the pre-v11.1b events; the default encoder config's rule is v11_1."""
    q = qpos_of(slip_profile())

    def read(steps, keys):
        return {k: np.stack([coded(int(s), c) for s in steps]) for c, k in enumerate(keys)}
    kw = dict(delta=0.01, seed=np.zeros(8, np.uint8), src_map=np.arange(15), frame_shape=(3, H, W))
    assert E.source_events(q, 0.01) == SLIP_V110 == E.source_events(q, 0.01, rule='v11_0')
    assert E.source_events(q, 0.01, rule='v11_1', open_frac=0.5, min_dwell=10) == EVENTS
    b0 = E.keyframe_block(q, read, events=dict(rule='v11_0'), **kw)
    b1 = E.keyframe_block(q, read, events=dict(rule='v11_1', open_frac=0.5, min_dwell=10), **kw)
    assert KF.unpack_events(b0) == SLIP_V110 and KF.unpack_events(b1) == EVENTS
    assert KF.unpack_events(E.keyframe_block(q, read, **kw)) == SLIP_V110                  # None = v11_0
    assert np.array_equal(b1['agentview'][1], coded(150, 0)) and np.array_equal(b0['agentview'][1], coded(100, 0))
    assert np.array_equal(b1['event_rule'], KF.event_rule_record('v11_1', 0.01, 0.5, 10))
    assert E.kf_summary(b1)['event_rule'] == dict(rule='v11_1', delta=0.01, open_frac=0.5, min_dwell=10)
    ev = C.event_config(C.resolve({}))                                    # the default encoder config
    assert ev == dict(rule='v11_1', open_frac=0.5, min_dwell=10) == E.events_dict(ev)
    assert KF.unpack_events(E.keyframe_block(q, read, events=ev, **kw)) == EVENTS
    pinned = C.event_config(C.resolve(dict(kf_event_rule='v11_0')))       # the v11.1 behaviour, pinned
    assert KF.unpack_events(E.keyframe_block(q, read, events=pinned, **kw)) == SLIP_V110
    # open_frac / min_dwell reach the detector: open_frac 0 -> the slip is a release again
    loose = E.keyframe_block(q, read, events=dict(rule='v11_1', open_frac=0.0, min_dwell=0), **kw)
    assert KF.unpack_events(loose) == SLIP_V110
    for bad in (dict(rule='v11_1', window=3), dict(rule='v12'), dict(rule='v11_1', open_frac=2.0),
                dict(rule='v11_1', min_dwell=-1)):
        with pytest.raises(ValueError):
            E.keyframe_block(q, read, events=bad, **kw)
    # the command fallback (no width) is the oracle's command rule under both rules
    cmd = FakeAccessor().acts[:, -1]
    assert E.source_events(None, command=cmd, rule='v11_1') == E.source_events(None, command=cmd)
    with pytest.raises(ValueError, match='rule'):
        E.source_events(None, command=cmd, rule='v12')


def test_wrist_none_reads_only_agentview():
    seen = []

    def read(steps, keys):
        seen.append(tuple(keys))
        return {k: np.stack([coded(int(s), 0) for s in steps]) for k in keys}
    blk = E.keyframe_block(qpos_of(width_profile()), read, delta=0.01, seed=np.zeros(8, np.uint8), read_wrist=False,
                           frame_shape=(3, H, W))
    assert seen == [('agentview_rgb',)] and blk['valid'].sum() == 3 and not blk['wrist'].any()


# ------------------------------------------------------------------------------------------------ v11.1 block fields
LB = E.labels_module()                                                 # tools/ksp11/labels.py (pure numpy)


def bpp_decode_resized(raw, size):
    """BPP's prompt decode (libero_replay_image_dataset._receding_rgb_numpy_thwc_to_float_chw): THWC uint8 -> CHW
    float / 255 -> flip H (stored upside down) -> bilinear resize (align_corners False)."""
    x = (np.moveaxis(np.asarray(raw), -1, 1).astype(np.float32) / 255.0)[:, :, ::-1]
    return E.resize_bilinear(x, size, size).astype(np.float32)


class FakeWorldReader:
    """ksp9.data.WorldImageReader twin: stored robot-free renders in the raw (upside-down) convention (T, h, w, 3)
    uint8 -> read(uid, logical frames) = (F, 3, h, w) uint8 flipped upright (mask_to_image_orientation = [..., ::-1, :])."""

    def __init__(self, stored, uid='task::demo_1'):
        self.stored, self.uid, self.calls = stored, uid, []

    def read(self, uid, frames):
        assert uid == self.uid
        f = np.asarray(frames, np.int64)
        self.calls.append((uid, f.tolist()))
        return np.ascontiguousarray(self.stored[f].transpose(0, 3, 1, 2)[..., ::-1, :])

    def stored_index(self, uid, logical):
        return np.asarray(logical, np.int64) + 1          # a non-trivial logical -> stored map (labels follow it)


def stored_renders(T=300, size=16, seed=0):
    """(T, size, size, 3) uint8 renders with a bright marker in the TOP stored rows (= bottom of the upright image)."""
    r = np.random.default_rng(seed).integers(0, 120, (T, size, size, 3)).astype(np.uint8)
    r[:, :2, : size // 2, 0] = 255
    return r


def write_labels(root, uid, T=301, n_obj=3, names=('bowl', 'plate', 'cheese'), vis=True, seed=0, **extra):
    """A synthetic label npz at the runbook name ROOT/<uid with '::' -> '__'>.npz (object o sits at x = o; the end
    effector visits object 0 before step 100, object 1 in 100-200, object 2 after)."""
    t = np.arange(T, dtype=np.float32)
    pos = np.zeros((T, n_obj, 3), np.float32)
    pos[..., 0] = np.arange(n_obj, dtype=np.float32)[None]
    pos[..., 2] = (t / 1000.0)[:, None]
    ee = np.zeros((T, 3), np.float32)
    ee[:, 0] = np.where(t < 100, 0.1, np.where(t < 200, 1.05, 2.0))
    ee[:, 2] = t / 1000.0
    px = np.stack([np.broadcast_to(10.0 + 40 * np.arange(n_obj), (T, n_obj)),
                   np.broadcast_to(5.0 + t[:, None] % 250, (T, n_obj))], -1).astype(np.float32)
    fields = dict(obj_names=np.array(list(names)[:n_obj]), obj_pos=pos, obj_px=px, ee_pos=ee, **extra)
    if vis is True:
        v = np.ones((T, n_obj), bool)
        v[:, -1] = t % 2 == 0                                         # the last object is visible every other frame
        fields['obj_vis'] = v
    p = Path(root) / (LB.flat_name(uid) + '.npz')
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(p, **fields)
    return p


def test_resize_bilinear_is_torch_bilinear_without_antialias():
    up = E.resize_bilinear(np.array([[1.0, 2.0]]), 1, 4)
    assert np.allclose(up, [[1.0, 1.25, 1.75, 2.0]])                   # torch: [1, 2] -> [1, 1.25, 1.75, 2]
    down = E.resize_bilinear(np.array([[1.0, 2.0, 3.0, 5.0]]), 1, 2)
    assert np.allclose(down, [[1.5, 4.0]])                             # 4 -> 2: means of the pairs
    x = np.random.default_rng(0).random((2, 3, 5, 7))
    assert np.array_equal(E.resize_bilinear(x, 5, 7), x)               # same size: unchanged
    y = E.resize_bilinear(x, 9, 4)
    assert y.shape == (2, 3, 9, 4) and y.min() >= x.min() and y.max() <= x.max()
    # separable = joint bilinear: the corner value of a 2 x 2 upsampled to 3 x 3 (src 0.17 / 0.17 -> weights)
    a = np.array([[0.0, 1.0], [2.0, 3.0]])
    s = (1 + 0.5) * 2 / 3 - 0.5
    assert np.isclose(E.resize_bilinear(a, 3, 3)[1, 1], (1 - s) * (1 - s) * 0 + (1 - s) * s * 1 + s * (1 - s) * 2
                      + s * s * 3)


def test_world_view_frames_have_the_prompt_frame_orientation_size_and_range():
    """The block's world frame of an event = what BPP's decode gives the SAME render as an agentview_rgb frame:
    the readers flip (WorldImageReader / ksp9_prompt_world), world_like_prompt only scales to [0, 1] and resizes."""
    renders = stored_renders()
    reader = FakeWorldReader(renders)
    up = reader.read('task::demo_1', [60, 150])
    assert up.dtype == np.uint8 and up.shape == (2, 3, 16, 16)
    wl = E.world_like_prompt(up, (3, H, W))
    assert wl.shape == (2, 3, H, W) and wl.dtype == np.float32 and 0.0 <= wl.min() and wl.max() <= 1.0
    assert np.allclose(wl, bpp_decode_resized(renders[[60, 150]], H), atol=1e-6)
    # the marker of the top STORED rows sits at the BOTTOM of the upright frame, as in the decoded agentview frame
    red = wl[0, 0] - wl[0, 1]
    assert red[-1, : W // 2].mean() > 0.5 and abs(red[0]).max() < 0.5
    assert np.allclose(E.world_like_prompt(up.astype(np.float32) / 255.0, (3, 16, 16)), up / 255.0)   # float input
    with pytest.raises(ValueError, match='upright CHW'):
        E.world_like_prompt(renders[:2], (3, H, W))                    # HWC (not read through a reader) is refused
    # through the block builder: one world read at the packed event steps, rows aligned with the events
    q = qpos_of(width_profile())

    def read(steps, keys):
        return {k: np.stack([coded(int(s), c) for s in steps]) for c, k in enumerate(keys)}
    blk = E.keyframe_block(q, read, delta=0.01, seed=np.zeros(8, np.uint8), src_map=np.arange(15), frame_shape=(3, H, W),
                           read_world=lambda s: reader.read('task::demo_1', s))
    assert reader.calls[-1] == ('task::demo_1', [60, 150, 230])
    assert blk['has_world'].tolist() == [True] * 3 + [False] * 5
    assert np.allclose(blk['agentview_world'][:3], bpp_decode_resized(renders[[60, 150, 230]], H), atol=1e-6)
    assert not blk['agentview_world'][3:].any()
    gone = E.keyframe_block(q, read, delta=0.01, seed=np.zeros(8, np.uint8), frame_shape=(3, H, W),
                            read_world=lambda s: None)                 # the prompt file has no world key
    assert not gone['has_world'].any() and not gone['agentview_world'].any()
    flat = E.keyframe_block(np.full(50, 0.08), read, delta=0.01, seed=np.zeros(8, np.uint8), frame_shape=(3, H, W),
                            read_world=lambda s: pytest.fail('no event: no world read'))
    assert flat['agentview_world'].shape == (8, 3, H, W) and not flat['has_world'].any()


def test_keyframe_block_label_fields_and_summary(tmp_path):
    uid = 'repo/suite::demonstration_data/view/put_bowl_demo.hdf5::demo_1'
    write_labels(tmp_path, uid)
    lab = LB.LabelStore(tmp_path).load(uid)
    q = qpos_of(width_profile())

    def read(steps, keys):
        return {k: np.stack([coded(int(s), c) for s in steps]) for c, k in enumerate(keys)}
    src = np.array([0, 1, 2, 2, 3, 4, -1, 5, 6, 7, 8, 9, 10, 11, 12])     # a duplicated chunk + one foreign chunk
    frames = np.where(src >= 0, src * 20 + 3, 0)                         # e.g. a speed warp: not chunk-aligned
    blk = E.keyframe_block(q, read, delta=0.01, seed=np.zeros(8, np.uint8), src_map=src, frame_shape=(3, H, W),
                           labels=lab, chunk_frames=frames, label_index=lambda f: np.asarray(f, np.int64) + 1)
    # events 60 / 150 / 230 -> stored 61 / 151 / 231: the end effector is at object 0 / 1 / 2
    assert blk['obj_idx'].tolist() == [0, 1, 2] + [-1] * 5 and int(blk['n_obj'][0]) == 3
    assert blk['obj_pos_chunks'].shape == (15, 3, 3) and blk['ee_pos_chunks'].shape == (15, 3)
    assert np.isnan(blk['obj_pos_chunks'][6]).all() and np.isnan(blk['ee_pos_chunks'][6]).all()   # foreign chunk
    ok = src >= 0
    assert np.allclose(blk['obj_pos_chunks'][ok, :, 2], ((frames[ok] + 1) / 1000.0)[:, None])  # stored = logical + 1
    assert np.allclose(blk['ee_pos_chunks'][ok, 2], (frames[ok] + 1) / 1000.0)
    s = E.kf_summary(blk)
    assert s['obj_idx'] == [0, 1, 2] and s['n_obj'] == 3 and s['n_has_world'] == 0 and s['has_world'] == [False] * 3
    # without chunk frames: the first step of each source chunk (foreign chunks NaN)
    b2 = E.keyframe_block(q, read, delta=0.01, seed=np.zeros(8, np.uint8), src_map=src, frame_shape=(3, H, W),
                          labels=lab)
    assert np.allclose(b2['ee_pos_chunks'][ok, 2], (src[ok] * 20) / 1000.0) and np.isnan(b2['ee_pos_chunks'][6]).all()
    # no labels: no label field at all (keys absent, not -1-filled)
    b3 = E.keyframe_block(q, read, delta=0.01, seed=np.zeros(8, np.uint8), src_map=src, frame_shape=(3, H, W))
    assert not set(E.LABEL_FIELDS) & set(b3) and 'obj_idx' not in E.kf_summary(b3)
    # labels shorter than the demo: loud
    short = 'repo/suite::demonstration_data/view/put_bowl_demo.hdf5::demo_2'
    write_labels(tmp_path, short, T=100)
    with pytest.raises(IndexError, match='T = 100'):
        E.keyframe_block(q, read, delta=0.01, seed=np.zeros(8, np.uint8), src_map=src, frame_shape=(3, H, W),
                         labels=LB.LabelStore(tmp_path).load(short))


def demo_ee(T=300):
    """A full-rate proprioceptive ee_pos (T, 3) whose rows name their step."""
    t = np.arange(T, dtype=np.float64)
    return np.stack([0.001 * t, 0.5 - 0.0005 * t, 0.9 + 0.0002 * t], 1)


def test_keyframe_block_ee_events_are_the_demo_proprioception_at_the_event_steps(tmp_path):
    """v14 servo_z_at event (brief M11): keyframe_block(ee_pos=(T, 3)) -> ee_events (8, 3) float32 = ee_pos at the
    packed event steps, NaN on the padding; without ee_pos all NaN (the field is in every block) and every other field
    identical; a step outside ee_pos raises (IndexError, as the labels do), a wrong shape is a ValueError; ee_events is
    NOT a label field (the evaluation guard accepts it), ee_pos_events (the labels' ee at the STORED event steps) is;
    kf_summary counts the finite rows; unpack_events(detail=True) exposes them; a replay holding the labels' ee agrees
    exactly (keyframes.ee_events_label_err 0) and one off by 1 cm at one event is refused naming that row and step."""
    q = qpos_of(width_profile())

    def read(steps, keys):
        return {k: np.stack([coded(int(s), c) for s in steps]) for c, k in enumerate(keys)}
    kw = dict(delta=0.01, seed=np.zeros(8, np.uint8), src_map=np.arange(15), frame_shape=(3, H, W))
    ee, steps = demo_ee(), [s for s, _ in EVENTS]
    blk = E.keyframe_block(q, read, ee_pos=ee, **kw)
    assert blk['ee_events'].shape == (KF.N_KF_MAX, 3) and blk['ee_events'].dtype == np.float32
    assert np.array_equal(blk['ee_events'][:3], ee[steps].astype(np.float32)) and np.isnan(blk['ee_events'][3:]).all()
    no = E.keyframe_block(q, read, **kw)
    assert np.isnan(no['ee_events']).all() and set(no) == set(blk)
    assert all(np.array_equal(no[k], blk[k]) for k in no if k != 'ee_events')        # every other field unchanged
    with pytest.raises(IndexError, match='T = 200'):
        E.keyframe_block(q, read, ee_pos=ee[:200], **kw)                               # event 230 outside
    with pytest.raises(ValueError, match='ee_pos'):
        E.keyframe_block(q, read, ee_pos=ee[:, :2], **kw)
    flat = E.keyframe_block(np.full(50, 0.08), read, ee_pos=ee[:50], delta=0.01, seed=np.zeros(8, np.uint8),
                            frame_shape=(3, H, W))
    assert not flat['valid'].any() and np.isnan(flat['ee_events']).all()
    assert 'ee_events' not in E.LABEL_FIELDS and 'ee_pos_events' in E.LABEL_FIELDS
    E.assert_no_label_inputs({'metadata': {E.KF_META: blk}})                           # proprioception, not a label
    assert E.kf_summary(blk)['n_ee_events'] == 3 and E.kf_summary(no)['n_ee_events'] == 0
    det = KF.unpack_events(blk, detail=True)
    assert np.allclose(np.asarray([d['ee'] for d in det]), ee[steps], atol=1e-6)
    # training with labels: ee_pos_events = labels.ee_at(label_index(steps)) (stored = logical + 1 here)
    uid = 'task::demo_1'
    write_labels(tmp_path, uid)
    lab = LB.LabelStore(tmp_path).load(uid)

    def stored(f):
        return np.asarray(f, np.int64) + 1
    rep = lab.ee_pos[np.arange(300) + 1]                     # a replay that holds the labels' end effector
    bl = E.keyframe_block(q, read, ee_pos=rep, labels=lab, label_index=stored, **kw)
    assert bl['ee_pos_events'].shape == (KF.N_KF_MAX, 3) and bl['ee_pos_events'].dtype == np.float32
    assert np.array_equal(bl['ee_pos_events'][:3], lab.ee_at(np.asarray(steps) + 1))
    assert np.isnan(bl['ee_pos_events'][3:]).all() and np.array_equal(bl['ee_events'][:3], bl['ee_pos_events'][:3])
    assert KF.ee_events_label_err(bl['ee_events'], bl['ee_pos_events'], bl['steps']) == 0.0
    with pytest.raises(AssertionError, match='ee_pos_events'):
        E.assert_no_label_inputs({'metadata': {E.KF_META: bl}})
    rep2 = rep.copy()
    rep2[150] += 0.01                                        # 1 cm off at the release step only
    off = E.keyframe_block(q, read, ee_pos=rep2, labels=lab, label_index=stored, **kw)
    with pytest.raises(ValueError, match=r'event row 1 \(step 150'):
        KF.ee_events_label_err(off['ee_events'], off['ee_pos_events'], off['steps'])


# ------------------------------------------------------------------------------------------------ tools/ksp11/labels.py
def test_labels_helpers_nearest_moving_and_px_at(tmp_path):
    assert LB.nearest_object([[0, 0, 0], [1, 0, 0], [0.2, 0, 0]], [0.15, 0, 0]) == 2
    assert LB.nearest_object([[np.nan] * 3, [1, 0, 0]], [0, 0, 0]) == 1                    # NaN objects skipped
    assert LB.nearest_object([[0, 0, 0]], [np.nan, 0, 0]) == -1 and LB.nearest_object(np.zeros((0, 3)), [0, 0, 0]) == -1
    assert LB.nearest_object([[1, 0, 0], [-1, 0, 0]], [0, 0, 0]) == 0                       # tie -> lower index
    a = np.zeros((3, 3))
    b = a.copy()
    b[1, 2] = 0.05
    b[2, 0] = 0.004
    assert LB.moving_object(a, b) == 1 and LB.moving_object(a, b, min_m=0.1) == -1
    assert LB.moving_object(a, a) == -1 and LB.moving_object(np.zeros((0, 3)), np.zeros((0, 3))) == -1
    with pytest.raises(ValueError):
        LB.moving_object(a, b[:2])
    uid = 'repo/suite::demonstration_data/view/put_bowl_demo.hdf5::demo_1'
    path = write_labels(tmp_path, uid)
    assert path == tmp_path / 'repo/suite__demonstration_data/view/put_bowl_demo.hdf5__demo_1.npz'   # runbook rule
    d = LB.load_demo(tmp_path, uid)
    assert (d.T, d.n_obj, d.names, d.uid, d.vis_source) == (301, 3, ['bowl', 'plate', 'cheese'], uid, 'file')
    px, vis = d.px_at(7)                                               # odd frame: the last object is invisible
    assert px.shape == (3, 2) and px.dtype == np.float32 and vis.tolist() == [True, True, False]
    assert np.allclose(px[:2], [[10, 12], [50, 12]]) and np.isnan(px[2]).all()
    pxs, viss = d.px_at([6, 7])
    assert pxs.shape == (2, 3, 2) and viss[:, 2].tolist() == [True, False]
    assert d.nearest_at(50) == 0 and d.nearest_at(150) == 1 and d.nearest_at(250) == 2
    assert d.pos_at(10).shape == (3, 3) and d.ee_at([1, 2]).shape == (2, 3)
    with pytest.raises(IndexError, match=f'{uid}.*T = 301'):
        d.px_at(301)


REST_T = 200
REST_NAMES = ('bowl', 'plate', 'stove', 'mug')


def write_rest_labels(root, uid='task::demo_rest'):
    """Synthetic trajectories for the v11.1b next-rest labels (T = 200, 20 Hz, 1 cm / step while moving):
    0 bowl  rests 0..49, moves 50..99, rests 100..199 (invisible at frame 100, its rest frame)
    1 plate moves 50..69, HOVERS 70..74 (5 steps), moves 75..104, rests from 105
    2 stove never moves (it drifts 1 mm / step: below corr_rest_eps)
    3 mug   moves 150..194, rests 195..199 (a rest that runs into the end of the demo)
    obj_px = (10 + 40 o, frame): the row coordinate v names the frame."""
    t = np.arange(REST_T, dtype=np.float64)
    x = np.zeros((REST_T, 4))
    x[:, 0] = np.clip(t - 50, 0, 50) * 0.01
    x[:, 1] = np.where(t <= 70, np.clip(t - 50, 0, 20), np.where(t <= 75, 20, np.clip(t - 55, 20, 50))) * 0.01
    x[:, 2] = t * 0.001
    x[:, 3] = np.clip(t - 150, 0, 45) * 0.01
    pos = np.zeros((REST_T, 4, 3), np.float32)
    pos[..., 0] = x
    px = np.stack([np.broadcast_to(10.0 + 40 * np.arange(4), (REST_T, 4)), np.broadcast_to(t[:, None], (REST_T, 4))],
                  -1).astype(np.float32)
    vis = np.ones((REST_T, 4), bool)
    vis[100, 0] = False
    p = Path(root) / (LB.flat_name(uid) + '.npz')
    np.savez(p, obj_names=np.array(REST_NAMES), obj_pos=pos, obj_px=px, obj_vis=vis, ee_pos=np.zeros((REST_T, 3)))
    return uid


def test_labels_next_rest_step_and_px_dst_at(tmp_path):
    """v11.1b destination target (tools/ksp11/labels.py DemoLabels.next_rest_step / px_dst_at): rest 0..49, moving
    50..99, rest 100..199 -> step 10 -> 100, 70 -> 100, 150 -> 199; a 5-step hover inside the motion is no rest
    (window 20); an object that never moves -> T - 1; a rest that runs into the demo's end counts."""
    d = LB.LabelStore(tmp_path).load(write_rest_labels(tmp_path))
    r = d.next_rest_step(10, window=20, eps=0.002)
    assert r.dtype == np.int64 and r.shape == (4,) and r.tolist() == [100, 105, 199, 195]
    assert d.next_rest_step(70)[0] == 100 and d.next_rest_step(150)[0] == 199          # defaults window 20, eps 2 mm
    assert d.next_rest_step(72).tolist()[:2] == [100, 105]                            # inside the hover: still moving on
    assert d.next_rest_step(10, window=3)[1] == 70                                    # a 3-step window: the hover is rest
    assert d.next_rest_step(160).tolist() == [199, 199, 199, 195] and d.next_rest_step(199).tolist() == [199] * 4
    assert d.next_rest_step(160, eps=0.02)[3] == 199                                  # eps above 1 cm / step: no motion
    assert d.next_rest_step(10, eps=0.0005)[2] == 199                                 # drifting until the end: rest = end
    px, vis = d.px_dst_at(10)
    assert px.shape == (4, 2) and px.dtype == np.float32 and vis.dtype == bool
    assert vis.tolist() == [False, True, True, True] and np.isnan(px[0]).all()        # bowl invisible at its rest frame
    assert px[1:, 1].tolist() == [105.0, 199.0, 195.0] and px[1:, 0].tolist() == [50.0, 90.0, 130.0]
    assert np.allclose(d.px_dst_at(150)[0][:, 1], [199, 199, 199, 195])
    # settling after the reset (Fable on K11_P0c_events 2b): an object that moves during the first SETTLE_STEPS frames
    # (physics settling) must not make "its next rest" the origin for the rows before its real carry
    pos2 = d.obj_pos.copy()
    pos2[:8, 0, 0] = np.linspace(0.05, 0.0, 8)                       # the bowl drops into place over frames 0..7
    d2 = LB.DemoLabels(d.uid, d.path, d.names, pos2, d.obj_px, d.obj_vis, d.ee_pos)
    assert d2.next_rest_step(0)[0] == 100 and d2.next_rest_step(0, settle=0)[0] == 7
    assert d2.next_rest_step(0, settle=LB.SETTLE_STEPS).tolist() == d.next_rest_step(0).tolist()
    for bad in (dict(window=0), dict(eps=0.0)):
        with pytest.raises(ValueError):
            d.next_rest_step(10, **bad)
    with pytest.raises(IndexError, match='T = 200'):
        d.next_rest_step(200)


def test_query_corr_labels_next_rest_rows(tmp_path):
    """The _dst rows of query_corr_labels = px_dst_at at each row's stored current frame (window / eps passed)."""
    uid = write_rest_labels(tmp_path)
    store = LB.LabelStore(tmp_path)
    trip = np.array([[9, 0, 0], [149, 0, 0]])                             # current frames 10 and 150 (offset 1)
    px, vis, pxd, visd = D.query_corr_labels(trip, np.array([uid]), np.array([REST_T]), 1, store.load, None,
                                             list(REST_NAMES))
    assert px[:, 1, 1].tolist() == [10.0, 150.0]                          # the current pixels
    assert np.isnan(pxd[0, 0]).all() and not visd[0, 0]                  # bowl: rest frame 100 (invisible)
    assert pxd[0, 1:, 1].tolist() == [105.0, 199.0, 195.0] and pxd[1, :, 1].tolist() == [199.0, 199.0, 199.0, 195.0]
    _, _, p3, _ = D.query_corr_labels(trip[:1], np.array([uid]), np.array([REST_T]), 1, store.load, None,
                                      list(REST_NAMES), rest_window=3)
    assert p3[0, 1, 1] == 70.0                                            # the hover is a 3-step rest
    _, _, p4, _ = D.query_corr_labels(trip[:1], np.array([uid]), np.array([REST_T]), 1, store.load,
                                      lambda u, f: np.asarray(f) + 100, list(REST_NAMES))
    assert p4[0, 0, 1] == 199.0                                           # stored frame 110: the bowl rests already


def test_labels_resolution_rules_aliases_and_loud_failures(tmp_path):
    root = tmp_path / 'lab'
    root.mkdir()
    uid = 'repo/suite::demonstration_data/view/put_bowl_demo.hdf5::demo_1'
    T, n = 40, 2
    base = dict(obj_pos=np.zeros((T, n, 3), np.float32), obj_px=np.full((T, n, 2), 100.0, np.float32),
                ee_pos=np.zeros((T, 3), np.float32))
    # rule 2: flat file name ('/' -> '__' too), aliases (object_names, eef_pos), no visibility flag -> derived
    flat = root / (LB.flat_name(uid).replace('/', '__') + '.npz')
    px = base['obj_px'].copy()
    px[:, 1, 0] = 300.0                                                # outside the 256 image
    px[3, 0] = np.nan
    np.savez(flat, object_names=np.array(['bowl', 'plate']), obj_pos=base['obj_pos'], obj_px=px,
             eef_pos=base['ee_pos'], episode_uid=np.array(uid))
    store = LB.LabelStore(root)
    assert store.path(uid) == flat and store.has(uid)
    d = store.load(uid)
    assert d.vis_source == 'derived' and d.obj_vis[:, 1].sum() == 0 and not d.obj_vis[3, 0] and d.obj_vis[4, 0]
    assert store.load(uid) is d                                        # LRU cache
    # rule 3: index.json (gen_k8_world_sidecar layout: ep/<file>; obj_names from the index when the npz has none)
    uid3 = 'task_b::demo_4'
    (root / 'ep').mkdir()
    np.savez(root / 'ep' / 'abc.npz', **base)
    (root / 'index.json').write_text(json.dumps({'episodes': {uid3: {'file': 'abc.npz', 'object_names': ['x', 'y']}},
                                                 'failures': {'task_b::demo_9': 'replay diverged'}}))
    s2 = LB.LabelStore(root)
    assert s2.path(uid3) == root / 'ep' / 'abc.npz' and s2.load(uid3).names == ['x', 'y']
    with pytest.raises(FileNotFoundError, match='FAILED.*replay diverged'):
        s2.path('task_b::demo_9')
    # rule 4: the fallback glob on the basename (one match), ambiguous with two
    uid4 = 'other/suite::demonstration_data/view/open_drawer_demo.hdf5::demo_2'
    (root / 'deep' / 'x').mkdir(parents=True)
    np.savez(root / 'deep' / 'x' / 'open_drawer_demo.hdf5__demo_2.npz', obj_names=np.array(['a', 'b']), **base)
    assert LB.LabelStore(root).path(uid4).name == 'open_drawer_demo.hdf5__demo_2.npz'
    (root / 'deep' / 'y').mkdir()
    np.savez(root / 'deep' / 'y' / 'open_drawer_demo.hdf5__demo_2.npz', obj_names=np.array(['a', 'b']), **base)
    with pytest.raises(FileNotFoundError, match='ambiguous'):
        LB.LabelStore(root).path(uid4)
    # rule 5: the k8 sidecar naming sha1(uid)[:20]
    uid5 = 'task_c::demo_0'
    sha = hashlib.sha1(uid5.encode()).hexdigest()[:20]
    np.savez(root / 'ep' / f'{sha}.npz', obj_names=np.array(['a', 'b']), **base)
    assert LB.LabelStore(root).path(uid5).name == f'{sha}.npz'
    # missing: the uid it looked for, loudly
    with pytest.raises(FileNotFoundError, match="'task_z::demo_1'.*tried"):
        LB.LabelStore(root).load('task_z::demo_1')
    with pytest.raises(FileNotFoundError, match='not a directory'):
        LB.LabelStore(root / 'nope')
    # invalid files: wrong uid inside, missing fields, shape errors, duplicate names
    bad_uid = 'task_d::demo_0'
    np.savez(root / (LB.flat_name(bad_uid) + '.npz'), obj_names=np.array(['a', 'b']), episode_uid=np.array('else'),
             **base)
    with pytest.raises(ValueError, match="'else'"):
        LB.LabelStore(root).load(bad_uid)
    for name, fields, msg in (
            ('m1', dict(obj_names=np.array(['a', 'b']), obj_pos=base['obj_pos'], ee_pos=base['ee_pos']), 'missing'),
            ('m2', dict(obj_names=np.array(['a', 'b', 'c']), **base), 'obj_pos shape'),
            ('m3', dict(obj_names=np.array(['a', 'a']), **base), 'duplicate'),
            ('m4', dict(obj_names=np.array(['a', 'b']), obj_vis=np.ones((T + 1, n), bool), **base), 'obj_vis shape')):
        np.savez(root / f'{name}__demo_0.npz', **fields)
        with pytest.raises(ValueError, match=msg):
            LB.LabelStore(root).load(f'{name}::demo_0')
    # picklable without its caches (DataLoader workers)
    import pickle
    s3 = pickle.loads(pickle.dumps(store))
    assert s3.root == store.root and s3._demos == {} and s3.load(uid).names == ['bowl', 'plate']


def test_labels_check_cli_coverage_per_manifest(tmp_path, capsys):
    root = tmp_path / 'lab'
    task = 'repo/suite::demonstration_data/view/put_bowl_demo.hdf5'
    for k in (0, 1, 2):
        write_labels(root, f'{task}::demo_{k}', T=301 if k != 2 else 300)
    write_labels(root, 'other::demo_0', names=('plate', 'bowl', 'cheese'))            # another order, unreferenced
    np.savez(root / 'broken.npz', obj_pos=np.zeros((3, 1, 3)))
    man = tmp_path / 'm.json'
    eps = [dict(episode_uid=f'{task}::demo_{k}', demo_key=f'demo_{k}', role='train', length=301) for k in range(4)]
    eps.append(dict(episode_uid=f'{task}::demo_9', demo_key='demo_9', role='test', length=301))
    man.write_text(json.dumps(dict(task_uid=task, episodes=eps)))
    rep = LB.check(root, [man], roles=('train',))
    assert rep['walk']['n_files'] == 5 and rep['walk']['n_invalid'] == 1 and rep['walk']['n_valid'] == 4
    row = rep['manifests'][0]
    assert (row['n_episodes'], row['labelled'], row['names_orders'], row['n_obj']) == (4, 3, 1, 3)
    assert row['missing'] == [f'{task}::demo_3'] and [m['uid'] for m in row['T_mismatch']] == [f'{task}::demo_2']
    assert row['vis_frac'] is not None and rep['unreferenced_files'] == 2
    assert rep['totals']['missing'] == 1 and rep['totals']['invalid'] == 1
    out = tmp_path / 'rep.json'
    assert LB.main(['check', '--root', str(root), '--manifest', str(man), '--roles', 'train', '--json', str(out)]) == 1
    text = capsys.readouterr().out
    assert 'INVALID' in text and 'missing' in text and json.loads(out.read_text())['totals']['labelled'] == 3
    (root / 'broken.npz').unlink()
    assert LB.main(['check', '--root', str(root), '--manifest', str(man), '--roles', 'train']) == 0
    assert LB.main(['check', '--root', str(root), '--manifest', str(man), '--roles', 'train', '--strict']) == 1
    assert LB.main(['where', '--root', str(root), '--uid', f'{task}::demo_1']) == 0
    assert capsys.readouterr().out.strip().endswith('put_bowl_demo.hdf5__demo_1.npz')


# ------------------------------------------------------------------------------------------------ augmentation map
def test_src_map_under_duplicated_chunk_augmentation():
    T = 300
    a = np.zeros((T, 10))
    a[:, 3:9] = [1, 0, 0, 0, 1, 0]
    # pause inserted at step 50: source chunk 2 is shown 4 times (prompt chunks 2-5), later chunks shift by 3
    cp = pt.warp_prompt(a, tw.WarpSpec(boundaries=[0, T], speeds=[1.0], pauses=[(50, 60)], offset=0), 'pause', 20)
    n = cp.n_chunks
    src = E.source_chunk_map(n, cp, 20)
    assert np.array_equal(src, A9.chunk_source_chunks(cp))           # = the training metadata ksp9_src_chunk
    assert src.tolist()[:7] == [0, 1, 2, 2, 2, 2, 3] and len(src) == n == 18
    blk = E.keyframe_block(qpos_of(width_profile()),
                           lambda s, k: {kk: np.stack([coded(int(x), c) for x in s]) for c, kk in enumerate(k)},
                           delta=0.01, seed=KF.seed_from_uid('u'), src_map=src, frame_shape=(3, H, W))
    assert blk['src_map'].tolist() == src.tolist()
    assert blk['steps'][:3].tolist() == [60, 150, 230]                # events stay in the SOURCE timeline
    phase, kk, rho = chain_layout(n)
    cands = KF.candidates(n, 20, phase, kk, rho, KF.unpack_events(blk), blk['src_map'], None, 0)
    nat = [(c['kind'], c['chunk'], c['step']) for c in cands if c['is_native']]
    # source chunks 3 / 7 / 11 -> the FIRST prompt chunk showing them: 6 / 10 / 14
    assert nat == [('grasp', 6, 60), ('release', 10, 150), ('grasp', 14, 230)]
    # speed 2: odd source chunks are skipped -> their events are absent (keyframes rule), even ones remain
    fast = pt.global_speed(a, 2.0)
    src2 = E.source_chunk_map(fast.n_chunks, fast)
    assert src2.tolist() == list(range(0, 15, 2))
    c2 = KF.candidates(fast.n_chunks, 20, *chain_layout(fast.n_chunks), EVENTS, src2, None, 0)
    assert [c['step'] for c in c2 if c['is_native']] == []            # chunks 3, 7, 11 all skipped
    # identity and a mismatched chunk count
    assert E.source_chunk_map(5).tolist() == [0, 1, 2, 3, 4]
    with pytest.raises(ValueError):
        E.source_chunk_map(n + 1, cp)


def test_src_map_marks_foreign_source_chunks():
    """Prompt surgery mixes two demos (cp.sources 1): the block's events are the primary demo's -> -1 there."""
    T = 200
    a = np.zeros((T, 10))
    a[:, 3:9] = [1, 0, 0, 0, 1, 0]
    a[60:140, 9] = 1.0
    b = a.copy()
    km_a = np.zeros(10, bool)
    km_a[3:5] = True
    cp = pt.prompt_surgery(a, b, mode='swap_keys', key_mask_a=km_a, key_mask_b=km_a.copy())
    src = E.source_chunk_map(cp.n_chunks, cp)
    assert (src[np.asarray(cp.sources) == 1] == -1).all() and (src[np.asarray(cp.sources) == 0] >= 0).all()
    c = KF.candidates(cp.n_chunks, 20, *chain_layout(cp.n_chunks), [(65, 'grasp')], src, None, 0)
    assert [x for x in c if x['is_native']] == []                     # chunk 3 is demo B's: no primary event there


# ------------------------------------------------------------------------------------------------ eval side
def test_attach_keyframes_fake_accessor():
    acc = FakeAccessor()
    n = 15
    prompt = eval_prompt(n)
    before = {k: v for k, v in prompt['metadata'].items()}
    out = E.attach_keyframes(prompt, acc, chunk_n=20, delta=0.01, prompt_uid=acc.episode_uid)
    assert prompt['metadata'] == before and E.KF_META not in prompt['metadata']        # input not mutated
    assert out['obs'] is prompt['obs'] and out['metadata']['task_indices'] is prompt['metadata']['task_indices']
    blk = out['metadata'][E.KF_META]
    assert blk['agentview'].shape == (KF.N_KF_MAX, 3, H, W) == blk['wrist'].shape
    assert blk['agentview'].dtype == np.float32 and blk['valid'].tolist() == [True] * 3 + [False] * 5
    assert KF.unpack_events(blk) == EVENTS and blk['src_map'].tolist() == list(range(n))
    assert acc.calls == [[60, 150, 230]]                               # native steps through the accessor's reader
    for j, (s, _) in enumerate(EVENTS):
        assert np.array_equal(blk['agentview'][j], coded(s, 0)) and np.array_equal(blk['wrist'][j], coded(s, 1))
    assert np.array_equal(blk['seed'], KF.seed_from_uid(acc.episode_uid))
    # the encoder's consumption (ksp11.policy._compile_keyframes): candidates from the block alone
    phase, kk, rho = chain_layout(n)
    cands = KF.candidates(n, 20, phase, kk, rho, KF.unpack_events(blk), blk['src_map'],
                          KF.rng_from_seed(blk['seed']), 2)
    assert sorted(c['step'] for c in cands if c['is_native']) == [60, 150, 230]
    assert sum(c['kind'] == 'random' for c in cands) == 2
    rows = np.flatnonzero(blk['valid'])
    for c in cands:
        if c['is_native']:
            assert int(blk['steps'][rows[c['event']]]) == c['step']
    s = E.kf_summary(blk)
    assert s['n_events'] == 3 and s['n_packed'] == 3 and s['events'] == [[60, 'grasp'], [150, 'release'], [230, 'grasp']]
    assert s['src_chunks'] == [3, 7, 11] and s['src_map_identity'] and s['n_chunks'] == n
    assert s['seed'] == hashlib.sha256(acc.episode_uid.encode()).digest()[:8].hex()


def test_attach_keyframes_transform_wrist_assignment_and_fallbacks():
    acc = FakeAccessor()
    T = 300
    a = np.zeros((T, 10))
    a[:, 3:9] = [1, 0, 0, 0, 1, 0]
    cp = pt.warp_prompt(a, tw.WarpSpec(boundaries=[0, T], speeds=[1.0], pauses=[(50, 60)], offset=0), 'pause', 20)
    out = E.attach_keyframes(eval_prompt(cp.n_chunks), acc, chunk_n=20, delta=0.01, prompt_uid='x', transform_cp=cp)
    blk = out['metadata'][E.KF_META]
    assert blk['src_map'].tolist() == A9.chunk_source_chunks(cp).tolist() and KF.unpack_events(blk) == EVENTS
    assert not E.kf_summary(blk)['src_map_identity']
    with pytest.raises(ValueError):                                    # the cp must be the prompt's own
        E.attach_keyframes(eval_prompt(cp.n_chunks + 2), acc, chunk_n=20, delta=0.01, prompt_uid='x',
                           transform_cp=cp)
    # --prompt-assignment = another prompt demo: its own uid -> its own seed (the uid of the accessor by default)
    other = FakeAccessor(uid='chain::task_a::demo_9')
    b2 = E.attach_keyframes(eval_prompt(15), other, chunk_n=20, delta=0.01)['metadata'][E.KF_META]
    assert np.array_equal(b2['seed'], KF.seed_from_uid('chain::task_a::demo_9'))
    assert not np.array_equal(b2['seed'], KF.seed_from_uid(acc.episode_uid))
    # no batch dim on the prompt obs is accepted too; kf_wrist none -> zero wrist slots
    nb = E.attach_keyframes(eval_prompt(15, batch=False), FakeAccessor(), chunk_n=20, delta=0.01, prompt_uid='x',
                            read_wrist=False)['metadata'][E.KF_META]
    assert nb['valid'].sum() == 3 and not nb['wrist'].any() and nb['agentview'].any()
    # no width in the accessor -> the commanded gripper channel, loudly
    with pytest.warns(UserWarning, match='commanded gripper'):
        cmd = E.attach_keyframes(eval_prompt(15), FakeAccessor(width=False), chunk_n=20, delta=0.01,
                                 prompt_uid='x')['metadata'][E.KF_META]
    assert [k for _, k in KF.unpack_events(cmd)] == ['grasp', 'release', 'grasp']
    with pytest.raises(TypeError, match='accessor object'):
        E.attach_keyframes(eval_prompt(15), lambda f: {}, chunk_n=20, delta=0.01, prompt_uid='x')
    with pytest.raises(ValueError, match='uid'):
        E.attach_keyframes(eval_prompt(15), SimpleNamespace(get=acc.get, lowdim=acc.lowdim), chunk_n=20, delta=0.01)


def test_attach_keyframes_event_rule_registry(monkeypatch):
    """tools/ksp/eval_run.py passes only kf_grip_delta: ksp11.eval.make_engine registers the evaluated policy's event
    rule, attach_keyframes(events=None) uses it and the block records it; an explicit events argument wins; nothing
    registered -> DEFAULT_KSP11's rule (loudly); a policy without a ksp11 config leaves the registry alone."""
    from ksp10 import eval as k10e
    slip = FakeAccessor()
    slip.q = qpos_of(slip_profile())

    def attach(**kw):
        return E.attach_keyframes(eval_prompt(15), slip, chunk_n=20, delta=0.01, prompt_uid='x', **kw)[
            'metadata'][E.KF_META]
    monkeypatch.setattr(k10e, 'make_engine', lambda runner, policy, **kw: SimpleNamespace(
        recorder=SimpleNamespace(calls=[]), run_batch=lambda *a, **k: []))
    runner = SimpleNamespace(exec_action_horizon=8)
    try:
        E.set_eval_events(None)
        assert E.eval_events() == C.event_config(C.DEFAULT_KSP11)
        assert KF.unpack_events(attach()) == EVENTS                                     # DEFAULT: v11_1
        old = SimpleNamespace(obs_encoder=SimpleNamespace(ksp11_cfg=C.resolve(dict(kf_event_rule='v11_0'))))
        E.make_engine(runner, old)
        b0 = attach()
        assert KF.unpack_events(b0) == SLIP_V110
        assert E.kf_summary(b0)['event_rule'] == dict(rule='v11_0', delta=0.01, open_frac=0.5, min_dwell=10)
        assert KF.unpack_events(attach(events=dict(rule='v11_1', open_frac=0.5, min_dwell=10))) == EVENTS
        E.make_engine(runner, 'policy')                                                 # no ksp11 config: unchanged
        assert E.eval_events() == dict(rule='v11_0', open_frac=0.5, min_dwell=10)
        new = SimpleNamespace(obs_encoder=SimpleNamespace(ksp11_cfg=C.resolve({})))
        E.make_engine(runner, new)
        b1 = attach()
        assert KF.unpack_events(b1) == EVENTS
        KF.check_event_rule(b1['event_rule'], 'v11_1', 0.01, 0.5, 10)
        with pytest.raises(ValueError, match='expects v11_0'):                          # the encoder's refusal
            KF.check_event_rule(b1['event_rule'], 'v11_0', 0.01)
    finally:
        E.set_eval_events(None)


def test_source_accessor_wraps_prompt_source():
    acc = FakeAccessor()

    class FakeSource:                                                  # ksp.eval.libero_rollout.PromptSource API
        def accessor(self, i):
            assert i == 4
            return acc.get

        def raw_lowdim(self, i, key):
            return acc.lowdim(key)

        def raw_actions(self, i):
            return acc.acts

        def episode_uid(self, i):
            return 'ep_4'
    sa = E.source_accessor(FakeSource(), 4)
    assert sa.episode_uid == 'ep_4' and sa.get == acc.get and sa.lowdim('gripper_states') is acc.q
    blk = E.attach_keyframes(eval_prompt(15), sa, chunk_n=20, delta=0.01)['metadata'][E.KF_META]
    assert np.array_equal(blk['seed'], KF.seed_from_uid('ep_4')) and KF.unpack_events(blk) == EVENTS
    assert np.isnan(blk['ee_events']).all()                  # v14 (brief M11): this source has no ee_pos -> NaN


class EEAccessor(FakeAccessor):
    """FakeAccessor whose lowdim also serves the full-rate proprioceptive ee_pos (ksp11.eval.EE_KEY)."""

    def __init__(self, ee, **kw):
        super().__init__(**kw)
        self.ee = ee

    def lowdim(self, key):
        return self.ee if key == E.EE_KEY else super().lowdim(key)


def test_attach_keyframes_ee_events_from_the_accessor_lowdim():
    """v14 servo_z_at event (brief M11), evaluation: attach_keyframes reads accessor.lowdim(EE_KEY) (through
    SourceAccessor: PromptSource.raw_lowdim, the same logical timeline as the width) -> ee_events at the event steps;
    an accessor without that key (KeyError) or without lowdim -> NaN rows; never a label field (assert_no_label_inputs)."""
    ev = C.event_config(C.resolve({}))
    ee = demo_ee()
    acc = EEAccessor(ee)

    class FakeSource:                                        # ksp.eval.libero_rollout.PromptSource API
        def accessor(self, i):
            return acc.get

        def raw_lowdim(self, i, key):
            return acc.lowdim(key)

        def raw_actions(self, i):
            return acc.acts

        def episode_uid(self, i):
            return 'ep_2'
    assert E.EE_KEY == 'ee_pos'
    for a in (acc, E.source_accessor(FakeSource(), 2)):
        out = E.attach_keyframes(eval_prompt(15), a, chunk_n=20, delta=0.01, prompt_uid='x', events=ev)
        E.assert_no_label_inputs(out)
        blk = out['metadata'][E.KF_META]
        assert KF.unpack_events(blk) == EVENTS
        assert np.array_equal(blk['ee_events'][:3], ee[[s for s, _ in EVENTS]].astype(np.float32))
        assert np.isnan(blk['ee_events'][3:]).all()
    plain = E.attach_keyframes(eval_prompt(15), FakeAccessor(), chunk_n=20, delta=0.01, prompt_uid='x', events=ev)
    assert np.isnan(plain['metadata'][E.KF_META]['ee_events']).all()
    bare = SimpleNamespace(get=acc.get, raw_actions=acc.raw_actions, episode_uid='u')       # no lowdim at all
    with pytest.warns(UserWarning, match='commanded gripper'):
        nb = E.attach_keyframes(eval_prompt(15), bare, chunk_n=20, delta=0.01, events=ev)['metadata'][E.KF_META]
    assert nb['valid'].sum() == 3 and np.isnan(nb['ee_events']).all()


# ------------------------------------------------------------------------------------------------ seeds
def test_seed_from_uid_determinism():
    uid = 'libero_goal_chain::task_b::demo_12'
    s1 = E.block_seed(None, uid)
    assert np.array_equal(s1, E.block_seed(None, uid)) and s1.dtype == np.uint8 and s1.shape == (8,)
    assert bytes(s1.tolist()) == hashlib.sha256(uid.encode()).digest()[:8]
    want = np.random.default_rng(int.from_bytes(hashlib.sha256(uid.encode()).digest()[:8], 'little'))
    assert np.array_equal(KF.rng_from_seed(s1).integers(0, 10 ** 9, 6), want.integers(0, 10 ** 9, 6))
    assert not np.array_equal(s1, E.block_seed(None, uid + 'x'))
    # same uid -> the same random control candidates in every condition / batch; another uid differs somewhere
    phase, kk, rho = chain_layout(40)

    def rnd(u):
        return [c['chunk'] for c in KF.candidates(40, 20, phase, kk, rho, [], None,
                                                    KF.rng_from_seed(E.block_seed(None, u)), 2) if c['kind'] == 'random']
    assert rnd(uid) == rnd(uid)
    assert any(rnd(uid) != rnd(f'{uid}_{i}') for i in range(5))
    # training: 8 bytes of the dataset rng (deterministic given its state), independent of the uid
    t1 = E.block_seed(np.random.default_rng(5), uid)
    assert np.array_equal(t1, E.block_seed(np.random.default_rng(5), 'other')) and t1.dtype == np.uint8
    assert not np.array_equal(t1, E.block_seed(np.random.default_rng(6), uid))


# ------------------------------------------------------------------------------------------------ data side (fake BPP)
class FakeSampler:
    """The prompt sampler API ksp11.data uses (BPP SequenceSampler: prepared_replay_buffer, sample_prompting_data,
    sample_sequence_with_pair_prompting) over two segments; stored RGB is raw THWC uint8 (index-coded)."""

    def __init__(self, lengths=(120, 300), width=True):
        self.shape_meta = {'prompt_chunk_n_actions': 20}
        ends = np.cumsum(lengths)
        self.replay_buffer = SimpleNamespace(task_lengths=np.asarray(lengths), task_data_ends=ends,
                                             task_labels_ends=ends.copy(), is_key_upsampled=lambda k: False)
        N = int(ends[-1])
        self.rgb_keys = ['agentview_rgb', 'eye_in_hand_rgb']
        g = np.arange(N)
        img = np.zeros((N, H, W, 3), np.uint8)
        img[..., 0] = (g % 256)[:, None, None]
        img[..., 1] = (g // 256)[:, None, None]
        self.prepared_replay_buffer = {'agentview_rgb': img, 'eye_in_hand_rgb': 255 - img,
                                       'ee_pos': np.zeros((N, 3), np.float32), 'action': np.zeros((N, 10), np.float32)}
        if width:
            w = np.concatenate([np.full(lengths[0], 0.08), width_profile(lengths[1])])
            self.prepared_replay_buffer['gripper_states'] = qpos_of(w).astype(np.float32)
        self.read = []
        self.ignore_rgb_is_applied = False

    def sample_prompting_data(self, data_idx, label_idx, eos, multi_step=False, trim_to_sequence_length=False,
                              downsample_obs_by_chunk=False):
        assert not downsample_obs_by_chunk and not multi_step
        idx = np.asarray(data_idx, np.int64)
        self.read.append(idx.tolist())
        keys = ([] if self.ignore_rgb_is_applied else self.rgb_keys) + \
            [k for k in ('ee_pos', 'gripper_states') if k in self.prepared_replay_buffer]
        return {'obs': {k: self.prepared_replay_buffer[k][idx] for k in keys},
                'action': self.prepared_replay_buffer['action'][idx]}

    def ignore_rgb(self, apply=True):
        self.ignore_rgb_is_applied = apply

    def sample_sequence_with_pair_prompting(self, idx):
        raise AssertionError('the native prompt path must not run while decoding key frames')


def bpp_decode(x):
    """The fake dataset's own decode (BPP: THWC uint8 -> CHW float / 255, flipped upright)."""
    return (np.moveaxis(np.asarray(x), -1, 1).astype(np.float32) / 255.0)[:, :, ::-1].copy()


class FakePromptDataset:
    """LiberoReplayImageDataset.__getitem__ shape: sampler.sample_sequence(idx) -> decode the prompt's RGB."""

    def __init__(self, sampler):
        self.sampler = sampler

    def __getitem__(self, idx):
        data = self.sampler.sample_sequence_with_pair_prompting(idx)
        obs = data['prompt']['obs']
        for k in list(obs):
            if k in self.sampler.rgb_keys:
                obs[k] = bpp_decode(obs[k])
        return {'obs': {'prompt': data['prompt']}, 'metadata': {}}


def fake_ds(width=True, **cfg):
    s = FakeSampler(width=width)
    return SimpleNamespace(cfg11=D.ksp11_data_config(cfg or None), prompt_dataset=FakePromptDataset(s),
                           _prompt_indices=np.array([1, 0]), _task_to_episode=np.array([0, 1]),
                           _episode_uids=np.array(['task::demo_0', 'task::demo_1']))


def train_prompt(n, src=None):
    p = {'obs': {'agentview_rgb': np.zeros((n, 3, H, W), np.float32),
                 'eye_in_hand_rgb': np.zeros((n, 3, H, W), np.float32)}, 'metadata': {}}
    if src is not None:
        p['metadata'][D.SRC_META] = np.asarray(src)
    return p


def test_training_keyframes_native_frames_decode_and_seed():
    ds = fake_ds()
    sampler = ds.prompt_dataset.sampler
    native_fn = sampler.sample_sequence_with_pair_prompting
    blk = D.training_keyframes(ds, train_prompt(15), 0, np.random.default_rng(3))       # item 0 -> segment 1
    assert KF.unpack_events(blk) == EVENTS and blk['src_map'].tolist() == list(range(15))
    start = 120                                                       # segment 1 starts after segment 0
    assert sampler.read == [[start + 60, start + 150, start + 230]]   # logical steps of the SOURCE segment
    raw = sampler.prepared_replay_buffer
    for j, (s, _) in enumerate(EVENTS):                               # the dataset's own decode, no transform
        assert np.array_equal(blk['agentview'][j], bpp_decode(raw['agentview_rgb'][[start + s]])[0])
        assert np.array_equal(blk['wrist'][j], bpp_decode(raw['eye_in_hand_rgb'][[start + s]])[0])
    assert sampler.sample_sequence_with_pair_prompting == native_fn  # the swapped method is restored
    assert np.array_equal(blk['seed'], E.block_seed(np.random.default_rng(3), 'ignored'))
    # p_aug 0 (no rng): the evaluation rule on the prompt's episode uid (item 0 -> segment 1 -> episode 1)
    b0 = D.training_keyframes(ds, train_prompt(15), 0, None)
    assert np.array_equal(b0['seed'], KF.seed_from_uid('task::demo_1'))
    assert D.prompt_episode_uid(ds, 1) == 'task::demo_0'
    # segment 0 has no gripper event: an empty block of the prompt's frame shape
    e = D.training_keyframes(ds, train_prompt(6), 1, None)
    assert not e['valid'].any() and e['agentview'].shape == (8, 3, H, W) and int(e['n_events'][0]) == 0


def test_training_keyframes_ee_events_from_the_source_replay():
    """v14 servo_z_at event (brief M11), training: ee_events = data.source_lowdim(sampler, task_idx, EE_KEY) (the prompt
    demo's own full-rate replay ee_pos, its segment's logical timeline) at the packed event steps - also under a tempo
    augmentation (still the SOURCE steps); a replay without ee_pos -> NaN rows, every other field unchanged."""
    ds = fake_ds()
    s = ds.prompt_dataset.sampler
    N = len(s.prepared_replay_buffer['ee_pos'])
    s.prepared_replay_buffer['ee_pos'] = demo_ee(N).astype(np.float32)
    start = 120                                                       # item 0 -> segment 1
    blk = D.training_keyframes(ds, train_prompt(15), 0, None)
    want = s.prepared_replay_buffer['ee_pos'][[start + st for st, _ in EVENTS]]
    assert np.array_equal(blk['ee_events'][:3], want) and np.isnan(blk['ee_events'][3:]).all()
    assert np.array_equal(D.source_lowdim(s, 1, D.EE_KEY), s.prepared_replay_buffer['ee_pos'][start:start + 300])
    T = 300
    a = np.zeros((T, 10))
    a[:, 3:9] = [1, 0, 0, 0, 1, 0]
    cp = pt.warp_prompt(a, tw.WarpSpec(boundaries=[0, T], speeds=[1.0], pauses=[(50, 60)], offset=0), 'pause', 20)
    aug = D.training_keyframes(ds, train_prompt(cp.n_chunks, A9.chunk_source_chunks(cp)), 0, None)
    assert np.array_equal(aug['ee_events'], blk['ee_events'], equal_nan=True)
    del s.prepared_replay_buffer['ee_pos']
    gone = D.training_keyframes(ds, train_prompt(15), 0, None)
    assert D.source_lowdim(s, 1, D.EE_KEY) is None and np.isnan(gone['ee_events']).all()
    assert all(np.array_equal(gone[k], blk[k]) for k in blk if k != 'ee_events')


def test_training_keyframes_under_augmentation_and_fallbacks():
    T = 300
    a = np.zeros((T, 10))
    a[:, 3:9] = [1, 0, 0, 0, 1, 0]
    cp = pt.warp_prompt(a, tw.WarpSpec(boundaries=[0, T], speeds=[1.0], pauses=[(50, 60)], offset=0), 'pause', 20)
    src = A9.chunk_source_chunks(cp)                                  # what ksp9._prompt writes to ksp9_src_chunk
    ds = fake_ds()
    blk = D.training_keyframes(ds, train_prompt(cp.n_chunks, src), 0, np.random.default_rng(0))
    assert blk['src_map'].tolist() == src.tolist() and KF.unpack_events(blk) == EVENTS
    assert ds.prompt_dataset.sampler.read == [[180, 270, 350]]       # still the source demo's steps
    with pytest.raises(ValueError, match='ksp9_src_chunk'):
        D.training_keyframes(ds, train_prompt(cp.n_chunks, src[:-1]), 0, None)
    # kf_wrist none: the wrist slots stay zero
    nw = D.training_keyframes(fake_ds(kf_wrist='none'), train_prompt(15), 0, None)
    assert nw['valid'].sum() == 3 and not nw['wrist'].any()
    # no gripper_states in the replay: events from the commanded gripper channel (> 0 closed), RGB not read for it
    nd = fake_ds(width=False)
    s = nd.prompt_dataset.sampler
    s.prepared_replay_buffer['action'][:, -1] = -1.0
    s.prepared_replay_buffer['action'][120 + 61:120 + 151, -1] = 1.0
    assert D.source_command(s, 1).shape == (300,) and not s.ignore_rgb_is_applied     # flag restored
    cmd = D.training_keyframes(nd, train_prompt(15), 0, None)
    assert KF.unpack_events(cmd) == [(61, 'grasp'), (151, 'release')]
    assert np.array_equal(cmd['agentview'][0], bpp_decode(s.prepared_replay_buffer['agentview_rgb'][[120 + 61]])[0])


def test_training_keyframes_take_the_event_rule_of_the_encoder_config():
    """v11.1b threading on the data side: encoder config -> ksp11_data_entry (= the workspace's data_config 'ksp11'
    entry) -> ksp11_data_config (self.cfg11) -> training_keyframes -> keyframe_block(events=) on the source demo's
    width (here with a slip); the block's event_rule is the encoder's (keyframes.check_event_rule passes)."""
    slip = np.concatenate([np.full(120, 0.08), slip_profile(300)])        # segment 0 (no event) + segment 1
    for user, want in ((dict(), EVENTS), (dict(kf_event_rule='v11_0'), SLIP_V110),
                       (dict(kf_grip_open_frac=0.0, kf_grip_min_dwell=0), SLIP_V110)):
        enc = C.resolve(user)
        entry = D.ksp11_data_entry(enc)
        assert {k: entry[k] for k in ('kf_event_rule', 'kf_grip_open_frac', 'kf_grip_min_dwell', 'corr_rest_window',
                                      'corr_rest_eps')} == {k: enc[k] for k in ('kf_event_rule', 'kf_grip_open_frac',
                                                                                'kf_grip_min_dwell', 'corr_rest_window',
                                                                                'corr_rest_eps')}
        assert D.ksp11_data_config(entry) == dict(entry, labels_root=None)
        ds = fake_ds(**entry)
        ds.prompt_dataset.sampler.prepared_replay_buffer['gripper_states'] = qpos_of(slip).astype(np.float32)
        blk = D.training_keyframes(ds, train_prompt(15), 0, None)
        assert KF.unpack_events(blk) == want, user
        KF.check_event_rule(blk['event_rule'], enc['kf_event_rule'], enc['kf_grip_delta'], enc['kf_grip_open_frac'],
                            enc['kf_grip_min_dwell'])
    assert D.ksp11_data_defaults() == dict(D.ksp11_data_entry(C.resolve({})), labels_root=None)


def test_training_keyframes_world_view_and_labels(tmp_path):
    """v11.1 training block: world frames of the prompt demo at its native event steps through the dataset's world
    image reader (same orientation / size / range as its agentview frames), labels at the stored frames of the events
    and of ksp9 _prompt's chunk frames."""
    renders = stored_renders(size=16)
    reader = FakeWorldReader(renders)                                  # prompt item 0 -> episode task::demo_1
    write_labels(tmp_path, 'task::demo_1')
    lab = LB.LabelStore(tmp_path).load('task::demo_1')
    ds = fake_ds(labels_root=str(tmp_path))
    T = 300
    a = np.zeros((T, 10))
    a[:, 3:9] = [1, 0, 0, 0, 1, 0]
    cp = pt.warp_prompt(a, tw.WarpSpec(boundaries=[0, T], speeds=[1.0], pauses=[(50, 60)], offset=0), 'pause', 20)
    src, frames = A9.chunk_source_chunks(cp), np.asarray(cp.frames)
    blk = D.training_keyframes(ds, train_prompt(cp.n_chunks, src), 0, None, frames, world_reader=reader, labels=lab,
                               stored=reader.stored_index)
    assert reader.calls == [('task::demo_1', [60, 150, 230])] and blk['has_world'][:3].all()
    assert np.allclose(blk['agentview_world'][:3], bpp_decode_resized(renders[[60, 150, 230]], H), atol=1e-6)
    assert blk['agentview_world'].shape == blk['agentview'].shape
    assert blk['obj_idx'][:3].tolist() == [0, 1, 2] and int(blk['n_obj'][0]) == 3
    assert blk['obj_pos_chunks'].shape == (cp.n_chunks, 3, 3)
    assert np.allclose(blk['ee_pos_chunks'][:, 2], (frames + 1) / 1000.0)  # the pause chunks repeat their frame
    assert frames[3:6].tolist() == [50, 50, 50] and src[3] * 20 == 40     # shown frame != first step of its source chunk
    assert np.allclose(blk['ee_pos_chunks'][3], blk['ee_pos_chunks'][5])
    with pytest.raises(ValueError, match='chunk frames'):
        D.training_keyframes(ds, train_prompt(cp.n_chunks, src), 0, None, frames[:-1], labels=lab)
    # no reader, no labels: the v11.0 block + has_world False, no label fields
    b0 = D.training_keyframes(ds, train_prompt(15), 0, None)
    assert not b0['has_world'].any() and not set(E.LABEL_FIELDS) & set(b0)


def test_query_corr_labels_rule_order_and_failures(tmp_path):
    for k in (0, 1, 2):
        write_labels(tmp_path, f'task::demo_{k}')
    write_labels(tmp_path, 'task::demo_3', names=('plate', 'bowl', 'cheese'))
    store = LB.LabelStore(tmp_path)
    uids = np.array([f'task::demo_{k}' for k in range(5)])
    lengths = np.array([300, 120])
    trip = np.array([[10, 0, 0], [299, 1, 0], [118, 2, 1], [119, 2, 1]])
    px, vis, pxd, visd = D.query_corr_labels(trip, uids, lengths, 1, store.load, None, ['bowl', 'plate', 'cheese'],
                                             'task::demo_0')
    assert px.shape == (4, 3, 2) and px.dtype == np.float32 and vis.shape == (4, 3) and vis.dtype == bool
    assert pxd.shape == px.shape and pxd.dtype == np.float32 and visd.shape == vis.shape and visd.dtype == bool
    # current frame = min(t + 1, length - 1): 11, 299 (clamped), 119, 119 (clamped); v = 5 + frame % 250
    assert px[:, 0, 1].tolist() == [5.0 + 11, 5.0 + 299 % 250, 5.0 + 119, 5.0 + 119]
    assert vis[:, 2].tolist() == [False, False, False, False] and np.isnan(px[:, 2]).all()   # odd frames: invisible
    assert vis[:, :2].all() and np.allclose(px[:, 1, 0], 50.0)
    # v11.1b: these objects only drift 1 mm / step (< corr_rest_eps 2 mm): they never move -> the next rest is the
    # last frame T - 1 = 300 (even: the last object visible there)
    assert np.allclose(pxd[:, 0, 1], 5.0 + 300 % 250) and visd.all()
    # through a logical -> stored map (+1): even frames -> the last object visible
    px2, vis2, _, _ = D.query_corr_labels(trip[:1], uids, lengths, 1, store.load, lambda u, f: np.asarray(f) + 1,
                                          ['bowl', 'plate', 'cheese'])
    assert px2[0, 0, 1] == 5.0 + 12 and vis2[0, 2]
    with pytest.raises(ValueError, match="object order of query demo 'task::demo_3'"):
        D.query_corr_labels(np.array([[10, 3, 0]]), uids, lengths, 0, store.load, None, ['bowl', 'plate', 'cheese'])
    with pytest.raises(FileNotFoundError, match="'task::demo_4'"):
        D.query_corr_labels(np.array([[10, 4, 0]]), uids, lengths, 0, store.load, None, ['bowl', 'plate', 'cheese'])
    with pytest.raises(IndexError, match='T = 301'):                    # labels shorter than the replay segment
        D.query_corr_labels(np.array([[400, 0, 0]]), uids, np.array([500]), 0, store.load, None,
                            ['bowl', 'plate', 'cheese'])
    # padding to the batch maximum when the reference order is shorter (never happens after the order check)
    e0, v0, ed, vd = D.query_corr_labels(np.zeros((0, 3), np.int64), uids, lengths, 0, store.load, None, ['a', 'b'])
    assert e0.shape == (0, 2, 2) and v0.shape == (0, 2) and ed.shape == (0, 2, 2) and vd.shape == (0, 2)


def test_stored_index_twin_and_query_rows():
    rec = SimpleNamespace(obs_source_index=np.array([0, 2, 4, 6]))
    rb = SimpleNamespace(get_causal_indices=lambda uid: rec if uid == 'a' else (_ for _ in ()).throw(ValueError()))
    assert D.stored_index(rb, 'a', [0, 1, 3, 9]).tolist() == [0, 2, 6, 6]       # clipped like MaskReader.stored_index
    assert D.stored_index(rb, 'b', [5, 1]).tolist() == [5, 1]                    # no causal record -> identity
    assert D.stored_index(SimpleNamespace(), 'a', [3]).tolist() == [3]
    ds = SimpleNamespace(_query_indices={4: (10, 2, 1, 99), 9: (30, 0, 0, 7)})
    assert D.query_rows(ds, np.array([9, 4])).tolist() == [[30, 0, 0], [10, 2, 1]]
    assert D.query_rows(ds, []).shape == (0, 3)


def test_data_config_rules():
    d = D.ksp11_data_config(None)
    assert d == dict(kf_grip_delta=0.01, kf_random=2, kf_wrist='grasp_release', world_key='agentview_rgb',
                     wrist_key='eye_in_hand_rgb', n_kf_max=KF.N_KF_MAX, slow='on', labels_root=None,
                     kf_event_rule='v11_1', kf_grip_open_frac=0.5, kf_grip_min_dwell=10, corr_rest_window=20,
                     corr_rest_eps=0.002)                                # v11.1b
    for bad in (dict(kf_event_rule='v12'), dict(kf_grip_open_frac=1.2), dict(kf_grip_min_dwell=-1),
                dict(kf_grip_min_dwell=2.5), dict(corr_rest_window=0), dict(corr_rest_window=True),
                dict(corr_rest_eps=0.0)):
        with pytest.raises(ValueError):
            D.ksp11_data_config(bad)
    assert D.ksp11_data_config(dict(kf_grip_min_dwell=4.0, corr_rest_window=8.0))['kf_grip_min_dwell'] == 4
    assert D.ksp11_data_config(dict(labels_root='/data/labels'))['labels_root'] == '/data/labels'
    for bad in ('', 3):
        with pytest.raises(ValueError, match='labels_root'):
            D.ksp11_data_config(dict(labels_root=bad))
    # cfg.ksp9_data.ksp11_labels_root (the launcher's --labels-root) -> the 'ksp11' entry's labels_root
    cfg9 = dict(ksp11=dict(kf_random=0), ksp11_labels_root='/data/labels')
    assert D.ksp11_user_config(cfg9) == dict(kf_random=0, labels_root='/data/labels')
    assert D.ksp11_user_config(dict(ksp11=None)) == {} and D.ksp11_user_config({}) == {}
    with pytest.raises(ValueError, match='given twice'):
        D.ksp11_user_config(dict(ksp11=dict(labels_root='/a'), ksp11_labels_root='/b'))
    # exactly the entry ksp11.workspace.data_config writes (values from the resolved encoder config)
    a = D.ksp11_data_config(dict(kf_grip_delta=0.02, kf_random=0, kf_wrist='none', world_key='agentview_rgb',
                                 wrist_key='eye_in_hand_rgb', n_kf_max=8, slow='off'))
    assert a['kf_grip_delta'] == 0.02 and a['slow'] == 'off' and a['kf_wrist'] == 'none'
    with pytest.warns(UserWarning, match='unknown'):
        assert D.ksp11_data_config(dict(future_key=1)) == d
    for bad in (dict(slow='maybe'), dict(kf_wrist='both'), dict(kf_grip_delta=0.0), dict(n_kf_max=0),
                dict(wrist_key='agentview_rgb')):
        with pytest.raises(ValueError):
            D.ksp11_data_config(bad)


def test_launcher_labels_root_plumbing(tmp_path):
    """tools/ksp11/train_ksp11.py --labels-root -> cfg.ksp9_data.ksp11_labels_root (the key ksp11_user_config reads)."""
    import importlib.util
    repo = Path(__file__).resolve().parents[3]
    spec = importlib.util.spec_from_file_location('ksp11_launcher_labels_test', repo / 'tools' / 'ksp11' / 'train_ksp11.py')
    L = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(L)
    assert L.LABELS_ROOT_KEY9 == D.LABELS_ROOT_KEY9
    root = tmp_path / 'lab'
    for k in (0, 1):
        write_labels(root, f'task::demo_{k}')
    run = dict(name='ksp11_chain', encoder={}, data=dict(masks=True))
    assert L.labels_plumbing(None, run, ['task::demo_0']) == {}                   # no labels: nothing
    got = L.labels_plumbing(root, run, ['task::demo_0', 'task::demo_1'])
    assert got == dict(path=str(root.resolve()), source='--labels-root', n_episodes=2)
    with pytest.raises(FileNotFoundError, match="1 of 3 training episodes.*task::demo_7"):
        L.labels_plumbing(root, run, ['task::demo_0', 'task::demo_1', 'task::demo_7'])
    with pytest.raises(FileNotFoundError, match='not a directory'):
        L.labels_plumbing(tmp_path / 'none', run, [])
    with pytest.raises(ValueError, match='learned_aux'):                          # the aux loss needs its targets
        L.labels_plumbing(None, dict(name='aux', encoder=dict(corr='learned_aux'), data={}), [])
    in_yaml = dict(run, data=dict(masks=True, ksp11_labels_root=str(root)))
    assert L.labels_plumbing(None, in_yaml, ['task::demo_0'])['source'] == 'data.ksp11_labels_root'
    assert L.labels_plumbing(root, in_yaml, ['task::demo_0'])['path'] == str(root.resolve())
    with pytest.raises(ValueError, match='differ'):
        L.labels_plumbing(tmp_path, in_yaml, [])
    args = L.build_parser().parse_args(['--out', str(tmp_path / 'run'), '--labels-root', str(root)])
    assert args.labels_root == root and L.build_parser().parse_args(['--out', 'x']).labels_root is None
    src = (repo / 'tools' / 'ksp11' / 'train_ksp11.py').read_text()               # prepare's wiring
    assert "data9[LABELS_ROOT_KEY9] = labels['path']" in src and 'cfg.ksp9_data = data9' in src
    assert "labels_plumbing(getattr(args, 'labels_root', None), run, selected['train_episode_uids'])" in src


# ------------------------------------------------------------------------------------------------ eval plumbing
def test_choose_state_key_and_target():
    assert E.choose_state_key('auto', ['ema_model']) == ('ema_model', 'auto: ema_model present')
    assert E.choose_state_key('auto', ['model', 'ema_model'])[0] == 'ema_model'
    assert E.choose_state_key('auto', ['model', 'optimizer'])[0] == 'model'
    assert E.choose_state_key('model', ['model', 'ema_model']) == ('model', 'requested')
    with pytest.raises(ValueError):
        E.choose_state_key('model', ['ema_model'])
    with pytest.raises(ValueError):
        E.choose_state_key('auto', ['optimizer'])
    E.check_target('ksp11.policy.KSP11Policy')
    with pytest.raises(ValueError, match='ksp11'):
        E.check_target('ksp10.policy.KSP10Policy')


def test_make_engine_wraps_the_ksp10_engine(monkeypatch):
    from ksp10 import eval as k10e
    rows = [dict(ksp11_gates=np.zeros(2)), dict(ksp11_gates=np.ones(2))]

    class Engine:
        def __init__(self):
            self.recorder = SimpleNamespace(calls=rows)

        def run_batch(self, init_indices, prompt_batch, trial_cfgs, **kw):
            return [dict(ksp10='k10', i=i) for i in init_indices]
    made = {}

    def fake_make(runner, policy, **kw):
        made.update(kw)
        return Engine()
    seen = []
    monkeypatch.setattr(k10e, 'make_engine', fake_make)
    monkeypatch.setattr(E, 'summarize_trace11', lambda t, r, b: seen.append((list(t), r is rows, b)) or dict(b=b))
    runner = SimpleNamespace(exec_action_horizon=12)
    eng = E.make_engine(runner, 'policy', log_attention=True, mask_size=256)
    assert made == dict(log_attention=True, mask_size=256)
    res = eng.run_batch([3, 4], None, [None, None], n_chunks=[5, 5])
    assert [r['ksp11'] for r in res] == [dict(b=0), dict(b=1)] and res[0]['ksp10'] == 'k10'
    assert seen == [([0, 12], True, 0), ([0, 12], True, 1)]
    rows.clear()                                                      # no recorded call: no ksp11 entry (as ksp10)
    assert 'ksp11' not in eng.run_batch([0], None, [None])[0]


def test_trace_reexport_is_guarded():
    try:
        from ksp11 import trace as T
    except ImportError:
        with pytest.raises(ImportError, match='ksp11.trace'):
            E.trace_summary11({})
        with pytest.raises(ImportError, match='ksp11.trace'):
            E.summarize_trace11([], [], 0)
        return
    assert E.summarize_trace11 is T.summarize_trace11 and E.trace_summary11 is T.trace_summary11


# ------------------------------------------------------------------------------------------------ server only
def test_world_like_prompt_matches_torch_and_the_ksp9_reader_flip():
    """Server: the numpy resize = torch F.interpolate (bilinear, align_corners False) on 256 -> 224 renders, and the
    fake reader's flip = ksp9.data.mask_to_image_orientation (the real WorldImageReader's)."""
    torch = pytest.importorskip('torch')
    import torch.nn.functional as F
    x = np.random.default_rng(0).integers(0, 256, (3, 3, 256, 256)).astype(np.uint8)
    ours = E.world_like_prompt(x, (3, 224, 224))
    ref = F.interpolate(torch.as_tensor(x).float() / 255.0, size=(224, 224), mode='bilinear',
                        align_corners=False).numpy()
    assert np.abs(ours - ref).max() < 1e-4          # EXEC-FIX: torch computes the source index in float32 (ulp ~1.5e-5 at 255)
    pytest.importorskip('behavior_prompting')
    from ksp9.data import mask_to_image_orientation
    raw = stored_renders(T=4)
    assert np.array_equal(FakeWorldReader(raw).read('task::demo_1', [1, 3]),
                          mask_to_image_orientation(raw[[1, 3]].transpose(0, 3, 1, 2)))


def test_ksp11_dataset_adds_the_block_after_the_parent():
    torch = pytest.importorskip('torch')
    pytest.importorskip('behavior_prompting')
    from ksp9.data import KSP9CrossEpisodeBatchedByTaskDataset as K9
    assert issubclass(D.KSP11Dataset, K9) and D.KSP11Dataset.data_config is None
    ds = object.__new__(D.KSP11Dataset)
    fake = fake_ds()
    ds.cfg11, ds.prompt_dataset = fake.cfg11, fake.prompt_dataset
    ds._prompt_indices, ds._task_to_episode, ds._episode_uids = (fake._prompt_indices, fake._task_to_episode,
                                                                 fake._episode_uids)
    ds.ksp11_world_reader, ds.ksp11_stored_index, ds._ksp11_store, ds._ksp11_item = None, None, None, None
    ds._ksp11_root = None
    calls = []

    def parent(self, prompt_index, rng):
        calls.append(prompt_index)
        p = train_prompt(15, np.arange(15))
        p['obs'] = {k: torch.as_tensor(v) for k, v in p['obs'].items()}
        p['metadata'] = {D.SRC_META: torch.arange(15)}
        return p, np.arange(15) * 20, dict(kind='none')
    orig = K9._prompt
    K9._prompt = parent
    try:
        prompt, frames, rec = ds._prompt(0, np.random.default_rng(0))
        ds.cfg11 = dict(ds.cfg11, slow='off')
        off, _, _ = ds._prompt(0, None)
    finally:
        K9._prompt = orig
    blk = prompt['metadata'][E.KF_META]
    assert calls == [0, 0] and rec == dict(kind='none') and all(torch.is_tensor(v) for v in blk.values())
    assert blk['agentview'].shape == (8, 3, H, W) and blk['valid'].sum() == 3 and E.KF_META not in off['metadata']
    assert blk['has_world'].dtype == torch.bool and not bool(blk['has_world'].any())     # no world reader
    assert not set(E.LABEL_FIELDS) & set(blk) and ds._ksp11_item == dict(uid='task::demo_1', names=None)


def test_ksp11_dataset_world_frames_labels_and_query_corr(tmp_path):
    """Server: _prompt with a world reader + labels, __getitem__ adds ksp11_corr_* (+ v11.2 ksp11_ee_*) of the query rows
    (fake parent)."""
    torch = pytest.importorskip('torch')
    pytest.importorskip('behavior_prompting')
    from ksp9.data import KSP9CrossEpisodeBatchedByTaskDataset as K9
    t_ee = np.arange(301, dtype=np.float32)
    for k in (0, 1):                                    # v11.2: the end effector's pixel u = 20 + t % 200, v = 30 + t % 100
        write_labels(tmp_path, f'task::demo_{k}', ee_px=np.stack([20.0 + t_ee % 200, 30.0 + t_ee % 100], -1),
                     ee_vis=(t_ee % 7 != 0))
    ds = object.__new__(D.KSP11Dataset)
    fake = fake_ds(labels_root=str(tmp_path))
    ds.cfg11, ds.prompt_dataset, ds.cfg9 = fake.cfg11, fake.prompt_dataset, dict(query_frame_offset=1)
    ds._prompt_indices, ds._task_to_episode, ds._episode_uids = (fake._prompt_indices, fake._task_to_episode,
                                                                 fake._episode_uids)
    reader = FakeWorldReader(stored_renders(size=H))
    ds.ksp11_world_reader, ds.ksp11_stored_index = reader, reader.stored_index
    ds._ksp11_root, ds._ksp11_store, ds._ksp11_item, ds.ksp11_obj_names = str(tmp_path), None, None, {}
    ds._query_indices = {7: (20, 0, 0), 8: (119, 0, 0)}
    ds.dataset = SimpleNamespace(replay_buffer=SimpleNamespace(task_lengths=np.array([120, 300])))

    def parent_prompt(self, prompt_index, rng):
        p = train_prompt(15, np.arange(15))
        p['obs'] = {k: torch.as_tensor(v) for k, v in p['obs'].items()}
        p['metadata'] = {D.SRC_META: torch.arange(15)}
        return p, np.arange(15) * 20, dict(kind='none')

    def parent_item(self, idx):
        prompt, _, _ = self._prompt(0, None)
        return dict(obs=dict(prompt=prompt), metadata=dict(ksp_query_index=torch.tensor([7, 8]), task_name='task'))
    orig = K9._prompt, K9.__getitem__
    K9._prompt, K9.__getitem__ = parent_prompt, parent_item
    try:
        batch = ds[0]
    finally:
        K9._prompt, K9.__getitem__ = orig
    blk = batch['obs']['prompt']['metadata'][E.KF_META]
    assert blk['has_world'][:3].all() and reader.calls == [('task::demo_1', [60, 150, 230])]
    assert blk['obj_idx'][:3].tolist() == [0, 1, 2] and int(blk['n_obj'][0]) == 3
    assert torch.allclose(blk['ee_pos_chunks'][:, 2], torch.as_tensor(np.arange(15) * 20 + 1, dtype=torch.float32)
                          / 1000.0)
    px, vis = batch[D.CORR_PX], batch[D.CORR_VIS]
    assert px.shape == (2, 3, 2) and px.dtype == torch.float32 and vis.dtype == torch.bool
    # rows (t 20, ep 0) -> logical 21 -> stored 22; (t 119) -> min(120, 119) = 119 -> stored 120
    assert torch.allclose(px[:, 0, 1], torch.tensor([5.0 + 22, 5.0 + 120])) and vis[:, 2].tolist() == [True, True]
    # v11.1b next-rest rows: these objects never move (1 mm / step < corr_rest_eps) -> their rest = the last frame 300
    pxd, visd = batch[D.CORR_PX_DST], batch[D.CORR_VIS_DST]
    assert pxd.shape == px.shape and pxd.dtype == torch.float32 and visd.dtype == torch.bool and bool(visd.all())
    assert torch.allclose(pxd[:, 0, 1], torch.tensor([5.0 + 300 % 250] * 2))
    # v11.2: the end effector's pixel at the same stored frames 22 / 120
    epx, evis = batch[D.EE_PX], batch[D.EE_VIS]
    assert epx.shape == (2, 2) and epx.dtype == torch.float32 and evis.dtype == torch.bool and bool(evis.all())
    assert torch.allclose(epx, torch.tensor([[42.0, 52.0], [140.0, 50.0]]))
    assert ds.ksp11_obj_names == {'task': ['bowl', 'plate', 'cheese']}
    # the label store was created lazily and is not part of the pickled state (re-created per process)
    state = ds.__getstate__()
    assert ds._ksp11_store is not None and state['_ksp11_store'] is None and state['_ksp11_root'] == str(tmp_path)
