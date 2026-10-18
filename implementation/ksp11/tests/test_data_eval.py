"""ksp11_kf block on the data side (ksp11.data) and the evaluation side (ksp11.eval.attach_keyframes): gripper width ->
events -> pack_events -> unpack_events, the augmentation map under duplicated / skipped / foreign chunks, the native
frames through the prompt's own reader and decode, seeds, the engine wrapper and the checkpoint key rule.
Numpy only (fake samplers / accessors); the KSP11Dataset class itself is checked when torch + BPP are installed."""
import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

from ksp.data import timewarp as tw
from ksp.eval import prompt_transforms as pt
from ksp9 import augment as A9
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
    assert set(blk) == {'steps', 'src_chunk', 'kind', 'valid', 'agentview', 'wrist', 'seed', 'n_events', 'src_map'}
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


def test_wrist_none_reads_only_agentview():
    seen = []

    def read(steps, keys):
        seen.append(tuple(keys))
        return {k: np.stack([coded(int(s), 0) for s in steps]) for k in keys}
    blk = E.keyframe_block(qpos_of(width_profile()), read, delta=0.01, seed=np.zeros(8, np.uint8), read_wrist=False,
                           frame_shape=(3, H, W))
    assert seen == [('agentview_rgb',)] and blk['valid'].sum() == 3 and not blk['wrist'].any()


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
        keys = ([] if self.ignore_rgb_is_applied else self.rgb_keys) + ['ee_pos'] + \
            (['gripper_states'] if 'gripper_states' in self.prepared_replay_buffer else [])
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


def test_data_config_rules():
    d = D.ksp11_data_config(None)
    assert d == dict(kf_grip_delta=0.01, kf_random=2, kf_wrist='grasp_release', world_key='agentview_rgb',
                     wrist_key='eye_in_hand_rgb', n_kf_max=KF.N_KF_MAX, slow='on')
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
