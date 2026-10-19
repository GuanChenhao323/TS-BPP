"""v11 key-frame candidates, augmentation map, dedup, footprints, explicit-slot rule, ksp11_kf block (numpy only)."""
import hashlib

import numpy as np
import pytest

from ksp11 import keyframes as KF


def chain_layout(n=20):
    """Two-step Chain-like prompt: plateau 0 (0-3), transit (4-7), plateau 1 (8-11), transit (12-15), plateau 2 (16-19)."""
    phase = np.zeros(n, np.int64)
    phase[4:8] = 1
    phase[12:16] = 1
    kk = np.zeros(n, np.int64)
    kk[8:16] = 1
    kk[16:] = 2
    rho = np.zeros(n)
    rho[4:8] = [0.2, 0.4, 0.6, 0.8]
    rho[12:16] = [0.1, 0.3, 0.6, 0.9]
    return phase, kk, rho


EVENTS = [(70, 'grasp'), (165, 'release'), (225, 'grasp'), (330, 'release')]     # chunks 3, 8, 11, 16


def test_gripper_event_steps_wrap_oracle_events():
    w = np.full(400, 0.08)
    w[50:60] = np.linspace(0.08, 0.01, 10)
    w[60:150] = 0.01
    w[150:160] = np.linspace(0.01, 0.08, 10)
    w[160:] = 0.08
    ev = KF.gripper_event_steps(w, 0.01)
    assert [k for _, k in ev] == ['grasp', 'release']
    assert 48 <= ev[0][0] <= 52 and 148 <= ev[1][0] <= 152
    q = np.stack([w / 2, -w / 2], 1)                   # finger qpos (T, 2) -> width q0 - q1
    assert np.allclose(KF.gripper_width(q), w)
    assert KF.gripper_event_steps(np.full(10, 0.08)) == []


def test_chain_example_ten_candidates_plus_two_random():
    phase, kk, rho = chain_layout()
    c = KF.candidates(20, 20, phase, kk, rho, EVENTS, None, np.random.default_rng(0), 2)
    cnt = KF.count_kinds(c)
    assert cnt == dict(grasp=2, release=2, transit_start=2, transit_end=2, first=1, last=1, random=2)
    assert len(c) == 12
    by = {(x['kind'], x['chunk']) for x in c}
    assert {('grasp', 3), ('release', 8), ('grasp', 11), ('release', 16)} <= by
    assert {('transit_start', 4), ('transit_end', 8), ('transit_start', 12), ('transit_end', 16)} <= by
    assert {('first', 0), ('last', 19)} <= by
    nat = [x for x in c if x['is_native']]
    assert sorted(x['step'] for x in nat) == [70, 165, 225, 330] and all(x['kind'] in KF.NATIVE_KINDS for x in nat)
    assert all(x['step'] is None for x in c if not x['is_native'])
    used = {x['chunk'] for x in c if x['kind'] != 'random'}
    rnd = [x['chunk'] for x in c if x['kind'] == 'random']
    assert len(set(rnd)) == 2 and not set(rnd) & used
    # coordinates: p = k + rho of the chunk; a transit end takes the next plateau's integer
    p = {(x['kind'], x['chunk']): x['p'] for x in c}
    assert p[('transit_start', 4)] == pytest.approx(0.2) and p[('transit_end', 8)] == 1.0
    assert p[('transit_start', 12)] == pytest.approx(1.1) and p[('transit_end', 16)] == 2.0
    assert p[('grasp', 3)] == 0.0 and p[('release', 8)] == 1.0 and p[('last', 19)] == 2.0
    assert [x['transit'] for x in c if x['kind'].startswith('transit')] == [0, 0, 1, 1]
    # time order (chunk, priority)
    order = [(x['chunk'], KF.PRIORITY[x['kind']]) for x in c]
    assert order == sorted(order)
    # deterministic given the rng; the eval seed is sha256(prompt uid)
    c2 = KF.candidates(20, 20, phase, kk, rho, EVENTS, None, np.random.default_rng(0), 2)
    assert [(x['kind'], x['chunk']) for x in c] == [(x['kind'], x['chunk']) for x in c2]


def test_augmentation_map_with_duplicated_and_missing_chunks():
    phase, kk, rho = np.zeros(8, np.int64), np.zeros(8, np.int64), np.zeros(8)
    phase[3:5] = 1
    kk[5:] = 1
    rho[3:5] = [0.3, 0.7]
    # pause: source chunk 1 shown three times; speed-up: source chunk 4 skipped
    src = np.array([0, 1, 1, 1, 2, 3, 5, 6])
    ev = [(25, 'grasp'), (85, 'release'), (110, 'grasp')]       # source chunks 1, 4 (absent), 5
    c = KF.candidates(8, 20, phase, kk, rho, ev, src, None, 0)
    nat = [(x['kind'], x['chunk'], x['step']) for x in c if x['is_native']]
    assert nat == [('grasp', 1, 25), ('grasp', 6, 110)]       # first prompt chunk of the source chunk; absent skipped
    assert all(x['kind'] != 'random' for x in c)
    with pytest.raises(ValueError):
        KF.candidates(8, 20, phase, kk, rho, ev, src[:5], None, 0)


def test_dedup_by_frame_identity_and_priority():
    phase = np.array([1, 1, 0, 0, 0, 1, 1], np.int64)        # transits at both ends (rule test; HSMM never does this)
    kk = np.array([0, 0, 1, 1, 1, 1, 1], np.int64)
    rho = np.array([0.4, 0.8, 0, 0, 0, 0.3, 0.6])
    ev = [(41, 'grasp'), (41, 'grasp'), (45, 'release')]      # duplicate native frame -> once
    c = KF.candidates(7, 20, phase, kk, rho, ev, None, np.random.default_rng(1), 5)
    kinds = [(x['kind'], x['chunk']) for x in c]
    assert ('transit_start', 0) in kinds and ('first', 0) not in kinds          # transit beats first on chunk 0
    assert ('transit_end', 6) in kinds and ('last', 6) not in kinds             # run at the end: end = e
    assert sum(1 for x in c if x['kind'] == 'grasp') == 1 and ('release', 2) in kinds
    # the native event frame and the 1 Hz frame of the same chunk are different frames: both kept
    assert ('transit_end', 2) in kinds and ('grasp', 2) in kinds
    rnd = [x['chunk'] for x in c if x['kind'] == 'random']
    assert sorted(rnd) == [1, 3, 4]                           # only the unused chunks, never more than exist
    assert len({KF._identity(x) for x in c}) == len(c)


def test_footprints_v11_0_mode_is_the_v11_0_rule():
    """mode 'v11_0' (corr: learned): transit candidates only, the change summed over [s - 1, e], floor 0.1 x max."""
    phase, kk, rho = chain_layout()
    c = KF.candidates(20, 20, phase, kk, rho, EVENTS, None, np.random.default_rng(0), 2)
    g = np.random.default_rng(3)
    Wp = g.normal(size=(20, 196, 16))
    Wp[4:9, 50:60] += np.arange(5)[:, None, None] * 3.0      # the first transit moves patches 50-59
    D = KF.patch_change_norms(Wp)
    assert D.shape == (19, 196)
    F = KF.footprints(D, c, phase, mode='v11_0')
    assert F.shape == (12, 196) and F.dtype == np.float32
    assert np.allclose(F.sum(1), 1.0, atol=1e-5)
    for j, x in enumerate(c):
        if x['kind'].startswith('transit'):
            assert F[j].min() >= 0.1 * F[j].max() - 1e-7
            if x['transit'] == 0:
                assert F[j, 50:60].mean() > 2 * np.delete(F[j], range(50, 60)).mean()
        else:
            assert np.allclose(F[j], 1.0 / 196)
    t0 = [j for j, x in enumerate(c) if x['transit'] == 0]
    assert np.allclose(F[t0[0]], F[t0[1]])                   # start and end share the transit's footprint
    assert np.allclose(KF.footprints(None, c, phase, mode='v11_0'), 1.0 / 196)
    Fp = KF.pool_footprints(F)
    assert Fp.shape == (12, 49) and np.allclose(Fp.sum(1), 1.0, atol=1e-5)
    assert np.allclose(Fp[[j for j, x in enumerate(c) if x['kind'] == 'first'][0]], 1.0 / 49)
    # floor_rel is a v11_0 parameter: the default v11_1 rule ignores it
    assert np.array_equal(KF.footprints(D, c, phase, 0.5), KF.footprints(D, c, phase))
    with pytest.raises(ValueError, match='mode'):
        KF.footprints(D, c, phase, mode='v10')


def _sparse_change(n=20, spec=()):
    """(n - 1, 196) change matrix that is exactly 0 except D[row, patch] = value for (row, patch, value) in spec."""
    D = np.zeros((n - 1, 196))
    for row, patch, value in spec:
        D[row, patch] = value
    return D


# run 0 = chunks 4..7: D_3 + D_4 (left) / D_6 + D_7 (arrived), D_5 mid-carry; run 1 = 12..15: D_11 + D_12 / D_14 + D_15
CHAIN_CHANGE = ((3, 10, 1.0), (3, 11, 1.0), (4, 12, 1.0), (5, 50, 5.0), (6, 30, 2.0), (7, 31, 2.0),
                (11, 70, 1.0), (12, 71, 3.0), (13, 80, 9.0), (14, 90, 1.0), (15, 91, 1.0))


def test_footprints_v11_1_early_late_split_and_event_assignment():
    """spec §2.9: F_early = D_{s-1} + D_s, F_late = D_{e-1} + D_e; transit_start / grasp -> F_early, transit_end /
    release -> F_late of the adjacent run; no floor; everything else uniform."""
    phase, kk, rho = chain_layout()
    c = KF.candidates(20, 20, phase, kk, rho, EVENTS, None, np.random.default_rng(0), 2)
    F = KF.footprints(_sparse_change(20, CHAIN_CHANGE), c, phase)
    assert F.shape == (12, 196) and F.dtype == np.float32 and np.allclose(F.sum(1), 1.0, atol=1e-6)
    at = {(x['kind'], x['chunk']): F[j] for j, x in enumerate(c)}
    early0, late0 = np.zeros(196), np.zeros(196)
    early0[[10, 11, 12]] = 1.0 / 3
    late0[[30, 31]] = 0.5
    early1, late1 = np.zeros(196), np.zeros(196)
    early1[[70, 71]] = [0.25, 0.75]
    late1[[90, 91]] = 0.5
    # the transit's own start / end
    assert np.allclose(at[('transit_start', 4)], early0) and np.allclose(at[('transit_end', 8)], late0)
    assert np.allclose(at[('transit_start', 12)], early1) and np.allclose(at[('transit_end', 16)], late1)
    # grasp (chunk 3) -> the first run starting at / after it = run 0; release (chunk 8) -> the last run ending at /
    # before it = run 0; grasp (chunk 11) -> run 1; release (chunk 16) -> run 1
    assert np.allclose(at[('grasp', 3)], early0) and np.allclose(at[('release', 8)], late0)
    assert np.allclose(at[('grasp', 11)], early1) and np.allclose(at[('release', 16)], late1)
    # early / late are different regions; the mid-carry change (D_5, D_13) is in neither; no floor: exact zeros
    assert not np.allclose(early0, late0)
    for j, x in enumerate(c):
        if x['kind'] in ('first', 'last', 'random'):
            assert np.allclose(F[j], 1.0 / 196)
        else:
            assert F[j, 50] == 0.0 and F[j, 80] == 0.0 and int((F[j] > 0).sum()) <= 3
    assert [KF.footprint_source(x, KF.transit_runs(phase)) for x in c if x['kind'] == 'grasp'] == \
        [(0, 'early'), (1, 'early')]
    assert [KF.footprint_source(x, KF.transit_runs(phase)) for x in c if x['kind'] == 'release'] == \
        [(0, 'late'), (1, 'late')]
    assert all(KF.footprint_source(x, KF.transit_runs(phase)) is None for x in c
               if x['kind'] in ('first', 'last', 'random'))


def test_footprints_v11_1_fallbacks_and_edges():
    n = 12
    phase = np.zeros(n, np.int64)
    phase[5:9] = 1                                            # one run 5..8
    kk = np.where(np.arange(n) > 8, 1, 0)
    rho = np.where(phase == 1, 0.5, 0.0)
    ev = [(45, 'release'), (205, 'grasp')]                    # release in chunk 2 (before the run ends), grasp in 10
    c = KF.candidates(n, 20, phase, kk, rho, ev, None, None, 0)
    D = _sparse_change(n, ((4, 3, 1.0), (5, 4, 1.0), (7, 7, 1.0), (8, 8, 1.0)))
    F = KF.footprints(D, c, phase)
    at = {(x['kind'], x['chunk']): F[j] for j, x in enumerate(c)}
    assert np.allclose(at[('grasp', 10)], at[('transit_start', 5)])      # no run starts at / after 10: the last run
    assert np.allclose(at[('release', 2)], at[('transit_end', 9)])       # no run ends at / before 2: the first run
    assert np.allclose(at[('transit_start', 5)][[3, 4]], 0.5) and np.allclose(at[('transit_end', 9)][[7, 8]], 0.5)
    # no change at all -> uniform; no transit run -> uniform; no world patches -> uniform
    assert np.allclose(KF.footprints(np.zeros((n - 1, 196)), c, phase), 1.0 / 196)
    flat = np.zeros(n, np.int64)
    c0 = KF.candidates(n, 20, flat, np.zeros(n, np.int64), np.zeros(n), ev, None, None, 0)
    assert np.allclose(KF.footprints(D, c0, flat), 1.0 / 196)
    assert np.allclose(KF.footprints(None, c, phase), 1.0 / 196)
    assert KF.footprints(np.zeros((0, 196)), c, phase).shape == (len(c), 196)
    # a run at the very start (s = 0: D_{-1} dropped) and at the very end (e = n - 1: D_{n-1} dropped)
    ends = np.zeros(n, np.int64)
    ends[:2] = 1
    ends[10:] = 1
    ce = KF.candidates(n, 20, ends, np.where(np.arange(n) >= 2, 1, 0), np.where(ends == 1, 0.5, 0.0), [], None, None, 0)
    De = _sparse_change(n, ((0, 1, 1.0), (1, 2, 1.0), (9, 20, 1.0), (10, 21, 1.0)))
    Fe = KF.footprints(De, ce, ends)
    by = {(x['kind'], x['transit']): Fe[j] for j, x in enumerate(ce)}
    assert np.allclose(by[('transit_start', 0)][1], 1.0)                 # F_early(0..1) = D_0 only
    assert np.allclose(by[('transit_end', 0)][[1, 2]], 0.5)              # F_late(0..1) = D_0 + D_1
    assert np.allclose(by[('transit_start', 1)][[20, 21]], 0.5)          # F_early(10..11) = D_9 + D_10
    assert np.allclose(by[('transit_end', 1)][21], 1.0)                  # F_late(10..11) = D_10 only (no D_11)


def test_footprint_hat_and_upsample():
    g = np.random.default_rng(7)
    F = g.random((3, 196))
    F[1] = 1.0 / 196
    F[2, :] = 0.0
    F[2, 17] = 1.0
    F /= F.sum(1, keepdims=True)
    Fh = KF.footprint_hat(F)
    assert np.allclose(Fh.max(1), 1.0) and np.allclose(Fh[1], 1.0) and Fh.dtype == np.float32
    assert Fh[2, 17] == 1.0 and Fh[2].sum() == 1.0
    U = KF.upsample_footprint(F, 14, 28)
    assert U.shape == (3, 784) and U.dtype == np.float32 and np.allclose(U.sum(1), 1.0, atol=1e-6)
    blocks = U.reshape(3, 14, 2, 14, 2)                      # (r, dr, c, dc): every 2 x 2 block is constant
    assert np.allclose(blocks, blocks[:, :, :1, :, :1])
    assert np.allclose(blocks[:, :, 0, :, 0].reshape(3, 196), F / 4.0, atol=1e-7)
    assert np.allclose(KF.footprint_hat(U).reshape(3, 14, 2, 14, 2)[:, :, 0, :, 0].reshape(3, 196), Fh, atol=1e-6)
    assert np.allclose(KF.upsample_footprint(F, 14, 14), F, atol=1e-7)
    with pytest.raises(ValueError):
        KF.upsample_footprint(F, 14, 21)
    with pytest.raises(ValueError):
        KF.upsample_footprint(F[:, :49], 14, 28)
    assert KF.footprint_hat(np.zeros((0, 196))).shape == (0, 196)


def test_sinusoidal_2d_and_centres():
    xy = KF.patch_centres(14)
    assert xy.shape == (196, 2) and np.allclose(xy[0], [0.5 / 14, 0.5 / 14]) and np.allclose(xy[1], [1.5 / 14, 0.5 / 14])
    pe = KF.sinusoidal_2d_np(14, 384)
    assert pe.shape == (196, 384) and np.isfinite(pe).all() and len({tuple(np.round(r, 6)) for r in pe}) == 196
    pe7 = KF.sinusoidal_2d_np(7, 384)
    # the pooled cell (r, c) sits at full-grid position (2r + 0.5, 2c + 0.5): between full patches 2c and 2c + 1
    q = 384 // 4
    omega = 1.0 / 10000.0 ** (np.arange(q) / q)
    assert np.allclose(pe7[0, :q], np.sin(0.5 * omega), atol=1e-6)
    assert np.allclose(pe7[8, 2 * q:3 * q], np.sin(2.5 * omega), atol=1e-6)      # cell (1, 1): x = 2.5
    with pytest.raises(ValueError):
        KF.sinusoidal_2d_np(14, 30)


def test_select_explicit_np():
    kinds = np.array([KF.type_index(k) for k in ('grasp', 'grasp', 'transit_start', 'random', 'random', 'first')])
    kappa = np.array([[0.2, 0.5, 0.9, 0.3, 0.1, 0.4], [0.6, 0.1, 0.2, 0.0, 0.0, 0.9]])
    g = np.array([1.0, 0.5, 1.0, 1.0, 1.0, 1.0])
    r = np.arange(2 * 6 * 3, dtype=np.float64).reshape(2, 6, 3)
    slots, valid, chosen = KF.select_explicit_np(kinds, kappa, g, r)
    assert slots.shape == (2, 5, 3) and valid.tolist() == [[True, False, True, False, True]] * 2
    assert chosen.tolist() == [[1, -1, 2, -1], [0, -1, 2, -1]]       # kappa * g: 0.25 > 0.2 ; 0.6 > 0.05
    assert np.allclose(slots[0, 0], r[0, 1]) and np.allclose(slots[0, 1], 0) and np.allclose(slots[0, 3], 0)
    assert np.allclose(slots[0, 4], (0.3 * r[0, 3] + 0.1 * r[0, 4]) / 0.4)
    assert np.allclose(slots[1, 4], 0.0)                              # no random mass: zero summary (eps guard)


def test_kind_table_and_seed_and_event_block():
    assert KF.KINDS == ('grasp', 'release', 'transit_start', 'transit_end', 'first', 'last', 'random', 'query')
    assert [KF.type_index(k) for k in KF.KINDS] == list(range(8))
    uid = 'chain::task_a::demo_3'
    want = np.random.default_rng(int.from_bytes(hashlib.sha256(uid.encode()).digest()[:8], 'little'))
    got = KF.rng_from_seed(KF.seed_from_uid(uid))
    assert np.array_equal(want.integers(0, 10 ** 9, 5), got.integers(0, 10 ** 9, 5))
    av = np.random.default_rng(0).random((3, 3, 8, 8)).astype(np.float32)
    wr = av[:, ::-1].copy()
    blk = KF.pack_events([(70, 'grasp'), (165, 'release'), (225, 'grasp')], av, wr, seed=KF.seed_from_uid(uid),
                         src_map=np.arange(5))
    assert blk['agentview'].shape == (KF.N_KF_MAX, 3, 8, 8) and blk['valid'].sum() == 3
    assert blk['src_chunk'][:3].tolist() == [3, 8, 11] and blk['kind'][3:].tolist() == [-1] * 5
    assert np.array_equal(blk['wrist'][1], wr[1]) and np.allclose(blk['agentview'][3:], 0)
    assert KF.unpack_events(blk) == [(70, 'grasp'), (165, 'release'), (225, 'grasp')]
    many = [(20 * i, 'grasp' if i % 2 == 0 else 'release') for i in range(11)]
    big = KF.pack_events(many, np.zeros((11, 3, 4, 4)), np.zeros((11, 3, 4, 4)), seed=np.zeros(8, np.uint8),
                         n_detected=11)
    assert big['valid'].all() and int(big['n_events'][0]) == 11      # truncated to N_KF_MAX, detected count kept
    empty = KF.pack_events([], np.zeros((0, 3, 4, 4)), np.zeros((0, 3, 4, 4)), seed=np.zeros(8, np.uint8))
    assert not empty['valid'].any() and KF.unpack_events(empty) == []


def test_event_block_v11_1_world_and_label_fields():
    """v11.1 block fields (agent D): agentview_world / has_world, obj_idx, obj_pos_chunks / ee_pos_chunks, n_obj."""
    ev = [(70, 'grasp'), (165, 'release'), (225, 'grasp')]
    av = np.random.default_rng(0).random((3, 3, 8, 8)).astype(np.float32)
    wv = np.random.default_rng(1).random((3, 3, 8, 8)).astype(np.float32)
    seed = np.zeros(8, np.uint8)
    old = KF.pack_events(ev, av, av, seed=seed, src_map=np.arange(5))
    assert not {'agentview_world', 'has_world', 'obj_idx', 'obj_pos_chunks', 'ee_pos_chunks', 'n_obj'} & set(old)
    pos = np.random.default_rng(2).random((5, 4, 3)).astype(np.float32)
    pos[2] = np.nan                                                    # a chunk of another demo
    blk = KF.pack_events(ev, av, av, seed=seed, src_map=np.arange(5), world=wv, has_world=[True, False, True],
                         obj_idx=[2, 2, 0], obj_pos_chunks=pos, ee_pos_chunks=pos[:, 0], n_obj=4)
    assert blk['agentview_world'].shape == (KF.N_KF_MAX, 3, 8, 8) and blk['agentview_world'].dtype == np.float32
    assert blk['has_world'].tolist() == [True, False, True] + [False] * 5
    assert np.array_equal(blk['agentview_world'][0], wv[0]) and np.array_equal(blk['agentview_world'][2], wv[2])
    assert not blk['agentview_world'][1].any() and not blk['agentview_world'][3:].any()     # zeros where absent
    assert blk['obj_idx'].tolist() == [2, 2, 0] + [-1] * 5 and blk['obj_idx'].dtype == np.int64
    assert blk['obj_pos_chunks'].shape == (5, 4, 3) and np.isnan(blk['obj_pos_chunks'][2]).all()
    assert blk['ee_pos_chunks'].shape == (5, 3) and int(blk['n_obj'][0]) == 4 and blk['n_obj'].shape == (1,)
    assert KF.unpack_events(blk) == ev                                 # the policy's view is unchanged
    det = KF.unpack_events(blk, detail=True)
    assert [(d['step'], d['kind'], d['row'], d['has_world'], d['obj_idx']) for d in det] == [
        (70, 'grasp', 0, True, 2), (165, 'release', 1, False, 2), (225, 'grasp', 2, True, 0)]
    assert [d['has_world'] for d in KF.unpack_events(old, detail=True)] == [None] * 3
    # world frames without flags = every given row; flags without frames must all be False
    allw = KF.pack_events(ev, av, av, seed=seed, world=wv)
    assert allw['has_world'][:3].all() and np.array_equal(allw['agentview_world'][:3], wv)
    none = KF.pack_events(ev, av, av, seed=seed, has_world=np.zeros(3, bool))
    assert not none['has_world'].any() and not none['agentview_world'].any()
    e0 = KF.pack_events([], np.zeros((1, 3, 4, 4)), np.zeros((1, 3, 4, 4)), seed=seed, has_world=np.zeros(0, bool))
    assert e0['agentview_world'].shape == (KF.N_KF_MAX, 3, 4, 4) and not e0['has_world'].any()
    with pytest.raises(ValueError, match='world frames'):
        KF.pack_events(ev, av, av, seed=seed, has_world=[True, True, True])
    with pytest.raises(ValueError, match='agentview frame shape'):          # BPP's fixed crop needs the same size
        KF.pack_events(ev, av, av, seed=seed, world=np.zeros((3, 3, 16, 16), np.float32))
    with pytest.raises(ValueError, match='obj_pos_chunks'):
        KF.pack_events(ev, av, av, seed=seed, src_map=np.arange(6), obj_pos_chunks=pos)
    with pytest.raises(ValueError, match='n_obj'):
        KF.pack_events(ev, av, av, seed=seed, src_map=np.arange(5), obj_pos_chunks=pos, n_obj=3)
    with pytest.raises(ValueError, match='obj_idx'):
        KF.pack_events(ev, av, av, seed=seed, obj_idx=[1])
    # events beyond n_max: the per-event fields are truncated with the events
    many = [(20 * i, 'grasp' if i % 2 == 0 else 'release') for i in range(11)]
    big = KF.pack_events(many, np.zeros((11, 3, 4, 4)), np.zeros((11, 3, 4, 4)), seed=seed,
                         world=np.ones((11, 3, 4, 4)), obj_idx=np.arange(11))
    assert big['has_world'].all() and big['obj_idx'].tolist() == list(range(8))


def test_over_segmented_stage0_many_transit_runs_are_tolerated():
    """Stage 0 splits a prompt with a mid-carry pause into extra plateaus (executor, 2026-10-18): more transit runs than
    true events. Every run gives a start / end pair, frames stay unique, the count is reported, the budget decides."""
    n = 30
    phase = np.zeros(n, np.int64)
    runs = [(2, 3), (6, 7), (9, 10), (13, 15), (18, 18), (21, 24), (27, 28)]
    for s, e in runs:
        phase[s:e + 1] = 1
    kk = np.zeros(n, np.int64)
    k = 0
    for i in range(1, n):
        if phase[i - 1] == 1 and phase[i] == 0:
            k += 1
        kk[i] = k
    rho = np.where(phase == 1, 0.5, 0.0)
    ev = [(45, 'grasp'), (205, 'release'), (310, 'grasp'), (530, 'release')]
    c = KF.candidates(n, 20, phase, kk, rho, ev, None, np.random.default_rng(4), 2)
    assert len(KF.transit_runs(phase)) == len(runs) == 7
    cnt = KF.count_kinds(c)
    assert cnt['transit_start'] == cnt['transit_end'] == 7 and cnt['random'] == 2
    assert len({KF._identity(x) for x in c}) == len(c)                          # unique frames
    assert [x['transit'] for x in c if x['kind'] == 'transit_start'] == list(range(7))
    ends = {x['chunk'] for x in c if x['kind'] == 'transit_end'}
    assert ends == {e + 1 for _, e in runs}
    n_frames = len(c) + sum(1 for x in c if x['kind'] in KF.NATIVE_KINDS)        # + wrist frames
    assert KF.budget(n_frames, 2048)                                             # 26 frames -> pooled to 7 x 7
    D = np.abs(np.random.default_rng(5).normal(size=(n - 1, 196)))
    F = KF.footprints(D, c, phase)
    assert np.allclose(F.sum(1), 1.0, atol=1e-5)
