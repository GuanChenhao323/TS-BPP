"""v11 key-frame candidates, augmentation map, dedup, footprints, explicit-slot rule, ksp11_kf block (numpy only)."""
import hashlib

import numpy as np
import pytest

from ksp.eval import oracle_events as OE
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


# ------------------------------------------------------------------------------------------------ v11.1b events
def width_trace(T, segs, w0=0.08):
    """20 Hz opening width (T,) starting at w0 (the open plateau 0.08 m): each segment (a, n, v1) ramps linearly from
    the width at step a to v1 over steps a + 1 .. a + n and holds v1 until the next segment (a = the movement onset)."""
    w = np.full(T, float(w0))
    for a, n, v1 in segs:
        w[a + 1:a + n + 1] = np.linspace(w[a], v1, n + 1)[1:]
        w[a + n + 1:] = v1
    return w


def oracle_wrapper(w, delta):
    """The body of the pre-v11.1b keyframes.gripper_event_steps (oracle_events zig-zag hysteresis)."""
    evs = OE.gripper_events_from_width(np.asarray(w, np.float64).reshape(-1), close_delta=float(delta),
                                       open_delta=float(delta))
    return [(int(e['step']), KF.EVENT_KIND[e['kind']]) for e in evs]


NORMAL = width_trace(260, [(50, 10, 0.03), (150, 10, 0.08)])          # closes in 10 steps to 0.03, opens at 150
SLIP = width_trace(300, [(50, 10, 0.03), (100, 2, 0.046), (200, 10, 0.08)])      # 1.6 cm slip at 100, opens at 200
REGRIP = width_trace(260, [(50, 10, 0.03), (100, 3, 0.08), (107, 10, 0.03), (177, 10, 0.08)])   # open 5 steps
FAILED = width_trace(260, [(30, 3, 0.0), (37, 3, 0.08), (90, 10, 0.03), (170, 10, 0.08)])       # bounce, 4-step hold
REGRIP4 = [(50, 'grasp'), (100, 'release'), (107, 'grasp'), (177, 'release')]


def test_v111_events_normal_grasp_hold_release():
    """(a) a normal grasp - hold - release: v11_1 = v11_0 = [grasp onset, release onset]."""
    want = [(50, 'grasp'), (150, 'release')]
    assert KF.gripper_event_steps(NORMAL, 0.01, rule='v11_0') == want == KF.gripper_event_steps(NORMAL, 0.01)
    assert KF.gripper_event_steps(NORMAL, 0.01, rule='v11_1') == want == KF.gripper_events_v111(NORMAL)


def test_v111_events_slip_is_no_release_and_the_real_release_stays():
    """(b) closed at 0.03, the width rises to 0.046 and stays (slip), opens to 0.08 later: v11_0 releases at the slip
    and misses the real release; v11_1 = exactly grasp + the real release, its onset at the start of the real opening
    (the back-tracking reference is the plateau before it - with the grasp width it would be the slip again)."""
    assert KF.gripper_event_steps(SLIP, 0.01, rule='v11_0') == [(50, 'grasp'), (100, 'release')]
    assert KF.gripper_event_steps(SLIP, 0.01, rule='v11_1') == [(50, 'grasp'), (200, 'release')]
    raw = KF.gripper_events_v111_raw(SLIP)
    assert [(e['step'], e['kind'], e['detected_at']) for e in raw] == [(50, 'grasp', 52), (200, 'release', 203)]
    # never re-opened far enough (0.046 < 0.03 + 0.5 x 0.05): no release at all
    stuck = width_trace(300, [(50, 10, 0.03), (100, 2, 0.046)])
    assert KF.gripper_event_steps(stuck, 0.01, rule='v11_1') == [(50, 'grasp')]
    # open_frac 0 = the v11_0 threshold lo + delta: the slip is a release again; open_frac 1: back to the plateau
    assert KF.gripper_events_v111(SLIP, 0.01, open_frac=0.0)[1] == (100, 'release')
    assert KF.gripper_events_v111(SLIP, 0.01, open_frac=1.0) == [(50, 'grasp'), (200, 'release')]
    assert KF.gripper_events_v111(width_trace(300, [(50, 10, 0.03), (200, 10, 0.07)]), 0.01, open_frac=1.0) == \
        [(50, 'grasp')]


def test_v111_events_regrip_pair_is_dropped_and_min_dwell_0_keeps_it():
    """(c) close, open fully for 5 steps, close again, hold 60 steps, open: v11_1 = [first close onset, last release];
    v11_0 has 4 events. (e) min_dwell 0 keeps (c)'s 4 events."""
    assert KF.gripper_event_steps(REGRIP, 0.01, rule='v11_0') == REGRIP4
    assert KF.gripper_event_steps(REGRIP, 0.01, rule='v11_1') == [(50, 'grasp'), (177, 'release')]
    assert KF.gripper_events_v111(REGRIP, 0.01, 0.5, 0) == REGRIP4
    assert KF.gripper_event_steps(REGRIP, 0.01, rule='v11_1', min_dwell=0) == REGRIP4


def test_v111_events_failed_grasp_pair_is_dropped():
    """(d) close, hold 4 steps, open fully, 50 steps later close, hold, open: v11_1 = [second close, its release]."""
    assert KF.gripper_event_steps(FAILED, 0.01, rule='v11_0') == [(30, 'grasp'), (37, 'release'), (90, 'grasp'),
                                                                  (170, 'release')]
    assert KF.gripper_event_steps(FAILED, 0.01, rule='v11_1') == [(90, 'grasp'), (170, 'release')]
    # the filter compares ONSETS: a full 10-step close held 4 steps is 14 steps onset-to-onset -> kept at min_dwell 10
    # (the FAILED bounce closes in 3 steps: 7), dropped at 20                                      (FABLE-REVIEW)
    full = width_trace(200, [(30, 10, 0.0), (44, 10, 0.08), (100, 10, 0.03), (160, 10, 0.08)])
    assert KF.gripper_events_v111(full, 0.01, min_dwell=10)[:2] == [(30, 'grasp'), (44, 'release')]
    assert KF.gripper_events_v111(full, 0.01, min_dwell=20) == [(100, 'grasp'), (160, 'release')]


def test_pair_filter_rules():
    ev = [(0, 'grasp'), (20, 'release'), (25, 'grasp'), (32, 'release'), (36, 'grasp'), (80, 'release')]
    assert KF.pair_filter(ev, 10) == [(0, 'grasp'), (80, 'release')]           # (20, 25) then (32, 36): rescanned
    assert KF.pair_filter(ev, 0) == ev and KF.pair_filter(ev, 4) == ev          # 0 = off; 4: no gap < 4
    assert KF.pair_filter(ev, 5) == [(0, 'grasp'), (20, 'release'), (25, 'grasp'), (80, 'release')]
    assert KF.pair_filter([(5, 'grasp'), (8, 'release')], 10) == [] and KF.pair_filter([], 10) == []
    assert KF.pair_filter([(5, 'grasp'), (8, 'grasp')], 10) == [(5, 'grasp'), (8, 'grasp')]   # same kind: kept
    assert KF.pair_filter([(0, 'grasp'), (10, 'release')], 10) == [(0, 'grasp'), (10, 'release')]   # < strictly


def test_v110_rule_bit_identical_on_random_walks_and_v111_structure():
    """(f) rule 'v11_0' (and the default) = the old wrapper bit for bit on random walks; v11_1 there: alternating from a
    grasp, a subset of its raw detections, no adjacent pair closer than min_dwell; with open_frac 0 its raw detections
    are the zig-zag's (same steps / kinds, same close onsets; open onsets >= the oracle's)."""
    g = np.random.default_rng(0)
    for _ in range(30):
        w = np.clip(0.04 + np.cumsum(g.normal(0.0, 0.004, 400)), 0.0, 0.08)
        for delta in (0.005, 0.01, 0.02):
            old = oracle_wrapper(w, delta)
            assert KF.gripper_event_steps(w, delta) == old
            assert KF.gripper_event_steps(w, delta, rule='v11_0', open_frac=0.9, min_dwell=99) == old
            raw = [(e['step'], e['kind']) for e in KF.gripper_events_v111_raw(w, delta)]
            ev = KF.gripper_event_steps(w, delta, rule='v11_1', open_frac=0.5, min_dwell=10)
            assert [k for _, k in ev] == ['grasp', 'release'] * (len(ev) // 2) + ['grasp'] * (len(ev) % 2)
            assert set(ev) <= set(raw) and all(b[0] - a[0] >= 10 for a, b in zip(ev, ev[1:]))
            assert [s for s, _ in raw] == sorted(s for s, _ in raw)
            z = KF.gripper_events_v111_raw(w, delta, 0.0)
            o = OE.gripper_events_from_width(w, close_delta=delta, open_delta=delta)
            assert [(e['kind'], e['detected_at']) for e in z] == [(KF.EVENT_KIND[e['kind']], e['detected_at'])
                                                                  for e in o]
            for a, b in zip(z, o):
                assert a['step'] == b['step'] if a['kind'] == 'grasp' else a['step'] >= b['step']


def test_event_rule_stats_record_and_check():
    st = KF.event_rule_stats(REGRIP, 0.01, 0.5, 10)
    assert set(st) == {'v11_0', 'v11_1', 'raw'} and st['raw'] == REGRIP4 == st['v11_0']
    assert st['v11_1'] == [(50, 'grasp'), (177, 'release')]
    s2 = KF.event_rule_stats(SLIP)
    assert s2['raw'] == s2['v11_1'] == [(50, 'grasp'), (200, 'release')] and s2['v11_0'][1] == (100, 'release')
    import json
    json.dumps(st)
    r = KF.event_rule_record('v11_1', 0.01, 0.5, 10)
    assert r.dtype == np.float64 and r.tolist() == [0.0, 0.01, 0.5, 10.0] and KF.EVENT_RULES == ('v11_1', 'v11_0')
    KF.check_event_rule(r, 'v11_1', 0.01, 0.5, 10)
    with pytest.raises(ValueError, match='expects v11_0'):
        KF.check_event_rule(r, 'v11_0', 0.01)
    with pytest.raises(ValueError, match='min_dwell 20'):
        KF.check_event_rule(r, 'v11_1', 0.01, 0.5, 20)
    with pytest.raises(ValueError, match='delta'):
        KF.check_event_rule(r, 'v11_1', 0.02, 0.5, 10)
    KF.check_event_rule(r.astype(np.float32), 'v11_1', 0.01, 0.5, 10)  # a float32 copy of the record still matches
    with pytest.raises(ValueError, match='open_frac'):
        KF.check_event_rule(r, 'v11_1', 0.01, 0.55, 10)
    r0 = KF.event_rule_record('v11_0', 0.01)
    KF.check_event_rule(r0, 'v11_0', 0.01, 0.9, 99)                    # v11_0: open_frac / min_dwell do not apply
    with pytest.raises(ValueError, match='malformed'):
        KF.check_event_rule([5.0, 0.01, 0.5, 10.0], 'v11_1', 0.01)
    with pytest.raises(ValueError, match='rule'):
        KF.event_rule_record('v12', 0.01)
    with pytest.raises(ValueError, match='rule'):
        KF.gripper_event_steps(NORMAL, 0.01, rule='v12')
    for bad in (dict(delta=0.0), dict(delta=float('nan')), dict(open_frac=1.5), dict(open_frac=-0.1),
                dict(min_dwell=-1), dict(min_dwell=2.5), dict(min_dwell=True)):
        with pytest.raises(ValueError):
            KF.gripper_events_v111(NORMAL, **dict(dict(delta=0.01, open_frac=0.5, min_dwell=10), **bad))
    assert KF.gripper_events_v111(np.zeros(0)) == [] and KF.gripper_events_v111(np.full(5, 0.08)) == []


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
    # floor_rel is a v11_0 parameter: the v11.1 rules (v11_1, the default v11_1b) ignore it
    assert np.array_equal(KF.footprints(D, c, phase, 0.5), KF.footprints(D, c, phase))
    assert np.array_equal(KF.footprints(D, c, phase, 0.5, mode='v11_1'), KF.footprints(D, c, phase, mode='v11_1'))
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
    release -> F_late of the adjacent run; no floor; everything else uniform (mode 'v11_1' = footprint_source; the
    v11.1b default 'v11_1b' assigns the native kinds by their hold: test_footprints_v11_1b_*)."""
    phase, kk, rho = chain_layout()
    c = KF.candidates(20, 20, phase, kk, rho, EVENTS, None, np.random.default_rng(0), 2)
    F = KF.footprints(_sparse_change(20, CHAIN_CHANGE), c, phase, mode='v11_1')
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
    F = KF.footprints(D, c, phase, mode='v11_1')
    at = {(x['kind'], x['chunk']): F[j] for j, x in enumerate(c)}
    assert np.allclose(at[('grasp', 10)], at[('transit_start', 5)])      # no run starts at / after 10: the last run
    assert np.allclose(at[('release', 2)], at[('transit_end', 9)])       # no run ends at / before 2: the first run
    assert np.allclose(at[('transit_start', 5)][[3, 4]], 0.5) and np.allclose(at[('transit_end', 9)][[7, 8]], 0.5)
    # no change at all -> uniform; no world patches -> uniform (both v11.1 modes); no transit run -> uniform (v11_1)
    for mode in ('v11_1', 'v11_1b'):
        assert np.allclose(KF.footprints(np.zeros((n - 1, 196)), c, phase, mode=mode), 1.0 / 196)
        assert np.allclose(KF.footprints(None, c, phase, mode=mode), 1.0 / 196)
        assert KF.footprints(np.zeros((0, 196)), c, phase, mode=mode).shape == (len(c), 196)
    flat = np.zeros(n, np.int64)
    c0 = KF.candidates(n, 20, flat, np.zeros(n, np.int64), np.zeros(n), ev, None, None, 0)
    assert np.allclose(KF.footprints(D, c0, flat, mode='v11_1'), 1.0 / 196)
    # a run at the very start (s = 0: D_{-1} dropped) and at the very end (e = n - 1: D_{n-1} dropped)
    ends = np.zeros(n, np.int64)
    ends[:2] = 1
    ends[10:] = 1
    ce = KF.candidates(n, 20, ends, np.where(np.arange(n) >= 2, 1, 0), np.where(ends == 1, 0.5, 0.0), [], None, None, 0)
    De = _sparse_change(n, ((0, 1, 1.0), (1, 2, 1.0), (9, 20, 1.0), (10, 21, 1.0)))
    Fe = KF.footprints(De, ce, ends, mode='v11_1')
    assert np.array_equal(Fe, KF.footprints(De, ce, ends))              # no native candidate: v11_1b = v11_1
    by = {(x['kind'], x['transit']): Fe[j] for j, x in enumerate(ce)}
    assert np.allclose(by[('transit_start', 0)][1], 1.0)                 # F_early(0..1) = D_0 only
    assert np.allclose(by[('transit_end', 0)][[1, 2]], 0.5)              # F_late(0..1) = D_0 + D_1
    assert np.allclose(by[('transit_start', 1)][[20, 21]], 0.5)          # F_early(10..11) = D_9 + D_10
    assert np.allclose(by[('transit_end', 1)][21], 1.0)                  # F_late(10..11) = D_10 only (no D_11)


# ------------------------------------------------------------------------------------------------ v11.1b holds
def _footprints_v111_reference(Wp_change, cands, phase, n_patches=196):
    """keyframes.footprints(mode='v11_1') as of cvpr27-v11 dc61cd1, verbatim (the reference of the bit-for-bit test)."""
    P = int(n_patches) if Wp_change is None else int(np.asarray(Wp_change).shape[1])
    C = len(cands)
    F = np.full((C, P), 1.0 / P)
    if Wp_change is None or C == 0:
        return F.astype(np.float32)
    D = np.asarray(Wp_change, np.float64)
    n1 = len(D)
    runs = KF.transit_runs(phase)
    if n1 == 0 or not runs:
        return F.astype(np.float32)

    def change(a, b):
        rows = [i for i in (a, b) if 0 <= i < n1]
        return D[rows].sum(0) if rows else None
    parts = dict(early=[change(s - 1, s) for s, _ in runs], late=[change(e - 1, e) for _, e in runs])
    for j, c in enumerate(cands):
        src = KF.footprint_source(c, runs)
        if src is None:
            continue
        m = parts[src[1]][src[0]]
        if m is None:
            continue
        tot = float(m.sum())
        if not tot > 0:
            continue
        F[j] = m / tot
    return F.astype(np.float32)


def test_footprints_v11_1_mode_is_bit_for_bit_the_previous_rule():
    """mode 'v11_1' (footprint_source) = the pre-v11.1b code exactly, on the layouts of the existing tests and random
    changes (sparse, dense, all-zero rows, no runs, runs at the ends)."""
    g = np.random.default_rng(11)
    phase20, kk20, rho20 = chain_layout()
    layouts = [(20, phase20, kk20, rho20, EVENTS)]
    p12 = np.zeros(12, np.int64)
    p12[5:9] = 1
    layouts.append((12, p12, np.where(np.arange(12) > 8, 1, 0), np.where(p12 == 1, 0.5, 0.0),
                    [(45, 'release'), (205, 'grasp')]))
    ends = np.zeros(12, np.int64)
    ends[:2] = 1
    ends[10:] = 1
    layouts.append((12, ends, np.where(np.arange(12) >= 2, 1, 0), np.where(ends == 1, 0.5, 0.0),
                    [(10, 'grasp'), (230, 'release')]))
    layouts.append((12, np.zeros(12, np.int64), np.zeros(12, np.int64), np.zeros(12), [(45, 'grasp')]))
    for n, ph, kk, rho, ev in layouts:
        c = KF.candidates(n, 20, ph, kk, rho, ev, None, np.random.default_rng(0), 2)
        for D in (_sparse_change(n, CHAIN_CHANGE if n == 20 else ((3, 7, 1.0), (8, 9, 2.0))),
                  np.abs(g.normal(size=(n - 1, 196))), np.zeros((n - 1, 196)),
                  np.where(g.random((n - 1, 196)) < 0.05, g.random((n - 1, 196)), 0.0), None):
            assert np.array_equal(KF.footprints(D, c, ph, mode='v11_1'), _footprints_v111_reference(D, c, ph))


KNOB_N = 16
KNOB_EVENTS = [(45, 'grasp'), (65, 'release'), (185, 'grasp'), (265, 'release')]     # chunks 2, 3, 9, 13


def knob_layout():
    """D3' trial 4 ('turn on the stove' + a bowl, Fable's amendment): the knob is grasped at chunk 2 and released at
    chunk 3 (no carry); the bowl is grasped at 9 and released at 13; the HSMM runs are (3, 7) and (9, 13)."""
    phase = np.zeros(KNOB_N, np.int64)
    phase[3:8] = 1
    phase[9:14] = 1
    kk = np.zeros(KNOB_N, np.int64)
    kk[8:14] = 1
    kk[14:] = 2
    rho = np.where(phase == 1, 0.5, 0.0)
    cands = KF.candidates(KNOB_N, 20, phase, kk, rho, KNOB_EVENTS, None, None, 0)
    return phase, cands


def idx(cands, kind, chunk):
    return next(j for j, c in enumerate(cands) if c['kind'] == kind and c['chunk'] == chunk)


def test_hold_pairs_two_holds_unclosed_grasp_and_release_without_grasp():
    phase, c = knob_layout()
    assert KF.transit_runs(phase) == [(3, 7), (9, 13)]
    h = KF.hold_pairs(c, KNOB_N)
    assert h == [dict(grasp=idx(c, 'grasp', 2), release=idx(c, 'release', 3), c_g=2, c_r=3),
                 dict(grasp=idx(c, 'grasp', 9), release=idx(c, 'release', 13), c_g=9, c_r=13)]
    flat = np.zeros(KNOB_N, np.int64)

    def holds(ev):
        cc = KF.candidates(KNOB_N, 20, flat, flat, np.zeros(KNOB_N), ev, None, None, 0)
        return cc, KF.hold_pairs(cc, KNOB_N)
    # an unclosed grasp closes at n - 1
    cc, h = holds([(45, 'grasp'), (105, 'release'), (185, 'grasp')])
    assert [(x['c_g'], x['c_r'], x['release'] is None) for x in h] == [(2, 5, False), (9, 15, True)]
    # a release without an open hold: c_g = max(c_r - 3, 0), grasp None (also at the very start: clamped to 0)
    cc, h = holds([(85, 'release'), (185, 'grasp'), (265, 'release')])
    assert h[0] == dict(grasp=None, release=idx(cc, 'release', 4), c_g=1, c_r=4) and (h[1]['c_g'], h[1]['c_r']) == (9, 13)
    cc, h = holds([(25, 'release')])
    assert h == [dict(grasp=None, release=idx(cc, 'release', 1), c_g=0, c_r=1)]
    # two grasps in a row (the release between them not in the augmented prompt): the first closes before the next
    cc, h = holds([(45, 'grasp'), (185, 'grasp'), (265, 'release')])
    assert [(x['c_g'], x['c_r']) for x in h] == [(2, 8), (9, 13)] and h[0]['release'] is None
    # every native candidate in exactly one hold; no native candidate -> no hold
    for ev in (KNOB_EVENTS, [(45, 'grasp')], [(85, 'release'), (100, 'release')]):
        cc, h = holds(ev)
        members = [x[k] for x in h for k in ('grasp', 'release') if x[k] is not None]
        assert sorted(members) == sorted(j for j, x in enumerate(cc) if x['is_native'])
    assert KF.hold_pairs(holds([])[0], KNOB_N) == []


def test_footprints_v11_1b_knob_case_native_kinds_from_their_hold():
    """Fable's amendment: only rows 2 (knob turned), 9 (bowl leaves) and 12 (bowl arrives) change. v11_1b: the knob grasp
    AND release peak on row 2's patches, the bowl grasp on row 9's, the bowl release on row 12's; transit kinds as v11_1.
    v11_1 hands the knob release the bowl run's F_late (uniform here: no change at its rows)."""
    phase, c = knob_layout()
    D = _sparse_change(KNOB_N, ((2, 10, 1.0), (2, 11, 1.0), (9, 50, 1.0), (9, 51, 1.0), (12, 80, 1.0), (12, 81, 1.0)))
    F = KF.footprints(D, c, phase, mode='v11_1b')
    assert np.array_equal(F, KF.footprints(D, c, phase, mode='v11_1b', tau_hold=2.0))
    peak = {k: set(np.flatnonzero(np.isclose(F[idx(c, *k)], F[idx(c, *k)].max())).tolist())
            for k in (('grasp', 2), ('release', 3), ('grasp', 9), ('release', 13))}
    assert peak == {('grasp', 2): {10, 11}, ('release', 3): {10, 11}, ('grasp', 9): {50, 51}, ('release', 13): {80, 81}}
    # the weights: bowl grasp rows 8..13 exp(-max(i - 9, 0) / 2), bowl release rows 9..13 exp(-max(12 - i, 0) / 2)
    w12, w9 = np.exp(-3 / 2.0), np.exp(-3 / 2.0)
    g9 = F[idx(c, 'grasp', 9)]
    assert np.isclose(g9[80] / g9[50], w12) and np.isclose(g9.sum(), 1.0, atol=1e-6)
    r13 = F[idx(c, 'release', 13)]
    assert np.isclose(r13[50] / r13[80], w9) and r13[10] == 0.0 and F[idx(c, 'release', 3)][80] == 0.0
    # transit kinds = v11_1 exactly; first / last uniform
    F1 = KF.footprints(D, c, phase, mode='v11_1')
    for j, x in enumerate(c):
        if not x['is_native']:
            assert np.array_equal(F[j], F1[j]), x
    assert np.allclose(F1[idx(c, 'release', 3)], 1.0 / 196)            # v11_1: the bowl run's (empty) F_late
    # tau_hold: a longer memory shares more of the bowl's arrival with its grasp; a lift 3 chunks after a grasp still
    # dominates when nothing else changed earlier
    assert KF.footprints(D, c, phase, mode='v11_1b', tau_hold=10.0)[idx(c, 'grasp', 9)][80] > g9[80]
    lift = _sparse_change(KNOB_N, ((12, 99, 1.0),))
    assert KF.footprints(lift, c, phase, mode='v11_1b')[idx(c, 'grasp', 9)][99] == pytest.approx(1.0)
    # no change inside the hold -> uniform; no world patches -> uniform
    assert np.allclose(KF.footprints(_sparse_change(KNOB_N, ((6, 3, 1.0),)), c, phase, mode='v11_1b')[idx(c, 'grasp', 2)],
                       1.0 / 196)
    assert np.allclose(KF.footprints(None, c, phase), 1.0 / 196)
    with pytest.raises(ValueError, match='tau_hold'):
        KF.footprints(D, c, phase, tau_hold=0.0)
    with pytest.raises(ValueError, match='mode'):
        KF.footprints(D, c, phase, mode='v11_2')


def test_footprints_v11_1b_unpaired_and_unclosed_holds():
    n = 12
    flat = np.zeros(n, np.int64)
    c = KF.candidates(n, 20, flat, flat, np.zeros(n), [(105, 'release'), (165, 'grasp')], None, None, 0)
    D = _sparse_change(n, ((1, 5, 1.0), (3, 6, 1.0), (9, 7, 1.0), (10, 8, 1.0)))
    F = KF.footprints(D, c, flat, mode='v11_1b')
    assert np.array_equal(F, KF.footprints(D, c, flat))                  # flat phase: no run -> v11_1c = v11_1b
    r = F[idx(c, 'release', 5)]                                          # hold (2, 5): rows 2..5 -> D_3 only
    assert r[6] == pytest.approx(1.0) and r[5] == 0.0
    g = F[idx(c, 'grasp', 8)]                                            # unclosed: (8, 11) -> rows 7..10
    assert np.isclose(g[8] / g[7], np.exp(-1.0) / np.exp(-0.5)) and g[5] == 0.0 and g[6] == 0.0   # D_10 / D_9


def test_corr_key_chunk_destination_frames():
    """v11.1b corr_dst_frame (Fable's amendment): run_start -> a release takes its hold's grasp chunk (no paired grasp:
    max(c_r - 3, 0)), a transit_end its run's start; every other kind and mode 'event' -> None (own frame)."""
    phase, c = knob_layout()
    runs = KF.transit_runs(phase)
    assert KF.DST_KINDS == ('release', 'transit_end') and KF.ORIGIN_KINDS == ('grasp', 'transit_start')
    assert KF.corr_key_chunk(c[idx(c, 'release', 13)], c, runs) == 9
    assert KF.corr_key_chunk(c[idx(c, 'release', 3)], c, runs, 'run_start') == 2
    assert KF.corr_key_chunk(c[idx(c, 'transit_end', 14)], c, runs) == 9        # run (9, 13): end candidate chunk 14
    assert KF.corr_key_chunk(c[idx(c, 'transit_end', 8)], c, runs) == 3         # run (3, 7)
    assert KF.corr_key_chunk(idx(c, 'release', 13), c, runs) == 9               # an index works too
    for kind, ch in (('grasp', 2), ('grasp', 9), ('transit_start', 3), ('transit_start', 9), ('first', 0),
                     ('last', 15)):
        assert KF.corr_key_chunk(c[idx(c, kind, ch)], c, runs) is None
    assert all(KF.corr_key_chunk(x, c, runs, 'event') is None for x in c)
    # random controls -> None; the array form over corr_order (-1 = own frame)
    cr = KF.candidates(KNOB_N, 20, phase, *knob_layout_k_rho(), KNOB_EVENTS, None, np.random.default_rng(3), 2)
    sel = KF.corr_order(cr)
    got = KF.corr_key_chunks(cr, sel, phase)
    want = [KF.corr_key_chunk(cr[j], cr, runs) for j in sel]
    assert got.dtype == np.int64 and got.tolist() == [-1 if x is None else x for x in want]
    assert all(g == -1 for g, j in zip(got, sel) if cr[j]['kind'] == 'random')
    assert (KF.corr_key_chunks(cr, sel, phase, 'event') == -1).all()
    # a release without a paired grasp
    flat = np.zeros(KNOB_N, np.int64)
    cu = KF.candidates(KNOB_N, 20, flat, flat, np.zeros(KNOB_N), [(105, 'release')], None, None, 0)
    assert KF.corr_key_chunk(cu[idx(cu, 'release', 5)], cu, []) == 2
    with pytest.raises(ValueError, match='corr_dst_frame'):
        KF.corr_key_chunk(c[0], c, runs, 'next')
    with pytest.raises(ValueError, match='not in the candidate list'):
        KF.corr_key_chunk(dict(c[0], chunk=99), c, runs)


def knob_layout_k_rho():
    kk = np.zeros(KNOB_N, np.int64)
    kk[8:14] = 1
    kk[14:] = 2
    phase = knob_layout()[0]
    return kk, np.where(phase == 1, 0.5, 0.0)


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


def test_pack_events_ee_events_field():
    """v14 servo_z_at event (brief M11): ee_events (n_max, 3) float32 in EVERY block (all NaN when not given), the given
    rows aligned with the events and truncated with them, NaN padding; ee_pos_events (the labels' copy) only when given;
    too few rows / a wrong width are errors; every other field is unchanged by them."""
    ev = [(70, 'grasp'), (165, 'release'), (225, 'grasp')]
    av = np.random.default_rng(0).random((3, 3, 8, 8)).astype(np.float32)
    seed = np.zeros(8, np.uint8)
    old = KF.pack_events(ev, av, av, seed=seed, src_map=np.arange(5))
    assert old['ee_events'].shape == (KF.N_KF_MAX, 3) and old['ee_events'].dtype == np.float32
    assert np.isnan(old['ee_events']).all() and 'ee_pos_events' not in old
    pts = np.arange(9, dtype=np.float64).reshape(3, 3) / 10.0
    blk = KF.pack_events(ev, av, av, seed=seed, src_map=np.arange(5), ee_events=pts, ee_pos_events=pts + 1e-4)
    assert np.allclose(blk['ee_events'][:3], pts) and np.isnan(blk['ee_events'][3:]).all()
    assert blk['ee_pos_events'].shape == (KF.N_KF_MAX, 3) and np.isnan(blk['ee_pos_events'][3:]).all()
    assert set(blk) == set(old) | {'ee_pos_events'}
    assert all(np.array_equal(blk[k], old[k]) for k in old if k != 'ee_events')
    assert np.isnan(np.asarray([d['ee'] for d in KF.unpack_events(old, detail=True)])).all()
    assert np.allclose([d['ee'] for d in KF.unpack_events(blk, detail=True)], pts)
    assert KF.unpack_events({k: v for k, v in blk.items() if k != 'ee_events'}, detail=True)[0]['ee'] is None
    e0 = KF.pack_events([], np.zeros((1, 3, 4, 4)), np.zeros((1, 3, 4, 4)), seed=seed, ee_events=np.zeros((0, 3)))
    assert np.isnan(e0['ee_events']).all()
    for bad in (pts[:2], pts[:, :2]):
        with pytest.raises(ValueError, match='ee_events'):
            KF.pack_events(ev, av, av, seed=seed, ee_events=bad)
    with pytest.raises(ValueError, match='ee_pos_events'):
        KF.pack_events(ev, av, av, seed=seed, ee_pos_events=pts[:1])
    many = [(20 * i, 'grasp' if i % 2 == 0 else 'release') for i in range(11)]
    big = KF.pack_events(many, np.zeros((11, 3, 4, 4)), np.zeros((11, 3, 4, 4)), seed=seed,
                         ee_events=np.arange(33, dtype=np.float64).reshape(11, 3))
    assert np.array_equal(big['ee_events'], np.arange(24, dtype=np.float32).reshape(8, 3))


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


def test_v111_end_of_trace_release():
    """Fable on K11_P0c_events (14 / 6 220 demos end while the gripper is still opening after the commanded release,
    before open_frac of the way): a trace that ends closed with the width >= delta above the grasp width gets a release
    (onset back-tracked, detected_at = the last frame); one that ends within delta of the grasp width gets none; v11_0 is
    untouched by this rule (it detects the same opening by its own delta threshold)."""
    w = np.full(120, 0.08)
    w[30:40] = np.linspace(0.08, 0.003, 10)                     # close 30..39, hold at 0.003
    w[40:90] = 0.003
    w[90:96] = np.linspace(0.003, 0.040, 6)                     # the demo ends at 95 while opening (0.040 < 50 % of 0.077)
    w = w[:96]
    raw = KF.gripper_events_v111_raw(w, 0.01, 0.5)
    assert [e['kind'] for e in raw] == ['grasp', 'release'] and raw[1]['detected_at'] == 95 and raw[1]['end_of_trace']
    assert 89 <= raw[1]['step'] <= 91                            # the onset = the start of the opening
    assert KF.gripper_event_steps(w, 0.01, rule='v11_1') == [(raw[0]['step'], 'grasp'), (raw[1]['step'], 'release')]
    w2 = w.copy()
    w2[90:96] = 0.009                                            # a 6 mm bump at the end: no release
    assert [k for _, k in KF.gripper_event_steps(w2, 0.01, rule='v11_1')] == ['grasp']
    w4 = w.copy()
    w4[88:96] = 0.030                                            # a 2.7 cm slip that plateaued 8 steps ago: no release
    assert [k for _, k in KF.gripper_event_steps(w4, 0.01, rule='v11_1')] == ['grasp']
    w3 = w.copy()
    w3[90:96] = 0.08                                             # a full re-open at the end: the normal rule, once
    assert [k for _, k in KF.gripper_event_steps(w3, 0.01, rule='v11_1')] == ['grasp', 'release']


def test_footprints_v11_1c_run_inside_hold_sharp_rows_else_hold_rows():
    """Fable on D3'' addendum 3 (release at the destination 0.28 -> 0.06 under the smeared hold sum, transit_end's F_late
    0.39 -> 0.67): v11_1c = a grasp / release whose hold contains a run start / end (strictly before the release chunk /
    strictly after the grasp chunk) takes that run's sharp F_early / F_late; otherwise the hold rows (v11_1b). Knob layout:
    the knob hold [2, 3] contains no run (run (3, 7) starts AT its release chunk: excluded) -> hold rows; the bowl hold
    [9, 13] contains run (9, 13) -> F_early = D_8 + D_9, F_late = D_12 + D_13 (no bleed of the arrival into the grasp)."""
    phase, c = knob_layout()
    runs = KF.transit_runs(phase)
    holds = KF.hold_pairs(c, KNOB_N)
    assert KF.run_in_hold('grasp', holds[0], runs) is None and KF.run_in_hold('release', holds[0], runs) is None
    assert KF.run_in_hold('grasp', holds[1], runs) == 1 and KF.run_in_hold('release', holds[1], runs) == 1
    D = _sparse_change(KNOB_N, ((2, 10, 1.0), (2, 11, 1.0), (9, 50, 1.0), (9, 51, 1.0), (12, 80, 1.0), (12, 81, 1.0),
                                (11, 70, 1.0)))                       # + a mid-carry change at row 11 (the path)
    F = KF.footprints(D, c, phase)                                       # the default = v11_1c
    assert np.array_equal(F, KF.footprints(D, c, phase, mode='v11_1c'))
    Fb = KF.footprints(D, c, phase, mode='v11_1b')
    for k in (('grasp', 2), ('release', 3)):                             # knob: identical to v11_1b
        assert np.array_equal(F[idx(c, *k)], Fb[idx(c, *k)])
    g9, r13 = F[idx(c, 'grasp', 9)], F[idx(c, 'release', 13)]
    assert set(np.flatnonzero(g9).tolist()) == {50, 51} and np.isclose(g9.sum(), 1.0)       # F_early: rows 8, 9 only
    assert set(np.flatnonzero(r13).tolist()) == {80, 81} and np.isclose(r13.sum(), 1.0)     # F_late: rows 12, 13 only
    assert Fb[idx(c, 'release', 13)][70] > 0.0 and Fb[idx(c, 'grasp', 9)][70] > 0.0       # v11_1b smears the path in
    # transit kinds and first / last / random identical in every mode
    F1 = KF.footprints(D, c, phase, mode='v11_1')
    for j, x in enumerate(c):
        if not x['is_native']:
            assert np.array_equal(F[j], F1[j]) and np.array_equal(Fb[j], F1[j]), x
    # a run that ends after the release (the HSMM merged the carry with what follows): no run inside -> hold rows
    ph2 = np.asarray(phase).copy()
    ph2[13:16] = 1                                                       # run (9, 15) now ends past the release chunk 13
    assert KF.run_in_hold('release', KF.hold_pairs(c, KNOB_N)[1], KF.transit_runs(ph2)) is None
    F2 = KF.footprints(D, c, ph2)
    assert np.array_equal(F2[idx(c, 'release', 13)], KF.footprints(D, c, ph2, mode='v11_1b')[idx(c, 'release', 13)])
    # the key chunk follows the footprint's run: release(13) -> the run start 9 under v11_1c (= its c_g here), the knob
    # release(3) -> its hold's c_g = 2 in both rules
    assert KF.corr_key_chunk(idx(c, 'release', 13), c, runs, 'run_start', footprint_rule='v11_1c') == 9
    assert KF.corr_key_chunk(idx(c, 'release', 3), c, runs, 'run_start', footprint_rule='v11_1c') == 2
    c3 = KF.candidates(KNOB_N, 20, phase, np.zeros(KNOB_N, np.int64), np.zeros(KNOB_N),
                       [(45, 'grasp'), (65, 'release'), (165, 'grasp'), (285, 'release')], None, None, 0)
    # a release whose hold [8, 14] holds run (9, 13): key chunk = the run start 9 (v11_1c) vs the grasp chunk 8 (v11_1b)
    assert KF.corr_key_chunk(idx(c3, 'release', 14), c3, runs, 'run_start', footprint_rule='v11_1c') == 9
    assert KF.corr_key_chunk(idx(c3, 'release', 14), c3, runs, 'run_start', footprint_rule='v11_1b') == 8
