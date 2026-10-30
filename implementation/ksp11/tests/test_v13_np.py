"""v13 (brief M7) numpy twins (CPU, no torch): the progress-indexed selection kf_select next (Part B) on the brief's toy
prompt and its tie / fallback rules, the explicit slots under next, the servo's active key state and phi by hand (open /
closed, invalid e, no candidate, d = 0), the raw gripper width, the L_servo target (= the mean over the horizon of BPP's
normalised action block, built with a fake normaliser) and loss, the trace / train-log plumbing of the new keys. The
torch modules are checked against these twins in tests/test_ksp11_server.py (server)."""

import numpy as np
import pytest

from ksp11 import keyframes as KF
from ksp11 import trace as TR

G, R_, TS, TE, RND, FIRST = (KF.type_index(k) for k in ('grasp', 'release', 'transit_start', 'transit_end', 'random',
                                                        'first'))
COL = {k: j for j, k in enumerate(KF.EXPLICIT_KINDS)}


def toy():
    """The brief's toy prompt: grasps at p 0.1 / 2.1, releases at 0.9 / 2.9 (+ a random control and a first frame, outside
    the explicit kinds)."""
    kinds = np.array([FIRST, G, R_, RND, G, R_])
    p_c = np.array([0.0, 0.1, 0.9, 1.5, 2.1, 2.9])
    return kinds, p_c


def test_select_next_on_the_briefs_toy_prompt():
    kinds, p_c = toy()
    kappa = np.full((4, len(kinds)), 0.5)
    ch = KF.select_next_np(kinds, p_c, [0.3, 0.5, 2.95, 3.5], kappa)
    assert ch.shape == (4, 4) and ch.dtype == np.int64
    # p_t 0.3: p_c >= 0.05 -> grasp@0.1 (ahead, nearest), release@0.9
    assert (ch[0, COL['grasp']], ch[0, COL['release']]) == (1, 2)
    # p_t 0.5: p_c >= 0.25 -> grasp@2.1, release@0.9
    assert (ch[1, COL['grasp']], ch[1, COL['release']]) == (4, 2)
    # p_t 2.95: release@2.9 (within the 0.25 tolerance); no grasp ahead -> the last grasp (2.1)
    assert (ch[2, COL['grasp']], ch[2, COL['release']]) == (4, 5)
    # p_t 3.5: nothing ahead -> the last of each kind
    assert (ch[3, COL['grasp']], ch[3, COL['release']]) == (4, 5)
    # absent kinds -> -1
    assert np.all(ch[:, [COL['transit_start'], COL['transit_end']]] == -1)
    # the tolerance boundary is inclusive: p_t 0.35 -> 0.1 >= 0.1 still ahead
    assert KF.select_next_np(kinds, p_c, [0.35], kappa[:1])[0, COL['grasp']] == 1
    assert KF.select_next_np(kinds, p_c, [0.36], kappa[:1])[0, COL['grasp']] == 4
    assert KF.NEXT_TOL == 0.25


def test_select_next_ties_kappa_and_the_no_world_layer_fallback():
    """Several candidates with the same p_c (same chunk) -> the largest kappa, also for 'the last of its kind'; p_t None
    or a non-finite row -> the largest kappa (g plays no part: it is not an input)."""
    kinds = np.array([G, G, G, R_])
    p_c = np.array([1.0, 1.0, 0.2, 3.0])
    kappa = np.array([[0.2, 0.7, 0.9, 0.1],
                      [0.8, 0.3, 0.9, 0.1],
                      [0.2, 0.7, 0.9, 0.1],
                      [0.2, 0.7, 0.9, 0.1]])
    ch = KF.select_next_np(kinds, p_c, [0.5, 0.5, 5.0, np.nan], kappa)
    assert ch[0, COL['grasp']] == 1 and ch[1, COL['grasp']] == 0          # p_c 1.0 twice: the larger kappa
    assert ch[2, COL['grasp']] == 1                                       # none ahead: the last p_c (1.0), by kappa
    assert ch[3, COL['grasp']] == 2                                       # NaN p_t: the largest kappa (0.9 at p 0.2)
    assert np.all(ch[:, COL['release']] == 3)
    assert np.array_equal(KF.select_next_np(kinds, p_c, None, kappa)[:, COL['grasp']], [2, 2, 2, 2])
    eq = np.full((1, 4), 0.5)                                             # exact kappa ties: the first candidate
    assert KF.select_next_np(kinds, p_c, [0.5], eq)[0, COL['grasp']] == 0
    with pytest.raises(ValueError):
        KF.select_next_np(kinds, p_c[:3], [0.5], kappa[:1])


def test_select_explicit_next_slots_are_the_chosen_readouts():
    kinds, p_c = toy()
    rng = np.random.default_rng(1)
    B, D = 4, 3
    kappa = rng.uniform(0.05, 0.9, size=(B, len(kinds)))
    r = rng.normal(size=(B, len(kinds), D))
    p_t = [0.3, 0.5, 2.95, np.nan]
    slots, valid, chosen, W = KF.select_explicit_next_np(kinds, kappa, p_c, p_t, r)
    assert np.array_equal(chosen, KF.select_next_np(kinds, p_c, p_t, kappa))
    for b in range(B):
        for j in range(4):
            if chosen[b, j] >= 0:
                assert np.allclose(slots[b, j], r[b, chosen[b, j]]) and valid[b, j]
            else:
                assert np.all(slots[b, j] == 0) and not valid[b, j]
    s11, v11, _ = KF.select_explicit_np(kinds, kappa, np.ones(len(kinds)), r)
    assert np.allclose(slots[:, -1], s11[:, -1]) and np.array_equal(valid, v11)        # random slot / valid as v11
    assert np.array_equal(W, KF.selection_weights_np(chosen, len(kinds)))              # one-hot weights
    assert np.allclose(W.sum(-1)[:, :2], 1.0) and np.all(W.sum(-1)[:, 2:] == 0)


def test_servo_active_open_and_closed_with_fallbacks():
    ch = np.array([[3, 5, 7, 9],          # every kind present
                   [-1, 5, 7, 9],         # no grasp: open -> transit_start
                   [3, -1, 7, 9],         # no release: closed -> transit_end
                   [-1, -1, -1, -1]])     # nothing
    open_ = KF.servo_active_np(ch, [False] * 4)
    closed = KF.servo_active_np(ch, [True] * 4)
    assert open_.tolist() == [3, 7, 3, -1] and closed.tolist() == [5, 5, 9, -1]
    assert KF.servo_active_np(ch, [False, True, True, False]).tolist() == [3, 5, 9, -1]
    assert KF.SERVO_OPEN_KINDS == ('grasp', 'transit_start') and KF.SERVO_CLOSED_KINDS == ('release', 'transit_end')


def test_servo_features_v13_by_hand():
    """phi = [d / sqrt(|d|^2 + eps^2) (2), |d|, kappa, valid, grip_closed]: an open row on candidate 1, a closed row on
    candidate 0, a row whose e is NaN, a row without a candidate, a row with the end effector exactly on the match."""
    kappa = np.array([[0.4, 0.6, 0.2]] * 5)
    m = np.array([[[0.5, 0.5], [0.8, 0.2], [0.1, 0.1]]] * 5)
    e = np.array([[0.2, 0.6], [0.5, 0.1], [np.nan, 0.1], [0.3, 0.3], [0.8, 0.2]])
    active = np.array([1, 0, 1, -1, 1])
    closed = np.array([False, True, True, False, False])
    phi = KF.servo_features_v13_np(active, kappa, m, e, None, closed)
    assert phi.shape == (5, KF.SERVO13_PHI_DIM) == (5, 6)
    eps = KF.SERVO_UNIT_EPS
    d0 = np.array([0.8 - 0.2, 0.2 - 0.6])
    n0 = np.linalg.norm(d0)
    assert np.allclose(phi[0], [d0[0] / np.sqrt(n0 ** 2 + eps ** 2), d0[1] / np.sqrt(n0 ** 2 + eps ** 2), n0, 0.6, 1, 0])
    assert abs(np.linalg.norm(phi[0, :2]) - 1.0) < 1e-3                            # ~ a unit vector away from 0
    assert np.allclose(phi[1], [0.0, 0.4 / np.sqrt(0.16 + eps ** 2), 0.4, 0.4, 1, 1])   # d = (0, 0.4) on candidate 0
    assert np.all(phi[2, :5] == 0) and phi[2, 5] == 1                              # e invalid: only the phase stays
    assert np.all(phi[3, :5] == 0) and phi[3, 5] == 0                              # no candidate
    assert np.all(phi[4, :2] == 0) and np.isclose(phi[4, 2], 1e-6) and phi[4, 4] == 1   # d = 0: u = 0, |d| = 1e-6
    v = KF.servo_features_v13_np(active, kappa, m, np.nan_to_num(e), [True, False, True, True, True], closed)
    assert np.all(v[1, :5] == 0) and v[1, 5] == 1 and v[2, 4] == 1                  # e_valid False / a finite e
    z = KF.servo_features_v13_np(active, kappa, m)                                 # no end effector, no phase
    assert np.all(z == 0)
    empty = KF.servo_features_v13_np(np.full(2, -1), np.zeros((2, 0)), np.zeros((2, 0, 2)), e[:2], None, [True, False])
    assert np.all(empty[:, :5] == 0) and empty[:, 5].tolist() == [1.0, 0.0]


def test_grip_width_of_the_last_obs_step():
    gs = np.array([[[0.039, -0.039], [0.030, -0.028]],        # (B, T, 2): the last step counts
                   [[0.010, -0.010], [0.040, -0.040]]])
    assert np.allclose(KF.grip_width_last_np(gs), [0.058, 0.080])
    assert np.allclose(KF.grip_width_last_np(gs[:, -1]), [0.058, 0.080])
    assert (KF.grip_width_last_np(gs) < KF.SERVO_GRIP_THR).tolist() == [True, False]     # 0.06 m
    with pytest.raises(ValueError):
        KF.grip_width_last_np(np.zeros((2, 2, 3)))


class _FakeNormalizer:
    """BPP's LinearNormalizer contract for one field: normalize(x) = x * scale + offset (per action dim)."""

    def __init__(self, scale, offset):
        self.scale, self.offset = np.asarray(scale, np.float64), np.asarray(offset, np.float64)

    def normalize(self, x):
        return np.asarray(x, np.float64) * self.scale + self.offset


def test_servo_target_is_the_mean_of_bpps_normalised_action_block_and_the_loss():
    """target_b = mean over the horizon of nactions = normalizer['action'].normalize(batch['action']) (B, T, A) - the
    block BPP's compute_loss diffuses (no observation steps; the end padding repeats the last action and is included);
    L_servo = mean_b |s_b - t_b|^2 over every action dim, l_servo_zero = the s = 0 baseline, gain over valid rows."""
    rng = np.random.default_rng(4)
    B, T, A = 3, 16, 10
    action = rng.normal(size=(B, T, A))
    action[2, 12:] = action[2, 11]                                                  # an end-padded row
    norm = {'action': _FakeNormalizer(np.linspace(0.5, 2.0, A), np.linspace(-0.3, 0.3, A))}
    nactions = norm['action'].normalize(action)
    t = KF.servo_target_np(nactions)
    assert t.shape == (B, A)
    assert np.allclose(t[1], (action[1] * norm['action'].scale + norm['action'].offset).sum(0) / T)
    assert np.allclose(t, action.mean(1) * norm['action'].scale + norm['action'].offset)   # affine: commutes with mean
    l, l0, lc, gain = KF.servo_loss_np(np.zeros((B, A)), t)
    assert np.isclose(l, l0) and np.isclose(l0, (t ** 2).sum(-1).mean()) and gain == 0.0
    # the best constant (= the batch mean, what the last layer's bias alone reaches): l_servo_const <= l_servo_zero
    assert np.isclose(lc, ((t - t.mean(0)) ** 2).sum(-1).mean()) and lc <= l0
    assert np.isclose(KF.servo_loss_np(np.broadcast_to(t.mean(0), t.shape), t)[0], lc)
    s = 0.5 * t
    l, l0, lc2, gain = KF.servo_loss_np(s, t, valid=[True, False, True])
    assert np.isclose(l, 0.25 * l0) and np.isclose(gain, 0.5) and np.isclose(lc2, lc)
    assert KF.servo_loss_np(s, t, valid=[False] * 3)[3] is None


def test_trace_and_train_log_carry_the_v13_keys():
    rows = []
    for c in range(3):
        rows.append(dict(ksp11_gates=np.ones(2), ksp11_kind=np.array([G, R_]), ksp11_chunk=np.array([0, 3]),
                         ksp11_g=np.array([0.2, 0.2]), ksp11_budget=False, ksp11_n_transit=1,
                         ksp11_servo_shift=np.full((2, 10), 0.1 * (c + 1)), ksp11_servo_phi=np.zeros((2, 6)),
                         ksp11_servo_active=np.array([0, -1 if c == 2 else 1]),
                         ksp11_servo_closed=np.array([False, c > 0])))
    arr = TR.summarize_trace11([0, 1, 2], rows, 1)
    assert arr['servo_phi'].shape == (3, 6) and arr['servo_active'].tolist() == [1, 1, -1]
    assert arr['servo_closed'].tolist() == [False, True, True]
    summ = TR.trace_summary11(arr)
    assert np.isclose(summ['servo_active_frac'], 2 / 3, atol=1e-5) and np.isclose(summ['servo_closed_frac'], 2 / 3,
                                                                                  atol=1e-5)
    v12 = TR.trace_summary11(TR.summarize_trace11([0], [{k: v for k, v in rows[0].items()
                                                         if k not in ('ksp11_servo_active', 'ksp11_servo_closed')}], 0))
    assert 'servo_active_frac' not in v12 and 'servo_closed_frac' not in v12 and 'servo_shift_rms' in v12
    cols = TR.train_log_rows([dict(l_servo=2.0, l_servo_zero=3.0, servo_gain=None, servo13_W_norm=0.0, loss=1.0),
                              dict(l_servo=1.5, servo_closed_frac=0.4, servo_eps_rms=0.01, servo_closed_cmd_agree=0.9)])
    assert cols['l_servo'] == [2.0, 1.5] and cols['l_servo_zero'] == [3.0] and 'servo_gain' not in cols
    assert cols['servo_closed_frac'] == [0.4] and cols['servo_eps_rms'] == [0.01] and 'loss' not in cols
    assert set(TR.V13_LOG_KEYS) >= {'l_servo', 'l_servo_zero', 'l_servo_const', 'servo_gain', 'servo13_W_norm',
                                    'servo_closed_frac'}
