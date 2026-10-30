"""v13 (brief M7) numpy twins (CPU, no torch): the progress-indexed selection kf_select next (Part B) on the brief's toy
prompt and its tie / fallback rules, the explicit slots under next, the servo's active key state and phi by hand (open /
closed, invalid e, no candidate, d = 0), the raw gripper width, the L_servo target (= the mean over the horizon of BPP's
normalised action block, built with a fake normaliser) and loss, the trace / train-log plumbing of the new keys.
servo_apply input (Fable 2026-10-30, residual diffusion): (i) the pre-hook's U-Net input is the forward-diffused residual
of the same noise; (ii) with diffusers' DDIM / DDPM steps transcribed line by line (scheduling_ddim.py / scheduling_ddpm.py
step, epsilon) every step stays on the residual chain (x_{t-1} = z_{t-1} + sqrt(abar_{t-1}) s, eta 0 and 1,
set_alpha_to_one on / off), a residual oracle ends at the action, clip_sample clamps the action (= the residual clamped
to [-1 - s, 1 - s]), and the leading spacing is what makes the chain exact. The torch modules are checked against these
twins (and the real diffusers schedulers) in tests/test_ksp11_server.py (server)."""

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
    # servo_apply input logs servo_eps_rms None (no output-space correction there): no column, the other keys stay
    cols = TR.train_log_rows([dict(l_servo=1.0, servo_eps_rms=None), dict(l_servo=0.5, servo_eps_rms=None)])
    assert cols == {'l_servo': [1.0, 0.5]}


# ------------------------------------------------------------------------- servo_apply input (Fable 2026-10-30)
def _abar_bpp(T=50):
    """BPP's noise schedule (diffusers DDIMScheduler, beta_schedule squaredcos_cap_v2 = betas_for_alpha_bar with
    max_beta 0.999; T 50) -> alphas_cumprod (T,), float64."""
    f = lambda t: np.cos((t + 0.008) / 1.008 * np.pi / 2) ** 2          # noqa: E731
    betas = np.minimum(1 - f(np.arange(1, T + 1) / T) / f(np.arange(T) / T), 0.999)
    return np.cumprod(1.0 - betas)


def _leading(T, n, offset=0):
    """diffusers set_timesteps, timestep_spacing 'leading' (DDIM / DDPM default; BPP: T 50, n 16, steps_offset 0)."""
    return (np.arange(0, n) * (T // n)).round()[::-1].astype(np.int64) + offset


def _ddim_step(eps, t, x, abar, n, final=1.0, eta=0.0, clip=None, noise=None):
    """diffusers DDIMScheduler.step, prediction_type epsilon, transcribed (scheduling_ddim.py): prev_timestep = t - T // n,
    abar_prev = alphas_cumprod[prev] or, below 0, final_alpha_cumprod (1 with set_alpha_to_one, else alphas_cumprod[0]);
    x0 = (x - sqrt(1 - abar_t) eps) / sqrt(abar_t), clip_sample -> clamp (clip = (lo, hi), arrays allowed: the residual
    form); variance = (1 - abar_prev) / (1 - abar_t) (1 - abar_t / abar_prev), std = eta sqrt(variance); prev =
    sqrt(abar_prev) x0 + sqrt(1 - abar_prev - std^2) eps (+ std noise when eta > 0). -> (x_prev, abar_prev)."""
    prev = t - len(abar) // n
    a_t = abar[t]
    a_p = abar[prev] if prev >= 0 else final
    x0 = (x - np.sqrt(1 - a_t) * eps) / np.sqrt(a_t)
    if clip is not None:
        x0 = np.clip(x0, clip[0], clip[1])
    std = eta * np.sqrt((1 - a_p) / (1 - a_t) * (1 - a_t / a_p))
    out = np.sqrt(a_p) * x0 + np.sqrt(1 - a_p - std ** 2) * eps
    if eta > 0:
        out = out + std * noise
    return out, a_p


def _ddpm_step(eps, t, x, abar, timesteps, clip=None, noise=None):
    """diffusers DDPMScheduler.step, epsilon, variance_type fixed_small, transcribed (scheduling_ddpm.py): prev =
    previous_timestep (the next element of the set timesteps, -1 after the last), abar_prev = 1 below 0; x0 as DDIM (+
    clip); alpha_t' = abar_t / abar_prev, beta_t' = 1 - alpha_t'; prev = sqrt(abar_prev) beta_t' / (1 - abar_t) x0 +
    sqrt(alpha_t') (1 - abar_prev) / (1 - abar_t) x, + sqrt(max((1 - abar_prev) / (1 - abar_t) beta_t', 1e-20)) noise
    for t > 0. -> (x_prev, abar_prev)."""
    i = int(np.flatnonzero(timesteps == t)[0])
    prev = int(timesteps[i + 1]) if i + 1 < len(timesteps) else -1
    a_t = abar[t]
    a_p = abar[prev] if prev >= 0 else 1.0
    ca = a_t / a_p
    x0 = (x - np.sqrt(1 - a_t) * eps) / np.sqrt(a_t)
    if clip is not None:
        x0 = np.clip(x0, clip[0], clip[1])
    out = np.sqrt(a_p) * (1 - ca) / (1 - a_t) * x0 + np.sqrt(ca) * (1 - a_p) / (1 - a_t) * x
    if t > 0:
        out = out + np.sqrt(max((1 - a_p) / (1 - a_t) * (1 - ca), 1e-20)) * noise
    return out, a_p


def _toy_net(seed=0, A=10, T=50):
    """A fixed nonlinear stand-in for the U-Net's epsilon: tanh(z M + c_t) (mixes the action dims, depends on t)."""
    g = np.random.default_rng(seed)
    M, c = g.normal(size=(A, A)) / np.sqrt(A), g.normal(size=(T, A))
    return lambda z, t: np.tanh(z @ M + c[t])


def test_servo_input_shift_is_the_forward_diffused_residual_of_the_same_noise():
    """(i) training: BPP's noisy_trajectory = add_noise(nactions, noise_new, t) = sqrt(abar_t) a + sqrt(1 - abar_t) eps
    (eps = whatever add_noise received: BPP's noise + input_pertub xi) -> the pre-hook's U-Net input x_t - sqrt(abar_t) s
    is exactly sqrt(abar_t) (a - s) + sqrt(1 - abar_t) eps: BPP's epsilon loss on the residual a - s with the same noise
    and the unchanged target. s = 0 returns the input itself (P7); the denoising loop's scalar t broadcasts."""
    abar = _abar_bpp()
    rng = np.random.default_rng(11)
    B, H, A = 6, 16, 10
    a = rng.uniform(-1, 1, size=(B, H, A))
    s = 0.3 * rng.normal(size=(B, A))
    eps = rng.normal(size=(B, H, A)) + 0.1 * rng.normal(size=(B, H, A))
    t = np.array([0, 1, 7, 23, 45, 49])
    sq, sq1 = np.sqrt(abar[t])[:, None, None], np.sqrt(1 - abar[t])[:, None, None]
    x_t = sq * a + sq1 * eps
    z_t = KF.servo_input_shift_np(x_t, t, s, abar)
    assert z_t.shape == x_t.shape and np.allclose(z_t, sq * (a - s[:, None, :]) + sq1 * eps, atol=1e-12)
    assert np.array_equal(KF.servo_input_shift_np(x_t, t, np.zeros((B, A)), abar), x_t)
    assert np.allclose(KF.servo_input_shift_np(x_t, 45, s, abar), x_t - np.sqrt(abar[45]) * s[:, None, :], atol=1e-12)


@pytest.mark.parametrize('eta', [0.0, 1.0])
@pytest.mark.parametrize('to_one', [True, False])
def test_servo_input_ddim_steps_stay_on_the_residual_chain(eta, to_one):
    """(ii) inference, diffusers DDIM (epsilon, clip_sample False; BPP's T 50, 16 steps, leading, steps_offset 0): epsilon
    taken at x_t - sqrt(abar_t) s (any net: a fixed nonlinear toy) and the step taken on x_t itself give x_{t-1} =
    z_{t-1} + sqrt(abar_{t-1}) s, z = the same chain run on the residual from z_first = x_first - sqrt(abar_first) s (eta
    1: the same variance noise); prev_timestep is the next set timestep (leading), so the next pre-hook removes exactly
    that sqrt(abar) s again; the sample ends at z_0 + s (set_alpha_to_one, BPP) / z_0 + sqrt(abar_0) s (off)."""
    abar = _abar_bpp()
    n = 16
    ts = _leading(len(abar), n)
    assert ts.tolist() == list(range(45, -1, -3)) and np.all(ts[:-1] - len(abar) // n == ts[1:])
    net = _toy_net()
    rng = np.random.default_rng(5)
    B, H, A = 4, 16, 10
    s = 0.4 * rng.normal(size=(B, A))
    x = rng.normal(size=(B, H, A))
    z = KF.servo_input_shift_np(x, ts[0], s, abar)
    final = 1.0 if to_one else abar[0]
    for t in ts:
        noise = rng.normal(size=(B, H, A))
        x, a_p = _ddim_step(net(KF.servo_input_shift_np(x, t, s, abar), t), t, x, abar, n, final, eta, noise=noise)
        z, _ = _ddim_step(net(z, t), t, z, abar, n, final, eta, noise=noise)
        assert np.allclose(x, z + np.sqrt(a_p) * s[:, None, :], atol=1e-9), t
    assert np.allclose(x, z + (1.0 if to_one else np.sqrt(abar[0])) * s[:, None, :], atol=1e-9)


@pytest.mark.parametrize('n', [16, 50])
def test_servo_input_ddpm_steps_stay_on_the_residual_chain(n):
    """(ii) for diffusers DDPM (epsilon, fixed_small, clip_sample False; n set timesteps, leading): pred_prev = c0 x0 +
    c1 x_t with c0 + c1 sqrt(abar_t) = sqrt(abar_prev) (checked per step), so with the same variance noise x_{t-1} =
    z_{t-1} + sqrt(abar_{t-1}) s at every step and the sample ends at z_0 + s (abar_prev = 1 after the last step)."""
    abar = _abar_bpp()
    ts = _leading(len(abar), n)
    net = _toy_net(2)
    rng = np.random.default_rng(8)
    B, H, A = 4, 16, 10
    s = 0.4 * rng.normal(size=(B, A))
    x = rng.normal(size=(B, H, A))
    z = KF.servo_input_shift_np(x, ts[0], s, abar)
    for i, t in enumerate(ts):
        a_t, a_p = abar[t], (abar[ts[i + 1]] if i + 1 < len(ts) else 1.0)
        c0, c1 = np.sqrt(a_p) * (1 - a_t / a_p) / (1 - a_t), np.sqrt(a_t / a_p) * (1 - a_p) / (1 - a_t)
        assert abs(c0 + c1 * np.sqrt(a_t) - np.sqrt(a_p)) < 1e-12
        noise = rng.normal(size=(B, H, A))
        x, a_p2 = _ddpm_step(net(KF.servo_input_shift_np(x, t, s, abar), t), t, x, abar, ts, noise=noise)
        z, _ = _ddpm_step(net(z, t), t, z, abar, ts, noise=noise)
        assert a_p2 == a_p and np.allclose(x, z + np.sqrt(a_p) * s[:, None, :], atol=1e-9), t
    assert np.allclose(x, z + s[:, None, :], atol=1e-9)


@pytest.mark.parametrize('clip', [False, True])
def test_servo_input_with_a_residual_oracle_ends_at_the_action(clip):
    """A denoiser returning the true epsilon of the residual r = a - s (eps(z, t) = (z - sqrt(abar_t) r) /
    sqrt(1 - abar_t)): the full chain with the pre-hook has x0 = r + s = a at every step and ends at a exactly - DDIM eta
    0 (BPP) and DDPM, with clip_sample True as well (a inside [-1, 1]: the clamp never acts)."""
    abar = _abar_bpp()
    rng = np.random.default_rng(6)
    B, H, A = 3, 16, 10
    a = rng.uniform(-0.9, 0.9, size=(B, H, A))
    s = rng.uniform(-0.5, 0.5, size=(B, A))
    r = a - s[:, None, :]

    def oracle(z, t):
        return (z - np.sqrt(abar[t]) * r) / np.sqrt(1 - abar[t])
    cl = (-1.0, 1.0) if clip else None
    ts = _leading(len(abar), 16)
    x = rng.normal(size=(B, H, A))
    for t in ts:
        x, _ = _ddim_step(oracle(KF.servo_input_shift_np(x, t, s, abar), t), t, x, abar, 16, clip=cl)
    assert np.allclose(x, a, atol=1e-9)
    x = rng.normal(size=(B, H, A))
    for t in ts:
        x, _ = _ddpm_step(oracle(KF.servo_input_shift_np(x, t, s, abar), t), t, x, abar, ts, clip=cl,
                          noise=rng.normal(size=(B, H, A)))
    assert np.allclose(x, a, atol=1e-9)


def test_servo_input_under_clip_sample_clamps_the_action_not_the_residual():
    """clip_sample True (BPP): the scheduler clamps the FULL x0 = x0_res + s to [-1, 1] (the action's range): the full
    chain is exactly the residual chain with its x0 clamped to [-1 - s, 1 - s] (not to [-1, 1]); the final sample
    (abar_prev = 1) is that clamped action, inside [-1, 1]. Training never clamps (add_noise and the epsilon loss)."""
    abar = _abar_bpp()
    ts = _leading(len(abar), 16)
    net = _toy_net(1)
    rng = np.random.default_rng(7)
    B, H, A = 4, 16, 10
    s = rng.uniform(-0.8, 0.8, size=(B, A))
    lo, hi = -1.0 - s[:, None, :], 1.0 - s[:, None, :]
    x = rng.normal(size=(B, H, A))
    z = KF.servo_input_shift_np(x, ts[0], s, abar)
    z_plain = z.copy()
    clamped = 0
    for t in ts:
        e = net(KF.servo_input_shift_np(x, t, s, abar), t)
        clamped += int(np.sum(np.abs((x - np.sqrt(1 - abar[t]) * e) / np.sqrt(abar[t])) > 1.0))
        x, a_p = _ddim_step(e, t, x, abar, 16, clip=(-1.0, 1.0))
        z, _ = _ddim_step(net(z, t), t, z, abar, 16, clip=(lo, hi))
        z_plain, _ = _ddim_step(net(z_plain, t), t, z_plain, abar, 16, clip=(-1.0, 1.0))
        assert np.allclose(x, z + np.sqrt(a_p) * s[:, None, :], atol=1e-9), t
    assert clamped > 0 and np.all(np.abs(x) <= 1.0 + 1e-12)                     # the clamp acted; the action in range
    assert np.abs(x - (z_plain + s[:, None, :])).max() > 1e-3                   # not the residual chain clamped to +-1


def test_leading_spacing_is_what_keeps_the_input_chain_exact():
    """DDIM steps to prev_timestep = t - T // n while the next pre-hook removes sqrt(abar) s at the NEXT set timestep: the
    two agree under 'leading' (diffusers' default and BPP's: 45, 42, ..., 0; also with a steps_offset), so the chain is
    exact; under 'trailing' / 'linspace' (not BPP's) they disagree at some steps (T 50 / 16 trailing: 37 -> 34 while the
    next timestep is 33), where the residual picks up (sqrt(abar_prev) - sqrt(abar_next)) s - diffusers' own quirk of
    the full chain there (a step to one noise level read at another)."""
    T, n = 50, 16
    for off in (0, 1):
        ts = _leading(T, n, off)
        assert np.all(ts[:-1] - T // n == ts[1:]) and ts[-1] - T // n < 0
    trailing = np.round(np.arange(T, 0, -T / n)).astype(np.int64) - 1
    bad = [(int(a), int(b)) for a, b in zip(trailing[:-1], trailing[1:]) if a - T // n != b]
    assert (37, 33) in bad and len(bad) >= 1
