"""v15 (brief M13) numpy twins (CPU, no torch): keyframes.where_features_v15_np by hand (the layout, the 0.1 m scale, the
+-0.6 m clamps of the components and of the two exact norms, invalid / NaN rows all 0 except closed, the closed flag, an
exactly zero relocation, a NaN kappa on an invalid row); servo_features_v14_np(origin=P_a) = the servo_dir delta direction
by hand (u = (X - P_a)_xy with goal's bounded unit, 0 below SERVO15_DELTA_EPS, phi + min(|delta|, 0.6), dist / dz still
X - ee) and origin None = v14 bit for bit; and matcher's own torch source (_norm_exact, servo_features_v14 both branches,
where_features_v15; ast-extracted) run on a numpy stand-in of the torch calls against these twins. The real torch
functions are checked in tests/test_ksp11_server.py (server)."""

import math

import numpy as np

from ksp11 import keyframes as KF

NAN = float('nan')


# ------------------------------------------------------------------------------------------------ constants
def test_v15_constants():
    assert (KF.WHERE_DIM, KF.WHERE_SCALE, KF.WHERE_CLAMP, KF.WHERE_BIG) == (10, 0.1, 0.6, 0.03)
    assert KF.SERVO15_PHI_DIM == KF.SERVO14_PHI_DIM + 1 == 6 and KF.SERVO15_DELTA_EPS == 1e-6
    assert KF.WHERE_CLAMP == KF.SERVO14_DIST_CAP                 # the same 0.6 m cap as the v14 phi's distance entry


# ------------------------------------------------------------------------------------------------ where features
def _where_rows():
    X = np.array([[0.30, 0.20, 0.90],       # 0: a 5 cm / -2 cm relocation, 20 / 20 / -10 cm to go
                  [1.00, -0.90, 0.20],      # 1: every length clamped
                  [0.30, 0.20, 0.90],       # 2: valid False (closed)
                  [0.30, 0.20, 0.90],       # 3: P_a NaN (no active key state)
                  [NAN, 0.20, 0.90],        # 4: X NaN
                  [0.30, 0.10, 0.80]])      # 5: nothing moved and the end effector on the point
    P_a = np.array([[0.25, 0.22, 0.90], [0.0, 0.0, 0.2], [0.25, 0.22, 0.90], [NAN] * 3, [0.25, 0.22, 0.90],
                    [0.30, 0.10, 0.80]])
    ee = np.array([[0.10, 0.00, 1.00], [0.10, 0.10, 1.00], [0.10, 0.00, 1.00], [0.10, 0.00, 1.00], [0.1, 0.0, 1.0],
                   [0.30, 0.10, 0.80]])
    kap = np.array([0.7, 0.3, NAN, 0.4, 0.6, 0.5])
    valid = np.array([True, True, False, True, True, True])
    closed = np.array([False, True, True, False, True, False])
    return X, P_a, ee, kap, valid, closed


def test_where_features_v15_by_hand():
    X, P_a, ee, kap, valid, closed = _where_rows()
    f = KF.where_features_v15_np(X, P_a, ee, kap, valid, closed)
    assert f.shape == (6, KF.WHERE_DIM) and f.dtype == np.float64 and np.isfinite(f).all()
    # row 0: d_r = (0.05, -0.02), d = (0.2, 0.2, -0.1) -> / 0.1
    assert np.allclose(f[0], [0.5, -0.2, 2.0, 2.0, -1.0, math.sqrt(0.0029) / 0.1, math.sqrt(0.08) / 0.1, 0.7, 1.0, 0.0])
    # row 1: d_r = (1.0, -0.9), d = (0.9, -1.0, -0.8): every component and both norms (1.345 m) clamped to 0.6 m
    assert np.allclose(f[1], [6.0, -6.0, 6.0, -6.0, -6.0, 6.0, 6.0, 0.3, 1.0, 1.0])
    # rows 2 (invalid, closed), 3 (P_a NaN), 4 (X NaN, closed): all 0 except closed; a NaN kappa never leaks
    for b in (2, 3, 4):
        assert np.array_equal(f[b], np.r_[np.zeros(9), float(closed[b])]), b
    # row 5: an exactly zero relocation and the end effector on the point: the metric entries exactly 0, still valid
    assert np.array_equal(f[5], [0, 0, 0, 0, 0, 0, 0, 0.5, 1.0, 0.0])
    # closed None = open; the metric entries are bounded by the clamp / scale
    f0 = KF.where_features_v15_np(X, P_a, ee, kap, valid)
    assert not f0[:, 9].any() and np.array_equal(f0[:, :9], f[:, :9])
    assert np.abs(f[:, :7]).max() <= KF.WHERE_CLAMP / KF.WHERE_SCALE + 1e-12
    # the scale: halving every length halves the metric entries (no clamp active on row 0)
    half = KF.where_features_v15_np(0.5 * X, 0.5 * P_a, 0.5 * ee, kap, valid, closed)
    assert np.allclose(half[0, :7], 0.5 * f[0, :7]) and np.allclose(half[0, 7:], f[0, 7:])


def test_where_features_relocation_is_prompt_to_current():
    """The sign convention: d_r = X - P_a points from the prompt demo's key-state point to its current back-projection
    (an object moved +8 cm along x reads +0.8), d = X - ee from the end effector to it."""
    P_a = np.array([[0.40, 0.00, 0.85]])
    X = P_a + [[0.08, 0.0, 0.0]]
    ee = np.array([[0.40, 0.10, 1.05]])
    f = KF.where_features_v15_np(X, P_a, ee, [0.2], [True], [False])[0]
    assert np.allclose(f[:2], [0.8, 0.0]) and np.allclose(f[2:5], [0.8, -1.0, -2.0]) and np.isclose(f[5], 0.8)


# ------------------------------------------------------------------------------------------------ servo_dir delta
def _delta_rows():
    X = np.array([[0.30, 0.20, 0.90], [0.00, 0.00, 1.00], [0.50, 0.50, 0.90], [0.30, 0.30, 0.90], [0.80, 0.00, 0.90],
                  [0.1 + 5e-7, 0.00, 1.00], [0.30, 0.20, 0.90]])
    P_a = np.array([[0.25, 0.20, 0.90], [0.00, 0.00, 1.00], [0.50, 0.00, 0.90], [NAN] * 3, [0.00, 0.00, 0.90],
                    [0.10, 0.00, 1.00], [0.25, 0.20, 0.90]])
    ee = np.array([[0.10, 0.20, 1.00], [0.10, 0.00, 1.00], [0.00, 0.00, 1.00], [0.00, 0.00, 1.00], [0.70, 0.00, 1.00],
                   [0.00, 0.00, 1.00], [0.10, 0.20, 1.00]])
    kap = np.array([0.7, 0.4, 0.9, 0.5, 0.8, 0.6, 0.3])
    valid = np.array([True, True, True, True, True, True, False])
    closed = np.array([False, True, False, True, False, False, True])
    return X, P_a, ee, kap, valid, closed


def test_servo_dir_delta_by_hand_and_goal_unchanged():
    X, P_a, ee, kap, valid, closed = _delta_rows()
    goal = KF.servo_features_v14_np(X, ee, kap, valid, closed)
    again = KF.servo_features_v14_np(X, ee, kap, valid, closed, origin=None)
    assert all(np.array_equal(a, b) for a, b in zip(goal, again))                     # origin None = v14 bit for bit
    phi, u, dist, dz = KF.servo_features_v14_np(X, ee, kap, valid, closed, origin=P_a)
    assert phi.shape == (7, KF.SERVO15_PHI_DIM) and np.array_equal(phi[:, :5], goal[0])
    assert np.array_equal(dist, goal[2]) and np.array_equal(dz, goal[3])               # the phase features: X - ee
    eps2 = KF.SERVO_UNIT_EPS ** 2
    # row 0: a 5 cm relocation along +x -> u along +x (goal's unit: 0.05 / sqrt(0.05^2 + 0.01^2)); goal's u along +x too
    assert np.allclose(u[0], [0.05 / math.sqrt(0.0025 + eps2), 0.0]) and np.isclose(phi[0, 5], 0.05)
    # row 1: nothing moved -> u = 0 (no shift on this row), phi's |delta| 0; goal would still point at the target
    assert not u[1].any() and phi[1, 5] == 0.0 and np.abs(goal[1][1]).sum() > 0
    # row 2: relocation along +y while the target is along (+x, +y): u = +y only
    assert np.allclose(u[2], [0.0, 0.5 / math.sqrt(0.25 + eps2)]) and np.isclose(phi[2, 5], 0.5)
    assert np.isclose(phi[2, 0], KF.SERVO14_DIST_CAP)                                  # goal's dist cap unchanged
    # row 3: P_a NaN -> no delta (the target itself valid: phi[3] = 1)
    assert not u[3].any() and phi[3, 5] == 0.0 and phi[3, 3] == 1.0
    # row 4: an 80 cm relocation -> the phi entry capped at 0.6
    assert np.isclose(phi[4, 5], KF.SERVO14_DIST_CAP) and np.allclose(u[4], [0.8 / math.sqrt(0.64 + eps2), 0.0])
    # row 5: 5e-7 m < SERVO15_DELTA_EPS -> u = 0 (invalid for the shift), the phi entry its tiny length
    assert not u[5].any() and np.isclose(phi[5, 5], 5e-7, rtol=1e-3)
    # row 6: invalid -> phi [0, 0, 0, 0, closed, 0], u = 0
    assert np.array_equal(phi[6], [0, 0, 0, 0, 1.0, 0]) and not u[6].any()
    dl, dn, nz = KF.servo_delta_np(X, P_a, valid & np.isfinite(X).all(-1) & np.isfinite(ee).all(-1))
    assert nz.tolist() == [True, False, True, False, True, False, False]
    assert np.allclose(dl[0], [0.05, 0.0]) and np.isclose(dn[2], 0.5) and np.allclose(dl[[1, 3, 6]], 0.0)
    assert np.all(np.linalg.norm(u, axis=1) < 1.0)


# ------------------------------------------------------------------------------------------------ the torch source
def _fake_torch():
    """A numpy stand-in for the torch calls of matcher._norm_exact / servo_features_v14 / where_features_v15 (CPU, no
    torch): float64 arrays, the same broadcasting; enough to run the torch twins' own source."""
    import contextlib
    from types import SimpleNamespace as NS

    class T(np.ndarray):
        device = NS(type='cpu')

        def float(self):
            return np.asarray(self, np.float32).view(T)

        def bool(self):
            return np.asarray(self, bool).view(T)

        def detach(self):
            return self

        def to(self, dtype=None, device=None):
            return self if dtype is None else np.asarray(self, dtype).view(T)

        def clamp(self, min=None, max=None):                                    # noqa: A002 - torch's names
            return np.clip(np.asarray(self), min, max).view(T)

    def t(a, dtype=None):
        return np.asarray(a, dtype).view(T)
    fake = NS(Tensor=T, float32=np.float32, float64=np.float64,
              autocast=lambda device_type, enabled: contextlib.nullcontext(),
              where=lambda c, a, b: t(np.where(np.asarray(c), np.asarray(a), np.asarray(b))),
              zeros=lambda *s, dtype=None, device=None: t(np.zeros(s, dtype)),
              zeros_like=lambda a: t(np.zeros_like(np.asarray(a))), ones_like=lambda a: t(np.ones_like(np.asarray(a))),
              isfinite=lambda a: t(np.isfinite(np.asarray(a))), sqrt=lambda a: t(np.sqrt(np.asarray(a))),
              stack=lambda xs, dim: t(np.stack([np.asarray(x) for x in xs], dim)),
              cat=lambda xs, dim: t(np.concatenate([np.asarray(x) for x in xs], dim)),
              as_tensor=lambda a, device=None, dtype=None: t(a, dtype))
    return fake, t


def _matcher_functions(*names):
    import __future__
    import ast
    from pathlib import Path
    src = (Path(__file__).resolve().parents[1] / 'matcher.py').read_text()
    tree = ast.parse(src)
    fns = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    fake, t = _fake_torch()
    ns = dict(torch=fake, KF=KF, Dict=dict, Optional=None)
    code = compile(ast.Module(body=[fns[n] for n in names], type_ignores=[]), 'matcher.py', 'exec',
                   flags=__future__.annotations.compiler_flag, dont_inherit=True)
    exec(code, ns)
    return ns, t, {n: ast.get_source_segment(src, fns[n]) for n in names}


def test_where_and_delta_torch_source_is_the_numpy_formulas():
    """Torch-free check of the torch twins (as far as CPU allows; tests/test_ksp11_server.py runs the real ones):
    matcher._norm_exact / servo_features_v14 (origin None and P_a) / where_features_v15, ast-extracted and executed on a
    numpy stand-in, reproduce the numpy twins on the hand rows and on random rows (invalid / NaN / zero-delta rows mixed
    in); both read the same constants; the v14 branch returns before any delta op."""
    ns, t, seg = _matcher_functions('_norm_exact', 'servo_features_v14', 'where_features_v15')
    for s in ('KF.WHERE_CLAMP', 'KF.WHERE_SCALE', '_norm_exact('):
        assert s in seg['where_features_v15'], s
    sv = seg['servo_features_v14']
    for s in ('KF.SERVO15_DELTA_EPS ** 2', 'KF.SERVO_UNIT_EPS ** 2', 'KF.SERVO14_DIST_CAP', '_norm_exact(nd2)'):
        assert s in sv, s
    assert sv.index('if origin is None:') < sv.index('torch.as_tensor(origin')    # goal returns before the delta ops
    assert np.array_equal(np.asarray(ns['_norm_exact'](t([0.0, 4.0, 2.25]))), [0.0, 2.0, 1.5])
    g = np.random.default_rng(7)
    B = 40
    X = g.normal(0.0, 0.4, (B, 3))
    P_a = X + g.normal(0.0, 0.06, (B, 3)) * (g.random((B, 1)) > 0.2)                 # 20 % unmoved: zero delta
    ee = g.normal(0.0, 0.5, (B, 3))
    X[3, 1] = NAN
    P_a[5] = NAN
    ee[7, 2] = NAN
    kap, valid, closed = g.random(B), g.random(B) > 0.15, g.random(B) > 0.5
    for rows in (_where_rows(), (X, P_a, ee, kap, valid, closed)):
        Xr, Pr, er, kr, vr, cr = rows
        want = KF.where_features_v15_np(Xr, Pr, er, kr, vr, cr)
        got = np.asarray(ns['where_features_v15'](t(Xr), t(Pr), t(er), t(kr), t(vr), t(cr)))
        assert got.dtype == np.float32 and got.shape == want.shape and np.allclose(got, want, atol=1e-6)
    for rows in (_delta_rows(), (X, P_a, ee, kap, valid, closed)):
        Xr, Pr, er, kr, vr, cr = rows
        for origin in (None, Pr):
            want = KF.servo_features_v14_np(Xr, er, kr, vr, cr, origin=origin)
            got = ns['servo_features_v14'](t(Xr), t(er), t(kr), t(vr), t(cr), origin=None if origin is None else t(origin))
            for key, w in zip(('phi', 'u', 'dist', 'dz'), want):
                assert np.allclose(np.asarray(got[key]), w, atol=1e-6), (key, origin is None)
            assert set(got) == ({'phi', 'u', 'dist', 'dz', 'valid'} if origin is None else
                                {'phi', 'u', 'dist', 'dz', 'valid', 'valid_shift', 'delta', 'delta_norm'})
            if origin is not None:
                dl, dn, nz = KF.servo_delta_np(Xr, Pr, np.asarray(got['valid'], bool))
                assert np.array_equal(np.asarray(got['valid_shift'], bool), nz)
                assert np.allclose(np.asarray(got['delta']), dl, atol=1e-6)
                assert np.allclose(np.asarray(got['delta_norm']), dn, atol=1e-6)


def test_train_log_and_trace_carry_the_v15_keys():
    from ksp11 import trace as TR
    assert TR.V15_LOG_KEYS == ('where_W_norm', 'where_inj_rms', 'where_cond_rms', 'where_valid_frac',
                               'where_delta_mean', 'where_delta_big_frac')
    assert TR.V15_ORACLE_LOG_KEYS == ('where_delta_err', 'where_oracle_rows')
    assert TR.V15_DELTA_LOG_KEYS == ('servo_delta_zero_frac',)
    assert set(TR.V14_HEAD_LOG_KEYS) <= set(TR.V14_LOG_KEYS)
    assert set(TR.V14_HEAD_LOG_KEYS) == {'servo14_W_norm', 'servo_theta_deg', 'servo_cos_far', 'servo_cos_near',
                                         'servo_ratio_far', 'servo_g_far', 'servo_g_near'}
    assert TR.V15_TRACE_KEYS == ('ksp11_where_delta', 'ksp11_where_valid')
    every = TR.V15_LOG_KEYS + TR.V15_ORACLE_LOG_KEYS + TR.V15_DELTA_LOG_KEYS
    assert len(set(every)) == len(every) and not set(every) & (set(TR.V14_LOG_KEYS) | set(TR.V14_ORACLE_LOG_KEYS))
    rec = dict(where_W_norm=0.0, where_inj_rms=0.0, where_cond_rms=1.3, where_valid_frac=1.0, where_delta_mean=0.04,
               where_delta_big_frac=0.4, where_delta_err=0.02, where_oracle_rows=5, servo_delta_zero_frac=0.1,
               where_x=1.0, loss=2.0)
    cols = TR.train_log_rows([rec, dict(where_delta_err=None, where_inj_rms=0.01)])
    assert set(cols) == set(every) and cols['where_inj_rms'] == [0.0, 0.01] and cols['where_delta_err'] == [0.02]
    G = KF.type_index('grasp')
    rows = []
    for c in range(3):
        rows.append(dict(ksp11_gates=np.ones(2), ksp11_kind=np.array([G]), ksp11_chunk=np.array([0]),
                         ksp11_g=np.array([0.2]), ksp11_budget=False, ksp11_n_transit=1,
                         ksp11_where_delta=np.array([[0.03, -0.04], [NAN, NAN]]),
                         ksp11_where_valid=np.array([True, c == 1])))
    arr = TR.summarize_trace11([0, 1, 2], rows, 0)
    assert arr['where_delta'].shape == (3, 2) and arr['where_valid'].tolist() == [True] * 3
    s0 = TR.trace_summary11(arr)
    assert s0['where_valid_frac'] == 1.0 and np.isclose(s0['where_delta_mean'], 0.05, atol=1e-5)
    s1 = TR.trace_summary11(TR.summarize_trace11([0, 1, 2], rows, 1))
    assert np.isclose(s1['where_valid_frac'], 1 / 3, atol=1e-5) and s1['where_delta_mean'] is None
    assert 'where_delta' not in TR.summarize_trace11([0], [dict(rows[0], ksp11_where_delta=None)], 0)
