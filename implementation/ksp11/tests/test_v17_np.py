"""v17 (brief M15) numpy twins (CPU, no torch): the anchor-frame edit of the current ee_pos token
(keyframes.ee_frame_edit_np: N(ee) + scale (P_a - X_a)_xy on the valid rows, every obs step, z untouched, the invalid rows
bit for bit), the point-to-point rule's query patch (p2p_query_idx_np / p2p_query_patch_np = spatial.project_ee ->
spatial.patch_of_pixel), its single-query distribution (p2p_q_np) and point (p2p_point_np: a planted peak -> that patch's
centre, mass = the window mass; outside the grid / below p2p_min_mass -> invalid), and the trace / train-log plumbing.
The torch side is checked in tests/test_ksp11_server.py (server)."""

import math

import numpy as np
import pytest

from ksp11 import keyframes as KF
from ksp11 import spatial as SP
from ksp11 import trace as TR

NAN = float('nan')
SIDE, OFF = SP.center_crop_box(224, SP.CROP_RATIO, 212)            # BPP's eval CenterCrop: (212, 6)


def _camera(f=300.0, c=128.0, dz=2.0):
    """A synthetic upright 256-px agentview camera P = K4 [I | (0, 0, dz)] (the server tests' camera_npz layout)."""
    K = np.array([[f, 0.0, c, 0.0], [0.0, f, c, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    ext = np.eye(4)
    ext[2, 3] = dz
    return K @ ext


# ------------------------------------------------------------------------------------------------ (a) the frame edit
def test_ee_frame_edit_by_hand():
    """(a) valid rows: N(ee) + scale * (P_a - X_a) on EVERY obs step (the same shift), z untouched (forced 0 after the
    |shift_z| < 1e-6 check); invalid rows (and a row with NaN geometry) bit for bit N(ee); scale None = 1; the edit of
    the normalised token = N(ee - X_a + P_a) for an affine per-dim normaliser; a z mismatch on a valid row raises."""
    assert (KF.EE_FRAME_Z_TOL, KF.EE_FRAME_BIG) == (1e-6, 0.05)
    g = np.random.default_rng(3)
    raw = g.normal(size=(4, 2, 3)) * 0.2                              # (B, n_obs_steps, 3) RAW ee_pos (m)
    sc, of = np.array([2.0, 4.0, 0.5]), np.array([0.1, -0.2, 0.3])  # BPP's LinearNormalizer: x scale + offset
    N = raw * sc + of
    X = np.array([[0.30, 0.10, 0.85], [0.0, 0.0, 0.9], [NAN, NAN, NAN], [0.2, 0.2, 0.7 + 3e-7]])
    P = np.array([[0.25, 0.14, 0.85], [0.1, 0.1, 0.9], [0.3, 0.3, 0.8], [0.2, 0.15, 0.7]])
    valid = np.array([True, False, False, True])
    out, shift = KF.ee_frame_edit_np(N, X, P, valid, sc)
    assert out.shape == N.shape and shift.shape == (4, 3)
    assert np.allclose(shift[0], [-0.05, 0.04, 0.0]) and np.allclose(shift[3], [0.0, -0.05, 0.0])
    assert np.array_equal(shift[1], np.zeros(3)) and np.array_equal(shift[2], np.zeros(3))
    for b in (0, 3):
        for t in range(2):                                             # every obs step, the same shift
            assert np.allclose(out[b, t], N[b, t] + sc * shift[b])
        assert np.array_equal(out[b, :, 2], N[b, :, 2])                # z untouched
        # = the normaliser applied to the re-framed raw ee (x / y: ee - X_a + P_a)
        re = raw[b] + np.r_[(P[b] - X[b])[:2], 0.0]
        assert np.allclose(out[b], re * sc + of)
    for b in (1, 2):
        assert np.array_equal(out[b], N[b])                            # invalid rows: bit for bit
    o1, _ = KF.ee_frame_edit_np(N, X, P, valid)                        # scale None = 1
    assert np.allclose(o1[0], N[0] + shift[0])
    Xz = X.copy()
    Xz[0, 2] += 1e-3
    with pytest.raises(ValueError, match='plane'):
        KF.ee_frame_edit_np(N, Xz, P, valid, sc)
    KF.ee_frame_edit_np(N, Xz, P, np.array([False, False, False, True]), sc)   # the mismatch on an invalid row: fine
    with pytest.raises(ValueError, match='B, T, 3'):
        KF.ee_frame_edit_np(N[:, 0], X, P, valid)


# ------------------------------------------------------------------------------------------------ (d) the p2p rule
def test_p2p_query_patch_is_project_ee_then_patch_of_pixel():
    """The query patch of a candidate's point = spatial.project_ee (corr_camera) -> spatial.patch_of_pixel (the eval
    crop box, corr_camera's 256 frame, BPP's 224 side) on the 14 grid and the 28 grid; (row, col) row-major; behind the
    camera, NaN and outside the crop -> -1 / None."""
    P = _camera()
    g = np.random.default_rng(7)
    pts = np.c_[g.uniform(-0.9, 0.9, (200, 2)), g.uniform(-0.5, 0.5, 200)]
    pts[0] = [NAN, 0.0, 0.0]
    pts[1] = [0.0, 0.0, -5.0]                                           # behind the camera (z + dz < 0)
    pts[2] = [3.0, 0.0, 0.0]                                            # far outside the crop
    for corr_input, G in ((224, 14), (448, 28)):
        idx = KF.p2p_query_idx_np(pts, P, SIDE, OFF, 256, 224, G)
        ref, inside = SP.patch_of_pixel(SP.project_ee(pts, P), corr_input, crop_size=212, src=256, model=224)
        assert np.array_equal(idx, ref) and np.array_equal(idx >= 0, inside), G
        assert idx[:3].tolist() == [-1, -1, -1] and (idx >= 0).sum() > 50
        for p_, u in zip(pts[:20], idx[:20]):
            rc = KF.p2p_query_patch_np(p_, P, SIDE, OFF, 256, 224, G)
            assert (rc is None) == (u < 0) and (rc is None or rc == (u // G, u % G))
    # the optical axis at any height -> the image centre's patch
    assert KF.p2p_query_patch_np(np.array([0.0, 0.0, 0.3]), P, SIDE, OFF, 256, 224) == (7, 7)


def _tokens(G=14):
    """One-hot current / key tokens on a G x G grid (d = G^2): key patch v = e_v; the current frame = the key frame
    with its patches permuted (a scene relocation) - current patch u carries the key feature perm[u]."""
    N = G * G
    eye = np.eye(N)
    perm = np.random.default_rng(1).permutation(N)
    return eye, perm, eye[perm]


def test_p2p_planted_peak_window_mass_and_validity():
    """(d) A planted peak: the query patch u_q of a known projection, the current patch u_t carrying u_q's feature ->
    p2p_q_np = softmax_u(<cur_u, key_u_q> / tau) (one-sided: the row sums to 1, no omega) peaks at u_t; p2p_point_np
    returns u_t's centre (the 5 x 5 window's other patches are uniform: the point moves < 1e-7 of a patch inside the
    image, toward the interior at a border) with mass = the window's softmax mass by hand; a projection outside the grid
    -> idx -1 -> an all-zero row, mass 0, invalid, NaN point; p2p_min_mass gates validity; 'p2p' = local5 exactly."""
    G, tau = 14, 0.05
    key, perm, cur = _tokens(G)
    x = KF.patch_centres(G)
    P = _camera()
    pts = np.array([[0.0, 0.0, 0.3], [0.21, -0.12, 0.0], [5.0, 5.0, 0.0]])       # centre, off-centre, outside
    idx = KF.p2p_query_idx_np(pts, P, SIDE, OFF, 256, 224, G)
    assert idx[0] == 7 * G + 7 and idx[1] >= 0 and idx[2] == -1
    Kn = np.stack([key] * 3)                                                     # (C, N, d): the same key frame
    Xc = np.stack([cur, cur])                                                    # (B, N, d)
    q = KF.p2p_q_np(Xc, Kn, idx, tau)
    assert q.shape == (2, 3, G * G) and np.allclose(q[:, :2].sum(-1), 1.0) and np.array_equal(q[:, 2], np.zeros((2, G * G)))
    inv = np.argsort(perm)                                                       # current patch of key feature v
    o = KF.p2p_point_np(q, x, G, idx >= 0)
    lo5 = KF.corr_point_np(q, x, G, 'local5')
    assert np.array_equal(o['mass'], lo5['mass']) and np.array_equal(o['idx'], lo5['idx'])
    e = math.exp(1.0 / tau)
    for c in (0, 1):
        ut = int(inv[idx[c]])
        assert (o['idx'][:, c] == ut).all() and o['valid'][:, c].all()
        r, cc = divmod(ut, G)
        n_win = (min(r + 2, G - 1) - max(r - 2, 0) + 1) * (min(cc + 2, G - 1) - max(cc - 2, 0) + 1)
        mass = (e + n_win - 1) / (e + G * G - 1)                                 # softmax mass in the window
        assert np.allclose(o['mass'][:, c], mass, rtol=1e-12)
        assert np.abs(o['point'][:, c] - x[ut]).max() < 1e-7                     # the planted patch's centre
    assert not o['valid'][:, 2].any() and (o['mass'][:, 2] == 0).all() and np.isnan(o['point'][:, 2]).all()
    # p2p_min_mass: the planted peaks' mass is ~1 - (N - n_win) / e^20: 0.999 keeps them, a mass above 1 drops all
    assert KF.p2p_point_np(q, x, G, idx >= 0, 0.999)['valid'][:, :2].all()
    o_hi = KF.p2p_point_np(q, x, G, idx >= 0, 1.0 + 1e-9)
    assert not o_hi['valid'].any() and np.isnan(o_hi['point']).all()
    # a flat similarity (tau huge): the window mass is n_win / N (<= 25 / 196), so p2p_min_mass 0.5 invalidates it
    qf = KF.p2p_q_np(Xc, Kn, idx, 1e9)
    of = KF.p2p_point_np(qf, x, G, idx >= 0, 0.5)
    r, cc = np.divmod(of['idx'][0, 0], G)
    n_win = (min(r + 2, G - 1) - max(r - 2, 0) + 1) * (min(cc + 2, G - 1) - max(cc - 2, 0) + 1)
    assert np.allclose(of['mass'][:, 0], n_win / 196, atol=1e-6) and n_win <= 25 and not of['valid'].any()
    assert KF.p2p_point_np(qf, x, G, idx >= 0, 0.01)['valid'][:, :2].all()          # >= 9 / 196 everywhere
    # the tokens are unit-normalised (scaled inputs: the same distribution)
    assert np.allclose(KF.p2p_q_np(3.0 * Xc, 0.5 * Kn, idx, tau), q)


def test_p2p_q_np_is_one_row_of_the_similarity():
    """p2p_q_np on random tokens = an explicit softmax over the current patches of the cosine with the query patch / tau
    (no second softmax direction, no omega); every row sums to 1 (idx >= 0)."""
    g = np.random.default_rng(4)
    Xc, Xk = g.normal(size=(2, 196, 16)), g.normal(size=(3, 196, 16))
    idx = np.array([5, 190, -1])
    q = KF.p2p_q_np(Xc, Xk, idx, 0.05)
    for b in range(2):
        for c in (0, 1):
            k = Xk[c, idx[c]] / np.linalg.norm(Xk[c, idx[c]])
            s = (Xc[b] / np.linalg.norm(Xc[b], axis=-1, keepdims=True)) @ k / 0.05
            ref = np.exp(s - s.max()) / np.exp(s - s.max()).sum()
            assert np.allclose(q[b, c], ref)
    assert np.allclose(q[:, :2].sum(-1), 1.0) and not q[:, 2].any()


# ------------------------------------------------------------------------------------------------ plumbing
def test_trace_and_train_log_carry_the_v17_keys():
    assert TR.SERVO_POINT_RULES == KF.SERVO_POINT_RULES and 'p2p' in KF.SERVO_POINT_RULES
    assert {'servo_cos_far_p2p'} <= set(TR.V14_LOG_KEYS) and {'servo_pt_err_p2p'} <= set(TR.V14_ORACLE_LOG_KEYS)
    assert TR.V17_LOG_KEYS == ('ee_frame_valid_frac', 'ee_frame_shift_mean', 'ee_frame_shift_big_frac')
    assert TR.V17_ORACLE_LOG_KEYS == ('ee_frame_anchor_err', 'ee_frame_oracle_rows')
    assert TR.V17_TRACE_KEYS == ('ksp11_ee_frame_valid', 'ksp11_ee_frame_shift', 'ksp11_anchor_X', 'ksp11_anchor_P',
                                 'ksp11_anchor_kind', 'ksp11_ee_frame_applied')
    every = TR.V17_LOG_KEYS + TR.V17_ORACLE_LOG_KEYS
    old = (TR.V14_LOG_KEYS + TR.V14_ORACLE_LOG_KEYS + TR.V15_LOG_KEYS + TR.V15_ORACLE_LOG_KEYS + TR.V15_DELTA_LOG_KEYS)
    assert len(set(every)) == len(every) and not set(every) & set(old)
    rec = dict(ee_frame_valid_frac=0.9, ee_frame_shift_mean=0.04, ee_frame_shift_big_frac=0.2, ee_frame_anchor_err=0.01,
               ee_frame_oracle_rows=7, ee_frame_x=1.0, loss=1.0)
    cols = TR.train_log_rows([rec, dict(ee_frame_anchor_err=None, ee_frame_valid_frac=1.0)])
    assert set(cols) == set(every) and cols['ee_frame_valid_frac'] == [0.9, 1.0] and cols['ee_frame_anchor_err'] == [0.01]
    G = KF.type_index('grasp')
    rows = []
    for c in range(3):
        rows.append(dict(ksp11_gates=np.ones(2), ksp11_kind=np.array([G]), ksp11_chunk=np.array([0]),
                         ksp11_g=np.array([0.2]), ksp11_budget=False, ksp11_n_transit=1,
                         ksp11_ee_frame_valid=np.array([True, c == 1]),
                         ksp11_ee_frame_shift=np.array([[0.03, -0.04], [0.0, 0.0]], np.float32),
                         ksp11_anchor_X=np.array([[0.1, 0.2, 0.9], [NAN] * 3]), ksp11_anchor_P=np.zeros((2, 3)),
                         ksp11_anchor_kind=np.array([G, -1]), ksp11_ee_frame_applied=True))
    arr = TR.summarize_trace11([0, 1, 2], rows, 0)
    assert arr['ee_frame_shift'].shape == (3, 2) and arr['anchor_X'].shape == (3, 3) and arr['anchor_kind'].tolist() == [G] * 3
    s0 = TR.trace_summary11(arr)
    assert s0['ee_frame_valid_frac'] == 1.0 and np.isclose(s0['ee_frame_shift_mean'], 0.05, atol=1e-5)
    s1 = TR.trace_summary11(TR.summarize_trace11([0, 1, 2], rows, 1))
    assert np.isclose(s1['ee_frame_valid_frac'], 1 / 3, atol=1e-5) and s1['ee_frame_shift_mean'] == 0.0


def test_p2p_q_torch_source_is_the_numpy_formula():
    """Torch-free check of matcher.p2p_q (tests/test_ksp11_server.py runs the real one): its own source, ast-extracted
    and executed on a numpy stand-in of the torch calls, reproduces p2p_q_np on unit tokens (a -1 query -> a zero row);
    the source reads the tokens it is given (no omega, one softmax over the current patches)."""
    import __future__
    import ast
    import contextlib
    from pathlib import Path
    from types import SimpleNamespace as NS
    src = (Path(__file__).resolve().parents[1] / 'matcher.py').read_text()
    tree = ast.parse(src)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'p2p_q')
    seg = ast.get_source_segment(src, fn)
    assert 'torch.softmax(S, dim=-1)' in seg and 'omega' not in seg.split('"""')[-1]

    class T(np.ndarray):
        device = NS(type='cpu')

        def float(self):
            return np.asarray(self, np.float32).view(T)

        def long(self):
            return np.asarray(self, np.int64).view(T)

        def clamp_min(self, v):
            return np.maximum(np.asarray(self), v).view(T)

        def new_zeros(self, *s):
            return np.zeros(s).view(T)

    def t(a, dtype=None):
        return np.asarray(a, dtype).view(T)

    def softmax(x, dim):
        x = np.asarray(x, np.float64)
        e = np.exp(x - x.max(dim, keepdims=True))
        return t(e / e.sum(dim, keepdims=True))
    fake = NS(autocast=lambda device_type, enabled: contextlib.nullcontext(), softmax=softmax,
              as_tensor=lambda a, device=None: t(a), arange=lambda n, device=None: t(np.arange(n)),
              einsum=lambda s, *a: t(np.einsum(s, *[np.asarray(z) for z in a])),
              where=lambda c, a, b: t(np.where(np.asarray(c), np.asarray(a), np.asarray(b))),
              zeros_like=lambda a: t(np.zeros_like(np.asarray(a))), Tensor=T)
    ns = dict(torch=fake)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), 'matcher.py', 'exec',
                 flags=__future__.annotations.compiler_flag, dont_inherit=True), ns)
    g = np.random.default_rng(9)
    unit = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)              # noqa: E731
    Qn, Kn = unit(g.normal(size=(2, 196, 8))), unit(g.normal(size=(4, 196, 8)))
    idx = np.array([0, 195, -1, 77])
    got = np.asarray(ns['p2p_q'](t(Qn), t(Kn), idx, 0.05))
    assert got.shape == (2, 4, 196) and np.allclose(got, KF.p2p_q_np(Qn, Kn, idx, 0.05), atol=1e-5)
    assert not got[:, 2].any()
