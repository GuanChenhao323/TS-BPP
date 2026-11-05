"""v14 (brief M10, the metric servo) numpy twins (CPU, no torch): spatial.corr_to_px = the exact inverse of ee_coords
(round trips for the crop / frame sizes the encoder uses); spatial.backproject_plane = keyframes.backproject_np (the 2 x 2
system: project_ee of the back-projected point returns the pixel to 1e-6 on an oblique perspective camera, a synthetic
camera gives the expected point, the singular / behind / far / NaN rows are invalid with their reasons); the metric
servo's phi / direction by hand (caps, an invalid row, the target on the end effector), the rotation, the shift on the
servo dims only (xy = action dims 0-1, xyz = 0-2; rot6d 3-8 and the gripper 9 always 0; the normaliser's scale), the
loss on the servo dims over the valid rows (dims None = the v13 numbers), an end-to-end direction check, and the trace /
train-log plumbing of the v14 keys; servo_z_at (brief M11): the per-candidate point (event-step end effector of a
native candidate under 'event', the chunk's otherwise; refusals), why the event height removes the descent parallax,
and the training check of the block's ee_events against the labels; servo_point (brief M12): the point rules of
corr_point_np by hand on a 4 x 4 grid (border clipping, the zero-mass fallback, the prior disc and its empty-disc
fallback), soft / hard = corr_stats_np, the windows against an explicit-loop reference, and matcher.corr_point's own
source run on a numpy stand-in. The torch twins are checked against these in tests/test_ksp11_server.py (server)."""

import math

import numpy as np
import pytest

from ksp11 import keyframes as KF
from ksp11 import spatial as SP
from ksp11 import trace as TR


def look_at_camera(eye, target, f=300.0, size=256):
    """An upright perspective camera like robosuite's agentview (u = column to the right, v = row DOWN): P = K4 [R | -R
    eye] with the optical axis eye -> target, image x = right, y = down; h_2 = the depth (> 0 in front)."""
    eye, target = np.asarray(eye, np.float64), np.asarray(target, np.float64)
    zc = (target - eye) / np.linalg.norm(target - eye)
    xc = np.cross(zc, [0.0, 0.0, 1.0])
    xc /= np.linalg.norm(xc)
    yc = np.cross(zc, xc)                                      # points down in the image (world -z side)
    R = np.stack([xc, yc, zc])
    K = np.array([[f, 0.0, size / 2.0, 0.0], [0.0, f, size / 2.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    E = np.eye(4)
    E[:3, :3], E[:3, 3] = R, -R @ eye
    return K @ E


AGENTVIEW = look_at_camera([1.0, 0.0, 1.6], [0.0, 0.0, 0.85])      # in front of the table, looking down at ~37 deg


def synthetic_camera(f=120.0, c=128.0, dz=12.0):
    """= the server tests' camera_npz: P = K4 [I | (0, 0, dz)] (the optical axis = world +z)."""
    K = np.array([[f, 0.0, c, 0.0], [0.0, f, c, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    E = np.eye(4)
    E[2, 3] = dz
    return K @ E


# ------------------------------------------------------------------------------------------------ geometry
@pytest.mark.parametrize('crop_size,src,model', [(212, 256, 224), (None, 256, 224), (224, 256, 224), (212, 128, 224),
                                                 (200, 512, 224)])
def test_corr_to_px_is_the_exact_inverse_of_ee_coords(crop_size, src, model):
    g = np.random.default_rng(1)
    m = g.uniform(0.0, 1.0, (50, 2))
    px = SP.corr_to_px(m, 224, crop_size=crop_size, src=src, model=model)
    back, inside = SP.ee_coords(px, 224, crop_size=crop_size, src=src, model=model)
    assert px.dtype == np.float64 and np.allclose(back, m, atol=1e-12) and inside.all()
    p = g.uniform(0.0, src, (50, 2))
    xn, _ = SP.ee_coords(p, 224, crop_size=crop_size, src=src, model=model)
    assert np.allclose(SP.corr_to_px(xn, 224, crop_size=crop_size, src=src, model=model), p, atol=1e-9)
    assert np.allclose(SP.corr_to_px(m, 448, crop_size=crop_size, src=src, model=model), px)   # the grid only names
    with pytest.raises(ValueError):
        SP.corr_to_px(m, 300)
    # the BPP numbers: crop 212 at offset 6 of 224, src 256 -> the crop's centre is the frame's centre
    assert np.allclose(SP.corr_to_px([0.5, 0.5], crop_size=212, src=256, model=224), [128.0, 128.0])
    assert np.allclose(SP.corr_to_px([0.0, 1.0], crop_size=212, src=256, model=224), [6 * 256 / 224, 218 * 256 / 224])


def test_backproject_returns_the_pixel_through_project_ee_on_an_oblique_camera():
    g = np.random.default_rng(2)
    px = g.uniform(10.0, 246.0, (400, 2))
    z = g.uniform(0.80, 1.10, 400)
    X, valid = SP.backproject_plane(px, z, AGENTVIEW)
    assert X.shape == (400, 3) and X.dtype == np.float64 and valid.all()
    assert np.allclose(SP.project_ee(X, AGENTVIEW), px, atol=1e-6) and np.array_equal(X[:, 2], z)
    # numpy twin == the spatial API (one function), (3, 4) cameras, broadcast scalar heights, any leading shape
    X2, v2, r2 = KF.backproject_np(px.reshape(20, 20, 2), z.reshape(20, 20), AGENTVIEW[:3], with_reason=True)
    assert np.allclose(X2.reshape(400, 3), X) and v2.all() and (r2 == 0).all() and KF.BP_REASONS[0] == 'ok'
    Xs, vs = SP.backproject_plane(px[:5], 0.9, AGENTVIEW)
    assert vs.all() and np.allclose(Xs[:, 2], 0.9)
    # a point ON the table projects and comes back where it was
    pts = np.stack([g.uniform(-0.3, 0.3, 30), g.uniform(-0.3, 0.3, 30), np.full(30, 0.9)], 1)
    Xp, vp = SP.backproject_plane(SP.project_ee(pts, AGENTVIEW), pts[:, 2], AGENTVIEW)
    assert vp.all() and np.allclose(Xp, pts, atol=1e-9)
    with pytest.raises(ValueError):
        SP.backproject_plane(px[:, :1], z, AGENTVIEW)
    with pytest.raises(ValueError):
        SP.backproject_plane(px, z, np.eye(3))


def test_backproject_on_the_synthetic_camera_gives_the_expected_point():
    """P = K4 [I | (0, 0, 12)]: u = 128 + 120 x / (z + 12) -> x = (u - 128) (z + 12) / 120 on the plane Z = z."""
    P = synthetic_camera()
    X, valid = SP.backproject_plane([[128.0 + 120 * 0.3 / 12.5, 128.0 - 120 * 0.2 / 12.5], [128.0, 128.0]], [0.5, -1.0],
                                    P)
    assert valid.all() and np.allclose(X, [[0.3, -0.2, 0.5], [0.0, 0.0, -1.0]], atol=1e-12)
    # the M8 affine test camera (third row [0, 0, 0, 1]: h_2 = 1): the table plane is recovered exactly
    A = np.array([[420.0, 150.0, 0.0, 128.0], [90.0, -120.0, -300.0, 398.0], [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]])
    pt = np.array([[0.12, -0.07, 0.9]])
    Xa, va = SP.backproject_plane(SP.project_ee(pt, A), 0.9, A)
    assert va.all() and np.allclose(Xa, pt, atol=1e-12)


def test_backproject_invalid_rows_singular_behind_far_and_nan():
    P = synthetic_camera()
    # behind: the plane Z = -20 is behind the camera at Z = -12 (h_2 = Z + 12 < 0)
    _, v, r = SP.backproject_plane([[140.0, 120.0]], [-20.0], P, with_reason=True)
    assert not v[0] and KF.BP_REASONS[int(r[0])] == 'behind'
    # singular: a camera looking along world +x, u = Z / (X + 5): a pixel with u = 0 has its ray parallel to Z = 0.5
    S = np.array([[0.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 5.0], [0.0, 0.0, 0.0, 1.0]])
    X, v, r = SP.backproject_plane([[0.0, 0.3], [0.1, 0.3]], [0.5, 0.5], S, with_reason=True)
    assert v.tolist() == [False, True] and KF.BP_REASONS[int(r[0])] == 'singular' and np.isnan(X[0]).all()
    assert np.allclose(SP.project_ee(X[1:], S), [[0.1, 0.3]], atol=1e-9)
    # far: more than 1.5 m (3-D) from the end effector; a non-finite pixel / height / end effector -> nan
    px = np.array([[128.0 + 120 * 0.3 / 12.5, 128.0], [128.0 + 120 * 0.3 / 12.5, 128.0], [np.nan, 1.0], [128.0, 128.0],
                   [128.0, 128.0]])
    ref = np.array([[0.0, 0.0, 0.5], [2.0, 0.0, 0.5], [0.0, 0.0, 0.5], [0.0, 0.0, 0.5], [np.nan, 0.0, 0.5]])
    X, v, r = SP.backproject_plane(px, [0.5, 0.5, 0.5, np.inf, 0.5], P, ref=ref, with_reason=True)
    assert [KF.BP_REASONS[int(c)] for c in r] == ['ok', 'far', 'nan', 'nan', 'nan'] and v.tolist() == [True] + [False] * 4
    assert np.isnan(X[1:]).all() and np.allclose(X[0], [0.3, 0.0, 0.5])
    X, v = SP.backproject_plane(px[:2], 0.5, P, ref=ref[:2], max_dist=2.0)              # the threshold is a parameter
    assert v.all()
    assert KF.SERVO14_MAX_DIST == 1.5 and KF.SERVO14_DET_EPS == 1e-9


# ------------------------------------------------------------------------------------------------ the metric servo
def test_servo_features_v14_by_hand():
    ee = np.array([[0.1, 0.2, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.3, 0.3, 0.9], [0.0, 0.0, 1.0]])
    X = np.array([[0.4, 0.2, 0.95], [0.0, -1.0, 1.8], [0.5, 0.0, 1.0], [0.3, 0.3, 0.9], [np.nan, 0.0, 1.0]])
    kap = np.array([0.7, 0.4, 0.9, 0.5, 0.8])
    valid = np.array([True, True, False, True, True])
    closed = np.array([False, True, True, False, False])
    phi, u, dist, dz = KF.servo_features_v14_np(X, ee, kap, valid, closed)
    assert phi.shape == (5, KF.SERVO14_PHI_DIM) == (5, 5)
    # row 0: 0.3 m along +x, 5 cm below
    assert np.allclose(dist[0], 0.3) and np.allclose(dz[0], -0.05)
    assert np.allclose(u[0], [0.3 / math.sqrt(0.09 + 1e-4), 0.0]) and np.allclose(phi[0], [0.3, -0.05, 0.7, 1.0, 0.0])
    # row 1: 1 m along -y, 0.8 m above -> both phi entries capped at 0.6; |u| -> 1
    assert np.allclose(dist[1], 1.0) and np.allclose(dz[1], 0.8) and np.allclose(phi[1], [0.6, 0.6, 0.4, 1.0, 1.0])
    assert np.allclose(u[1], [0.0, -1.0 / math.sqrt(1.0 + 1e-4)])
    # row 2 invalid, row 4 a NaN target: phi [0, 0, 0, 0, grip], u = 0, dist = dz = 0
    for b in (2, 4):
        assert np.allclose(phi[b], [0, 0, 0, 0, float(closed[b])]) and not u[b].any() and dist[b] == 0 and dz[b] == 0
    # row 3: the target on the end effector: u = 0 (bounded), dist = the safe norm 1e-6
    assert not u[3].any() and np.isclose(dist[3], 1e-6) and phi[3, 3] == 1.0
    assert np.all(np.linalg.norm(u, axis=1) < 1.0)
    p0 = KF.servo_features_v14_np(X, ee, kap, valid)[0]                                  # closed None = open
    assert not p0[:, 4].any() and np.allclose(p0[:, :4], phi[:, :4])


def test_servo_rotation_and_the_shift_on_the_servo_dims_only():
    u = np.array([[1.0, 0.0], [0.6, 0.8], [0.0, 0.0]])
    assert np.array_equal(KF.servo_rotate_np(u, 0.0), u)                                  # R(0) = I exactly
    assert np.allclose(KF.servo_rotate_np(u, math.pi / 2), [[0.0, 1.0], [-0.8, 0.6], [0.0, 0.0]])
    r = KF.servo_rotate_np(u, 0.3)
    assert np.allclose(np.linalg.norm(r, axis=1), np.linalg.norm(u, axis=1))
    scale = np.linspace(0.5, 1.4, 10)
    g = np.array([[2.0], [-1.0], [3.0]])
    s = KF.servo_shift_v14_np(g, r, scale, valid=[True, True, False], dims='xy')
    assert s.shape == (3, 10) and not s[:, 2:].any() and not s[2].any()                  # z, rot6d 3-8, gripper 9: 0
    assert np.allclose(s[:2, :2], g[:2] * r[:2] * scale[:2])
    gz = np.array([[2.0, 0.5], [-1.0, -0.2], [3.0, 1.0]])
    sz = KF.servo_shift_v14_np(gz, r, scale, valid=[True, True, True], dims='xyz')
    assert np.allclose(sz[:, :2], gz[:, :1] * r * scale[:2]) and np.allclose(sz[:, 2], gz[:, 1] * scale[2])
    assert not sz[:, 3:].any()
    assert np.allclose(KF.servo_shift_v14_np(g, r, None, dims='xy')[:, :2], g * r)        # no normaliser: scale 1
    assert KF.SERVO_DIMS == dict(xy=(0, 1), xyz=(0, 1, 2)) and KF.SERVO14_N_OUT == dict(xy=1, xyz=2)
    with pytest.raises(ValueError):
        KF.servo_shift_v14_np(gz, r, scale, dims='xy')                                    # n_out 2 under xy
    with pytest.raises(ValueError):
        KF.servo_shift_v14_np(g, r, scale, dims='z')


def test_servo_loss_on_the_servo_dims_over_the_valid_rows_and_v13_unchanged():
    g = np.random.default_rng(3)
    s, t = g.normal(size=(4, 10)), g.normal(size=(4, 10))
    valid = np.array([True, False, True, True])
    # dims None: the v13 numbers exactly (every dim, every row; gain over the valid rows)
    l, l0, lc, gain = KF.servo_loss_np(s, t, valid)
    assert np.isclose(l, ((s - t) ** 2).sum(-1).mean()) and np.isclose(l0, (t ** 2).sum(-1).mean())
    assert np.isclose(lc, ((t - t.mean(0)) ** 2).sum(-1).mean())
    # v14: dims 0-1 only, rows 0, 2, 3 only
    ok = valid
    l, l0, lc, _ = KF.servo_loss_np(s, t, valid, dims='xy')
    assert np.isclose(l, ((s[ok, :2] - t[ok, :2]) ** 2).sum(-1).mean())
    assert np.isclose(l0, (t[ok, :2] ** 2).sum(-1).mean())
    assert np.isclose(lc, ((t[ok, :2] - t[ok, :2].mean(0)) ** 2).sum(-1).mean()) and lc <= l0
    s2 = s.copy()
    s2[:, 2:] += 100.0                                                                  # other dims never count
    s2[1] += 100.0                                                                      # nor the invalid row
    assert np.isclose(KF.servo_loss_np(s2, t, valid, dims='xy')[0], l)
    assert np.isclose(KF.servo_loss_np(s, t, valid, dims=(0, 1))[0], l)
    lz = KF.servo_loss_np(s, t, valid, dims='xyz')[0]
    assert np.isclose(lz, ((s[ok, :3] - t[ok, :3]) ** 2).sum(-1).mean())
    tt = t.copy()
    assert KF.servo_loss_np(tt, t, valid, dims='xy')[0] == 0.0
    assert KF.servo_loss_np(s, t, np.zeros(4, bool), dims='xy') == (0.0, None, None, None)
    assert np.isclose(KF.servo_loss_np(s, t, None, dims='xy')[0], ((s[:, :2] - t[:, :2]) ** 2).sum(-1).mean())


def test_the_back_projected_direction_points_at_the_object():
    """End to end in numpy, the encoder's chain: the object's pixel (its projection) -> m = ee_coords (the corr frame) ->
    corr_to_px -> backproject_plane at the object's height -> u: the unit xy direction to the object exactly; a 2 cm
    height error (the prompt demo's end effector is not the object) still points within a few degrees at 30 cm."""
    g = np.random.default_rng(4)
    n = 40
    obj = np.stack([g.uniform(-0.2, 0.2, n), g.uniform(-0.2, 0.2, n), np.full(n, 0.9)], 1)
    ang = g.uniform(0, 2 * math.pi, n)
    ee = obj + np.stack([0.3 * np.cos(ang), 0.3 * np.sin(ang), np.full(n, 0.1)], 1)
    px = SP.project_ee(obj, AGENTVIEW)
    kw = dict(crop_size=212, src=256, model=224)
    m, inside = SP.ee_coords(px, 224, **kw)
    assert inside.all()
    X, valid = SP.backproject_plane(SP.corr_to_px(m, 224, **kw), obj[:, 2], AGENTVIEW, ref=ee)
    assert valid.all() and np.allclose(X, obj, atol=1e-9)
    phi, u, dist, dz = KF.servo_features_v14_np(X, ee, np.ones(n), valid, np.zeros(n, bool))
    want = (obj - ee)[:, :2] / np.linalg.norm((obj - ee)[:, :2], axis=1, keepdims=True)
    assert np.allclose(u / np.linalg.norm(u, axis=1, keepdims=True), want, atol=1e-9)
    assert np.allclose(dist, 0.3, atol=1e-6) and np.allclose(dz, -0.1) and np.allclose(phi[:, 0], 0.3, atol=1e-6)
    X2, _ = SP.backproject_plane(SP.corr_to_px(m, 224, **kw), obj[:, 2] + 0.02, AGENTVIEW)
    _, u2, _, _ = KF.servo_features_v14_np(X2, ee, np.ones(n), np.ones(n, bool))
    cos = (u2 * want).sum(1) / np.linalg.norm(u2, axis=1)
    assert cos.min() > 0.99


# ------------------------------------------------------------------------------------------------ servo_z_at (brief M11)
def _z_layout(n=8):
    """phase / k / rho of an n-chunk prompt with one transit run (chunks 2-3) - drives keyframes.candidates."""
    phase = np.zeros(n, np.int64)
    phase[2:4] = 1
    kk = np.zeros(n, np.int64)
    kk[4:] = 1
    return phase, kk, np.where(phase == 1, 0.5, 0.0)


def test_servo_z_at_points_event_vs_chunk():
    """keyframes.servo_cand_points (the policy's cand_pt): 'chunk' = prompt_ee[chunk] for every candidate (M10's rule bit
    for bit, ee_events never read); 'event' = the block's ee_events row of a native candidate (rows[c['event']]: the
    block row of its valid event, also with a gap in the valid mask) and prompt_ee[chunk] for the 1 Hz ones, the flag
    = is_native; under 'event' a native candidate without a finite row / without the field is a ValueError naming it
    (never a silent chunk height), a prompt without native candidates needs no field; an unknown z_at is refused."""
    n = 8
    phase, kk, rho = _z_layout(n)
    events = [(25, 'grasp'), (105, 'release')]                         # source chunks 1 and 5
    cands = KF.candidates(n, 20, phase, kk, rho, events, None, None, 0)
    native = np.asarray([c['is_native'] for c in cands])
    chunks = np.asarray([c['chunk'] for c in cands], np.int64)
    assert native.sum() == 2 and (~native).sum() >= 3
    g = np.random.default_rng(0)
    pe = g.normal(size=(n, 3))
    blk = KF.pack_events(events, np.zeros((2, 3, 4, 4)), np.zeros((2, 3, 4, 4)), seed=np.zeros(8, np.uint8),
                         ee_events=g.normal(size=(2, 3)))
    rows = np.flatnonzero(blk['valid'])
    assert KF.SERVO_Z_AT == ('chunk', 'event')
    for ev in (blk['ee_events'], None):
        pts, fe = KF.servo_cand_points(cands, pe, ev, rows, 'chunk')
        assert pts.dtype == np.float64 and np.array_equal(pts, pe[chunks]) and not fe.any()
    pts, fe = KF.servo_cand_points(cands, pe, blk['ee_events'], rows, 'event')
    assert np.array_equal(fe, native) and np.array_equal(pts[~native], pe[chunks[~native]])
    for j in np.flatnonzero(native):
        assert np.array_equal(pts[j], blk['ee_events'][rows[cands[j]['event']]].astype(np.float64))
    # a gap in the valid mask: event e -> block row rows[e]
    ee8 = np.full((KF.N_KF_MAX, 3), np.nan)
    ee8[0], ee8[2] = [0.1, 0.2, 0.3], [0.4, 0.5, 0.6]
    pts2, _ = KF.servo_cand_points(cands, pe, ee8, np.array([0, 2]), 'event')
    nat = [j for j in np.flatnonzero(native)]
    assert np.array_equal(pts2[nat[0]], ee8[0]) and np.array_equal(pts2[nat[1]], ee8[2])
    with pytest.raises(ValueError, match=r'native candidate \d+ \(release at source step 105'):
        KF.servo_cand_points(cands, pe, ee8, np.array([0, 1]), 'event')            # row 1 is NaN
    with pytest.raises(ValueError, match='no ee_events field'):
        KF.servo_cand_points(cands, pe, None, rows, 'event')
    flat = KF.candidates(n, 20, phase, kk, rho, [], None, None, 0)               # no native candidate
    p0, f0 = KF.servo_cand_points(flat, pe, None, np.zeros(0, np.int64), 'event')
    assert not f0.any() and np.array_equal(p0, pe[[c['chunk'] for c in flat]])
    with pytest.raises(ValueError, match='servo_z_at'):
        KF.servo_cand_points(cands, pe, None, rows, 'step')


def test_the_event_height_removes_the_descent_parallax():
    """Why servo_z_at event (K14_servo_geom.md: far cos 0.578 -> 0.667): the grasp happens a few steps into its chunk
    while the arm still descends, so the chunk-start end effector sits a few cm above the event's. Back-projecting the
    object's pixel at the EVENT height (= the grasp height, here the object's) recovers the object exactly; the chunk
    height pushes the point off along the viewing ray (oblique camera: several cm horizontally)."""
    g = np.random.default_rng(7)
    n = 20
    obj = np.stack([g.uniform(-0.2, 0.2, n), g.uniform(-0.2, 0.2, n), np.full(n, 0.9)], 1)
    px = SP.project_ee(obj, AGENTVIEW)
    z_event, z_chunk = obj[:, 2], obj[:, 2] + 0.04                       # 4 cm above at the chunk's first step
    X_ev, ok = SP.backproject_plane(px, z_event, AGENTVIEW)
    X_ch, ok2 = SP.backproject_plane(px, z_chunk, AGENTVIEW)
    assert ok.all() and ok2.all() and np.allclose(X_ev, obj, atol=1e-9)
    assert np.linalg.norm((X_ch - obj)[:, :2], axis=1).min() > 0.02


def test_ee_events_label_check():
    """keyframes.ee_events_label_err (the policy's training check under servo_z_at event): the max-norm difference over
    the rows where both are finite (None without one); > tol is a ValueError naming the event row, its step and both
    values; NaN rows (padding, unknown labels) are skipped; mismatched shapes are refused."""
    ee = np.full((KF.N_KF_MAX, 3), np.nan)
    ee[:3] = [[0.1, 0.2, 0.9], [0.3, -0.1, 0.95], [0.0, 0.0, 1.0]]
    steps = np.array([60, 150, 230] + [-1] * 5)
    assert KF.ee_events_label_err(ee, ee.copy(), steps) == 0.0
    lab = ee + 5e-4
    assert abs(KF.ee_events_label_err(ee, lab, steps) - 5e-4) < 1e-9
    lab[1, 2] += 0.01
    with pytest.raises(ValueError, match=r'event row 1 \(step 150; ee_pos \[0\.3, -0\.1, 0\.95\]'):
        KF.ee_events_label_err(ee, lab, steps)
    lab[1] = np.nan                                                     # unknown label row: skipped
    assert abs(KF.ee_events_label_err(ee, lab, steps) - 5e-4) < 1e-9
    assert KF.ee_events_label_err(np.full((8, 3), np.nan), lab, steps) is None
    with pytest.raises(ValueError, match='differ by'):
        KF.ee_events_label_err(ee, lab, steps, tol=1e-4)
    with pytest.raises(ValueError, match='ee_pos_events'):
        KF.ee_events_label_err(ee, lab[:3], steps)


# ------------------------------------------------------------------------------------------------ plumbing
def test_trace_and_train_log_carry_the_v14_keys():
    G, R_ = KF.type_index('grasp'), KF.type_index('release')
    rows = []
    for c in range(3):
        rows.append(dict(ksp11_gates=np.ones(2), ksp11_kind=np.array([G, R_]), ksp11_chunk=np.array([0, 3]),
                         ksp11_g=np.array([0.2, 0.2]), ksp11_budget=False, ksp11_n_transit=1,
                         ksp11_servo_shift=np.full((2, 10), 0.1 * (c + 1)),
                         ksp11_servo_target=np.array([[0.1, 0.2, 0.9], [np.nan] * 3]),
                         ksp11_servo_u=np.array([[0.6, 0.8], [0.0, 0.0]]), ksp11_servo_dist=np.array([0.2, np.nan]),
                         ksp11_servo_dz=np.array([-0.1, np.nan]), ksp11_servo_g=np.array([[0.5], [0.1 * c]]),
                         ksp11_servo_valid=np.array([True, c == 1]),
                         ksp11_servo_active=np.array([0, -1 if c == 2 else 1]),
                         ksp11_servo_closed=np.array([False, c > 0])))
    arr = TR.summarize_trace11([0, 1, 2], rows, 0)
    assert arr['servo_target'].shape == (3, 3) and arr['servo_u'].shape == (3, 2) and arr['servo_g'].shape == (3, 1)
    assert arr['servo_dist'].tolist() == pytest.approx([0.2] * 3) and arr['servo_valid'].tolist() == [True] * 3
    assert 'servo_phi' not in arr
    summ = TR.trace_summary11(TR.summarize_trace11([0, 1, 2], rows, 1))
    assert np.isclose(summ['servo_valid_frac'], 1 / 3, atol=1e-5) and summ['servo_dist_mean'] is None
    assert np.isclose(TR.trace_summary11(arr)['servo_dist_mean'], 0.2, atol=1e-5)
    keys = dict(l_servo=0.5, l_servo_zero=0.7, l_servo_const=0.6, servo14_W_norm=0.1, servo_theta_deg=-3.0,
                servo_shift_rms=0.01, servo_valid_frac=0.9, servo_closed_frac=0.5, servo_closed_cmd_agree=0.95,
                servo_dist_mean=0.12, servo_frac_far=0.4, servo_cos_far=0.7, servo_cos_near=0.2, servo_ratio_far=0.8,
                servo_g_far=1.1, servo_g_near=0.3, servo_kappa_mean=0.6, servo_weight=1.0)
    cols = TR.train_log_rows([keys, dict(servo_cos_far=None, servo_g_near=0.4, loss=1.0)])
    assert set(cols) == set(keys) and cols['servo_g_near'] == [0.3, 0.4] and cols['servo_cos_far'] == [0.7]
    assert set(keys) - {'servo_weight', 'l_servo', 'l_servo_zero', 'l_servo_const', 'servo_shift_rms',
                        'servo_closed_frac', 'servo_closed_cmd_agree'} <= set(TR.V14_LOG_KEYS)


# ------------------------------------------------------------------------------------------------ servo_point (brief M12)
def _q44():
    """(2, 4, 16) dual-softmax masses on a 4 x 4 grid (patch u = 4 r + c, centre ((c + 0.5) / 4, (r + 0.5) / 4)):
    candidate 0 two modes (argmax (1, 1) and a far mode at (3, 3)), 1 the argmax in the corner (0, 0) (border
    clipping), 2 all zero (kappa 0), 3 the global argmax (1, 1) plus a second mode around (3, 3) (the prior's)."""
    q = np.zeros((2, 4, 4, 4))
    q[:, 0, 1, 1], q[:, 0, 1, 2], q[:, 0, 2, 1], q[:, 0, 3, 3] = 0.30, 0.10, 0.05, 0.25
    q[:, 1, 0, 0], q[:, 1, 0, 1], q[:, 1, 2, 2], q[:, 1, 3, 0], q[:, 1, 0, 3] = 0.4, 0.1, 0.1, 0.2, 0.2
    q[:, 3, 1, 1], q[:, 3, 1, 2], q[:, 3, 3, 3], q[:, 3, 2, 3], q[:, 3, 2, 2] = 0.30, 0.05, 0.20, 0.10, 0.05
    return q.reshape(2, 4, 16)


def _x44(r, c):
    return np.array([(c + 0.5) / 4.0, (r + 0.5) / 4.0])


def test_corr_point_rules_on_a_hand_computed_4x4_grid():
    """keyframes.corr_point_np by hand on a 4 x 4 grid: soft = the global p-mean (pulled between the modes), hard = the
    argmax centre with p there, local3 / local5 = the p-weighted mean over the 3 x 3 / 5 x 5 window around the argmax
    (clipped at the borders: a corner argmax keeps 2 x 2 / 3 x 3 patches; the mass is the window's p), a zero-mass row
    (kappa 0) -> the argmax centre and mass 0 (no NaN), prior5 = local5 with the argmax AND the window inside the disc
    (the global argmax and the in-window patches outside the disc excluded), an empty disc (off-image / NaN prior) ->
    local5 with prior_ok False; the constants (rules, half-widths, SERVO_PRIOR_R = 3 patch spans of the 14 grid in the
    [0, 1]^2 corr coordinates)."""
    assert KF.SERVO_POINT_RULES == ('soft', 'hard', 'local3', 'local5', 'prior5', 'p2p')       # brief M15: + p2p
    assert KF.SERVO_POINT_K == dict(local3=1, local5=2, prior5=2, p2p=2) and KF.CORR_POINT_EPS == 1e-8
    assert KF.SERVO_PRIOR_R == 3 / 14 and abs(KF.SERVO_PRIOR_R - 0.2142857) < 1e-7 and KF.SERVO_WRONG_MODE_PATCHES == 2
    q, x = _q44(), KF.patch_centres(4)
    assert np.allclose(x[4 * 2 + 3], _x44(2, 3))                                    # x = column, y = row
    out = {r: KF.corr_point_np(q, x, 4, r, prior=np.full((2, 4, 2), np.nan) if r == 'prior5' else None)
           for r in KF.SERVO_POINT_RULES}
    for r, o in out.items():
        assert o['point'].shape == (2, 4, 2) and o['mass'].shape == (2, 4) and np.isfinite(o['point']).all(), r
        assert np.array_equal(o['point'][0], o['point'][1]), r
    P = {r: o['point'][0] for r, o in out.items()}
    M = {r: o['mass'][0] for r, o in out.items()}
    # candidate 0: kappa 0.7
    soft0 = (0.30 * _x44(1, 1) + 0.10 * _x44(1, 2) + 0.05 * _x44(2, 1) + 0.25 * _x44(3, 3)) / 0.70
    assert np.allclose(P['soft'][0], soft0) and np.allclose(soft0, [0.4125 / 0.7, 0.4 / 0.7]) and M['soft'][0] == 1.0
    assert np.allclose(P['hard'][0], [0.375, 0.375]) and np.isclose(M['hard'][0], 0.30 / 0.70)
    assert np.allclose(P['local3'][0], [0.19375 / 0.45, 0.18125 / 0.45]) and np.isclose(M['local3'][0], 0.45 / 0.70)
    assert np.allclose(P['local5'][0], soft0) and np.isclose(M['local5'][0], 1.0)  # a 5 x 5 window covers 4 x 4
    # candidate 1: the corner argmax (0, 0), kappa 1; (3, 0) / (0, 3) outside both windows
    assert np.allclose(P['hard'][1], [0.125, 0.125]) and np.isclose(M['hard'][1], 0.4)
    assert np.allclose(P['local3'][1], [0.175, 0.125]) and np.isclose(M['local3'][1], 0.5)        # rows / cols 0-1
    assert np.allclose(P['local5'][1], [0.25, 0.125 / 0.6]) and np.isclose(M['local5'][1], 0.6)   # rows / cols 0-2
    # candidate 2: kappa 0 -> soft 0 (corr_stats' m_soft), every window rule the argmax centre (patch 0) with mass 0
    assert np.allclose(P['soft'][2], 0.0) and M['soft'][2] == 1.0
    for r in ('hard', 'local3', 'local5', 'prior5'):
        assert np.allclose(P[r][2], [0.125, 0.125]) and M[r][2] == 0.0, r
    # empty discs (NaN priors): prior5 = local5 exactly, prior_ok False
    assert np.array_equal(out['prior5']['point'], out['local5']['point']) and not out['prior5']['prior_ok'].any()
    assert np.array_equal(out['prior5']['mass'], out['local5']['mass'])
    # prior5 with priors: row 0 candidate 3 at the second mode (3, 3), radius 0.3 -> the disc {(3, 3), (2, 3), (3, 2)}:
    # the global argmax (1, 1) is excluded from the argmax, (2, 2) - inside the 5 x 5 window - from the window
    pr = np.full((2, 4, 2), np.nan)
    pr[:, 0] = [5.0, 5.0]                                       # off-image: empty disc -> local5
    pr[0, 1] = _x44(0, 0)                                       # the disc {(0, 0), (0, 1), (1, 0)} around the argmax
    pr[0, 2] = _x44(0, 3)                                       # kappa 0: the disc's first patch (0, 2), mass 0
    pr[0, 3] = _x44(3, 3)
    pr[1, 3] = [0.875, np.inf]                                  # non-finite: empty disc
    o = KF.corr_point_np(q, x, 4, 'prior5', prior=pr, prior_r=0.3)
    assert o['prior_ok'].tolist() == [[False, True, True, True], [False, False, False, False]]
    assert np.allclose(o['point'][0, 3], [0.875, (0.20 * 0.875 + 0.10 * 0.625) / 0.30])
    assert np.isclose(o['mass'][0, 3], 0.30 / 0.70) and o['idx'][0, 3] == 15 and out['local5']['idx'][0, 3] == 5
    assert np.allclose(o['point'][0, 1], [0.175, 0.125]) and np.isclose(o['mass'][0, 1], 0.5)     # disc = 2 x 2 minus (1, 1)
    assert np.allclose(o['point'][0, 2], _x44(0, 2)) and o['mass'][0, 2] == 0.0 and o['idx'][0, 2] == 2
    lo5 = out['local5']
    for b, c in ((0, 0), (1, 0), (1, 1), (1, 2), (1, 3)):       # empty discs: local5 bit for bit
        assert np.array_equal(o['point'][b, c], lo5['point'][b, c]) and o['mass'][b, c] == lo5['mass'][b, c]
    # the default radius (3 / 14) and a (C, 2) prior broadcast over the rows
    o2 = KF.corr_point_np(q, x, 4, 'prior5', prior=pr[0])
    assert o2['prior_ok'][1].tolist() == o2['prior_ok'][0].tolist() == [False, True, True, True]
    assert np.allclose(o2['point'][:, 3], _x44(3, 3))           # 3 / 14 < 0.25: the disc is the patch itself
    with pytest.raises(ValueError, match='servo_point'):
        KF.corr_point_np(q, x, 4, 'local7')
    with pytest.raises(ValueError, match='prior5 needs'):
        KF.corr_point_np(q, x, 4, 'prior5')
    with pytest.raises(ValueError, match='grid'):
        KF.corr_point_np(q, x, 5, 'soft')
    with pytest.raises(ValueError, match='centres'):
        KF.corr_point_np(q, x[:-1], 4, 'soft')


def _brute_window(q, x, G, k, prior=None, r=None):
    """corr_point's window rules by explicit loops (the reference for random inputs)."""
    B, Cn, N = q.shape
    pt, ms = np.zeros((B, Cn, 2)), np.zeros((B, Cn))
    for b in range(B):
        for c in range(Cn):
            kap = q[b, c].sum()
            p = q[b, c] / max(kap, 1e-8)
            cand = list(range(N))
            if prior is not None and np.isfinite(prior[b, c]).all():
                disc = [u for u in range(N) if np.sum((x[u] - prior[b, c]) ** 2) <= r * r]
                cand = disc or cand
            best = max(cand, key=lambda u: (q[b, c, u], -u))   # the largest q, ties -> the first index
            win = [u for u in cand if abs(u // G - best // G) <= k and abs(u % G - best % G) <= k]
            m = sum(p[u] for u in win)
            if m > 1e-8:
                pt[b, c] = sum(p[u] * x[u] for u in win) / m
                ms[b, c] = m
            else:
                pt[b, c] = x[best]
    return pt, ms


def test_corr_point_soft_hard_are_corr_stats_and_the_windows_match_a_brute_force():
    """On random 14 x 14 masses: soft = corr_stats_np's m_soft (1e-6; in fact exactly the same formula) with mass 1,
    hard = its m_hard; local3 / local5 / prior5 = an explicit-loop reference (random priors inside, near the border,
    off-image and NaN; the default radius); every point inside the window's bounding box, every mass in [0, 1]."""
    g = np.random.default_rng(12)
    G = 14
    x = KF.patch_centres(G)
    q = g.random((3, 5, G * G)) ** 8 * g.random((3, 5, 1))
    q[0, 4] = 0.0                                                # one zero-mass row
    st = KF.corr_stats_np(q)
    soft = KF.corr_point_np(q, x, G, 'soft')
    assert np.allclose(soft['point'], st['m_soft'], atol=1e-6) and np.array_equal(soft['mass'], np.ones((3, 5)))
    hard = KF.corr_point_np(q, x, G, 'hard')
    assert np.array_equal(hard['point'], st['m_hard']) and np.allclose(hard['mass'], st['p'].max(-1))
    for rule in ('local3', 'local5'):
        o = KF.corr_point_np(q, x, G, rule)
        ref, mref = _brute_window(q, x, G, KF.SERVO_POINT_K[rule])
        assert np.allclose(o['point'], ref, atol=1e-12) and np.allclose(o['mass'], mref, atol=1e-12), rule
        assert ((o['mass'] >= 0) & (o['mass'] <= 1 + 1e-12)).all() and o['mass'][0, 4] == 0.0
        half = (KF.SERVO_POINT_K[rule] + 1e-9) / G
        assert (np.abs(o['point'] - x[o['idx']]) <= half).all()                         # inside the window
    pr = g.uniform(-0.1, 1.1, (3, 5, 2))
    pr[1, 1] = np.nan
    pr[2, 2] = [3.0, -2.0]
    for r in (None, 0.12, 0.4):
        o = KF.corr_point_np(q, x, G, 'prior5', prior=pr, prior_r=r)
        ref, mref = _brute_window(q, x, G, 2, pr, KF.SERVO_PRIOR_R if r is None else r)
        assert np.allclose(o['point'], ref, atol=1e-12) and np.allclose(o['mass'], mref, atol=1e-12), r
        assert not o['prior_ok'][1, 1] and not o['prior_ok'][2, 2]


def _fake_torch():
    """A numpy stand-in for the handful of torch calls matcher.corr_point makes (CPU, no torch): runs the torch twin's
    own source against corr_point_np."""
    import contextlib
    from types import SimpleNamespace as NS

    class T(np.ndarray):
        device = NS(type='cpu')

        def float(self):
            return np.asarray(self, np.float32).view(T)

        def detach(self):
            return self

        def to(self, dtype=None, device=None):
            return self if dtype is None else np.asarray(self, dtype).view(T)

        def clamp_min(self, v):
            return np.maximum(np.asarray(self), v).view(T)

        def gather(self, dim, idx):
            return np.take_along_axis(np.asarray(self), np.asarray(idx), dim).view(T)

        def expand(self, *shape):
            return np.broadcast_to(np.asarray(self), shape).view(T)

        def pow(self, e):
            return (np.asarray(self) ** e).view(T)

        def abs(self):
            return np.abs(np.asarray(self)).view(T)

        def le(self, v):
            return (np.asarray(self) <= v).view(T)

        def masked_fill(self, mask, v):
            return np.where(np.asarray(mask), v, np.asarray(self)).view(T)

    def t(a, dtype=None):
        return np.asarray(a, dtype).view(T)
    fake = NS(Tensor=T, float32=np.float32, float64=np.float64, bool=np.bool_,
              autocast=lambda device_type, enabled: contextlib.nullcontext(), no_grad=contextlib.nullcontext,
              einsum=lambda s, *a: t(np.einsum(s, *[np.asarray(z) for z in a])),
              where=lambda c, a, b: t(np.where(np.asarray(c), np.asarray(a), np.asarray(b))),
              zeros=lambda *s, dtype=None, device=None: t(np.zeros(s, dtype)),
              ones_like=lambda a: t(np.ones_like(np.asarray(a))), zeros_like=lambda a: t(np.zeros_like(np.asarray(a))),
              isfinite=lambda a: t(np.isfinite(np.asarray(a))), arange=lambda n, device=None: t(np.arange(n)),
              as_tensor=lambda a, device=None, dtype=None: t(a, dtype))
    return fake, t


def test_corr_point_torch_source_is_the_numpy_formulas():
    """Torch-free check of the torch twin (as far as CPU allows; tests/test_ksp11_server.py runs the real one):
    matcher.corr_point's own source (ast-extracted, executed on a numpy stand-in of the torch calls) reproduces
    corr_point_np for every rule on the hand grid and on random masses / priors; both read the same constants (rules,
    half-widths, prior radius, matcher.EPS = CORR_POINT_EPS) and the soft branch is corr_stats' einsum."""
    import __future__
    import ast
    from pathlib import Path
    src = (Path(__file__).resolve().parents[1] / 'matcher.py').read_text()
    tree = ast.parse(src)
    fns = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    eps = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
               and any(isinstance(t, ast.Name) and t.id == 'EPS' for t in n.targets))
    assert eps == KF.CORR_POINT_EPS
    seg = ast.get_source_segment(src, fns['corr_point'])
    stats = ast.get_source_segment(src, fns['corr_stats'])
    for s in ("KF.SERVO_POINT_RULES", "KF.SERVO_POINT_K[rule]", "KF.SERVO_PRIOR_R", "q / kappa.clamp_min(EPS)[..., None]"):
        assert s in seg, s
    assert "p = q / kappa.clamp_min(EPS)[..., None]" in stats and "torch.einsum('bcn,nd->bcd', p, x)" in stats
    assert "torch.einsum('bcn,nd->bcd', p, x)" in seg                     # soft: corr_stats' m_soft, the same ops
    fake, t = _fake_torch()
    ns = dict(torch=fake, KF=KF, EPS=eps, Dict=dict, Optional=None)
    code = compile(ast.Module(body=[fns['corr_point']], type_ignores=[]), 'matcher.py', 'exec',
                   flags=__future__.annotations.compiler_flag, dont_inherit=True)
    exec(code, ns)
    corr_point = ns['corr_point']
    g = np.random.default_rng(5)
    q14 = g.random((2, 4, 196)) ** 8
    q14[1, 0] = 0.0
    pr14 = g.uniform(-0.1, 1.1, (2, 4, 2))
    pr14[0, 1] = np.nan
    pr44 = np.full((2, 4, 2), np.nan)
    pr44[0, 3] = _x44(3, 3)
    for q, G, pr in ((_q44(), 4, pr44), (q14, 14, pr14)):
        x = KF.patch_centres(G)
        for rule in KF.SERVO_POINT_RULES:
            kw = dict(prior=pr, prior_r=0.3) if rule == 'prior5' else {}
            got = corr_point(t(q), t(x, np.float32), G, rule, **kw)
            want = KF.corr_point_np(q, x, G, rule, **kw)
            assert np.allclose(np.asarray(got['point']), want['point'], atol=1e-5), (rule, G)
            assert np.allclose(np.asarray(got['mass']), want['mass'], atol=1e-5), (rule, G)
            assert np.array_equal(np.asarray(got['idx']), want['idx']), (rule, G)
            assert np.array_equal(np.asarray(got['prior_ok']), want['prior_ok']), (rule, G)
    with pytest.raises(ValueError, match='servo_point'):
        corr_point(t(q14), t(KF.patch_centres(14)), 14, 'local7')


def test_train_log_carries_the_point_rule_and_oracle_keys():
    """brief M12 plumbing: trace.SERVO_POINT_RULES = keyframes'; V14_LOG_KEYS gains servo_cos_far_<rule> for every rule,
    servo_pt_mass_mean and servo_prior_frac (present on every v14 log step with the target, as servo_cos_far); the
    label-only oracle keys are their own tuple V14_ORACLE_LOG_KEYS (servo_cos_far_oracle, servo_pt_err_<rule>,
    servo_wrong_mode_frac, servo_oracle_rows) and train_log_rows collects both (None skipped)."""
    assert TR.SERVO_POINT_RULES == KF.SERVO_POINT_RULES
    new = {f'servo_cos_far_{r}' for r in KF.SERVO_POINT_RULES} | {'servo_pt_mass_mean', 'servo_prior_frac'}
    assert new <= set(TR.V14_LOG_KEYS) and len(TR.V14_LOG_KEYS) == len(set(TR.V14_LOG_KEYS)) == 12 + len(new)
    oracle = {'servo_cos_far_oracle', 'servo_wrong_mode_frac', 'servo_oracle_rows'} | \
        {f'servo_pt_err_{r}' for r in KF.SERVO_POINT_RULES}
    assert set(TR.V14_ORACLE_LOG_KEYS) == oracle and not oracle & set(TR.V14_LOG_KEYS)
    rec = dict(servo_cos_far=0.45, servo_cos_far_soft=0.45, servo_cos_far_local5=0.55, servo_cos_far_oracle=0.61,
               servo_pt_err_soft=0.04, servo_pt_err_hard=None, servo_wrong_mode_frac=0.2, servo_oracle_rows=40,
               servo_pt_mass_mean=1.0, servo_prior_frac=0.9, loss=1.0)
    cols = TR.train_log_rows([rec, dict(servo_cos_far_local5=0.6)])
    assert set(cols) == set(rec) - {'loss', 'servo_pt_err_hard'} and cols['servo_cos_far_local5'] == [0.55, 0.6]
    assert cols['servo_oracle_rows'] == [40.0]
