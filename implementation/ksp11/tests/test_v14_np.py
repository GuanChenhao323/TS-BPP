"""v14 (brief M10, the metric servo) numpy twins (CPU, no torch): spatial.corr_to_px = the exact inverse of ee_coords
(round trips for the crop / frame sizes the encoder uses); spatial.backproject_plane = keyframes.backproject_np (the 2 x 2
system: project_ee of the back-projected point returns the pixel to 1e-6 on an oblique perspective camera, a synthetic
camera gives the expected point, the singular / behind / far / NaN rows are invalid with their reasons); the metric
servo's phi / direction by hand (caps, an invalid row, the target on the end effector), the rotation, the shift on the
servo dims only (xy = action dims 0-1, xyz = 0-2; rot6d 3-8 and the gripper 9 always 0; the normaliser's scale), the
loss on the servo dims over the valid rows (dims None = the v13 numbers), an end-to-end direction check, and the trace /
train-log plumbing of the v14 keys; servo_z_at (brief M11): the per-candidate point (event-step end effector of a
native candidate under 'event', the chunk's otherwise; refusals), why the event height removes the descent parallax,
and the training check of the block's ee_events against the labels. The torch twins are checked against these in
tests/test_ksp11_server.py (server)."""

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
