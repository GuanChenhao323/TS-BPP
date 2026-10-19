"""v11.2 (spec §2.10, brief M3) without torch: the end-effector pixel of the offset readout (spatial.project_ee against a
pinhole camera and against the label generator's own projection, spatial.ee_coords = the frame of the readout's m), the
constant camera file (tools/ksp11/labels.py camera / write_camera / read_camera, spatial.load_camera), the numpy twin of
the offset features (keyframes.offset_features_np), the label rows (DemoLabels.ee_px_at, data.query_ee_labels at the
stored frame of ksp11_corr_px) and the evaluation guard. The torch module (matcher.offset_features, the encoder, the
dropout hook) is checked against these in test_ksp11_server.py."""
import ast
import json
from pathlib import Path

import numpy as np
import pytest

from ksp11 import data as D
from ksp11 import eval as E
from ksp11 import keyframes as KF
from ksp11 import spatial as SP

LB = E.labels_module()                                                 # tools/ksp11/labels.py (pure numpy)
ROOT = Path(__file__).resolve().parents[3]


def pinhole(f=200.0, cx=128.0, cy=120.0, R=None, t=(0.0, 0.0, 2.0)):
    """P = K4 @ ext: world -> homogeneous pixel; ext = [R | t] (world -> camera), the optical axis = camera +z."""
    K = np.array([[f, 0.0, cx, 0.0], [0.0, f, cy, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    ext = np.eye(4)
    ext[:3, :3] = np.eye(3) if R is None else np.asarray(R, np.float64)
    ext[:3, 3] = t
    return K @ ext


def generator_project():
    """tools/ksp11/gen_k11_labels.project (the function that wrote the labels' ee_px), extracted from its source without
    importing the module (it edits sys.path at import)."""
    src = (ROOT / 'tools' / 'ksp11' / 'gen_k11_labels.py').read_text()
    tree = ast.parse(src)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'project')
    size = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == 'SIZE' for t in n.targets))
    ns = dict(np=np, SIZE=size)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), 'gen_k11_labels.py', 'exec'), ns)
    return ns['project']


# ------------------------------------------------------------------------------------------------ project_ee
def test_project_ee_pinhole_principal_point_and_directions():
    P = pinhole()
    on_axis = SP.project_ee([0.0, 0.0, 1.0], P)                         # camera z = 3 on the optical axis
    assert on_axis.shape == (2,) and np.allclose(on_axis, [128.0, 120.0])
    pts = np.array([[0.0, 0.0, 1.0], [0.3, 0.0, 1.0], [0.0, 0.3, 1.0], [0.3, 0.0, 4.0], [0.0, 0.0, -2.5],
                    [np.nan, 0.0, 1.0]])
    uv = SP.project_ee(pts, P)
    assert uv.shape == (6, 2) and uv.dtype == np.float64
    assert np.allclose(uv[1], [128.0 + 200.0 * 0.3 / 3.0, 120.0])        # to the right (+x) -> larger u, same v
    assert np.allclose(uv[2], [128.0, 120.0 + 200.0 * 0.3 / 3.0])        # +y -> larger v (row), same u
    assert 128.0 < uv[3, 0] < uv[1, 0]                                   # farther away -> closer to the centre
    assert np.isnan(uv[4]).all() and np.isnan(uv[5]).all()               # behind the camera / not finite -> NaN
    assert np.allclose(SP.project_ee(pts[:4], P[:3]), uv[:4])            # a (3, 4) projection: the same pixels
    assert SP.project_ee(pts.reshape(2, 3, 3), P).shape == (2, 3, 2)
    yaw = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])   # a rotated camera: world +x -> camera -z,
    assert np.allclose(SP.project_ee([1.0, 0.0, 0.0], pinhole(R=yaw)), [128.0, 120.0])   # so (1, 0, 0) is on the axis
    with pytest.raises(ValueError):
        SP.project_ee(np.zeros((4, 2)), P)                              # not (..., 3) positions
    with pytest.raises(ValueError):
        SP.project_ee(np.zeros((2, 3)), np.eye(3))                      # not a (4, 4) / (3, 4) camera


def test_project_ee_is_the_label_generators_projection():
    """The evaluation source (project_ee of the proprioceptive ee_pos with the constant camera) reproduces the training
    source (the labels' ee_px written by gen_k11_labels.project with the same matrix) wherever the point is visible."""
    project = generator_project()
    g = np.random.default_rng(0)
    P = pinhole(f=230.0, cx=128.0, cy=128.0, t=(0.05, -0.1, 1.6))
    pts = g.normal(0.0, 0.4, size=(200, 3))
    uv_gen, vis = project(P, pts)
    uv = SP.project_ee(pts, P)
    assert vis.any() and (~vis).any()
    assert np.allclose(uv[vis], uv_gen[vis], atol=1e-3)                  # the generator stores float32
    front = np.isfinite(uv).all(-1)
    assert np.array_equal(front, (np.c_[pts, np.ones(len(pts))] @ P.T)[:, 2] > 0)


# ------------------------------------------------------------------------------------------------ ee_coords
def test_ee_coords_is_the_frame_of_the_readouts_m():
    """x_n of an end-effector pixel = the normalised coordinates of the corr grid's patch centres (keyframes
    .patch_centres): the image centre -> (0.5, 0.5); floor(x_n G) = spatial.patch_of_pixel; outside the crop -> inside
    False (coordinates kept); NaN stays NaN; the same for 224 and 448."""
    xn, ins = SP.ee_coords([128.0, 128.0], 224)
    assert ins and np.allclose(xn, [0.5, 0.5])
    g = np.random.default_rng(1)
    px = g.uniform(10.0, 245.0, size=(40, 2))
    for ci in (224, 448):
        xn, ins = SP.ee_coords(px, ci)
        G = 14 if ci == 224 else 28
        idx, ins2 = SP.patch_of_pixel(px, ci)
        assert ins.all() and np.array_equal(ins, ins2)
        assert np.array_equal(np.floor(xn[:, 1] * G) * G + np.floor(xn[:, 0] * G), idx)
        xy, _ = SP.corr_coords_of_pixel(px, ci)
        assert np.allclose(xn * ci, xy)
    assert np.allclose(SP.ee_coords(px, 224)[0], SP.ee_coords(px, 448)[0])
    centres = SP.pixel_of_patch(np.arange(196), 224)                     # a pixel at a patch centre -> that centre
    assert np.allclose(SP.ee_coords(centres, 224)[0], KF.patch_centres(14), atol=1e-12)
    out = np.array([[2.0, 128.0], [255.0, 128.0], [np.nan, 4.0]])
    xn, ins = SP.ee_coords(out, 224)
    assert not ins.any() and xn[0, 0] < 0.0 and xn[1, 0] >= 1.0 and np.isnan(xn[2, 0])
    xn_full, ins_full = SP.ee_coords([[2.0, 128.0]], 224, crop_size=224)     # no crop (identity eval transform)
    assert ins_full.all() and np.allclose(xn_full, [[2.0 / 256.0, 0.5]])
    assert np.allclose(SP.ee_coords([[64.0, 64.0]], 224, src=128)[0], SP.ee_coords([[128.0, 128.0]], 224)[0])
    with pytest.raises(ValueError):
        SP.ee_coords(px, 336)


# ------------------------------------------------------------------------------------------------ camera files
def test_camera_file_round_trip_and_loud_failures(tmp_path):
    P = pinhole()
    f = LB.write_camera(tmp_path / 'cam.npz', P, 256, n_episodes=3, max_abs_dev=0.0, source_root='/labels')
    assert f == tmp_path / 'cam.npz' and f.is_file()
    for reader in (SP.load_camera, LB.read_camera):
        Q, size = reader(f)
        assert Q.dtype == np.float64 and np.array_equal(Q, P) and size == 256
    with np.load(f, allow_pickle=False) as z:                           # plain arrays only
        assert int(z['n_episodes']) == 3 and str(z['source_root']) == '/labels'
    np.savez(tmp_path / 'nosize.npz', cam_agentview=P)
    assert SP.load_camera(tmp_path / 'nosize.npz')[1] == SP.LABEL_FRAME == LB.IMAGE_SIZE
    assert SP.CAMERA_FIELD == LB.CAMERA_FIELD == 'cam_agentview'
    np.savez(tmp_path / 'other.npz', camera=P)
    np.savez(tmp_path / 'shape.npz', cam_agentview=P[:3])
    bad = P.copy()
    bad[0, 0] = np.nan
    np.savez(tmp_path / 'nan.npz', cam_agentview=bad)
    np.savez(tmp_path / 'size0.npz', cam_agentview=P, image_size=0)
    for reader in (SP.load_camera, LB.read_camera):
        with pytest.raises(FileNotFoundError, match='absent'):
            reader(tmp_path / 'absent.npz')
        for name, msg in (('other', 'cam_agentview'), ('shape', r'\(4, 4\)'), ('nan', 'finite'), ('size0', 'image_size')):
            with pytest.raises(ValueError, match=msg):
                reader(tmp_path / f'{name}.npz')
    with pytest.raises(ValueError):
        LB.write_camera(tmp_path / 'x.npz', P[:3])


def write_label_file(root, rel, cam, extra=None, T=6):
    """A minimal label npz (the k11-labels-1 fields) with camera matrix `cam` at root/rel."""
    p = Path(root) / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    fields = dict(obj_names=np.array(['bowl']), obj_pos=np.zeros((T, 1, 3), np.float32),
                  obj_px=np.full((T, 1, 2), 100.0, np.float32), ee_pos=np.zeros((T, 3), np.float32), **(extra or {}))
    if cam is not None:
        fields['cam_agentview'] = np.asarray(cam, np.float64)
    np.savez(p, **fields)
    return p


def test_labels_camera_command_constant_and_not_constant(tmp_path, capsys):
    root = tmp_path / 'chain_train'
    P = pinhole()
    for k in range(4):
        write_label_file(root, f'ep/{k:020d}.npz', P)
    write_label_file(root, 'ep/nocam.npz', None)
    (root / 'index.json').write_text(json.dumps(dict(image_size=256, episodes={
        f'task_a::demo_{k}': dict(file=f'{k:020d}.npz', task_uid='task_a') for k in range(4)})))
    out = tmp_path / 'cam_agentview.npz'
    assert LB.main(['camera', '--root', str(root), '--out', str(out)]) == 0
    text = capsys.readouterr().out
    assert 'CONSTANT' in text and 'NOT CONSTANT' not in text and '1 without' in text and 'wrote' in text
    Q, size = SP.load_camera(out)
    assert np.array_equal(Q, P) and size == 256                          # all equal: the common matrix exactly
    rep = LB.camera_report(root)
    assert (rep['n_files'], rep['n_camera'], rep['n_without'], rep['max_abs_dev'], rep['constant']) == (5, 4, 1, 0.0,
                                                                                                         True)
    assert rep['groups'][0]['n'] == 4 and rep['groups'][0]['tasks'] == ['task_a'] and rep['image_sizes'] == [256]
    # refuses to write inside the label root (labels.py check would count the file as an invalid label file)
    assert LB.main(['camera', '--root', str(root), '--out', str(root / 'cam.npz')]) == 1
    assert not (root / 'cam.npz').exists() and 'refusing' in capsys.readouterr().out
    # an earlier output under the root is skipped, not counted as an episode
    LB.write_camera(root / 'old_cam.npz', P, source_root=str(root))
    assert LB.camera_report(root)['n_skipped'] == 1 and LB.camera_report(root)['n_camera'] == 4
    # one task with another camera: NOT constant -> exit 1, nothing written; --force writes the mean
    P2 = P.copy()
    P2[0, 3] += 0.5
    write_label_file(root, 'ep/other_scene.npz', P2)
    out2 = tmp_path / 'cam2.npz'
    assert LB.main(['camera', '--root', str(root), '--out', str(out2)]) == 1
    assert not out2.exists() and 'NOT CONSTANT' in capsys.readouterr().out
    rep = LB.camera_report(root)
    assert len(rep['groups']) == 2 and not rep['constant'] and np.isclose(rep['max_abs_dev'], 0.5 * 4 / 5)
    assert LB.main(['camera', '--root', str(root), '--out', str(out2), '--force']) == 0
    assert np.allclose(SP.load_camera(out2)[0], (4 * P + P2) / 5)
    assert len(LB.camera_report(root, tol=1.0)['groups']) == 1                   # within a loose tolerance
    # no camera at all
    empty = tmp_path / 'empty'
    write_label_file(empty, 'a.npz', None)
    assert LB.main(['camera', '--root', str(empty), '--out', str(tmp_path / 'c3.npz')]) == 1
    with pytest.raises(FileNotFoundError):
        LB.camera_report(tmp_path / 'nope')


# ------------------------------------------------------------------------------------------------ offset features
def test_offset_features_np_fourier_of_the_offset_flag_and_zero_rows():
    g = np.random.default_rng(2)
    ms, mh = g.random((3, 5, 2)), g.random((3, 5, 2))
    e = g.random((3, 2))
    f = KF.offset_features_np(ms, mh, e, np.array([True, False, True]))
    assert KF.OFFSET_FEATURES == 2 * 32 + 2 + 1 and f.shape == (3, 5, KF.OFFSET_FEATURES)
    d = ms[0] - e[0]
    assert np.allclose(f[0, :, :32], KF.fourier2d_np(d)) and np.allclose(f[0, :, 32:64], KF.fourier2d_np(mh[0] - e[0]))
    assert np.allclose(f[0, :, 64:66], d) and np.array_equal(f[0, :, 66], np.ones(5))
    assert np.array_equal(f[1], np.zeros((5, KF.OFFSET_FEATURES)))      # invalid row: everything 0, the flag too
    # fourier2d_np: the table of the readout (= matcher.FOURIER_FREQS), [sin x; cos x; sin y; cos y]
    assert np.allclose(KF.FOURIER_FREQS, 0.5 * 16.0 ** (np.arange(8) / 7.0))
    z = KF.fourier2d_np(np.zeros(2))
    assert np.allclose(z, np.r_[np.zeros(8), np.ones(8), np.zeros(8), np.ones(8)])
    a = KF.fourier2d_np(np.array([0.25, -0.5]))
    assert np.isclose(a[0], np.sin(2 * np.pi * 0.5 * 0.25)) and np.isclose(a[16 + 8], np.cos(2 * np.pi * 0.5 * -0.5))
    # an offset in [-1, 1] is one-to-one through the lowest-frequency (sin, cos) pair
    t = np.linspace(-0.999, 0.999, 401)
    ang = np.arctan2(np.sin(np.pi * t), np.cos(np.pi * t))
    assert np.all(np.diff(ang) > 0)
    # the features depend on m - e only: the object and the end effector shifted together -> identical features;
    # the end effector moved -> different features (the servo quantity)
    delta = np.array([0.07, -0.03])
    assert np.allclose(KF.offset_features_np(ms + delta, mh + delta, e + delta), KF.offset_features_np(ms, mh, e))
    assert not np.allclose(KF.offset_features_np(ms, mh, e + delta), KF.offset_features_np(ms, mh, e))
    # no end effector (the wrist view) / a NaN one -> zeros; e_valid None = every finite e
    assert not KF.offset_features_np(ms, mh).any()
    e_nan = e.copy()
    e_nan[2] = np.nan
    f2 = KF.offset_features_np(ms, mh, e_nan)
    assert np.isfinite(f2).all() and not f2[2].any() and np.allclose(f2[:2], KF.offset_features_np(ms, mh, e)[:2])


# ------------------------------------------------------------------------------------------------ label rows
def ee_label_root(tmp_path, T=40):
    """Two demos with ee_px (u = 30 + t, v = 200 - t), the second without ee_vis (derived), a third without ee_px."""
    t = np.arange(T, dtype=np.float32)
    ee_px = np.stack([30.0 + t, 200.0 - t], -1).astype(np.float32)
    ee_vis = (t % 5 != 3)
    base = dict(obj_pos=np.zeros((T, 1, 3), np.float32), obj_px=np.full((T, 1, 2), 100.0, np.float32),
                ee_pos=np.zeros((T, 3), np.float32), obj_names=np.array(['bowl']))
    np.savez(tmp_path / 'task__demo_0.npz', ee_px=ee_px, ee_vis=ee_vis, cam_agentview=pinhole(),
             cam_agentview_K=np.eye(3), **base)
    px1 = ee_px.copy()
    px1[7] = [300.0, 10.0]                                               # outside the image: derived invisible
    np.savez(tmp_path / 'task__demo_1.npz', ee_px=px1, **base)
    np.savez(tmp_path / 'task__demo_2.npz', **base)
    np.savez(tmp_path / 'task__demo_3.npz', ee_px=ee_px[:5], **base)    # wrong shape: ignored with a warning
    return ee_px, ee_vis


def test_labels_ee_px_at_and_the_camera_alias(tmp_path):
    ee_px, ee_vis = ee_label_root(tmp_path)
    store = LB.LabelStore(tmp_path)
    d0 = store.load('task::demo_0')
    assert d0.ee_px.shape == (40, 2) and d0.ee_vis.dtype == bool
    assert np.array_equal(d0.camera, pinhole()) and d0.intrinsics.shape == (3, 3)    # cam_agentview(_K) aliases
    px, vis = d0.ee_px_at(10)
    assert px.dtype == np.float32 and px.shape == (2,) and bool(vis) and np.allclose(px, [40.0, 190.0])
    px, vis = d0.ee_px_at([3, 4, 8])
    assert vis.tolist() == [False, True, False] and np.isnan(px[[0, 2]]).all() and np.allclose(px[1], [34.0, 196.0])
    d1 = store.load('task::demo_1')
    assert d1.ee_vis is None and not d1.ee_px_at(7)[1] and np.isnan(d1.ee_px_at(7)[0]).all() and d1.ee_px_at(3)[1]
    d2 = store.load('task::demo_2')                                     # no ee_px in the file: NaN / False
    p2, v2 = d2.ee_px_at([0, 5])
    assert d2.ee_px is None and np.isnan(p2).all() and not v2.any() and p2.shape == (2, 2)
    demo, errors, warnings = LB.parse_npz(tmp_path / 'task__demo_3.npz')
    assert not errors and demo.ee_px is None and any('ee_px shape' in w for w in warnings)
    with pytest.raises(IndexError, match='T = 40'):
        d0.ee_px_at(40)


def test_query_ee_labels_values_and_failures(tmp_path):
    ee_px, ee_vis = ee_label_root(tmp_path)
    store = LB.LabelStore(tmp_path)
    uids = np.array(['task::demo_0', 'task::demo_1', 'task::demo_2'])
    lengths = np.array([40, 30])
    trip = np.array([[5, 0, 0], [38, 0, 0], [27, 1, 1], [2, 2, 0], [2, 0, 0]])
    px, vis = D.query_ee_labels(trip, uids, lengths, 1, store.load, None)
    assert px.shape == (5, 2) and px.dtype == np.float32 and vis.shape == (5,) and vis.dtype == bool
    # current frames min(t + 1, len - 1): 6, 39 (clamped), 28 (segment 1: length 30), 3, 3
    assert np.allclose(px[0], ee_px[6]) and vis[0] and np.allclose(px[1], ee_px[39]) and vis[1]
    assert np.allclose(px[2], ee_px[28]) and vis[2]                     # demo_1: derived visibility, inside
    assert not vis[3] and np.isnan(px[3]).all()                         # demo_2 has no ee_px
    assert not vis[4] and np.isnan(px[4]).all()                         # frame 3: ee_vis False (t % 5 == 3)
    # one step rule with the corr rows (query_label_step): logical min(t + offset, len - 1) -> the stored map
    shift = lambda u, f: np.asarray(f) + 1                               # noqa: E731 - a logical -> stored map
    assert [D.query_label_step(t, s, str(uids[ep]), lengths, 1, None) for t, ep, s in trip] == [6, 39, 28, 3, 3]
    assert [D.query_label_step(t, s, str(uids[ep]), lengths, 1, shift) for t, ep, s in trip] == [7, 40, 29, 4, 4]
    px2, vis2 = D.query_ee_labels(trip[:1], uids, lengths, 1, store.load, shift)
    assert np.allclose(px2[0], ee_px[7]) and vis2[0]
    with pytest.raises(IndexError, match='T = 40'):                      # the stored map beyond the label file
        D.query_ee_labels(np.array([[39, 0, 0]]), uids, lengths, 1, store.load, lambda u, f: np.asarray(f) + 1)
    with pytest.raises(FileNotFoundError):
        D.query_ee_labels(np.array([[1, 0, 0]]), np.array(['task::demo_9']), lengths, 0, store.load, None)
    e0, v0 = D.query_ee_labels(np.zeros((0, 3), np.int64), uids, lengths, 0, store.load, None)
    assert e0.shape == (0, 2) and v0.shape == (0,)


def test_the_evaluation_guard_refuses_the_ee_label_rows():
    E.assert_no_label_inputs({'obs': {}, 'metadata': {}})
    for key in ('ksp11_ee_px', 'ksp11_ee_vis', 'ksp11_corr_px'):
        with pytest.raises(AssertionError, match=key):
            E.assert_no_label_inputs({'metadata': {'nested': {key: 1}}})
