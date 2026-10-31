"""tools/ksp11/servo_feasibility.py (brief M8, the v13 servo feasibility study) on a synthetic label + canonical set.

The synthetic demos: three objects on a table (z = 0.9), the end effector approaches object 0 on a straight line with
actions = unit direction (1 cm / step), a one-step grasp, a straight carry to a destination, a one-step release, the
same for object 1, a few idle steps; a fake AFFINE oblique camera (pixel = A [x, y, z] + b, invertible on the table
plane). Labels in the gen_k11_labels.py layout (index.json + ep/<sha1>.npz); canonical files with data/<demo>/actions
and data/<demo>/obs/gripper_states - real HDF5 when h5py is installed (the server), else an npz with the same group
paths read through a substituted servo_feasibility.open_hdf5 (this CPU container has no h5py)."""
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from ksp11 import keyframes as KF
from ksp11 import spatial as SP

ROOT = Path(__file__).resolve().parents[3]
SF_FILE = ROOT / 'tools' / 'ksp11' / 'servo_feasibility.py'


def _load_tool():
    name = 'ksp11_servo_feasibility'
    mod = sys.modules.get(name)
    if mod is None:
        spec = importlib.util.spec_from_file_location(name, SF_FILE)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return mod


SF = _load_tool()
LB = SF.labels_module()
try:
    import h5py
except ImportError:                                  # the CPU container: canonical files as npz
    h5py = None

Z0 = 0.9
NAMES = ('bowl', 'plate', 'mug')
CAM = np.array([[420.0, 150.0, 0.0, 128.0],          # u = 420 x + 150 y + 128
                [90.0, -120.0, -300.0, 398.0],       # v = 90 x - 120 y - 300 z + 398 (the oblique fold of the height;
                [0.0, 0.0, 0.0, 1.0],                # the table plane foreshortened: singular values 448 / 142 px/m)
                [0.0, 0.0, 0.0, 1.0]])
REPO_NAME = 'synth/libero_synth_hdf5'
VIEW = 'demonstration_data/synth_view'


# ------------------------------------------------------------------------------------------------ synthetic set
def synth_demo(seed, step_m=0.01, idle=5):
    """One demo (dict of arrays + the true story): carry object 0 to dst[0], then object 1 to dst[1]."""
    rng = np.random.default_rng(seed)

    def d(a, b):
        return float(np.linalg.norm(np.asarray(a) - np.asarray(b)))
    while True:
        objs = rng.uniform(-0.18, 0.18, (3, 2))
        dst = rng.uniform(-0.18, 0.18, (2, 2))
        start = rng.uniform(-0.18, 0.18, 2)
        if (min(d(objs[i], objs[j]) for i in range(3) for j in range(i + 1, 3)) >= 0.06
                and d(start, objs[0]) >= 0.1 and d(objs[0], dst[0]) >= 0.1 and d(dst[0], objs[1]) >= 0.1
                and d(objs[1], dst[1]) >= 0.1 and min(d(dst[0], objs[1]), d(dst[0], objs[2])) >= 0.06
                and min(d(dst[1], dst[0]), d(dst[1], objs[2])) >= 0.06):
            break
    st = dict(ee=np.array([start[0], start[1], Z0]), width=0.08, held=None,
              P=np.concatenate([objs, np.full((3, 1), Z0)], 1))
    ee_f, w_f, p_f, acts = [], [], [], []

    def step(vxy, grip, w_next):
        ee_f.append(st['ee'].copy())
        w_f.append(st['width'])
        p_f.append(st['P'].copy())
        a = np.zeros(7)
        a[:2], a[6] = vxy, grip
        acts.append(a)
        st['ee'] = st['ee'] + step_m * np.array([vxy[0], vxy[1], 0.0])
        if st['held'] is not None:
            st['P'][st['held']] = st['ee']
        st['width'] = w_next

    def move_to(target, grip):
        while True:
            dxy = np.asarray(target) - st['ee'][:2]
            n = float(np.linalg.norm(dxy))
            if n < 1e-12:
                return
            step(dxy / n if n > step_m else dxy / step_m, grip, st['width'])
    story = []
    for o in (0, 1):
        move_to(st['P'][o, :2], -1.0)
        g = len(acts)
        step(np.zeros(2), 1.0, 0.01)                   # grasp: the width is 0.01 from the next frame on
        st['held'] = o
        move_to(dst[o], 1.0)
        r = len(acts)
        step(np.zeros(2), -1.0, 0.08)                  # release
        st['held'] = None
        story.append(dict(obj=o, g=g, r=r, origin=np.array([*objs[o], Z0]), dst=np.array([*dst[o], Z0])))
    for _ in range(idle):
        step(np.zeros(2), -1.0, 0.08)
    w = np.asarray(w_f)
    return dict(actions=np.asarray(acts), ee_pos=np.asarray(ee_f), width=w, obj_pos=np.asarray(p_f),
                gripper_states=np.stack([w / 2.0, -w / 2.0], 1), story=story)


def label_arrays(demo, *, with_ee_px=True):
    px = SP.project_ee(demo['obj_pos'], CAM).astype(np.float32)
    epx = SP.project_ee(demo['ee_pos'], CAM).astype(np.float32)

    def inside(p):
        return np.isfinite(p).all(-1) & (p >= 0).all(-1) & (p < 256).all(-1)
    out = dict(obj_names=np.array(NAMES), obj_pos=demo['obj_pos'].astype(np.float32), obj_px=px, obj_vis=inside(px),
               ee_pos=demo['ee_pos'].astype(np.float32), cam_agentview=CAM)
    if with_ee_px:
        out.update(ee_px=epx, ee_vis=inside(epx))
    return out


def write_canonical(path, demos):
    """data/<key>/actions + data/<key>/obs/gripper_states: HDF5 with h5py, else an npz with the same paths."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for key, dm in demos.items():
        arrays[f'data/{key}/actions'] = dm['actions'].astype(np.float32)
        arrays[f'data/{key}/obs/gripper_states'] = dm['gripper_states'].astype(np.float32)
    if h5py is not None:
        with h5py.File(path, 'w') as f:
            for k, v in arrays.items():
                f.create_dataset(k, data=v)
    else:
        with open(path, 'wb') as f:                      # keep the .hdf5 name (np.savez would append .npz)
            np.savez(f, **arrays)


def task_uid(i):
    return f'{REPO_NAME}::{VIEW}/task_{i:02d}_demo.hdf5'


def write_set(root, n_tasks=10, n_demos=6, *, seed=0, recorded_root=None, no_ee_px=()):
    """Labels at root/labels (index.json + ep/), canonical files at root/canonical/libero_synth_hdf5/... The index's
    `hdf5` is the real path, or the same relative path under recorded_root (a canonical root that moved)."""
    lab, can = Path(root) / 'labels', Path(root) / 'canonical'
    (lab / 'ep').mkdir(parents=True, exist_ok=True)
    index = dict(schema='k11-labels-1', image_size=256, episodes={}, failures={})
    truth = {}
    for i in range(n_tasks):
        rel = Path(REPO_NAME.split('/')[-1]) / VIEW / f'task_{i:02d}_demo.hdf5'
        demos = {f'demo_{j}': synth_demo(seed * 1000 + i * 100 + j) for j in range(n_demos)}
        write_canonical(can / rel, demos)
        for key, dm in demos.items():
            uid = f'{task_uid(i)}::{key}'
            fname = hashlib.sha1(uid.encode()).hexdigest()[:20] + '.npz'
            np.savez_compressed(lab / 'ep' / fname, **label_arrays(dm, with_ee_px=uid not in no_ee_px))
            rec = (can / rel) if recorded_root is None else Path(recorded_root) / rel
            index['episodes'][uid] = dict(file=fname, task_uid=task_uid(i), demo_key=key, role='train',
                                          T=len(dm['actions']), object_names=list(NAMES), hdf5=str(rec))
            truth[uid] = dm
    (lab / 'index.json').write_text(json.dumps(index, indent=1))
    return lab, can, truth


@pytest.fixture
def canonical_io(monkeypatch):
    """'hdf5' (h5py: the tool's own reader) or 'npz' (the tool's opener replaced by np.load)."""
    if h5py is not None:
        return 'hdf5'
    monkeypatch.setattr(SF, 'open_hdf5', lambda p: np.load(p))
    return 'npz'


@pytest.fixture(scope='module')
def study(tmp_path_factory):
    """The synthetic set with H = 1, stride 1 (target = the step's own action) and every model at the brief's MLP
    settings (2 000 steps, batch 1 024, seed 0)."""
    lab, can, truth = write_set(tmp_path_factory.mktemp('servo_set'))
    with pytest.MonkeyPatch.context() as mp:
        if h5py is None:
            mp.setattr(SF, 'open_hdf5', lambda p: np.load(p))
        ds, rep = SF.collect(lab, can, horizon=1, stride=1, log=lambda *a: None)
    ev = SF.evaluate(ds, log=lambda *a: None)
    return dict(ds=ds, rep=rep, ev=ev, truth=truth)


# ------------------------------------------------------------------------------------------------ pure rules
def test_chunk_mean_targets_average_and_pad_with_the_last_action():
    A = np.arange(10, dtype=np.float64).reshape(5, 2)              # rows [0 1] [2 3] [4 5] [6 7] [8 9]
    y = SF.chunk_mean_targets(A, [0, 3, 4], 3)
    assert y.shape == (3, 2)
    assert np.allclose(y[0], [2.0, 3.0])                            # mean of rows 0..2
    assert np.allclose(y[1], [(6 + 8 + 8) / 3, (7 + 9 + 9) / 3])     # rows 3, 4, 4 (the last action repeats)
    assert np.allclose(y[2], [8.0, 9.0])
    assert np.allclose(SF.chunk_mean_targets(A, [2], 1), A[2])
    with pytest.raises(ValueError):
        SF.chunk_mean_targets(A, [0], 0)


def test_holds_and_active_key_state_rules():
    ev = [(10, 'grasp'), (30, 'release'), (50, 'grasp'), (70, 'release'), (90, 'grasp')]
    holds = SF.holds_from_events(ev, 100)
    assert holds == [(10, 30), (50, 70), (90, 100)]                 # a trailing grasp holds to T
    assert SF.holds_from_events([(5, 'release'), (10, 'grasp')], 20) == [(10, 20)]
    t = np.array([0, 10, 12, 20, 29, 30, 31, 40, 50, 60, 70, 80, 95, 99, 5])
    closed = np.array([0, 0, 1, 1, 1, 1, 1, 0, 0, 1, 1, 0, 1, 1, 1], bool)
    k = SF.active_holds(t, closed, holds)
    # open before / at the grasp onset -> that hold's object; closed inside [g, r) -> its destination; closed at / after
    # the release onset (re-opening) -> none; open after a release -> the next hold; closed before any grasp -> none
    assert k.tolist() == [0, 0, 0, 0, 0, -1, -1, 1, 1, 1, -1, 2, 2, 2, -1]
    assert SF.active_holds(t, closed, []).tolist() == [-1] * len(t)
    assert SF.active_holds([12], [False], holds).tolist() == [0]    # open inside a hold (a wide object): its object
    assert SF.active_holds([100], [False], [(10, 30)]).tolist() == [-1]   # open after the last release: none


def test_features_layout_and_zero_offset():
    d_pix = np.array([[0.3, -0.4], [0.0, 0.0]])
    d_world = np.array([[0.0, 0.06, 0.08], [0.0, 0.0, 0.0]])
    phi = SF.features(d_pix, d_world, [True, False])
    assert phi['pix'].shape == (2, 6) and phi['world'].shape == (2, 5) and phi['world_xy'].shape == (2, 6)
    assert np.allclose(phi['pix'][0], [0.6, -0.8, 0.5, 1.0, 1.0, 1.0])     # [D/|D|, |D|, kappa 1, valid 1, closed]
    assert np.allclose(phi['world'][0], [0.0, 0.6, 0.8, 0.1, 1.0])
    assert np.allclose(phi['world_xy'][0], [0.0, 1.0, 0.06, 1.0, 1.0, 1.0])
    assert np.allclose(phi['pix'][1], [0, 0, 0, 1, 1, 0]) and np.allclose(phi['world'][1], 0.0)   # a zero offset
    assert SF.FEATURE_NAMES['pix'] == ['ux', 'uy', 'norm', 'kappa', 'valid', 'grip_closed']


def test_score_conventions_r2_cosine_and_bins():
    Y = np.array([[1.0, 0.0, 2.0], [0.0, 1.0, 2.0], [-1.0, 0.0, 2.0], [0.0, -1.0, 2.0]])
    std = np.array([2.0, 2.0, 1.0])
    closed = np.array([False, False, True, True])
    dist = np.array([0.01, 0.07, 0.2, 0.2])
    moved = np.array([False, False, True, False])
    zero = SF.score(np.zeros_like(Y), Y, std, closed, dist, moved, cos_min_norm=0.05)
    assert zero['r2'][2] is None and zero['r2'][0] == pytest.approx(0.0)    # a constant dim has no R^2
    assert zero['mse'][2] == pytest.approx(4.0) and zero['r2_xy'] == pytest.approx(0.0)
    assert zero['cos']['all']['all'] == dict(mean=0.0, n=4)                  # a zero prediction has cosine 0
    P = Y.copy()
    P[1, :2] = [0.0, 3.0]                                                     # right direction, wrong length
    P[3, :2] = [0.0, 1.0]                                                     # the opposite direction
    s = SF.score(P, Y, std, closed, dist, moved)
    assert s['cos']['all']['all']['mean'] == pytest.approx(0.5)              # (1 + 1 + 1 - 1) / 4
    assert s['cos']['open']['<5cm'] == dict(mean=1.0, n=1) and s['cos']['open']['5-10cm']['n'] == 1
    assert s['cos']['closed']['>10cm'] == dict(mean=0.0, n=2) and s['cos']['closed_moved']['all'] == dict(mean=1.0, n=1)
    assert s['by_phase']['open']['n'] == 2 and s['r2_overall'] < 1.0
    assert SF.dist_bin([0.0, 0.0499, 0.05, 0.0999, 0.1, 1.0]).tolist() == [0, 0, 1, 1, 2, 2]


def test_task_split_is_a_deterministic_hash_split_by_task():
    tasks = [task_uid(i) for i in range(10)]
    ho = SF.split_tasks(tasks + tasks[:3], 0.2, 0)                           # duplicates (demos) count once
    assert len(ho) == 2 and set(ho) <= set(tasks) and ho == sorted(ho)
    assert SF.split_tasks(list(reversed(tasks)), 0.2, 0) == ho               # order-free
    order = sorted(tasks, key=lambda u: hashlib.sha1(f'0:{u}'.encode()).hexdigest())
    assert ho == sorted(order[:2])
    others = {tuple(SF.split_tasks(tasks, 0.2, s)) for s in range(1, 6)}
    assert len(others | {tuple(ho)}) > 1                                     # the seed changes the split
    assert len(SF.split_tasks(tasks[:3], 0.2, 0)) == 1 and len(SF.split_tasks(tasks[:2], 0.9, 0)) == 1
    for bad in (dict(frac=0.0), dict(frac=1.0)):
        with pytest.raises(ValueError):
            SF.split_tasks(tasks, bad['frac'], 0)
    with pytest.raises(ValueError):
        SF.split_tasks(tasks[:1], 0.2, 0)


def test_select_episodes_round_robin_keeps_both_splits():
    eps = [(f'{task_uid(i)}::demo_{j}', task_uid(i)) for i in range(5) for j in range(4)]
    assert len(SF.select_episodes(eps, None)) == 20
    assert SF.select_episodes(eps, 50) == sorted(eps, key=lambda e: (e[1], e[0]))           # N >= all: every demo
    ho = {task_uid(4)}
    sel = SF.select_episodes(eps, 6, ho)
    assert len(sel) == 6 and sum(t in ho for _, t in sel) == 1               # round(6 x 4 / 20) = 1 held-out demo
    assert len({t for _, t in sel if t not in ho}) == 4                      # round-robin: every training task
    assert all(u.endswith('demo_0') or u.endswith('demo_1') for u, _ in sel)
    sel2 = SF.select_episodes(eps, 2, ho)
    assert sum(t in ho for _, t in sel2) == 1 and len(sel2) == 2             # both splits even for a tiny smoke run


def test_resolve_hdf5_recorded_rerooted_and_task_uid_rules(tmp_path):
    can = tmp_path / 'canonical'
    rel = Path('libero_synth_hdf5') / VIEW / 'task_00_demo.hdf5'
    (can / rel).parent.mkdir(parents=True)
    (can / rel).write_bytes(b'x')
    uid = f'{task_uid(0)}::demo_3'
    p, key = SF.resolve_hdf5(uid, dict(hdf5=str(can / rel), demo_key='demo_3'), can)
    assert p == can / rel and key == 'demo_3'
    p, _ = SF.resolve_hdf5(uid, dict(hdf5=str(can / rel), demo_key='demo_3'))                 # no root: as recorded
    assert p == can / rel
    moved = f'/data/old_mount/ts_bpp/data/canonical/{rel.as_posix()}'                        # the root moved
    p, key = SF.resolve_hdf5(uid, dict(hdf5=moved, demo_key='demo_3'), can)
    assert p == can / rel and key == 'demo_3'
    p, key = SF.resolve_hdf5(uid, {}, can)                                                    # from the task uid
    assert p == can / rel and key == 'demo_3'
    with pytest.raises(FileNotFoundError, match='demo_3'):
        SF.resolve_hdf5(uid, dict(hdf5=moved), tmp_path / 'elsewhere')
    with pytest.raises(FileNotFoundError):
        SF.resolve_hdf5(uid, dict(hdf5=moved))                                                # no root: must exist


# ------------------------------------------------------------------------------------------------ one demo
def test_synthetic_demo_open_steps_point_at_the_object_closed_steps_at_the_destination(tmp_path):
    dm = synth_demo(7)
    np.savez(tmp_path / 'd.npz', **label_arrays(dm))
    lab = LB.read_file(tmp_path / 'd.npz', 'task::demo_7')
    s0, s1 = dm['story']
    assert KF.gripper_event_steps(KF.gripper_width(dm['gripper_states']), 0.01, rule='v11_1') == [
        (s0['g'], 'grasp'), (s0['r'], 'release'), (s1['g'], 'grasp'), (s1['r'], 'release')]
    rows, skips, info = SF.demo_rows(lab, dm['actions'], dm['gripper_states'], horizon=1, stride=1)
    assert [(h['g'], h['r'], h['obj'], h['moved']) for h in info['holds']] == [
        (s0['g'], s0['r'], 0, True), (s1['g'], s1['r'], 1, True)]
    T = len(dm['actions'])
    assert skips['closed_no_hold'] == 2                                       # the two release frames (re-opening)
    assert skips['open_no_next_grasp'] == T - 1 - s1['r']                     # after the last release
    assert rows['t'].tolist() == [t for t in range(T) if t not in (s0['r'], s1['r']) and t <= s1['r']]
    assert rows['in_hold'].tolist() == rows['closed'].tolist()                # 1-step close: no open frame in a hold
    for t, c, hold, key in zip(rows['t'], rows['closed'], rows['hold'], rows['key_pos']):
        s = dm['story'][int(hold)]
        assert c == (s['g'] < t < s['r'])                                      # closed = the hold's frames after g
        if c:                                                                  # closed -> the destination
            assert np.linalg.norm(key - s['dst']) < 0.002                     # (the next-rest frame: within 2 mm)
        else:                                                                  # open -> the object where it is now
            assert t <= s['g'] and np.allclose(key, dm['obj_pos'][t, s['obj']]) and np.allclose(key, s['origin'])
    # the world offset is the action direction (H = 1): the synthetic demo moves straight at the key state
    a = dm['actions'][rows['t'], :2]
    moving = np.linalg.norm(a, axis=1) > 0.999
    u = rows['d_world'][moving, :2] / np.linalg.norm(rows['d_world'][moving, :2], axis=1, keepdims=True)
    assert moving.sum() > 0.8 * len(rows['t']) and np.allclose(u, a[moving], atol=1e-6)
    # the pixel offset = the corr transform of the affine projection difference
    assert np.allclose(rows['d_pix'], (SP.project_ee(rows['key_pos'], CAM) - SP.project_ee(lab.ee_pos[rows['t']], CAM))
                       * (224 / 256) / 212, atol=1e-5)
    assert np.allclose(rows['y'], dm['actions'][rows['t']]) and rows['phi_pix'].shape == (len(rows['t']), 6)
    rows16, _, _ = SF.demo_rows(lab, dm['actions'], dm['gripper_states'], horizon=16, stride=2)
    assert rows16['t'].tolist() == [t for t in rows['t'] if t % 2 == 0]
    assert np.allclose(rows16['y'], SF.chunk_mean_targets(dm['actions'], rows16['t'], 16))
    # a gripper that never closes: no hold, every step skipped as "open, no next grasp", empty rows of the right shapes
    flat = np.stack([np.full(T, 0.04), np.full(T, -0.04)], 1)
    r0, sk0, i0 = SF.demo_rows(lab, dm['actions'], flat, horizon=16, stride=2)
    assert i0['holds'] == [] and sk0['open_no_next_grasp'] == len(range(0, T, 2)) and len(r0['t']) == 0
    assert r0['phi_pix'].shape == (0, 6) and r0['y'].shape == (0, 7)
    # a wide object (the width stays 0.07 >= 0.06 while held): the events still fire, but the carry rows are OPEN and
    # keep the held object as the key state - the case summary.in_hold_open_frac counts
    wide = np.where(dm['width'] < 0.05, 0.07, 0.085)
    rw, _, iw = SF.demo_rows(lab, dm['actions'], np.stack([wide / 2, -wide / 2], 1), horizon=1, stride=1)
    assert [(h['g'], h['r']) for h in iw['holds']] == [(s0['g'], s0['r']), (s1['g'], s1['r'])]
    assert not rw['closed'].any() and rw['in_hold'].sum() == sum(s['r'] - s['g'] - 1 for s in dm['story'])


def test_ee_px_missing_falls_back_to_the_label_camera(tmp_path):
    dm = synth_demo(3)
    np.savez(tmp_path / 'a.npz', **label_arrays(dm))
    np.savez(tmp_path / 'b.npz', **label_arrays(dm, with_ee_px=False))
    ra, _, ia = SF.demo_rows(LB.read_file(tmp_path / 'a.npz'), dm['actions'], dm['gripper_states'])
    rb, _, ib = SF.demo_rows(LB.read_file(tmp_path / 'b.npz'), dm['actions'], dm['gripper_states'])
    assert not ia['ee_px_projected'] and ib['ee_px_projected']
    assert np.allclose(ra['d_pix'], rb['d_pix'], atol=1e-5) and ra['t'].tolist() == rb['t'].tolist()


@pytest.mark.skipif(h5py is None, reason='h5py not installed (the server has it)')
def test_open_hdf5_reads_the_canonical_layout(tmp_path):
    dm = synth_demo(1)
    p = tmp_path / 'x_demo.hdf5'
    write_canonical(p, {'demo_4': dm})
    with SF.open_hdf5(p) as f:
        a, g = SF.read_demo_arrays(f, 'demo_4')
    assert np.allclose(a, dm['actions'], atol=1e-6) and np.allclose(g, dm['gripper_states'], atol=1e-7)


# ------------------------------------------------------------------------------------------------ the study
def test_ridge_world_and_mlp_pix_fit_the_affine_camera_set(study):
    ds, rep, ev = study['ds'], study['rep'], study['ev']
    assert rep['n_used'] == 60 and not rep['skipped_demos'] and len(rep['tasks']['heldout']) == 2
    assert rep['n_holds'] == 120 and rep['n_static_holds'] == 0
    assert set(np.unique(ds['task'][ds['heldout']])) == {rep['task_uids'].index(t) for t in rep['tasks']['heldout']}
    m = ev['models']
    assert list(m) == SF.model_names()
    # the world offset is the action direction: linear on phi_world fits x and y
    assert m['ridge_world']['r2'][0] > 0.95 and m['ridge_world']['r2'][1] > 0.95
    assert m['ridge_world']['r2_xy'] > 0.95 and m['ridge_world']['cos']['all']['all']['mean'] > 0.95
    # the affine camera is invertible on the table: the MLP undoes the oblique projection from phi_pix
    assert m['mlp_pix']['r2_xy'] > 0.9 and m['mlp_pix']['r2'][0] > 0.9 and m['mlp_pix']['r2'][1] > 0.9
    # ... which a linear map cannot (the unit vector is renormalised after the projection): the oblique cost
    assert m['ridge_pix']['r2_xy'] < m['ridge_world_xy']['r2_xy'] - 0.03
    assert ev['oblique_cost']['ridge']['r2_xy_world_xy_minus_pix'] > 0.03
    assert abs(ev['oblique_cost']['mlp']['r2_xy_world_xy_minus_pix']) < 0.02             # the MLP closes the gap
    # the zero predictor is the worst model, and every model beats it in both phases
    worst = max(m, key=lambda k: m[k]['mse_overall'])
    assert worst == 'zero' and all(m[k]['mse_overall'] < m['zero']['mse_overall'] for k in m if k != 'zero')
    assert m['zero']['cos']['all']['all']['mean'] == 0.0
    # z / rotations never move here: no variance -> no R^2, normaliser scale 1
    assert ev['normaliser']['constant_dims'] == [2, 3, 4, 5] and m['ridge_world']['r2'][2] is None
    assert np.allclose(np.asarray(ev['normaliser']['std'])[[2, 3, 4, 5]], 1.0)
    assert ev['mlp_curves']['mlp_pix'][-1][0] == 2000 and ev['mlp_curves']['mlp_pix'][-1][1] < 0.1


def test_cli_end_to_end_writes_json_and_figures(tmp_path, canonical_io, capsys):
    lab, can, _ = write_set(tmp_path / 'set', n_tasks=5, n_demos=4, seed=1, recorded_root='/data/old/canonical')
    out = tmp_path / 'out'
    rc = SF.main(['--labels-root', str(lab), '--canonical-root', str(can), '--out', str(out), '--max-demos', '15',
                  '--mlp-steps', '200', '--save-steps'])
    assert rc == 0
    res = json.loads((out / SF.JSON_NAME).read_text())
    assert res['config']['horizon'] == 16 and res['config']['stride'] == 2 and res['config']['split'] == 0.2
    assert res['data']['n_selected'] == 15 and res['data']['n_used'] == 15 and not res['data']['skipped_demos']
    assert len(res['data']['tasks']['heldout']) == 1 and res['data']['summary']['heldout']['n'] > 0
    ev = res['evaluation']
    assert set(ev['models']) == set(SF.model_names()) and len(ev['normaliser']['std']) == 7
    zero = ev['models']['zero']
    assert all(r['mse_overall'] > 0 and r['mse_overall'] <= zero['mse_overall'] + 1e-12 for r in ev['models'].values())
    for r in ev['models'].values():
        assert len(r['r2']) == 7 and set(r['cos']) == set(SF.COS_PHASES)
        assert set(r['cos']['open']) == {'all'} | set(SF.DIST_BINS) and set(r['by_phase']) == {'open', 'closed'}
    assert set(ev['oblique_cost']) == set(SF.MODEL_KINDS)
    if importlib.util.find_spec('matplotlib') is not None:                   # figures are optional (json is the result)
        for fig in (SF.FIG_R2, SF.FIG_COS):
            assert (out / fig).read_bytes()[:8] == b'\x89PNG\r\n\x1a\n'
        assert sorted(Path(p).name for p in res['figures']) == sorted([SF.FIG_R2, SF.FIG_COS])
    with np.load(out / SF.STEPS_NAME) as z:
        assert z['phi_pix'].shape[1] == 6 and len(z['y']) == ev['split']['n_train'] + ev['split']['n_heldout']
    printed = capsys.readouterr().out
    assert 'ridge_world' in printed and 'oblique cost' in printed
    # a wrong canonical root: every demo is skipped and counted, then a loud error
    with pytest.raises(ValueError, match='hdf5_not_found'):
        SF.main(['--labels-root', str(lab), '--canonical-root', str(tmp_path / 'nowhere'), '--out', str(out)])


# ------------------------------------------------------------------------------------------------ v14 geom (brief M10)
def test_geom_rows_back_project_the_key_state_onto_the_event_chunk_height(tmp_path):
    """--mode geom on one synthetic demo (objects and the end effector on the table plane Z0, the affine oblique camera):
    the back-projected target is the key state's position exactly, so u is the action direction (H = 1) and dz = 0; z_c =
    the ee height at the first step of the event's 20-step chunk ('chunk', the prompt frame) or at the onset ('event');
    an explicit camera = the label file's; the camera's frame is scaled from the label frame; invalid rows are kept with
    their reason."""
    dm = synth_demo(7)
    np.savez(tmp_path / 'd.npz', **label_arrays(dm))
    lab = LB.read_file(tmp_path / 'd.npz', 'task::demo_7')
    rows, skips, info = SF.geom_rows(lab, dm['actions'], dm['gripper_states'], horizon=1, stride=1)
    ref, _, _ = SF.demo_rows(lab, dm['actions'], dm['gripper_states'], horizon=1, stride=1)
    assert rows['t'].tolist() == ref['t'].tolist() and rows['valid'].all() and (rows['reason'] == 0).all()
    assert np.allclose(rows['X'], rows['key_pos'], atol=1e-9) and np.allclose(rows['dz'], 0.0, atol=1e-9)
    # (the safe norm sqrt(|d|^2 + 1e-12) floors dist at 1e-6 where the key state is on the end effector)
    assert np.allclose(rows['dist'], np.linalg.norm(ref['d_world'][:, :2], axis=1), atol=2e-6)
    a = dm['actions'][rows['t'], :2]
    moving = (np.linalg.norm(a, axis=1) > 0.999) & (rows['dist'] > 0.02)
    uh = rows['u'][moving] / np.linalg.norm(rows['u'][moving], axis=1, keepdims=True)
    assert moving.sum() > 0.8 * len(rows['t']) and np.allclose(uh, a[moving], atol=1e-6)
    assert info['holds'] == [dict(g=s['g'], r=s['r'], obj=s['obj'], dst_frame=h['dst_frame'], moved=True)
                             for s, h in zip(dm['story'], info['holds'])]
    same, _, _ = SF.geom_rows(lab, dm['actions'], dm['gripper_states'], camera=(CAM, 256), horizon=1, stride=1)
    assert np.allclose(same['X'], rows['X'])
    # a camera of a 512 frame: the label pixel is scaled into it before the back-projection
    cam512 = np.diag([2.0, 2.0, 1.0, 1.0]) @ CAM
    big, _, _ = SF.geom_rows(lab, dm['actions'], dm['gripper_states'], camera=(cam512, 512), horizon=1, stride=1)
    assert np.allclose(big['X'], rows['X'], atol=1e-9)
    # z_c: a rising end effector (z = Z0 + 1 mm / step) - the chunk frame of the onset vs the onset itself
    arr = label_arrays(dm)
    T = len(dm['actions'])
    arr['ee_pos'] = arr['ee_pos'].copy()
    arr['ee_pos'][:, 2] = Z0 + 0.001 * np.arange(T)
    np.savez(tmp_path / 'z.npz', **arr)
    lz = LB.read_file(tmp_path / 'z.npz', 'task::demo_7')
    rc, _, _ = SF.geom_rows(lz, dm['actions'], dm['gripper_states'], horizon=1, stride=1, z_at='chunk')
    re, _, _ = SF.geom_rows(lz, dm['actions'], dm['gripper_states'], horizon=1, stride=1, z_at='event')
    for rr, mode in ((rc, 'chunk'), (re, 'event')):
        for t, c, k, zc in zip(rr['t'], rr['closed'], rr['hold'], rr['z_c']):
            s = dm['story'][int(k)]
            ev = s['r'] if c else s['g']
            step = (ev // 20) * 20 if mode == 'chunk' else ev
            assert np.isclose(zc, lz.ee_pos[step, 2], atol=1e-6), (mode, t)
    # a camera that sees the plane edge-on: every row singular, kept with its reason
    edge = np.array([[0.0, 0.0, 300.0, 128.0], [0.0, 0.0, -300.0, 398.0], [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]])
    bad, _, _ = SF.geom_rows(lab, dm['actions'], dm['gripper_states'], camera=(edge, 256), horizon=1, stride=1)
    assert not bad['valid'].any() and set(bad['reason'].tolist()) == {KF.BP_REASONS.index('singular')}
    assert np.isnan(bad['dist']).all() and not bad['u'].any()


def test_geom_evaluate_cosine_bins_theta_star_invalid_fraction_and_verdict():
    g = np.random.default_rng(0)
    n = 400
    ang = g.uniform(0, 2 * np.pi, n)
    u = np.stack([np.cos(ang), np.sin(ang)], 1)
    dist = np.concatenate([g.uniform(0.0, 0.05, 100), g.uniform(0.05, 0.10, 100), g.uniform(0.10, 0.20, 100),
                           g.uniform(0.20, 0.40, 100)])

    def table(rot_deg, valid=None, reason=None):
        r = np.radians(rot_deg)
        yxy = 0.5 * np.stack([np.cos(ang + r), np.sin(ang + r)], 1)
        y = np.concatenate([yxy, np.full((n, 1), 0.1), np.zeros((n, 4))], 1)
        v = np.ones(n, bool) if valid is None else valid
        return dict(valid=v, closed=np.arange(n) % 2 == 1, y=y, u=u, dist=np.where(v, dist, np.nan),
                    dz=np.where(v, 0.08, np.nan), reason=np.zeros(n, np.int64) if reason is None else reason,
                    outside_crop=np.zeros(n, bool))
    ev = SF.geom_evaluate(table(0.0))
    assert ev['verdict'] == 'go' and ev['cos_far_theta0'] == pytest.approx(1.0) and abs(ev['theta_star_deg']) < 0.26
    assert ev['n_far'] == 200 and ev['cos_theta0']['all']['far']['n'] == 200 and ev['theta_objective'] == 'far'
    assert [ev['cos_theta0']['all'][b]['n'] for b in SF.GEOM_BINS] == [100, 100, 100, 100]
    assert ev['cos_theta0']['open']['all']['n'] == ev['cos_theta0']['closed']['all']['n'] == 200
    assert ev['z_sign_agree'] == dict(frac=1.0, n=400) and ev['invalid']['frac'] == 0.0
    ev = SF.geom_evaluate(table(30.0))
    assert ev['cos_far_theta0'] == pytest.approx(np.cos(np.radians(30.0)), abs=1e-6) and ev['verdict'] == 'go'
    assert abs(ev['theta_star_deg'] - 30.0) <= 0.26 and abs(ev['theta_star_closed_form_deg'] - 30.0) < 1e-6
    assert ev['cos_far_theta_star'] == pytest.approx(1.0, abs=1e-4)
    ev = SF.geom_evaluate(table(90.0))                                 # a frame rotated by 90 deg: theta* explains it
    assert abs(ev['cos_far_theta0']) < 1e-6 and ev['verdict'] == 'rotation' and abs(ev['theta_star_deg'] - 90.0) <= 0.26
    ev = SF.geom_evaluate(table(180.0))                                # a sign flip
    assert ev['cos_far_theta0'] == pytest.approx(-1.0) and ev['verdict'] == 'rotation'
    noise = table(0.0)
    noise['y'][:, :2] = 0.5 * g.normal(size=(n, 2))                    # no relation at all
    assert SF.geom_evaluate(noise)['verdict'] == 'frame_or_sign_problem'
    valid = np.ones(n, bool)
    valid[:40] = False
    reason = np.zeros(n, np.int64)
    reason[:30], reason[30:40] = KF.BP_REASONS.index('behind'), KF.BP_REASONS.index('far')
    ev = SF.geom_evaluate(table(0.0, valid, reason))
    assert ev['invalid']['frac'] == pytest.approx(0.1) and ev['invalid']['by_reason']['behind'] == 30
    assert ev['invalid']['by_reason']['far'] == 10 and ev['n_valid'] == 360
    short = table(0.0)
    short['y'][:, :2] *= 0.01                                          # every chunk mean shorter than cos_min_norm
    ev = SF.geom_evaluate(short)
    assert ev['n_scored'] == 0 and ev['verdict'] == 'no_far_rows'
    assert SF.geom_bin([0.0, 0.0499, 0.05, 0.1, 0.1999, 0.2, 1.0]).tolist() == [0, 0, 1, 2, 2, 3, 3]


def test_cli_geom_end_to_end_writes_the_json(tmp_path, canonical_io, capsys):
    """--mode geom on the synthetic set (H 16, stride 2): the far cosine of the oracle geometry is ~1 at theta* ~ 0
    (verdict go), every back-projection valid, the json carries the config / data / evaluation; --camera with a camera
    file gives the same numbers; one task is enough (no split)."""
    lab, can, _ = write_set(tmp_path / 'set', n_tasks=3, n_demos=3, seed=2)
    out = tmp_path / 'out'
    rc = SF.main(['--mode', 'geom', '--labels-root', str(lab), '--canonical-root', str(can), '--out', str(out),
                  '--save-steps'])
    assert rc == 0
    res = json.loads((out / SF.GEOM_JSON_NAME).read_text())
    ev = res['evaluation']
    assert res['config']['mode'] == 'geom' and res['config']['z_at'] == 'chunk' and res['data']['n_used'] == 9
    assert ev['invalid']['frac'] == 0.0 and ev['n_far'] > 0 and ev['cos_far_theta0'] > 0.9 and ev['verdict'] == 'go'
    assert abs(ev['theta_star_deg']) < 10.0 and set(ev['cos_theta0']) == {'all', 'open', 'closed'}
    assert set(ev['cos_theta0']['all']) == {'all', 'far'} | set(SF.GEOM_BINS)
    with np.load(out / SF.GEOM_STEPS_NAME) as z:
        assert z['u'].shape[1] == 2 and len(z['valid']) == ev['n_rows']
    cam = LB.write_camera(tmp_path / 'cam.npz', CAM, 256)
    rc = SF.main(['--mode', 'geom', '--labels-root', str(lab), '--canonical-root', str(can), '--out', str(tmp_path / 'o2'),
                  '--camera', str(cam), '--max-demos', '3'])
    r2 = json.loads((tmp_path / 'o2' / SF.GEOM_JSON_NAME).read_text())
    assert rc == 0 and r2['config']['camera'] == str(cam) and r2['evaluation']['verdict'] == 'go'
    one, _, _ = write_set(tmp_path / 'one', n_tasks=1, n_demos=2, seed=3)
    assert SF.main(['geom', '--labels-root', str(one), '--canonical-root', str(tmp_path / 'one' / 'canonical'),
                    '--out', str(tmp_path / 'o3')]) == 0                      # the leading word = --mode geom
    assert (tmp_path / 'o3' / SF.GEOM_JSON_NAME).is_file()
    assert SF.build_parser().parse_args(['--labels-root', 'x', '--out', 'y']).mode_word is None   # M8's CLI unchanged
    assert SF.main(['--mode', 'geom', '--labels-root', str(lab), '--out', str(tmp_path / 'o4'), '--theta-step', '0']) == 2
    assert 'v14 geom' in capsys.readouterr().out
