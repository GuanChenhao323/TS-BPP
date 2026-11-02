"""tools/ksp11/gen_aug_demos.py mode `each` (brief M14): every movable object relocated by its own planar Delta_n.
offsets() with per-object displacements (3 movable objects, 2 sub-tasks, a relocated movable landmark), choose_deltas()
on a fake env / ls / P (every object moved by exactly dist, reproducible from the seed, the attempt budget, no collision
among the placed objects), the per-object direction class, and job() end to end on a fake env (h5py / LIBERO / rollout
stubbed): the `each` records, and the independent / relational records equal to the ones of the pre-change generator
(cvpr27-v11 @ cde9102, captured once before the refactor). CPU, numpy only.
Run: cd $CODE && pytest -q implementation/ksp11/tests/test_aug_each.py"""
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[3]


def _gen():
    name = 'gen_aug_demos_each_test'
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, REPO / 'tools' / 'ksp11' / 'gen_aug_demos.py')
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        sys.modules[name] = mod
    return sys.modules[name]


# ------------------------------------------------------------------------------------------------ fake simulator
BASE = np.array([-0.60, 0.0, 0.90])


class FakeState:
    def __init__(self, v):
        self.v = np.asarray(v, float)

    def flatten(self):
        return self.v


class FakeSim:
    def __init__(self, inner):
        self.inner = inner
        self.model = SimpleNamespace(body_name2id=lambda name: 0)
        self.data = SimpleNamespace(body_xpos=np.array([BASE]))

    def get_state(self):
        return FakeState(self.inner.state())


class FakeInner:
    """Object positions in a dict; a movable object collides with any object / fixture closer than `radius` (xy)."""

    def __init__(self, objects, fixtures=None, radius=0.06):
        self.names = list(objects)
        self.pos = {n: np.asarray(p, float).copy() for n, p in objects.items()}
        self.quat = {n: np.array([1.0, 0.0, 0.0, 0.0]) for n in objects}
        self.fixtures = {n: np.asarray(p, float) for n, p in (fixtures or {}).items()}
        self.radius = float(radius)
        self.sim = FakeSim(self)

    def state(self):
        return np.concatenate([self.pos[n] for n in self.names])

    def set_state(self, s):
        for n, p in zip(self.names, np.asarray(s, float).reshape(-1, 3)):
            self.pos[n] = p.copy()


class FakeEnv:
    """gen_aug_demos.Env stand-in (scene = the FakeInner kwargs, set per test)."""
    scene = None

    def __init__(self, bpp_root=None, bddl=None, markers=None, scene=None):
        self.inner = FakeInner(**(scene or self.scene))
        self.env = SimpleNamespace(close=lambda: None)

    def load(self, xml, seed):
        pass

    def set_state(self, s):
        self.inner.set_state(s)
        return {}


def _fake_ls():
    def object_collisions(inner, name):
        p = inner.pos[name][:2]
        others = [(m, q) for m, q in inner.pos.items() if m != name] + list(inner.fixtures.items())
        return [f'{m}_main' for m, q in others if np.linalg.norm(q[:2] - p) < inner.radius]   # body names
    return SimpleNamespace(
        movable_objects=lambda inner: list(inner.names),
        object_pose=lambda inner, n: (inner.pos[n].copy(), inner.quat[n].copy()),
        set_object_pose=lambda inner, n, pos, q: inner.pos.__setitem__(n, np.asarray(pos, float).copy()),
        object_collisions=object_collisions,
        load_execution_steps=lambda bddl: [])


class FakeP:
    """ksp.eval.perturbations stand-in: the same three functions, simple, with a call counter."""

    def __init__(self):
        self.calls = 0

    def displacement_candidates(self, rng, distance, n):
        self.calls += 1
        th = rng.uniform(0, 2 * np.pi) + 2 * np.pi * np.arange(n) / n
        return distance * np.stack([np.cos(th), np.sin(th)], axis=1)

    @staticmethod
    def table_bounds(xy, margin):
        xy = np.asarray(xy, float).reshape(-1, 2)
        return (xy[:, 0].min() - margin, xy[:, 0].max() + margin, xy[:, 1].min() - margin, xy[:, 1].max() + margin)

    @staticmethod
    def in_bounds(xy, b):
        return b[0] <= xy[0] <= b[1] and b[2] <= xy[1] <= b[3]


# ------------------------------------------------------------------------------------------------ scenes for job()
def _path(points, T):
    """(T, 3) piecewise-linear EE path through `points` (len(points) - 1 equal-time segments)."""
    pts = np.asarray(points, float)
    s = np.linspace(0.0, len(pts) - 1, T)
    i = np.minimum(s.astype(int), len(pts) - 2)
    return pts[i] + (pts[i + 1] - pts[i]) * (s - i)[:, None]


def _sub(k, start, grasp, release, obj, landmark, target):
    return dict(k=k, start=start, grasp=grasp, release=release, obj=obj, obj_source='sim_grasp_flag' if obj else 'fixture',
                place_target=target, landmark=landmark)


SCENES = {
    # 4-stage: bowl -> plate (movable landmark), then cheese -> basket (fixture region); ketchup a distractor
    'two_movable': dict(
        scene=dict(objects=dict(bowl=(0.00, 0.10, 0.90), plate=(0.12, 0.00, 0.90), cheese=(-0.10, -0.05, 0.90),
                                ketchup=(0.05, -0.15, 0.90)),
                   fixtures=dict(basket=(-0.15, 0.20, 0.90))),
        subtasks=[_sub(0, 0, 9, 19, 'bowl', 'plate', 'plate'), _sub(1, 20, 29, 39, 'cheese', None, 'basket_region')],
        path=[(-0.35, 0.0, 1.10), (0.00, 0.10, 0.95), (0.12, 0.00, 1.00), (-0.10, -0.05, 0.95), (-0.15, 0.20, 1.00)]),
    # as two_movable with a distractor (mug, on another base ray) FIRST in ls.movable_objects order: st1 != movable[0]
    'distractor_first': dict(
        scene=dict(objects=dict(mug=(-0.55, 0.25, 0.90), bowl=(0.00, 0.10, 0.90), plate=(0.12, 0.00, 0.90),
                                cheese=(-0.10, -0.05, 0.90)),
                   fixtures=dict(basket=(-0.15, 0.20, 0.90))),
        subtasks=[_sub(0, 0, 9, 19, 'bowl', 'plate', 'plate'), _sub(1, 20, 29, 39, 'cheese', None, 'basket_region')],
        path=[(-0.35, 0.0, 1.10), (0.00, 0.10, 0.95), (0.12, 0.00, 1.00), (-0.10, -0.05, 0.95), (-0.15, 0.20, 1.00)]),
    # 3-stage: a fixture first (drawer), then bowl -> stove (fixture landmark: relational = independent, skipped)
    'fixture_first': dict(
        scene=dict(objects=dict(bowl=(0.02, 0.05, 0.90), mug=(-0.12, 0.10, 0.90), plate=(0.10, -0.10, 0.90)),
                   fixtures=dict(drawer=(0.25, 0.25, 0.90), stove=(-0.20, -0.20, 0.90))),
        subtasks=[_sub(0, 0, 9, 14, None, None, None), _sub(1, 15, 29, 39, 'bowl', None, 'stove_region')],
        path=[(-0.35, 0.0, 1.10), (0.25, 0.25, 1.00), (0.02, 0.05, 0.95), (-0.20, -0.20, 1.00)]),
}
T_SRC = 40


class FakeH5:
    def __init__(self, path, mode='r'):
        self.path = path

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __getitem__(self, key):                       # 'data/<demo key>': the source demo (static initial state)
        init = np.concatenate([np.asarray(p, float) for p in FakeEnv.scene['objects'].values()])
        return _Group(init)


class _Group(dict):
    def __init__(self, init):
        super().__init__(states=np.tile(init, (T_SRC, 1)), actions=np.zeros((T_SRC, 7)))
        self['obs/gripper_states'] = np.zeros((T_SRC, 2))
        self.attrs = {'model_file': '<mujoco/>', 'seed': 7}


def _fake_rollout(env, ls, src, demo, start_state, off, tail, record, **kw):
    if not record:                                     # replay0: the source replays (else the source is dropped)
        return dict(success=True, reason='ok'), None
    return dict(success=False, reason='fake', off_abs_sum=float(np.abs(off).sum()),
                start_sum=float(np.sum(start_state)), length=len(off)), None


def run_job(mp, scene_name, modes, tmp, distances=(0.03, 0.08, 0.5), draws=2, **extra):
    """gen_aug_demos.job on a fake scene (h5py, the LIBERO env, source_info and rollout stubbed; `mp` a pytest
    MonkeyPatch, `tmp` the job's scratch directory) -> (result, episodes)."""
    G = _gen()
    S = SCENES[scene_name]
    import ksp.eval
    ls = _fake_ls()
    mp.setattr(ksp.eval, 'libero_state', ls, raising=False)
    mp.setitem(sys.modules, 'ksp.eval.libero_state', ls)
    mp.setitem(sys.modules, 'h5py', SimpleNamespace(File=FakeH5))
    mp.setitem(sys.modules, 'gen_k8_world_sidecar', SimpleNamespace(_libero_config=lambda *a, **k: None))
    mp.setattr(FakeEnv, 'scene', S['scene'])
    mp.setattr(G, 'Env', FakeEnv)
    mp.setattr(G, '_paths', lambda tools: None)
    E_pos = _path(S['path'], T_SRC)
    src = dict(E_pos=E_pos, E_quat=np.tile([0.0, 0.0, 0.0, 1.0], (T_SRC, 1)), events=[],
               subtasks=[dict(s) for s in S['subtasks']], movable=list(S['scene']['objects']))
    mp.setattr(G, 'source_info', lambda env, ls_, KF, demo, stages: src)
    mp.setattr(G, 'rollout', _fake_rollout)
    spec = dict(hdf5='/x/canonical/t/task_demo.hdf5', demo_key='demo_3', bddl='/x/task.bddl', task=f'task_{scene_name}',
                tools=str(REPO / 'tools'), bpp_root='/x/bpp', markers=[], distances=list(distances), draws=draws,
                modes=list(modes), transition=10, tail=30, tmp=str(tmp), keep_failed=False, gain=2.0, gate_tol=0.01,
                replay0_only=False, reach_tol=0.01)
    spec.update(extra)
    return G.job(spec)


RECORD_KEYS = ('mode', 'distance', 'draw', 'delta', 'relocated', 'direction', 'demo_key', 'aug_name', 'success',
               'reason', 'skipped', 'off_abs_sum', 'start_sum')


def project(results):
    return [{k: r[k] for k in RECORD_KEYS if k in r} for r in results]


# captured by running the UNCHANGED gen_aug_demos.job (git show cde9102:tools/ksp11/gen_aug_demos.py) on these fake
# scenes before the M14 refactor (run_job: modes independent relational, distances 0.03 0.08 0.5, draws 2,
# reach_tol 0.01)
PRE_CHANGE_RECORDS = {
    'two_movable': [
        dict(mode='replay0', distance=0.0, draw=0, delta=[0, 0, 0], success=True, reason='ok'),
        dict(mode='independent', distance=0.03, draw=0, delta=[-0.0021626984044855135, -0.0299219440479932, 0.0],
             relocated=['bowl'], direction='sideways', demo_key='demo_100300', aug_name='demo_3_aug00', success=False,
             reason='fake', off_abs_sum=0.3208464245247871, start_sum=3.539915357547521),
        dict(mode='independent', distance=0.03, draw=1, delta=[-0.029934551240266907, 0.001980566091761397, 0.0],
             relocated=['bowl'], direction='toward', demo_key='demo_100301', aug_name='demo_3_aug01', success=False,
             reason='fake', off_abs_sum=0.3191511733202831, start_sum=3.5440460148514945),
        dict(mode='independent', distance=0.08, draw=0, delta=[0.06901572641242247, -0.04045774966264994, 0.0],
             relocated=['bowl'], direction='away', demo_key='demo_100302', aug_name='demo_3_aug02', success=False,
             reason='fake', off_abs_sum=1.094734760750724, start_sum=3.6005579767497724),
        dict(mode='independent', distance=0.08, draw=1, delta=[-0.0733607628055657, 0.03190922250048612, 0.0],
             relocated=['bowl'], direction='toward', demo_key='demo_100303', aug_name='demo_3_aug03', success=False,
             reason='fake', off_abs_sum=1.0526998530605183, start_sum=3.5305484596949204),
        dict(mode='independent', distance=0.5, draw=0, success=False, reason='no_collision_free_direction'),
        dict(mode='independent', distance=0.5, draw=1, success=False, reason='no_collision_free_direction'),
        dict(mode='relational', distance=0.03, draw=0, delta=[-0.02101376552579812, 0.021410783694829533, 0.0],
             relocated=['bowl', 'plate'], direction='sideways', demo_key='demo_100304', aug_name='demo_3_aug04',
             success=False, reason='fake', off_abs_sum=0.848490984412553, start_sum=3.5747940363380626),
        dict(mode='relational', distance=0.03, draw=1, delta=[-0.028549380837269718, -0.009215902224336832, 0.0],
             relocated=['bowl', 'plate'], direction='toward', demo_key='demo_100305', aug_name='demo_3_aug05',
             success=False, reason='fake', off_abs_sum=0.7553056612321309, start_sum=3.4984694338767865),
        dict(mode='relational', distance=0.08, draw=0, delta=[-0.01149799924123697, 0.07916941337062258, 0.0],
             relocated=['bowl', 'plate'], direction='sideways', demo_key='demo_100306', aug_name='demo_3_aug06',
             success=False, reason='fake', off_abs_sum=1.813348252237191, start_sum=3.709342828258771),
        dict(mode='relational', distance=0.08, draw=1, delta=[-0.020577721849735966, 0.07730819725924865, 0.0],
             relocated=['bowl', 'plate'], direction='sideways', demo_key='demo_100307', aug_name='demo_3_aug07',
             success=False, reason='fake', off_abs_sum=1.9577183821796922, start_sum=3.687460950819025),
        dict(mode='relational', distance=0.5, draw=0, success=False, reason='no_collision_free_direction'),
        dict(mode='relational', distance=0.5, draw=1, success=False, reason='no_collision_free_direction'),
    ],
    'distractor_first': [
        dict(mode='replay0', distance=0.0, draw=0, delta=[0, 0, 0], success=True, reason='ok'),
        dict(mode='independent', distance=0.03, draw=0, delta=[0.029700397775765674, 0.004229228293825397, 0.0],
             relocated=['bowl'], direction='away', demo_key='demo_100300', aug_name='demo_3_aug00', success=False,
             reason='fake', off_abs_sum=0.3392962606959107, start_sum=3.4059296260695913),
        dict(mode='independent', distance=0.03, draw=1, delta=[0.02454453218008542, 0.017250099711617648, 0.0],
             relocated=['bowl'], direction='away', demo_key='demo_100301', aug_name='demo_3_aug01', success=False,
             reason='fake', off_abs_sum=0.4179463189170307, start_sum=3.413794631891703),
        dict(mode='independent', distance=0.08, draw=0, delta=[0.07539915930979427, -0.02673886264178536, 0.0],
             relocated=['bowl'], direction='away', demo_key='demo_100302', aug_name='demo_3_aug02', success=False,
             reason='fake', off_abs_sum=1.0213802195157964, start_sum=3.4206602966680086),
        dict(mode='independent', distance=0.08, draw=1, delta=[-0.06797834441341158, 0.042177537751883945, 0.0],
             relocated=['bowl'], direction='toward', demo_key='demo_100303', aug_name='demo_3_aug03', success=False,
             reason='fake', off_abs_sum=1.1015588216529553, start_sum=3.3461991933384723),
        dict(mode='independent', distance=0.5, draw=0, delta=[-0.4336136489156351, 0.2489562280282788, 0.0],
             relocated=['bowl'], direction='toward', demo_key='demo_100304', aug_name='demo_3_aug04', success=False,
             reason='fake', off_abs_sum=6.825698769439139, start_sum=3.1873425791126437),
        dict(mode='independent', distance=0.5, draw=1, delta=[-0.46232172813041117, 0.19041696273838157, 0.0],
             relocated=['bowl'], direction='toward', demo_key='demo_100305', aug_name='demo_3_aug05', success=False,
             reason='fake', off_abs_sum=6.5273869086879275, start_sum=3.1000952346079704),
        dict(mode='relational', distance=0.03, draw=0, delta=[0.002852688664253226, 0.029864061468340856, 0.0],
             relocated=['bowl', 'plate'], direction='sideways', demo_key='demo_100306', aug_name='demo_3_aug06',
             success=False, reason='fake', off_abs_sum=0.6543350026518817, start_sum=3.4394335002651886),
        dict(mode='relational', distance=0.03, draw=1, delta=[0.0008457815438720138, 0.029988075189649056, 0.0],
             relocated=['bowl', 'plate'], direction='sideways', demo_key='demo_100307', aug_name='demo_3_aug07',
             success=False, reason='fake', off_abs_sum=0.6166771346704214, start_sum=3.4356677134670424),
        dict(mode='relational', distance=0.08, draw=0, delta=[-0.017623733691361304, 0.07803463340578962, 0.0],
             relocated=['bowl', 'plate'], direction='sideways', demo_key='demo_100308', aug_name='demo_3_aug08',
             success=False, reason='fake', off_abs_sum=1.9131673419430184, start_sum=3.4948217994288564),
        dict(mode='relational', distance=0.08, draw=1, delta=[-0.023734849293173137, 0.0763980165254986, 0.0],
             relocated=['bowl', 'plate'], direction='sideways', demo_key='demo_100309', aug_name='demo_3_aug09',
             success=False, reason='fake', off_abs_sum=2.0026573163734347, start_sum=3.479326334464651),
        dict(mode='relational', distance=0.5, draw=0, delta=[-0.482815888246401, 0.1299569854099381, 0.0],
             relocated=['bowl', 'plate'], direction='toward', demo_key='demo_100310', aug_name='demo_3_aug10',
             success=False, reason='fake', off_abs_sum=12.255457473126782, start_sum=2.668282194327074),
        dict(mode='relational', distance=0.5, draw=1, delta=[-0.4829490210643924, 0.12946135737333003, 0.0],
             relocated=['bowl', 'plate'], direction='toward', demo_key='demo_100311', aug_name='demo_3_aug11',
             success=False, reason='fake', off_abs_sum=12.248207568754449, start_sum=2.6670246726178752),
    ],
    'fixture_first': [
        dict(mode='replay0', distance=0.0, draw=0, delta=[0, 0, 0], success=True, reason='ok'),
        dict(mode='independent', distance=0.03, draw=0, delta=[0.029953032396787933, -0.0016780495335276893, 0.0],
             relocated=['bowl'], direction='away', demo_key='demo_100300', aug_name='demo_3_aug00', success=False,
             reason='fake', off_abs_sum=0.47446622895473434, start_sum=2.7802749828632605),
        dict(mode='independent', distance=0.03, draw=1, delta=[-0.015592543977776272, 0.02562952540140205, 0.0],
             relocated=['bowl'], direction='sideways', demo_key='demo_100301', aug_name='demo_3_aug01', success=False,
             reason='fake', off_abs_sum=0.6183310406876747, start_sum=2.7620369814236256),
        dict(mode='independent', distance=0.08, draw=0, delta=[0.0707241785708361, -0.03739104926958439, 0.0],
             relocated=['bowl'], direction='away', demo_key='demo_100302', aug_name='demo_3_aug02', success=False,
             reason='fake', off_abs_sum=1.6217284176063074, start_sum=2.7853331293012515),
        dict(mode='independent', distance=0.08, draw=1, delta=[-0.07996414372479457, -0.002394935982525617, 0.0],
             relocated=['bowl'], direction='toward', demo_key='demo_100303', aug_name='demo_3_aug03', success=False,
             reason='fake', off_abs_sum=1.235386195609803, start_sum=2.6696409202926796),
        dict(mode='independent', distance=0.5, draw=0, success=False, reason='no_collision_free_direction'),
        dict(mode='independent', distance=0.5, draw=1, success=False, reason='no_collision_free_direction'),
        dict(mode='relational', distance=None, skipped='fixture landmark (= independent)'),
    ],
}


def _same_records(got, want, tol=1e-12):
    """Equal record lists: same keys, same values; floats (delta, sums) to tol (the server's numpy may round sin / cos
    differently in the last ulp; any real change of a direction / layout is >> 1e-12)."""
    assert len(got) == len(want)
    for g, w in zip(got, want):
        assert set(g) == set(w), (g, w)
        for k in w:
            if isinstance(w[k], float) or (isinstance(w[k], list) and w[k] and isinstance(w[k][0], float)):
                np.testing.assert_allclose(np.asarray(g[k], float), np.asarray(w[k], float), rtol=0, atol=tol)
            else:
                assert g[k] == w[k], (k, g, w)


# ------------------------------------------------------------------------------------------------ offsets / helpers
def test_offsets_per_object_displacements_with_a_relocated_movable_landmark():
    """3 movable objects A, B, L, each with its own Delta; sub-task 1 carries A onto L, sub-task 2 carries B onto A (A now
    sits on L): the carry of sub-task 1 ends at Delta_L, after its release A's displacement IS Delta_L (sub-task 2's
    carry goes there, not to Delta_A); the transition blending is the linear ramp over `transition` steps."""
    G = _gen()
    T, tr = 40, 4
    dA, dB, dL = np.array([0.03, 0.0, 0.0]), np.array([0.0, -0.05, 0.0]), np.array([-0.04, 0.04, 0.0])
    subs = [_sub(0, 0, 9, 19, 'A', 'L', 'L'), _sub(1, 20, 29, 39, 'B', 'A', 'A')]
    off = G.offsets(T, subs, dict(A=dA, B=dB, L=dL), tr)
    w = np.minimum(1.0, np.arange(1, 11) / tr)[:, None]          # (t - segment start + 1) / transition, capped at 1
    want = np.concatenate([w * dA,                                # approach A: 0 -> Delta_A
                           (1 - w) * dA + w * dL,                 # carry A onto L: -> Delta_L
                           (1 - w) * dL + w * dB,                 # approach B: -> Delta_B
                           (1 - w) * dB + w * dL])                # carry B onto A: A's displacement is now Delta_L
    np.testing.assert_allclose(off, want, rtol=0, atol=1e-15)
    assert np.allclose(off[19], dL) and np.allclose(off[39], dL) and not np.allclose(off[39], dA)
    off_fix = G.offsets(T, [_sub(0, 0, 9, 19, 'A', None, 'stove_region')], dict(A=dA, B=dB, L=dL), tr)
    assert np.allclose(off_fix[9], dA) and np.allclose(off_fix[19:], 0.0)      # a fixture destination: 0


def test_each_order_and_dir_class():
    G = _gen()
    subs = [_sub(0, 0, 5, 9, None, None, None), _sub(1, 10, 15, 19, 'cheese', 'plate', 'plate'),
            _sub(2, 20, 25, 29, 'bowl', None, 'x'), _sub(3, 30, 35, 39, 'cheese', None, 'y')]
    assert G.each_order(subs, ['plate', 'bowl', 'mug', 'cheese']) == ['cheese', 'bowl', 'plate', 'mug']
    d = np.array([0.05, 0.0, 0.0])
    assert G.dir_class(d, G.radial_of((0.1, 0.0), BASE)) == 'away'               # its own ray decides
    assert G.dir_class(d, G.radial_of((-0.7, 0.0), BASE)) == 'toward'
    assert G.dir_class(d, G.radial_of((-0.6, 0.3), BASE)) == 'sideways'


# ------------------------------------------------------------------------------------------------ choose_deltas
CLUSTER = dict(objects=dict(a=(0.00, 0.00, 0.9), b=(0.07, 0.00, 0.9), c=(0.00, 0.07, 0.9), d=(0.07, 0.07, 0.9),
                            e=(0.14, 0.035, 0.9)),
               fixtures=dict(wall=(-0.08, 0.035, 0.9)))


def _choose(scene, seed, dist, objects=None, attempts=32, feasible=None, P=None):
    G = _gen()
    env, ls, P = FakeEnv(scene=scene), _fake_ls(), P or FakeP()
    init = env.inner.state()
    pos0 = {n: p.copy() for n, p in env.inner.pos.items()}
    out = G.choose_deltas(env, ls, P, np.random.default_rng(seed), dist, objects or list(scene['objects']), init,
                          feasible=feasible, attempts=attempts)
    return out, env, pos0, P


def _no_collisions(inner):
    names = list(inner.pos)
    for i, n in enumerate(names):
        for m in names[i + 1:]:
            assert np.linalg.norm(inner.pos[n][:2] - inner.pos[m][:2]) >= inner.radius, (n, m)
        for f, q in inner.fixtures.items():
            assert np.linalg.norm(inner.pos[n][:2] - q[:2]) >= inner.radius, (n, f)


def test_choose_deltas_moves_every_object_by_dist_without_collisions():
    for seed in range(5):
        (deltas, start), env, pos0, _ = _choose(CLUSTER, seed, 0.05)
        assert deltas is not None and list(deltas) == list(CLUSTER['objects'])
        for n, d in deltas.items():
            assert d.shape == (3,) and d[2] == 0.0 and abs(np.linalg.norm(d) - 0.05) < 1e-12
            np.testing.assert_allclose(env.inner.pos[n], pos0[n] + d + [0, 0, 0.002], atol=1e-15)
        np.testing.assert_allclose(start, env.inner.state(), atol=0)                # the returned state = the layout
        _no_collisions(env.inner)                                                     # incl. among the moved objects
        assert len({tuple(np.round(d, 9)) for d in deltas.values()}) == len(deltas)  # one direction per object
    (d1, _), _, _, _ = _choose(CLUSTER, 3, 0.05)
    (d2, _), _, _, _ = _choose(CLUSTER, 3, 0.05)
    (d3, _), _, _, _ = _choose(CLUSTER, 4, 0.05)
    assert all(np.array_equal(d1[n], d2[n]) for n in d1)                            # reproducible from the seed
    assert not all(np.allclose(d1[n], d3[n]) for n in d1)


def test_choose_deltas_tries_each_object_against_the_placed_ones_only():
    """a's only reach-feasible directions land on b's OLD spot: allowed (b moves later), then b avoids a's new place."""
    scene = dict(objects=dict(a=(0.0, 0.0, 0.9), b=(0.08, 0.0, 0.9)))
    calls = []

    def feasible(disp):
        calls.append(sorted(disp))
        return disp['a'][0] > 0.07
    for seed in range(5):
        calls.clear()
        (deltas, _), env, pos0, _ = _choose(scene, seed, 0.08, feasible=feasible)
        assert deltas is not None and deltas['a'][0] > 0.07
        assert np.linalg.norm(env.inner.pos['a'][:2] - pos0['b'][:2]) < 0.06            # a sits where b was
        _no_collisions(env.inner)
        assert ['a'] in calls and calls[-1] == ['a', 'b']                              # partial, then the joint check


def test_choose_deltas_rechecks_the_final_layout():
    """Contacts reported from one side only (a never sees b): the final re-check over every moved object still keeps
    a and b apart."""
    G = _gen()
    sym = _fake_ls()

    def one_sided(inner, name):
        return [h for h in sym.object_collisions(inner, name) if not (name == 'a' and h.startswith('b'))]
    ls = SimpleNamespace(**dict(vars(sym), object_collisions=one_sided))
    scene = dict(objects=dict(b=(0.0, 0.0, 0.9), a=(0.07, 0.0, 0.9)))
    for seed in range(20):
        env = FakeEnv(scene=scene)
        deltas, _ = G.choose_deltas(env, ls, FakeP(), np.random.default_rng(seed), 0.05, ['b', 'a'], env.inner.state())
        assert deltas is not None
        _no_collisions(env.inner)


def test_choose_deltas_gives_up_after_the_attempt_budget():
    (out, _, _, P) = _choose(CLUSTER, 0, 0.60, attempts=7)                          # out of the table bounds always
    assert out == (None, None) and P.calls == 7                                     # one fan per draw (a fails)
    ring = {f'r{i:02d}': (0.5 + 0.05 * np.cos(t), 0.05 * np.sin(t), 0.9)          # b walled in at its distance
            for i, t in enumerate(np.linspace(0, 2 * np.pi, 64, endpoint=False))}
    scene = dict(objects=dict(a=(0.0, 0.0, 0.9), b=(0.5, 0.0, 0.9)), fixtures=ring)
    (out, _, _, P) = _choose(scene, 0, 0.05, attempts=5)
    assert out == (None, None) and P.calls == 10                                    # a placed, b fails: 2 fans per draw
    (out, _, _, P) = _choose(CLUSTER, 0, 0.05, attempts=3, feasible=lambda disp: False)
    assert out == (None, None) and P.calls == 3


# ------------------------------------------------------------------------------------------------ job(): mode each
def test_job_each_records(tmp_path, monkeypatch):
    G = _gen()
    res, eps = run_job(monkeypatch, 'two_movable', ['each'], tmp=tmp_path)
    recs = [r for r in res['results'] if r['mode'] == 'each']
    assert [(r['distance'], r['draw']) for r in recs] == [(d, k) for d in (0.03, 0.08, 0.5) for k in (0, 1)]
    moved = [r for r in recs if 'deltas' in r]
    assert len(moved) == 4 and all(r['reason'] == 'no_collision_free_assignment' and not r['success']
                                   for r in recs if r['distance'] == 0.5)
    scene, subs = SCENES['two_movable']['scene'], SCENES['two_movable']['subtasks']
    pos0 = {n: np.asarray(p, float) for n, p in scene['objects'].items()}
    for i, r in enumerate(moved):
        assert r['relocated'] == ['bowl', 'cheese', 'plate', 'ketchup'] == list(r['deltas']) == list(r['directions'])
        d = {n: np.asarray(v) for n, v in r['deltas'].items()}
        assert all(abs(np.linalg.norm(v) - r['distance']) < 1e-12 and v[2] == 0 for v in d.values())
        assert r['delta'] == r['deltas']['bowl'] and r['direction'] == r['directions']['bowl']     # the first object
        assert r['directions'] == {n: G.dir_class(v, G.radial_of(pos0[n], BASE)) for n, v in d.items()}
        assert r['demo_key'] == f'demo_{100350 + i}' and r['aug_name'] == f'demo_3_aug{50 + i:02d}'
        # disp0 = every object's own Delta (the plate landmark included): the rollout got exactly these offsets
        assert abs(r['off_abs_sum'] - np.abs(G.offsets(T_SRC, subs, d, 10)).sum()) < 1e-12
        init_sum = sum(float(np.sum(p)) for p in pos0.values())
        assert abs(r['start_sum'] - (init_sum + sum(float(v.sum()) for v in d.values()) + 0.002 * 4)) < 1e-12
    again, _ = run_job(monkeypatch, 'two_movable', ['each'], tmp=tmp_path)
    assert json.dumps(again['results']) == json.dumps(res['results'])              # reproducible episode by episode
    ff, _ = run_job(monkeypatch, 'fixture_first', ['each'], tmp=tmp_path)
    r = next(x for x in ff['results'] if x['mode'] == 'each' and 'deltas' in x)
    assert r['relocated'] == ['bowl', 'mug', 'plate'] and r['delta'] == r['deltas']['bowl']


# ------------------------------------------------------------------------------------------------ job(): regression
def test_job_independent_relational_records_unchanged(tmp_path, monkeypatch):
    """The refactored job() reproduces the pre-change records (seeds, draws, deltas, direction classes against st1's
    ray, relocated, keys, offsets / start states handed to the rollout), also with mode each run BEFORE them."""
    assert list(SCENES['distractor_first']['scene']['objects'])[0] != SCENES['distractor_first']['subtasks'][0]['obj']
    for scene, want in PRE_CHANGE_RECORDS.items():
        res, eps = run_job(monkeypatch, scene, ['independent', 'relational'], tmp=tmp_path)
        _same_records(project(res['results']), want)
        assert all('deltas' not in r and 'directions' not in r for r in res['results'])
        both, _ = run_job(monkeypatch, scene, ['each', 'independent', 'relational'], tmp=tmp_path)  # each first
        _same_records(project([r for r in both['results'] if r['mode'] != 'each']), want)
        keys = [r['demo_key'] for r in both['results'] if 'demo_key' in r]
        assert len(set(keys)) == len(keys)                                          # disjoint key bands
        assert all(int(r['demo_key'][5:]) % 100 >= 50 for r in both['results'] if r['mode'] == 'each' and 'demo_key' in r)


def test_main_checks_the_each_key_bands(monkeypatch, tmp_path):
    G = _gen()
    base = ['gen_aug_demos.py', '--bpp-root', 'b', '--tools', 't', '--manifest', 'm', '--out', str(tmp_path)]
    for argv, match in ((['--modes', 'each', '--draws', '26', '--distances', '0.03', '0.05'], 'demo-key band'),
                        (['--modes', 'independent', 'relational', 'each', '--draws', '9', '--distances', '0.03', '0.05',
                          '0.08'], 'demo-key band'),
                        (['--modes', 'each', '--each-attempts', '0'], 'must be >= 1')):
        monkeypatch.setattr(sys, 'argv', base + argv)
        with pytest.raises(SystemExit, match=match):
            G.main()
    monkeypatch.setattr(sys, 'argv', base + ['--modes', 'eachh'])
    with pytest.raises(SystemExit):                                                 # argparse: not one of MODES
        G.main()
