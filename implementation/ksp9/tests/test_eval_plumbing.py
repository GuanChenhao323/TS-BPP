"""v9 eval plumbing (ksp9.eval, pure parts): robot masks from MuJoCo segmentation, flip calibration, relocation,
trace summaries, and the eval_run argument rules for --policy-kind ksp9."""
import importlib.util
from pathlib import Path

import numpy as np

from ksp9 import eval as V

TOOLS = Path(__file__).resolve().parents[3] / 'tools'


def test_robot_mask_from_segmentation():
    bodies = ['world', 'robot0_link1', 'robot0_link2', 'gripper0_finger', 'bowl_1_main', None]
    ids = V.robot_geom_ids(bodies)
    assert ids.tolist() == [1, 2, 3]
    seg = np.zeros((4, 4, 2), np.int64)
    seg[..., 0] = V.MJ_OBJ_GEOM
    seg[0, 0, 1] = 2
    seg[1, 1, 1] = 4                       # bowl
    seg[2, 2] = (6, 3)                     # not a geom (objtype 6) with a robot id
    m = V.mask_from_segmentation(seg, ids)
    assert m.dtype == np.uint8 and m.sum() == 1 and m[0, 0] == 1
    assert V.mask_from_segmentation(np.array([[1, 4]]), ids).tolist() == [[1, 0]]


def test_flip_calibration():
    ref = np.zeros((8, 8), np.uint8); ref[6:, 2:4] = 1
    rendered = ref[::-1].copy()
    out = V.best_flip(rendered, ref)
    assert out['flip'] == 'vertical' and out['iou'] == 1.0
    assert V.mask_iou(np.zeros((2, 2)), np.zeros((2, 2))) == 1.0


class FakeOps:
    def __init__(self, blocked=()):
        self.blocked = set(blocked)
        self.pose = {}
        self.calls = 0

    def teleport(self, name, pos, quat):
        self.pose[name] = np.asarray(pos).copy()

    def collisions(self, name):
        self.calls += 1
        return ['x'] if self.calls in self.blocked else []


def test_relocation_moves_objects_five_cm_collision_free():
    names = ['bowl_1', 'plate_1', 'cabinet_1']
    pos = np.array([[0.0, 0.0, 0.9], [0.2, 0.1, 0.9], [-0.3, 0.2, 0.9]])
    snap = dict(obj_pos=pos, obj_quat=np.tile([1.0, 0, 0, 0], (3, 1)))
    plan = V.relocation_plan(np.random.default_rng(0), names, pos, ['bowl_1', 'plate_1', 'missing'])
    assert [p['name'] for p in plan] == ['bowl_1', 'plate_1']
    ops = FakeOps(blocked={1})
    rec = V.apply_relocation(plan, snap, ops)
    assert rec['applied'] and all(o['applied'] for o in rec['objects'])
    for o in rec['objects']:
        d = np.asarray(o['to_pos'])[:2] - np.asarray(o['from_pos'])[:2]
        assert abs(np.linalg.norm(d) - 0.05) < 1e-9
    assert rec['objects'][0]['tried'] >= 2                # the first (colliding) direction was rejected
    again = V.relocation_plan(np.random.default_rng(0), names, pos, ['bowl_1'])
    assert np.allclose(again[0]['candidates'], plan[0]['candidates'])   # seeded


def test_trace_summary():
    rows = [dict(k_star=np.array([0, 1]), rho_t=np.array([0.1, 0.5]), beta=0.3, s=np.zeros((2, 3)), pi=np.ones((2, 3)) / 3),
            dict(k_star=np.array([1, 0]), rho_t=np.array([0.2, 0.1]), beta=0.3, s=np.ones((2, 3)), pi=np.ones((2, 3)) / 3)]
    arr = V.summarize_trace([0, 12], rows, 1)
    assert arr['k_star'].tolist() == [1, 0] and arr['s'].shape == (2, 3)
    sm = V.trace_summary(arr)
    assert sm['k_star_back_steps'] == 1 and sm['calls'] == 2 and abs(sm['beta'] - 0.3) < 1e-6


def _eval_run():
    spec = importlib.util.spec_from_file_location('ksp_eval_run_k9', TOOLS / 'ksp' / 'eval_run.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_eval_run_accepts_ksp9_and_rejects_ksp7_flags():
    from types import SimpleNamespace as NS
    er = _eval_run()
    assert 'ksp9' in er.POLICY_KINDS
    ok = NS(policy_kind='ksp9', batching='auto', keep_application='auto')
    assert er.ksp7_argument_errors(ok) is None
    assert 'by-prompt' in er.ksp7_argument_errors(NS(policy_kind='ksp9', batching='native'))
    assert er.ksp7_argument_errors(NS(policy_kind='ksp9', key_swap=True)) is not None
    assert er.ksp7_argument_errors(NS(policy_kind='bpp', ksp9_no_ema=True)) is not None


def test_canonical_256_path_map_and_reference_swap():
    from ksp9.imagesrc import _replace_refs, map_path
    rm = {'from': '/data/x/canonical', 'to': '/data/x/canonical_256'}
    assert map_path('/data/x/canonical/libero_gen/a/b_demo.hdf5', rm) == '/data/x/canonical_256/libero_gen/a/b_demo.hdf5'
    assert map_path('/p/q.hdf5', None) == '/p/q.hdf5'

    class Holder:
        pass
    old, new = object(), object()
    h = Holder(); h.arr = old; h.buf = {'agentview_rgb': old, 'ee_pos': 1}; h.inner = Holder(); h.inner.d = {'k': old}
    assert _replace_refs(h, old, new) == 3
    assert h.arr is new and h.buf['agentview_rgb'] is new and h.inner.d['k'] is new and h.buf['ee_pos'] == 1
