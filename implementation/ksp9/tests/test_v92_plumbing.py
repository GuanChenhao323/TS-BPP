"""v9.2 plumbing on CPU: robot-invisible rendering helpers (ksp9.eval.hidden_geoms, tools/data256 render_world /
world_stats), world-image orientation, plateau G-a gate."""
import importlib.util
from pathlib import Path

import numpy as np

from ksp9 import diagnostics as G
from ksp9 import eval as k9e

REPO = Path(__file__).resolve().parents[3]


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class FakeModel:
    """geoms 0, 1: robot (robot0_link, gripper0_finger), 2: mount, 3: object, 4: table."""
    bodies = ['robot0_link1', 'gripper0_finger', 'mount0_base', 'obj_bowl', 'table']

    def __init__(self):
        self.ngeom = 5
        self.geom_rgba = np.tile(np.array([0.5, 0.5, 0.5, 1.0]), (5, 1))
        self.geom_rgba[3] = [1, 0, 0, 1]
        self.geom_group = np.array([1, 1, 1, 1, 1])
        self.geom_matid = np.array([2, 3, -1, 4, 5])
        self.geom_bodyid = np.arange(5)

    def body_id2name(self, i):
        return self.bodies[i]


class FakeSim:
    """Renders a robot band (rows 0-1) when the robot geoms are visible and an object pixel whose brightness is the
    state; segmentation marks the same pixels."""

    def __init__(self):
        self.model = FakeModel()
        self.state = 0.0

    def set_state_from_flattened(self, s):
        self.state = float(s[0])

    def forward(self):
        pass

    def _visible(self, g):
        return self.model.geom_group[g] != k9e.HIDDEN_GROUP and self.model.geom_rgba[g, 3] > 0

    def render(self, camera_name, width, height, depth=False, segmentation=False):
        img = np.zeros((height, width, 3), np.uint8)
        seg = np.zeros((height, width, 2), np.int32)
        seg[..., 0], seg[..., 1] = k9e.MJ_OBJ_GEOM, 4
        img[height - 1, 0] = int(self.state)                       # the object (bottom row in raw orientation)
        seg[height - 1, 0, 1] = 3
        for g in (0, 1):
            if self._visible(g):
                img[g, :] = 255
                seg[g, :, 1] = g
        return seg if segmentation else img


def test_hidden_geoms_hides_and_restores():
    m = FakeModel()
    before = (m.geom_rgba.copy(), m.geom_group.copy(), m.geom_matid.copy())
    ids = k9e.robot_geom_ids(m.bodies, k9e.HIDE_BODY_PREFIXES)
    assert ids.tolist() == [0, 1, 2]
    with k9e.hidden_geoms(m, ids):
        assert (m.geom_rgba[ids, 3] == 0).all() and (m.geom_group[ids] == k9e.HIDDEN_GROUP).all()
        assert (m.geom_matid[ids] == -1).all() and m.geom_matid[3] == 4 and m.geom_rgba[3, 3] == 1
    assert all(np.array_equal(a, b) for a, b in zip(before, (m.geom_rgba, m.geom_group, m.geom_matid)))
    try:
        with k9e.hidden_geoms(m, ids):
            raise RuntimeError('render failed')
    except RuntimeError:
        pass
    assert np.array_equal(before[1], m.geom_group)                                  # restored on errors too


def test_orient_image_matches_mask_flip():
    img = np.zeros((4, 4, 3), np.uint8)
    img[0, 1] = [10, 20, 30]
    mask = (img[..., 0] > 0).astype(np.uint8)
    out = k9e.orient_image(img, 'vertical')
    assert out.shape == (3, 4, 4)
    assert np.array_equal(out[0] > 0, k9e.orient_mask(mask, 'vertical') > 0)


def test_render_world_hides_robot_keeps_state_mapping_and_convention():
    rc = _load('render_core_t', REPO / 'tools/data256/render_core.py')
    r = rc.DemoRenderer.__new__(rc.DemoRenderer)
    sim = FakeSim()
    r.env = type('W', (), {})()
    r.env.env = type('I', (), {})()
    r.env.env.sim = sim
    r.masker = type('M', (), {'conv': -1})()
    r.size = 6
    T = 5
    states = np.arange(T, dtype=np.float64)[:, None] * 10.0
    joints = np.zeros((T, 7))
    states = np.concatenate([states, np.zeros((T, 7))], 1)
    out, info = r.render_world(states, np.zeros((T, 7)), joints, check_every=2)
    assert info['post_action_state_mapping'] and info['leak_px_max'] == 0 and info['hidden_geoms'] == 3
    assert out.shape == (T, 6, 6, 3)
    assert out[:, 0].max() == int(states[-1, 0])                    # flipped: the object row is now row 0
    assert out[:, -2:].max() == 0                                   # no robot band (it would be rows 4-5 after flip)
    assert [int(out[t, 0, 0, 0]) for t in range(T)] == [10, 20, 30, 40, 40]   # frame t <- states[t+1], last <- T-1
    assert sim.model.geom_group[0] == 1 and sim.model.geom_rgba[0, 3] == 1      # restored after rendering


def test_world_stats():
    r256 = _load('render256_t', REPO / 'tools/data256/render256.py')
    w = np.zeros((12, 4, 4, 3), np.uint8)
    w[11, 0, 0] = 50
    rgb = w.copy()
    rgb[:, 3] = 200                                                  # the robot (masked) differs
    mask = np.zeros((12, 4, 4), np.uint8)
    mask[:, 3] = 1
    st = r256.world_stats(w, rgb, mask)
    assert st['first_frames_maxdiff'] == 0 and st['outside_mask_absdiff'] == 0.0
    assert abs(st['still_pair_frac'] - 10 / 11) < 1e-9


def test_gate_a_plateau():
    stats = dict(K_median_chain=4.0, K_teacher_median_chain=4.0, K_median_combination=3.5,
                 K_teacher_median_combination=3.0, jaccard=0.85, recall=0.9, k_acc=0.5, overshoot=0.3,
                 jaccard_speed_0_5=0.6, dp_within=0.9, dp_wrong=0.05, dp_overshoot=0.1, dp_median=0.05)
    g = G.gate_a_plateau(stats)                     # §15.9.4: integer k_acc / overshoot are reference columns only
    assert g['passed'] and g['speed_0_5_jaccard'] == 0.6 and g['reference']['k_acc'] == 0.5
    for bad in (dict(dp_within=0.8), dict(dp_wrong=0.12), dict(dp_overshoot=0.2)):
        assert not G.gate_a_plateau(dict(stats, **bad))['passed']
    g = G.gate_a_plateau(dict(stats, K_median_chain=3.0))
    assert not g['passed'] and not g['checks']['K_chain_eq_teacher']
    assert G.plateau_starts([0, 0, 1, 1, 0, 1, 0]) == [4, 6]


def test_check_vit_input_rejects_raw_and_double_normalised():
    rng = np.random.default_rng(0)
    raw = rng.uniform(0, 1, (2, 3, 8, 8))
    mean = np.array([0.48145466, 0.4578275, 0.40821073])[None, :, None, None]
    std = np.array([0.26862954, 0.26130258, 0.27577711])[None, :, None, None]
    once = (raw - mean) / std
    G.check_vit_input(once)
    for bad in (raw, raw * 255, (once - mean) / std):
        try:
            G.check_vit_input(bad)
        except ValueError:
            continue
        raise AssertionError('not rejected')


class _Track:
    def __init__(self, T=60):
        self.obj_pos = np.zeros((T, 2, 3))
        self.obj_pos[20:35, 0, 0] = np.linspace(0, 0.2, 15)          # object 0 carried during frames 20-34
        self.obj_pos[35:, 0, 0] = 0.2
        self.obj_quat = np.tile([1.0, 0, 0, 0], (T, 2, 1))
        self.held = np.zeros((T, 2), bool)
        self.held[18:36, 0] = True
        self.joints = np.zeros((T, 0))


def test_teacher_phase_and_pause_long_split():
    tr = G.teacher_transit_frames(_Track())
    assert not tr[:10].any() and tr[25] and not tr[50:].any()
    assert G.classify_pauses([[5, 100], [26, 100]], tr) == ['plateau', 'transit']
    split = _load('pause_split_t', REPO / 'tools/ksp9/k9_pause_split.py')
    metas = [dict(transform=dict(name='pause_long', warp=dict(pauses=p)), prompt_episode_uid='u', success=s)
             for p, s in (([[5, 100], [50, 100]], True), ([[26, 100], [30, 100]], False), ([[5, 1], [26, 1]], True))]
    res = split.split_trials(metas, lambda uid: tr)
    assert res['plateau']['trials'] == 1 and res['plateau']['success_pct'] == 100.0
    assert res['transit']['success_pct'] == 0.0 and res['mixed']['trials'] == 1


def test_dp_metrics_on_synthetic_errors():
    # 90 rows within 0.25, 4 edge rows at -0.02 (end of transit vs start of the next plateau: fine under §15.9),
    # 3 wrong-plateau rows (-1), 3 overshoots (+0.5)
    dp = np.r_[np.full(86, 0.0), np.full(4, -0.02), np.full(3, -1.0), np.full(3, 0.5), np.full(4, 0.1)]
    m = G.dp_metrics(dp)
    assert m['dp_n'] == 100 and m['dp_within'] == 0.94 and m['dp_wrong'] == 0.03 and m['dp_overshoot'] == 0.03
    assert m['dp_undershoot'] == 0.03 and m['dp_median'] == 0.0
    assert G.dp_metrics([])['dp_within'] is None


class _MoveTrack:
    """Object 0 carried 0.3 m along x with an ease-in / ease-out (slow start, fast middle) over frames 40-79; a drawer
    joint opens 0.15 m over frames 120-139; object 1 never moves."""

    def __init__(self, T=200):
        self.obj_pos = np.zeros((T, 2, 3))
        u = (1 - np.cos(np.linspace(0, np.pi, 41))) / 2
        self.obj_pos[40:81, 0, 0] = 0.3 * u
        self.obj_pos[81:, 0, 0] = 0.3
        self.joints = np.zeros((T, 1))
        self.joints[120:141, 0] = np.linspace(0, 0.15, 21)
        self.joints[141:, 0] = 0.15
        self.obj_quat = np.tile([1.0, 0, 0, 0], (T, 2, 1))
        self.held = np.zeros((T, 2), bool)


def test_object_rho_reference():
    frames = np.arange(10) * 20                                       # chunk j shows frame 20 j
    phase = np.array([0, 0, 1, 1, 0, 0, 1, 0, 0, 0])                  # transits: chunks 2-3 (frames 40, 60), chunk 6
    kk = np.array([0, 0, 0, 0, 1, 1, 1, 2, 2, 2])
    r = G.object_rho(_MoveTrack(), frames, phase, kk)
    assert (r[phase == 0] == 0).all()
    # transit 0 window: frame 20 (chunk 1) .. frame 80 (chunk 4); object 0 path length fraction at frames 40 / 60
    assert r[2] == pytest_approx(0.0) and r[3] == pytest_approx(0.5)
    # transit 1 window: frame 100 .. 140: the drawer joint (0.15) is the mover; frame 120 -> 0 of its path
    assert r[6] == pytest_approx(0.0)
    r2 = G.object_rho(_MoveTrack(), frames + 10, phase, kk)           # frame 130 -> half of the drawer stroke
    assert r2[6] == pytest_approx(0.5)
    still = _MoveTrack(); still.obj_pos[:] = 0; still.joints[:] = 0
    assert np.isnan(G.object_rho(still, frames, phase, kk)[phase == 1]).all()
    m = G.object_ref_metrics([1.0, 1.4, 2.0, 0.5], [1.3, 1.4, 2.0, 0.5], [1.0, 1.5, np.nan, 0.1])
    assert m['obj_n'] == 3 and m['obj_undefined'] == 1
    assert m['obj_within_star'] == pytest_approx(2 / 3) and m['obj_within_self'] == pytest_approx(1 / 3)
    assert m['obj_over_star'] == pytest_approx(1 / 3) and m['obj_under_star'] == 0.0


def pytest_approx(x):
    import pytest
    return pytest.approx(x, abs=1e-9)


def test_gate_a_prime_on_training_log():
    rows = [dict(step=s, geo_dp_within=0.8 if s <= 500 else 0.1) for s in range(1, 1001, 50)]
    g = G.gate_a_prime(rows)
    assert g['passed'] and g['geo_dp_within'] == pytest_approx(0.8) and g['n_rows'] == 10
    assert not G.gate_a_prime([dict(step=1, geo_dp_within=0.6)])['passed']
    assert not G.gate_a_prime([dict(step=1)])['passed']
