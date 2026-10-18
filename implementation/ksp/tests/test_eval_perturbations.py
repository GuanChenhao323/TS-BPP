import numpy as np

from ksp.eval import perturbations as pb

STAGES = ["Grasp bowl_1", "Place bowl_1 plate_1"]
OBJECTS = ["bowl_1", "plate_1", "cheese_1"]


class FakeOps:
    """Records simulator writes; collisions configurable per call."""

    def __init__(self, collide_first=0, stage_vals=(False, False)):
        self.log = []
        self.collide_first = collide_first
        self.calls = 0
        self.sv = np.asarray(stage_vals, bool)
        self.poses = {}

    def teleport(self, name, pos, quat):
        self.log.append(("teleport", name, np.asarray(pos).copy()))
        self.poses[name] = np.asarray(pos).copy()

    def collisions(self, name):
        self.calls += 1
        return ["other_body"] if self.calls <= self.collide_first else []

    def set_articulation(self, site, q):
        self.log.append(("articulation", site, q))

    def close_value(self, site):
        return 0.0025

    def entity_position(self, name):
        return np.zeros(3)

    def turnoff_value(self, name):
        return -0.0025

    def set_object_joints(self, name, q):
        self.log.append(("joints", name, q))

    def stage_values(self):
        return self.sv


def snap(eef, bowl, grasped=False, stage=(False, False)):
    obj = np.array([bowl, [0.1, 0.2, 0.9], [-0.1, -0.15, 0.9]], dtype=float)
    return dict(eef_pos=np.asarray(eef, float), obj_pos=obj, obj_quat=np.tile([1.0, 0, 0, 0], (3, 1)),
                grasped=np.array([grasped, False, False]), stage_values=np.asarray(stage, bool))


def test_select_target_stage():
    assert pb.select_target_stage(STAGES, "P1")[:2] == (0, "grasp")
    chain = ["Open wooden_cabinet_1_middle_region", "Grasp cream_cheese_1", "Place cream_cheese_1 flat_stove_1_cook_region"]
    assert pb.select_target_stage(chain, "P4")[:2] == (0, "open")
    push = ["Touch plate_1", "Place plate_1 main_table_stove_front_region", "Grasp bowl_1", "Place bowl_1 plate_1"]
    assert pb.select_target_stage(push, "P4")[:2] == (1, "place")
    assert pb.select_target_stage(chain, "P1")[:2] == (1, "grasp")


def test_p1_triggers_after_hold_and_overrides_gripper():
    p = pb.Perturber(pb.PerturbationPlan("P1", seed=0), STAGES, OBJECTS)
    ops = FakeOps()
    outs = []
    for t in range(20):
        grasped = 5 <= t
        outs.append(p.step(t, snap([0, 0, 1], [0, 0, 0.9], grasped=grasped), ops))
    assert p.record["trigger_step"] == 10  # 6 consecutive grasped snapshots: t = 5..10
    assert outs[:10] == [None] * 10
    assert outs[10:20] == [-1.0] * 10
    assert p.record["applied"] and p.record["next_unsatisfied_after"] == 0


def test_p2_displacement_collision_retry_and_once_only():
    p = pb.Perturber(pb.PerturbationPlan("P2", seed=3), STAGES, OBJECTS)
    ops = FakeOps(collide_first=2)
    assert p.step(0, snap([0.3, 0.3, 1.2], [0, 0, 0.9]), ops) is None
    assert not p.record["triggered"]
    p.step(1, snap([0.0, 0.05, 0.95], [0, 0, 0.9]), ops)
    r = p.record
    assert r["triggered"] and r["applied"] and r["trigger_step"] == 1
    moved = np.asarray(r["details"]["to_pos"]) - np.asarray(r["details"]["from_pos"])
    np.testing.assert_allclose(np.linalg.norm(moved[:2]), 0.04, atol=1e-9)
    assert r["details"]["directions_tried"] == 3
    n_tel = len(ops.log)
    p.step(2, snap([0.0, 0.05, 0.95], [0, 0, 0.9]), ops)
    assert len(ops.log) == n_tel  # fires once
    # deterministic in the seed
    p2 = pb.Perturber(pb.PerturbationPlan("P2", seed=3), STAGES, OBJECTS)
    p2.step(0, snap([0.3, 0.3, 1.2], [0, 0, 0.9]), FakeOps())
    p2.step(1, snap([0.0, 0.05, 0.95], [0, 0, 0.9]), FakeOps(collide_first=2))
    assert p2.record["details"] == r["details"]


def test_p2_not_when_grasped_and_range():
    p = pb.Perturber(pb.PerturbationPlan("P2", seed=1, params=dict(distance_range_m=[0.03, 0.08])), STAGES, OBJECTS)
    ops = FakeOps()
    p.step(0, snap([0, 0, 0.95], [0, 0, 0.9], grasped=True), ops)
    assert not p.record["triggered"]
    p.step(1, snap([0, 0, 0.95], [0, 0, 0.9]), ops)
    assert 0.03 <= p.record["details"]["distance_m"] <= 0.08


def test_p3_drop_after_lift():
    p = pb.Perturber(pb.PerturbationPlan("P3", seed=5), STAGES, OBJECTS)
    ops = FakeOps()
    out = p.step(0, snap([0, 0, 0.95], [0, 0, 0.90]), ops)
    out = p.step(1, snap([0, 0, 0.97], [0, 0, 0.93], grasped=True), ops)
    assert out is None and not p.record["triggered"]
    out = p.step(2, snap([0, 0, 1.0], [0, 0, 0.96], grasped=True), ops)
    r = p.record
    assert r["applied"] and r["trigger_step"] == 2 and out == -1.0
    to = np.asarray(r["details"]["to_pos"])
    np.testing.assert_allclose(to[2], 0.905)
    others = np.array([[0.1, 0.2], [-0.1, -0.15]])
    assert np.min(np.linalg.norm(others - to[:2], axis=1)) >= 0.08
    lo_x, hi_x, lo_y, hi_y = pb.table_bounds(np.array([[0, 0], [0.1, 0.2], [-0.1, -0.15]]), 0.05)
    assert lo_x <= to[0] <= hi_x and lo_y <= to[1] <= hi_y


def test_p4_open_and_place_reversal():
    chain = ["Open cab_1_middle_region", "Grasp cheese_1", "Place cheese_1 stove_1"]
    p = pb.Perturber(pb.PerturbationPlan("P4", seed=0, params=dict(stable_steps=3)), chain, OBJECTS)
    ops = FakeOps(stage_vals=(False, False, False))
    for t in range(3):
        s = snap([0, 0, 1], [0, 0, 0.9], stage=(True, False, False))
        s["anchor_pos"] = np.array([0, 0, 1.0])  # EEF still at the drawer
        p.step(t, s, ops)
    assert not p.record["triggered"]
    s = snap([0, 0, 1], [0, 0, 0.9], stage=(True, False, False))
    s["anchor_pos"] = np.array([0.3, 0, 1.0])
    p.step(3, s, ops)
    assert p.record["applied"] and ops.log[-1] == ("articulation", "cab_1_middle_region", 0.0025)
    assert p.record["next_unsatisfied_after"] == 0

    pl = pb.Perturber(pb.PerturbationPlan("P4", seed=0, params=dict(stable_steps=2)), STAGES, OBJECTS)
    ops = FakeOps()
    pl.step(0, snap([0, 0, 1], [0, 0, 0.9]), ops)  # initial pose recorded
    for t in range(1, 4):
        pl.step(t, snap([0.5, 0, 1.2], [0.1, 0.2, 0.95], stage=(False, True)), ops)
    assert pl.record["applied"] and pl.record["trigger_step"] == 2
    np.testing.assert_allclose(ops.poses["bowl_1"], [0, 0, 0.902])


def test_next_unsatisfied_sequence():
    v = np.zeros((10, 2), bool)
    v[2:5, 0] = True
    v[5:, 1] = True
    v[7:9, 1] = False
    seq = pb.next_unsatisfied_sequence(v, STAGES, start=1)
    assert seq == [[1, 0], [2, 1], [5, 2], [7, 0], [9, 2]]


def test_p4_turnon_reversal():
    stages = ["Turnon flat_stove_1", "Grasp bowl_1", "Place bowl_1 flat_stove_1_cook_region"]
    p = pb.Perturber(pb.PerturbationPlan("P4", seed=0, params=dict(stable_steps=1)), stages, OBJECTS)
    ops = FakeOps(stage_vals=(False, False, False))
    s = snap([0, 0, 1], [0, 0, 0.9], stage=(True, False, False))
    s["anchor_pos"] = np.array([0.5, 0.5, 1.0])
    p.step(0, s, ops)
    assert p.record["applied"] and ops.log[-1] == ("joints", "flat_stove_1", -0.0025)
