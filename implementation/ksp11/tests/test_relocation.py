"""ksp11.relocation (relational relocation, runbook Phase 1e Phase 2 item 4): landmark parsing on the 10 held-out Combination
task names, landmark resolution to the env objects, the shared displacement, collision / bounds handling (CPU, fake ops)."""
import numpy as np
import pytest

from ksp11 import relocation as RL

COMB = {  # task name -> expected landmark object (None = the grasp target moves alone)
    'pick_up_the_black_bowl_from_table_center_and_place_it_on_the_cookie_box': None,
    'pick_up_the_black_bowl_in_the_top_drawer_of_the_wooden_cabinet_and_place_it_on_the_plate': None,
    'pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_in_the_black_bowl_next_to_the_ramekin': 'cookies_1',
    'pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_stove': 'plate_1',
    'pick_up_the_black_bowl_on_the_cookie_box_and_place_it_in_the_black_bowl_on_the_wooden_cabinet': 'cookies_1',
    'pick_up_the_black_bowl_on_the_cookie_box_and_place_it_on_the_wooden_cabinet': 'cookies_1',
    'pick_up_the_black_bowl_on_the_plate_and_place_it_in_the_black_bowl_on_the_table_center': 'plate_1',
    'pick_up_the_black_bowl_on_the_plate_and_place_it_on_the_table_center': 'plate_1',
    'pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_ramekin': None,
    'pick_up_the_black_bowl_on_the_wooden_cabinet_and_place_it_between_the_plate_and_the_ramekin': None,
}
MOVABLE = ['akita_black_bowl_1', 'akita_black_bowl_2', 'cookies_1', 'glazed_rim_porcelain_ramekin_1', 'plate_1']
STAGES = ['Grasp akita_black_bowl_1', 'Place akita_black_bowl_1 cookies_1']


def test_landmarks_of_the_held_out_combination_tasks():
    got = {t: RL.relational_targets(t, STAGES, MOVABLE)['landmark'] for t in COMB}
    assert got == COMB
    assert sum(v is not None for v in got.values()) == 6               # runbook: 6 of 10 tasks have a movable landmark
    t = RL.relational_targets('pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_ramekin', STAGES, MOVABLE)
    assert t['target'] == 'akita_black_bowl_1' and t['phrase'] == 'stove' and t['reason'].startswith('fixture')
    t = RL.relational_targets('pick_up_the_black_bowl_from_table_center_and_place_it_on_the_cookie_box', STAGES, MOVABLE)
    assert t['phrase'] is None and t['reason'] == 'no_relation_in_pickup_clause'


def test_black_bowl_landmark_is_the_other_bowl_and_unknown_target_is_reported():
    lm, why = RL.resolve_landmark('black_bowl', MOVABLE, 'akita_black_bowl_1')
    assert lm == 'akita_black_bowl_2' and why == 'ok'
    t = RL.relational_targets('x_on_the_plate_and_y', ['Place a b'], MOVABLE)
    assert t['target'] is None and t['reason'] == 'no_movable_grasp_target'


class FakeOps:
    def __init__(self, collide_first=0):
        self.pos, self.calls, self.collide_first, self.n = {}, [], int(collide_first), 0

    def teleport(self, name, pos, quat):
        self.pos[name] = np.asarray(pos, float)
        self.calls.append(name)

    def collisions(self, name):
        self.n += 1
        return self.n <= self.collide_first              # the first k collision checks report a collision


CFG = dict(distance_m=0.05, n_directions=8, lift_m=0.002, table_margin_m=0.10)


def _snap():
    pos = np.array([[0.0, 0.0, 0.9], [0.2, 0.1, 0.9], [-0.1, 0.05, 0.9], [0.1, -0.15, 0.9], [-0.05, 0.0, 0.9]])
    return dict(obj_pos=pos, obj_quat=np.tile([1.0, 0, 0, 0], (5, 1)))


def test_shared_displacement_moves_target_and_landmark_together_and_keeps_the_rest():
    targets = RL.relational_targets('pick_up_the_black_bowl_on_the_plate_and_place_it_on_the_table_center', STAGES, MOVABLE)
    plan = RL.relational_plan(np.random.default_rng(0), MOVABLE, _snap()['obj_pos'], targets, CFG)
    assert plan['group'] == ['akita_black_bowl_1', 'plate_1'] and plan['displacements'].shape == (8, 3)
    ops = FakeOps(collide_first=1)
    rec = RL.apply_relational(plan, _snap(), ops, CFG)
    assert rec['applied'] and rec['tried'] == 2 and rec['landmark'] == 'plate_1' and rec['mode'] == 'relational'
    a, b = rec['objects']
    da = np.subtract(a['to_pos'], a['from_pos'])
    db = np.subtract(b['to_pos'], b['from_pos'])
    assert np.allclose(da, db) and np.isclose(np.linalg.norm(da[:2]), 0.05) and np.isclose(da[2], 0.002)
    assert set(ops.pos) == {'akita_black_bowl_1', 'plate_1'}            # the distractor bowl / others never move


def test_no_landmark_moves_the_target_alone_and_failure_restores_everything():
    targets = RL.relational_targets('pick_up_the_black_bowl_on_the_stove_and_place_it_on_the_ramekin', STAGES, MOVABLE)
    plan = RL.relational_plan(np.random.default_rng(1), MOVABLE, _snap()['obj_pos'], targets, CFG)
    assert plan['group'] == ['akita_black_bowl_1']
    ops = FakeOps(collide_first=100)
    rec = RL.apply_relational(plan, _snap(), ops, CFG)
    assert rec['applied'] is False and rec['reason'] == 'no_shared_collision_free_direction'
    assert np.allclose(ops.pos['akita_black_bowl_1'], _snap()['obj_pos'][0])   # restored


def test_modes():
    assert RL.MODES == ('independent', 'relational')


class ListOps(FakeOps):
    """object_collisions-like: lists of touching bodies; the target touches the landmark (and vice versa)."""

    def collisions(self, name):
        return ['plate_1_main'] if name == 'akita_black_bowl_1' else ['akita_black_bowl_1_main']


def test_contacts_between_group_members_are_ignored():
    targets = RL.relational_targets('pick_up_the_black_bowl_next_to_the_plate_and_place_it_on_the_stove', STAGES, MOVABLE)
    plan = RL.relational_plan(np.random.default_rng(2), MOVABLE, _snap()['obj_pos'], targets, CFG)
    rec = RL.apply_relational(plan, _snap(), ListOps(), CFG)
    assert rec['applied'] and rec['tried'] == 1 and rec['landmark'] == 'plate_1'
