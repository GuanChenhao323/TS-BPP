"""Pure tests for the v8 Tier-1 effect-key compiler (ksp7.effects)."""

import numpy as np

from ksp7.effects import (KIND_FINAL, KIND_GRASP, KIND_RELEASE, effect_plan, query_labels, to_prompt_plan)

I6 = [1, 0, 0, 0, 1, 0]


def demo(T=200, close=60, open_=140, carry=0.2, extra_closes=()):
    """Pick-and-place: approach, close at `close`, carry `carry` m in x, open at `open_`, retreat."""
    a = np.zeros((T, 10))
    a[:, 3:9] = I6
    a[:, 9] = -1.0
    a[close:open_, 9] = 1.0
    for c0, c1 in extra_closes:
        a[c0:c1, 9] = 1.0
    pos = np.zeros((T, 3))
    pos[:, 2] = 0.1
    if open_ > close:
        pos[close:open_, 0] = np.linspace(0, carry, open_ - close)
        pos[open_:, 0] = carry
    ori = np.tile(I6, (T, 1)).astype(float)
    return a, pos, ori


def test_pick_and_place_gives_grasp_release_and_goal():
    a, pos, ori = demo(T=170)                # release 29 steps before the end -> it is the goal
    ep = effect_plan(a, pos, ori)
    assert ep.kinds.tolist() == [KIND_GRASP, KIND_RELEASE] and ep.event_steps.tolist() == [60, 140]
    assert (ep.pre_steps == ep.event_steps - 10).all() and (ep.post_steps == ep.event_steps + 10).all()
    a2, pos2, ori2 = demo(T=300)             # long tail after the release -> explicit final key
    assert effect_plan(a2, pos2, ori2).kinds.tolist() == [KIND_GRASP, KIND_RELEASE, KIND_FINAL]


def test_pauses_and_tempo_do_not_change_the_keys():
    a, pos, ori = demo()
    T = len(a)
    idx = np.r_[np.arange(0, 30), np.full(80, 30), np.arange(30, T)]       # 4 s pause before the grasp
    ep0, ep1 = effect_plan(a, pos, ori), effect_plan(a[idx], pos[idx], ori[idx])
    assert ep1.kinds.tolist() == ep0.kinds.tolist() and ep1.n == ep0.n
    slow = np.repeat(np.arange(T), 2)                                        # x0.5 tempo
    assert effect_plan(a[slow], pos[slow], ori[slow]).kinds.tolist() == ep0.kinds.tolist()


def test_failed_grasp_and_retry_are_rejected():
    # a short close-open at the grasp spot (failed grasp), then the real grasp at the same spot
    a, pos, ori = demo(T=180, close=80, open_=160, extra_closes=[(40, 46)])
    ep = effect_plan(a, pos, ori)
    assert ep.kinds.tolist() == [KIND_GRASP, KIND_RELEASE] and ep.event_steps[0] == 80
    assert [p['reason'] for p in ep.pairs] == ['short', None]
    # a grasp that lifts 4 cm, drops the object and re-grasps at the same spot: rule (c)
    a, pos, ori = demo(T=190, close=90, open_=170)
    a[30:60, 9] = 1.0
    pos[30:60, 2] = 0.1 + np.linspace(0, 0.04, 30)                          # lifted while closed
    pos[60:90, 2] = 0.1
    ep = effect_plan(a, pos, ori)
    assert [p['reason'] for p in ep.pairs] == ['regrasp', None] and ep.event_steps[0] == 90


def test_knob_turn_counts_by_rotation_and_labels_are_monotone():
    from ksp.data.timewarp import axis_angle_to_matrix, matrix_to_rot6d
    a, pos, ori = demo(close=50, open_=90, carry=0.0)
    ang = np.zeros((len(a), 3))
    ang[50:90, 2] = np.linspace(0, np.pi / 2, 40)
    ang[90:, 2] = np.pi / 2
    ori = matrix_to_rot6d(axis_angle_to_matrix(ang))
    ep = effect_plan(a, pos, ori)
    assert ep.kinds[0] == KIND_GRASP and ep.pairs[0]['effect'] and ep.pairs[0]['rot_deg'] > 80
    lab = query_labels(ep, [0, 55, 95, 199])
    assert lab['m'].tolist() == [ep.n] * 4
    y = lab['y'][:, :ep.n]
    assert y[0].sum() == 0 and y[1, 0] == 1 and y[2, 0] == 0 and y[2, 1] == 1     # grasp = holding; release persists
    from ksp7.effects import aggregate_progress
    j = aggregate_progress(y, ep.partner)
    assert (np.diff(j) >= 0).all() and j[1] == 1 and j[2] >= 2                     # monotone on a clean demo
    dropped = y[1:2].copy()
    dropped[0, 0] = 0                                                               # object dropped: not held, not placed
    assert aggregate_progress(dropped, ep.partner)[0] == 0


def test_prompt_plan_layout():
    a, pos, ori = demo()
    ep = effect_plan(a, pos, ori)
    pp = to_prompt_plan(ep, a)
    n = ep.n
    assert pp.n == n and len(pp.frame_steps) == 2 * n
    assert (pp.frame_steps[:n] == ep.pre_steps).all() and (pp.frame_steps[pp.post_index] == ep.post_steps).all()
    assert pp.chunk_actions.shape == (n, 20, 10)
    assert np.allclose(pp.chunk_actions[0], a[ep.pre_steps[0]:ep.pre_steps[0] + 20])


def test_press_without_motion_is_an_effect_and_set_down_regrasp_merges():
    # knob press: closed 20 steps, nothing moves -> still an effect (rule (b) dropped, §I)
    a, pos, ori = demo(T=170, close=60, open_=80, carry=0.0)
    ep = effect_plan(a, pos, ori)
    assert ep.pairs[0]['effect'] and ep.kinds[:2].tolist() == [KIND_GRASP, KIND_RELEASE]
    # pick at x=0, carry to x=0.1, set down (open 80), pick it up again there (close 95), place at x=0.2 (open 140)
    T = 170
    a = np.zeros((T, 10)); a[:, 3:9] = I6; a[:, 9] = -1.0
    a[40:80, 9] = 1.0; a[95:140, 9] = 1.0
    pos = np.zeros((T, 3)); pos[:, 2] = 0.1
    pos[40:80, 0] = np.linspace(0, 0.1, 40); pos[80:95, 0] = 0.1
    pos[95:140, 0] = np.linspace(0.1, 0.2, 45); pos[140:, 0] = 0.2
    ep = effect_plan(a, pos, np.tile(I6, (T, 1)).astype(float))
    assert ep.kinds.tolist() == [KIND_GRASP, KIND_RELEASE] and ep.event_steps.tolist() == [40, 140]
    assert [p['reason'] for p in ep.pairs] == [None, 'merged']
    y = ep.labels([50, 85, 100, 150])
    assert y[:, 0].tolist() == [1, 0, 1, 0] and y[:, 1].tolist() == [0, 0, 0, 1]   # holding in either span


def test_round5_touch_terminal_grasp_merge_radius_and_inbound():
    # a touch (closed 15 steps, nothing moves) before the real grasp elsewhere -> 'touch'
    a, pos, ori = demo(T=170, close=80, open_=140, extra_closes=[(30, 45)])
    pos[25:50, 1] = 0.2                                                      # touched something 20 cm away
    ep = effect_plan(a, pos, ori)
    assert [p['reason'] for p in ep.pairs] == ['touch', None]
    # the knob is held until the end -> G F for every such demo
    a, pos, ori = demo(T=170, close=150, open_=170)
    assert effect_plan(a, pos, ori).kinds.tolist() == [KIND_GRASP, KIND_FINAL]
    # set down and re-grasped 8 cm away (bowl rim) -> merged with the 10 cm radius
    T = 170
    a = np.zeros((T, 10)); a[:, 3:9] = I6; a[:, 9] = -1.0
    a[40:80, 9] = 1.0; a[95:140, 9] = 1.0
    pos = np.zeros((T, 3)); pos[:, 2] = 0.1
    pos[40:80, 0] = np.linspace(0, 0.1, 40); pos[80:95, 0] = np.linspace(0.1, 0.18, 15)
    pos[95:140, 0] = np.linspace(0.18, 0.3, 45); pos[140:, 0] = 0.3
    ep = effect_plan(a, pos, np.tile(I6, (T, 1)).astype(float))
    assert ep.kinds.tolist() == [KIND_GRASP, KIND_RELEASE] and ep.pairs[1]['reason'] == 'merged'
    assert ep.inbound.shape == (2, 4) and abs(ep.inbound[1, 0] - (0.3 - 0.0)) < 1e-6


def test_v81_arc_anchors_are_tempo_and_pause_invariant():
    # approach from 20 cm above (steps 0-60), grasp, carry 20 cm in x, release at 140, retreat up
    a, pos, ori = demo(T=200)
    pos[:60, 2] = np.linspace(0.3, 0.1, 60)
    pos[140:, 2] = np.linspace(0.1, 0.3, 60)
    a[:, :3] = pos                                                           # absolute EE targets
    arc = dict(anchor='arc')
    T = len(a)
    variants = {'pause': np.r_[np.arange(0, 55), np.full(80, 55), np.arange(55, T)],   # 4 s pause next to the grasp
                'slow': np.repeat(np.arange(T), 2)}                                  # x0.5 tempo
    ep0 = effect_plan(a, pos, ori, arc)
    pp0 = to_prompt_plan(ep0, a)
    assert ep0.chunk_index.shape == (ep0.n, 20)
    assert np.linalg.norm(pos[ep0.pre_steps[0]] - pos[ep0.event_steps[0]]) >= 0.04 - 1e-9
    for name, idx in variants.items():
        ep1 = effect_plan(a[idx], pos[idx], ori[idx], arc)
        pp1 = to_prompt_plan(ep1, a[idx])
        assert ep1.kinds.tolist() == ep0.kinds.tolist(), name
        # same key poses (frames) and the same key-chunk actions, whatever the tempo
        assert np.allclose(pos[idx][pp1.frame_steps], pos[pp0.frame_steps]), name
        assert np.allclose(pp1.chunk_actions, pp0.chunk_actions), name
    # the v8 step anchoring is NOT invariant (this is the leak v8.1 removes)
    slow = variants['slow']
    assert not np.allclose(to_prompt_plan(effect_plan(a[slow], pos[slow], ori[slow]), a[slow]).chunk_actions,
                           to_prompt_plan(effect_plan(a, pos, ori), a).chunk_actions)
    # default stays 'step' (running E2 unaffected)
    assert effect_plan(a, pos, ori).chunk_index is None


def test_natural_mess_selection():
    from ksp.eval.natural_mess import mess_record
    a, pos, ori = demo(T=200)
    pos[:60, 2] = np.linspace(0.3, 0.1, 60)
    a[:, :3] = pos
    clean = mess_record(a, pos, ori)
    assert not clean['mess'] and clean['reasons'] == []
    # a failed grasp before the real one -> messy ('short')
    a2, pos2, ori2 = demo(T=180, close=80, open_=160, extra_closes=[(40, 46)])
    pos2[:40, 2] = np.linspace(0.3, 0.1, 40)
    assert mess_record(a2, pos2, ori2)['reasons'] == ['short']
    # a 3 s natural dwell mid-approach -> messy ('dwell')
    idx = np.r_[np.arange(0, 30), np.full(60, 30), np.arange(30, 200)]
    r = mess_record(a[idx], pos[idx], ori[idx])
    assert r['mess'] and 'dwell' in r['reasons'] and r['max_dwell_s'] >= 2.0
