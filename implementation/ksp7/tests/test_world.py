"""v8.2 world labels / teacher keys / compile rule (ksp7.world) on synthetic object-state tracks."""
import numpy as np

from ksp7.world import (CT_CLOSE, CT_FINAL, KIND_FINAL, KIND_GRASP, KIND_PLACE, WorldTrack, align_keys,
                        candidate_chunks, candidates, compile_keys, frame_layout, query_targets, self_steps,
                        self_targets, state_target, teacher_keys, world_labels)

I6 = [1, 0, 0, 0, 1, 0]
Q0 = np.array([1.0, 0, 0, 0])


def actions(T, closed_spans):
    a = np.zeros((T, 10))
    a[:, 3:9] = I6
    a[:, 9] = -1.0
    for c0, c1 in closed_spans:
        a[c0:c1, 9] = 1.0
    return a


def track(T, n_obj=2, n_joint=0):
    return WorldTrack(np.zeros((T, n_obj, 3)), np.tile(Q0, (T, n_obj, 1)), np.zeros((T, n_obj), bool),
                      np.zeros((T, n_joint)))


def pick_place(T=170, close=60, open_=140, x1=0.2):
    """object 0 grasped at `close` (held 2 steps later), carried to x1, released at `open_`; object 1 never moves."""
    a = actions(T, [(close, open_)])
    w = track(T)
    w.held[close + 2:open_ + 2, 0] = True
    w.obj_pos[close + 2:open_, 0, 0] = np.linspace(0, x1, open_ - close - 2)
    w.obj_pos[open_:, 0, 0] = x1
    return a, w


def keys_of(a, w):
    cand = candidates(a)
    lab = world_labels(w, cand)
    tk = teacher_keys(lab)
    return cand, lab, [(int(cand['steps'][k]), int(kd)) for k, kd in zip(tk['index'], tk['kinds'])]


def oracle_compile(cand, lab, w, mode='full'):
    ss = self_steps(int(cand['T']))
    y, m = self_targets(w, lab, ss)
    G = np.where(m, y, 0.0).T                       # (C, S)
    h = lab['change'].astype(float)
    out = compile_keys(h, G, cand, ss, mode=mode)
    return [(int(cand['steps'][k]), int(kd)) for k, kd in zip(out['index'], out['kinds'])], out


def test_pick_place_teacher_and_oracle_compile_agree():
    a, w = pick_place()
    cand, lab, keys = keys_of(a, w)
    assert keys == [(60, KIND_GRASP), (140, KIND_PLACE)]          # release 29 steps before the end = the goal
    assert lab['partner'][list(cand['steps']).index(60)] == list(cand['steps']).index(140)
    comp, _ = oracle_compile(cand, lab, w)
    assert comp == keys
    a2, w2 = pick_place(T=260)
    assert keys_of(a2, w2)[2] == [(60, KIND_GRASP), (140, KIND_PLACE), (249, KIND_FINAL)]


def test_failed_grasp_and_set_down_regrasp_leave_no_key():
    # failed grasp: close 30-36 at the object, nothing held, nothing moves
    a, w = pick_place(T=170, close=60, open_=140)
    a[30:36, 9] = 1.0
    cand, lab, keys = keys_of(a, w)
    assert keys == [(60, KIND_GRASP), (140, KIND_PLACE)]
    assert oracle_compile(cand, lab, w)[0] == keys
    # set down at x=0.1 (open 80), re-grasp (close 95), place at x=0.2 (open 140)
    T = 170
    a = actions(T, [(40, 80), (95, 140)])
    w = track(T)
    w.held[42:82, 0] = True
    w.held[97:142, 0] = True
    w.obj_pos[42:80, 0, 0] = np.linspace(0, 0.1, 38)
    w.obj_pos[80:97, 0, 0] = 0.1
    w.obj_pos[97:140, 0, 0] = np.linspace(0.1, 0.2, 43)
    w.obj_pos[140:, 0, 0] = 0.2
    cand, lab, keys = keys_of(a, w)
    assert keys == [(95, KIND_GRASP), (140, KIND_PLACE)]
    assert oracle_compile(cand, lab, w)[0] == keys
    # without the persistence test the set-down survives (the S82_nopersist ablation)
    nop, _ = oracle_compile(cand, lab, w, mode='change_only')
    assert len(nop) > len(keys) and any(k == KIND_PLACE and st < 95 for st, k in nop)   # an extra mid-task 'place'


def test_articulation_without_gripper_gets_a_key():
    # a drawer pushed open (joint 0 -> 0.15 over steps 50-90) without any gripper command
    T = 200
    a = actions(T, [])
    w = track(T, n_obj=1, n_joint=1)
    w.joints[50:90, 0] = np.linspace(0, 0.15, 40)
    w.joints[90:, 0] = 0.15
    cand, lab, keys = keys_of(a, w)
    assert [k for _, k in keys] == [KIND_PLACE, KIND_FINAL] and 80 <= keys[0][0] <= 100
    assert oracle_compile(cand, lab, w)[0] == keys


def test_terminal_grasp_gets_final_and_labels_are_revocable():
    T = 200
    a = actions(T, [(150, 200)])
    w = track(T)
    w.held[152:, 0] = True
    w.obj_pos[152:, 0, 2] = np.linspace(0, 0.1, T - 152)
    cand, lab, keys = keys_of(a, w)
    assert keys == [(150, KIND_GRASP), (189, KIND_FINAL)]
    # revocable targets: the query drops the object -> the grasp key no longer holds
    a, w = pick_place()
    cand, lab, _ = keys_of(a, w)
    k_g = list(cand['steps']).index(60)
    w_drop = WorldTrack(w.obj_pos.copy(), w.obj_quat.copy(), w.held.copy(), w.joints.copy())
    w_drop.held[100:, 0] = False
    assert state_target(w, lab, k_g, [100])[0] == 1 and state_target(w_drop, lab, k_g, [100])[0] == 0


def test_query_targets_and_alignment():
    a, w = pick_place()
    cand, lab, keys = keys_of(a, w)
    kinds = [k for _, k in keys]
    y, n = query_targets(w, lab, kinds, 100)
    assert n == 2 and y[:2].tolist() == [1, 0]
    y, n = query_targets(w, lab, kinds, 160)
    assert y[:2].tolist() == [0, 1]
    assert query_targets(w, lab, [KIND_PLACE], 100)[1] == 0            # kinds differ -> masked
    m = align_keys(np.array([62, 150, 300]), np.array([0, 1, 1]), np.array([60, 140]), np.array([0, 1]))
    assert m.tolist() == [0, 1, -1]


def test_layout_and_chunks():
    a, w = pick_place()
    cand = candidates(a)
    assert cand['types'][-1] == CT_FINAL and cand['post'][-1] == 169
    assert CT_CLOSE in cand['types'].tolist()
    lay = frame_layout(cand)
    fs = lay['frame_steps']
    assert (fs[lay['pre_index']] == cand['pre']).all() and (fs[lay['post_index']] == cand['post']).all()
    assert (fs[lay['self_index']] == lay['self_steps']).all() and lay['self_steps'][-1] == 169
    ch = candidate_chunks(a, cand, dict(chunk_mode='step'))
    k = list(cand['steps']).index(60)
    assert np.allclose(ch[k], a[50:70])
    # compile invariance: a 4 s pause before the grasp gives the same keys in source time
    idx = np.r_[np.arange(0, 30), np.full(80, 30), np.arange(30, len(a))]
    wp = WorldTrack(w.obj_pos[idx], w.obj_quat[idx], w.held[idx], w.joints[idx])
    cand_p, lab_p, keys_p = keys_of(a[idx], wp)
    comp_p, _ = oracle_compile(cand_p, lab_p, wp)
    assert [(int(idx[s]), k) for s, k in comp_p] == [(60, KIND_GRASP), (140, KIND_PLACE)]


def test_eval_prompt_world_mode_layout_under_transforms():
    from ksp.eval import prompt_transforms as pt
    from ksp7 import eval_prompt as ep
    a, w = pick_place(T=170)
    T = len(a)
    store = {'agentview_rgb': np.arange(T, dtype=np.float32).reshape(T, 1)}
    acc = pt.array_accessor(store)
    for name in ('identity', 'pause_long', 'speed_0.5'):
        cp = pt.apply_transform(name, a.astype(np.float32), seed=0)
        prompt, plan, info = ep.build_ksp7_prompt(cp, [acc], dict(mode='world'))
        md = prompt['metadata']
        C = int(md['ksp7_n'][0, 0])
        assert prompt['action'].shape == (1, C * 20, 10) and plan is None
        fs = md['ksp8_frame_steps'][0]
        assert len(fs) == prompt['obs']['agentview_rgb'].shape[1] == info['n_frames']
        # every candidate's PRE / POST frame is in the encoded set, the scene frames end with the last step
        assert md['ksp8_self_steps'][0][-1] == info['n_steps'] - 1
        assert (fs[md['ksp8_pre_index'][0]] == np.clip(md['ksp8_cand_steps'][0] - 10, 0, None)).all()
        # observations are the SOURCE frames of the transformed steps
        _, frames, _, _ = ep.full_rate_sequence(cp)
        assert np.allclose(prompt['obs']['agentview_rgb'][0, :, 0], frames[fs])
        if name != 'identity':
            assert info['n_steps'] > T


def test_release_in_the_last_steps_and_goal_survives_the_cap():
    # the demo ends 6 steps after the release: the crossing is still a candidate and its place is the goal
    a, w = pick_place(T=146, close=60, open_=140)
    cand, lab, keys = keys_of(a, w)
    assert keys == [(60, KIND_GRASP), (140, KIND_PLACE)]
    assert oracle_compile(cand, lab, w)[0] == keys
    # the cap never drops the goal: 6 pick-and-places (12 effects) and no FINAL -> the last place is kept
    from ksp7.world import _cap_keys
    kinds = np.array([0, 1] * 6 + [-1])
    partner = np.array([1, -1, 3, -1, 5, -1, 7, -1, 9, -1, 11, -1, -1])
    steps = np.arange(13) * 20
    _cap_keys(kinds, partner, steps, score=np.ones(13))
    assert (kinds >= 0).sum() <= 8 and kinds[11] == 1


def delta_demo(T=200):
    """Raw DELTA actions: approach down, stop and close at 60, carry +x while turning about z, stop and open at 140,
    retreat up."""
    from ksp.data.timewarp import axis_angle_to_matrix, matrix_to_rot6d
    a = np.zeros((T, 10))
    a[:, 3:9] = I6
    a[:, 9] = -1.0
    a[10:55, 2] = -0.004
    a[66:135, 0] = 0.003
    a[66:135, 3:9] = matrix_to_rot6d(axis_angle_to_matrix(np.array([0.0, 0.0, np.radians(0.6)])))
    a[146:190, 2] = 0.004
    a[60:140, 9] = 1.0
    return a


def _chunk_stats(ch):
    from ksp.data.timewarp import _compose_rot6d
    flip = int(np.flatnonzero(np.diff(np.sign(ch[:, 9])))[0]) if np.any(np.diff(np.sign(ch[:, 9]))) else -1
    return ch[:, :3].sum(0), _compose_rot6d(ch[:, 3:9]), np.abs(ch[:, :3]).sum(), flip


def test_arc_chunks_are_tempo_and_pause_invariant():
    from ksp.data import timewarp as tw
    a = delta_demo()
    T = len(a)
    cfg = dict(arc_half_m=0.02)
    cand = candidates(a, cfg)
    ch0 = candidate_chunks(a, cand, cfg)
    ref = {int(b): _chunk_stats(ch0[i]) for i, (b, t) in enumerate(zip(cand['steps'], cand['types'])) if t in (1, 2)}
    assert set(ref) == {60, 140} and ref[60][3] >= 0 and ref[140][3] >= 0
    specs = {'slow': tw.global_speed_spec(T, 0.5),
             'pause': tw.WarpSpec(boundaries=[0, T], speeds=[1.0], pauses=[(58, 80), (100, 60)], offset=0)}
    for name, spec in specs.items():
        wa, fr = tw.warp_actions(a, spec)
        cw = candidates(wa, cfg)
        chw = candidate_chunks(wa, cw, cfg)
        seen = set()
        for i, (b, t) in enumerate(zip(cw['steps'], cw['types'])):
            if t not in (1, 2):
                continue
            src = int(fr[int(b)])
            assert src in ref, (name, src)
            seen.add(src)
            dp, R, adp, flip = _chunk_stats(chw[i])
            assert np.allclose(dp, ref[src][0], atol=1e-3) and np.allclose(R, ref[src][1], atol=1e-3), (name, src)
            assert abs(adp - ref[src][2]) < 1e-3 and flip == ref[src][3], (name, src, flip, ref[src][3])
        assert seen == {60, 140}, name
    # the step-timed chunk is NOT invariant (the E1 leak)
    wa, fr = tw.warp_actions(a, specs['slow'])
    cw = candidates(wa, dict(cfg, chunk_mode='step'))
    i = [j for j, (b, t) in enumerate(zip(cw['steps'], cw['types'])) if t == 1][0]
    k = [j for j, (b, t) in enumerate(zip(cand['steps'], cand['types'])) if t == 1][0]
    assert not np.allclose(np.abs(candidate_chunks(wa, cw, dict(cfg, chunk_mode='step'))[i][:, :3]).sum(),
                           np.abs(candidate_chunks(a, cand, dict(cfg, chunk_mode='step'))[k][:, :3]).sum(), atol=1e-3)
    # the native window path length is available for the frozen per-suite window
    from ksp7.world import native_window_lengths
    nw = native_window_lengths(a, cand)
    assert len(nw) == 2 and (nw > 0.019).all()


def test_kinematic_holding_recovers_rim_grasps():
    from ksp7.world import kinematic_holding
    a, w = pick_place(T=170)
    ee = np.zeros((170, 3))
    ee[:, 2] = 0.1
    ee[62:140, 0] = np.linspace(0, 0.2, 78) + 0.05      # the EE holds the bowl at its rim, 5 cm from its centre
    ee[140:, 0] = 0.25
    w.held[:] = False                                   # the sim grasp check never fires (rim grasp)
    cand = candidates(a)
    assert [int(k) for k in world_labels(w, cand)['teacher_kind'] if k >= 0] == [KIND_PLACE]   # grasp key missing
    wk = kinematic_holding(w, a, ee)
    assert wk.held[75:139, 0].all() and not wk.held[:60, 0].any() and not wk.held[145:, 0].any()
    assert not wk.held[:, 1].any()                      # the object that never moves is not held
    lab = world_labels(wk, cand)
    assert [int(lab['teacher_kind'][k]) for k in lab['teacher_order']] == [KIND_GRASP, KIND_PLACE]
