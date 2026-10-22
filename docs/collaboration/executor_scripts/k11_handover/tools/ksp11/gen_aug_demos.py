#!/usr/bin/env python3
"""Relocation-augmented Chain demos (runbook Phase 1i item 3; MimicGen-style, Mandlekar et al. 2023 §3): object-centric
subtask segments of a source demo transformed to new object positions, replayed CLOSED-LOOP in the LIBERO env, kept only
on success. TRAINING tasks only - the 10 held-out Chain tasks (libero_goal_chain_selected_view) are refused.

Per source demo (spec points 1-4):
 1. subtasks from the v11_1 gripper events (ksp11.keyframes.gripper_event_steps, delta 0.01): subtask k = (previous release
    or t = 0, release k]; its object = the object the simulator reports grasped (libero_state.is_grasped) a few steps after
    grasp k, cross-checked with the BDDL execution steps ("Grasp X" / "Place X Y"); its destination landmark = Y of the
    matching Place step when Y (or the object Y's region belongs to) is a movable object, else None (a fixture region).
 2. new episode = the source's initial state with the subtask-1 object moved by Delta (|Delta| in --distances, planar,
    seeded direction, first of 16 evenly spaced directions that keeps every moved object inside the initial-layout bounds
    (+ 0.10 m) and collision-free; --draws per distance); mode independent (object only) or relational (object + its
    landmark by the same Delta; skipped as a duplicate when the landmark is a fixture). Delta = 0 is the source demo itself
    (already in the pool; also replayed closed-loop as `replay0`, a controller-fidelity diagnostic, never stored).
 3. EE target trajectory = the source EE trajectory (replayed from the stored states) + an offset: approach segment of
    subtask k -> the current displacement of its object, carry segment -> that of its landmark (0 for a fixture); after
    release k the object's displacement becomes the carry offset. Each segment switch blends the offset linearly over
    the first --transition steps (MimicGen's transition). Orientation = the source's; gripper = the source action verbatim.
 4. closed loop: action = clip((target - current EE pos) / 0.05, +-1), rotation clip(axis-angle(q_t q_cur^-1) / 0.5, +-1)
    (OSC_POSE, control_delta, output_max 0.05 m / 0.5 rad - the controller the demos were recorded with); T_source +
    --tail steps (the last target held). Kept iff the env's BDDL goal holds at the end AND the simulator reported every
    subtask object grasped during its carry segment (>= 5 steps). Failure classes: grasp_miss, place_miss, knock (an
    object not involved in any subtask moved > 3 cm).
 5. successful episodes -> OUT/<same relative path as canonical/>/<file> (128 format: every key of the source demos;
    demo key <src>_augNN, attrs model_file / init_state / seed / num_samples + aug_meta json) and a manifest next to it
    (source manifest with canonical_path / episodes replaced, role train); the 256 views + agentview_world_256 come from
    tools/data256/render256.py --files (as the originals).
Outputs also OUT/_gen/<task>/stats.json (per episode: mode, distance, success, reason, ...) and --grid-png strips.

usage: gen_aug_demos.py --bpp-root BPP --manifest M [M ...] --demos 5 --out ROOT [--workers 10] [--grids 3]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

CANON = '/data/guanchenhao/ts_bpp/data/canonical'
HELDOUT_VIEW = 'libero_goal_chain_selected_view'
POS_MAX, ROT_MAX = 0.05, 0.5
DIRS = 16


def _paths(tools):
    for p in (tools, tools + '/ksp7', tools + '/ksp11', tools + '/data256'):
        if p not in sys.path:
            sys.path.insert(0, p)


def _quat_mul(a, b):            # xyzw
    x1, y1, z1, w1 = a
    x2, y2, z2, w2 = b
    return np.array([w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2])


def _quat_inv(q):
    return np.array([-q[0], -q[1], -q[2], q[3]]) / max(float(np.dot(q, q)), 1e-12)


def _axisangle(q):              # xyzw -> axis * angle, shortest rotation
    q = np.asarray(q, float)
    if q[3] < 0:
        q = -q
    s = np.linalg.norm(q[:3])
    if s < 1e-9:
        return np.zeros(3)
    return q[:3] / s * 2.0 * np.arctan2(s, q[3])


class Env:
    def __init__(self, bpp_root, bddl, markers):
        import render_core as rc
        from libero_alignment_probe import load_environment_dependencies
        self.bpp_root, self.markers = Path(bpp_root), list(markers)
        wrapper, self.process_xml = load_environment_dependencies(self.bpp_root)
        self.env = wrapper(bddl_file_name=str(bddl), use_camera_obs=True, has_renderer=False, has_offscreen_renderer=True,
                           camera_names=[c for c, _ in rc.CAMS], camera_heights=128, camera_widths=128, control_delta=True,
                           control_freq=20, ignore_done=True, initialization_noise=None)
        self.inner = self.env.env

    def load(self, xml, seed):
        from libero_alignment_probe import relocate_libero_assets, DEFAULT_LIBERO_ASSET_MARKER
        xml = xml.decode('utf8') if isinstance(xml, bytes) else xml
        xml, _ = relocate_libero_assets(self.process_xml(xml, {}), self.bpp_root / 'deps/LIBERO/libero/libero/assets',
                                        [DEFAULT_LIBERO_ASSET_MARKER] + self.markers)
        self.env.seed(int(seed))
        self.env.env.reset()
        self.env.reset_from_xml_string(xml)
        self.env.sim.reset()
        self.inner = self.env.env

    def set_state(self, s):
        return self.env.regenerate_obs_from_state(np.asarray(s))


def source_info(env, ls, KF, demo, stages):
    """EE trajectory of the source (from the stored states), events, subtasks."""
    states = np.asarray(demo['states'])
    E_pos, E_quat = [], []
    for s in states:
        o = env.env.regenerate_obs_from_state(s)
        E_pos.append(np.asarray(o['robot0_eef_pos'], float))
        E_quat.append(np.asarray(o['robot0_eef_quat'], float))
    width = KF.gripper_width(np.asarray(demo['obs/gripper_states']))
    ev = KF.gripper_event_steps(width, 0.01, rule='v11_1')
    movable = ls.movable_objects(env.inner)
    grasp_steps = [s for s, k in ev if k == 'grasp']
    rel_steps = [s for s, k in ev if k == 'release']
    pairs = []
    for g in grasp_steps:
        r = next((x for x in rel_steps if x > g), None)
        pairs.append((g, r if r is not None else len(states) - 1))
    # object of each hold: what the simulator reports grasped a few steps after the grasp onset
    subtasks, prev_r = [], -1
    places = [s.split() for s in (stages or []) if s.lower().startswith('place')]
    for k, (g, r) in enumerate(pairs):
        obj = None
        for t in range(g + 2, min(r, g + 25)):
            env.env.regenerate_obs_from_state(states[min(t, len(states) - 1)])
            held = [n for n in movable if ls.is_grasped(env.inner, n)]
            if held:
                obj = held[0]
                break
        obj_src = 'sim_grasp_flag'
        if obj is None:          # fallback: the movable object nearest to the fingers shortly after the grasp (<= 8 cm);
            t = min(g + 5, r, len(states) - 1)          # none -> a fixture subtask (knob / handle). (The BDDL's k-th Grasp
            env.env.regenerate_obs_from_state(states[t])   # step misaligns as soon as a fixture subtask comes first.)
            d = {n: float(np.linalg.norm(ls.object_pose(env.inner, n)[0] - E_pos[t])) for n in movable}
            near = min(d, key=d.get) if d else None
            if near is not None and d[near] <= 0.08:
                obj, obj_src = near, 'nearest_to_ee'
            else:
                obj_src = 'fixture'
        target = next((p[2] for p in places if len(p) >= 3 and p[1] == obj), None)
        land = None
        if target is not None:
            land = target if target in movable else next((n for n in movable if target.startswith(n)), None)
        subtasks.append(dict(k=k, start=prev_r + 1, grasp=int(g), release=int(r), obj=obj, obj_source=obj_src,
                             place_target=target, landmark=land))
        prev_r = r
    return dict(E_pos=np.stack(E_pos), E_quat=np.stack(E_quat), events=ev, subtasks=subtasks, movable=movable)


def offsets(T, subtasks, disp0, transition):
    """(T, 3) EE target offset per step and the per-object displacement bookkeeping (spec point 3)."""
    disp = {k: np.asarray(v, float) for k, v in disp0.items()}
    off = np.zeros((T, 3))
    segs = []
    for st in subtasks:
        a = disp.get(st['obj'], np.zeros(3))
        c = disp.get(st['landmark'], np.zeros(3)) if st['landmark'] else np.zeros(3)
        segs.append((st['start'], a))
        segs.append((st['grasp'] + 1, c))
        if st['obj']:
            disp[st['obj']] = c
    segs.sort(key=lambda x: x[0])
    cur = np.zeros(3)
    starts = [s for s, _ in segs] + [T]
    for i, (s, v) in enumerate(segs):
        e = min(starts[i + 1], T)
        prev = cur
        for t in range(max(s, 0), e):
            w = min(1.0, (t - s + 1) / float(transition))
            off[t] = (1 - w) * prev + w * v
        cur = v
    return off


def choose_delta(env, ls, P, rng, dist, group, init_state, margin=0.10, feasible=None):
    movable = ls.movable_objects(env.inner)
    env.set_state(init_state)
    pos0 = {n: ls.object_pose(env.inner, n) for n in movable}
    bounds = P.table_bounds(np.stack([pos0[n][0][:2] for n in movable]), margin)
    for d in P.displacement_candidates(rng, dist, DIRS):
        if feasible is not None and not feasible(np.array([d[0], d[1], 0.0])):
            continue
        env.set_state(init_state)
        ok = True
        for n in group:
            p, q = pos0[n]
            new = p + np.array([d[0], d[1], 0.002])
            if not P.in_bounds(new[:2], bounds):
                ok = False
                break
            ls.set_object_pose(env.inner, n, new, q)
        if not ok:
            continue
        hits = [h for n in group for h in ls.object_collisions(env.inner, n) if not any(h.startswith(m) for m in group)]
        if not hits:
            return np.array([d[0], d[1], 0.0]), env.inner.sim.get_state().flatten().copy()
    return None, None


def _fresh_obs(inner):
    for e in (inner, getattr(inner, 'env', None)):
        if e is not None and hasattr(e, '_get_observations'):
            return e._get_observations(force_update=True)
    raise RuntimeError('no _get_observations on the env wrapper')


def first_goal_onset(env, ls, states, settle=5):
    """Source step at which the chain's FIRST sub-goal is done: the earliest stable onset (true from there to the end of
    the source demo) over the BDDL goal atoms, + settle steps. Used by --open-loop-first (Fable e00bd05 lever 2)."""
    atoms = ls.goal_atoms(env.inner)
    T = len(states)
    truth = np.zeros((len(atoms), T), bool)
    for t in range(T):
        env.env.regenerate_obs_from_state(states[t])
        for i, a in enumerate(atoms):
            truth[i, t] = ls.safe_eval_predicate(env.inner, a)
    best = None
    for i, a in enumerate(atoms):
        if not truth[i, -1]:
            continue
        f = np.where(~truth[i])[0]
        o = int(f[-1] + 1) if len(f) else 0
        if best is None or o < best[0]:
            best = (o, [str(x) for x in a])
    if best is None:
        return None, None
    return min(best[0] + settle, T - 1), dict(atom=best[1], onset=best[0])


def rollout(env, ls, src, demo, start_state, off, tail, record, gain=1.0, gate_tol=0.0, gate_max=20, ol_until=0,
            extra_involved=()):
    E_pos, E_quat, subs = src['E_pos'], src['E_quat'], src['subtasks']
    actions_src = np.asarray(demo['actions'])
    T = len(actions_src)
    obs = env.set_state(start_state)
    movable = src['movable']
    involved = {s['obj'] for s in subs} | {s['landmark'] for s in subs if s['landmark']} | set(extra_involved)
    p0 = {n: ls.object_pose(env.inner, n)[0] for n in movable}
    buf = {k: [] for k in ('agentview_rgb', 'eye_in_hand_rgb', 'ee_pos', 'ee_ori', 'ee_states', 'gripper_states',
                           'joint_states', 'states', 'actions', 'abs_actions', 'robot_states', 'rewards')}
    grasped = {s['k']: 0 for s in subs}
    carry_w = {s['k']: [] for s in subs}                         # gripper width during the carry window
    z0 = {s['k']: (ls.object_pose(env.inner, s['obj'])[0][2] if s['obj'] else 0.0) for s in subs}
    lift = {s['k']: 0.0 for s in subs}
    track = []
    jids = [env.inner.sim.model.joint_name2id(f'robot0_joint{i}') for i in range(1, 8)]
    jrange = env.inner.sim.model.jnt_range[jids]
    at_limit = 0
    success = False
    grip_src = actions_src[:, -1]
    change = np.r_[False, np.sign(grip_src[1:]) != np.sign(grip_src[:-1])]   # source step t changes the gripper command
    sidx, waited, t, n_wait = 0, 0, 0, 0
    while t < T + tail + n_wait:
        si = min(sidx, T - 1)
        ti = min(si + 1, T - 1)
        tgt_p = E_pos[ti] + off[si]
        tgt_q = E_quat[ti]
        cur_p = np.asarray(obs['robot0_eef_pos'], float)
        cur_q = np.asarray(obs['robot0_eef_quat'], float)
        hold = (gate_tol > 0 and sidx < T and change[si] and waited < gate_max
                and np.linalg.norm(E_pos[si] + off[si] - cur_p) > gate_tol)
        if hold:                                    # converge to the pre-event pose before the gripper moves
            tgt_p = E_pos[si] + off[si]
            tgt_q = E_quat[si]
        if sidx < ol_until:                         # open-loop source action (articulation / push first segment)
            hold = False
            a = np.asarray(actions_src[si], float).copy()
        else:
            a = np.zeros(7)
            a[:3] = np.clip(gain * (tgt_p - cur_p) / POS_MAX, -1, 1)
            a[3:6] = np.clip(_axisangle(_quat_mul(tgt_q, _quat_inv(cur_q))) / ROT_MAX, -1, 1)
            a[6] = grip_src[max(si - 1, 0)] if hold else grip_src[si]
        track.append(float(np.linalg.norm(tgt_p - cur_p)))
        if record:                     # canonical time layout: states[t] = sim state BEFORE action t, obs[t] = AFTER it
            buf['states'].append(env.inner.sim.get_state().flatten().copy())
            buf['actions'].append(a.copy())
            buf['abs_actions'].append(np.concatenate([tgt_p, _axisangle(tgt_q), a[6:7]]))
        obs, rew, done, info = env.inner.step(a)
        if record:                     # (as the source files: obs/joint_states[:-1] == states[1:, 1:8], exactly: step()'s
            obs = _fresh_obs(env.inner)   # observables are sampled before the last substep -> re-read at the new state)
            op = np.asarray(obs['robot0_eef_pos'], float)
            oq = np.asarray(obs['robot0_eef_quat'], float)
            aa = _axisangle(oq)
            buf['agentview_rgb'].append(np.asarray(obs['agentview_image'], np.uint8))
            buf['eye_in_hand_rgb'].append(np.asarray(obs['robot0_eye_in_hand_image'], np.uint8))
            buf['ee_pos'].append(op)
            buf['ee_ori'].append(aa)
            buf['ee_states'].append(np.concatenate([op, aa]))
            g = np.asarray(obs['robot0_gripper_qpos'], float)
            buf['gripper_states'].append(g)
            buf['joint_states'].append(np.asarray(obs['robot0_joint_pos'], float))
            buf['robot_states'].append(np.concatenate([g, op, oq]))
        if hold:
            waited += 1
            n_wait += 1
        else:
            waited = 0
            sidx += 1
        t += 1
        jq = np.asarray(obs['robot0_joint_pos'], float)
        at_limit += int(np.min(np.minimum(jq - jrange[:, 0], jrange[:, 1] - jq)) < 0.01)
        for s in subs:
            if s['grasp'] < si <= s['release']:
                q = np.asarray(obs['robot0_gripper_qpos'], float)
                carry_w[s['k']].append(float(q[0] - q[1]))
                if s['obj']:
                    if ls.is_grasped(env.inner, s['obj']):
                        grasped[s['k']] += 1
                    lift[s['k']] = max(lift[s['k']], float(ls.object_pose(env.inner, s['obj'])[0][2] - z0[s['k']]))
        success = bool(env.inner._check_success())
        if record:
            buf['rewards'].append(float(success))
    knocked = [n for n in movable if n not in involved and np.linalg.norm(ls.object_pose(env.inner, n)[0] - p0[n]) > 0.03]
    # a subtask's grasp happened: the simulator's grasp flag for >= 5 carry steps, OR (spec: gripper width check as in
    # the labels) the fingers stayed blocked open by the object (median carry width > 2 mm) and the object was lifted >= 1 cm
    # a fixture subtask (knob / drawer / door / lid: nothing to lift; Fable 2026-10-20 addition a): the width criterion alone
    fixture = {s['k']: s['obj'] is None for s in subs}
    held = {k: bool(grasped[k] >= 5 or (carry_w[k] and float(np.median(carry_w[k])) > 0.002
                                        and (fixture[k] or lift[k] >= 0.01)))
            for k in grasped}
    all_grasped = all(held.values())
    reason = 'ok' if (success and all_grasped) else (
        'grasp_miss:' + ','.join(str(k) for k, v in held.items() if not v) if not all_grasped else
        ('knock:' + ','.join(knocked) if knocked else 'place_miss'))
    if reason != 'ok' and at_limit >= 20:           # the arm locked at a joint limit (out of reach), whatever followed
        reason = 'reach_limit/' + reason
    out = dict(success=bool(success and all_grasped), env_success=success, reason=reason, grasp_steps=grasped,
               carry_width_median={k: (round(float(np.median(v)), 4) if v else None) for k, v in carry_w.items()},
               lift_max={k: round(v, 4) for k, v in lift.items()},
               knocked=knocked, track_err_mean=float(np.mean(track)), track_err_p95=float(np.percentile(track, 95)),
               length=t, gate_wait_steps=n_wait, joint_limit_steps=at_limit)
    return out, (buf if record else None)


def job(spec):
    t0 = time.time()
    _paths(spec['tools'])
    import h5py
    from gen_k8_world_sidecar import _libero_config
    from ksp.eval import libero_state as ls
    from ksp.eval import perturbations as P
    from ksp11 import keyframes as KF
    _libero_config(Path(spec['bpp_root']), Path(spec['hdf5']).parent.parent)
    env = Env(spec['bpp_root'], spec['bddl'], spec['markers'])
    with h5py.File(spec['hdf5'], 'r') as f:
        g = f[f"data/{spec['demo_key']}"]
        demo = {k: np.asarray(g[k]) for k in ('states', 'actions')}
        demo['obs/gripper_states'] = np.asarray(g['obs/gripper_states'])
        xml, seed = g.attrs['model_file'], int(g.attrs.get('seed', 0))
    env.load(xml, seed)
    stages = ls.load_execution_steps(spec['bddl'])
    src = source_info(env, ls, KF, demo, stages)
    T = len(demo['actions'])
    ol_until, ol_info, extra = 0, None, set()
    if spec.get('open_loop_first') and spec['task'].split('_')[0] in ('open', 'push'):
        # the first sub-goal (drawer / push) is replayed open-loop from the source actions (no transform; the fixture does
        # not move); only the subtasks after it are transformed and checked (grasp / carry)
        ol_until, ol_info = first_goal_onset(env, ls, demo['states'])
        if ol_until is None:
            env.env.close()
            return dict(spec=spec['demo_key'], task=spec['task'], error='open_loop_first: no stable goal onset',
                        subtasks=src['subtasks'], seconds=round(time.time() - t0, 1)), []
        pre = [s for s in src['subtasks'] if s['grasp'] < ol_until]
        post = [dict(s) for s in src['subtasks'] if s['grasp'] >= ol_until]
        if post:
            post[0]['start'] = ol_until
        extra = {s['obj'] for s in pre if s['obj']} | {x for x in ol_info['atom'][1:] if x in src['movable']}
        ol_info = dict(ol_info, open_loop_until=ol_until, pre_subtasks=pre)
        src = dict(src, subtasks=post)
    res, episodes = [], []
    tmp = Path(spec['tmp'])
    tmp.mkdir(parents=True, exist_ok=True)
    meta_common = dict(task=spec['task'], src_demo=spec['demo_key'],
                       subtasks=[{k: v for k, v in s.items()} for s in src['subtasks']])
    if ol_info:
        meta_common['open_loop_first'] = ol_info
    movable_subs = [st for st in src['subtasks'] if st['obj'] is not None]
    if not movable_subs:
        return dict(spec=spec['demo_key'], task=spec['task'], error='no subtask with a movable object',
                    subtasks=src['subtasks'], seconds=round(time.time() - t0, 1)), []
    # Delta = 0 closed-loop replay (controller fidelity)
    kw = dict(gain=spec['gain'], gate_tol=spec['gate_tol'], ol_until=ol_until, extra_involved=tuple(extra))
    r0, _ = rollout(env, ls, src, demo, demo['states'][0], np.zeros((T, 3)), spec['tail'], False, **kw)
    res.append(dict(meta_common, mode='replay0', distance=0.0, draw=0, delta=[0, 0, 0], **r0))
    st1 = movable_subs[0]                   # the relocated object: the first subtask that moves a movable object
    n = 0
    if not r0['success'] and not spec.get('replay0_only'):   # Fable 2026-10-20: a source the controller cannot replay
        env.env.close()                                      # produces unreliable children -> not augmented
        return dict(spec=spec['demo_key'], task=spec['task'], results=res, source_dropped='replay0_failed',
                    seconds=round(time.time() - t0, 1)), []
    env.set_state(demo['states'][0])
    base = np.asarray(env.inner.sim.data.body_xpos[env.inner.sim.model.body_name2id('robot0_base')], float)
    src_reach = float(np.max(np.linalg.norm(src['E_pos'][:, :2] - base[:2], axis=1)))
    radial = ls.object_pose(env.inner, st1['obj'])[0][:2] - base[:2]
    radial = radial / max(np.linalg.norm(radial), 1e-9)

    def dir_class(d):                  # Delta direction w.r.t. the robot base -> object ray: toward / away / sideways
        c = float(np.dot(d[:2] / max(np.linalg.norm(d[:2]), 1e-9), radial))
        return 'away' if c > 0.7071 else ('toward' if c < -0.7071 else 'sideways')
    if spec.get('replay0_only'):
        env.env.close()
        return dict(spec=spec['demo_key'], task=spec['task'], results=res, seconds=round(time.time() - t0, 1)), []
    for mode in spec['modes']:
        if mode == 'relational' and not st1['landmark']:
            res.append(dict(meta_common, mode=mode, distance=None, skipped='fixture landmark (= independent)'))
            continue
        group = [st1['obj']] + ([st1['landmark']] if mode == 'relational' else [])
        for dist in spec['distances']:
            for draw in range(spec['draws']):
                seed_i = int(hashlib.sha1(f"{spec['task']}|{spec['demo_key']}|{mode}|{dist}|{draw}".encode()).hexdigest()[:8], 16)
                rng = np.random.default_rng(seed_i)
                def feasible(d, group=group):
                    o = offsets(T, src['subtasks'], {nm: d for nm in group}, spec['transition'])
                    reach = np.linalg.norm(src['E_pos'][:, :2] + o[:, :2] - base[:2], axis=1)
                    return spec['reach_tol'] < 0 or float(np.max(reach)) <= src_reach + spec['reach_tol']
                delta, start = choose_delta(env, ls, P, rng, dist, group, demo['states'][0], feasible=feasible)
                if delta is None:
                    res.append(dict(meta_common, mode=mode, distance=dist, draw=draw, success=False,
                                    reason='no_collision_free_direction'))
                    continue
                disp0 = {nm: delta for nm in group}
                off = offsets(T, src['subtasks'], disp0, spec['transition'])
                r, buf = rollout(env, ls, src, demo, start, off, spec['tail'], True, **kw)
                # numeric demo key (the loaders parse int(demo_key[5:])): demo_<100000 + 100 * src + n>; the readable
                # name <src>_augNN is kept as aug_name (manifest episode + HDF5 attrs)
                key = f"demo_{100000 + 100 * int(spec['demo_key'][5:]) + n}"
                name = f"{spec['demo_key']}_aug{n:02d}"
                rec = dict(meta_common, mode=mode, distance=dist, draw=draw, delta=delta.tolist(), demo_key=key,
                           aug_name=name, direction=dir_class(delta), relocated=group, **r)
                res.append(rec)
                if spec.get('keep_failed') and not r['success']:      # debug: frames of failed episodes
                    (tmp / 'failed').mkdir(exist_ok=True)
                    np.savez_compressed(tmp / 'failed' / f'{key}.npz', agentview_rgb=np.stack(buf['agentview_rgb']))
                    grid_png(str(tmp / 'failed' / f'{key}.npz'),
                             str(tmp / 'failed' / f'grid_{name}_{mode}_{dist}_{r["reason"].replace(":", "-")}.png'))
                if r['success']:
                    np.savez_compressed(tmp / f'{key}.npz', **{k: np.stack(v) for k, v in buf.items()})
                    episodes.append(dict(key=key, file=str(tmp / f'{key}.npz'), xml=xml if isinstance(xml, str) else xml.decode(),
                                         seed=seed, meta=rec))
                n += 1
    env.env.close()
    return dict(spec=spec['demo_key'], task=spec['task'], results=res, seconds=round(time.time() - t0, 1)), episodes


def write_task(out_root, src_hdf5, manifest, episodes):
    import h5py
    rel = os.path.relpath(src_hdf5, CANON)
    dst = Path(out_root) / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    obs_keys = ('agentview_rgb', 'eye_in_hand_rgb', 'ee_pos', 'ee_ori', 'ee_states', 'gripper_states', 'joint_states')
    with h5py.File(src_hdf5, 'r') as s, h5py.File(dst, 'w') as d:
        for k, v in s.attrs.items():
            d.attrs[k] = v
        g = d.create_group('data')
        for k, v in s['data'].attrs.items():
            g.attrs[k] = v
        total = 0
        for ep in episodes:
            z = np.load(ep['file'])
            T = len(z['actions'])
            dg = g.create_group(ep['key'])
            dg.attrs['model_file'] = ep['xml']
            dg.attrs['init_state'] = z['states'][0]
            dg.attrs['seed'] = ep['seed']
            dg.attrs['num_samples'] = T
            dg.attrs['aug_meta'] = json.dumps(ep['meta'])
            dg.attrs['aug_name'] = ep['meta']['aug_name']
            for k in ('actions', 'abs_actions', 'states', 'rewards', 'robot_states'):
                dg.create_dataset(k, data=z[k])
            dg.create_dataset('dones', data=np.r_[np.zeros(T - 1), 1.0])
            og = dg.create_group('obs')
            for k in obs_keys:
                og.create_dataset(k, data=z[k])
            total += T
        g.attrs['total'] = total
    m = json.loads(Path(manifest).read_text())
    m['canonical_path'] = str(dst)
    if isinstance(m.get('canonical'), dict):
        m['canonical']['path'] = str(dst)
    uid_prefix = m['episodes'][0]['episode_uid'].rsplit('::', 1)[0]
    m['episodes'] = [dict(demo_key=ep['key'], episode_uid=f"{uid_prefix}::{ep['key']}", role='train',
                          aug_name=ep['meta']['aug_name'],
                          length=int(ep['meta']['length']), aug_of=ep['meta']['src_demo'], aug_mode=ep['meta']['mode'],
                          aug_distance=ep['meta']['distance']) for ep in episodes]
    m['aug'] = dict(source_canonical=src_hdf5, generator='tools/ksp11/gen_aug_demos.py')
    Path(str(dst) + '.manifest.json').write_text(json.dumps(m, indent=1))
    return str(dst)


def grid_png(npz_file, out_png, every=20):
    import cv2
    z = np.load(npz_file)
    fr = z['agentview_rgb'][::every][:, ::-1]                 # stored frames are upside down
    cols = 8
    rows = int(np.ceil(len(fr) / cols))
    canvas = np.zeros((rows * 128, cols * 128, 3), np.uint8)
    for i, f in enumerate(fr):
        canvas[(i // cols) * 128:(i // cols + 1) * 128, (i % cols) * 128:(i % cols + 1) * 128] = f
    cv2.imwrite(out_png, canvas[:, :, ::-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bpp-root', required=True)
    ap.add_argument('--tools', required=True)
    ap.add_argument('--manifest', nargs='+', required=True)
    ap.add_argument('--demos', type=int, default=5, help='first N train-role demos of each task (0 = all)')
    ap.add_argument('--distances', type=float, nargs='+', default=[0.03, 0.05, 0.08])
    ap.add_argument('--draws', type=int, default=2)
    ap.add_argument('--modes', nargs='+', default=['independent', 'relational'])
    ap.add_argument('--transition', type=int, default=10)
    ap.add_argument('--tail', type=int, default=30)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--grids', type=int, default=3)
    ap.add_argument('--gain', type=float, default=1.0, help='proportional gain on the EE position error')
    ap.add_argument('--gate-tol', type=float, default=0.0, help='> 0: hold the source clock before a gripper change '
                    'until the EE is within this distance (m) of the target (<= 20 steps)')
    ap.add_argument('--reach-tol', type=float, default=0.01, help='reject a direction whose shifted EE path goes more '
                    'than this (m) beyond the source demo own max horizontal distance from the robot base (< 0: off)')
    ap.add_argument('--replay0-only', action='store_true', help='only the Delta = 0 closed-loop replay (controller check)')
    ap.add_argument('--open-loop-first', action='store_true', help='chains whose first primitive is a drawer / push '
                    '(task name open_* / push_*): replay that segment open-loop from the source actions, transform only '
                    'the later subtasks (Fable e00bd05 lever 2)')
    ap.add_argument('--keep-failed', action='store_true', help='debug: save frames + grids of failed episodes')
    ap.add_argument('--asset-marker', nargs='*', default=['/chiliocosm/assets/'])
    args = ap.parse_args()
    import multiprocessing as mp
    out = Path(args.out)
    gen = out / '_gen'
    specs, tasks = [], {}
    for mf in args.manifest:
        m = json.loads(Path(mf).read_text())
        h5 = m.get('canonical_path') or m['canonical']['path']
        if any(v + '/' in h5 for v in (HELDOUT_VIEW, 'libero_spatial_selected_combinations_view')):   # held-out Chain / Combination
            raise SystemExit(f'refused: {h5} is a held-out Chain task')
        task = Path(h5).name.replace('_demo.hdf5', '')
        bddl = (Path(args.bpp_root) / 'behavior_prompting/train_network/env/libero/bddl_files' / Path(h5).parent.name
                / Path(h5).name.replace('_demo.hdf5', '.bddl'))
        eps = [e for e in m['episodes'] if e['role'] == 'train']
        if args.demos:
            eps = eps[:args.demos]
        tasks[task] = dict(hdf5=h5, manifest=mf, episodes=[])
        for e in eps:
            specs.append(dict(hdf5=h5, demo_key=e['demo_key'], bddl=str(bddl), task=task, tools=args.tools,
                              bpp_root=args.bpp_root, markers=args.asset_marker, distances=args.distances,
                              draws=args.draws, modes=args.modes, transition=args.transition, tail=args.tail,
                              tmp=str(gen / task / 'tmp'), keep_failed=args.keep_failed, gain=args.gain,
                              gate_tol=args.gate_tol, replay0_only=args.replay0_only,
                              reach_tol=args.reach_tol, open_loop_first=args.open_loop_first))
    print(json.dumps(dict(tasks=len(tasks), source_demos=len(specs))), flush=True)
    results = []
    with mp.get_context('spawn').Pool(max(1, args.workers)) as pool:
        for r, eps in pool.imap_unordered(job, specs):
            results.append(r)
            tasks[r['task']]['episodes'] += eps
            ok = sum(1 for x in r.get('results', []) if x.get('success'))
            print(json.dumps(dict(task=r['task'][:50], demo=r['spec'], kept=ok, n=len(r.get('results', [])),
                                  error=r.get('error'), s=r.get('seconds'))), flush=True)
    for task, info in tasks.items():
        (gen / task).mkdir(parents=True, exist_ok=True)
        rs = [x for r in results if r['task'] == task for x in r.get('results', [])]
        errs = [dict(demo=r['spec'], error=r['error'], subtasks=r.get('subtasks')) for r in results
                if r['task'] == task and r.get('error')]
        (gen / task / 'stats.json').write_text(json.dumps(dict(results=rs, errors=errs), indent=1, default=str))
        if info['episodes']:
            info['episodes'].sort(key=lambda e: int(e['key'][5:]))
            dst = write_task(out, info['hdf5'], info['manifest'], info['episodes'])
            print('wrote', dst, len(info['episodes']), 'episodes', flush=True)
            for ep in info['episodes'][:args.grids]:
                grid_png(ep['file'], str(gen / task / f"grid_{ep['meta']['aug_name']}_{ep['meta']['mode']}_{ep['meta']['distance']}.png"))
    print('GEN_AUG_DONE', flush=True)


if __name__ == '__main__':
    main()
