#!/usr/bin/env python3
"""v13 servo feasibility, offline (design docs/collaboration/design/v13_servo_design.md §3 D; brief M8): from the servo
head's features ALONE, how predictable is the mean action of the next chunk - and what does the oblique camera cost
(pixel offsets vs world offsets)? CPU, numpy only (h5py for the canonical files; matplotlib for the figures, optional).

usage (the executor, on the server):
  python tools/ksp11/servo_feasibility.py --labels-root LABELS \
      --canonical-root /data/guanchenhao/ts_bpp/data/canonical --out OUT \
      [--horizon 16] [--stride 2] [--split 0.2] [--split-seed 0] [--max-demos N] [--roles train ...] \
      [--grip-thr 0.06] [--ridge-lambda 1e-3] [--mlp-steps 2000] [--mlp-batch 1024] [--mlp-lr 3e-3] [--seed 0] \
      [--cos-min-norm 0.05] [--save-steps]
  python tools/ksp11/servo_feasibility.py geom --labels-root LABELS --canonical-root CANON --out OUT \   (= --mode geom)
      [--camera CAM.npz] [--horizon 16] [--stride 2] [--max-demos N] [--roles train] [--chunk-n 20] \
      [--z-at chunk|event] [--max-dist 1.5] [--theta-step 0.5] [--cos-min-norm 0.05] [--save-steps]
  LABELS = a gen_k11_labels.py root (index.json + ep/<sha1>.npz; labels.py layout, ee_px needed - or cam_agentview, then
  ee_pos is projected). Every index episode is used (--roles filters by the index's role). The canonical HDF5 of an
  episode = the index's `hdf5` (+ `demo_key`), the fields gen_k11_labels.py writes; with --canonical-root the first
  existing of: the recorded path if it lies under the root, the root + the longest suffix of the recorded path
  (>= <dir>/<file>), the root + <repo basename>/<path in repo> of the task uid; without --canonical-root the recorded
  path as is. Per demo it reads data/<demo_key>/actions (T, A) and data/<demo_key>/obs/gripper_states (T, 2); T must
  equal the labels' T (else the demo is skipped and counted).
  -> OUT/servo_feasibility.json, OUT/servo_feasibility_r2.png (held-out R^2 per action dim per model),
     OUT/servo_feasibility_cos.png (xy cosine vs |Delta_world| bin, per phase), [OUT/servo_feasibility_steps.npz].

Per demo and per step t = 0, stride, 2 stride, ... (pure numpy, demo_rows):
  events     keyframes.gripper_event_steps(width, 0.01, rule='v11_1') (open_frac 0.5, min_dwell 10) on width =
             ksp.eval.oracle_events.gripper_width(gripper_states) = q0 - q1 -> holds (grasp onset g, release onset r; a
             grasp without a release holds to T). The hold's object = DemoLabels.nearest_at(g); its destination frame
             d = DemoLabels.next_rest_step(g)[object] (window 20, 2 mm, settle 10: the v11.1b destination target),
             pixel px_at(d), position obj_pos[d].
  phase      grip_closed = width[t] < --grip-thr (0.06 m, = the v13 servo_grip_thr).
  key state  open -> the object of the first hold with r > t (the next grasp, or the one being closed on) at its
             CURRENT pixel / position (obj_px[t], obj_pos[t]); closed -> the destination of the hold with g <= t < r.
             None -> the step is skipped and counted (closed before any grasp or while re-opening after a release, open
             after the last release).
  Delta      pix      corr(key pixel) - corr(ee_px[t]), corr = spatial.corr_coords_of_pixel(., 224, 0.95, corr_px=1):
                      the normalised corr coordinates of the policy's m and e (= spatial.ee_coords; 0..1 across
                      the crop)
             world    key position - ee_pos[t] (m, 3-D)
             world_xy the (x, y) part of world (the table plane: the like-for-like comparison with the 2-D pixel offset)
  phi        pix      [D/|D| (2), |D|, kappa = 1, valid = 1, grip_closed]   (6: the v13 layout; kappa does not exist
                      offline and every kept row is valid, so both are constant columns)
             world    [D/|D| (3), |D|, grip_closed]                         (5)
             world_xy [D/|D| (2), |D|, 1, 1, grip_closed]                   (6: pix's layout, table-plane offset)
             D/|D| = 0 where |D| <= 1e-6.
  target     y = mean(actions[t : t + H]) (the last action repeats past the demo's end), every action dim (gripper too),
             divided per dim by the TRAINING split's std (reported as `normaliser`; a constant dim keeps scale 1).
  split      by task: the round(--split x n_tasks) task uids with the smallest sha1('<split-seed>:<task uid>') are held
             out (>= 1, <= n - 1); every metric is on the held-out tasks' steps.

Models (fit on the training tasks' steps):
  zero         predicts 0 (v13's zero-initialised head at step 0; = the logged l_servo_zero baseline)
  ridge_F      closed-form ridge on phi_F (columns standardised with the training mean / std, an unpenalised intercept,
               (X'X / n + lambda I) w = X'y / n, lambda = --ridge-lambda)
  ridge_phase_F  one ridge per phase (open / closed): the lower bound of what the head can do with grip_closed
  mlp_F        F_dim -> 32 GELU (tanh form) -> A, last layer zero-initialised (as the v13 head), Adam (--mlp-lr, betas
               0.9 / 0.999), --mlp-steps steps of --mlp-batch rows (epoch-wise shuffles, --seed), MSE on
               standardised phi
  F in pix / world / world_xy.

What the numbers mean (servo_feasibility.json `models.<name>`; all on the held-out split, y in normaliser units):
  mse[d], mse_overall      mean squared error per action dim / averaged over dims
  r2[d]                    1 - mse[d] / var[d], var = the held-out variance of y[d] (0 = as good as predicting the
                           held-out mean, < 0 worse; None for a dim with no variance)
  r2_overall, r2_xy        the same pooled over every dim / over x, y (1 - sum mse / sum var)
  by_phase.<open|closed>   n, mse_overall, r2_xy of the phase's held-out steps
  cos.<phase>.<bin>        mean over steps of cos(predicted xy, true xy) in ACTION units (the normaliser undone), only
                           steps with |true xy| >= --cos-min-norm (a near-zero true motion has no direction); a zero
                           prediction counts 0. phase all / open / closed / closed_moved (closed steps of holds whose
                           object moved >= 2 cm - a knob / drawer hold or a wrong nearest object does not); bin all /
                           <5cm / 5-10cm / >10cm of |Delta_world| (3-D)
  train_r2_overall, train_r2_xy   the same R^2 on the training split (fit vs generalisation)
`oblique_cost.<ridge|ridge_phase|mlp>`: r2_xy and cos (all phases, all bins) per feature set and world - pix, world_xy -
pix: what reading the offset in the oblique camera's pixels instead of the world costs.
--mode geom (v14, brief M10; OUT/servo_geom.json [+ servo_geom_steps.npz]): the metric servo's geometry with the
  oracle correspondence - per kept step (key_states as above: m = the key object's label pixel) the pixel is
  back-projected (spatial.backproject_plane, the camera of --camera or of the label file) onto the plane Z = z_c, z_c =
  the demo's own ee height at the key state's event chunk (--z-at chunk: the first step of the --chunk-n chunk holding
  the grasp / release onset = the prompt's 1 Hz frame = the encoder's servo_z_at: chunk rule (M10); event: the onset
  step itself = the encoder's servo_z_at: event rule (brief M11: the block's ee_events, the prompt demo's own ee_pos at
  the native event step)), u = the xy direction from ee_pos[t]
  (keyframes.servo_features_v14_np). evaluation: cos(u, the raw xy chunk mean) on the valid rows with |xy| >=
  --cos-min-norm by dist bin (<5, 5-10, 10-20, >20 cm, + far = > 10 cm) x phase (all / open / closed); theta* = the best
  global rotation of u (grid, --theta-step deg, on the far rows) and the table after it; the invalid back-projection
  fraction by reason (nan / singular / behind / far); the dz sign agreement; verdict (far cosine >= 0.6 go, < 0.2 a
  frame / sign problem: report, do not retune).
`data`: demos used / skipped by reason (+ examples), steps skipped by reason, holds (static = object moved < 2 cm),
`summary.<train|heldout>`: steps, closed / closed_moved fractions, in_hold_open_frac (steps strictly inside a hold that
the 0.06 threshold calls OPEN: a wide object - v13's grip_closed misses those carries), outside-crop fraction, |Delta|
quantiles and the distance-bin fractions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO / 'implementation') not in sys.path:
    sys.path.insert(0, str(REPO / 'implementation'))

from ksp.eval.oracle_events import gripper_width  # noqa: E402  (width = q0 - q1; imported, never copied)
from ksp11 import keyframes as KF  # noqa: E402  (numpy)
from ksp11 import spatial as SP  # noqa: E402  (its geometry is numpy; torch is optional there)

LABELS_FILE = Path(__file__).resolve().parent / 'labels.py'
LABELS_MODULE = 'ksp11_labels'          # = ksp11.eval.LABELS_MODULE: one module object for tools/ksp11/labels.py

EVENT_DELTA = 0.01                      # brief: gripper_event_steps(width, 0.01, rule='v11_1') (defaults 0.5 / 10)
EVENT_RULE = 'v11_1'
GRIP_CLOSED_THR = 0.06                  # m: grip_closed = width < 0.06 (v13 servo_grip_thr)
CORR_INPUT = 224                        # brief: corr_coords_of_pixel(224, the 0.95 crop), normalised (corr_px 1)
UNIT_EPS = 1e-6                         # D/|D| = 0 at |D| <= UNIT_EPS (an exact zero offset)       # FABLE-REVIEW
STATIC_HOLD_M = 0.02                    # m: object moved less (grasp -> destination) = a static hold  # FABLE-REVIEW
COS_MIN_NORM = 0.05                     # action units: shorter true xy chunk means get no cosine   # FABLE-REVIEW
DIST_EDGES = (0.05, 0.10)               # m: |Delta_world| bins < 5 cm, 5-10 cm, >= 10 cm
DIST_BINS = ('<5cm', '5-10cm', '>10cm')
COS_PHASES = ('all', 'open', 'closed', 'closed_moved')
MLP_HIDDEN = 32
MLP_LR = 3e-3                           # Adam step (the brief fixes 2 000 steps / batch 1 024 / seed 0)  # FABLE-REVIEW
RIDGE_LAMBDA = 1e-3
MIN_PHASE_ROWS = 16                     # ridge_phase: a phase with fewer training rows uses the pooled ridge
ACTION_NAMES_7 = ('x', 'y', 'z', 'rx', 'ry', 'rz', 'grip')
FEATURE_SETS = ('pix', 'world', 'world_xy')
FEATURE_NAMES = dict(pix=['ux', 'uy', 'norm', 'kappa', 'valid', 'grip_closed'],
                     world=['ux', 'uy', 'uz', 'norm', 'grip_closed'],
                     world_xy=['ux', 'uy', 'norm', 'kappa', 'valid', 'grip_closed'])
MODEL_KINDS = ('ridge', 'ridge_phase', 'mlp')
JSON_NAME = 'servo_feasibility.json'
FIG_R2 = 'servo_feasibility_r2.png'
FIG_COS = 'servo_feasibility_cos.png'
STEPS_NAME = 'servo_feasibility_steps.npz'
# v14 geom (brief M10)
MODES = ('fit', 'geom')                 # --mode: fit = the M8 study (default) | geom = the v14 geometric check
GEOM_CHUNK_N = 20                       # BPP's prompt chunk (prompt_chunk_n_actions): the 1 Hz frame of an event's chunk
GEOM_EDGES = (0.05, 0.10, 0.20)         # m: dist bins < 5 cm, 5-10 cm, 10-20 cm, >= 20 cm (brief M10)
GEOM_BINS = ('<5cm', '5-10cm', '10-20cm', '>20cm')
GEOM_Z_AT = ('chunk', 'event')
GEOM_JSON_NAME = 'servo_geom.json'
GEOM_STEPS_NAME = 'servo_geom_steps.npz'


def labels_module():
    """tools/ksp11/labels.py under sys.modules['ksp11_labels'] (the name ksp11.eval.labels_module uses, so a process
    that imported it there shares the module object; tools/ksp11 is not a package)."""
    mod = sys.modules.get(LABELS_MODULE)
    if mod is not None:
        return mod
    import importlib.util
    spec = importlib.util.spec_from_file_location(LABELS_MODULE, LABELS_FILE)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[LABELS_MODULE] = mod
    try:
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop(LABELS_MODULE, None)
        raise
    return mod


def model_names() -> List[str]:
    return ['zero'] + [f'{k}_{f}' for k in MODEL_KINDS for f in FEATURE_SETS]


def action_names(n: int) -> List[str]:
    return list(ACTION_NAMES_7) if n == len(ACTION_NAMES_7) else [f'a{i}' for i in range(n)]


# ------------------------------------------------------------------------------------------------ per step (pure)
def chunk_mean_targets(actions, steps, horizon: int) -> np.ndarray:
    """(n, A) mean of actions[t : t + horizon] for each t in steps; past the demo's end the last action repeats."""
    A = np.asarray(actions, np.float64)
    h = int(horizon)
    if h < 1:
        raise ValueError(f'horizon must be >= 1, got {horizon!r}')
    idx = np.minimum(np.asarray(steps, np.int64).reshape(-1, 1) + np.arange(h)[None], len(A) - 1)
    return A[idx].mean(1)


def holds_from_events(events: Sequence[Tuple[int, str]], T: int) -> List[Tuple[int, int]]:
    """[(grasp onset g, release onset r)] in time order from [(step, 'grasp' | 'release')]: a grasp opens a hold, the
    next release closes it; a grasp still open at the end holds to r = T. Two grasps in a row (the v11_1 rule never
    gives them) close the first hold at the second grasp; a release without an open hold is ignored."""
    out: List[Tuple[int, int]] = []
    g = None
    for s, kind in events:
        if kind == 'grasp':
            if g is not None:
                out.append((g, int(s)))
            g = int(s)
        elif kind == 'release':
            if g is not None:
                out.append((g, int(s)))
                g = None
        else:
            raise ValueError(f'gripper event kind {kind!r}')
    if g is not None:
        out.append((g, int(T)))
    return out


def active_holds(steps, closed, holds: Sequence[Tuple[int, int]]) -> np.ndarray:
    """(n,) int64 index into holds of each step's active key state, -1 = none: open -> the first hold with r > t (the
    next grasp's object, or the hold being closed on while the width is still >= the threshold - NOT the grasp after
    that, as a literal "next grasp after t" would give during the closing motion); closed -> the hold with g <= t < r
    (its destination); closed before any grasp / at or after the release onset (re-opening) -> -1.   # FABLE-REVIEW"""
    t = np.asarray(steps, np.int64).reshape(-1)
    c = np.asarray(closed, bool).reshape(-1)
    if not len(holds):
        return np.full(len(t), -1, np.int64)
    G = np.asarray([g for g, _ in holds], np.int64)
    R = np.asarray([r for _, r in holds], np.int64)
    k_open = np.searchsorted(R, t, side='right')                      # first hold with R > t
    k_closed = np.searchsorted(G, t, side='right') - 1                # last hold with G <= t
    ok_closed = (k_closed >= 0) & (t < R[np.clip(k_closed, 0, len(R) - 1)])
    return np.where(c, np.where(ok_closed, k_closed, -1), np.where(k_open < len(R), k_open, -1)).astype(np.int64)


def unit_norm(D) -> Tuple[np.ndarray, np.ndarray]:
    """(D / |D| with 0 where |D| <= UNIT_EPS, |D| (n, 1))."""
    D = np.asarray(D, np.float64)
    n = np.linalg.norm(D, axis=-1, keepdims=True)
    return np.where(n > UNIT_EPS, D / np.maximum(n, UNIT_EPS), 0.0), n


def features(d_pix, d_world, closed) -> Dict[str, np.ndarray]:
    """phi of every feature set (module docstring): d_pix (n, 2) normalised corr coordinates, d_world (n, 3) m.
    world_xy is an addition to the brief's two sets (pix vs world_xy isolates the projection cost from the height
    that only the 3-D world offset carries).                                                        # FABLE-REVIEW"""
    g = np.asarray(closed, np.float64).reshape(-1, 1)
    one = np.ones_like(g)
    up, npix = unit_norm(d_pix)
    uw, nw = unit_norm(d_world)
    uxy, nxy = unit_norm(np.asarray(d_world, np.float64)[:, :2])
    return dict(pix=np.concatenate([up, npix, one, one, g], 1), world=np.concatenate([uw, nw, g], 1),
                world_xy=np.concatenate([uxy, nxy, one, one, g], 1))


def _ee_pixels(lab, steps) -> Tuple[np.ndarray, np.ndarray, bool]:
    """(px (n, 2), vis (n,), projected): the labels' ee_px rows; a file without ee_px but with its agentview camera ->
    spatial.project_ee(ee_pos) inside the image (gen_k11_labels computes ee_px exactly so).           # FABLE-REVIEW"""
    if lab.ee_px is None and lab.camera is not None:
        px = SP.project_ee(lab.ee_pos[np.asarray(steps, np.int64)], lab.camera)
        S = lab.image_size
        with np.errstate(invalid='ignore'):
            vis = np.isfinite(px).all(-1) & (px[:, 0] >= 0) & (px[:, 0] < S) & (px[:, 1] >= 0) & (px[:, 1] < S)
        return np.where(vis[:, None], px, np.nan), vis, True
    px, vis = lab.ee_px_at(steps)
    return np.asarray(px, np.float64), np.asarray(vis, bool), False


def key_states(lab, gripper_states, *, stride: int = 2, grip_thr: float = GRIP_CLOSED_THR) -> dict:
    """The key-state bookkeeping shared by demo_rows (M8) and geom_rows (v14 geom): the demo's events / holds (each
    hold's object = nearest_at(g), its destination = the next-rest frame's pixel / position, moved >= STATIC_HOLD_M),
    the steps 0, stride, ..., the phase, the active hold per step (active_holds) and the rows with a key state and a
    known object -> dict(width, events, holds, obj, dst_frame, moved, skips (closed_no_hold, open_no_next_grasp,
    object_unknown), t, hold, closed, key_px (label-frame pixel, NaN = not visible), key_pos)."""
    T = lab.T
    width = np.asarray(gripper_width(gripper_states), np.float64).reshape(-1)
    if len(width) != T:
        raise ValueError(f'labels T = {T}, gripper_states {len(width)}')
    events = KF.gripper_event_steps(width, EVENT_DELTA, rule=EVENT_RULE)
    holds = holds_from_events(events, T)
    H = len(holds)
    obj = np.full(H, -1, np.int64)
    dst_frame = np.full(H, -1, np.int64)
    dst_px = np.full((H, 2), np.nan)
    dst_pos = np.full((H, 3), np.nan)
    moved = np.zeros(H, bool)
    for k, (g, _) in enumerate(holds):
        o = lab.nearest_at(g)
        obj[k] = o
        if o < 0:
            continue
        d = int(lab.next_rest_step(g)[o])
        dst_frame[k] = d
        px, vis = lab.px_at(d)
        if vis[o]:
            dst_px[k] = px[o]
        dst_pos[k] = lab.obj_pos[d, o]
        with np.errstate(invalid='ignore'):
            moved[k] = bool(np.linalg.norm(lab.obj_pos[d, o] - lab.obj_pos[g, o]) >= STATIC_HOLD_M)
    steps = np.arange(0, T, max(1, int(stride)), dtype=np.int64)
    closed = width[steps] < float(grip_thr)
    k = active_holds(steps, closed, holds)
    skips: Counter = Counter()
    skips['closed_no_hold'] = int(((k < 0) & closed).sum())
    skips['open_no_next_grasp'] = int(((k < 0) & ~closed).sum())
    i = np.flatnonzero(k >= 0)                                           # rows with a key state ...
    unknown = obj[k[i]] < 0
    skips['object_unknown'] = int(unknown.sum())
    i = i[~unknown]                                                      # ... and a known object
    ti, ki, ci = steps[i], k[i], closed[i]
    oi = obj[ki]
    px_t, _ = lab.px_at(ti)                                              # (m, O, 2), NaN = not visible
    key_px = np.where(ci[:, None], dst_px[ki], px_t[np.arange(len(i)), oi].astype(np.float64))
    key_pos = np.where(ci[:, None], dst_pos[ki], lab.obj_pos[ti, oi].astype(np.float64))
    return dict(width=width, events=events, holds=holds, obj=obj, dst_frame=dst_frame, moved=moved, skips=skips,
                n_steps=int(len(steps)), t=ti, hold=ki, closed=ci, key_px=key_px, key_pos=key_pos)


def demo_rows(lab, actions, gripper_states, *, horizon: int = 16, stride: int = 2, grip_thr: float = GRIP_CLOSED_THR,
              corr_input: int = CORR_INPUT, crop_ratio: float = SP.CROP_RATIO
              ) -> Tuple[Dict[str, np.ndarray], Counter, dict]:
    """One demo -> (rows, skips, info). rows: per kept step (an active key state and finite offsets) t, closed (= the
    key is the hold's destination), hold, moved (the hold's object moved >= STATIC_HOLD_M; open rows: the hold they
    approach), in_hold (g < t < r of its hold: an OPEN row there = the width threshold misses the grasp, e.g. a wide
    object), dist = |Delta_world|, outside_crop (key or end effector outside the 0.95 crop; kept), d_pix (n, 2),
    d_world (n, 3), key_pos (n, 3), phi_<set>, y (n, A) raw chunk-mean actions. skips: dropped steps by reason.
    info: events / holds."""
    T = lab.T
    A = np.asarray(actions, np.float64)
    ks = key_states(lab, gripper_states, stride=stride, grip_thr=grip_thr)
    if len(A) != T:
        raise ValueError(f'labels T = {T}, actions {len(A)}, gripper_states {len(ks["width"])}')
    events, holds, obj, dst_frame, moved = ks['events'], ks['holds'], ks['obj'], ks['dst_frame'], ks['moved']
    skips = ks['skips']
    ti, ki, ci, key_px, key_pos = ks['t'], ks['hold'], ks['closed'], ks['key_px'], ks['key_pos']
    ee_px, ok, projected = _ee_pixels(lab, ti)
    skips['ee_not_visible'] = int((~ok).sum())
    bad = ok & ~np.isfinite(key_px).all(-1)
    skips['key_not_visible'] = int(bad.sum())
    ok &= ~bad
    ee_pos = lab.ee_pos[ti].astype(np.float64)
    bad = ok & ~(np.isfinite(key_pos).all(-1) & np.isfinite(ee_pos).all(-1))
    skips['nan_position'] = int(bad.sum())
    ok &= ~bad
    j = np.flatnonzero(ok)
    kw = dict(crop_ratio=crop_ratio, src=lab.image_size, corr_px=1)
    c_key, in_key = SP.corr_coords_of_pixel(key_px[j], corr_input, **kw)
    c_ee, in_ee = SP.corr_coords_of_pixel(ee_px[j], corr_input, **kw)
    d_pix, d_world = c_key - c_ee, key_pos[j] - ee_pos[j]
    phi = features(d_pix, d_world, ci[j])
    G = np.asarray([g for g, _ in holds] or [0], np.int64)
    R = np.asarray([r for _, r in holds] or [0], np.int64)
    rows = dict(t=ti[j], closed=ci[j], hold=ki[j], moved=moved[ki[j]], in_hold=(G[ki[j]] < ti[j]) & (ti[j] < R[ki[j]]),
                dist=np.linalg.norm(d_world, axis=-1), outside_crop=~(in_key & in_ee), d_pix=d_pix, d_world=d_world,
                key_pos=key_pos[j], y=chunk_mean_targets(A, ti[j], horizon),
                **{f'phi_{f}': phi[f] for f in FEATURE_SETS})
    info = dict(T=T, n_steps=ks['n_steps'], n_kept=int(len(j)), events=[(int(s), str(x)) for s, x in events],
                holds=[dict(g=int(g), r=int(r), obj=int(obj[j]), dst_frame=int(dst_frame[j]), moved=bool(moved[j]))
                       for j, (g, r) in enumerate(holds)], ee_px_projected=bool(projected))
    return rows, skips, info


# ------------------------------------------------------------------------------------------------ v14 geom (brief M10)
def geom_rows(lab, actions, gripper_states, *, camera=None, horizon: int = 16, stride: int = 2,
              grip_thr: float = GRIP_CLOSED_THR, chunk_n: int = GEOM_CHUNK_N, z_at: str = 'chunk',
              max_dist: float = KF.SERVO14_MAX_DIST, crop_ratio: float = SP.CROP_RATIO
              ) -> Tuple[Dict[str, np.ndarray], Counter, dict]:
    """One demo -> (rows, skips, info) of the v14 geometric check (module docstring, --mode geom). The key states as
    demo_rows (key_states: the oracle m = the key object's label pixel - CORR_PX of the candidate's object: open -> the next
    grasp object now, closed -> the destination); z_c = the demo's own ee height at the key state's event chunk (z_at
    'chunk': the first step of the 20-step chunk holding the grasp / release onset = the prompt's 1 Hz frame, the policy's
    servo_z_at: chunk rule with the demo as its own prompt; 'event': the onset step itself = the policy's servo_z_at:
    event rule, brief M11); the pixel in the camera's frame ->
    spatial.backproject_plane onto Z = z_c (ref = the current ee_pos, max_dist) -> d = X - ee_pos[t], u =
    keyframes.servo_features_v14_np's direction; y = the raw chunk-mean action. camera = (P, image_size) or None (the label
    file's own cam_agentview / image_size). rows keep the invalid back-projections (valid False, reason = BP_REASONS
    code): t, closed, hold, moved, valid, reason, dist, dz, u (n, 2), y (n, A), z_c, X (n, 3), key_pos (n, 3),
    outside_crop. skips: steps without a key state / object / visible key / finite ee_pos."""
    T = lab.T
    A = np.asarray(actions, np.float64)
    ks = key_states(lab, gripper_states, stride=stride, grip_thr=grip_thr)
    if len(A) != T:
        raise ValueError(f'labels T = {T}, actions {len(A)}')
    if camera is None:
        if lab.camera is None:
            raise ValueError('no camera: the label file has no cam_agentview (pass --camera)')
        P, size = np.asarray(lab.camera, np.float64), int(lab.image_size)
    else:
        P, size = np.asarray(camera[0], np.float64), int(camera[1])
    skips = ks['skips']
    ti, ki, ci, key_px = ks['t'], ks['hold'], ks['closed'], ks['key_px']
    ee = lab.ee_pos[ti].astype(np.float64)
    bad = ~np.isfinite(key_px).all(-1)
    skips['key_not_visible'] = int(bad.sum())
    bad2 = ~bad & ~np.isfinite(ee).all(-1)
    skips['nan_position'] = int(bad2.sum())
    j = np.flatnonzero(~bad & ~bad2)
    ti, ki, ci, key_px, ee = ti[j], ki[j], ci[j], key_px[j], ee[j]
    holds = ks['holds']
    G = np.asarray([g for g, _ in holds] or [0], np.int64)
    R = np.asarray([r for _, r in holds] or [0], np.int64)
    ev = np.where(ci, R[ki], G[ki])                                      # open -> the grasp, closed -> the release
    zs = (ev // int(chunk_n)) * int(chunk_n) if z_at == 'chunk' else ev
    zs = np.clip(zs, 0, T - 1)
    z_c = lab.ee_pos[zs, 2].astype(np.float64)
    px = key_px * (float(size) / float(lab.image_size))                 # the label frame -> the camera's frame
    _, inside = SP.ee_coords(key_px, CORR_INPUT, crop_ratio, src=lab.image_size)
    X, valid, reason = SP.backproject_plane(px, z_c, P, ref=ee, max_dist=max_dist, with_reason=True)
    phi, u, dist, dz = KF.servo_features_v14_np(X, ee, np.ones(len(ti)), valid, ci)
    rows = dict(t=ti, closed=ci, hold=ki, moved=ks['moved'][ki], valid=valid, reason=reason.astype(np.int64),
                dist=np.where(valid, dist, np.nan), dz=np.where(valid, dz, np.nan), u=u,
                y=chunk_mean_targets(A, ti, horizon), z_c=z_c, X=X, key_pos=ks['key_pos'][j], outside_crop=~inside)
    info = dict(T=T, n_steps=ks['n_steps'], n_kept=int(len(ti)), events=[(int(s), str(x)) for s, x in ks['events']],
                holds=[dict(g=int(g), r=int(r), obj=int(ks['obj'][h]), dst_frame=int(ks['dst_frame'][h]),
                            moved=bool(ks['moved'][h])) for h, (g, r) in enumerate(holds)], ee_px_projected=False)
    return rows, skips, info


def geom_bin(dist) -> np.ndarray:
    """(n,) 0..3 = dist < 5 cm / 5-10 cm / 10-20 cm / >= 20 cm (GEOM_EDGES)."""
    return np.digitize(np.asarray(dist, np.float64), GEOM_EDGES).astype(np.int64)


def _cos_table(cu, cs, theta: float, rows: Dict[str, np.ndarray]) -> dict:
    """{phase: {bin: dict(mean, n)}} of cos(R(theta) u, y_xy) = cos(theta) cu + sin(theta) cs on the scored rows."""
    cos = math.cos(math.radians(theta)) * cu + math.sin(math.radians(theta)) * cs
    b = geom_bin(rows['dist'])
    far = rows['dist'] > KF.SERVO14_FAR
    out = {}
    for ph, pm in (('all', np.ones(len(cos), bool)), ('open', ~rows['closed']), ('closed', rows['closed'])):
        m0 = pm & rows['scored']
        row = {'all': dict(mean=float(cos[m0].mean()) if m0.any() else None, n=int(m0.sum()))}
        for bi, bn in enumerate(GEOM_BINS):
            m = m0 & (b == bi)
            row[bn] = dict(mean=float(cos[m].mean()) if m.any() else None, n=int(m.sum()))
        m = m0 & far
        row['far'] = dict(mean=float(cos[m].mean()) if m.any() else None, n=int(m.sum()))
        out[ph] = row
    return out


def geom_evaluate(ds: Dict[str, np.ndarray], *, cos_min_norm: float = COS_MIN_NORM, theta_step: float = 0.5) -> dict:
    """The v14 geometric check of a geom step table (module docstring): over the valid rows whose true xy chunk mean is
    >= cos_min_norm (action units; scored rows) the cosine between the geometric direction u and the xy chunk mean by
    distance bin x phase (+ 'far' = dist > 0.10 m); the best global rotation theta* of u in the xy plane by a grid search
    over [-180, 180) in theta_step degrees maximising the mean cosine of the far scored rows (all scored rows without
    any far one; the closed form atan2 is reported as a check), the table after it; the invalid back-projection fraction
    (overall, per phase, per reason); the z sign agreement (dz vs the z chunk mean, |dz| > 5 cm); a suggested verdict
    on the far cosine (>= 0.6 go, < 0.2 a frame / sign problem; executor's decision)."""
    valid = np.asarray(ds['valid'], bool)
    closed = np.asarray(ds['closed'], bool)
    y = np.asarray(ds['y'], np.float64)
    u = np.asarray(ds['u'], np.float64)
    dist = np.where(valid, np.asarray(ds['dist'], np.float64), np.nan)
    ny = np.linalg.norm(y[:, :2], axis=1)
    nu = np.linalg.norm(u, axis=1)
    scored = valid & (ny >= float(cos_min_norm)) & (nu > 1e-9)
    uh = u / np.maximum(nu, 1e-12)[:, None]
    yh = y[:, :2] / np.maximum(ny, 1e-12)[:, None]
    cu = np.where(scored, (uh * yh).sum(1), 0.0)                         # cos at theta = 0
    cs = np.where(scored, uh[:, 0] * yh[:, 1] - uh[:, 1] * yh[:, 0], 0.0)   # d cos / d theta at 0
    rows = dict(dist=np.nan_to_num(dist, nan=-1.0), closed=closed, scored=scored)
    far = scored & (rows['dist'] > KF.SERVO14_FAR)
    obj_rows = far if far.any() else scored
    grid = np.arange(-180.0, 180.0, float(theta_step))
    if obj_rows.any():
        a, b = float(cu[obj_rows].mean()), float(cs[obj_rows].mean())
        score = np.cos(np.radians(grid)) * a + np.sin(np.radians(grid)) * b
        theta_star = float(grid[int(np.argmax(score))])
        closed_form = float(math.degrees(math.atan2(b, a)))
    else:
        theta_star, closed_form, score = 0.0, None, np.zeros(len(grid))
    t0, ts = _cos_table(cu, cs, 0.0, rows), _cos_table(cu, cs, theta_star, rows)
    reason = np.asarray(ds['reason'], np.int64)
    n = len(valid)
    inv = dict(frac=float((~valid).mean()) if n else None, n=int(n),
               by_reason={KF.BP_REASONS[c]: int((reason == c).sum()) for c in range(1, len(KF.BP_REASONS))},
               open=float((~valid[~closed]).mean()) if (~closed).any() else None,
               closed=float((~valid[closed]).mean()) if closed.any() else None)
    dz = np.asarray(ds['dz'], np.float64)
    zm = valid & (np.abs(np.nan_to_num(dz)) > 0.05) & (np.abs(y[:, 2]) > 1e-6) if y.shape[1] > 2 else np.zeros(n, bool)
    z_agree = dict(frac=float((np.sign(dz[zm]) == np.sign(y[zm, 2])).mean()) if zm.any() else None, n=int(zm.sum()))
    c0, c1 = t0['all']['far']['mean'], ts['all']['far']['mean']
    if c0 is None:
        verdict = 'no_far_rows'
    elif c0 >= 0.6:
        verdict = 'go'
    elif c1 is not None and c1 >= 0.6:
        verdict = 'rotation'                     # a global frame rotation theta* explains it (servo_rot learned starts at 0)
    elif c1 is None or abs(c1) < 0.2:
        verdict = 'frame_or_sign_problem'
    else:
        verdict = 'marginal'
    return dict(n_rows=int(n), n_valid=int(valid.sum()), n_scored=int(scored.sum()), n_far=int(far.sum()),
                cos_theta0=t0, theta_star_deg=theta_star, theta_star_closed_form_deg=closed_form,
                theta_objective=('far' if far.any() else 'all'), cos_theta_star=ts, cos_far_theta0=c0,
                cos_far_theta_star=c1, invalid=inv, z_sign_agree=z_agree, verdict=verdict,
                dist_cm_q=(dict(zip(('p10', 'p50', 'p90'), np.percentile(dist[valid] * 100.0, [10, 50, 90]).round(2)
                                    .tolist())) if valid.any() else None),
                outside_crop_frac=float(np.asarray(ds['outside_crop'], bool).mean()) if n else None)


def print_geom(ev: dict) -> None:
    print(f"\nv14 geom: {ev['n_rows']} rows, {ev['n_valid']} valid, {ev['n_scored']} scored, {ev['n_far']} far; invalid "
          f"{_fmt(ev['invalid']['frac'])} {ev['invalid']['by_reason']}")
    for name, tab in (('theta 0', ev['cos_theta0']), (f"theta* {ev['theta_star_deg']:+.1f} deg", ev['cos_theta_star'])):
        print(f'  cos(u, xy chunk mean) at {name}')
        for ph, row in tab.items():
            print(f'    {ph:7s} ' + '  '.join(f"{b} {_fmt(row[b]['mean'])} ({row[b]['n']})" for b in ('all',) + GEOM_BINS
                                            + ('far',)))
    print(f"  far cosine {_fmt(ev['cos_far_theta0'])} -> {_fmt(ev['cos_far_theta_star'])} after theta* "
          f"(closed form {ev['theta_star_closed_form_deg']}); z sign agree {ev['z_sign_agree']}; verdict {ev['verdict']}")


def run_geom(args, log=print) -> dict:
    """--mode geom: collect the geom step table (geom_rows over every selected demo) -> geom_evaluate -> OUT/servo_geom.json
    (+ the step table with --save-steps)."""
    import functools
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    camera = None if args.camera is None else SP.load_camera(args.camera)
    log(f'servo geom (v14): labels {args.labels_root}, camera {args.camera or "each label file"}, H = {args.horizon}, '
        f'stride {args.stride}, z_c at the {args.z_at}')
    fn = functools.partial(geom_rows, camera=camera, chunk_n=args.chunk_n, z_at=args.z_at, max_dist=args.max_dist)
    ds, data = collect(args.labels_root, args.canonical_root, horizon=args.horizon, stride=args.stride, split=None,
                       max_demos=args.max_demos, roles=args.roles, grip_thr=args.grip_thr, log=log, row_fn=fn)
    ev = geom_evaluate(ds, cos_min_norm=args.cos_min_norm, theta_step=args.theta_step)
    config = dict(mode='geom', labels_root=str(args.labels_root), canonical_root=None if args.canonical_root is None
                  else str(args.canonical_root), camera=None if args.camera is None else str(args.camera),
                  horizon=int(args.horizon), stride=int(args.stride), max_demos=args.max_demos, roles=args.roles,
                  grip_thr=float(args.grip_thr), chunk_n=int(args.chunk_n), z_at=args.z_at,
                  max_dist_m=float(args.max_dist), cos_min_norm=float(args.cos_min_norm),
                  theta_step_deg=float(args.theta_step), dist_edges_m=list(GEOM_EDGES), far_m=KF.SERVO14_FAR,
                  unit_eps_m=KF.SERVO_UNIT_EPS)
    notes = [
        'Oracle correspondence: m = the key object\'s label pixel (open: the next grasp object now; closed: its '
        'destination), the demo is its own prompt (z_c from its own ee_pos at the event chunk): an upper bound of the '
        'policy\'s geometry, isolating the camera frame / sign / plane assumption from matching errors.',
        'cos is between the geometric unit direction u (the target point - ee_pos, xy) and the RAW xy chunk mean of the '
        'next horizon actions; rows with |chunk mean xy| < cos_min_norm are not scored.',
        'theta* rotates u in the xy plane (the v14 servo_rot calibration); verdict is a suggestion: far cosine >= 0.6 '
        '-> go, < 0.2 -> a frame / sign problem (report, do not retune).']
    result = dict(schema='ksp14-servo-geom-1', created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                  config=config, data={k: v for k, v in data.items() if k != 'demo_uids'}, evaluation=ev, notes=notes,
                  seconds=round(time.time() - t0, 1))
    if args.save_steps:
        keep = ('t', 'closed', 'hold', 'moved', 'valid', 'reason', 'dist', 'dz', 'u', 'y', 'z_c', 'X', 'demo', 'task')
        np.savez_compressed(out / GEOM_STEPS_NAME, demo_uids=np.asarray(data['demo_uids']),
                            task_uids=np.asarray(data['task_uids']),
                            **{k: ds[k].astype(np.float32) if ds[k].dtype == np.float64 else ds[k] for k in keep})
        result['steps_file'] = str(out / GEOM_STEPS_NAME)
    (out / GEOM_JSON_NAME).write_text(json.dumps(_jsonable(result), indent=1) + '\n')
    print_geom(ev)
    log(f'wrote {out / GEOM_JSON_NAME} ({result["seconds"]} s)')
    return result


# ------------------------------------------------------------------------------------------------ the data set
def split_tasks(tasks: Iterable[str], frac: float = 0.2, seed: int = 0) -> List[str]:
    """Held-out task uids: the round(frac n) (>= 1, <= n - 1) tasks with the smallest sha1('<seed>:<task uid>'),
    sorted. Deterministic for a given task set and seed."""                                        # FABLE-REVIEW
    ts = sorted(set(str(t) for t in tasks))
    f = float(frac)
    if not 0.0 < f < 1.0:
        raise ValueError(f'--split must be a held-out task fraction in (0, 1), got {frac!r}')
    if len(ts) < 2:
        raise ValueError(f'a task split needs >= 2 tasks, got {len(ts)}')
    k = min(max(int(round(f * len(ts))), 1), len(ts) - 1)
    order = sorted(ts, key=lambda u: hashlib.sha1(f'{int(seed)}:{u}'.encode()).hexdigest())
    return sorted(order[:k])


def task_of(uid: str, entry: dict) -> str:
    return str(entry.get('task_uid') or str(uid).rsplit('::', 1)[0])


def _round_robin(episodes: Sequence[Tuple[str, str]], n: int) -> List[Tuple[str, str]]:
    by_task: Dict[str, List[str]] = OrderedDict()
    for uid, task in sorted(episodes, key=lambda e: (e[1], e[0])):
        by_task.setdefault(task, []).append(uid)
    out: List[Tuple[str, str]] = []
    queues = [(t, list(us)) for t, us in by_task.items()]
    while len(out) < n and any(q for _, q in queues):
        for t, q in queues:
            if q and len(out) < n:
                out.append((q.pop(0), t))
    return out


def select_episodes(episodes: Sequence[Tuple[str, str]], max_demos: Optional[int],
                    heldout: Iterable[str] = ()) -> List[Tuple[str, str]]:
    """[(uid, task)] sorted by task then uid. max_demos N -> the held-out tasks get round(N x their share of the demos)
    (>= 1 when they have any, and the training tasks >= 1 too), each split taken round-robin over its tasks (uids in
    sorted order), so a smoke run keeps both splits and many tasks.                                  # FABLE-REVIEW"""
    eps = sorted(((str(u), str(t)) for u, t in episodes), key=lambda e: (e[1], e[0]))
    if not max_demos or int(max_demos) >= len(eps):
        return eps
    ho_set = set(heldout)
    ho = [e for e in eps if e[1] in ho_set]
    tr = [e for e in eps if e[1] not in ho_set]
    N = int(max_demos)
    n_ho = int(round(N * len(ho) / len(eps)))
    if ho and tr and N >= 2:
        n_ho = min(max(n_ho, 1), N - 1)
    n_ho = min(n_ho, len(ho))
    out = _round_robin(ho, n_ho) + _round_robin(tr, N - n_ho)
    return sorted(out, key=lambda e: (e[1], e[0]))


def _under(p: Path, root: Path) -> bool:
    try:
        p.resolve().relative_to(root.resolve())
        return True
    except (ValueError, OSError):
        return False


def resolve_hdf5(uid: str, entry: dict, canonical_root=None) -> Tuple[Path, str]:
    """(canonical HDF5 path, demo key) of an index episode (module docstring: the recorded `hdf5` / `demo_key` of
    gen_k11_labels.py; with a canonical root: the recorded path under it, else its longest suffix of >= 2 components
    under it, else <root>/<repo basename>/<path in repo> of the task uid). FileNotFoundError naming the tried paths.
    A recorded path OUTSIDE a given root is not used (a wrong root fails loudly instead of reading another copy; an
    aug labels root needs its own canonical root, or none).                                         # FABLE-REVIEW"""
    key = str(entry.get('demo_key') or str(uid).rsplit('::', 1)[-1])
    rec = entry.get('hdf5') or entry.get('canonical_path')
    root = None if canonical_root is None else Path(str(canonical_root)).expanduser()
    cands: List[Path] = []
    if rec:
        p = Path(str(rec))
        if root is None or _under(p, root):
            cands.append(p)
        if root is not None:
            parts = p.parts[1:] if p.is_absolute() else p.parts
            cands += [root.joinpath(*parts[i:]) for i in range(max(len(parts) - 1, 0))]
    task = task_of(uid, entry)
    if root is not None and '::' in task:
        repo, rel = task.split('::', 1)
        cands.append(root / Path(repo).name / rel)
    for c in cands:
        if c.is_file():
            return c, key
    raise FileNotFoundError(f'no canonical HDF5 for {uid!r} (tried {[str(c) for c in cands[:6]]}'
                            f'{" ..." if len(cands) > 6 else ""})')


def open_hdf5(path):
    """The canonical file, read-only (h5py imported here: the rest of the tool needs numpy only). Tests substitute a
    reader with the same `with` / file['data/<key>/...'] interface."""
    import h5py
    return h5py.File(str(path), 'r')


def read_demo_arrays(handle, demo_key: str) -> Tuple[np.ndarray, np.ndarray]:
    """(actions (T, A), gripper_states (T, 2)) float64 of data/<demo_key> in an open canonical file."""
    g = f'data/{demo_key}'
    return (np.asarray(handle[f'{g}/actions'][()], np.float64),          # [()] = the whole dataset (h5py and numpy)
            np.asarray(handle[f'{g}/obs/gripper_states'][()], np.float64))


def collect(labels_root, canonical_root=None, *, horizon: int = 16, stride: int = 2, split: Optional[float] = 0.2,
            split_seed: int = 0, max_demos: Optional[int] = None, roles: Optional[Sequence[str]] = None,
            grip_thr: float = GRIP_CLOSED_THR, log=print, row_fn=None) -> Tuple[Dict[str, np.ndarray], dict]:
    """Every selected demo -> (the step table: demo_rows' rows concatenated + demo / task / heldout per row, the data
    report). Demos that cannot be read are skipped and counted by reason (with a few example uids). v14 (brief M10):
    row_fn(lab, actions, gripper_states, horizon=, stride=, grip_thr=) replaces demo_rows (geom_rows for --mode geom);
    split None = no held-out tasks (every heldout flag False; one task is enough)."""
    LB = labels_module()
    store = LB.LabelStore(labels_root, cache=4)
    idx = store.index()
    eps = idx.get('episodes') if isinstance(idx.get('episodes'), dict) else None
    if not eps:
        raise ValueError(f'{store.root}/index.json has no episodes (a gen_k11_labels.py root is needed: its index '
                         'records each demo\'s hdf5 / demo_key)')
    keep_roles = None if not roles else set(roles)
    listed = [(str(u), task_of(u, e)) for u, e in eps.items() if isinstance(e, dict)
              and (keep_roles is None or e.get('role') in keep_roles)]
    if not listed:
        raise ValueError(f'no index episode with a role in {sorted(keep_roles or [])}')
    heldout = set() if split is None else set(split_tasks([t for _, t in listed], split, split_seed))
    chosen = select_episodes(listed, max_demos, heldout)
    skipped: Counter = Counter()
    examples: Dict[str, List[str]] = {}

    def skip(uid, reason, msg=''):
        skipped[reason] += 1
        ex = examples.setdefault(reason, [])
        if len(ex) < 5:
            ex.append(f'{uid}{": " + msg if msg else ""}')
    by_file: Dict[Path, List[Tuple[str, str, str]]] = OrderedDict()
    resolved: Dict[Tuple[str, str], Path] = {}
    for uid, task in chosen:
        e = eps[uid]
        ck = (str(e.get('hdf5') or e.get('canonical_path') or ''), task)
        try:
            if ck in resolved:
                path, key = resolved[ck], str(e.get('demo_key') or uid.rsplit('::', 1)[-1])
            else:
                path, key = resolve_hdf5(uid, e, canonical_root)
                resolved[ck] = path
        except FileNotFoundError as exc:
            skip(uid, 'hdf5_not_found', str(exc))
            continue
        by_file.setdefault(path, []).append((uid, key, task))
    parts: List[Dict[str, np.ndarray]] = []
    demo_uids: List[str] = []
    tasks = sorted({t for _, t in chosen})
    task_index = {t: i for i, t in enumerate(tasks)}
    step_skips: Counter = Counter()
    n_events, n_holds, n_static, n_proj, action_dim = 0, 0, 0, 0, None
    t0 = time.time()
    done = 0
    for path in sorted(by_file):
        try:
            handle = open_hdf5(path)
        except ImportError as exc:                   # no h5py: nothing can be read - say so once
            raise RuntimeError(f'reading the canonical HDF5 files needs h5py ({exc})') from exc
        except Exception as exc:                     # noqa: BLE001 - reported per demo, never raised
            for uid, _, _ in by_file[path]:
                skip(uid, 'hdf5_unreadable', f'{type(exc).__name__}: {exc}')
            continue
        with handle:
            for uid, key, task in by_file[path]:
                done += 1
                try:
                    actions, grip = read_demo_arrays(handle, key)
                except KeyError as exc:
                    skip(uid, 'hdf5_key_missing', f'{path}: {exc}')
                    continue
                try:
                    lab = store.load(uid)
                except (FileNotFoundError, ValueError) as exc:
                    skip(uid, 'labels_unusable', str(exc)[:200])
                    continue
                if actions.ndim != 2 or not (len(actions) == lab.T == len(grip)):
                    skip(uid, 'T_mismatch', f'labels {lab.T}, actions {actions.shape}, gripper_states {grip.shape}')
                    continue
                if action_dim is None:
                    action_dim = int(actions.shape[1])
                elif actions.shape[1] != action_dim:
                    skip(uid, 'action_dim_mismatch', f'{actions.shape[1]} != {action_dim}')
                    continue
                try:
                    rows, sk, info = (row_fn or demo_rows)(lab, actions, grip, horizon=horizon, stride=stride,
                                                           grip_thr=grip_thr)
                except Exception as exc:  # noqa: BLE001 - one odd demo must not end a long run    # FABLE-REVIEW
                    skip(uid, 'demo_error', f'{type(exc).__name__}: {exc}'[:200])
                    continue
                step_skips.update(sk)
                n_events += len(info['events'])
                n_holds += len(info['holds'])
                n_static += sum(not h['moved'] for h in info['holds'] if h['obj'] >= 0)
                n_proj += int(info['ee_px_projected'])
                if not len(rows['t']):
                    skip(uid, 'no_kept_step')
                    continue
                n = len(rows['t'])
                rows['demo'] = np.full(n, len(demo_uids), np.int64)
                rows['task'] = np.full(n, task_index[task], np.int64)
                rows['heldout'] = np.full(n, task in heldout, bool)
                demo_uids.append(uid)
                parts.append(rows)
                if done % 200 == 0:
                    log(f'  {done} / {len(chosen)} demos ({time.time() - t0:.0f} s)')
    if not parts:
        raise ValueError(f'no usable demo (skipped: {dict(skipped)}; e.g. {examples})')
    ds = {k: np.concatenate([p[k] for p in parts], 0) for k in parts[0]}
    report = dict(
        n_index_episodes=len(eps), n_listed=len(listed), n_selected=len(chosen), n_used=len(demo_uids),
        skipped_demos=dict(skipped), skipped_examples=examples, skipped_steps=dict(step_skips),
        tasks=dict(train=[t for t in tasks if t not in heldout], heldout=[t for t in tasks if t in heldout],
                   heldout_of_all_listed=sorted(heldout)),
        n_events=n_events, n_holds=n_holds, n_static_holds=n_static, n_demos_ee_px_projected=n_proj,
        action_dim=action_dim, demo_uids=demo_uids, task_uids=tasks)
    return ds, report


# ------------------------------------------------------------------------------------------------ models (numpy)
def _standardiser(X) -> Tuple[np.ndarray, np.ndarray]:
    X = np.asarray(X, np.float64)
    mu, sd = X.mean(0), X.std(0)
    return mu, np.where(sd > 1e-12, sd, 1.0)                    # a constant column -> 0 after centring


def fit_ridge(X, Y, lam: float = RIDGE_LAMBDA) -> dict:
    """Closed-form ridge on standardised columns with an unpenalised intercept: (Xs'Xs / n + lam I) W = Xs'(Y - mean)
    / n. A constant column (kappa, valid, grip within one phase) gets weight 0."""                 # FABLE-REVIEW
    X, Y = np.asarray(X, np.float64), np.asarray(Y, np.float64)
    mu, sd = _standardiser(X)
    Xs = (X - mu) / sd
    ym = Y.mean(0)
    n = max(len(X), 1)
    W = np.linalg.solve(Xs.T @ Xs / n + float(lam) * np.eye(X.shape[1]), Xs.T @ (Y - ym) / n)
    return dict(kind='ridge', mu=mu, sd=sd, W=W, ym=ym)


def predict_ridge(m: dict, X) -> np.ndarray:
    return ((np.asarray(X, np.float64) - m['mu']) / m['sd']) @ m['W'] + m['ym']


def fit_ridge_phase(X, Y, closed, lam: float = RIDGE_LAMBDA) -> dict:
    """One ridge per phase (open / closed); a phase with < MIN_PHASE_ROWS training rows uses the pooled ridge."""
    c = np.asarray(closed, bool)
    pooled = fit_ridge(X, Y, lam)
    parts = {}
    for name, m in (('open', ~c), ('closed', c)):
        parts[name] = fit_ridge(np.asarray(X)[m], np.asarray(Y)[m], lam) if m.sum() >= MIN_PHASE_ROWS else pooled
    return dict(kind='ridge_phase', open=parts['open'], closed=parts['closed'],
                pooled_fallback=[k for k in ('open', 'closed') if parts[k] is pooled])


def predict_ridge_phase(m: dict, X, closed) -> np.ndarray:
    c = np.asarray(closed, bool)
    return np.where(c[:, None], predict_ridge(m['closed'], X), predict_ridge(m['open'], X))


_GELU_C = math.sqrt(2.0 / math.pi)


def _gelu(z) -> Tuple[np.ndarray, np.ndarray]:
    """GELU, tanh form (torch's approximate='tanh'; nn.GELU's exact erf form differs by < 1e-3)    # FABLE-REVIEW"""
    t = np.tanh(_GELU_C * z * (1.0 + 0.044715 * (z * z)))          # (z ** 3 is ~10x slower in numpy)
    return 0.5 * z * (1.0 + t), t


def _gelu_grad(z, t) -> np.ndarray:
    return 0.5 * (1.0 + t) + 0.5 * z * (1.0 - t * t) * _GELU_C * (1.0 + 3.0 * 0.044715 * z * z)


def fit_mlp(X, Y, *, hidden: int = MLP_HIDDEN, steps: int = 2000, batch: int = 1024, lr: float = MLP_LR, seed: int = 0,
            log_every: int = 100) -> dict:
    """d -> hidden GELU -> A on standardised X, MSE, Adam (betas 0.9 / 0.999, eps 1e-8, no weight decay); first layer
    U(+-1 / sqrt(d)) (torch's Linear default), last layer ZERO (the v13 head's init: step 0 = the zero predictor);
    batches = consecutive slices of per-epoch permutations (the whole set when n < batch); rng = default_rng(seed)."""
    X, Y = np.asarray(X, np.float64), np.asarray(Y, np.float64)
    rng = np.random.default_rng(int(seed))
    mu, sd = _standardiser(X)
    Xs = (X - mu) / sd
    n, d = Xs.shape
    bound = 1.0 / math.sqrt(d)
    P = [rng.uniform(-bound, bound, (d, hidden)), rng.uniform(-bound, bound, hidden), np.zeros((hidden, Y.shape[1])),
         np.zeros(Y.shape[1])]
    M = [np.zeros_like(p) for p in P]
    V = [np.zeros_like(p) for p in P]
    B = min(int(batch), n)
    perm, pos = rng.permutation(n), 0
    curve = []
    for it in range(1, int(steps) + 1):
        if pos + B > n:
            perm, pos = rng.permutation(n), 0
        ib = perm[pos:pos + B]
        pos += B
        xb, yb = Xs[ib], Y[ib]
        z = xb @ P[0] + P[1]
        h, t = _gelu(z)
        err = h @ P[2] + P[3] - yb
        go = 2.0 * err / err.size
        gz = (go @ P[2].T) * _gelu_grad(z, t)
        grads = (xb.T @ gz, gz.sum(0), h.T @ go, go.sum(0))
        for p, g, m, v in zip(P, grads, M, V):
            m *= 0.9
            m += 0.1 * g
            v *= 0.999
            v += 0.001 * g * g
            p -= float(lr) * (m / (1.0 - 0.9 ** it)) / (np.sqrt(v / (1.0 - 0.999 ** it)) + 1e-8)
        if it == 1 or it % int(log_every) == 0 or it == int(steps):
            curve.append([it, float((err ** 2).mean())])
    return dict(kind='mlp', mu=mu, sd=sd, W1=P[0], b1=P[1], W2=P[2], b2=P[3], curve=curve)


def predict_mlp(m: dict, X) -> np.ndarray:
    Xs = (np.asarray(X, np.float64) - m['mu']) / m['sd']
    return _gelu(Xs @ m['W1'] + m['b1'])[0] @ m['W2'] + m['b2']


# ------------------------------------------------------------------------------------------------ metrics
def dist_bin(dist) -> np.ndarray:
    """(n,) 0 / 1 / 2 = |Delta_world| < 5 cm / 5-10 cm / >= 10 cm."""
    return np.digitize(np.asarray(dist, np.float64), DIST_EDGES).astype(np.int64)


def _r2(mse: np.ndarray, var: np.ndarray, dims) -> Optional[float]:
    dims = [d for d in dims if var[d] > 1e-12]
    return None if not dims else float(1.0 - mse[dims].sum() / var[dims].sum())


def xy_cosine(P, Y, std, eps: float = 1e-12) -> Tuple[np.ndarray, np.ndarray]:
    """(cos (n,), |true xy| (n,)) of the xy chunk means in ACTION units (P, Y normalised; std the normaliser); a zero
    prediction has cos 0."""
    p = np.asarray(P, np.float64)[:, :2] * std[:2]
    y = np.asarray(Y, np.float64)[:, :2] * std[:2]
    npn, ny = np.linalg.norm(p, axis=1), np.linalg.norm(y, axis=1)
    cos = np.where((npn > eps) & (ny > eps), (p * y).sum(1) / np.maximum(npn * ny, eps), 0.0)
    return cos, ny


def score(P, Y, std, closed, dist, moved, *, cos_min_norm: float = COS_MIN_NORM) -> dict:
    """Metrics of predictions P against Y (both (n, A) in normaliser units) - module docstring. R^2 is relative to the
    scored split's own mean (sklearn's convention), so the zero predictor's R^2 = -mean^2 / var <= 0.  # FABLE-REVIEW"""
    P, Y = np.asarray(P, np.float64), np.asarray(Y, np.float64)
    c = np.asarray(closed, bool)
    A = Y.shape[1]
    mse = ((P - Y) ** 2).mean(0)
    var = Y.var(0)
    out = dict(n=int(len(Y)), mse=mse.tolist(), mse_overall=float(mse.mean()),
               r2=[None if var[d] <= 1e-12 else float(1.0 - mse[d] / var[d]) for d in range(A)],
               r2_overall=_r2(mse, var, range(A)), r2_xy=_r2(mse, var, (0, 1)) if A >= 2 else None, by_phase={})
    for name, m in (('open', ~c), ('closed', c)):
        if m.any():
            ms, vs = ((P[m] - Y[m]) ** 2).mean(0), Y[m].var(0)
            out['by_phase'][name] = dict(n=int(m.sum()), mse_overall=float(ms.mean()),
                                         r2_xy=_r2(ms, vs, (0, 1)) if A >= 2 else None)
        else:
            out['by_phase'][name] = dict(n=0, mse_overall=None, r2_xy=None)
    if A >= 2:
        cos, ny = xy_cosine(P, Y, std)
        ok = ny >= float(cos_min_norm)
        b = dist_bin(dist)
        mv = np.asarray(moved, bool)
        phases = dict(all=np.ones(len(Y), bool), open=~c, closed=c, closed_moved=c & mv)
        table = {}
        for ph, pm in phases.items():
            row = {}
            for bi, bn in [(-1, 'all')] + list(enumerate(DIST_BINS)):
                m = pm & ok & (True if bi < 0 else (b == bi))
                row[bn] = dict(mean=float(cos[m].mean()) if m.any() else None, n=int(m.sum()))
            table[ph] = row
        out['cos'] = table
    return out


def evaluate(ds: Dict[str, np.ndarray], *, ridge_lambda: float = RIDGE_LAMBDA, mlp_steps: int = 2000,
             mlp_batch: int = 1024, mlp_lr: float = MLP_LR, seed: int = 0, cos_min_norm: float = COS_MIN_NORM,
             models: Optional[Sequence[str]] = None, log=print) -> dict:
    """Fit every model on the training steps and score it on the held-out steps (and R^2 on the training steps).
    models: a subset of model_names() (default all). -> dict(normaliser, split, models, oblique_cost, mlp_curves)."""
    ho = np.asarray(ds['heldout'], bool)
    tr = ~ho
    if not tr.any() or not ho.any():
        raise ValueError(f'the split has {int(tr.sum())} training and {int(ho.sum())} held-out steps')
    Y = np.asarray(ds['y'], np.float64)
    std_raw = Y[tr].std(0)
    std = np.where(std_raw > 1e-8, std_raw, 1.0)
    Yn = Y / std
    closed, dist, moved = np.asarray(ds['closed'], bool), np.asarray(ds['dist']), np.asarray(ds['moved'], bool)
    want = model_names() if models is None else [m for m in model_names() if m in set(models)]
    res: Dict[str, dict] = OrderedDict()
    curves = {}

    def add(name, P_tr, P_ho):
        r = score(P_ho, Yn[ho], std, closed[ho], dist[ho], moved[ho], cos_min_norm=cos_min_norm)
        t = score(P_tr, Yn[tr], std, closed[tr], dist[tr], moved[tr], cos_min_norm=cos_min_norm)
        r.update(train_r2_overall=t['r2_overall'], train_r2_xy=t['r2_xy'])
        res[name] = r
    if 'zero' in want:
        add('zero', np.zeros_like(Yn[tr]), np.zeros_like(Yn[ho]))
    for kind in MODEL_KINDS:
        for f in FEATURE_SETS:
            name = f'{kind}_{f}'
            if name not in want:
                continue
            X = np.asarray(ds[f'phi_{f}'], np.float64)
            t0 = time.time()
            if kind == 'ridge':
                m = fit_ridge(X[tr], Yn[tr], ridge_lambda)
                add(name, predict_ridge(m, X[tr]), predict_ridge(m, X[ho]))
            elif kind == 'ridge_phase':
                m = fit_ridge_phase(X[tr], Yn[tr], closed[tr], ridge_lambda)
                add(name, predict_ridge_phase(m, X[tr], closed[tr]), predict_ridge_phase(m, X[ho], closed[ho]))
                res[name]['pooled_fallback'] = m['pooled_fallback']
            else:
                m = fit_mlp(X[tr], Yn[tr], steps=mlp_steps, batch=mlp_batch, lr=mlp_lr, seed=seed)
                add(name, predict_mlp(m, X[tr]), predict_mlp(m, X[ho]))
                curves[name] = m['curve']
            log(f'  {name:22s} held-out R2 all {_fmt(res[name]["r2_overall"])} xy {_fmt(res[name]["r2_xy"])} '
                f'({time.time() - t0:.1f} s)')
    oblique = {}
    for kind in MODEL_KINDS:
        if not all(f'{kind}_{f}' in res for f in FEATURE_SETS):
            continue
        r2 = {f: res[f'{kind}_{f}']['r2_xy'] for f in FEATURE_SETS}
        cs = {f: res[f'{kind}_{f}'].get('cos', {}).get('all', {}).get('all', {}).get('mean') for f in FEATURE_SETS}
        oblique[kind] = dict(r2_xy=r2, cos_all=cs,
                             r2_xy_world_minus_pix=_diff(r2['world'], r2['pix']),
                             r2_xy_world_xy_minus_pix=_diff(r2['world_xy'], r2['pix']),
                             cos_world_minus_pix=_diff(cs['world'], cs['pix']),
                             cos_world_xy_minus_pix=_diff(cs['world_xy'], cs['pix']))
    return dict(normaliser=dict(mean=Y[tr].mean(0).tolist(), std=std.tolist(), std_raw=std_raw.tolist(),
                                constant_dims=[int(d) for d in np.flatnonzero(std_raw <= 1e-8)]),
                split=dict(n_train=int(tr.sum()), n_heldout=int(ho.sum())), models=res, oblique_cost=oblique,
                mlp_curves=curves)


def _diff(a, b):
    return None if a is None or b is None else float(a - b)


def _fmt(x, nd: int = 3) -> str:
    return '  -  ' if x is None else f'{x:+.{nd}f}'


# ------------------------------------------------------------------------------------------------ report / figures
def data_summary(ds: Dict[str, np.ndarray]) -> dict:
    """Per split: steps, closed fraction, outside-crop fraction, |Delta_world| quantiles (cm), |Delta_pix| quantiles."""
    out = {}
    for name, m in (('train', ~ds['heldout']), ('heldout', ds['heldout'])):
        if not m.any():
            out[name] = dict(n=0)
            continue
        n = int(m.sum())
        dw = ds['dist'][m] * 100.0
        dp = np.linalg.norm(ds['d_pix'][m], axis=1)
        q = ('p10', 'p50', 'p90')
        ih = ds['in_hold'][m]
        out[name] = dict(n=n, n_demos=int(len(np.unique(ds['demo'][m]))), n_tasks=int(len(np.unique(ds['task'][m]))),
                         closed_frac=float(ds['closed'][m].mean()),
                         closed_moved_frac=float((ds['closed'] & ds['moved'])[m].mean()),
                         in_hold_open_frac=float((~ds['closed'][m] & ih).sum() / max(int(ih.sum()), 1)),
                         outside_crop_frac=float(ds['outside_crop'][m].mean()),
                         dist_cm_q=dict(zip(q, np.percentile(dw, [10, 50, 90]).round(2).tolist())),
                         dist_bin_frac=dict(zip(DIST_BINS, (np.bincount(dist_bin(ds['dist'][m]), minlength=3) / n)
                                                .round(4).tolist())),
                         d_pix_q=dict(zip(q, np.percentile(dp, [10, 50, 90]).round(4).tolist())))
    return out


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if not math.isfinite(float(x)) else float(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, Path):
        return str(x)
    return x


# Figure tokens: the dataviz reference palette (light surface); categorical slots 1-3 = the feature sets (validated
# all-pairs; aqua < 3:1 on the surface -> every line is direct-labelled), diverging blue <-> red with a gray midpoint.
SURFACE, INK, INK2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df'
SET_COLOR = dict(pix='#2a78d6', world='#eb6834', world_xy='#1baf7a')
SET_MARKER = dict(pix='o', world='s', world_xy='^')
SET_LABEL = dict(pix='pix (corr-coordinate pixels)', world='world (3-D, m)', world_xy='world_xy (table plane, m)')
KIND_TITLE = dict(ridge='ridge', ridge_phase='ridge per phase', mlp='MLP (32 GELU)')
PHASE_TITLE = dict(open='gripper open: Δ to the next grasp object', closed='gripper closed: Δ to the destination')


def plot_figures(result: dict, out_dir) -> List[str]:
    """OUT/servo_feasibility_r2.png and OUT/servo_feasibility_cos.png; [] (with a message) without matplotlib."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.colors import LinearSegmentedColormap
    except Exception as exc:                          # noqa: BLE001 - the json is the result; figures are optional
        print(f'matplotlib unavailable ({type(exc).__name__}: {exc}): no figures')
        return []
    rc = {'font.size': 8.5, 'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'xtick.color': INK2,
          'ytick.color': INK2, 'text.color': INK, 'axes.titlesize': 9, 'figure.facecolor': SURFACE,
          'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE}
    with plt.rc_context(rc):                          # the caller's rcParams are left alone
        return _draw_figures(plt, LinearSegmentedColormap, result, Path(out_dir))


def _draw_figures(plt, LinearSegmentedColormap, result: dict, out_dir: Path) -> List[str]:
    ev = result['evaluation']
    models = [m for m in model_names() if m in ev['models']]
    names = action_names(len(ev['normaliser']['std']))
    paths = []
    # (1) held-out R^2 per action dim per model: a heat grid (10 models x 9 columns is a table, not 10 bar series)
    cols = names + ['xy', 'all']
    V = np.full((len(models), len(cols)), np.nan)
    for i, m in enumerate(models):
        r = ev['models'][m]
        vals = list(r['r2']) + [r['r2_xy'], r['r2_overall']]
        V[i] = [np.nan if v is None else v for v in vals]
    cmap = LinearSegmentedColormap.from_list('r2', ['#c2302f', '#f0efec', '#1c5cab'])
    fig, ax = plt.subplots(figsize=(1.0 + 0.72 * len(cols), 0.9 + 0.36 * len(models)), dpi=150)
    ax.imshow(np.clip(np.nan_to_num(V, nan=0.0), -1, 1), cmap=cmap, vmin=-1, vmax=1, aspect='auto')
    for i in range(V.shape[0]):
        for j in range(V.shape[1]):
            v = V[i, j]
            rgb = cmap((np.clip(0.0 if np.isnan(v) else v, -1, 1) + 1) / 2)[:3]
            lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
            ax.text(j, i, '-' if np.isnan(v) else f'{v:.2f}', ha='center', va='center', fontsize=7.5,
                    color=INK if lum > 0.5 else SURFACE)
    ax.set_xticks(range(len(cols)))                   # (two calls: matplotlib < 3.5 has no labels argument)
    ax.set_xticklabels(cols)
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels(models)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.axvline(len(names) - 0.5, color=SURFACE, lw=3)                  # surface gaps: dims | summaries, model kinds
    kind_of = ['zero' if m == 'zero' else next(k for k in sorted(MODEL_KINDS, key=len, reverse=True)
                                               if m.startswith(k + '_')) for m in models]
    for i in range(1, len(models)):
        if kind_of[i] != kind_of[i - 1]:
            ax.axhline(i - 0.5, color=SURFACE, lw=3)
    sp = ev['split']
    ax.set_title(f'Held-out R² of the chunk-mean action (0 = the held-out mean; colour clipped to [-1, 1])\n'
                 f'{sp["n_train"]} training / {sp["n_heldout"]} held-out steps, H = {result["config"]["horizon"]}',
                 loc='left', color=INK)
    fig.tight_layout()
    p = out_dir / FIG_R2
    fig.savefig(p)
    plt.close(fig)
    paths.append(str(p))
    # (2) xy cosine vs |Delta_world| bin: rows = phase, columns = model kind, lines = feature set (3 categorical slots)
    kinds = [k for k in MODEL_KINDS if all(f'{k}_{f}' in ev['models'] for f in FEATURE_SETS)]
    if kinds:
        fig, axes = plt.subplots(2, len(kinds), figsize=(2.9 * len(kinds) + 0.8, 5.0), dpi=150, sharey=True,
                                 squeeze=False)
        lo = 0.0
        for k in kinds:
            for f in FEATURE_SETS:
                for ph in ('open', 'closed'):
                    for bn in DIST_BINS:
                        v = ev['models'][f'{k}_{f}']['cos'][ph][bn]['mean']
                        lo = min(lo, v if v is not None else 0.0)
        x = np.arange(len(DIST_BINS))
        y_lo, y_hi = min(-0.05, lo - 0.05), 1.02
        gap = 0.075 * (y_hi - y_lo)                      # one label line in data units (7.5 pt on a ~1.9 in panel)
        for r, ph in enumerate(('open', 'closed')):
            for c, k in enumerate(kinds):
                ax = axes[r, c]
                ax.set_ylim(y_lo, y_hi)
                ends = []
                for f in FEATURE_SETS:
                    cell = ev['models'][f'{k}_{f}']['cos'][ph]
                    y = np.array([np.nan if cell[bn]['mean'] is None else cell[bn]['mean'] for bn in DIST_BINS])
                    ax.plot(x, y, color=SET_COLOR[f], lw=1.6, marker=SET_MARKER[f], ms=5.5, mec=SURFACE, mew=1.2,
                            label=SET_LABEL[f], zorder=3)
                    if np.isfinite(y[-1]):
                        ends.append([float(y[-1]), f])
                if c == len(kinds) - 1:                  # direct labels at the line ends, stacked downwards inside
                    ends.sort(reverse=True)
                    for i, e in enumerate(ends):
                        e[0] = min(e[0], y_hi - gap / 2) if i == 0 else min(e[0], ends[i - 1][0] - gap)
                    for yy, f in ends:
                        ax.text(x[-1] + 0.15, yy, f, color=INK2, fontsize=7.5, va='center')
                n = [ev['models'][f'{k}_pix']['cos'][ph][bn]['n'] for bn in DIST_BINS]
                ax.set_xticks(x)
                ax.set_xticklabels([f'{bn}\nn={m}' for bn, m in zip(DIST_BINS, n)])
                ax.set_xlim(-0.3, len(DIST_BINS) - 0.3 + (0.6 if c == len(kinds) - 1 else 0.0))
                ax.grid(axis='y', color=GRID, lw=0.6)
                ax.axhline(0.0, color=INK2, lw=0.6, zorder=1)
                for s in ('top', 'right'):
                    ax.spines[s].set_visible(False)
                ax.tick_params(length=0)
                if r == 0:
                    ax.set_title(KIND_TITLE[k], color=INK)
                if c == 0:
                    ax.set_ylabel(PHASE_TITLE[ph].replace(': ', ':\n'), fontsize=7.5)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.suptitle(f'Held-out cos(predicted, true) of the xy chunk-mean action vs |Δ_world| (steps with '
                     f'|true xy| ≥ {result["config"]["cos_min_norm"]}; the zero predictor = 0)',
                     x=0.01, y=0.985, ha='left', fontsize=8.5, color=INK)
        fig.legend(handles, labels, loc='upper left', ncol=3, frameon=False, bbox_to_anchor=(0.005, 0.955))
        fig.tight_layout(rect=(0, 0, 1, 0.9))
        p = out_dir / FIG_COS
        fig.savefig(p)
        plt.close(fig)
        paths.append(str(p))
    return paths


def print_table(result: dict) -> None:
    ev = result['evaluation']
    print(f"\n{'model':22s} {'R2 all':>7s} {'R2 xy':>7s} {'MSE':>7s} {'cos open':>8s} {'cos closed':>10s} "
          f"{'trainR2':>7s}")
    for m, r in ev['models'].items():
        co = r.get('cos', {})
        print(f"{m:22s} {_fmt(r['r2_overall']):>7s} {_fmt(r['r2_xy']):>7s} {r['mse_overall']:7.3f} "
              f"{_fmt(co.get('open', {}).get('all', {}).get('mean')):>8s} "
              f"{_fmt(co.get('closed', {}).get('all', {}).get('mean')):>10s} {_fmt(r['train_r2_overall']):>7s}")
    for k, o in ev['oblique_cost'].items():
        print(f'oblique cost {k:12s} R2 xy world - pix {_fmt(o["r2_xy_world_minus_pix"])}, world_xy - pix '
              f'{_fmt(o["r2_xy_world_xy_minus_pix"])}; cos world - pix {_fmt(o["cos_world_minus_pix"])}, world_xy - '
              f'pix {_fmt(o["cos_world_xy_minus_pix"])}')


def run(args, log=print) -> dict:
    """The CLI's work (collect -> evaluate -> json + figures); returns the json dict."""
    out = Path(args.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    log(f'servo feasibility: labels {args.labels_root}, canonical {args.canonical_root}, H = {args.horizon}, '
        f'stride {args.stride}')
    ds, data = collect(args.labels_root, args.canonical_root, horizon=args.horizon, stride=args.stride,
                       split=args.split, split_seed=args.split_seed, max_demos=args.max_demos, roles=args.roles,
                       grip_thr=args.grip_thr, log=log)
    log(f'  {data["n_used"]} demos, {len(ds["t"])} steps ({int(ds["heldout"].sum())} held-out) in '
        f'{time.time() - t0:.0f} s; skipped demos {data["skipped_demos"]}, steps {data["skipped_steps"]}')
    ev = evaluate(ds, ridge_lambda=args.ridge_lambda, mlp_steps=args.mlp_steps, mlp_batch=args.mlp_batch,
                  mlp_lr=args.mlp_lr, seed=args.seed, cos_min_norm=args.cos_min_norm, log=log)
    A = int(ds['y'].shape[1])
    config = dict(labels_root=str(args.labels_root), canonical_root=None if args.canonical_root is None else
                  str(args.canonical_root), horizon=int(args.horizon), stride=int(args.stride), split=float(args.split),
                  split_seed=int(args.split_seed), max_demos=args.max_demos, roles=args.roles,
                  grip_thr=float(args.grip_thr), event=dict(rule=EVENT_RULE, delta=EVENT_DELTA, open_frac=0.5,
                                                            min_dwell=10),
                  next_rest=dict(window=20, eps=0.002, settle=labels_module().SETTLE_STEPS),
                  corr=dict(corr_input=CORR_INPUT, crop_ratio=SP.CROP_RATIO, corr_px=1, src=256),
                  ridge_lambda=float(args.ridge_lambda), mlp=dict(hidden=MLP_HIDDEN, steps=int(args.mlp_steps),
                                                                  batch=int(args.mlp_batch), lr=float(args.mlp_lr),
                                                                  seed=int(args.seed), act='gelu_tanh',
                                                                  last_layer_init='zero', optimiser='adam'),
                  cos_min_norm=float(args.cos_min_norm), dist_edges_m=list(DIST_EDGES),
                  static_hold_m=STATIC_HOLD_M, unit_eps=UNIT_EPS, action_names=action_names(A),
                  feature_names=FEATURE_NAMES)
    notes = [
        'kappa is not available offline: phi_pix column 3 is a column of ones (the policy feeds the matched kappa); '
        'valid is 1 on every kept row (rows without a key state / visible key / visible end effector are skipped).',
        'y is the chunk mean in raw action units divided per dim by the training std (no centring): the zero '
        'predictor\'s MSE is the mean of y^2; R^2 is relative to the held-out mean.',
        'The policy normalises actions with BPP\'s normaliser, not this std: per-dim R^2 and the cosines (in action '
        'units) do not depend on it; MSE and the pooled R^2 weight the dims by this std.',
        'The key state uses the TRUE gripper events and the simulator labels (an oracle of B\'s selection and of '
        'the correspondence m): these numbers bound what the servo head can do from phi; the policy adds the '
        'selection and matching errors.',
        'world = 3-D offset (includes the height the oblique camera folds into v); world_xy = the table-plane part '
        'with pix\'s layout: pix vs world_xy is the projection cost alone.']
    result = dict(schema='ksp13-servo-feasibility-1', created_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                  config=config, data=dict({k: v for k, v in data.items() if k != 'demo_uids'},  # (in the npz)
                                           summary=data_summary(ds)), evaluation=ev, notes=notes,
                  seconds=round(time.time() - t0, 1))
    if args.save_steps:
        keep = ('t', 'closed', 'hold', 'moved', 'in_hold', 'dist', 'outside_crop', 'd_pix', 'd_world', 'y', 'demo',
                'task', 'heldout') + tuple(f'phi_{f}' for f in FEATURE_SETS)
        np.savez_compressed(out / STEPS_NAME, demo_uids=np.asarray(data['demo_uids']),
                            task_uids=np.asarray(data['task_uids']),
                            **{k: ds[k].astype(np.float32) if ds[k].dtype == np.float64 else ds[k] for k in keep})
        result['steps_file'] = str(out / STEPS_NAME)
    result['figures'] = plot_figures(result, out)
    (out / JSON_NAME).write_text(json.dumps(_jsonable(result), indent=1) + '\n')
    print_table(result)
    log(f'wrote {out / JSON_NAME} ({result["seconds"]} s) + {len(result["figures"])} figures')
    return result


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--labels-root', type=Path, required=True, help='gen_k11_labels.py root (index.json + ep/*.npz)')
    ap.add_argument('--canonical-root', type=Path, default=None,
                    help='canonical HDF5 root (default: the index\'s recorded hdf5 paths as they are)')
    ap.add_argument('--out', type=Path, required=True, help='output directory (json + png)')
    ap.add_argument('--horizon', type=int, default=16, help='chunk length H of the target mean (BPP: 16)')
    ap.add_argument('--stride', type=int, default=2, help='every stride-th step of a demo')
    ap.add_argument('--split', type=float, default=0.2, help='held-out fraction of the TASKS (by task uid hash)')
    ap.add_argument('--split-seed', type=int, default=0)
    ap.add_argument('--max-demos', type=int, default=None, help='at most N demos, round-robin over the tasks')
    ap.add_argument('--roles', nargs='+', default=None, help='only index episodes with these roles (default all)')
    ap.add_argument('--grip-thr', type=float, default=GRIP_CLOSED_THR, help='grip_closed = width < thr (m)')
    ap.add_argument('--ridge-lambda', type=float, default=RIDGE_LAMBDA)
    ap.add_argument('--mlp-steps', type=int, default=2000)
    ap.add_argument('--mlp-batch', type=int, default=1024)
    ap.add_argument('--mlp-lr', type=float, default=MLP_LR)
    ap.add_argument('--seed', type=int, default=0, help='MLP init / batches')
    ap.add_argument('--cos-min-norm', type=float, default=COS_MIN_NORM,
                    help='steps whose true xy chunk mean is shorter (action units) get no cosine')
    ap.add_argument('--save-steps', action='store_true', help=f'also write OUT/{STEPS_NAME} (the step table)')
    # v14 geom (brief M10)
    ap.add_argument('--mode', choices=MODES, default='fit',
                    help='fit = the M8 feasibility study (default); geom = the v14 metric servo geometric check')
    ap.add_argument('mode_word', nargs='?', choices=MODES, default=None, metavar='{fit,geom}',
                    help='the same as --mode, as a leading word (design doc: servo_feasibility.py geom ...)')
    ap.add_argument('--camera', type=Path, default=None,
                    help='geom: the corr_camera npz (cam_agentview); default = each label file\'s own camera')
    ap.add_argument('--chunk-n', type=int, default=GEOM_CHUNK_N, help='geom: prompt chunk length (z_c at the chunk)')
    ap.add_argument('--z-at', choices=GEOM_Z_AT, default='chunk',
                    help='geom: z_c = the ee height at the event\'s chunk frame (= the encoder\'s servo_z_at: chunk) or '
                         'at the event step (= servo_z_at: event)')
    ap.add_argument('--max-dist', type=float, default=KF.SERVO14_MAX_DIST,
                    help='geom: a back-projection farther than this (m) from the end effector is invalid')
    ap.add_argument('--theta-step', type=float, default=0.5, help='geom: grid step (deg) of the theta* search')
    return ap


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.mode_word is not None:
        if args.mode_word != args.mode and args.mode != 'fit':
            print(f'--mode {args.mode} and the leading word {args.mode_word} disagree')
            return 2
        args.mode = args.mode_word
    if args.horizon < 1 or args.stride < 1 or args.mlp_steps < 1 or args.mlp_batch < 1:
        print('--horizon, --stride, --mlp-steps and --mlp-batch must be >= 1')
        return 2
    if args.mode == 'geom':
        if args.chunk_n < 1 or not args.theta_step > 0 or not args.max_dist > 0:
            print('--chunk-n must be >= 1, --theta-step and --max-dist > 0')
            return 2
        run_geom(args)
        return 0
    run(args)
    return 0


__all__ = ['EVENT_DELTA', 'EVENT_RULE', 'GRIP_CLOSED_THR', 'CORR_INPUT', 'FEATURE_SETS', 'FEATURE_NAMES', 'MODEL_KINDS',
           'DIST_BINS', 'labels_module', 'model_names', 'chunk_mean_targets', 'holds_from_events', 'active_holds',
           'unit_norm', 'features', 'key_states', 'demo_rows', 'geom_rows', 'geom_bin', 'geom_evaluate', 'run_geom',
           'print_geom', 'MODES', 'GEOM_EDGES', 'GEOM_BINS', 'GEOM_JSON_NAME', 'split_tasks', 'select_episodes', 'resolve_hdf5', 'open_hdf5',
           'read_demo_arrays', 'collect', 'fit_ridge', 'predict_ridge', 'fit_ridge_phase', 'predict_ridge_phase',
           'fit_mlp', 'predict_mlp', 'dist_bin', 'xy_cosine', 'score', 'evaluate', 'data_summary', 'plot_figures',
           'run', 'build_parser', 'main']

if __name__ == '__main__':
    sys.exit(main())
