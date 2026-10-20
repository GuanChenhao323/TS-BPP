#!/usr/bin/env python3
"""v11.1 correspondence labels (spec §2.9 `corr: learned_aux`; runbook Phase 1e, Fable 2026-10-19 10:05 PDT item 2):
pure numpy reader + helpers for the per-demo simulator sidecars the SSH executor generates, and a `check` CLI.

TRAINING LABELS / DIAGNOSTICS ONLY: the policy never reads them at inference (ksp11.eval asserts it); at training they
give the auxiliary correspondence loss its target patch (ksp11.data: block obj_idx / obj_pos_chunks / ee_pos_chunks,
batch ksp11_corr_px / ksp11_corr_vis; v11.1b ksp11_corr_px_dst / ksp11_corr_vis_dst = DemoLabels.px_dst_at, each
object's pixel at its next rest, the destination target of release / transit_end candidates).

File layout (one npz per demo; the file NAMING is the executor's, `results/K11_labels.md`). Fields (canonical name first,
accepted aliases in ALIASES):
    obj_names  (n_obj,)          str    every movable object, the TASK's fixed order (all demos of a task agree)
    obj_pos    (T, n_obj, 3)     float  world position (m) per stored observation frame t (replayed `states`, as
                                        tools/ksp7/gen_k8_world_sidecar.py: observation t <- states[t (+1 post-action)])
    obj_px     (T, n_obj, 2)     float  agentview projection in the UPRIGHT canonical 256 frame (the vertical flip the
                                        dataset applies to agentview_rgb is applied): u = column, v = row, origin top-left
    obj_vis    (T, n_obj)        bool   inside the image (optional: derived as finite px with 0 <= u, v < 256)
    ee_pos     (T, 3)            float  end-effector position (m)
    ee_px      (T, 2) / ee_vis (T,)     optional (v11.2): the end effector's agentview pixel (upright 256 frame) and its
                                        visibility (derived as finite px inside the image when the flag is missing)
    camera     (4, 4) [+ intrinsics]    the task's agentview camera matrix (gen_k11_labels: cam_agentview /
                                        cam_agentview_K; world -> homogeneous pixel of the upright frame)
    wrist_px / wrist_vis         optional projection into the per-step wrist camera (robot0_eye_in_hand)
    episode_uid                  optional; checked against the uid that was asked for
Missing values: NaN (positions / pixels); an invisible object has vis False and px NaN in px_at() (ee_px_at alike).

Resolution of a demo's file (LabelStore.path / load_demo, in this order; FileNotFoundError naming the uid otherwise):
    1. ROOT/<episode_uid with '::' -> '__'>.npz        ('/' of the uid = sub-directories; the runbook name)
    2. ROOT/<same with '/' -> '__' as well>.npz          (flat variant)
    3. ROOT/index.json: {"episodes": {uid: {"file": F}}} (gen_k8_world_sidecar style) or {uid: F} -> ROOT/F, ROOT/ep/F
       (a uid listed under "failures" is reported with the recorded reason)
    4. fallback glob ROOT/**/<basename of 1.> and ROOT/**/<basename of 2.> (exactly one match; several = an error)
    5. fallback glob ROOT/**/<sha1(uid)[:20]>.npz / <sha1(uid)>.npz (the k8 sidecar file naming)

CLI:
    python tools/ksp11/labels.py check --root ROOT [--manifest M.json ...] [--from-run RUN_DIR] [--roles train test]
        [--limit N] [--json OUT] [--strict]
        walks ROOT (every *.npz: fields / shapes / NaN counts / visibility / pixel range), then the coverage of every
        manifest (episodes of the roles with a valid file, T vs the manifest length, one obj_names order per task);
        exit 1 on an invalid file (and, with --strict, on a missing or mismatched episode)
    python tools/ksp11/labels.py where --root ROOT --uid UID      the file a uid resolves to
    python tools/ksp11/labels.py camera --root ROOT --out FILE.npz [--tol 1e-6] [--limit N] [--force]
        v11.2 readout_offset (spec §2.10 (a)): every *.npz under ROOT -> its agentview camera (cam_agentview); prints the
        max abs deviation from the mean and the distinct matrices (tolerance --tol, with their tasks from index.json);
        constant -> writes FILE.npz (cam_agentview (4, 4) float64 = the mean, image_size, n_episodes, max_abs_dev,
        source_root) = the encoder's corr_camera; not constant -> exit 1 and nothing written (--force writes the mean)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

IMAGE_SIZE = 256                # the canonical render the pixels refer to (runbook: "the canonical 256 render frame");
                                # "inside the image" = 0 <= u, v < 256 (half-open)                     # FABLE-REVIEW
DEFAULT_CACHE = 512             # demos kept in a LabelStore's LRU (~100 KB each)                      # FABLE-REVIEW
ALIASES = dict(
    obj_names=('obj_names', 'object_names', 'names'),
    obj_pos=('obj_pos', 'object_pos', 'obj_xyz'),
    obj_px=('obj_px', 'obj_px_agentview', 'agentview_px', 'px'),
    obj_vis=('obj_vis', 'obj_visible', 'obj_px_vis', 'agentview_vis', 'visible', 'vis'),
    ee_pos=('ee_pos', 'eef_pos', 'robot0_eef_pos'),
    ee_px=('ee_px', 'eef_px', 'ee_px_agentview'),                        # v11.2 (gen_k11_labels: ee_px / ee_vis)
    ee_vis=('ee_vis', 'eef_vis', 'ee_px_vis'),
    camera=('camera', 'camera_matrix', 'agentview_camera', 'world_to_pixel', 'cam', 'cam_agentview'),
    intrinsics=('intrinsics', 'camera_intrinsics', 'K', 'cam_agentview_K'),
    wrist_px=('wrist_px', 'obj_px_wrist', 'eye_in_hand_px'),
    wrist_vis=('wrist_vis', 'obj_vis_wrist', 'eye_in_hand_vis'),
    episode_uid=('episode_uid', 'uid'),
    image_size=('image_size', 'render_size', 'px_size'),
)
REQUIRED = ('obj_names', 'obj_pos', 'obj_px', 'ee_pos')


# ------------------------------------------------------------------------------------------------ helpers (pure)
def nearest_object(obj_pos_t, ee_pos_t) -> int:
    """Index of the object nearest to the end effector (Euclidean, metres) at one step; -1 when unknown (no object,
    NaN end effector, every object NaN). Ties -> the lower index. No distance threshold.            # FABLE-REVIEW"""
    P = np.asarray(obj_pos_t, np.float64).reshape(-1, 3)
    e = np.asarray(ee_pos_t, np.float64).reshape(-1)
    if P.shape[0] == 0 or e.shape != (3,) or not np.isfinite(e).all():
        return -1
    d = np.linalg.norm(P - e[None], axis=1)
    d[~np.isfinite(d)] = np.inf
    if not np.isfinite(d).any():
        return -1
    return int(np.argmin(d))


def moving_object(obj_pos_a, obj_pos_b, min_m: float = 0.01) -> int:
    """Index of the object that moved most between two steps (|b - a|, metres) if it moved at least min_m, else -1
    (the transit kinds' manipulated object, runbook D3' "the object that moves in the run")."""
    a = np.asarray(obj_pos_a, np.float64).reshape(-1, 3)
    b = np.asarray(obj_pos_b, np.float64).reshape(-1, 3)
    if a.shape != b.shape:
        raise ValueError(f'object positions {a.shape} vs {b.shape}')
    if a.shape[0] == 0:
        return -1
    d = np.linalg.norm(b - a, axis=1)
    d[~np.isfinite(d)] = -np.inf
    j = int(np.argmax(d))
    return j if d[j] >= float(min_m) else -1


def flat_name(uid: str) -> str:
    """'::' -> '__' (resolution rule 1; '/' stays a path separator)."""
    return str(uid).replace('::', '__')


def _is_file(p: Path) -> bool:
    """Path.is_file that treats an OS error (ENAMETOOLONG: the flat rule-1 / rule-2 name of a long Combination uid
    exceeds 255 bytes) as 'not here' so the index / sha rules still run (EXEC-FIX 2026-10-19)."""
    try:
        return p.is_file()
    except OSError:
        return False


def _safe_rel(rel: str) -> Optional[Path]:
    p = Path(str(rel).lstrip('/'))
    if any(part == '..' for part in p.parts):
        return None
    return p


# ------------------------------------------------------------------------------------------------ one demo
SETTLE_STEPS = 10      # next_rest_step: frames after the reset whose object motion is ignored (settling, K11_P0c_events 2b)


class DemoLabels:
    """The labels of one demo (see the module docstring). Arrays are float32 / bool; names a list of str."""

    def __init__(self, uid: Optional[str], path: Optional[str], names: Sequence[str], obj_pos, obj_px, obj_vis, ee_pos,
                 *, vis_source: str = 'file', camera=None, intrinsics=None, wrist_px=None, wrist_vis=None,
                 image_size: int = IMAGE_SIZE, ee_px=None, ee_vis=None):
        self.uid = None if uid is None else str(uid)
        self.path = None if path is None else str(path)
        self.names = [str(x) for x in names]
        self.obj_pos = np.asarray(obj_pos, np.float32)
        self.obj_px = np.asarray(obj_px, np.float32)
        self.obj_vis = np.asarray(obj_vis, bool)
        self.ee_pos = np.asarray(ee_pos, np.float32)
        self.vis_source = vis_source
        self.camera = None if camera is None else np.asarray(camera, np.float64)
        self.intrinsics = None if intrinsics is None else np.asarray(intrinsics, np.float64)
        self.wrist_px = None if wrist_px is None else np.asarray(wrist_px, np.float32)
        self.wrist_vis = None if wrist_vis is None else np.asarray(wrist_vis, bool)
        self.image_size = int(image_size)
        self.ee_px = None if ee_px is None else np.asarray(ee_px, np.float32)       # v11.2 (optional)
        self.ee_vis = None if ee_vis is None else np.asarray(ee_vis, bool)

    @property
    def T(self) -> int:
        return int(self.obj_pos.shape[0])

    @property
    def n_obj(self) -> int:
        return int(self.obj_pos.shape[1])

    def _steps(self, step) -> np.ndarray:
        """A step outside the file is an IndexError (labels and replay disagree on the demo length), never a silent
        NaN.                                                                                        # FABLE-REVIEW"""
        s = np.asarray(step, np.int64)
        if s.size and (int(s.min()) < 0 or int(s.max()) >= self.T):
            raise IndexError(f'ksp11 labels of {self.uid!r} have T = {self.T} frames; step(s) '
                             f'{np.unique(s[(s < 0) | (s >= self.T)]).tolist()[:5]} requested ({self.path})')
        return s

    def pos_at(self, step) -> np.ndarray:
        """(..., n_obj, 3) object positions at stored frame(s) `step` (NaN = unknown)."""
        return self.obj_pos[self._steps(step)]

    def ee_at(self, step) -> np.ndarray:
        """(..., 3) end-effector position at stored frame(s) `step`."""
        return self.ee_pos[self._steps(step)]

    def px_at(self, step) -> Tuple[np.ndarray, np.ndarray]:
        """(px (..., n_obj, 2) float32 upright-256 pixels (u col, v row) with NaN where not visible / missing,
        vis (..., n_obj) bool) at stored frame(s) `step`. vis = the file's flag AND finite px; an invisible object's
        projection is not passed on (NaN), even when the file has one outside the image.             # FABLE-REVIEW"""
        s = self._steps(step)
        vis = self.obj_vis[s] & np.isfinite(self.obj_px[s]).all(-1)
        px = np.where(vis[..., None], self.obj_px[s], np.float32(np.nan)).astype(np.float32)
        return px, vis

    def nearest_at(self, step) -> int:
        s = int(self._steps(int(step)))
        return nearest_object(self.obj_pos[s], self.ee_pos[s])

    def ee_px_at(self, step) -> Tuple[np.ndarray, np.ndarray]:
        """v11.2 readout_offset label rows: (px (..., 2) float32 upright-256 pixel (u col, v row) of the end effector at
        stored frame(s) `step`, NaN where not visible / missing; vis (...,) bool = the file's ee_vis (or, without it,
        inside the image) AND finite px). A file without ee_px -> NaN / False everywhere (training then has no
        end-effector pixel from the labels: the encoder logs ksp11_e_valid_frac).                  # FABLE-REVIEW"""
        s = self._steps(step)
        if self.ee_px is None:
            return (np.full(np.shape(s) + (2,), np.nan, np.float32), np.zeros(np.shape(s), bool))
        px = self.ee_px[s].astype(np.float64)
        with np.errstate(invalid='ignore'):
            vis = np.isfinite(px).all(-1)
            if self.ee_vis is not None:
                vis &= self.ee_vis[s]
            else:
                S = self.image_size
                vis &= (px[..., 0] >= 0) & (px[..., 0] < S) & (px[..., 1] >= 0) & (px[..., 1] < S)
        return np.where(vis[..., None], px, np.nan).astype(np.float32), vis

    def _rest_tables(self, window: int, eps: float) -> Tuple[np.ndarray, np.ndarray]:
        """(moving (T, n_obj) bool, rest_ok (T, n_obj) bool) for next_rest_step, cached per (window, eps): moving[t] =
        |obj_pos[t + 1] - obj_pos[t]| > eps (t <= T - 2; row T - 1 False: no later frame; NaN positions = not moving);
        rest_ok[t] = moving[t .. min(t + window, T - 1) - 1] all False (a rest that runs into the demo's end counts)."""
        win, e = int(window), float(eps)
        if win < 1 or not e > 0:
            raise ValueError(f'next_rest_step needs window >= 1 and eps > 0, got {window!r} / {eps!r}')
        cache = self.__dict__.setdefault('_rest_cache', {})
        key = (win, e)
        if key not in cache:
            P = self.obj_pos.astype(np.float64)
            T, n = P.shape[:2]
            moving = np.zeros((T, n), bool)
            if T > 1:
                with np.errstate(invalid='ignore'):
                    moving[:-1] = np.linalg.norm(P[1:] - P[:-1], axis=-1) > e
            cnt = np.concatenate([np.zeros((1, n), np.int64), np.cumsum(moving, 0)], 0)    # cnt[t] = moves in [0, t)
            t = np.arange(T)
            end = np.minimum(t + win, T - 1)
            rest_ok = (cnt[end] - cnt[t]) == 0
            cache[key] = (moving, rest_ok)
        return cache[key]

    def next_rest_step(self, step, *, window: int = 20, eps: float = 0.002, settle: int = SETTLE_STEPS) -> np.ndarray:
        """(n_obj,) int64 stored frame at which each object next comes to rest from `step` on (v11.1b destination
        target, Fable brief M2 part 3): t0 = the first t >= max(step, settle) with moving[t] (|obj_pos[t + 1] -
        obj_pos[t]| > eps m; the first `settle` frames of a demo are ignored as motion: objects settling after the reset,
        K11_P0c_events item 2b, 5.5 % of demos — nothing is grasped that early);
        none -> T - 1 (the object does not move again: its destination is where it is); else the first t1 > t0 with
        window steps of rest, moving[t1 .. t1 + window - 1] all False (clamped at the demo's end: a rest that runs into
        the end counts) -> t1; none -> T - 1. A hover shorter than `window` inside a motion is no rest. NaN positions
        count as not moving (an unknown object is no destination evidence; px_at then gives NaN / invisible anyway).
        Pure numpy, O(T) per object (tables cached per (window, eps)).                               # FABLE-REVIEW"""
        s = int(self._steps(int(step)))
        moving, rest_ok = self._rest_tables(window, eps)
        T = self.T
        out = np.full(self.n_obj, T - 1, np.int64)
        s0 = max(s, int(settle))
        for o in range(self.n_obj):
            mv = np.flatnonzero(moving[s0:, o])
            if not len(mv):
                continue
            t0 = s0 + int(mv[0])
            ok = np.flatnonzero(rest_ok[t0 + 1:, o])
            if len(ok):
                out[o] = t0 + 1 + int(ok[0])
        return out

    def px_dst_at(self, step, *, window: int = 20, eps: float = 0.002, settle: int = SETTLE_STEPS
                  ) -> Tuple[np.ndarray, np.ndarray]:
        """(px (n_obj, 2) float32, vis (n_obj,) bool) of every object at ITS next-rest frame from `step`
        (next_rest_step; px_at of that frame, so the visibility is the rest frame's): where a carried object will be put
        down, where a resting one stays."""
        r = self.next_rest_step(step, window=window, eps=eps, settle=settle)
        px, vis = self.px_at(r)                                           # (n_obj, n_obj, 2) / (n_obj, n_obj)
        o = np.arange(self.n_obj)
        return px[o, o].astype(np.float32), vis[o, o].astype(bool)

    def __repr__(self):
        return f'DemoLabels({self.uid!r}, T={self.T}, n_obj={self.n_obj}, path={self.path!r})'


def _get(z, field: str):
    for name in ALIASES[field]:
        if name in z.files:
            try:
                return name, z[name]
            except ValueError:                       # an object array (e.g. names saved as a python list)
                return name, None
    return None, None


def _names(z, path) -> Tuple[Optional[List[str]], Optional[str]]:
    name, v = _get(z, 'obj_names')
    if name is None:
        return None, None
    if v is None:                                    # object array: our own executor's file (pickle needed for it)
        with np.load(path, allow_pickle=True) as zz:                                            # FABLE-REVIEW
            v = zz[name]
    v = np.asarray(v).reshape(-1)
    return [x.decode() if isinstance(x, bytes) else str(x) for x in v.tolist()], name


def _str0(x) -> str:
    v = np.asarray(x).reshape(-1)[0]
    return v.decode() if isinstance(v, bytes) else str(v)


def parse_npz(path, uid: Optional[str] = None, index_names: Optional[Sequence[str]] = None
              ) -> Tuple[Optional[DemoLabels], List[str], List[str]]:
    """-> (DemoLabels or None, errors, warnings) of one label file; errors = the file cannot be used. uid None: the
    returned demo carries the file's own episode_uid (None when the file has none)."""
    errors, warnings = [], []
    path = Path(path)
    try:
        z = np.load(path, allow_pickle=False)
    except Exception as exc:                         # noqa: BLE001 - reported, not raised
        return None, [f'unreadable: {type(exc).__name__}: {exc}'], warnings
    with z:
        files = sorted(z.files)
        names, _ = _names(z, path)
        if names is None and index_names is not None:
            names = [str(x) for x in index_names]
            warnings.append('obj_names from index.json')
        got = {}
        for field in ('obj_pos', 'obj_px', 'obj_vis', 'ee_pos', 'camera', 'intrinsics', 'wrist_px', 'wrist_vis',
                      'episode_uid', 'image_size', 'ee_px', 'ee_vis'):
            got[field] = _get(z, field)[1]
    missing = [f for f in REQUIRED if (names is None if f == 'obj_names' else got.get(f) is None)]
    if missing:
        return None, [f'missing field(s) {missing} (the file has {files})'], warnings
    pos, px, ee = (np.asarray(got[k]) for k in ('obj_pos', 'obj_px', 'ee_pos'))
    n = len(names)
    if pos.ndim != 3 or pos.shape[1:] != (n, 3):
        errors.append(f'obj_pos shape {pos.shape}, expected (T, {n}, 3)')
    if px.ndim != 3 or px.shape[1:] != (n, 2):
        errors.append(f'obj_px shape {px.shape}, expected (T, {n}, 2)')
    if ee.ndim != 2 or ee.shape[1] != 3:
        errors.append(f'ee_pos shape {ee.shape}, expected (T, 3)')
    if not errors and not (len(pos) == len(px) == len(ee)):
        errors.append(f'T differs: obj_pos {len(pos)}, obj_px {len(px)}, ee_pos {len(ee)}')
    if not errors and len(pos) < 1:
        errors.append('T = 0')
    if len(set(names)) != len(names):
        errors.append(f'duplicate obj_names {names}')
    file_uid = None if got.get('episode_uid') is None else _str0(got['episode_uid'])
    if file_uid is not None and uid is not None and file_uid != str(uid):
        errors.append(f'episode_uid in the file is {file_uid!r}, not {uid!r}')
    size = IMAGE_SIZE
    if got.get('image_size') is not None:
        size = int(np.asarray(got['image_size']).reshape(-1)[0])
    if errors:
        return None, errors, warnings
    T = len(pos)
    if got.get('obj_vis') is not None:
        vis = np.asarray(got['obj_vis'])
        if vis.shape != (T, n):
            return None, [f'obj_vis shape {vis.shape}, expected ({T}, {n})'], warnings
        vis, src = vis.astype(bool), 'file'
    else:
        f = np.isfinite(px).all(-1)
        with np.errstate(invalid='ignore'):
            vis = f & (px[..., 0] >= 0) & (px[..., 0] < size) & (px[..., 1] >= 0) & (px[..., 1] < size)
        src = 'derived'                                                                         # FABLE-REVIEW
        warnings.append(f'no visibility flag: derived as finite px inside [0, {size})')
    wpx, wvis = got.get('wrist_px'), got.get('wrist_vis')
    if wpx is not None and np.asarray(wpx).shape != (T, n, 2):
        warnings.append(f'wrist_px shape {np.asarray(wpx).shape} ignored')
        wpx = wvis = None
    if wvis is not None and (wpx is None or np.asarray(wvis).shape != (T, n)):
        wvis = None
    cam = got.get('camera')
    if cam is not None and np.asarray(cam).shape not in ((4, 4), (3, 4)):
        warnings.append(f'camera shape {np.asarray(cam).shape} (expected (4, 4))')
    epx, evis = got.get('ee_px'), got.get('ee_vis')               # v11.2: optional, ignored (warned) when malformed
    if epx is not None and np.asarray(epx).shape != (T, 2):
        warnings.append(f'ee_px shape {np.asarray(epx).shape} ignored (expected ({T}, 2))')
        epx = evis = None
    if evis is not None and (epx is None or np.asarray(evis).shape != (T,)):
        evis = None
    demo = DemoLabels(uid if uid is not None else file_uid, str(path), names, pos, px, vis, ee, vis_source=src,
                      camera=cam, intrinsics=got.get('intrinsics'), wrist_px=wpx, wrist_vis=wvis, image_size=size,
                      ee_px=epx, ee_vis=evis)
    return demo, errors, warnings


def read_file(path, uid: Optional[str] = None, index_names: Optional[Sequence[str]] = None) -> DemoLabels:
    """DemoLabels of one file; ValueError (naming the file and the uid) when it is not a valid label file."""
    demo, errors, _ = parse_npz(path, uid, index_names)
    if demo is None:
        raise ValueError(f'ksp11 labels {path} (episode uid {uid!r}): ' + '; '.join(errors))
    return demo


# ------------------------------------------------------------------------------------------------ a label root
class LabelStore:
    """Label files under one root: path(uid) (resolution rules of the module docstring), load(uid) with a small LRU of
    parsed demos. Picklable (the caches are not part of the state)."""

    def __init__(self, root, cache: int = DEFAULT_CACHE):
        self.root = Path(root).expanduser()
        self.cache_size = int(cache)
        if not self.root.is_dir():
            raise FileNotFoundError(f'ksp11 labels root {str(self.root)!r} is not a directory')
        self._reset()

    def _reset(self):
        self._paths: Dict[str, Path] = {}
        self._demos: 'OrderedDict[str, DemoLabels]' = OrderedDict()
        self._index = None
        self._by_name = None

    def __getstate__(self):
        return dict(root=str(self.root), cache_size=self.cache_size)

    def __setstate__(self, state):
        self.root, self.cache_size = Path(state['root']), int(state['cache_size'])
        self._reset()

    # ---- index.json (gen_k8_world_sidecar layout) and the basename index of the fallback glob
    def index(self) -> dict:
        if self._index is None:
            p = self.root / 'index.json'
            self._index = json.loads(p.read_text()) if p.exists() else {}
        return self._index

    def _index_entry(self, uid: str):
        idx = self.index()
        if not idx:
            return None, None
        eps = idx.get('episodes') if isinstance(idx.get('episodes'), dict) else idx
        ent = eps.get(uid) if isinstance(eps, dict) else None
        if isinstance(ent, str):
            return ent, None
        if isinstance(ent, dict):
            return ent.get('file') or ent.get('path'), ent.get('obj_names', ent.get('object_names'))
        return None, None

    def _names_index(self) -> Dict[str, List[Path]]:
        if self._by_name is None:
            out: Dict[str, List[Path]] = {}
            for d, _, files in os.walk(self.root):
                for f in files:
                    if f.endswith('.npz'):
                        out.setdefault(f, []).append(Path(d) / f)
            self._by_name = out
        return self._by_name

    def tried(self, uid: str) -> List[str]:
        base = flat_name(uid)
        sha = hashlib.sha1(str(uid).encode()).hexdigest()
        return [f'{self.root}/{base}.npz', f"{self.root}/{base.replace('/', '__')}.npz",
                f'{self.root}/index.json episodes[uid].file', f"{self.root}/**/{Path(base).name}.npz",
                f'{self.root}/**/{sha[:20]}.npz | {sha}.npz']

    def path(self, uid: str) -> Path:
        """The label file of episode uid by the rules 1-5 of the module docstring (first hit wins; a fallback glob
        with several hits is an error, never a guess).                                              # FABLE-REVIEW"""
        uid = str(uid)
        hit = self._paths.get(uid)
        if hit is not None:
            return hit
        base = flat_name(uid)
        cands = []
        rel = _safe_rel(base + '.npz')
        if rel is not None:
            cands.append(self.root / rel)                                 # rule 1 ('/' = sub-directories)
        cands.append(self.root / (base.replace('/', '__') + '.npz'))      # rule 2 (flat)
        for c in cands:
            if _is_file(c):
                self._paths[uid] = c
                return c
        f, _ = self._index_entry(uid)
        if f:
            r = _safe_rel(f)
            for c in ([] if r is None else [self.root / r, self.root / 'ep' / r]):
                if c.is_file():
                    self._paths[uid] = c
                    return c
        failures = self.index().get('failures') if isinstance(self.index().get('failures'), dict) else {}
        if uid in failures:
            raise FileNotFoundError(f'ksp11 labels: episode uid {uid!r} FAILED in label generation '
                                    f'({failures[uid]}; {self.root / "index.json"})')
        by_name = self._names_index()
        sha = hashlib.sha1(uid.encode()).hexdigest()
        for name in (Path(base).name + '.npz', base.replace('/', '__') + '.npz', sha[:20] + '.npz', sha + '.npz'):
            hits = by_name.get(name, [])
            if len(hits) == 1:
                self._paths[uid] = hits[0]
                return hits[0]
            if len(hits) > 1:
                raise FileNotFoundError(f'ksp11 labels: episode uid {uid!r} is ambiguous under {self.root}: '
                                        f'{[str(h) for h in hits[:5]]}')
        raise FileNotFoundError(f'ksp11 labels: no label file for episode uid {uid!r} under {self.root} '
                                f'(tried {self.tried(uid)})')

    def has(self, uid: str) -> bool:
        try:
            self.path(uid)
            return True
        except FileNotFoundError:
            return False

    def missing(self, uids: Iterable[str]) -> List[str]:
        return [str(u) for u in uids if not self.has(str(u))]

    def load(self, uid: str) -> DemoLabels:
        uid = str(uid)
        demo = self._demos.get(uid)
        if demo is not None:
            self._demos.move_to_end(uid)
            return demo
        _, inames = self._index_entry(uid)
        demo = read_file(self.path(uid), uid, inames)
        self._demos[uid] = demo
        while len(self._demos) > max(1, self.cache_size):
            self._demos.popitem(last=False)
        return demo


class MultiRootLabelStore:
    """LabelStore over several roots (originals + relocation-aug labels, tools/ksp11/train_ksp11.py --aug-labels-root):
    every uid must resolve in exactly ONE root (in two: FileNotFoundError, never a guess). Same path / has / missing /
    load API; picklable. EXEC-FIX aug plumbing (Fable 2026-10-20 b)"""

    def __init__(self, roots, cache: int = DEFAULT_CACHE):
        self.stores = [LabelStore(r, cache) for r in roots]
        if len(self.stores) < 1:
            raise ValueError('MultiRootLabelStore needs at least one root')

    def _owner(self, uid: str) -> 'LabelStore':
        owners = [s for s in self.stores if s.has(uid)]
        if len(owners) > 1:
            raise FileNotFoundError(f'ksp11 labels: episode uid {uid!r} has a label file under several roots '
                                    f'{[str(s.root) for s in owners]}')
        if not owners:
            raise FileNotFoundError(f'ksp11 labels: no label file for episode uid {uid!r} under any of '
                                    f'{[str(s.root) for s in self.stores]}')
        return owners[0]

    def path(self, uid: str) -> Path:
        return self._owner(str(uid)).path(str(uid))

    def has(self, uid: str) -> bool:
        try:
            self._owner(str(uid))
            return True
        except FileNotFoundError:
            return False

    def missing(self, uids: Iterable[str]) -> List[str]:
        return [str(u) for u in uids if not self.has(str(u))]

    def load(self, uid: str) -> DemoLabels:
        return self._owner(str(uid)).load(str(uid))


def load_demo(root, uid: str) -> DemoLabels:
    """The labels of episode `uid` under `root` (FileNotFoundError naming the uid and the tried paths)."""
    return LabelStore(root, cache=1).load(uid)


# ------------------------------------------------------------------------------------------------ validation (check)
def demo_stats(demo: DemoLabels) -> dict:
    """NaN counts, visibility and pixel range of one demo (the check CLI's per-file record)."""
    S = demo.image_size
    px = demo.obj_px.astype(np.float64)
    fin = np.isfinite(px).all(-1)
    with np.errstate(invalid='ignore'):
        inside = fin & (px[..., 0] >= 0) & (px[..., 0] < S) & (px[..., 1] >= 0) & (px[..., 1] < S)
    vis = demo.obj_vis & fin
    return dict(T=demo.T, n_obj=demo.n_obj, names=list(demo.names), vis_source=demo.vis_source,
                nan_obj_pos=int(np.isnan(demo.obj_pos).any(-1).sum()), nan_obj_px=int((~fin).sum()),
                nan_ee_pos=int(np.isnan(demo.ee_pos).any(-1).sum()),
                vis_frac=round(float(vis.mean()), 4) if vis.size else None,
                vis_outside_image=int((vis & ~inside).sum()),
                wrist=demo.wrist_px is not None, camera=None if demo.camera is None else list(demo.camera.shape))


def _manifest_records(paths: Sequence[Path]) -> List[dict]:
    return [json.loads(Path(p).read_text()) for p in paths]


def _run_manifests(run_dir: Path) -> List[Path]:
    import yaml                                       # resolved_config.yaml (OmegaConf-saved, plain yaml)
    cfg = yaml.safe_load((Path(run_dir) / 'resolved_config.yaml').read_text())
    return [Path(p) for p in cfg['task']['dataset']['manifest_paths']]


def check(root, manifests: Sequence[Path] = (), roles: Sequence[str] = ('train', 'val', 'test'),
          limit: Optional[int] = None) -> dict:
    """The `check` report (see the module docstring)."""
    store = LabelStore(root, cache=1)
    files = sorted(p for p in store.root.rglob('*.npz'))
    if limit:
        files = files[:int(limit)]
    walk = dict(n_files=len(files), n_valid=0, n_invalid=0, invalid=[], warnings={}, nan_obj_pos=0, nan_obj_px=0,
                nan_ee_pos=0, vis_outside_image=0)
    parsed: Dict[str, Tuple[Optional[DemoLabels], List[str]]] = {}
    for p in files:
        demo, errors, warns = parse_npz(p)
        parsed[str(p)] = (demo, errors)
        if demo is None:
            walk['n_invalid'] += 1
            walk['invalid'].append(dict(file=str(p), errors=errors))
            continue
        walk['n_valid'] += 1
        s = demo_stats(demo)
        for k in ('nan_obj_pos', 'nan_obj_px', 'nan_ee_pos', 'vis_outside_image'):
            walk[k] += s[k]
        for w in warns:
            walk['warnings'][w] = walk['warnings'].get(w, 0) + 1
    out = dict(root=str(store.root), walk=walk, manifests=[])
    referenced = set()
    for rec in _manifest_records(manifests):
        eps = [e for e in rec.get('episodes', []) if e.get('role') in set(roles)]
        row = dict(task_uid=rec.get('task_uid'), n_episodes=len(eps), labelled=0, missing=[], invalid=[],
                   T_mismatch=[], names_orders=0, n_obj=None, vis_frac=None)
        orders, vfr = set(), []
        for e in eps:
            uid = e['episode_uid']
            try:
                p = store.path(uid)
            except FileNotFoundError as exc:
                row['missing'].append(uid if 'FAILED' not in str(exc) else f'{uid} (generation failed)')
                continue
            referenced.add(str(p))
            demo, errors = parsed[str(p)] if str(p) in parsed else parse_npz(p)[:2]
            if demo is not None and demo.uid is not None and demo.uid != uid:
                demo, errors = None, [f'episode_uid in the file is {demo.uid!r}']
            if demo is None:
                row['invalid'].append(dict(uid=uid, errors=errors))
                continue
            row['labelled'] += 1
            if e.get('length') is not None and int(e['length']) != demo.T:
                row['T_mismatch'].append(dict(uid=uid, T=demo.T, length=int(e['length'])))
            orders.add(tuple(demo.names))
            row['n_obj'] = demo.n_obj
            st = demo_stats(demo)
            if st['vis_frac'] is not None:
                vfr.append(st['vis_frac'])
        row['names_orders'] = len(orders)
        row['vis_frac'] = round(float(np.mean(vfr)), 4) if vfr else None
        out['manifests'].append(row)
    if manifests:
        out['unreferenced_files'] = len([p for p in files if str(p) not in referenced])
    tot = dict(episodes=sum(r['n_episodes'] for r in out['manifests']),
               labelled=sum(r['labelled'] for r in out['manifests']),
               missing=sum(len(r['missing']) for r in out['manifests']),
               invalid=sum(len(r['invalid']) for r in out['manifests']) + walk['n_invalid'],
               T_mismatch=sum(len(r['T_mismatch']) for r in out['manifests']),
               tasks_with_several_name_orders=sum(r['names_orders'] > 1 for r in out['manifests']))
    out['totals'] = tot
    return out


def _print_report(rep: dict) -> None:
    w = rep['walk']
    print(f"ksp11 labels under {rep['root']}: {w['n_files']} npz, {w['n_valid']} valid, {w['n_invalid']} invalid; "
          f"NaN rows obj_pos {w['nan_obj_pos']}, obj_px {w['nan_obj_px']}, ee_pos {w['nan_ee_pos']}; "
          f"visible-but-outside-image {w['vis_outside_image']}")
    for msg, n in sorted(w['warnings'].items()):
        print(f'  warning ({n} files): {msg}')
    for bad in w['invalid'][:10]:
        print(f"  INVALID {bad['file']}: {'; '.join(bad['errors'])}")
    if rep['manifests']:
        print(f"{'task':70s} {'eps':>4s} {'lab':>4s} {'miss':>4s} {'inv':>4s} {'Tmis':>4s} {'ord':>3s} {'nobj':>4s} "
              f"{'vis':>6s}")
        for r in rep['manifests']:
            name = str(r['task_uid'])[-70:]
            print(f"{name:70s} {r['n_episodes']:4d} {r['labelled']:4d} {len(r['missing']):4d} {len(r['invalid']):4d} "
                  f"{len(r['T_mismatch']):4d} {r['names_orders']:3d} {str(r['n_obj']):>4s} {str(r['vis_frac']):>6s}")
            for uid in r['missing'][:3]:
                print(f'    missing {uid}')
        t = rep['totals']
        print(f"TOTAL episodes {t['episodes']} labelled {t['labelled']} missing {t['missing']} invalid {t['invalid']} "
              f"T-mismatch {t['T_mismatch']} tasks with >1 obj_names order {t['tasks_with_several_name_orders']}"
              + (f"; unreferenced files {rep['unreferenced_files']}" if 'unreferenced_files' in rep else ''))


# ------------------------------------------------------------------------------------------------ the constant camera
CAMERA_FIELD = 'cam_agentview'      # = ksp11.spatial.CAMERA_FIELD (the encoder's corr_camera reader; imports torch there)
CAMERA_TOL = 1e-6                   # max abs deviation (matrix entries, pixel units) still called constant  # FABLE-REVIEW


def _index_tasks(root: Path) -> Tuple[Dict[str, str], Optional[int]]:
    """index.json of a gen_k11_labels root -> ({resolved file path: task_uid}, image_size or None); ({}, None) without."""
    p = root / 'index.json'
    if not p.is_file():
        return {}, None
    idx = json.loads(p.read_text())
    eps = idx.get('episodes') if isinstance(idx.get('episodes'), dict) else {}
    out = {}
    for ent in eps.values():
        if isinstance(ent, dict) and ent.get('file'):
            for q in (root / str(ent['file']), root / 'ep' / str(ent['file'])):
                out[str(q.resolve())] = str(ent.get('task_uid'))
    size = idx.get('image_size')
    return out, None if size is None else int(size)


def read_camera(path) -> Tuple[np.ndarray, int]:
    """A corr_camera file (write_camera) -> (cam_agentview (4, 4) float64, image_size): the same checks as the encoder's
    reader ksp11.spatial.load_camera (FileNotFoundError / ValueError) without importing torch (train_ksp11.py)."""
    p = Path(str(path)).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f'ksp11 corr_camera {str(path)!r}: no such file ({p.resolve()})')
    with np.load(p, allow_pickle=False) as z:
        if CAMERA_FIELD not in z.files:
            raise ValueError(f'ksp11 corr_camera {p}: no {CAMERA_FIELD!r} (fields {sorted(z.files)})')
        P = np.asarray(z[CAMERA_FIELD], np.float64)
        size = int(np.asarray(z['image_size']).reshape(-1)[0]) if 'image_size' in z.files else IMAGE_SIZE
    if P.shape != (4, 4) or not np.isfinite(P).all():
        raise ValueError(f'ksp11 corr_camera {p}: {CAMERA_FIELD} must be a finite (4, 4) matrix, got {P.shape}')
    if size <= 0:
        raise ValueError(f'ksp11 corr_camera {p}: image_size must be > 0, got {size}')
    return P, size


def write_camera(path, P, image_size: int = IMAGE_SIZE, *, n_episodes: int = 0, max_abs_dev: float = 0.0,
                 source_root: str = '') -> Path:
    """The encoder's corr_camera file at exactly `path`: cam_agentview (4, 4) float64, image_size, n_episodes,
    max_abs_dev, source_root (plain arrays: np.load(allow_pickle=False) reads them)."""
    P = np.asarray(P, np.float64)
    if P.shape != (4, 4) or not np.isfinite(P).all():
        raise ValueError(f'camera must be a finite (4, 4) matrix, got {P.shape}')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'wb') as f:                       # np.savez on a name would append '.npz'
        np.savez(f, **{CAMERA_FIELD: P}, image_size=np.asarray(int(image_size), np.int64),
                 n_episodes=np.asarray(int(n_episodes), np.int64), max_abs_dev=np.asarray(float(max_abs_dev)),
                 source_root=np.asarray(str(source_root)))
    return path


def camera_report(root, tol: float = CAMERA_TOL, limit: Optional[int] = None) -> dict:
    """The agentview camera of every label file under `root` (*.npz with cam_agentview; an earlier write_camera output
    - it carries source_root - is skipped): count, image sizes, the mean, max abs deviation from it (+ relative to
    max |mean|), the distinct matrices within `tol` (groups: count, example file, tasks from index.json), constant =
    one group and one image size; camera = the matrix to write (the first one when all are equal, else the mean)."""
    root = Path(root).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(f'ksp11 labels root {str(root)!r} is not a directory')
    files = sorted(root.rglob('*.npz'))
    if limit:
        files = files[:int(limit)]
    tasks, idx_size = _index_tasks(root)
    mats, sizes, without, invalid, groups, skipped = [], [], [], [], [], 0
    for p in files:
        try:
            with np.load(p, allow_pickle=False) as z:
                if 'source_root' in z.files and CAMERA_FIELD in z.files and 'obj_pos' not in z.files:
                    skipped += 1                      # a corr_camera file of an earlier run of this command
                    continue
                _, cam = _get(z, 'camera')
                _, size = _get(z, 'image_size')
        except Exception as exc:                      # noqa: BLE001 - reported, not raised
            invalid.append(dict(file=str(p), error=f'{type(exc).__name__}: {exc}'))
            continue
        if cam is None:
            without.append(str(p))
            continue
        cam = np.asarray(cam, np.float64)
        if cam.shape != (4, 4) or not np.isfinite(cam).all():
            invalid.append(dict(file=str(p), error=f'camera shape {cam.shape} / non-finite'))
            continue
        mats.append(cam)
        sizes.append(int(np.asarray(size).reshape(-1)[0]) if size is not None else (idx_size or IMAGE_SIZE))
        task = tasks.get(str(p.resolve()))
        for g in groups:
            if float(np.abs(cam - g['rep']).max()) <= float(tol):
                g['n'] += 1
                if task is not None and task not in g['tasks'] and len(g['tasks']) < 5:
                    g['tasks'].append(task)
                break
        else:
            groups.append(dict(rep=cam, n=1, example=str(p), tasks=[] if task is None else [task]))
    out = dict(root=str(root), n_files=len(files), n_camera=len(mats), n_without=len(without), without=without[:10],
               n_invalid=len(invalid), invalid=invalid[:10], n_skipped=skipped, tol=float(tol), image_sizes=[],
               groups=[], constant=False, camera=None, mean=None, max_abs_dev=None, rel_dev=None)
    if not mats:
        return out
    S = np.stack(mats)
    mean = S.mean(0)
    dev = float(np.abs(S - mean).max())
    out.update(image_sizes=sorted(set(sizes)), mean=mean, max_abs_dev=dev,
               rel_dev=dev / max(float(np.abs(mean).max()), 1e-12),
               groups=[dict(n=g['n'], example=g['example'], tasks=g['tasks'], matrix=g['rep'].tolist())
                       for g in groups],
               constant=bool(len(groups) == 1 and len(set(sizes)) == 1),
               camera=S[0].copy() if dev == 0.0 else mean)
    return out


def _print_camera(rep: dict) -> None:
    print(f"ksp11 labels camera under {rep['root']}: {rep['n_files']} npz, {rep['n_camera']} with {CAMERA_FIELD} "
          f"({rep['n_without']} without, {rep['n_invalid']} invalid, {rep['n_skipped']} earlier camera files skipped); "
          f"image_size {rep['image_sizes']}")
    if rep['n_camera']:
        print(f"  max |P - mean| = {rep['max_abs_dev']:.3g} (relative {rep['rel_dev']:.3g}); {len(rep['groups'])} "
              f"distinct matrices at tol {rep['tol']:g} -> {'CONSTANT' if rep['constant'] else 'NOT CONSTANT'}")
        for i, g in enumerate(rep['groups'][:10]):
            print(f"  group {i}: {g['n']} files, e.g. {g['example']} (tasks {g['tasks'][:3]})")
    for bad in rep['invalid'][:5]:
        print(f"  INVALID {bad['file']}: {bad['error']}")


def camera_main(args) -> int:
    """`camera` CLI: report, then write --out when the camera is constant (or --force); exit 1 otherwise."""
    rep = camera_report(args.root, args.tol, args.limit)
    _print_camera(rep)
    out = Path(args.out).expanduser().resolve()
    root = Path(args.root).expanduser().resolve()
    if root == out.parent or root in out.parents:     # `check` would count it as an invalid label file  # FABLE-REVIEW
        print(f'refusing to write {out} inside the label root {root} (labels.py check walks every *.npz there)')
        return 1
    if not rep['n_camera']:
        print(f'no {CAMERA_FIELD} under {root}: nothing written')
        return 1
    if len(rep['image_sizes']) != 1:
        print(f"mixed image sizes {rep['image_sizes']}: nothing written")
        return 1
    if not rep['constant'] and not args.force:
        print('the camera is NOT constant across the label files: nothing written (--force writes the mean)')
        return 1
    write_camera(out, rep['camera'], rep['image_sizes'][0], n_episodes=rep['n_camera'],
                 max_abs_dev=rep['max_abs_dev'], source_root=str(root))
    print(f"wrote {out} ({CAMERA_FIELD} = {'the common matrix' if rep['max_abs_dev'] == 0 else 'the mean'} of "
          f"{rep['n_camera']} files, image_size {rep['image_sizes'][0]}) -> encoder corr_camera / train_ksp11.py "
          f'--corr-camera {out}')
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    c = sub.add_parser('check', help='validate a label root and report coverage per manifest')
    c.add_argument('--root', type=Path, required=True)
    c.add_argument('--manifest', type=Path, nargs='*', default=[])
    c.add_argument('--from-run', type=Path, help="run dir: its resolved_config.yaml task.dataset.manifest_paths")
    c.add_argument('--roles', nargs='+', default=['train', 'val', 'test'])
    c.add_argument('--limit', type=int, default=None, help='walk only the first N files (smoke)')
    c.add_argument('--json', type=Path, default=None, help='write the full report here')
    c.add_argument('--strict', action='store_true', help='exit 1 on missing / T-mismatched / reordered episodes too')
    w = sub.add_parser('where', help='the file an episode uid resolves to')
    w.add_argument('--root', type=Path, required=True)
    w.add_argument('--uid', required=True)
    cm = sub.add_parser('camera', help='v11.2: the constant agentview camera of a label root -> the corr_camera npz')
    cm.add_argument('--root', type=Path, required=True)
    cm.add_argument('--out', type=Path, required=True, help='the corr_camera file (outside the label root)')
    cm.add_argument('--tol', type=float, default=CAMERA_TOL, help='max abs deviation still called constant')
    cm.add_argument('--limit', type=int, default=None, help='only the first N files (smoke)')
    cm.add_argument('--force', action='store_true', help='write the mean even if the camera is not constant')
    args = ap.parse_args(argv)
    if args.cmd == 'where':
        print(LabelStore(args.root, cache=1).path(args.uid))
        return 0
    if args.cmd == 'camera':
        return camera_main(args)
    manifests = list(args.manifest or [])
    if args.from_run:
        manifests += _run_manifests(args.from_run)
    rep = check(args.root, manifests, args.roles, args.limit)
    _print_report(rep)
    if args.json:
        args.json.write_text(json.dumps(rep, indent=1, default=str) + '\n')
    t = rep['totals']
    bad = t['invalid'] > 0 or (args.strict and (t['missing'] or t['T_mismatch'] or t['tasks_with_several_name_orders']))
    return 1 if bad else 0


__all__ = ['IMAGE_SIZE', 'DEFAULT_CACHE', 'ALIASES', 'REQUIRED', 'nearest_object', 'moving_object', 'flat_name',
           'DemoLabels', 'parse_npz', 'read_file', 'LabelStore', 'MultiRootLabelStore', 'load_demo', 'demo_stats',
           'check', 'CAMERA_FIELD',
           'CAMERA_TOL', 'read_camera', 'write_camera', 'camera_report', 'camera_main', 'main']

if __name__ == '__main__':
    sys.exit(main())
