"""KSP v9 evaluation integration for tools/ksp/eval_run.py (--policy-kind ksp9).

Pure helpers (numpy; unit tested on CPU):
    robot_geom_ids / mask_from_segmentation   robot-arm mask from a MuJoCo geom segmentation (links + gripper + fingers)
    orient_mask                               flip convention of rendered masks (resolved once by the Phase-0 check)
    relocation_plan                           object-relocation condition: every movable task object is shifted 5 cm
                                              horizontally in a seeded random collision-free direction (outside its
                                              BDDL init region, which spans ~+-1-2 cm)               # FABLE-REVIEW
    summarize_trace                           per-call v9 trace (k*, rho_t, s_k, pi, beta) -> npz-ready arrays
    hidden_geoms / orient_image               v9.2 robot-invisible rendering: hide the robot geoms of a MuJoCo model
                                              (group -> 5, rgba alpha 0, no material; restored on exit), shared by
                                              tools/data256 --robot-invisible and the eval env workers
Server pieces (import LIBERO / BPP lazily):
    KSP9 env (InstrumentedControlEnv + relocation at reset), build_runner (same native LiberoImageRunner, env patched),
    worker functions rendering the current robot mask, KSP9RolloutEngine (sets encoder.current_mask before every
    policy call, logs the v9 trace per call; attention per call through the existing --log-attention path).
"""

from __future__ import annotations

import contextlib
import functools
from typing import Dict, List, Optional, Sequence

import numpy as np

ROBOT_BODY_PREFIXES = ('robot0_', 'gripper0_')     # robosuite naming: arm links, hand, gripper fingers
HIDE_BODY_PREFIXES = ('robot0_', 'gripper0_', 'mount0_')   # v9.2 robot-invisible: also the (static) mount  # FABLE-REVIEW
HIDDEN_GROUP = 5                                   # MjvOption.geomgroup[5] is off by default
MJ_OBJ_GEOM = 5
DEFAULT_RELOCATION = dict(distance_m=0.05, n_directions=16, lift_m=0.002, table_margin_m=0.10)


# ------------------------------------------------------------------------------------------------ masks (pure)
def robot_geom_ids(geom_body_names: Sequence[str], prefixes=ROBOT_BODY_PREFIXES) -> np.ndarray:
    """Geom ids whose parent BODY name starts with a robot prefix (visual geoms are often unnamed)."""
    return np.asarray([g for g, b in enumerate(geom_body_names) if b and str(b).startswith(tuple(prefixes))], np.int64)


def mask_from_segmentation(seg: np.ndarray, robot_ids: np.ndarray) -> np.ndarray:
    """seg (H, W, 2) [objtype, objid] or (H, W) geom ids -> (H, W) uint8 robot mask."""
    s = np.asarray(seg)
    if s.ndim == 3 and s.shape[-1] == 2:
        ids = np.where(s[..., 0] == MJ_OBJ_GEOM, s[..., 1], -1)
    elif s.ndim == 3 and s.shape[-1] == 1:
        ids = s[..., 0]
    else:
        ids = s
    return np.isin(ids, robot_ids).astype(np.uint8)


def orient_mask(mask: np.ndarray, flip: str) -> np.ndarray:
    if flip == 'none':
        return mask
    if flip == 'vertical':
        return mask[..., ::-1, :]
    if flip == 'both':
        return mask[..., ::-1, ::-1]
    raise ValueError(f'unknown mask flip {flip}')


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a) > 0, np.asarray(b) > 0
    u = (a | b).sum()
    return 1.0 if u == 0 else float((a & b).sum() / u)


def best_flip(rendered: np.ndarray, reference: np.ndarray) -> Dict:
    """Flip convention of rendered masks that matches the dataset mask (Phase-0 check)."""
    scores = {f: mask_iou(orient_mask(rendered, f), reference) for f in ('none', 'vertical', 'both')}
    best = max(scores, key=scores.get)
    return dict(flip=best, iou=scores[best], scores=scores)


@contextlib.contextmanager
def hidden_geoms(model, ids):
    """Temporarily make the geoms `ids` of a MuJoCo model invisible to every renderer (rgb AND segmentation):
    geom_group -> HIDDEN_GROUP (off in the default visual options), rgba alpha 0 and no material (MuJoCo skips
    fully transparent geoms). Physics is untouched (contype / conaffinity / mass unchanged). Restored on exit."""
    ids = np.asarray(ids, np.int64)
    rgba, group, matid = (np.array(model.geom_rgba[ids]), np.array(model.geom_group[ids]),
                          np.array(model.geom_matid[ids]))
    try:
        model.geom_rgba[ids, 3] = 0.0
        model.geom_group[ids] = HIDDEN_GROUP
        model.geom_matid[ids] = -1
        yield
    finally:
        model.geom_rgba[ids] = rgba
        model.geom_group[ids] = group
        model.geom_matid[ids] = matid


def orient_image(img: np.ndarray, flip: str) -> np.ndarray:
    """(H, W, 3) raw render -> (3, H, W) uint8 in the orientation of the policy's observation images (the same flip as
    the robot masks, orient_mask)."""
    return np.ascontiguousarray(orient_mask(np.asarray(img).transpose(2, 0, 1), flip))


# ------------------------------------------------------------------------------------------------ relocation (pure)
def relocation_plan(rng: np.random.Generator, names: Sequence[str], obj_pos: np.ndarray, movable: Sequence[str],
                    cfg: Optional[dict] = None) -> List[dict]:
    """Ordered candidate displacements per object: [{name, index, candidates (n_dir, 3)}]. The simulator side tries
    them in order and keeps the first collision-free one inside the table bounds."""
    from ksp.eval.perturbations import displacement_candidates
    c = dict(DEFAULT_RELOCATION)
    c.update(cfg or {})
    out = []
    for name in movable:
        if name not in names:
            continue
        i = list(names).index(name)
        d = displacement_candidates(rng, float(c['distance_m']), int(c['n_directions']))
        cand = np.asarray(obj_pos[i], np.float64)[None] + np.concatenate([d, np.full((len(d), 1), float(c['lift_m']))], 1)
        out.append(dict(name=name, index=i, candidates=cand))
    return out


def apply_relocation(plan: List[dict], snap: dict, ops, cfg: Optional[dict] = None) -> dict:
    """Teleport each object to its first collision-free candidate inside the (initial-layout) table bounds."""
    from ksp.eval.perturbations import in_bounds, table_bounds
    c = dict(DEFAULT_RELOCATION)
    c.update(cfg or {})
    obj_pos = np.asarray(snap['obj_pos'], np.float64)
    obj_quat = np.asarray(snap['obj_quat'], np.float64)
    bounds = table_bounds(obj_pos[:, :2], float(c['table_margin_m']))
    rec = dict(kind='relocation', distance_m=float(c['distance_m']), objects=[])
    for item in plan:
        i, name = item['index'], item['name']
        pos0, q0 = obj_pos[i].copy(), obj_quat[i].copy()
        done = None
        try:
            for j, new in enumerate(item['candidates']):
                if not in_bounds(new[:2], bounds):
                    continue
                ops.teleport(name, new, q0)
                if not ops.collisions(name):
                    done = dict(name=name, from_pos=pos0.tolist(), to_pos=np.asarray(new).tolist(), tried=j + 1)
                    break
            if done is None:
                ops.teleport(name, pos0, q0)
                done = dict(name=name, applied=False, reason='no_collision_free_direction')
            else:
                done['applied'] = True
        except Exception as exc:                 # e.g. an object without a free joint: skip it, keep the others
            done = dict(name=name, applied=False, reason=f'{type(exc).__name__}: {exc}')
        rec['objects'].append(done)
    rec['applied'] = any(o.get('applied') for o in rec['objects'])
    return rec


# ------------------------------------------------------------------------------------------------ traces (pure)
def summarize_trace(t: Sequence[int], rows: Sequence[dict], b: int) -> Dict[str, np.ndarray]:
    """rows[c] = encoder.trace of call c (batched over envs); -> arrays of env b: t, k_star, rho_t, p_t, beta, s (C, K),
    s_raw (C, K), pi (C, K)."""
    out = dict(t=np.asarray(t, np.int32), k_star=np.asarray([int(np.asarray(r['k_star']).reshape(-1)[b]) for r in rows],
                                                          np.int16),
               rho_t=np.asarray([float(np.asarray(r['rho_t']).reshape(-1)[b]) for r in rows], np.float32),
               beta=np.asarray([float(r['beta']) for r in rows], np.float32))
    if rows and 'p_t' in rows[0]:                       # v9.2 §15.9: continuous task coordinate p_t = k* + rho_t
        out['p_t'] = np.asarray([float(np.asarray(r['p_t']).reshape(-1)[b]) for r in rows], np.float32)
    if rows and rows[0].get('static') is not None:      # §15.11 online phase per call
        out['static'] = np.asarray([bool(np.asarray(r['static']).reshape(-1)[b]) for r in rows], bool)
    for key in ('s', 's_raw', 'pi'):
        if rows and key in rows[0]:
            out[key] = np.stack([np.asarray(r[key])[b] for r in rows]).astype(np.float32)
    return out


def trace_summary(arr: Dict[str, np.ndarray]) -> dict:
    """JSON summary of one trial's trace: k* path, number of k* decreases (re-localisations), final rho_t, beta."""
    ks = np.asarray(arr.get('k_star', []), np.int64)
    return dict(calls=int(len(ks)), k_star=ks.tolist(), k_star_back_steps=int((np.diff(ks) < 0).sum()) if len(ks) > 1 else 0,
                rho_t_last=float(arr['rho_t'][-1]) if len(ks) else None,
                p_t=[round(float(x), 3) for x in arr['p_t']] if 'p_t' in arr else None,
                p_t_back_steps=int((np.diff(arr['p_t']) < -0.25).sum()) if 'p_t' in arr and len(ks) > 1 else None,
                beta=float(arr['beta'][-1]) if len(ks) else None)


# ------------------------------------------------------------------------------------------------ server side
def _robot_mask_now(inner, camera: str, size: int, flip: str) -> np.ndarray:
    prob = getattr(inner, 'env', inner)
    sim = prob.sim
    model = sim.model
    ids = getattr(inner, '_ksp9_robot_ids', None)
    if ids is None:
        names = [model.body_id2name(int(model.geom_bodyid[g])) for g in range(int(model.ngeom))]
        ids = robot_geom_ids(names)
        inner._ksp9_robot_ids = ids
    seg = sim.render(width=int(size), height=int(size), camera_name=camera, segmentation=True)
    return orient_mask(mask_from_segmentation(seg, ids), flip)


def _env_robot_mask(env, camera='agentview', size=256, flip='vertical'):
    """run_dill_function target: robot mask (size, size) uint8 of the CURRENT state of this env worker."""
    return _robot_mask_now(env.env.env, camera, size, flip)


def _robot_world_now(inner, camera: str, size: int, flip: str) -> np.ndarray:
    prob = getattr(inner, 'env', inner)
    sim = prob.sim
    model = sim.model
    ids = getattr(inner, '_ksp9_hide_ids', None)
    if ids is None:
        names = [model.body_id2name(int(model.geom_bodyid[g])) for g in range(int(model.ngeom))]
        ids = robot_geom_ids(names, HIDE_BODY_PREFIXES)
        inner._ksp9_hide_ids = ids
    with hidden_geoms(model, ids):
        img = sim.render(width=int(size), height=int(size), camera_name=camera)
    return orient_image(np.asarray(img, np.uint8), flip)


def _env_robot_world(env, camera='agentview', size=256, flip='vertical'):
    """run_dill_function target (v9.2): robot-invisible world image (3, size, size) uint8 of the CURRENT state of this
    env worker, rendered like tools/data256 --robot-invisible and flipped like the robot masks."""
    return _robot_world_now(env.env.env, camera, size, flip)


def _env_mask_and_world(env, camera='agentview', size=256, flip='vertical'):
    inner = env.env.env
    return _robot_mask_now(inner, camera, size, flip), _robot_world_now(inner, camera, size, flip)


_KSP9_ENV_CLASS = None


def ksp9_env_class():
    global _KSP9_ENV_CLASS
    if _KSP9_ENV_CLASS is not None:
        return _KSP9_ENV_CLASS
    from ksp.eval.libero_rollout import instrumented_env_class

    base = instrumented_env_class()

    class KSP9ControlEnv(base):
        """InstrumentedControlEnv + the object-relocation condition (applied at reset, before the open-gripper
        settling steps, so objects settle physically before the first policy call)."""

        def reset(self):
            obs = super().reset()
            reloc = (self._trial or {}).get('relocation') if self._trial is not None else None
            self._ksp9_relocation = None
            if reloc and self._spec is not None and self._rows:
                from ksp.eval import libero_state as ls
                rng = np.random.default_rng(np.random.SeedSequence([int(reloc.get('seed', 0)) & ((1 << 63) - 1), 5]))
                movable = [o for o in ls.stage_objects(self._spec.stages) if o in self._spec.objects]
                plan = relocation_plan(rng, self._spec.objects, self._rows[-1]['obj_pos'], movable, reloc)
                try:
                    self._ksp9_relocation = apply_relocation(plan, self._rows[-1], self._ops, reloc)
                except Exception as exc:          # never crash a rollout because of the condition
                    self._ksp9_relocation = dict(kind='relocation', applied=False, error=f'{type(exc).__name__}: {exc}')
                self._record(obs, np.zeros(7), 0.0, False)
            return obs

        def get_trial_log(self):
            log = super().get_trial_log()
            if log is not None:
                log['relocation'] = getattr(self, '_ksp9_relocation', None)
            return log

    _KSP9_ENV_CLASS = KSP9ControlEnv
    return KSP9ControlEnv


def ksp9_create_env(bddl_file_name, camera_heights, camera_widths, control_delta, enable_render=True, render_size=None,
                    render_gpu_device_id=-1):
    cls = ksp9_env_class()
    env = cls(bddl_file_name=bddl_file_name, camera_heights=camera_heights, camera_widths=camera_widths,
              has_offscreen_renderer=enable_render, has_renderer=False, use_camera_obs=enable_render,
              control_delta=control_delta, render_size=render_size, render_gpu_device_id=render_gpu_device_id)
    env.metadata = None
    return env


@contextlib.contextmanager
def patched_create_env():
    from behavior_prompting.train_network.env_runner import libero_image_runner as lir
    original = lir.create_env
    lir.create_env = ksp9_create_env
    try:
        yield
    finally:
        lir.create_env = original


def build_runner(**kwargs):
    """ksp.eval.libero_rollout.build_runner with the KSP9 env (P1-P4 hooks unchanged + relocation)."""
    from ksp.eval import libero_rollout as lr
    with patched_create_env():
        with contextlib.ExitStack() as stack:
            original = lr.patched_create_env
            lr.patched_create_env = contextlib.nullcontext
            stack.callback(setattr, lr, 'patched_create_env', original)
            return lr.build_runner(**kwargs)


def make_engine(runner, policy, *, log_attention: bool, attention_layer: int = -1, mask_size: int = 256,
                mask_flip: str = 'vertical', camera: str = 'agentview', world_image: Optional[str] = None):
    """KSP9 rollout engine: before every policy call the encoder receives the current robot mask of every env
    (rendered in the env workers) and, with world_image='invisible' (v9.2; default: the encoder's ksp9 config), the
    current robot-invisible world image (normalised like the observation images); the v9 trace of every call is
    recorded."""
    import dill
    import torch
    from ksp.eval import libero_rollout as lr

    class _Recorder:
        """Proxy of the policy: forwards everything; predict_action first fetches the current masks and records the
        encoder trace afterwards."""

        def __init__(self, policy, engine):
            self.__dict__['_p'] = policy
            self.__dict__['_engine'] = engine
            self.__dict__['calls'] = []
            self.__dict__['step'] = 0

        def __getattr__(self, name):
            return getattr(self._p, name)

        def __setattr__(self, name, value):
            setattr(self._p, name, value)

        def predict_action(self, obs, **kw):
            env = self._engine.runner.env
            n = len(self._engine.runner.env_fns)
            enc = self._p.obs_encoder
            wmode = world_image or (getattr(enc, 'ksp9_cfg', None) or {}).get('world_image', 'masked')
            if wmode == 'invisible':
                fn = dill.dumps(functools.partial(_env_mask_and_world, camera=camera, size=mask_size, flip=mask_flip))
                pairs = env.call_each('run_dill_function', args_list=[(fn,)] * n)
                masks = [m for m, _ in pairs]
                world = torch.as_tensor(np.stack([w for _, w in pairs]), device=self._p.device)
                enc.current_world_img = self._p.normalize_world(world, prompt_side=False)
            else:
                fn = dill.dumps(functools.partial(_env_robot_mask, camera=camera, size=mask_size, flip=mask_flip))
                masks = env.call_each('run_dill_function', args_list=[(fn,)] * n)
                enc.current_world_img = None
            enc.current_mask = torch.as_tensor(np.stack(masks), device=self._p.device)
            import os
            dump = os.environ.get('KSP9_DUMP_MASK')
            if dump and not self.__dict__.get('dumped'):
                self.__dict__['dumped'] = True                 # orientation check: current image + its mask
                img = obs[enc.world_key][0, -1].detach().float().cpu().numpy()
                extra = {}
                if enc.current_world_img is not None:
                    extra['world'] = enc.current_world_img[0].detach().float().cpu().numpy()
                np.savez_compressed(os.path.join(dump, f'ksp9_mask_check_{os.getpid()}.npz'), image=img,
                                    mask=np.asarray(masks[0]), **extra)
            out = self._p.predict_action(obs, **kw)
            if 'compiled' not in self.__dict__ and getattr(enc, 'compiled_info', None):
                self.__dict__['compiled'] = dict(enc.compiled_info)       # K, k, rho, boundaries of the prompt
            tr = getattr(enc, 'trace', None)
            if tr is not None:
                self.__dict__['calls'].append(dict(tr))
                enc.trace = None
            return out

    class KSP9RolloutEngine(lr.RolloutEngine):
        def __init__(self, runner, policy, **kw):
            super().__init__(runner, policy, **kw)
            self.recorder = _Recorder(policy, self)
            self.policy = self.recorder
            # §15.11 online phase: the encoder compares w_t with the call >= one chunk (20 control steps) back
            enc = policy.obs_encoder
            steps = int((getattr(enc, 'ksp9_cfg', None) or {}).get('localizer_phase_stride_steps', 20))
            H = max(1, int(getattr(runner, 'exec_action_horizon', 1) or 1))
            enc.world_history_stride = max(1, -(-steps // H))

        def run_batch(self, init_indices, prompt_batch, trial_cfgs, **kw):
            self.recorder.__dict__['calls'] = []
            self.recorder.__dict__.pop('compiled', None)
            calls = self.recorder.__dict__
            results = super().run_batch(init_indices, prompt_batch, trial_cfgs, **kw)
            rows = calls['calls']
            H = self.runner.exec_action_horizon
            t = [i * H for i in range(len(rows))]
            for b, res in enumerate(results):
                if rows:
                    res['ksp9'] = summarize_trace(t, rows, b)
                if calls.get('compiled') is not None:
                    res['ksp_compiled'] = calls['compiled']
                log = res.get('log') or {}
                if log.get('relocation') is not None:
                    res['relocation'] = log['relocation']
            return results

    return KSP9RolloutEngine(runner, policy, log_attention=log_attention, attention_layer=attention_layer)


__all__ = ['robot_geom_ids', 'mask_from_segmentation', 'orient_mask', 'mask_iou', 'best_flip', 'relocation_plan',
           'hidden_geoms', 'orient_image', 'HIDE_BODY_PREFIXES', 'HIDDEN_GROUP',
           'apply_relocation', 'summarize_trace', 'trace_summary', 'ksp9_env_class', 'build_runner', 'make_engine',
           'DEFAULT_RELOCATION']
