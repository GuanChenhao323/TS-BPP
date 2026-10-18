"""KSP v7.2 evaluation prompts (pure numpy; used by tools/ksp/eval_run.py --policy-kind ksp7).

The evaluator's prompt transforms (ksp.eval.prompt_transforms: identity, time-warps incl. out-of-range tempo,
pauses, chunk deletions, keep-by-deletion, resampling, surgery) produce a BPP ``ChunkedPrompt`` whose
``step_frames`` (n, 20) carry the source frame of every step slot. KSP7 needs the full-rate view of the same
prompt: the (transformed) RAW action sequence plus its step -> source-frame map, then ``ksp7.prompt_plan.plan_prompt``
on those actions (event / post frames are chosen in the TRANSFORMED step domain, exactly like the training-side
``ksp7.data.ksp7_prompt`` on warped demonstrations) and the observations of the planned frames read at the mapped
SOURCE frames through the runner's frame accessor (``PromptSource.accessor``).

Prompt dict (numpy; the caller converts to torch on the policy device):
    obs:      {key: (1, F, ...)} at plan.frame_steps (first frames of the n chunks, then the in-chunk event frames
              [, the last step]) - rgb float CHW in [0, 1] as the dataset accessor produces, low-dim RAW
    action:   (1, n * 20, 10) RAW actions, zero-padded (identical to the BPP prompt actions of the same transform)
    metadata: ksp7_n (1, 1), ksp7_post_index (1, n), ksp7_event_index (1, n), ksp7_changepoint (1, n)

Step slots that were zero padding INSIDE the sequence (only possible after surgery, when a demo's partial last
chunk lands mid-prompt) are kept as zero actions so chunks stay aligned; their frame is the chunk's last real
frame (a hold). Trailing padding of the last chunk is dropped (it is plan_prompt's own end padding).
"""

from __future__ import annotations

from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from . import world as W
from .effects import effect_metadata, effect_plan, to_prompt_plan
from .prompt_plan import PromptPlan, plan_prompt

# Mirror of ksp7.data.DEFAULT_PLAN (that module imports torch); eval_run cross-checks the two on the server.
DEFAULT_PLAN = dict(chunk=20, gripper_threshold=0.5, dwell_ratio=0.1, event_offset=4, use_events=True, mode='chunk',
                    effect=None, world=None, world_sidecar=None)
PLAN_KEYS = tuple(DEFAULT_PLAN)
MAX_RANK = 50   # KSP7 ordinal-rank table size (encoder cfg max_rank); ranks of later kept keys clamp


def resolve_plan_config(user: Optional[Mapping] = None) -> dict:
    """DEFAULT_PLAN updated with the checkpoint's ``ksp_data.plan`` (unknown keys are an error)."""
    cfg = dict(DEFAULT_PLAN)
    user = dict(user or {})
    unknown = set(user) - set(PLAN_KEYS)
    if unknown:
        raise ValueError(f"unknown ksp_data.plan keys {sorted(unknown)}")
    cfg.update(user)
    cfg['chunk'] = int(cfg['chunk'])
    cfg['event_offset'] = int(cfg['event_offset'])
    cfg['use_events'] = bool(cfg['use_events'])
    cfg['gripper_threshold'] = float(cfg['gripper_threshold'])
    cfg['dwell_ratio'] = float(cfg['dwell_ratio'])
    return cfg


def full_rate_sequence(cp) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """ChunkedPrompt -> (actions (T', 10) raw, frames (T',) source frame per step, sources (T',) source demo per
    step, mid_padding (T',) bool = zero-padded slot inside the sequence)."""
    sf = getattr(cp, 'step_frames', None)
    if sf is None:
        raise ValueError('ChunkedPrompt has no step_frames (needed for KSP7 prompts)')
    sf = np.asarray(sf, dtype=np.int64)
    n, chunk = sf.shape
    if n < 1 or (sf[:, 0] < 0).any():
        raise ValueError('every chunk needs a real first frame')
    pad = sf < 0
    filled = sf.copy()
    for i in range(n):
        for j in range(1, chunk):
            if filled[i, j] < 0:
                filled[i, j] = filled[i, j - 1]
    last_real = int(np.flatnonzero(~pad[-1]).max())
    T = (n - 1) * chunk + last_real + 1
    actions = np.asarray(cp.actions, dtype=np.float64).reshape(n * chunk, -1)[:T]
    frames = filled.reshape(-1)[:T]
    sources = np.repeat(np.asarray(cp.sources, dtype=np.int64), chunk)[:T]
    return actions, frames, sources, pad.reshape(-1)[:T]


def gather_obs(frames: np.ndarray, sources: np.ndarray, accessors: Sequence) -> Dict[str, np.ndarray]:
    """{key: (F, ...)} for source frames `frames` of source demos `sources`, order preserved."""
    frames = np.asarray(frames, dtype=np.int64)
    sources = np.asarray(sources, dtype=np.int64)
    out: Dict[str, np.ndarray] = {}
    for src in np.unique(sources):
        pos = np.flatnonzero(sources == src)
        data = accessors[int(src)](frames[pos])
        for key, value in data.items():
            value = np.asarray(value)
            if key not in out:
                out[key] = np.empty((len(frames),) + value.shape[1:], dtype=value.dtype)
            out[key][pos] = value
    return out


def build_ksp7_prompt(cp, accessors: Sequence, plan_cfg: Optional[Mapping] = None,
                      lowdim: Optional[Sequence[Mapping]] = None) -> Tuple[dict, PromptPlan, dict]:
    """-> (prompt dict with batch dim 1 (numpy), PromptPlan, JSON-safe info record). v8 effect mode needs
    `lowdim` = per source demo {'ee_pos': (T_src, 3), 'ee_ori': (T_src, 6)} (raw, full rate)."""
    cfg = resolve_plan_config(plan_cfg)
    actions, frames, sources, mid_pad = full_rate_sequence(cp)
    if cfg.get('mode', 'chunk') == 'world':
        # v8.2: every candidate change of the (transformed) prompt; the model compiles the keys (no labels here)
        wcfg = cfg.get('world')
        cand = W.candidates(actions, wcfg)
        lay = W.frame_layout(cand, wcfg)
        chunks = W.candidate_chunks(actions, cand, wcfg)
        fs = lay['frame_steps']
        src_frames, src_ids = frames[fs], sources[fs]
        obs = gather_obs(src_frames, src_ids, accessors)
        prompt = dict(obs={k: v[None] for k, v in obs.items()},
                      action=chunks.reshape(1, -1, chunks.shape[-1]).astype(np.float32),
                      metadata={k: np.asarray(v)[None] for k, v in W.prompt_metadata(cand, lay).items()})
        C = int(len(cand['steps']))
        info = dict(n=C, n_steps=int(len(actions)), n_frames=int(len(fs)), n_event_frames=0,
                    n_mid_padding_steps=int(mid_pad.sum()), exceeds_rank_table=False, plan_config=cfg,
                    frame_steps=fs.astype(int).tolist(), source_frames=src_frames.astype(int).tolist(),
                    source_ids=src_ids.astype(int).tolist(),
                    world=dict(cand_steps=cand['steps'].astype(int).tolist(), cand_types=cand['types'].astype(int).tolist(),
                               cand_source_frames=frames[cand['steps']].astype(int).tolist()))
        return prompt, None, info
    eff = None
    if cfg.get('mode', 'chunk') == 'effect':
        def per_step(key):
            if lowdim is None:
                return None
            out = []
            for f, s in zip(frames, sources):
                out.append(np.asarray(lowdim[int(s)][key])[int(f)])
            return np.asarray(out, dtype=np.float64)
        eff = effect_plan(actions, per_step('ee_pos'), per_step('ee_ori'), cfg.get('effect'))
        plan = to_prompt_plan(eff, actions, chunk=cfg['chunk'])
    else:
        plan = plan_prompt(actions, chunk=cfg['chunk'], gripper_threshold=cfg['gripper_threshold'],
                           dwell_ratio=cfg['dwell_ratio'], event_offset=cfg['event_offset'],
                           use_events=cfg['use_events'])
        if plan.n != cp.n_chunks:
            raise AssertionError(f'plan has {plan.n} chunks, prompt {cp.n_chunks}')
        if not np.allclose(plan.chunk_actions, np.asarray(cp.actions, np.float32), atol=1e-6):
            raise AssertionError('plan chunk actions differ from the chunked prompt actions')
    fs = np.asarray(plan.frame_steps, dtype=np.int64)
    src_frames, src_ids = frames[fs], sources[fs]
    obs = gather_obs(src_frames, src_ids, accessors)
    prompt = dict(obs={k: v[None] for k, v in obs.items()},
                  action=plan.chunk_actions.reshape(1, -1, plan.chunk_actions.shape[-1]).astype(np.float32),
                  metadata={k: np.asarray(v)[None] for k, v in plan.as_metadata().items()})
    if eff is not None:
        prompt['metadata'].update({k: np.asarray(v)[None] for k, v in effect_metadata(eff).items()})
    info = dict(n=int(plan.n), n_steps=int(len(actions)), n_frames=int(len(fs)),
                n_event_frames=int((plan.event_steps >= 0).sum()), n_mid_padding_steps=int(mid_pad.sum()),
                exceeds_rank_table=bool(plan.n > MAX_RANK), plan_config=cfg,
                event_steps=plan.event_steps.astype(int).tolist(), post_steps=plan.post_steps.astype(int).tolist(),
                frame_steps=fs.astype(int).tolist(), source_frames=src_frames.astype(int).tolist(),
                source_ids=src_ids.astype(int).tolist(),
                changepoint=[round(float(x), 4) for x in plan.changepoint])
    if eff is not None:
        info['effect'] = dict(kinds=eff.kinds.astype(int).tolist(), event_steps=eff.event_steps.astype(int).tolist(),
                              pairs=[{k: v for k, v in p.items()} for p in eff.pairs])
    return prompt, plan, info


__all__ = ['DEFAULT_PLAN', 'MAX_RANK', 'build_ksp7_prompt', 'full_rate_sequence', 'gather_obs', 'resolve_plan_config']
