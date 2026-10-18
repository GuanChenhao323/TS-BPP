"""KSP v7.2 training batches: R1 shared-prompt batching (one prompt per batch, queries from other episodes) with the
KSP7 prompt format: frames at the chunk starts plus in-chunk event frames, raw chunked actions and plan metadata
(ksp7.prompt_plan), optional online time-warp (B1); queries are tagged with (episode, t, T) for transition statistics and the v7.3 flat start.

Prompt dict (per batch, after the dataset's own image post-processing; batch dim 1 added):
    obs:      every obs key at the planned frames (first frames of the n chunks, then event frames[, last step])
    action:   (1, n * 20, 10) RAW actions of the (warped) demonstration, zero-padded
    metadata: task_indices, episode_indices, ksp7_n, ksp7_post_index, ksp7_event_index, ksp7_changepoint,
              ksp_warp_attempts
"""

from __future__ import annotations

import functools
import weakref
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from behavior_prompting.common.pytorch_util import add_batch_dim
from tsbpp import cross_episode_batching as r1

from ksp.data import timewarp as tw
from ksp.data.ksp_batching import DEFAULT_WARP, KSPCrossEpisodeBatchedByTaskDataset, _TaggedSubset, segment_raw_actions

from . import world as W
from .effects import MAX_KEYS, effect_metadata, effect_plan, query_labels, to_prompt_plan
from .prompt_plan import plan_prompt

# mode 'chunk' = KSP7 chunk keys; 'effect' = v8 effect keys (ksp7.effects; `effect` = overrides of DEFAULT_EFFECT);
# 'world' = v8.2 (design/v8_insight_fable.md §M): every candidate change is in the prompt, the model's effect function
# compiles the keys; training targets from the object-state sidecar `world_sidecar` (`world` = overrides of
# ksp7.world.DEFAULT_WORLD)
DEFAULT_PLAN = dict(chunk=20, gripper_threshold=0.5, dwell_ratio=0.1, event_offset=4, use_events=True, mode='chunk',
                    effect=None, world=None, world_sidecar=None)
LOWDIM_KEYS = ('ee_pos', 'ee_ori')


def segment_raw_lowdim(sampler, task_idx: int, keys=LOWDIM_KEYS):
    """Full-rate raw (T, 10) actions and low-dim obs {key: (T, ...)} of one replay segment (rgb skipped)."""
    rb = sampler.replay_buffer
    length = int(rb.task_lengths[task_idx])
    end = int(rb.task_data_ends[task_idx])
    lend = int(rb.task_labels_ends[task_idx])
    previous = sampler.ignore_rgb_is_applied
    sampler.ignore_rgb(True)
    try:
        full = sampler.sample_prompting_data(np.arange(end - length, end, dtype=np.int64),
                                             np.arange(lend - length, lend, dtype=np.int64), None, multi_step=False,
                                             trim_to_sequence_length=False, downsample_obs_by_chunk=False)
    finally:
        sampler.ignore_rgb(previous)
    obs = full['obs']
    low = {k: np.asarray(obs[k]).reshape(length, -1) for k in keys if k in obs}
    return np.asarray(full['action']), low


def world_prompt(sampler, task_idx: int, cfg: dict, world_track=None) -> dict:
    """v8.2 prompt: every candidate (1 Hz grid + gripper crossings + FINAL) with its PRE / POST frames (shared, unique
    frames), the self-row scene frames and its centred 20-step action chunk; targets when a world track is given."""
    rb = sampler.replay_buffer
    length = int(rb.task_lengths[task_idx])
    start = int(rb.task_data_ends[task_idx]) - length
    lstart = int(rb.task_labels_ends[task_idx]) - length
    actions, low = segment_raw_lowdim(sampler, task_idx)
    wcfg = cfg.get('world')
    cand = W.candidates(actions, wcfg)
    lay = W.frame_layout(cand, wcfg)
    chunks = W.candidate_chunks(actions, cand, wcfg)
    src = lay['frame_steps']
    at = sampler.sample_prompting_data(start + src, lstart + src, None, multi_step=False,
                                       trim_to_sequence_length=False, downsample_obs_by_chunk=False)
    prompt = {'obs': at['obs'], 'action': chunks.reshape(-1, chunks.shape[-1]).astype(np.float32)}
    if 'labels' in at:
        prompt['labels'] = at['labels']
    meta = {'task_indices': np.array([task_idx]),
            'episode_indices': np.array([sampler.task_to_episode_idxs[task_idx]]),
            'ksp_warp_attempts': np.array([0])}
    meta.update(W.prompt_metadata(cand, lay))
    if world_track is not None:
        w = world_track.truncate(len(actions))
        if 'ee_pos' in low:
            w = W.kinematic_holding(w, actions, low['ee_pos'], wcfg)
        meta.update(W.label_metadata(w, cand, lay, wcfg))
    prompt['metadata'] = meta
    return {'prompt': prompt}


def ksp7_prompt(sampler, idx: int, *, spec_fn=None, plan_cfg: Optional[dict] = None, world_track=None) -> dict:
    """KSP7 prompt for prompt-view index `idx` (mirror of SequenceSampler pair prompting for only_prompt views)."""
    if sampler.sample_type != 'task':
        raise NotImplementedError('prompting only supports task sampling')
    cfg = dict(DEFAULT_PLAN)
    cfg.update(plan_cfg or {})
    rb = sampler.replay_buffer
    task_idx = int(sampler.prompt_indices[idx])
    if cfg.get('mode') == 'world':
        if spec_fn is not None:
            raise ValueError('v8.2 world prompts are trained without prompt time-warp (--no-warp)')
        return world_prompt(sampler, task_idx, cfg, world_track)
    length = int(rb.task_lengths[task_idx])
    start = int(rb.task_data_ends[task_idx]) - length
    lstart = int(rb.task_labels_ends[task_idx]) - length
    effect_mode = cfg.get('mode', 'chunk') == 'effect'
    low = None
    if effect_mode:
        actions, low = segment_raw_lowdim(sampler, task_idx)
    else:
        actions = segment_raw_actions(sampler, task_idx)
    attempts = 0
    if spec_fn is None:
        warped, frames = actions, np.arange(len(actions), dtype=np.int64)
    else:
        max_steps = int(sampler.shape_meta.get('max_sequence_length', 1000))
        for attempts in range(1, 9):
            warped, frames = tw.warp_actions(actions, spec_fn(len(actions)))
            if len(warped) <= max_steps:
                break
        else:
            attempts = -1
            warped, frames = actions, np.arange(len(actions), dtype=np.int64)
    eff = None
    if effect_mode:
        fr = np.asarray(frames, dtype=np.int64)          # warped step -> source frame (identity without warp)
        eff = effect_plan(warped, low['ee_pos'][fr] if 'ee_pos' in low else None,
                          low['ee_ori'][fr] if 'ee_ori' in low else None, cfg.get('effect'))
        plan = to_prompt_plan(eff, warped, chunk=int(cfg['chunk']))
    else:
        plan = plan_prompt(warped, chunk=int(cfg['chunk']), gripper_threshold=cfg['gripper_threshold'],
                           dwell_ratio=cfg['dwell_ratio'], event_offset=int(cfg['event_offset']),
                           use_events=bool(cfg['use_events']))
    src = np.asarray(frames, dtype=np.int64)[plan.frame_steps]
    at = sampler.sample_prompting_data(start + src, lstart + src, None, multi_step=False,
                                       trim_to_sequence_length=False, downsample_obs_by_chunk=False)
    prompt = {'obs': at['obs'], 'action': plan.chunk_actions.reshape(-1, plan.chunk_actions.shape[-1]).astype(np.float32)}
    if 'labels' in at:
        prompt['labels'] = at['labels']
    meta = {'task_indices': np.array([task_idx]),
            'episode_indices': np.array([sampler.task_to_episode_idxs[task_idx]]),
            'ksp_warp_attempts': np.array([attempts])}
    meta.update(plan.as_metadata())
    if eff is not None:
        meta.update(effect_metadata(eff))
    prompt['metadata'] = meta
    return {'prompt': prompt}


class KSP7CrossEpisodeBatchedByTaskDataset(KSPCrossEpisodeBatchedByTaskDataset):
    """Set `warp_config` and `plan_config` (class attributes) through ksp7.workspace before construction."""

    plan_config: Optional[dict] = None
    supports_weighted_prompt_choice = True
    _live_ref = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # v7.4: the policy pre-fills its raw-prompt bank from the live dataset of this process (KSP7Policy._prefill)
        KSP7CrossEpisodeBatchedByTaskDataset._live_ref = weakref.ref(self)

    @classmethod
    def live(cls):
        ref = cls._live_ref
        return ref() if ref is not None else None

    def _query_effects(self, task_idx: int):
        cache = self.__dict__.setdefault('_eff_cache', {})
        if task_idx not in cache:
            actions, low = segment_raw_lowdim(self.dataset.sampler, task_idx)
            cache[task_idx] = effect_plan(actions, low.get('ee_pos'), low.get('ee_ori'),
                                          (self.plan_config or {}).get('effect'))
        return cache[task_idx]

    def _world(self):
        side = self.__dict__.get('_world_sidecar')
        if side is None:
            root = (self.plan_config or {}).get('world_sidecar')
            if not root:
                raise ValueError("plan mode 'world' needs ksp_data.plan.world_sidecar (gen_k8_world_sidecar.py output)")
            side = self.__dict__['_world_sidecar'] = W.WorldSidecar(root)
        return side

    def _query_world(self, task_idx: int, uid: str):
        cache = self.__dict__.setdefault('_world_cache', {})
        if task_idx not in cache:
            actions, low = segment_raw_lowdim(self.dataset.sampler, task_idx)
            wcfg = (self.plan_config or {}).get('world')
            cand = W.candidates(actions, wcfg)
            w = self._world().track(uid, wcfg).truncate(len(actions))
            if 'ee_pos' in low:
                w = W.kinematic_holding(w, actions, low['ee_pos'], wcfg)
            cache[task_idx] = (W.world_labels(w, cand, wcfg), w)
        return cache[task_idx]

    def _prompt_item(self, prompt_dataset_index: int, world_track=None) -> dict:
        cfg = self.warp_config or {}
        spec_fn = None
        if float(cfg.get('p_warp', 0.0)) > 0.0 and torch.rand(1).item() < float(cfg['p_warp']):
            rng = np.random.default_rng(int(torch.randint(0, 2 ** 31 - 1, (1,)).item()))

            def spec_fn(T):
                return tw.sample_warp_spec(T, rng, n_segments=tuple(cfg['n_segments']),
                                           speed_range=tuple(cfg['speed_range']), pause_prob=cfg['pause_prob'],
                                           n_pauses=tuple(cfg['n_pauses']), pause_seconds=tuple(cfg['pause_seconds']),
                                           control_hz=cfg['control_hz'], offset_max=cfg['offset_max'])
        sampler = self.prompt_dataset.sampler
        original = sampler.__dict__.get('sample_sequence_with_pair_prompting', None)
        sampler.sample_sequence_with_pair_prompting = functools.partial(ksp7_prompt, sampler, spec_fn=spec_fn,
                                                                        plan_cfg=self.plan_config,
                                                                        world_track=world_track)
        try:
            item = self.prompt_dataset[prompt_dataset_index]
        finally:
            if original is None:
                del sampler.sample_sequence_with_pair_prompting
            else:
                sampler.sample_sequence_with_pair_prompting = original
        return item['obs']['prompt']

    def __getitem__(self, idx):
        self._check_snapshot()
        task_name = self.dataset_index_to_task_name[idx]
        query_indices, query_episodes, prompt_indices, prompt_episodes = self._plans[task_name]
        choice = self._choose_prompt(task_name)
        prompt_uid = self._episode_uids[prompt_episodes[choice]]
        same_uid = self._episode_uids == prompt_uid
        eligible = query_indices[~same_uid[query_episodes]]
        world_mode = (self.plan_config or {}).get('mode', 'chunk') == 'world'
        wt = self._world().track(str(prompt_uid), (self.plan_config or {}).get('world')) if world_mode else None
        prompt = self._prompt_item(int(prompt_indices[choice]), world_track=wt)
        token = r1._query_batch_read.set(True)
        try:
            batch = next(iter(DataLoader(_TaggedSubset(self.dataset, eligible.tolist()), **self.dataloader_config)))
        finally:
            r1._query_batch_read.reset(token)
        if 'prompt' in batch['obs']:
            raise ValueError('Shared batch received an unexpected per-sample prompt')
        rows = batch['metadata']['ksp_query_index']
        rows = rows.tolist() if hasattr(rows, 'tolist') else list(rows)
        trip = np.asarray([self._query_indices[r][:3] for r in rows], dtype=np.int64)
        # v7.3: episode length T (same logical time domain as t) for the flat start, the DONE rule and the CF phase
        lengths = np.asarray(self.dataset.sampler.replay_buffer.task_lengths, dtype=np.int64)[trip[:, 2]]
        if (trip[:, 0] >= lengths).any():
            raise ValueError('query time outside its episode (t >= T)')
        batch['ksp7_query'] = {'t': torch.as_tensor(trip[:, 0]), 'episode': torch.as_tensor(trip[:, 1]),
                               'T': torch.as_tensor(lengths)}
        if (self.plan_config or {}).get('mode', 'chunk') == 'effect':
            # v8: self-supervised effect labels of every query row from ITS OWN demo's effect timeline
            ys, ks, ms = [], [], []
            for (t, _ep, task_idx) in trip[:, :3]:
                ep_plan = self._query_effects(int(task_idx))
                lab = query_labels(ep_plan, [int(t)], MAX_KEYS)
                ys.append(lab['y'][0]); ks.append(lab['kinds'][0]); ms.append(lab['m'][0])
            batch['ksp7_query'].update(eff_y=torch.as_tensor(np.stack(ys)), eff_kinds=torch.as_tensor(np.stack(ks)),
                                       eff_m=torch.as_tensor(np.asarray(ms)))
        if world_mode:
            # v8.2: targets of the PROMPT's teacher keys at every query row, through the query demo's own teacher keys
            pk = W.prompt_teacher_kinds(prompt['metadata'])
            wcfg = (self.plan_config or {}).get('world')
            ys, ms = [], []
            for (t, ep, task_idx) in trip[:, :3]:
                lab, w = self._query_world(int(task_idx), str(self._episode_uids[int(ep)]))
                y, n = W.query_targets(w, lab, pk, int(t), wcfg, W.MAX_KEYS)
                ys.append(y)
                ms.append(n)
            kinds = np.full(W.MAX_KEYS, -1, np.int64)
            kinds[:len(pk[:W.MAX_KEYS])] = pk[:W.MAX_KEYS]
            batch['ksp7_query'].update(eff_y=torch.as_tensor(np.stack(ys)),
                                       eff_kinds=torch.as_tensor(np.tile(kinds, (len(ys), 1))),
                                       eff_m=torch.as_tensor(np.asarray(ms)))
        batch['obs']['prompt'] = add_batch_dim(prompt)
        batch['metadata']['task_name'] = task_name
        return batch


__all__ = ['DEFAULT_PLAN', 'DEFAULT_WARP', 'KSP7CrossEpisodeBatchedByTaskDataset', 'ksp7_prompt']
