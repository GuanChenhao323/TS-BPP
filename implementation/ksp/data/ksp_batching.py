"""KSP training batches: R1 shared-prompt batching + counterfactual prompt time-warp (B1).

Identical to tsbpp.cross_episode_batching.CrossEpisodeBatchedByTaskDataset (one complete
prompt per batch, queries from OTHER episodes of the same task — so self-pairing is
already excluded) except that, with probability `p_warp`, the prompt is rebuilt from the
full-rate episode with a random monotone time-warp (ksp.data.timewarp) before BPP's own
chunker. All image/low-dim post-processing is the dataset's native code path.

KSP v5: with `belief_config['enabled']`, every query additionally receives a synthetic,
label-free key belief (ksp.data.belief_align): the prompt chunk its realised history
aligns to (gripper anchors + arc length; EC episodes: full-history arc fraction from the
publisher), plus a corruption mode/shift. It is returned as batch['ksp_belief'] =
{chunk, mode, shift, rule} (LongTensors of shape (B,)) and is a model INPUT only.
"""

from __future__ import annotations

import functools
import json
from typing import Dict, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from behavior_prompting.common.pytorch_util import add_batch_dim, remove_batch_dim
from tsbpp import cross_episode_batching as r1
from tsbpp.cross_episode_batching import CrossEpisodeBatchedByTaskDataset

from . import belief_align as ba
from . import timewarp as tw

DEFAULT_BELIEF = dict(
    enabled=False,
    mix=ba.DEFAULT_MIX,        # clean, flat, stale, ahead (history-trusting ablation: (1, 0, 0, 0))
    max_shift=2,               # d ~ U{1..max_shift} keys for stale / ahead
    chunk=20,
    ec_rule='history',         # EC queries: 'history' (full-history arc fraction, ahead of state) |
                               # 'state' (align the cropped recovery span itself; history-trusting ablation K1_hist)
)
RULE_CODE = dict(segment=0, **{'global': 1}, history=2, none=3)


def segment_raw_actions(sampler, task_idx: int) -> np.ndarray:
    """Full-rate raw (T, 10) actions of one replay segment through the sampler's native path."""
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
    actions = np.asarray(full['action'])
    if actions.ndim != 2 or actions.shape[1] != 10:
        raise ValueError(f'expected raw (T,10) actions, got {actions.shape}')
    return actions


class _TaggedSubset(Subset):
    """Subset that records which dataset index produced each query row."""

    def __getitem__(self, i):
        item = self.dataset[self.indices[i]]
        item['metadata']['ksp_query_index'] = int(self.indices[i])
        return item

    def __getitems__(self, indices):
        # torch >= 2.x DataLoader fetches through Subset.__getitems__, which would bypass __getitem__ (and the tag)
        return [self[i] for i in indices]


DEFAULT_WARP = dict(
    p_warp=0.5,
    n_segments=(2, 5),
    speed_range=(0.5, 2.5),
    pause_prob=0.5,
    n_pauses=(1, 3),
    pause_seconds=(0.5, 3.0),
    control_hz=20,
    offset_max=19,
)


def warped_pair_prompt(sampler, idx: int, *, spec_fn) -> dict:
    """Mirror of SequenceSampler.sample_sequence_with_pair_prompting for only_prompt views,
    but with a time-warped prompt. `spec_fn(T)` returns a tw.WarpSpec."""
    if sampler.sample_type != 'task':
        raise NotImplementedError('prompting only supports task sampling')
    rb = sampler.replay_buffer
    task_idx = int(sampler.prompt_indices[idx])
    length = int(rb.task_lengths[task_idx])
    end = int(rb.task_data_ends[task_idx])
    start = end - length
    lend = int(rb.task_labels_ends[task_idx])
    lstart = lend - length
    actions = segment_raw_actions(sampler, task_idx)
    max_steps = int(sampler.shape_meta.get('max_sequence_length', 1000))
    attempts = 0
    for attempts in range(1, 9):
        spec = spec_fn(len(actions))
        warped, frames = tw.warp_actions(actions, spec)
        if len(warped) <= max_steps:
            break
    else:   # never exceed the positional-table length during training
        attempts = -1
        warped, frames = tw.warp_actions(actions, tw.identity_spec(len(actions)))
    chunk_n = int(sampler.shape_meta['prompt_chunk_n_actions'])
    chunk_actions, chunk_frames = tw.chunk_warped(warped, frames, chunk=chunk_n)
    n = len(chunk_frames)

    at_frames = sampler.sample_prompting_data(start + chunk_frames, lstart + chunk_frames, None, multi_step=False,
                                              trim_to_sequence_length=False, downsample_obs_by_chunk=False)
    prompt = {'obs': at_frames['obs'],
              'action': chunk_actions.reshape(n * chunk_n, -1).astype(actions.dtype)}
    if 'labels' in at_frames:
        prompt['labels'] = at_frames['labels']
    prompt['metadata'] = {
        'task_indices': np.array([task_idx]),
        'episode_indices': np.array([sampler.task_to_episode_idxs[task_idx]]),
        'ksp_warp_attempts': np.array([attempts]),
        'ksp_warp_n_steps': np.array([len(warped)]),
    }
    prompt = add_batch_dim(prompt)
    prompt = sampler.prompt_action_chunker.chunk_prompt(prompt, obs_predownsampled=True)
    prompt = remove_batch_dim(prompt)
    return {'prompt': prompt}


class KSPCrossEpisodeBatchedByTaskDataset(CrossEpisodeBatchedByTaskDataset):
    """Set `warp_config` (class attribute) through ksp.train_workspace before construction."""

    warp_config: Optional[dict] = None
    belief_config: Optional[dict] = None
    supports_weighted_prompt_choice = True

    # ------------------------------------------------------------- belief
    def _belief_cfg(self) -> dict:
        cfg = dict(DEFAULT_BELIEF)
        cfg.update(self.belief_config or {})
        return cfg

    def _segment_profile(self, task_idx: int) -> 'ba.ArcProfile':
        cache = self.__dict__.setdefault('_ksp_profiles', {})
        prof = cache.get(task_idx)
        if prof is None:
            prof = ba.ArcProfile(segment_raw_actions(self.prompt_dataset.sampler, int(task_idx)))
            cache[task_idx] = prof
        return prof

    def _ec_history(self) -> Dict[str, np.ndarray]:
        """episode_uid -> per-step full-history arc fraction for generated EC episodes."""
        hist = self.__dict__.get('_ksp_ec_hist')
        if hist is None:
            hist = {}
            entries = (getattr(self.dataset, '_constructor', {}) or {}).get('generated_manifest_paths') or []
            for entry in entries:
                with open(entry['path']) as stream:
                    record = json.load(stream)
                for episode in record.get('episodes', []):
                    frac = episode.get('ksp_hist_arc_frac')
                    if frac is not None:
                        hist[episode['episode_uid']] = np.asarray(frac, dtype=np.float64)
            self.__dict__['_ksp_ec_hist'] = hist
        return hist

    def _beliefs(self, batch: dict, prompt: dict) -> dict:
        cfg = self._belief_cfg()
        rows = batch['metadata']['ksp_query_index']
        rows = rows.tolist() if hasattr(rows, 'tolist') else list(rows)
        actions = prompt['action']
        actions = actions.detach().cpu().numpy() if hasattr(actions, 'detach') else np.asarray(actions)
        actions = actions.reshape(-1, 10)
        mask = prompt.get('metadata', {}).get('mask')
        n_total = int(actions.shape[0] // cfg['chunk'])
        if mask is not None:
            mask = mask.detach().cpu().numpy() if hasattr(mask, 'detach') else np.asarray(mask)
            n_valid = int((~mask.astype(bool).reshape(-1)).sum())
        else:
            n_valid = n_total
        prompt_prof = ba.ArcProfile(actions[: n_valid * cfg['chunk']])
        rng = np.random.default_rng(int(torch.randint(0, 2 ** 31 - 1, (1,)).item()))
        hist = self._ec_history()
        chunk, mode, shift, rule = [], [], [], []
        for row in rows:
            t_within, episode, task_idx = (int(v) for v in self._query_indices[row][:3])
            frac = None
            if cfg['ec_rule'] == 'history' and self._is_ec is not None and bool(self._is_ec[task_idx]):
                h = hist.get(str(self._episode_uids[episode]))
                if h is not None and 0 <= t_within < len(h):
                    frac = float(h[t_within])
            q = self._segment_profile(task_idx)
            t_star, r = ba.align_profiles(q, t_within, prompt_prof, frac)
            chunk.append(int(min(t_star // cfg['chunk'], max(n_valid - 1, 0))))
            m, d = ba.sample_corruption(rng, cfg['mix'], int(cfg['max_shift']))
            mode.append(m)
            shift.append(d)
            rule.append(RULE_CODE[r])
        as_long = lambda v: torch.as_tensor(np.asarray(v, dtype=np.int64))   # noqa: E731
        return dict(chunk=as_long(chunk), mode=as_long(mode), shift=as_long(shift), rule=as_long(rule))

    def _prompt_item(self, prompt_dataset_index: int) -> dict:
        cfg = self.warp_config
        if cfg is None or float(cfg.get('p_warp', 0.0)) <= 0.0 or torch.rand(1).item() >= float(cfg['p_warp']):
            return self.prompt_dataset[prompt_dataset_index]['obs']['prompt']
        seed = int(torch.randint(0, 2 ** 31 - 1, (1,)).item())
        rng = np.random.default_rng(seed)

        def spec_fn(T):
            return tw.sample_warp_spec(T, rng, n_segments=tuple(cfg['n_segments']),
                                       speed_range=tuple(cfg['speed_range']), pause_prob=cfg['pause_prob'],
                                       n_pauses=tuple(cfg['n_pauses']), pause_seconds=tuple(cfg['pause_seconds']),
                                       control_hz=cfg['control_hz'], offset_max=cfg['offset_max'])

        sampler = self.prompt_dataset.sampler
        original = sampler.__dict__.get('sample_sequence_with_pair_prompting', None)
        sampler.sample_sequence_with_pair_prompting = functools.partial(warped_pair_prompt, sampler, spec_fn=spec_fn)
        try:
            item = self.prompt_dataset[prompt_dataset_index]
        finally:
            if original is None:
                del sampler.sample_sequence_with_pair_prompting
            else:
                sampler.sample_sequence_with_pair_prompting = original
        prompt = item['obs']['prompt']
        prompt['metadata']['ksp_warp_seed'] = torch.tensor([seed])
        return prompt

    def __getitem__(self, idx):
        # identical to the R1 adapter except for the prompt construction
        self._check_snapshot()
        task_name = self.dataset_index_to_task_name[idx]
        query_indices, query_episodes, prompt_indices, prompt_episodes = self._plans[task_name]
        choice = self._choose_prompt(task_name)
        prompt_episode = prompt_episodes[choice]
        prompt_uid = self._episode_uids[prompt_episode]
        same_uid = self._episode_uids == prompt_uid
        eligible_queries = query_indices[~same_uid[query_episodes]]
        prompt = self._prompt_item(int(prompt_indices[choice]))
        belief_on = bool(self._belief_cfg()['enabled'])
        subset_cls = _TaggedSubset if belief_on else Subset
        query_subset = subset_cls(self.dataset, eligible_queries.tolist())
        token = r1._query_batch_read.set(True)
        try:
            batch = next(iter(DataLoader(query_subset, **self.dataloader_config)))
        finally:
            r1._query_batch_read.reset(token)
        if 'prompt' in batch['obs']:
            raise ValueError('Shared batch received an unexpected per-sample prompt')
        if belief_on:
            batch['ksp_belief'] = self._beliefs(batch, prompt)
        batch['obs']['prompt'] = add_batch_dim(prompt)
        batch['metadata']['task_name'] = task_name
        return batch
