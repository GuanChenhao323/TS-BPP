"""KSP training batches: R1 shared-prompt batching + counterfactual prompt time-warp (B1).

Identical to tsbpp.cross_episode_batching.CrossEpisodeBatchedByTaskDataset (one complete
prompt per batch, queries from OTHER episodes of the same task — so self-pairing is
already excluded) except that, with probability `p_warp`, the prompt is rebuilt from the
full-rate episode with a random monotone time-warp (ksp.data.timewarp) before BPP's own
chunker. All image/low-dim post-processing is the dataset's native code path.
"""

from __future__ import annotations

import functools
from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from behavior_prompting.common.pytorch_util import add_batch_dim, remove_batch_dim
from tsbpp import cross_episode_batching as r1
from tsbpp.cross_episode_batching import CrossEpisodeBatchedByTaskDataset

from . import timewarp as tw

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
    full_data = np.arange(start, end, dtype=np.int64)
    full_labels = np.arange(lstart, lend, dtype=np.int64)

    previous = sampler.ignore_rgb_is_applied
    sampler.ignore_rgb(True)
    try:
        full = sampler.sample_prompting_data(full_data, full_labels, None, multi_step=False,
                                             trim_to_sequence_length=False, downsample_obs_by_chunk=False)
    finally:
        sampler.ignore_rgb(previous)
    actions = np.asarray(full['action'])
    if actions.ndim != 2 or actions.shape[1] != 10:
        raise ValueError(f'expected raw (T,10) prompt actions, got {actions.shape}')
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
    supports_weighted_prompt_choice = True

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
        query_subset = Subset(self.dataset, eligible_queries.tolist())
        token = r1._query_batch_read.set(True)
        try:
            batch = next(iter(DataLoader(query_subset, **self.dataloader_config)))
        finally:
            r1._query_batch_read.reset(token)
        if 'prompt' in batch['obs']:
            raise ValueError('Shared batch received an unexpected per-sample prompt')
        batch['obs']['prompt'] = add_batch_dim(prompt)
        batch['metadata']['task_name'] = task_name
        return batch
