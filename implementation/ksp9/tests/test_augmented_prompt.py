"""augmented_prompt must add a NUMPY batch dim before BPP's chunk_prompt (Phase-0 crash: pytorch_util.add_batch_dim is a
no-op on numpy, chunk_prompt then read (B, T) = (T, action_dim) and scrambled every key -> normalizer
'shape [-1, 3] is invalid' at the first augmented Stage-0 batch)."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip('behavior_prompting')

from ksp9.data import augmented_prompt  # noqa: E402


class _Chunker:
    def __init__(self):
        self.seen = None

    def chunk_prompt(self, prompt, obs_predownsampled=False):
        assert obs_predownsampled
        self.seen = {k: np.asarray(v).shape for k, v in prompt['obs'].items()}
        self.seen['action'] = np.asarray(prompt['action']).shape
        B, T = prompt['action'].shape[:2]
        n = T // 20
        out = {'obs': prompt['obs'], 'metadata': prompt['metadata'],
               'action': np.asarray(prompt['action']).reshape(B, n, 20, -1)}
        return out


def _sampler(n_frames=40):
    rb = SimpleNamespace(task_lengths=np.array([n_frames]), task_data_ends=np.array([n_frames]),
                         task_labels_ends=np.array([n_frames]))

    def sample_prompting_data(data_idx, label_idx, eos, **kw):
        k = len(np.asarray(data_idx))
        return {'obs': {'ee_pos': np.zeros((k, 3), np.float32), 'agentview_rgb': np.zeros((k, 8, 8, 3), np.uint8)},
                'action': np.zeros((k, 10), np.float32)}

    return SimpleNamespace(replay_buffer=rb, shape_meta={'prompt_chunk_n_actions': 20}, task_to_episode_idxs=[0],
                           sample_prompting_data=sample_prompting_data, prompt_action_chunker=_Chunker())


def test_augmented_prompt_numpy_batch_dim():
    s = _sampler()
    cp = SimpleNamespace(frames=np.array([0, 5, 9]), actions=np.zeros((3, 20, 10), np.float32))
    out = augmented_prompt(s, 0, cp)
    seen = s.prompt_action_chunker.seen
    assert seen['action'] == (1, 60, 10)                 # batch dim present before chunking
    assert seen['ee_pos'] == (1, 3, 3) and seen['agentview_rgb'] == (1, 3, 8, 8, 3)
    assert out['action'].shape == (3, 20, 10)            # batch dim removed again
    assert out['obs']['ee_pos'].shape == (3, 3)
