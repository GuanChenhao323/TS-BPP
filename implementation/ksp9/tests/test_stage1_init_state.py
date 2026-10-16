"""Stage 1 warm start must not load the Stage 0 normalizer: it runs before BPP builds the optimizer, and the early
normalizer parameters failed BPP's validate_optimizer_parameters (Stage 1 Chain smoke, 2026-10-16)."""
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('omegaconf')
pytest.importorskip('behavior_prompting')
from ksp9.workspace import stage1_init_state, stage1_trainable  # noqa: E402


def test_drops_normalizer_and_resets_step():
    state = {'normalizer.params_dict.action.scale': torch.ones(3),
             'normalizer.prompt_normalizer.params_dict.x.offset': torch.zeros(2),
             'obs_encoder.w': torch.ones(2), 'ksp_step': torch.tensor(2999)}
    out = stage1_init_state(state)
    assert not any(k.startswith('normalizer.') for k in out)
    assert int(out['ksp_step']) == 0 and torch.equal(out['obs_encoder.w'], torch.ones(2))
    assert 'normalizer.params_dict.action.scale' in state          # input untouched


def test_stage1_trainable_keeps_bpp_frozen_params_frozen():
    assert not stage1_trainable('_dummy_variable')
    assert not stage1_trainable('obs_encoder.obs_encoder.prompt_obs_encoder._dummy_variable')
    assert not stage1_trainable('normalizer.params_dict.action.scale')
    assert stage1_trainable('obs_encoder.prompt_pos_emb')
    assert stage1_trainable('model.down_modules.0.0.blocks.0.block.0.weight')
