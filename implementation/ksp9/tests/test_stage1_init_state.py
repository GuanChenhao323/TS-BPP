"""Stage 1 warm start must not load the Stage 0 normalizer: it runs before BPP builds the optimizer, and the early
normalizer parameters failed BPP's validate_optimizer_parameters (Stage 1 Chain smoke, 2026-10-16)."""
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('omegaconf')
pytest.importorskip('behavior_prompting')
from ksp9.workspace import drop_unused_task_pe, stage1_init_state, stage1_trainable  # noqa: E402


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


def test_abs_pe_drops_only_the_unused_task_pe_projection():
    state = {'obs_encoder.ksp9_pe.proj.weight': torch.ones(2, 2), 'obs_encoder.ksp9_pe.proj.bias': torch.ones(2),
             'obs_encoder.w': torch.ones(1), 'obs_encoder.extra': torch.ones(1)}
    out, dropped = drop_unused_task_pe(state, {'obs_encoder.w'})                 # abs-PE model: no ksp9_pe module
    assert dropped == ['obs_encoder.ksp9_pe.proj.bias', 'obs_encoder.ksp9_pe.proj.weight']
    assert 'obs_encoder.extra' in out                                              # other unexpected keys still reach the strict check
    keep, none = drop_unused_task_pe(state, set(state))                            # task-PE model: nothing dropped
    assert none == [] and keep.keys() == state.keys()
