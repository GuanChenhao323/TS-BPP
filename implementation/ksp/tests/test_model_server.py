"""Server tests for the KSP encoder (need torch, timm and behavior_prompting).

Run:  cd $CODE/implementation && PYTHONPATH=.:$BPP_ROOT python -m pytest -q ksp/tests/test_model_server.py
Uses a tiny randomly initialised ViT (vit_tiny_patch16_224, D=192) so it runs on CPU.
"""


import numpy as np
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('timm')
pytest.importorskip('behavior_prompting')

from timm.layers import AttentionPoolLatent  # noqa: E402

from behavior_prompting.train_network.model.prompt.prompt_obs_encoder import (  # noqa: E402
    PairPromptObsEncoder, PairPromptTransformerTokenizer)
from behavior_prompting.train_network.model.vision.transformer_obs_encoder import TransformerObsEncoder  # noqa: E402

from ksp.model.key_state_encoder import KeyStatePromptObsEncoder  # noqa: E402

D = 192
N_CHUNKS = 6
B = 3


def shape_meta():
    rgb = dict(shape=[3, 224, 224], type='rgb', horizon=2, prompt_type='observation', include_in_prompt_current_obs=True)
    low = lambda d: dict(shape=[d], type='low_dim', horizon=2, prompt_type='proprioception', include_in_prompt_current_obs=True)  # noqa: E731
    return {'prompt_chunk_n_actions': 20, 'max_sequence_length': 1000, 'image_resolution': 224,
            'action': {'shape': [10], 'horizon': 16},
            'obs': {'agentview_rgb': dict(rgb), 'eye_in_hand_rgb': dict(rgb),
                    'ee_pos': low(3), 'ee_ori': low(6), 'gripper_states': low(2)}}


def build(cls, ksp=None, seed=0):
    torch.manual_seed(seed)
    sm = shape_meta()
    vit = TransformerObsEncoder(sm, model_name='vit_tiny_patch16_224', pretrained=False, n_emb=D,
                                feature_aggregation='cls', concat_time_dimension=False, use_group_norm=True)
    tok = PairPromptTransformerTokenizer(sm, vit, n_emb=D, concat_prompt_and_receding=False,
                                         merge_prompt_tokens='obs_and_action',
                                         prompt_attention_pool=AttentionPoolLatent(D, num_heads=4, mlp_ratio=4.0, pool_type='token'),
                                         use_pool_modality_pos_embed=False)
    kwargs = dict(n_emb=D, prompt_with_obs_decoder_n_layer=2, prompt_with_obs_decoder_n_head=4,
                  use_attention_sink=True, flatten_output=True, p_drop_attn=0.0)
    if cls is KeyStatePromptObsEncoder:
        base = dict(detail_heads=4, scorer_conv_groups=8, scorer_dropout=0.0)
        base.update(ksp or {})
        return cls(sm, tok, ksp=base, **kwargs)
    return cls(sm, tok, **kwargs)


def pair(ksp=None):
    native = build(PairPromptObsEncoder)
    model = build(KeyStatePromptObsEncoder, ksp=ksp, seed=1)
    result = model.load_state_dict(native.state_dict(), strict=False)
    assert not result.unexpected_keys
    assert set(result.missing_keys) <= set(model.ksp_parameter_names())
    model.reinit_from_pretrained()
    native.eval(); model.eval()
    return native, model


def inputs(n=N_CHUNKS, b=B, seed=0):
    g = torch.Generator().manual_seed(seed)
    prompt = {'obs': {'agentview_rgb': torch.rand(1, n, 3, 224, 224, generator=g),
                      'eye_in_hand_rgb': torch.rand(1, n, 3, 224, 224, generator=g),
                      'ee_pos': torch.randn(1, n, 3, generator=g), 'ee_ori': torch.randn(1, n, 6, generator=g),
                      'gripper_states': torch.randn(1, n, 2, generator=g)},
              'action': torch.randn(1, n, 20, 10, generator=g), 'metadata': {}}
    obs = {'agentview_rgb': torch.rand(b, 2, 3, 224, 224, generator=g),
           'eye_in_hand_rgb': torch.rand(b, 2, 3, 224, 224, generator=g),
           'ee_pos': torch.randn(b, 2, 3, generator=g), 'ee_ori': torch.randn(b, 2, 6, generator=g),
           'gripper_states': torch.randn(b, 2, 2, generator=g)}
    return prompt, obs


def run(enc, prompt, obs, **kw):
    d = dict(obs)
    d['prompt'] = prompt
    with torch.no_grad():
        out, meta = enc(d, **kw)
    return out, meta


def open_gates(model):
    with torch.no_grad():
        model.scorer.head.bias.fill_(20.0)
        model.scorer.head.weight.zero_()


def test_open_gates_equal_native_without_detail():
    native, model = pair(dict(use_detail=False, symmetric_reader=False))
    open_gates(model)
    prompt, obs = inputs()
    a, _ = run(native, prompt, obs)
    b, _ = run(model, prompt, obs)
    assert torch.allclose(a, b, atol=1e-5), (a - b).abs().max()


def test_keep_override_equals_native_on_kept_chunks():
    native, model = pair(dict(use_detail=False, symmetric_reader=False))
    open_gates(model)
    prompt, obs = inputs()
    mask = np.array([True, False, True, True, False, True])
    model.set_keep_override(mask)
    idx = torch.as_tensor(np.nonzero(mask)[0])
    pruned = {'obs': {k: v[:, idx] for k, v in prompt['obs'].items()}, 'action': prompt['action'][:, idx], 'metadata': {}}
    a, _ = run(native, pruned, obs)
    b, _ = run(model, prompt, obs)
    assert torch.allclose(a, b, atol=1e-5), (a - b).abs().max()


def test_detail_paths_closed_equal_native():
    native, model = pair(dict(use_detail=True, symmetric_reader=True))
    open_gates(model)
    with torch.no_grad():
        model.b_det.fill_(-1e9)
        model.b_q.fill_(-1e9)
    prompt, obs = inputs()
    a, _ = run(native, prompt, obs)
    b, _ = run(model, prompt, obs)
    assert torch.allclose(a, b, atol=1e-4), (a - b).abs().max()


def test_minus_six_bias_is_close_to_native():
    native, model = pair(dict(use_detail=True, symmetric_reader=True))
    open_gates(model)
    with torch.no_grad():
        model.b_det.fill_(-6.0)
        model.b_q.fill_(-6.0)
    prompt, obs = inputs()
    a, _ = run(native, prompt, obs)
    b, _ = run(model, prompt, obs)
    rel = (a - b).abs().max() / a.abs().max()
    assert rel < 5e-2, rel


def test_prompt_cache_matches_direct_forward_and_readout():
    _, model = pair(dict(use_detail=True, symmetric_reader=True))
    prompt, obs = inputs()
    direct, meta = run(model, prompt, obs, need_weights=True)
    with torch.no_grad():
        model.prompt(prompt)
        cached, meta2 = model(dict(obs), need_weights=True)
    assert torch.allclose(direct, cached, atol=1e-5)
    info = model.compiled_info
    assert info['n_chunks'] == N_CHUNKS and info['keep'].dtype == bool
    q = meta2['ksp_readout_q']
    assert q.shape[0] == B and torch.allclose(q.sum(-1), torch.ones(B), atol=1e-5)
    w = meta2['prompt_with_obs_transfomer_attention_weights']
    assert w.shape[-1] == meta2['ksp_memory_chunk_index'].numel()
    model.reset()


def test_dropped_chunks_get_no_attention_in_training_mask():
    _, model = pair(dict(use_detail=False, symmetric_reader=False))
    model.train()
    model.ksp_progress = 0.9   # hard phase: deterministic gates
    with torch.no_grad():
        model.scorer.head.weight.zero_()
        model.scorer.head.bias.fill_(-20.0)    # every chunk dropped
    prompt, obs = inputs()
    d = dict(obs); d['prompt'] = prompt
    out, meta = model(d, need_weights=True)
    w = meta['prompt_with_obs_transfomer_attention_weights']
    assert w.max() < 1e-3


def test_all_parameters_receive_gradients_in_training():
    _, model = pair(dict(use_detail=True, symmetric_reader=True))
    model.train()
    model.ksp_progress = 0.3   # stochastic gate phase, ramps partially open
    prompt, obs = inputs()
    d = dict(obs); d['prompt'] = prompt
    out, meta = model(d)
    loss = out.float().pow(2).mean() + 1e-3 * meta['ksp_gate_penalty']
    loss.backward()
    missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing, missing[:20]
    assert model.scorer.head.weight.grad.abs().sum() > 0


def test_fixed_keep_controls():
    _, model = pair(dict(use_detail=False, symmetric_reader=False, fixed_keep_method='uniform', fixed_keep_fraction=0.5))
    prompt, obs = inputs()
    with torch.no_grad():
        model.prompt(prompt)
    assert model.compiled_info['keep'].sum() == 3
    model.reset()
    _, model = pair(dict(use_detail=False, symmetric_reader=False, fixed_keep_method='gripper', fixed_keep_fraction=0.5))
    with torch.no_grad():
        model.prompt(prompt)
    keep = model.compiled_info['keep']
    assert keep[0] and keep[-1] and keep.sum() == 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')
def test_bf16_autocast_cuda():
    _, model = pair(dict(use_detail=True, symmetric_reader=True))
    model = model.cuda().train()
    model.ksp_progress = 0.3
    prompt, obs = inputs()
    prompt = {'obs': {k: v.cuda() for k, v in prompt['obs'].items()}, 'action': prompt['action'].cuda(), 'metadata': {}}
    d = {k: v.cuda() for k, v in obs.items()}
    d['prompt'] = prompt
    with torch.autocast('cuda', dtype=torch.bfloat16):
        out, meta = model(d)
        loss = out.float().pow(2).mean() + 1e-3 * meta['ksp_gate_penalty']
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
