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


# ============================================================== KSP v5 key belief
BELIEF = dict(use_detail=False, symmetric_reader=False, use_belief=True)


def belief_batch(b=B, chunk=(0, 2, 5), mode=(0, 2, 3), shift=(0, 1, 2)):
    return dict(chunk=torch.tensor(chunk[:b]), mode=torch.tensor(mode[:b]), shift=torch.tensor(shift[:b]))


def run_train_with_belief(model, prompt, obs, belief):
    model.train()
    model.ksp_progress = 0.8          # hard phase: deterministic gates
    model.__dict__['_ksp_belief_batch'] = belief
    d = dict(obs)
    d['prompt'] = prompt
    try:
        out, meta = model(d)
    finally:
        model.__dict__['_ksp_belief_batch'] = None
    return out, meta


def test_v5_belief_w0_open_gates_equal_native():
    native, model = pair(BELIEF)
    open_gates(model)
    prompt, obs = inputs()
    a, _ = run(native, prompt, obs)
    b, _ = run(model, prompt, obs)
    assert torch.allclose(a, b, atol=1e-5), (a - b).abs().max()
    # eval-time filter path with w = 0 (prior-free + real pass) also equals native
    model.prompt(prompt)
    with torch.no_grad():
        c, meta = model(dict(obs))
    model.reset()
    assert torch.allclose(a, c, atol=1e-5), (a - c).abs().max()
    assert 'ksp_belief_b' in meta and len(meta['ksp_belief_b']) == B


def test_v5_w0_output_independent_of_belief():
    _, model = pair(BELIEF)
    open_gates(model)
    prompt, obs = inputs()
    torch.manual_seed(0)
    a, _ = run_train_with_belief(model, prompt, obs, belief_batch())
    torch.manual_seed(0)
    b, _ = run_train_with_belief(model, prompt, obs, belief_batch(chunk=(5, 5, 5), mode=(1, 3, 2), shift=(0, 2, 2)))
    assert torch.allclose(a, b, atol=1e-6)
    with pytest.raises(RuntimeError):                      # use_belief training without a belief is an error
        run_train_with_belief(model, prompt, obs, None)


def test_v5_kernel_semantics():
    _, model = pair(BELIEF)
    n = N_CHUNKS
    ranks = torch.arange(1, n + 1, dtype=torch.float32)[None]
    compiled = dict(ranks=ranks, chunk_index=torch.arange(n), n_chunks=n)
    model.__dict__['_ksp_belief_batch'] = dict(chunk=torch.tensor([2, 2, 2]), mode=torch.tensor([0, 1, 3]),
                                               shift=torch.tensor([0, 0, 1]))
    kb = model._train_belief_kernel(compiled, 3)
    model.__dict__['_ksp_belief_batch'] = None
    assert kb.shape == (3, n)
    assert kb[0, 2] == 0.0 and kb[0, 5] == -3.0          # distance 3 keys -> clamp(-8, -3)
    assert torch.allclose(kb[0, 1], torch.tensor(-1.0 / (2 * 0.75 ** 2)))
    assert torch.all(kb[1] == 0.0)                        # flat
    assert kb[2, 3] == 0.0                                 # ahead by one key
    assert torch.all(kb <= 0) and torch.all(kb >= -3)


def test_v5_belief_changes_output_and_trains_w():
    _, model = pair(BELIEF)
    open_gates(model)
    with torch.no_grad():
        model.belief_w.fill_(1.0)
    prompt, obs = inputs()
    torch.manual_seed(0)
    a, _ = run_train_with_belief(model, prompt, obs, belief_batch())
    torch.manual_seed(0)
    b, _ = run_train_with_belief(model, prompt, obs, belief_batch(chunk=(5, 0, 0), mode=(0, 0, 0)))
    assert (a - b).abs().max() > 1e-4
    model.zero_grad()
    a.float().pow(2).mean().backward()
    assert model.belief_w.grad is not None and model.belief_w.grad.abs().sum() > 0


def test_v5_filter_modes_and_reset():
    _, model = pair(BELIEF)
    open_gates(model)
    with torch.no_grad():
        model.belief_w.fill_(2.0)
    prompt, obs = inputs()
    model.eval()
    model.set_belief_filter('off')
    model.prompt(prompt)
    with torch.no_grad():
        off, meta_off = model(dict(obs))
    assert 'ksp_belief_b' not in meta_off
    model.reset()
    with torch.no_grad():
        model.belief_w.zero_()
    model.prompt(prompt)
    with torch.no_grad():
        zero, _ = model(dict(obs))
    model.reset()
    assert torch.allclose(off, zero, atol=1e-6)            # 'off' == state-only (w forced 0)
    with torch.no_grad():
        model.belief_w.fill_(2.0)
    model.set_belief_filter('filter', eps=0.05, kappa=1.0)
    model.prompt(prompt)
    with torch.no_grad():
        for _ in range(3):
            out, meta = model(dict(obs))
    assert model.belief_filters[0].steps == 3
    q0 = np.stack(meta['ksp_belief_q0'])
    np.testing.assert_allclose(q0.sum(1), 1.0, atol=1e-5)
    model.reset()
    assert model.belief_filters == {} and model.belief_trace is None


def test_v5_new_heuristic_controls_exact_k():
    class Unnorm:
        def unnormalize(self, x):
            return x

    for method in ('arclength', 'changepoint'):
        _, model = pair(dict(use_detail=False, symmetric_reader=False, fixed_keep_method=method, fixed_keep_fraction=0.5))
        model.__dict__['_ksp_action_normalizer'] = Unnorm()
        prompt, obs = inputs()
        model.prompt(prompt)
        assert int(model.compiled_info['keep'].sum()) == 3
        with torch.no_grad():
            out, _ = model(dict(obs))
        model.reset()
        assert torch.isfinite(out).all()


def test_v5_decode_loop_equals_native_decoder():
    _, model = pair(BELIEF)
    torch.manual_seed(3)
    tgt = torch.randn(B, 10, D)
    memory = torch.randn(B, 4 + N_CHUNKS, D)
    bias = torch.zeros(B, 4 + N_CHUNKS)
    bias[:, -2:] = -1e4
    model.eval()
    with torch.no_grad():
        ref, ref_w = model.prompt_with_obs_decoder(tgt=tgt, memory=memory, memory_key_padding_mask=bias,
                                                   need_weights=True, average_attn_weights=False)
        out, w = model._decode(tgt, memory, None, [bias] * model.n_decoder_layers, True, False)
    assert torch.allclose(ref, out, atol=1e-6) and torch.allclose(ref_w, w, atol=1e-6)


def test_v5_belief_never_reopens_masked_columns():
    _, model = pair(BELIEF)
    open_gates(model)
    with torch.no_grad():
        model.belief_w.fill_(2.0)
    prompt, obs = inputs()
    mask = np.array([True, False, True, True, False, True])
    model.set_keep_override(mask)
    model.eval()
    model.prompt(prompt)
    with torch.no_grad():
        _, meta = model(dict(obs), need_weights=True)
    model.reset()
    cols = meta['ksp_memory_chunk_index'].cpu().numpy()
    assert set(cols.tolist()) == {0, 2, 3, 5}                 # dropped chunks are not in memory at all
    b = np.asarray(meta['ksp_belief_b'][0])
    assert b.shape == (4,) and abs(b.sum() - 1) < 1e-6


def test_v5_kernel_injection_matches_training_family():
    _, model = pair(BELIEF)
    open_gates(model)
    with torch.no_grad():
        model.belief_w.fill_(1.0)
    prompt, obs = inputs()
    model.eval()
    captured = {}
    orig = model._decode

    def spy(tgt, memory, tgt_mask, biases, need_weights, avg):
        captured.setdefault('biases', []).append([b.clone() for b in biases])
        return orig(tgt, memory, tgt_mask, biases, need_weights, avg)

    model._decode = spy
    model.prompt(prompt)
    with torch.no_grad():
        model(dict(obs))
    model.reset()
    prior_free, real = captured['biases'][0], captured['biases'][1]
    S = model.num_attention_sink_tokens
    kb = (real[0] - prior_free[0])[:, S:]                      # w = 1 -> injected kernel
    assert torch.all(kb <= 1e-6) and torch.all(kb >= -3.0 - 1e-6)
    assert torch.all(kb.max(dim=1).values > -0.5 / (2 * 0.75 ** 2) - 1e-6)   # peak within half a key of 0
