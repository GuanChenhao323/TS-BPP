"""Server tests for KSP v10 (need torch, timm, diffusers and behavior_prompting); skipped elsewhere.

Run: cd $CODE/implementation && PYTHONPATH=.:$BPP_ROOT python -m pytest -q ksp10/tests/test_ksp10_server.py
Tiny randomly initialised ViT (vit_tiny_patch16_224, d = 192, 4 heads -> 48-d heads, d_rope 32) so it runs on CPU;
one CUDA bf16 test if available. Covers (brief §1.2): paired attention with keys == values == nn.MultiheadAttention;
need_weights path == SDPA path; RoPE relative property in fp32; sinks at delta 0; dup-norm mass; entry layout and
padding for a batch with different n and K; ksp10_bpp_regression == BPP (encoder output and loss on a fixed batch);
prompt() caching; output shape 22 x D (rope: task shape pass, RoPE bypass); gradients / frozen world branch; event tokens; every shipped config builds.
"""

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('timm')
pytest.importorskip('diffusers')
pytest.importorskip('behavior_prompting')

import torch.nn as nn  # noqa: E402
from diffusers import DDPMScheduler  # noqa: E402
from timm.layers import AttentionPoolLatent  # noqa: E402

from behavior_prompting.train_network.model.common.normalizer import Normalizer, SingleFieldLinearNormalizer  # noqa: E402
from behavior_prompting.train_network.model.prompt.prompt_obs_encoder import (  # noqa: E402
    PairPromptObsEncoder, PairPromptTransformerTokenizer)
from behavior_prompting.train_network.model.vision.transformer_obs_encoder import TransformerObsEncoder  # noqa: E402
from behavior_prompting.train_network.policy.diffusion_unet_policy import DiffusionUnetPolicy  # noqa: E402

from ksp10 import config as C10  # noqa: E402
from ksp10 import layout as LY  # noqa: E402
from ksp10.attention import KSP10Decoder, PairedCrossAttention, TaskCoordRoPE  # noqa: E402
from ksp10.memory import build_entries  # noqa: E402
from ksp10.policy import RAW_ACTION_META, KSP10ObsEncoder, KSP10Policy  # noqa: E402

D = 192
N_CHUNKS = 6
B = 3
TINY = dict(plateau_hidden=16, topk_change=4)
CONFIGS = Path(__file__).resolve().parents[1] / 'configs'


def shape_meta():
    rgb = dict(shape=[3, 224, 224], type='rgb', horizon=2, prompt_type='observation', include_in_prompt_current_obs=True)
    low = lambda d: dict(shape=[d], type='low_dim', horizon=2, prompt_type='proprioception', include_in_prompt_current_obs=True)  # noqa: E731
    return {'prompt_chunk_n_actions': 20, 'max_sequence_length': 1000, 'image_resolution': 224,
            'action': {'shape': [10], 'horizon': 16},
            'obs': {'agentview_rgb': dict(rgb), 'eye_in_hand_rgb': dict(rgb),
                    'ee_pos': low(3), 'ee_ori': low(6), 'gripper_states': low(2)}}


class _TinyRandomViTEncoder(TransformerObsEncoder):
    def init_weights(self):
        pass


def build(cls, ksp10=None, seed=0, p_drop=0.0):
    torch.manual_seed(seed)
    sm = shape_meta()
    vit = _TinyRandomViTEncoder(sm, model_name='vit_tiny_patch16_224', pretrained=False, n_emb=D,
                                feature_aggregation='cls', concat_time_dimension=False, use_group_norm=True)
    tok = PairPromptTransformerTokenizer(sm, vit, n_emb=D, concat_prompt_and_receding=False,
                                         merge_prompt_tokens='obs_and_action',
                                         prompt_attention_pool=AttentionPoolLatent(D, num_heads=4, mlp_ratio=4.0,
                                                                                   pool_type='token'),
                                         use_pool_modality_pos_embed=True)      # BPP LIBERO config
    kwargs = dict(n_emb=D, prompt_with_obs_decoder_n_layer=2, prompt_with_obs_decoder_n_head=4,
                  use_attention_sink=True, flatten_output=True, p_drop_attn=p_drop)
    if cls is KSP10ObsEncoder:
        cfg = dict(TINY)
        cfg.update(ksp10 or {})
        return cls(sm, tok, ksp10=cfg, **kwargs)
    return cls(sm, tok, **kwargs)


def demo_actions(n, seed=0, pause=(2, 3)):
    """Un-normalised (1, n, 20, 10) delta actions: moving chunks, with chunks `pause` fully still (held gripper)."""
    g = np.random.default_rng(seed)
    a = np.zeros((n, 20, 10), np.float32)
    a[..., :3] = 0.01 * g.normal(size=(n, 20, 3))
    a[..., 3:9] = [1, 0, 0, 0, 1, 0]
    a[..., 9] = -1.0
    for i in pause:
        if i < n:
            a[i, :, :3] = 0.0
    return torch.as_tensor(a).unsqueeze(0)


def worlds(n, seed=0, h=256):
    g = torch.Generator().manual_seed(seed)
    base = (torch.rand(3, h, h, generator=g) * 255).to(torch.uint8)
    out = base.unsqueeze(0).repeat(n, 1, 1, 1)
    for i in range(n):
        x = 40 + 20 * min(max(i - n // 3, 0), n // 3)
        out[i, :, 100:140, x:x + 40] = 255
    return out


def inputs(n=N_CHUNKS, b=B, seed=0, world=True):
    g = torch.Generator().manual_seed(seed)
    prompt = {'obs': {'agentview_rgb': torch.rand(1, n, 3, 224, 224, generator=g),
                      'eye_in_hand_rgb': torch.rand(1, n, 3, 224, 224, generator=g),
                      'ee_pos': torch.randn(1, n, 3, generator=g), 'ee_ori': torch.randn(1, n, 6, generator=g),
                      'gripper_states': torch.randn(1, n, 2, generator=g)},
              'action': demo_actions(n, seed), 'metadata': {}}
    prompt['metadata'][RAW_ACTION_META] = prompt['action']
    if world:
        prompt['metadata']['ksp9_world'] = worlds(n, seed).float() / 255.0
    obs = {'agentview_rgb': torch.rand(b, 2, 3, 224, 224, generator=g),
           'eye_in_hand_rgb': torch.rand(b, 2, 3, 224, 224, generator=g),
           'ee_pos': torch.randn(b, 2, 3, generator=g), 'ee_ori': torch.randn(b, 2, 6, generator=g),
           'gripper_states': torch.randn(b, 2, 2, generator=g)}
    return prompt, obs


def run(enc, prompt, obs, **kw):
    d = dict(obs)
    d['prompt'] = prompt
    with torch.no_grad():
        return enc(d, **kw)


def _policy(enc, train=None):
    import os
    norm = Normalizer()
    for key in ['agentview_rgb', 'eye_in_hand_rgb', 'ee_pos', 'ee_ori', 'gripper_states', 'action']:
        f = SingleFieldLinearNormalizer.create_identity()
        norm[key] = f
        norm.prompt_normalizer[key] = f
    sm = shape_meta()
    kw = dict(num_inference_steps=2, diffusion_step_embed_dim=16, down_dims=(16, 32), n_groups=4, input_pertub=0.1)
    if isinstance(enc, KSP10ObsEncoder):
        train = dict(train or {}, log_path=os.devnull)
        pol = KSP10Policy(sm, DDPMScheduler(num_train_timesteps=8, clip_sample=False), enc, ksp10_train=train, **kw)
    else:
        pol = DiffusionUnetPolicy(sm, DDPMScheduler(num_train_timesteps=8, clip_sample=False), enc, **kw)
    pol.set_normalizer(norm)
    return pol


def _batch(seed=0, n=N_CHUNKS, with_world=True):
    prompt, obs = inputs(n=n, seed=seed, world=False)
    prompt['metadata'] = {}
    batch = dict(obs=dict(obs, prompt=prompt), action=torch.randn(B, 16, 10))
    if with_world:
        prompt['metadata']['ksp9_world'] = worlds(n, seed)
        batch['ksp9_query_world'] = worlds(B, seed + 1)
        batch['ksp9_query_world_prev'] = worlds(B, seed + 1)
        batch['ksp9_query_has_prev'] = torch.as_tensor([False] + [True] * (B - 1))
        batch['ksp9_partner'] = {'agentview_rgb': torch.rand(n + 2, 3, 224, 224), 'world': worlds(n + 2, seed + 2)}
    return batch


# ------------------------------------------------------------------------------------------------ attention
def _att(rope=None, seed=0, dim=64, heads=4):
    torch.manual_seed(seed)
    a = PairedCrossAttention(dim, heads, dropout=0.0, rope=rope)
    a.eval()
    return a


def test_paired_attention_with_keys_equal_values_is_mha():
    att = _att()
    q, kv = torch.randn(3, 5, 64), torch.randn(1, 7, 64)
    kvb = kv.expand(3, -1, -1)
    ref, wref = nn.MultiheadAttention.forward(att, q, kvb, kvb, need_weights=True, average_attn_weights=False)
    out, w = att(q, kv, kv.clone(), force_paired=True, need_weights=True)       # explicit general path
    assert torch.allclose(out, ref, atol=1e-5) and torch.allclose(w, wref, atol=1e-6)
    out2, _ = att(q, kv, kv.clone(), force_paired=True)                         # SDPA general path
    assert torch.allclose(out2, ref, atol=1e-5)
    out3, _ = att(q, kv, need_weights=True)                                     # keys IS values: MHA's own path
    assert torch.equal(out3, ref)
    kp = torch.zeros(1, 7, dtype=torch.bool)
    kp[0, -2:] = True
    ref_p, _ = nn.MultiheadAttention.forward(att, q, kvb, kvb, key_padding_mask=kp.expand(3, -1))
    out_p, w_p = att(q, kv, kv.clone(), key_padding_mask=kp, force_paired=True, need_weights=True)
    assert torch.allclose(out_p, ref_p, atol=1e-5) and float(w_p[..., -2:].abs().max()) == 0.0


def test_need_weights_path_equals_sdpa_path():
    att = _att(TaskCoordRoPE(16, 8, 0.5, 16.0))
    q, k, v = torch.randn(3, 5, 64), torch.randn(1, 9, 64), torch.randn(1, 9, 64)
    p_t = torch.tensor([0.0, 0.7, 2.2])
    p_k = torch.linspace(0, 3, 9)[None]
    sink = torch.zeros(1, 9, dtype=torch.bool)
    sink[0, :2] = True
    bias = torch.zeros(1, 9)
    bias[0, 4:7] = -float(np.log(3))
    kp = torch.zeros(1, 9, dtype=torch.bool)
    kp[0, -1] = True
    kw = dict(p_q=p_t, p_keys=p_k, key_is_sink=sink, logit_bias=bias, key_padding_mask=kp)
    a, w = att(q, k, v, need_weights=True, **kw)
    b, _ = att(q, k, v, need_weights=False, **kw)
    assert torch.allclose(a, b, atol=1e-5) and torch.allclose(w.sum(-1), torch.ones(3, 4, 5), atol=1e-5)


def test_rope_logits_depend_only_on_the_coordinate_difference_fp32():
    att = _att(TaskCoordRoPE(16, 8, 0.5, 16.0))
    q, k = torch.randn(2, 4, 64), torch.randn(1, 6, 64)
    p_t = torch.tensor([0.3, 1.9])
    p_k = torch.tensor([[0.0, 0.5, 1.0, 1.5, 2.5, 3.0]])
    _, w0 = att(q, k, k.clone(), p_q=p_t, p_keys=p_k, need_weights=True)
    for c in (-0.7, 1.25, 5.0):
        _, w1 = att(q, k, k.clone(), p_q=p_t + c, p_keys=p_k + c, need_weights=True)
        assert torch.allclose(w0, w1, atol=1e-5)
    _, w2 = att(q, k, k.clone(), p_q=p_t, p_keys=p_k + 0.5, need_weights=True)
    assert (w0 - w2).abs().max() > 1e-4                          # a different difference changes the logits


def test_sink_columns_are_at_delta_zero():
    rope = TaskCoordRoPE(16, 8, 0.5, 16.0)
    att = _att(rope)
    plain = _att(None)
    plain.load_state_dict(att.state_dict())
    q, s = torch.randn(3, 4, 64), torch.randn(1, 4, 64)
    p_t = torch.tensor([0.0, 1.3, 2.9])
    a, wa = att(q, s, s.clone(), p_q=p_t, p_keys=torch.full((1, 4), 7.0), key_is_sink=torch.ones(1, 4, dtype=torch.bool),
                need_weights=True)
    b, wb = plain(q, s, s.clone(), force_paired=True, need_weights=True)
    assert torch.allclose(a, b, atol=1e-5) and torch.allclose(wa, wb, atol=1e-6)


def test_rope_without_coordinates_still_raises_when_not_bypassed():
    att = _att(TaskCoordRoPE(16, 8, 0.5, 16.0))
    assert att.rope_bypass is False
    q, kv = torch.randn(2, 4, 64), torch.randn(1, 6, 64)
    with pytest.raises(ValueError, match='RoPE needs p_q and p_keys'):
        att._paired(q, kv, kv, None, None, None, None, None, False, False)
    with pytest.raises(ValueError, match='RoPE needs p_q and p_keys'):
        att(q, kv)                                                  # BPP-style call (memory only) -> _paired
    with pytest.raises(ValueError, match='RoPE needs p_q and p_keys'):
        att(q, kv, kv.clone(), p_q=torch.zeros(2))                  # p_keys missing


def test_rope_bypass_equals_the_no_rope_paired_attention():
    att = _att(TaskCoordRoPE(16, 8, 0.5, 16.0))
    plain = _att(None)
    plain.load_state_dict(att.state_dict())
    q, kv = torch.randn(3, 4, 64), torch.randn(1, 6, 64)
    pad = torch.zeros(1, 6, dtype=torch.bool)
    pad[0, -1] = True
    att.rope_bypass = True
    for nw in (False, True):
        a, wa = att._paired(q, kv, kv, None, None, None, None, pad, nw, False)
        b, wb = plain._paired(q, kv, kv, None, None, None, None, pad, nw, False)
        assert torch.allclose(a, b, atol=1e-6)
        assert (wa is None and wb is None) if not nw else torch.allclose(wa, wb, atol=1e-7)
        c, _ = att(q, kv, key_padding_mask=pad, need_weights=nw)   # the BPP-style call of the dummy pass
        d, _ = plain(q, kv, kv.clone(), key_padding_mask=pad, need_weights=nw, force_paired=True)
        assert torch.allclose(c, d, atol=1e-6)
    att.rope_bypass = False
    with pytest.raises(ValueError, match='RoPE needs p_q and p_keys'):
        att(q, kv)


def test_dup_norm_n_identical_chunks_carry_the_mass_of_one():
    att = _att()
    q = torch.randn(2, 3, 64)
    base, dup = torch.randn(1, 4, 64), torch.randn(1, 1, 64)
    single = torch.cat([base, dup], 1)
    _, w1 = att(q, single, single.clone(), force_paired=True, need_weights=True)
    for N in (2, 6):
        mem = torch.cat([base, dup.expand(1, N, 64)], 1)
        bias = torch.zeros(1, 4 + N)
        bias[0, 4:] = -float(np.log(N))
        _, wN = att(q, mem, mem.clone(), logit_bias=bias, need_weights=True)
        assert torch.allclose(wN[..., 4:].sum(-1), w1[..., 4], atol=1e-6)
        _, w_no = att(q, mem, mem.clone(), force_paired=True, need_weights=True)
        assert (w_no[..., 4:].sum(-1) > w1[..., 4] + 1e-4).all()


def test_entry_builder_layout_and_padding_for_different_n_and_K():
    S = torch.randn(4, 64)
    ck = [torch.randn(3, 64), torch.randn(5, 64)]
    cv = [torch.randn(3, 64), torch.randn(5, 64)]
    mem = build_entries(S, ck, cv, chunk_p=[np.array([0, 0.5, 1.0]), np.arange(5) * 0.25],
                        chunk_bias=[np.array([0.0, -np.log(2), -np.log(2)]), None],
                        event_tokens=[torch.randn(2, 64), None], event_p=[np.array([0.5, 1.5]), None])
    assert mem['M'] == 9 and mem['keys'].shape == (2, 9, 64) and mem['values'] is not mem['keys']
    assert mem['entry_type'][0].tolist() == [0] * 4 + [1] * 3 + [2] * 2
    assert mem['entry_type'][1].tolist() == [0] * 4 + [1] * 5
    assert mem['key_padding'] is None                     # equal M: nothing padded
    mem = build_entries(S, ck, cv, event_tokens=[torch.randn(3, 64), None])
    assert mem['M'] == 10 and mem['key_padding'][1, -1] and not mem['key_padding'][0].any()
    att = _att()
    out, w = att(torch.randn(2, 3, 64), mem['keys'], mem['values'], key_padding_mask=mem['key_padding'],
                 need_weights=True)
    assert torch.isfinite(out).all() and float(w[1, ..., -1].abs().max()) == 0.0
    same = build_entries(S, [ck[0]], [ck[0]])
    assert same['values'] is same['keys']                 # key = value -> nn.MultiheadAttention's exact path


# ------------------------------------------------------------------------------------------------ regression
def test_regression_config_equals_bpp_encoder_and_loss_on_a_fixed_batch():
    native = build(PairPromptObsEncoder, p_drop=0.1)
    model = build(KSP10ObsEncoder, dict(C10.BPP_SWITCHES10), seed=1, p_drop=0.1)
    res = model.load_state_dict(native.state_dict(), strict=True)
    assert not res.missing_keys and not res.unexpected_keys and not model.ksp10_parameter_names()
    assert C10.is_bpp_equivalent(model.ksp10_cfg) and not model.world_branch
    native.eval(); model.eval()
    prompt, obs = inputs(world=False)
    a, _ = run(native, {k: v for k, v in prompt.items() if k != 'metadata'} | {'metadata': {}}, obs)
    b, _ = run(model, prompt, obs)
    assert a.shape == b.shape == (B, 20 * D)
    assert torch.allclose(a, b, atol=1e-6, rtol=0), float((a - b).abs().max())
    pn, pm = _policy(native), _policy(model, dict(total_train_steps=10))
    pm.load_state_dict({**pn.state_dict(), 'ksp_step': torch.zeros((), dtype=torch.long)}, strict=True)
    pn.train(); pm.train()
    batch = _batch(with_world=False)
    torch.manual_seed(7)
    la = pn.compute_loss(batch)
    torch.manual_seed(7)
    lb = pm.compute_loss(batch)
    assert torch.allclose(la, lb, rtol=1e-6, atol=0), (float(la), float(lb))


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA bf16 check')
def test_regression_bf16_cuda():
    native = build(PairPromptObsEncoder, p_drop=0.1)
    model = build(KSP10ObsEncoder, dict(C10.BPP_SWITCHES10), seed=1, p_drop=0.1)
    model.load_state_dict(native.state_dict(), strict=True)
    pn, pm = _policy(native).cuda(), _policy(model, dict(total_train_steps=10)).cuda()
    pm.load_state_dict({**pn.state_dict(), 'ksp_step': torch.zeros((), dtype=torch.long, device='cuda')}, strict=True)
    pn.train(); pm.train()
    from behavior_prompting.common.pytorch_util import move_batch_to_device
    batch = move_batch_to_device(_batch(with_world=False), torch.device('cuda'))
    with torch.autocast('cuda', dtype=torch.bfloat16), torch.no_grad():
        torch.manual_seed(7)
        la = float(pn.compute_loss(batch))
        torch.manual_seed(7)
        lb = float(pm.compute_loss(batch))
    assert abs(la - lb) / max(abs(la), 1e-12) <= 2e-2


# ------------------------------------------------------------------------------------------------ v10 encoder
def _eval_encoder(cfg=None, seed=0):
    enc = build(KSP10ObsEncoder, cfg, seed=seed)
    enc.eval()
    enc.current_world_img = worlds(B, 1).float() / 255.0
    return enc


def test_full_config_output_shape_memory_layout_and_trace():
    enc = _eval_encoder()
    assert tuple(enc.output_shape()) == (1, 22 * D)
    pol = _policy(enc, dict(total_train_steps=10))
    assert int(pol.obs_feature_dim) == 22 * D
    prompt, obs = inputs()
    with torch.no_grad():
        enc.prompt(prompt)
        out, meta = enc(dict(obs), need_weights=True)
    assert out.shape == (B, 22 * D) and torch.isfinite(out).all() and enc.world_fallbacks == 0
    comp = enc._cache
    mem, info = comp['mem'], comp['ksp10']
    K = int(comp['K'])
    assert K >= 2 and mem['E'][0] == K - 1 and mem['M'] == 4 + N_CHUNKS + K - 1
    et = mem['entry_type'][0].numpy()
    pk = mem['p_keys'][0].numpy()
    assert np.allclose(pk[et == LY.EVENT], np.arange(1, K) - 0.5)
    assert np.allclose(pk[et == LY.CHUNK], info['p'])
    assert np.allclose(mem['logit_bias'][0].numpy()[et == LY.CHUNK], -np.log(info['n_dup']))
    assert info['robot_static'][2] and info['robot_static'][3] and not info['robot_static'][0]
    assert mem['values'] is not mem['keys']
    tr = enc.trace
    assert tr['ksp10_K'] == K and tr['ksp10_p_t'].shape == (B,) and tr['ksp10_attn_type'].shape == (B, 2, 3)
    assert np.allclose(tr['ksp10_attn_type'].sum(-1), 1.0, atol=1e-5)
    assert meta['ksp10_event_weights'].shape[-1] == K - 1
    assert meta['prompt_with_obs_transfomer_attention_weights'].shape[-1] == N_CHUNKS


def _rope_modules(enc):
    mods = [layer.multihead_attn for layer in enc.prompt_with_obs_decoder.layers]
    if enc.ksp10_prompt_self is not None:
        mods += [layer.self_attn for layer in enc.ksp10_prompt_self.layers]
    return mods


def test_rope_task_output_shape_keeps_rope_and_clears_the_bypass():
    """K10 P0 issue: BPP's output_shape() dummy pass calls the decoder without task coordinates; the shape pass
    bypasses RoPE and must leave every RoPE module in place with rope_bypass False afterwards."""
    enc = _eval_encoder()
    assert enc.ksp10_cfg['rope'] == 'task'
    ropes = [m.rope for m in _rope_modules(enc)]
    assert all(isinstance(r, TaskCoordRoPE) for r in ropes)
    assert tuple(enc.output_shape()) == (1, (20 + enc.n_extra_query) * D)
    assert enc.n_extra_query == 2 and tuple(enc.output_shape()) == (1, 22 * D)
    for m, r in zip(_rope_modules(enc), ropes):
        assert m.rope is r and m.rope_bypass is False
    assert enc.degenerate is False
    pol = _policy(enc, dict(total_train_steps=10))                # DiffusionUnetPolicy.__init__ -> output_shape()
    assert int(pol.obs_feature_dim) == 22 * D
    for m, r in zip(_rope_modules(pol.obs_encoder), ropes):
        assert m.rope is r and m.rope_bypass is False
    # the bypass is restored even when the dummy pass raises
    mods = _rope_modules(enc)
    with pytest.raises(RuntimeError):
        with enc._shape_pass():
            assert all(m.rope_bypass for m in mods)
            raise RuntimeError('boom')
    assert not any(m.rope_bypass for m in mods)
    # a real read without coordinates is still strict
    q = torch.randn(1, 10, D)
    with pytest.raises(ValueError, match='RoPE needs p_q and p_keys'):
        enc.prompt_with_obs_decoder(q, memory=torch.randn(1, 5, D))


def test_prompt_compiles_the_memory_once_per_rollout():
    enc = _eval_encoder()
    calls = dict(compile=0, state=0)
    orig_compile, orig_state = enc.compile_prompt, enc.ksp10_tok.state

    def c(*a, **k):
        calls['compile'] += 1
        return orig_compile(*a, **k)

    def s(*a, **k):
        calls['state'] += 1
        return orig_state(*a, **k)
    enc.compile_prompt, enc.ksp10_tok.state = c, s
    prompt, obs = inputs()
    with torch.no_grad():
        enc.prompt(prompt)
        for _ in range(3):
            out, _ = enc(dict(obs))
    assert calls == dict(compile=1, state=1) and out.shape == (B, 22 * D)


def test_pause_inserted_chunks_get_the_dup_bias_and_share_the_ordinal():
    enc = _eval_encoder()
    prompt, _ = inputs()
    with torch.no_grad():
        comp = enc.compile_prompt(prompt, stochastic=False)
    info = comp['ksp10']
    # chunks 2, 3 are robot-static; if they share a plateau they are one run of 2 with one ordinal
    if info['phase'][2] == 0 and info['phase'][3] == 0 and info['k'][2] == info['k'][3]:
        assert info['n_dup'][2] == info['n_dup'][3] == 2 and info['u'][2] == info['u'][3]


def test_full_config_gradients_frozen_world_branch_and_l_diff_only():
    enc = build(KSP10ObsEncoder, {})
    pol = _policy(enc, dict(total_train_steps=100))
    pol.train()
    pol.ksp_step.fill_(50)
    recs = []
    pol._log = recs.append
    loss = pol.compute_loss(_batch())
    loss.backward()
    assert torch.isfinite(loss)
    names = [n for n, p in pol.named_parameters() if p.requires_grad and p.grad is None]
    assert not names, names[:10]                                   # DDP: every trainable parameter is reached
    assert not any(p.requires_grad for p in enc.ksp9_world_vit.parameters())
    assert not any(p.requires_grad for p in enc.ksp9_plateau.parameters())          # HSMM frozen (v9 §15.15)
    for n in ('ksp10_tok.state_pool', 'ksp10_tok.motion_mlp', 'ksp10_tok.event_mlp', 'ksp10_tok.pe_u',
              'ksp10_world_mlp', 'ksp10_coord_mlp', 'ksp10_prompt_self'):
        g = [p.grad for k, p in enc.named_parameters() if k.startswith(n)]
        assert g and any(float(x.abs().sum()) > 0 for x in g), n
    rec = [r for r in recs if 'l_diff' in r][-1]
    assert abs(rec['loss'] - rec['l_diff']) < 1e-9                 # spec §6.2: L_diff only


def test_optimizer_groups_cover_every_parameter_once():
    enc = build(KSP10ObsEncoder, {})
    pol = _policy(enc, dict(total_train_steps=10))
    groups = enc.get_optim_groups(lr=1e-4, weight_decay=1e-6)
    ids = [id(p) for g in groups for p in g['params']]
    trainable = {id(p) for p in enc.parameters() if p.requires_grad}
    assert len(ids) == len(set(ids)) and trainable <= set(ids)          # BPP's frozen _dummy_variable may be absent
    ksp10 = {id(p) for n, p in enc.named_parameters() if n.startswith('ksp10_')}
    assert ksp10 and ksp10 <= set(ids)
    pol.get_optimizer(lr=1e-4, weight_decay=1e-6, betas=[0.95, 0.999])


@pytest.mark.parametrize('name', sorted(p.stem for p in CONFIGS.glob('*.yaml')))
def test_every_config_builds_and_reads(name):
    yaml = pytest.importorskip('yaml')
    cfg = yaml.safe_load((CONFIGS / f'{name}.yaml').read_text())
    enc = _eval_encoder(cfg['encoder'])
    prompt, obs = inputs()
    with torch.no_grad():
        enc.prompt(prompt)
        out, _ = enc(dict(obs))
    assert out.shape == (B, (20 + C10.n_extra_query_tokens(enc.ksp10_cfg)) * D) and torch.isfinite(out).all()


@pytest.mark.parametrize('name', ['ksp10_H_rope', 'ksp10_H_bias'])
def test_hybrid_configs_use_the_slots_and_the_world_term(name):
    """Hybrid (spec §14, 2026-10-17): BPP's absolute slots enter the chunk keys / values (as L1) and the world
    coordinate enters as RoPE (H_rope, as L3) or as the v9 bias (H_bias)."""
    yaml = pytest.importorskip('yaml')
    cfg = yaml.safe_load((CONFIGS / f'{name}.yaml').read_text())
    enc = _eval_encoder(cfg['encoder'])
    assert C10.uses_absolute_slots(enc.ksp10_cfg)
    rope = enc.ksp10_cfg['rope'] == 'task'
    assert all((m.rope is not None) == rope for m in _rope_modules(enc))
    prompt, obs = inputs()
    with torch.no_grad():
        enc.prompt(prompt)
        out, _ = enc(dict(obs))
        assert out.shape == (B, 22 * D) and torch.isfinite(out).all()
        if not rope:
            assert enc.trace['beta'] > 0
        mem = enc._cache['mem']
        k0, v0 = mem['keys'].clone(), mem['values'].clone()
        sink = mem['entry_type'][0] == 0
        enc.prompt_pos_emb.add_(1.0)                       # the slots must reach the compiled keys and values
        enc.prompt(prompt)
        k1, v1 = enc._cache['mem']['keys'], enc._cache['mem']['values']
    assert torch.equal(k0[:, sink], k1[:, sink]) and not torch.allclose(k0[:, ~sink], k1[:, ~sink])
    assert not torch.allclose(v0, v1)


def test_pooled_rope_l2_and_paired_abspe_l1_paths():
    for sw in (dict(mem_split='pooled', events='off', u_pe='off', prompt_self_layers=0),        # L2
               dict(rope='off', prompt_pe='absolute', query_world_token='off', query_coord_token='off',
                    prompt_self_layers=0)):                                                    # L1
        enc = _eval_encoder(sw)
        prompt, obs = inputs()
        with torch.no_grad():
            enc.prompt(prompt)
            out, _ = enc(dict(obs))
        assert torch.isfinite(out).all()
        if sw.get('mem_split') == 'pooled':
            assert enc._cache['mem']['values'] is enc._cache['mem']['keys'] and enc._cache['mem']['E'] == [0]


def test_bias_on_ablation_reads_beta():
    enc = _eval_encoder(dict(bias='on'))
    prompt, obs = inputs()
    with torch.no_grad():
        enc.prompt(prompt)
        enc(dict(obs))
    assert enc.trace['beta'] > 0
