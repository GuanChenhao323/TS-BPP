"""Server tests for KSP v9 (need torch, timm, diffusers and behavior_prompting); skipped elsewhere.

Run: cd $CODE/implementation && PYTHONPATH=.:$BPP_ROOT python -m pytest -q ksp9/tests/test_ksp9_server.py
Tiny randomly initialised ViT (vit_tiny_patch16_224, d = 192) so it runs on CPU; one CUDA bf16 test if available.
Covers: BPP equivalence of the degenerate switches (encoder output, loss on a fixed batch), beta = 0 -> exactly the
unbiased read, gradients into every v9 parameter, Stage 0 freezing, world images (mask fill + identical augmentation),
eval prompt / EMA / trace plumbing, numpy/torch agreement of the event math.
"""

import numpy as np
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('timm')
pytest.importorskip('diffusers')
pytest.importorskip('behavior_prompting')

from diffusers import DDPMScheduler  # noqa: E402
from timm.layers import AttentionPoolLatent  # noqa: E402

from behavior_prompting.train_network.model.common.normalizer import Normalizer, SingleFieldLinearNormalizer  # noqa: E402
from behavior_prompting.train_network.model.prompt.prompt_obs_encoder import (  # noqa: E402
    PairPromptObsEncoder, PairPromptTransformerTokenizer)
from behavior_prompting.train_network.model.vision.transformer_obs_encoder import TransformerObsEncoder  # noqa: E402
from behavior_prompting.train_network.policy.diffusion_unet_policy import DiffusionUnetPolicy  # noqa: E402

from ksp9 import config as C  # noqa: E402
from ksp9 import events as E  # noqa: E402
from ksp9 import locate as L  # noqa: E402
from ksp9.policy import KSP9ObsEncoder, KSP9Policy  # noqa: E402
from ksp9.world import fill_masked, fill_masked_np  # noqa: E402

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


class _TinyRandomViTEncoder(TransformerObsEncoder):
    def init_weights(self):          # BPP's init only supports the pretrained CLIP path (see ksp7 server tests)
        pass


def build(cls, ksp9=None, seed=0):
    torch.manual_seed(seed)
    sm = shape_meta()
    vit = _TinyRandomViTEncoder(sm, model_name='vit_tiny_patch16_224', pretrained=False, n_emb=D,
                                feature_aggregation='cls', concat_time_dimension=False, use_group_norm=True)
    tok = PairPromptTransformerTokenizer(sm, vit, n_emb=D, concat_prompt_and_receding=False,
                                         merge_prompt_tokens='obs_and_action',
                                         prompt_attention_pool=AttentionPoolLatent(D, num_heads=4, mlp_ratio=4.0, pool_type='token'),
                                         use_pool_modality_pos_embed=False)
    kwargs = dict(n_emb=D, prompt_with_obs_decoder_n_layer=2, prompt_with_obs_decoder_n_head=4,
                  use_attention_sink=True, flatten_output=True, p_drop_attn=0.0)
    if cls is KSP9ObsEncoder:
        # the v9.0 / v9.1 tests below run the gates extractor on masked world images (kept for the record); the v9.2
        # plateau tests pass extractor='plateau' explicitly
        cfg = dict(d_w=32, gate_hidden=32, comp_hidden=32, topk_change=4, extractor='gates', world_image='masked',
                   plateau_hidden=16)
        cfg.update(ksp9 or {})
        return cls(sm, tok, ksp9=cfg, **kwargs)
    return cls(sm, tok, **kwargs)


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


def masks(n, seed=0, h=256):
    g = torch.Generator().manual_seed(seed)
    m = torch.zeros(n, h, h, dtype=torch.uint8)
    for i in range(n):
        r = int(torch.randint(40, 200, (1,), generator=g))
        m[i, r:r + 30, 100:140] = 1
    return m


def run(enc, prompt, obs, **kw):
    d = dict(obs)
    d['prompt'] = prompt
    with torch.no_grad():
        return enc(d, **kw)


# ------------------------------------------------------------------------------------------------ BPP equivalence
def test_degenerate_switches_equal_native_encoder():
    native = build(PairPromptObsEncoder)
    model = build(KSP9ObsEncoder, dict(C.BPP_SWITCHES), seed=1)
    res = model.load_state_dict(native.state_dict(), strict=True)
    assert not res.missing_keys and not res.unexpected_keys
    assert not model.ksp9_parameter_names()                       # no extra parameters at all
    native.eval(); model.eval()
    prompt, obs = inputs()
    a, _ = run(native, prompt, obs)
    b, _ = run(model, prompt, obs)
    assert torch.equal(a, b)


def _policy(enc, train=None):
    import os
    norm = Normalizer()                    # as implementation/tests/test_structured_obs_encoder.make_normalizer
    for key in ['agentview_rgb', 'eye_in_hand_rgb', 'ee_pos', 'ee_ori', 'gripper_states', 'action']:
        f = SingleFieldLinearNormalizer.create_identity()
        norm[key] = f
        norm.prompt_normalizer[key] = f
    train = dict(train or {}, log_path=os.devnull) if isinstance(enc, KSP9ObsEncoder) else train
    sm = shape_meta()
    kw = dict(num_inference_steps=2, diffusion_step_embed_dim=16, down_dims=(16, 32), n_groups=4, input_pertub=0.0)
    if isinstance(enc, KSP9ObsEncoder):
        pol = KSP9Policy(sm, DDPMScheduler(num_train_timesteps=8, clip_sample=False), enc, ksp9_train=train, **kw)
    else:
        pol = DiffusionUnetPolicy(sm, DDPMScheduler(num_train_timesteps=8, clip_sample=False), enc, **kw)
    pol.set_normalizer(norm)
    return pol


def worlds(n, seed=0, h=256):
    """uint8 (n, 3, h, h) robot-invisible renders as ksp9.data ships them: a static scene with one object moving
    between two still phases."""
    g = torch.Generator().manual_seed(seed)
    base = (torch.rand(3, h, h, generator=g) * 255).to(torch.uint8)
    out = base.unsqueeze(0).repeat(n, 1, 1, 1)
    for i in range(n):
        x = 40 + 20 * min(max(i - n // 3, 0), n // 3)
        out[i, :, 100:140, x:x + 40] = 255
    return out


def _batch(seed=0, n=N_CHUNKS, with_masks=False, with_world=False, static=False):
    prompt, obs = inputs(n=n, seed=seed)
    batch = dict(obs=dict(obs, prompt=prompt), action=torch.randn(B, 16, 10))
    if with_masks:
        prompt['metadata']['ksp9_mask'] = masks(n, seed)
        batch['ksp9_query_mask'] = masks(B, seed + 1)
        batch['ksp9_partner'] = {'agentview_rgb': torch.rand(n + 2, 3, 224, 224), 'mask': masks(n + 2, seed + 2)}
    if with_world:
        prompt['metadata']['ksp9_world'] = worlds(n, seed)
        batch['ksp9_query_world'] = worlds(B, seed + 1)
        batch['ksp9_query_world_prev'] = worlds(B, seed + 1)                # §15.11: same view one chunk earlier
        batch['ksp9_query_has_prev'] = torch.as_tensor([False] + [True] * (B - 1))
        batch.setdefault('ksp9_partner', {'agentview_rgb': torch.rand(n + 2, 3, 224, 224)})
        batch['ksp9_partner']['world'] = worlds(n + 2, seed + 2)
    if static:                                                       # (n,) bool, as ksp9.data ships it
        prompt['metadata']['ksp9_static'] = torch.as_tensor(np.isin(np.arange(n), [1, 2]))
    return batch


def test_bpp_r1_regression_loss_equals_native_on_fixed_batch():
    native = _policy(build(PairPromptObsEncoder))
    model = _policy(build(KSP9ObsEncoder, dict(C.BPP_SWITCHES), seed=1), dict(total_train_steps=10))
    model.load_state_dict({**native.state_dict(), 'ksp_step': torch.zeros((), dtype=torch.long)}, strict=True)
    native.train(); model.train()
    batch = _batch(with_masks=True)                                  # ksp9 side inputs must be ignored
    torch.manual_seed(7)
    la = native.compute_loss({k: v for k, v in batch.items() if not k.startswith('ksp9_')} | dict(
        obs=dict(batch['obs'], prompt=dict(batch['obs']['prompt'], metadata={}))))
    torch.manual_seed(7)
    lb = model.compute_loss(batch)
    assert torch.equal(la, lb), (la, lb)


# ------------------------------------------------------------------------------------------------ v9 encoder
def test_beta_zero_read_equals_unbiased_read():
    enc = build(KSP9ObsEncoder, dict(world_mask='off'))
    enc.eval()
    prompt, obs = inputs()
    with torch.no_grad():
        comp = enc.compile_prompt(prompt, stochastic=False)
        enc.ksp9_beta.frozen = True
        a, _, loc = enc.read(obs, comp)
        enc.ksp9_cfg['bias'] = 'off'
        b, _, loc_b = enc.read(obs, comp)
    assert loc is not None and loc_b is None
    assert torch.allclose(a, b, atol=1e-6)
    enc.ksp9_cfg['bias'] = 'on'
    enc.ksp9_beta.frozen = False
    with torch.no_grad():
        enc.ksp9_beta.theta.fill_(5.0)
        c, _, _ = enc.read(obs, comp)
    assert (c - a).abs().max() > 1e-6                               # a large beta changes the read


def test_all_v9_parameters_get_gradients_stage1():
    enc = build(KSP9ObsEncoder)
    pol = _policy(enc, dict(total_train_steps=100))
    pol.train()
    pol.ksp_step.fill_(50)                                           # beta free (progress 0.5)
    loss = pol.compute_loss(_batch(with_masks=True))
    loss.backward()
    names = [n for n, p in pol.named_parameters() if p.requires_grad and p.grad is None]
    assert not names, names[:10]
    assert float(enc.ksp9_beta.theta.grad.abs()) > 0
    assert float(enc.ksp9_gate.net[-1].weight.grad.abs().sum()) > 0


def test_stage0_freezes_everything_but_events_and_skips_diffusion():
    enc = build(KSP9ObsEncoder, dict(world_proj='fixed'))
    pol = _policy(enc, dict(stage=0, total_train_steps=10))
    trainable = sorted({n.split('.')[1] for n, p in pol.named_parameters() if p.requires_grad})
    assert trainable == ['ksp9_comp', 'ksp9_gate']                 # v9.1: fixed world head, no trainable projector
    assert not any(k.startswith('ksp9_world.') for k in enc.state_dict())   # nothing to save / load
    pol.train()
    called = []
    pol.model.register_forward_hook(lambda *a: called.append(1))
    loss = pol.compute_loss(_batch(with_masks=True))
    loss.backward()
    assert not called and torch.isfinite(loss)
    assert pol.obs_encoder.ksp9_beta.value() == 0.0


def test_world_mask_required_and_fill_matches_numpy():
    img = torch.rand(2, 3, 64, 64)
    m = torch.zeros(2, 256, 256, dtype=torch.uint8); m[:, 100:130, 40:90] = 1
    a = fill_masked(img, m)
    b = fill_masked_np(img.numpy(), m.numpy())
    assert np.allclose(a.numpy(), b, atol=1e-5)
    enc = build(KSP9ObsEncoder)
    prompt, obs = inputs()
    with pytest.raises(ValueError):
        enc.compile_prompt(prompt, stochastic=False)


def test_raw_and_world_images_share_augmentation():
    enc = build(KSP9ObsEncoder)
    enc.train()
    img = torch.rand(4, 3, 224, 224)
    torch.manual_seed(3)
    x1, x2 = enc._transform('agentview_rgb', [img, img.clone()], augment=True)
    assert torch.equal(x1, x2)


def test_eval_prompt_cache_ema_and_trace():
    enc = build(KSP9ObsEncoder, dict(world_mask='off'))
    enc.eval()
    prompt, obs = inputs()
    with torch.no_grad():
        enc.prompt(prompt)
        info = enc.compiled_info
        assert info['K'] >= 2 and len(info['k']) == N_CHUNKS
        out1, meta1 = enc(dict(obs))
        out2, meta2 = enc(dict(obs), need_weights=True)
    tr = enc.trace
    assert tr['s'].shape == (B, info['K']) and np.allclose(tr['pi'].sum(1), 1.0, atol=1e-5)
    w = meta2['prompt_with_obs_transfomer_attention_weights']
    assert w.shape[-1] == N_CHUNKS                                   # sinks removed, one column per chunk (all kept)
    enc.reset()
    assert enc.compiled_info is None


def test_task_pe_handles_more_than_50_chunks():
    enc = build(KSP9ObsEncoder, dict(world_mask='off'))
    enc.eval()
    prompt, obs = inputs(n=55)
    out, _ = run(enc, prompt, obs)
    assert torch.isfinite(out).all()


def test_torch_event_math_matches_numpy():
    rng = np.random.default_rng(0)
    W = rng.normal(size=(9, 5)); la = rng.normal(0, 3, 8)
    cfg = dict(C.DEFAULT_KSP9, lambda_g=0.01)
    a = E.extract(W, la, stochastic=False, hard=False, cfg=cfg)
    b = E.extract(torch.tensor(W), torch.tensor(la), stochastic=False, hard=False, cfg=cfg)
    for key in ('m', 'pre', 'post', 'rho', 'rho_ik'):
        assert np.allclose(a[key], b[key].numpy(), atol=1e-8), key
    s = rng.uniform(size=(3, a['m'].shape[1]))
    assert np.allclose(L.first_unmet(s), L.first_unmet(torch.tensor(s)).numpy())


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA only')
def test_bf16_cuda_stage1_step():
    enc = build(KSP9ObsEncoder)
    pol = _policy(enc, dict(total_train_steps=100)).cuda()
    pol.train()
    pol.ksp_step.fill_(50)
    batch = _batch(with_masks=True)

    def dev(v):
        if isinstance(v, dict):
            return {k: dev(x) for k, x in v.items()}
        return v.cuda() if isinstance(v, torch.Tensor) else v
    with torch.autocast('cuda', dtype=torch.bfloat16):
        loss = pol.compute_loss(dev(batch))
    loss.backward()
    assert torch.isfinite(loss)


# ------------------------------------------------------------------------------------------------ v9.1
def test_v91_stage1_head_starts_at_the_fixed_stage0_features_and_key_rules():
    from ksp9.workspace import check_stage1_keys
    fixed = build(KSP9ObsEncoder, dict(world_proj='fixed'))
    rel = build(KSP9ObsEncoder, dict(world_proj='trainable'), seed=1)
    keys = rel.load_state_dict(fixed.state_dict(), strict=False)
    assert not keys.unexpected_keys and all(k.startswith('ksp9_world.') for k in keys.missing_keys)
    check_stage1_keys(['obs_encoder.' + k for k in keys.missing_keys], [], 'fixed')
    with pytest.raises(ValueError):
        check_stage1_keys(['obs_encoder.ksp9_gate.net.1.weight'], [], 'fixed')
    fixed.eval(); rel.eval()
    img = torch.rand(3, 3, 224, 224)
    with torch.no_grad():
        a, _ = fixed.world_vectors(img, None if fixed.ksp9_cfg['world_mask'] == 'off' else torch.zeros(3, 256, 256), False)
        b, _ = rel.world_vectors(img, torch.zeros(3, 256, 256), False)
    assert torch.allclose(a, b, atol=1e-5)
    assert torch.allclose(a.norm(dim=-1), torch.ones(3), atol=1e-5)


# ------------------------------------------------------------------------------------------------ v9.2 plateau
def test_v92_stage0_plateau_trains_only_the_emission_and_has_no_rec_gate():
    enc = build(KSP9ObsEncoder, dict(world_proj='fixed', extractor='plateau', world_image='invisible'))
    pol = _policy(enc, dict(stage=0, total_train_steps=10))
    trainable = sorted({n.split('.')[1] for n, p in pol.named_parameters() if p.requires_grad})
    assert trainable == ['ksp9_plateau']                     # fixed world head; Stage 0 localisation is geometric
    assert not hasattr(enc, 'ksp9_gate')
    pol.train()
    records = []
    pol._log = records.append
    loss = pol.compute_loss(_batch(with_world=True, static=True))
    loss.backward()
    assert torch.isfinite(loss)
    assert enc.ksp9_plateau.log_sig_s.grad is not None and enc.ksp9_plateau.logit_pt.grad is not None
    assert enc.world_fallbacks == 0                          # the renders were used, no mask fallback


def test_v92_stage1_plateau_gradients_and_geometric_extra_inputs():
    enc = build(KSP9ObsEncoder, dict(extractor='plateau', world_image='invisible', localizer='comparator'))  # ablation
    pol = _policy(enc, dict(total_train_steps=100))
    pol.train()
    pol.ksp_step.fill_(50)
    loss = pol.compute_loss(_batch(with_world=True))
    loss.backward()
    assert torch.isfinite(loss)
    assert float(enc.ksp9_comp.net[0].weight.grad.abs().sum()) > 0
    # d_w = the fixed world feature width (v9.2 default world_proj; pooled ViT + layout), not the v9.0 d_w = 32
    d_w = enc.ksp9_world.d_out
    assert enc.ksp9_comp.n_extra == 4 and enc.ksp9_comp.net[0].in_features == 5 * d_w + 2 + 4


def test_v92_invisible_falls_back_to_masks_with_warning():
    enc = build(KSP9ObsEncoder, dict(extractor='plateau', world_image='invisible'))
    pol = _policy(enc, dict(total_train_steps=100))
    pol.train()
    pol.ksp_step.fill_(50)
    with pytest.warns(UserWarning):
        loss = pol.compute_loss(_batch(with_masks=True))
    assert torch.isfinite(loss) and enc.world_fallbacks > 0


def test_v92_eval_world_images_and_geometric_stage0_localisation():
    enc = build(KSP9ObsEncoder, dict(extractor='plateau', world_image='invisible'))
    enc.eval()
    prompt, obs = inputs()
    enc.prompt_world = worlds(N_CHUNKS).float() / 255.0
    enc.current_world_img = worlds(B, 1).float() / 255.0
    enc.set_stage(0)
    with torch.no_grad():
        enc.prompt(prompt)
        out, _ = enc(dict(obs))
    assert torch.isfinite(out).all() and enc.world_fallbacks == 0
    tr = enc.trace
    assert np.allclose(tr['pi'].sum(1), 1.0) and enc.compiled_info['K'] >= 2


def test_v92_stage1_geometric_localizer_default_has_no_comparator_or_l_loc():
    """§15.10.2: Stage 1 = L_diff + L_seq + L_static + L_inv; the comparator is frozen and unused, k* / p_t geometric."""
    enc = build(KSP9ObsEncoder, dict(extractor='plateau', world_image='invisible'))
    enc.set_stage(1)                                                 # v9.5: HSMM fixed in Stage 1
    assert enc.geometric_localizer and not any(p.requires_grad for p in enc.ksp9_comp.parameters())
    pol = _policy(enc, dict(total_train_steps=100))
    pol.train()
    pol.ksp_step.fill_(50)
    nobs_batch = _batch(with_world=True)
    loss = pol.compute_loss(nobs_batch)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is None for p in enc.ksp9_comp.parameters())
    names = [n for n, p in pol.named_parameters() if p.requires_grad and p.grad is None]
    assert not names, names[:10]
    enc.set_stage(1)                                                 # warm start path keeps it frozen
    assert not any(p.requires_grad for p in enc.ksp9_comp.parameters())
    enc.eval()
    prompt, obs = inputs()
    enc.prompt_world = worlds(N_CHUNKS).float() / 255.0
    enc.current_world_img = worlds(B, 1).float() / 255.0
    with torch.no_grad():
        enc.prompt(prompt)
        enc(dict(obs))
    tr = enc.trace
    assert tr['p_t'].shape == (B,) and np.allclose(np.floor(tr['p_t'] + 1e-9), tr['k_star'])
    assert tr['static'] is not None and tr['static'].all()           # first call of the episode: no previous chunk
    enc.world_history_stride = 1
    with torch.no_grad():
        enc(dict(obs))                                               # identical world -> still -> plateau vertex
    assert enc.trace['static'].all() and np.allclose(enc.trace['p_t'], np.round(enc.trace['p_t']))


class _RandomShift(torch.nn.Module):
    """Stand-in for BPP's RandomCrop + ColorJitter: a fresh random draw per call (train transform only)."""

    def forward(self, x):
        return x + 0.1 * torch.rand(1, device=x.device, dtype=x.dtype)


def _random_train_transforms(enc):
    """The test encoders are built with Identity transforms, which made both halves of the v9.3 check vacuous
    (deterministic = trivially true, ablation = never different). Give every camera a random TRAIN transform; eval
    stays Identity."""
    vit = enc.obs_encoder.prompt_obs_encoder
    for k in list(vit.key_train_transform_map.keys()):
        vit.key_train_transform_map[k] = _RandomShift()
    return enc


def test_v93_world_branch_is_deterministic_in_train_mode():
    """§15.12.A: the world vectors of the same images are identical across calls in train mode (no crop / jitter);
    world_augment: on (ablation) draws a new augmentation per call."""
    enc = _random_train_transforms(build(KSP9ObsEncoder, dict(extractor='plateau', world_image='invisible')))
    enc.train()
    img = torch.rand(3, 3, 224, 224)
    world = worlds(3).float() / 255.0
    a, pa = enc.world_vectors(img, None, augment=True, world=world)
    b, pb = enc.world_vectors(img, None, augment=True, world=world)
    assert torch.equal(a, b) and torch.equal(pa, pb)
    abl = _random_train_transforms(build(KSP9ObsEncoder, dict(extractor='plateau', world_image='invisible',
                                                              world_augment='on')))
    abl.train()
    c1, _ = abl.world_vectors(img, None, augment=True, world=world)
    c2, _ = abl.world_vectors(img, None, augment=True, world=world)
    assert not torch.equal(c1, c2)
    prompt, _ = inputs()
    prompt['metadata']['ksp9_world'] = worlds(N_CHUNKS)
    pol = _policy(enc, dict(total_train_steps=10))
    pol.train()
    pn = dict(prompt, metadata=dict(ksp9_world=pol.normalize_world(worlds(N_CHUNKS))))
    W1 = enc.compile_prompt(pn, stochastic=True)['W']
    W2 = enc.compile_prompt(pn, stochastic=True)['W']
    assert torch.equal(W1, W2)                                       # sigma0 / chain / L_inv see the same vectors


# ------------------------------------------------------------------------------------------------ v9.4 (§15.13)
def test_v94_world_branch_is_a_frozen_measurement():
    """Own frozen ViT copy + fixed projection: after a Stage 1 step no world-feature parameter has a gradient, the
    event losses reach only the HSMM parameters, and training the content ViT does not move the world vectors."""
    enc = build(KSP9ObsEncoder, dict(extractor='plateau', world_image='invisible'))
    assert enc.world_vit_frozen_copy and enc.ksp9_cfg['world_proj'] == 'fixed'
    assert not any(p.requires_grad for p in enc.ksp9_world_vit.parameters())
    assert not any(True for _ in enc.ksp9_world.parameters())                     # fixed head: no parameters
    pol = _policy(enc, dict(total_train_steps=100, stage1_event_losses='on'))   # v9.4 Stage 1 (event losses on)
    pol.train()
    assert not enc.ksp9_world_vit.training                                        # never in train mode
    pol.ksp_step.fill_(50)
    img = torch.rand(3, 3, 224, 224)
    world = worlds(3).float() / 255.0
    w0, _ = enc.world_vectors(img, None, augment=True, world=world)
    loss = pol.compute_loss(_batch(with_world=True))
    loss.backward()
    assert all(p.grad is None for p in enc.ksp9_world_vit.parameters())
    assert all(p.grad is not None for p in enc.ksp9_plateau.parameters())       # HSMM params do train
    content = enc.obs_encoder.prompt_obs_encoder.key_model_map[enc.world_key]
    with torch.no_grad():
        for p in content.parameters():
            p.add_(0.1 * torch.randn_like(p))                                    # "L_diff moved the content ViT"
    w1, _ = enc.world_vectors(img, None, augment=True, world=world)
    assert torch.equal(w0, w1) and not w1.requires_grad
    # warm start / set_stage(1) turns parameters on: the copy stays frozen
    for p in pol.parameters():
        p.requires_grad_(True)
    enc.set_stage(1)
    assert not any(p.requires_grad for p in enc.ksp9_world_vit.parameters())


def test_v94_checkpoint_without_world_vit_fills_it_from_the_content_vit():
    """v92c Stage 0 checkpoints have no ksp9_world_vit.*: the load hook copies the checkpoint's (frozen) content ViT
    of the world camera - the weights the v92c fixed features were computed with."""
    src = build(KSP9ObsEncoder, dict(extractor='plateau', world_image='invisible'), seed=3)
    sd = {k: v for k, v in src.state_dict().items() if not k.startswith('ksp9_world_vit.')}
    dst = build(KSP9ObsEncoder, dict(extractor='plateau', world_image='invisible'), seed=4)
    res = dst.load_state_dict(sd, strict=True)
    assert not res.missing_keys and 'content ViT' in dst.world_vit_source
    key = f'obs_encoder.prompt_obs_encoder.key_model_map.{dst.world_key}.'
    for k, v in sd.items():
        if k.startswith(key):
            assert torch.equal(dst.state_dict()['ksp9_world_vit.' + k[len(key):]], v)
    dst.load_state_dict(src.state_dict(), strict=True)
    assert dst.world_vit_source == 'checkpoint ksp9_world_vit'



def test_v94_l_diff_never_reaches_the_hsmm_parameters():
    """PI decision: the extractor outputs feeding PE(tau) and the bias are detached; with the event-loss weights at 0
    the HSMM parameters (emission MLP, sigmas, switch logits) get exactly zero gradient from L_diff."""
    enc = build(KSP9ObsEncoder, dict(extractor='plateau', world_image='invisible'))
    pol = _policy(enc, dict(total_train_steps=100, lambda_seq=0.0, lambda_static=0.0, lambda_inv=0.0, lambda_loc=0.0))
    pol.train()
    pol.ksp_step.fill_(50)                                           # diffusion on, beta free
    loss = pol.compute_loss(_batch(with_world=True, static=True))
    loss.backward()
    assert torch.isfinite(loss)
    for name, p in enc.ksp9_plateau.named_parameters():
        assert p.grad is None or float(p.grad.abs().max()) == 0.0, name
    assert enc.ksp9_pe.proj.weight.grad is not None                  # PE itself still trains through L_diff


def test_v94_world_vit_hash():
    enc = build(KSP9ObsEncoder, dict(extractor='plateau', world_image='invisible'), seed=5)
    h = enc.world_vit_hash
    assert isinstance(h, str) and len(h) == 64
    other = build(KSP9ObsEncoder, dict(extractor='plateau', world_image='invisible'), seed=6)
    other.load_state_dict(enc.state_dict(), strict=True)
    assert other.world_vit_hash == h


# ------------------------------------------------------------------------------------------------ §15.13.4 cache
def test_v94_cached_world_equals_online_and_signature_is_checked():
    from ksp9.policy import CachedWorld, signature_digest
    enc = build(KSP9ObsEncoder, dict(extractor='plateau', world_image='invisible', patch_space='proj'))
    enc.eval()
    img = torch.rand(N_CHUNKS, 3, 224, 224)
    world = worlds(N_CHUNKS).float() / 255.0
    W, Wp = enc.world_vectors(img, None, augment=False, world=world)
    assert Wp.shape[-1] == 16                                        # projected patch space
    sig = torch.as_tensor(signature_digest(enc.cache_signature()))
    cw = CachedWorld(W.half(), Wp.half(), sig)
    W2, Wp2 = enc.world_vectors(img, None, augment=False, world=cw)
    assert torch.allclose(W, W2, atol=2e-3) and torch.allclose(Wp, Wp2, atol=2e-2)
    prompt, _ = inputs()
    online = enc.compile_prompt(dict(prompt, metadata=dict(ksp9_world=world)), stochastic=False)
    cached = enc.compile_prompt(dict(prompt, metadata=dict(ksp9_world=cw)), stochastic=False)
    assert torch.allclose(online['W'], cached['W'], atol=2e-3)
    assert online['K'] == cached['K']
    bad = CachedWorld(W.half(), Wp.half(), torch.zeros(32, dtype=torch.uint8))
    with pytest.raises(ValueError):
        enc.world_vectors(img, None, augment=False, world=bad)


def test_profiled_step_keeps_parameter_order_and_ema_steps():
    """The step-time profiler must not register parameters (2850475): a profiled training step leaves named_parameters()
    unchanged, no `_bwd_hook_param` at policy level, the EMA (built before the step, as in BPP) steps without a shape
    error, and remove_profile_hooks() detaches the hook."""
    from diffusers.training_utils import EMAModel
    enc = build(KSP9ObsEncoder)
    pol = _policy(enc, dict(total_train_steps=100))
    names0 = [n for n, _ in pol.named_parameters()]
    ema = EMAModel(pol.parameters())
    pol.train()
    loss = pol.compute_loss(_batch(with_masks=True))         # step 1: profiled (log_due)
    loss.backward()
    assert [n for n, _ in pol.named_parameters()] == names0
    assert '_bwd_hook_param' not in pol._parameters
    ema.step(pol.parameters())
    assert pol.__dict__.get('_prof_state') is not None        # the profiler did arm its backward hook
    pol.remove_profile_hooks()
    assert '_prof_state' not in pol.__dict__



# ------------------------------------------------------------------------------------------------ v9.5 (§15.15)
def test_v95_stage1_hsmm_fixed_and_loss_is_l_diff_only():
    """HSMM parameters keep their Stage 0 values through a Stage 1 optimizer step and get no gradient; the event
    losses are zero; the diagnostics are still logged."""
    enc = build(KSP9ObsEncoder, dict(extractor='plateau', world_image='invisible'))
    pol = _policy(enc, dict(total_train_steps=100))
    for p in pol.parameters():                                       # as warm_start_stage1
        p.requires_grad_(True)
    enc.set_stage(1)
    assert not any(p.requires_grad for p in enc.ksp9_plateau.parameters())
    before = {k: v.clone() for k, v in enc.ksp9_plateau.state_dict().items()}
    pol.train()
    pol.ksp_step.fill_(50)
    records = []
    pol._log = records.append
    opt = torch.optim.AdamW([p for p in pol.parameters() if p.requires_grad], lr=1e-2)
    loss = pol.compute_loss(_batch(with_world=True, static=True))
    loss.backward()
    opt.step()
    assert all(p.grad is None for p in enc.ksp9_plateau.parameters())
    assert all(torch.equal(before[k], v) for k, v in enc.ksp9_plateau.state_dict().items())
    rec = records[-1] if records else {}
    assert rec.get('l_seq', 0.0) == 0.0 and rec.get('l_inv', 0.0) == 0.0 and rec.get('l_static', 0.0) == 0.0
    assert rec.get('w_diff') == 1.0
    on = build(KSP9ObsEncoder, dict(extractor='plateau', world_image='invisible', hsmm_trainable_stage1='on'))
    on.set_stage(1)
    assert all(p.requires_grad for p in on.ksp9_plateau.parameters())           # P2 ablation
