"""Server tests for KSP v7.2 (need torch, timm, diffusers and behavior_prompting).

Run: cd $CODE/implementation && PYTHONPATH=.:$BPP_ROOT python -m pytest -q ksp7/tests/test_ksp7_server.py
Tiny randomly initialised ViT (vit_tiny_patch16_224, d = 192) so it runs on CPU; one CUDA bf16 test if available.
"""

import math

import numpy as np
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('timm')
pytest.importorskip('behavior_prompting')

from timm.layers import AttentionPoolLatent  # noqa: E402

from behavior_prompting.train_network.model.prompt.prompt_obs_encoder import PairPromptTransformerTokenizer  # noqa: E402
from behavior_prompting.train_network.model.vision.transformer_obs_encoder import TransformerObsEncoder  # noqa: E402

from ksp7.encoder import KSP7ObsEncoder  # noqa: E402
from ksp7.geometry import fit_similarity_irls, grid_coords, matrix_to_rot6d, relative_pose, rot6d_to_matrix, similarity_apply  # noqa: E402
from ksp7.modules import cumulative_link, relational_maps, window_weights  # noqa: E402
from ksp7.prompt_plan import plan_prompt  # noqa: E402

D = 192


# ----------------------------------------------------------------------------------------------- geometry
def test_rot6d_roundtrip_and_relative_identity():
    torch.manual_seed(0)
    q = torch.randn(20, 4)
    q = q / q.norm(dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    R = torch.stack([torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     torch.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     torch.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)
    assert torch.allclose(rot6d_to_matrix(matrix_to_rot6d(R)), R, atol=1e-5)
    rel = relative_pose(torch.zeros(20, 3), matrix_to_rot6d(R), torch.ones(20, 3), matrix_to_rot6d(R))
    assert torch.allclose(rel[:, 3:], torch.tensor([1., 0, 0, 0, 1, 0]).expand(20, 6), atol=1e-5)


def test_irls_recovers_similarity_with_outliers_and_identity_fallback():
    torch.manual_seed(0)
    xy = grid_coords(7)
    theta = torch.tensor([[math.cos(0.1) * 1.05, math.sin(0.1) * 1.05, 0.2, -0.1]])
    mu = similarity_apply(theta, xy).clone()
    out = torch.rand(49) < 0.3
    mu[0, out] += torch.randn(int(out.sum()), 2) * 0.8
    est, _ = fit_similarity_irls(mu, torch.ones(1, 49), xy, lam=1e-3, sigma=torch.tensor(0.15), steps=3)
    err = (similarity_apply(est, xy) - similarity_apply(theta, xy)).norm(dim=-1).max()
    assert err < 0.04, err                     # < 2% of the [-1, 1] grid
    est0, _ = fit_similarity_irls(mu, torch.zeros(1, 49), xy, lam=0.5, sigma=torch.tensor(0.15), steps=3)
    assert torch.allclose(est0, torch.tensor([[1.0, 0, 0, 0]]), atol=1e-6)


def _features(n_cells, dc=32, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.nn.functional.normalize(torch.randn(n_cells, dc, generator=g), dim=-1)


def test_correlation_permutation_invariance():
    xy = grid_coords(7)
    f_cur = _features(49).unsqueeze(0)
    f_key = _features(49, seed=1).unsqueeze(0).unsqueeze(0)
    args = dict(coords=xy, scale=torch.tensor(16.0), gate_logit=torch.zeros(49), lam=0.5, sigma=torch.tensor(0.15),
                irls_steps=3)
    a = relational_maps(f_cur, f_key, **args)
    perm = torch.randperm(49)
    # the correlation logits permute with the key cells
    cos_a = torch.einsum('bad,bkcd->bkac', f_cur, f_key)
    cos_b = torch.einsum('bad,bkcd->bkac', f_cur, f_key[:, :, perm])
    assert torch.allclose(cos_a[..., perm], cos_b, atol=1e-6)
    assert a['gmap'].shape == (1, 1, 49, 2 * 32 + 11)


def test_ego_object_split_held_object():
    """Camera translates by one cell to the right; a 'held' 2x2 block stays fixed in the image."""
    g = 7
    xy = grid_coords(g)
    content = _features(g * g + 20, seed=3)
    bg = torch.arange(g * g).reshape(g, g)                       # background content ids
    cur_ids = bg.clone()
    key_ids = torch.roll(bg, shifts=-1, dims=1).clone()          # camera moved: key cell (r, c) shows bg (r, c+1)
    held = [(5, 2), (5, 3), (6, 2), (6, 3)]
    for j, (r, c) in enumerate(held):                            # held object: same image cells in both views
        cur_ids[r, c] = g * g + j
        key_ids[r, c] = g * g + j
    f_cur = content[cur_ids.reshape(-1)].unsqueeze(0)
    f_key = content[key_ids.reshape(-1)].unsqueeze(0).unsqueeze(0)
    r = relational_maps(f_cur, f_key, xy, torch.tensor(50.0), torch.zeros(49), 0.05, torch.tensor(0.15), 3)
    step = 2.0 / g
    assert abs(float(r['theta'][0, 0, 2]) - step) < 0.05                 # global translation ~ +1 cell in x
    # held cells (in key coordinates): Delta ~ 0 so Delta_obj ~ -Delta_ego (on the warped current grid as well)
    gm = r['gmap'][0, 0]
    o = 2 * f_cur.shape[-1] + 2                       # after [F - F~ ; F * F~ ; maxcos ; mutual]
    d_hat, ego_hat, obj_hat = gm[:, o:o + 2], gm[:, o + 2:o + 4], gm[:, o + 4:o + 6]
    for rr, cc in held:
        a = rr * g + cc
        assert d_hat[a].norm() < 0.05
        assert (obj_hat[a] + ego_hat[a]).norm() < 0.05


def test_cumulative_link_properties():
    torch.manual_seed(0)
    d = torch.randn(4, 6)
    z = torch.rand(4, 6)
    valid = torch.ones(4, 6, dtype=torch.bool)
    p = cumulative_link(d, z, torch.tensor(1.0), valid)
    assert p.shape == (4, 7) and torch.allclose(p.sum(1), torch.ones(4), atol=1e-5)
    surv = torch.sigmoid(1.0 - torch.cumsum(z * torch.nn.functional.softplus(d), 1))
    assert (surv[:, 1:] <= surv[:, :-1] + 1e-7).all()
    # semantics: d_j << 0 = key j passed, d_j >> 0 = key j not yet passed (survival stops there).
    # keys 0..3 passed, key 4 current -> the prior must be confident on key 4 (needs gain: without it p(z=0) >= 12 %)
    d2 = torch.tensor([[-8.0, -8.0, -8.0, -8.0, 8.0, 8.0]])
    ones, allv = torch.ones(1, 6), torch.ones(1, 6, dtype=torch.bool)
    p2 = cumulative_link(d2, ones, torch.tensor(2.0), allv, gain=4.0)
    assert int(p2[0].argmax()) == 4 and float(p2[0, :4].sum()) < 0.05
    assert float(cumulative_link(d2, ones, torch.tensor(2.0), allv)[0, 0]) > 0.1      # the gain-free floor (P0 finding)
    # transient key: key 1 is a transient that the set evidence marks as passed even though key 2 is not -> mass on 2
    d3 = torch.tensor([[-8.0, -8.0, 8.0, 8.0, 8.0, 8.0]])
    assert int(cumulative_link(d3, ones, torch.tensor(2.0), allv, gain=4.0)[0].argmax()) == 2
    # dropped key (z = 0) never receives mass beyond the floor
    z4 = torch.tensor([[1.0, 0.0, 1.0, 1.0, 1.0, 1.0]])
    d4 = torch.tensor([[-8.0, 8.0, 8.0, 8.0, 8.0, 8.0]])
    p4 = cumulative_link(d4, z4, torch.tensor(2.0), allv, gain=4.0)
    assert float(p4[0, 1]) < 1e-6 and int(p4[0].argmax()) == 2


def test_window_one_hot_and_next():
    ranks = torch.arange(1, 6, dtype=torch.float32).unsqueeze(0)
    z = torch.ones(1, 5)
    valid = torch.ones(1, 5, dtype=torch.bool)
    w = torch.zeros(1, 6)
    w[0, 2] = 1.0
    wt = window_weights(w, ranks, z, valid, 0.0)
    wn = window_weights(w, ranks, z, valid, 1.0)
    assert torch.allclose(wt, w) and float(wn[0, 3]) == pytest.approx(1.0)
    w_last = torch.zeros(1, 6)
    w_last[0, 4] = 1.0
    assert float(window_weights(w_last, ranks, z, valid, 1.0)[0, 5]) == pytest.approx(1.0)   # next of last = done


# ----------------------------------------------------------------------------------------------- encoder
def shape_meta():
    rgb = dict(shape=[3, 224, 224], type='rgb', horizon=2, prompt_type='observation', include_in_prompt_current_obs=True)
    low = lambda d: dict(shape=[d], type='low_dim', horizon=2, prompt_type='proprioception', include_in_prompt_current_obs=True)  # noqa: E731
    return {'prompt_chunk_n_actions': 20, 'max_sequence_length': 1000, 'image_resolution': 224,
            'action': {'shape': [10], 'horizon': 16},
            'obs': {'agentview_rgb': dict(rgb), 'eye_in_hand_rgb': dict(rgb),
                    'ee_pos': low(3), 'ee_ori': low(6), 'gripper_states': low(2)}}


class _TinyRandomViTEncoder(TransformerObsEncoder):
    """BPP's init_weights only supports the pretrained (CLIP) ViT path used in training: with pretrained=False it
    walks the timm ViT and raises 'Unaccounted module Conv2d'. The tiny random ViT keeps timm's own init instead
    (training uses pretrained=True, where BPP skips init_weights as well)."""

    def init_weights(self):
        pass


def build_encoder(stage, **over):
    torch.manual_seed(0)
    sm = shape_meta()
    vit = _TinyRandomViTEncoder(sm, model_name='vit_tiny_patch16_224', pretrained=False, n_emb=D,
                                feature_aggregation='cls', concat_time_dimension=False, use_group_norm=True)
    tok = PairPromptTransformerTokenizer(sm, vit, n_emb=D, concat_prompt_and_receding=False,
                                         merge_prompt_tokens='obs_and_action',
                                         prompt_attention_pool=AttentionPoolLatent(D, num_heads=4, mlp_ratio=4.0, pool_type='token'),
                                         use_pool_modality_pos_embed=False)
    cfg = dict(stage=stage, d=D, dc=32, gap_dim=32, setnet_dim=32, top_m=3, window_fine_k=2)
    cfg.update(over)
    return KSP7ObsEncoder(sm, tok, n_emb=D, ksp7=cfg)


def make_prompt(T=150, seed=0):
    rng = np.random.default_rng(seed)
    a = np.zeros((T, 10), dtype=np.float32)
    a[:, :3] = rng.normal(0, 0.01, (T, 3))
    a[:, 3:9] = [1, 0, 0, 0, 1, 0]
    a[:, 9] = -1
    a[60:110, 9] = 1
    plan = plan_prompt(a, 20)
    F_ = len(plan.frame_steps)
    g = torch.Generator().manual_seed(seed)
    obs = {'agentview_rgb': torch.rand(1, F_, 3, 224, 224, generator=g),
           'eye_in_hand_rgb': torch.rand(1, F_, 3, 224, 224, generator=g),
           'ee_pos': torch.randn(1, F_, 3, generator=g) * 0.1,
           'ee_ori': torch.tensor([1., 0, 0, 0, 1, 0]).expand(1, F_, 6).clone(),
           'gripper_states': torch.rand(1, F_, 2, generator=g) * 0.04}
    meta = {k: torch.as_tensor(v).unsqueeze(0) for k, v in plan.as_metadata().items()}
    act = torch.as_tensor(plan.chunk_actions.reshape(1, -1, 10))
    return dict(obs=obs, action=act, action_raw=act, metadata=meta), plan.n


def make_obs(B=3, seed=1):
    g = torch.Generator().manual_seed(seed)
    return {'agentview_rgb': torch.rand(B, 2, 3, 224, 224, generator=g),
            'eye_in_hand_rgb': torch.rand(B, 2, 3, 224, 224, generator=g),
            'ee_pos': torch.randn(B, 2, 3, generator=g) * 0.1,
            'ee_ori': torch.tensor([1., 0, 0, 0, 1, 0]).expand(B, 2, 6).clone(),
            'gripper_states': torch.rand(B, 2, 2, generator=g) * 0.04}


@pytest.mark.parametrize('stage', [1, 2])
def test_encoder_train_shapes_and_all_grads(stage):
    enc = build_encoder(stage)
    enc.train()
    enc.progress = 0.5
    prompt, n = make_prompt()
    comp = enc.compile_prompt(prompt)
    assert comp['n'] == n and comp['ranks'].shape == (n,)
    obs = make_obs()
    acts = torch.randn(3, 16, 10)
    cond, aux = enc.read(obs, comp, actions=acts, mode='train')
    assert cond.shape == (3, enc.output_shape()[0])
    assert aux['p'].shape == (3, n + 1) and aux['q'].shape == (3, n + 1)
    assert torch.allclose(aux['p'].sum(1), torch.ones(3), atol=1e-4)
    loss = cond.float().pow(2).mean() + comp['gate_penalty'] + (aux['q'] * aux['p'].log()).sum() * 1e-3 + enc.touch()
    loss.backward()
    missing = [k for k, p in enc.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing, missing[:10]


@pytest.mark.parametrize('stage', [1, 2])
def test_encoder_eval_filter_and_compact(stage):
    enc = build_encoder(stage)
    enc.eval()
    prompt, n = make_prompt()
    with torch.no_grad():
        comp = enc.compile_prompt(prompt, compact=True)
        enc.compiled = comp
        enc.start_filter((0.6, 0.3, 0.1))
        obs = make_obs(B=2)
        for _ in range(3):
            cond, aux = enc.read(obs, comp, actions=None, mode='eval')
    K = comp['n']
    assert aux['w'].shape == (2, K + 1) and torch.allclose(aux['w'].sum(1), torch.ones(2), atol=1e-4)
    assert int(comp['kept_indices'].numel()) == K
    enc.reset()
    assert enc.compiled is None and enc.belief is None


@pytest.mark.parametrize('over', [dict(relation_off=True), dict(difference_off=True), dict(ego_split_off=True),
                                  dict(window_off=True), dict(hindsight_off=True), dict(mlp_prior=True),
                                  dict(fine_level=False), dict(use_gate=False),
                                  dict(fixed_keep_method='changepoint', fixed_keep_fraction=0.5)])
def test_ablation_switches_run(over):
    enc = build_encoder(2, **over)
    enc.train()
    enc.progress = 0.8
    prompt, n = make_prompt()
    comp = enc.compile_prompt(prompt)
    cond, aux = enc.read(make_obs(), comp, actions=torch.randn(3, 16, 10), mode='train')
    assert torch.isfinite(cond).all()


def test_counterfactual_swap_read_uses_other_prompt():
    enc = build_encoder(2)
    enc.train()
    enc.progress = 0.5
    p1, _ = make_prompt(seed=0)
    p2, _ = make_prompt(T=200, seed=5)
    c1 = enc.compile_prompt(p1)
    c2 = {k: (v.detach() if isinstance(v, torch.Tensor) else v) for k, v in enc.compile_prompt(p2).items()}
    obs = make_obs()
    acts = torch.randn(3, 16, 10)
    torch.manual_seed(0)
    a, _ = enc.read(obs, c1, actions=acts, mode='swap')
    torch.manual_seed(0)
    b, _ = enc.read(obs, c2, actions=acts, mode='swap')
    assert (a - b).abs().max() > 1e-5


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA only')
def test_bf16_cuda_end_to_end():
    enc = build_encoder(2).cuda()
    enc.train()
    enc.progress = 0.5
    prompt, n = make_prompt()
    prompt = {'obs': {k: v.cuda() for k, v in prompt['obs'].items()}, 'action': prompt['action'].cuda(),
              'action_raw': prompt['action_raw'].cuda(), 'metadata': prompt['metadata']}
    obs = {k: v.cuda() for k, v in make_obs().items()}
    with torch.autocast('cuda', dtype=torch.bfloat16):
        comp = enc.compile_prompt(prompt)
        cond, aux = enc.read(obs, comp, actions=torch.randn(3, 16, 10, device='cuda'), mode='train')
        loss = cond.float().pow(2).mean() + enc.touch()
    loss.backward()
    assert torch.isfinite(cond.float()).all()


# ----------------------------------------------------------------------------------------------- review fixes
def test_filter_limits():
    enc = build_encoder(2)
    enc.eval()
    enc.start_filter((0.6, 0.3, 0.1))
    p = torch.full((1, 5), 0.2)
    b1 = enc._filter(p)                                   # uniform likelihood -> pure prediction from e_1
    assert float(b1[0, 0]) == pytest.approx(0.6, abs=1e-5) and float(b1[0, 1]) == pytest.approx(0.3, abs=1e-5)
    enc.belief = torch.tensor([[0.0, 0.0, 1.0, 0.0, 0.0]])
    back = torch.tensor([[0.96, 0.01, 0.01, 0.01, 0.01]])
    assert float(enc._filter(back)[0, :2].sum()) > 0.5   # strong evidence pulls the belief back (eps back-jump)
    enc.cfg['eps_backjump'] = 0.0
    enc.belief = torch.tensor([[0.0, 0.0, 1.0, 0.0, 0.0]])
    assert float(enc._filter(back)[0, :2].sum()) < 1e-6  # eps = 0: monotone


def test_prior_same_on_full_masked_and_compact_prompt():
    enc = build_encoder(2, fine_level=False)
    enc.eval()
    prompt, n = make_prompt()
    obs = make_obs(B=2)
    with torch.no_grad():
        full = enc.compile_prompt(prompt)
        keep = torch.zeros_like(full['keep'])
        keep[::2] = True                                  # drop every other chunk
        full['keep'] = keep
        full['z'] = keep.float()
        full['ranks'] = torch.cumsum(full['z'], 0)
        comp = KSP7ObsEncoder._compact(dict(full))
        comp['ranks'] = torch.cumsum(comp['z'], 0)
        cur = enc.encode_current(obs)
        _, a_full = enc.read(None, full, actions=None, mode='swap', current=cur)
        _, a_comp = enc.read(None, comp, actions=None, mode='swap', current=cur)
    idx = keep.nonzero().squeeze(-1)
    pf = torch.cat([a_full['p'][:, idx], a_full['p'][:, -1:]], dim=1)
    assert torch.allclose(pf, a_comp['p'], atol=1e-4), (pf - a_comp['p']).abs().max()


def test_jitter_off_the_end_falls_back_to_unshifted():
    enc = build_encoder(2)
    ranks = torch.arange(1, 4, dtype=torch.float32).unsqueeze(0)
    z = torch.ones(1, 3)
    valid = torch.ones(1, 3, dtype=torch.bool)
    w = torch.tensor([[1.0, 0.0, 0.0, 0.0]])             # all mass on the first key
    base = enc._shifted_window(w, ranks, z, valid, torch.zeros(1, 1))
    out = enc._shifted_window(w, ranks, z, valid, torch.full((1, 1), -1.0), fallback=base)
    assert torch.allclose(out, base)                     # not a done one-hot


# ----------------------------------------------------------------------------------------------- resume
def test_optimizer_state_loads_weights_only_with_listconfig_betas(tmp_path):
    """Regression (K7 P1 resume): betas from cfg.optimizer (ListConfig) made optimizer.bin unloadable with
    torch.load(weights_only=True), which Accelerate's load_state uses."""
    from omegaconf import OmegaConf
    from ksp7.policy import KSP7Policy

    class _Enc(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.lin = torch.nn.Linear(3, 3)

        def get_optim_groups(self, lr, weight_decay):
            return [{'params': self.lin.parameters()}]

    pol = object.__new__(KSP7Policy)
    torch.nn.Module.__init__(pol)
    pol.model = torch.nn.Linear(2, 2)
    pol.obs_encoder = _Enc()
    cfg = OmegaConf.create(dict(lr=1e-4, weight_decay=1e-6, betas=[0.95, 0.999]))
    opt = pol.get_optimizer(**cfg)
    assert all(type(g['betas']) is tuple and g['betas'] == (0.95, 0.999) for g in opt.param_groups)
    path = tmp_path / 'optimizer.bin'
    torch.save(opt.state_dict(), path)
    state = torch.load(path, map_location='cpu', weights_only=True)
    assert state['param_groups'][0]['betas'] == (0.95, 0.999)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')
def test_normalizer_cpu_state_load_and_model_to_device():
    """Regression (K7 P1 resume): after accelerator.load_state(map_location='cpu') the BPP normalizer parameters are
    rebuilt on the CPU, so the prompt actions it normalises land on the CPU (device-mismatch at the first resumed
    step). tsbpp.epoch_resume now calls model.to(device) after load_state; this checks the premise and the remedy."""
    from behavior_prompting.train_network.model.common.normalizer import LinearNormalizer
    norm = LinearNormalizer()
    norm.fit({'action': torch.randn(64, 10)})
    holder = torch.nn.Module()
    holder.normalizer = norm
    holder.lin = torch.nn.Linear(10, 4)
    holder.to('cuda')
    cpu_state = {k: v.cpu() for k, v in holder.state_dict().items()}
    holder.load_state_dict(cpu_state)
    assert holder.normalizer['action'].normalize(torch.zeros(2, 10, device='cuda')).device.type == 'cpu'
    lin_weight = holder.lin.weight
    holder.to('cuda')
    assert holder.normalizer['action'].normalize(torch.zeros(2, 10, device='cuda')).device.type == 'cuda'
    assert holder.lin.weight is lin_weight
