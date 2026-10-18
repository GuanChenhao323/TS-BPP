"""Server tests for KSP v7.2/v7.3 (need torch, timm, diffusers and behavior_prompting).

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
    assert a['gmap'].shape == (1, 1, 49, 2 * 32 + 15)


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
    cfg = dict(stage=stage, d=D, dc=32, gap_dim=32, setnet_dim=32, top_m=3, window_fine_k=2, cfg_version='v7.7')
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
@pytest.mark.parametrize('gate_mode', ['softtopk', 'hc'])
def test_encoder_train_shapes_and_all_grads(stage, gate_mode):
    enc = build_encoder(stage, gate_mode=gate_mode)
    enc.train()
    enc.progress = 0.5
    enc._topk_rho = 0.5                                   # v7.7: post-unlock state (budget active)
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
    loss = loss + enc.rec_loss(comp)[1]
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
                                  dict(fixed_keep_method='changepoint', fixed_keep_fraction=0.5),
                                  dict(reader_bias=False), dict(scaffold=False), dict(done_from_last=False),
                                  dict(static_layer=False, irls_normalize=False),
                                  dict(reader_bias=False, done_from_last=False),
                                  dict(prop_gap=False), dict(prop_gap_tokens=False), dict(gap_dropout=0.5),
                                  dict(vel_dropout=0.5), dict(static_from_prompt=False), dict(gap_frame='ee'),
                                  dict(scaffold=True), dict(scaffold=True, scaffold_gp=False), dict(goal_unbiased=True),
                                  dict(nec_detach_gap=True), dict(ego_prev=False), dict(vel_dropout=0.0)])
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


# ----------------------------------------------------------------------------------------------- v7.3
def _shifted_scene(g=7, held_rows=(5, 6)):
    """Camera translates one cell to the right; the bottom rows (gripper / held object) are identical in both views."""
    content = _features(g * g + 2 * g, seed=3)
    bg = torch.arange(g * g).reshape(g, g)
    cur_ids = bg.clone()
    key_ids = torch.roll(bg, shifts=-1, dims=1).clone()
    j = 0
    for r in held_rows:
        for c in range(g):
            cur_ids[r, c] = g * g + j
            key_ids[r, c] = g * g + j
            j += 1
    f_cur = content[cur_ids.reshape(-1)].unsqueeze(0)
    f_key = content[key_ids.reshape(-1)].unsqueeze(0).unsqueeze(0)
    return f_cur, f_key


def test_three_layer_split_attached_rows():
    g = 7
    xy = grid_coords(g)
    f_cur, f_key = _shifted_scene(g)
    static = torch.zeros(g, g)
    static[5:] = 1.0
    r = relational_maps(f_cur, f_key, xy, torch.tensor(50.0), torch.zeros(49), 2.0, torch.tensor(0.15), 3,
                        static=static.reshape(-1))
    step = 2.0 / g
    assert abs(float(r['theta'][0, 0, 2]) - step) < 0.05            # ego = the background translation
    assert float(r['e_att'][0, 0]) < 1e-3                            # attached cells do not move
    assert float(r['e_ego'][0, 0]) > 0.02                            # the camera motion is now ego, not object
    layers = r['gmap'][0, 0, :, -4:-1]                               # warped [r_att, r_ego, r_ind] (then m_loc)
    bottom = torch.arange(5 * g, 7 * g)
    assert float(layers[bottom, 0].mean()) > 0.8
    assert float(layers[:4 * g, 1].mean()) > 0.5


def test_irls_weight_normalisation_removes_tikhonov_dominance():
    """P1 finding: with raw association weights of small total mass the Tikhonov term pulled theta to identity."""
    g = 7
    xy = grid_coords(g)
    f_cur, f_key = _shifted_scene(g, held_rows=())
    step = 2.0 / g
    kw = dict(coords=xy, scale=torch.tensor(50.0), sigma=torch.tensor(0.15), irls_steps=3)
    a = relational_maps(f_cur, f_key, gate_logit=torch.zeros(49), lam=2.0, **kw)
    b = relational_maps(f_cur, f_key, gate_logit=torch.full((49,), -6.0), lam=2.0, **kw)
    assert torch.allclose(a['theta'], b['theta'], atol=1e-4)          # invariant to the global weight scale
    assert abs(float(a['theta'][0, 0, 2]) - step) < 0.05
    c = relational_maps(f_cur, f_key, gate_logit=torch.full((49,), -6.0), lam=0.5, normalize_weights=False, **kw)
    assert abs(float(c['theta'][0, 0, 2])) < 0.3 * step               # v7.2 behaviour: identity wins


def test_biased_composer_bias_rows():
    from ksp7.modules import BiasedComposer
    rows = dict(act=slice(10, 12), next=slice(12, 14))
    M, group, nq = 2, 3, 16
    w_act = torch.tensor([[0.0, 1.0, 0.0]])          # key 1
    w_next = torch.tensor([[0.0, 0.0, 1.0]])         # DONE
    bias = BiasedComposer.build_bias(w_act, w_next, rows, nq, M, group, tau=1.0)
    L = nq + (M + 1) * group
    assert bias.shape == (1, L, L)
    key1 = slice(nq + group, nq + 2 * group)
    key0 = slice(nq, nq + group)
    done = slice(nq + 2 * group, L)
    assert float(bias[0, 10, key1].max()) == pytest.approx(0.0, abs=1e-5)
    assert float(bias[0, 10, key0].max()) < -10 and float(bias[0, 10, done].max()) < -10
    assert float(bias[0, 12, done].max()) == pytest.approx(0.0, abs=1e-5)
    assert float(bias[0, 10, :10].max()) <= -1e3 and float(bias[0, 10, 10]) == 0.0      # act slots read only keys
    assert float(bias[0, 0, key1].max()) > float(bias[0, 0, key0].max())               # current rows: biased too
    assert float(bias[0, nq, :].abs().max()) == 0.0                                    # memory rows unbiased


def _read_with_window(enc, comp, obs, w):
    orig = enc._window_source

    def forced(p, q, mode, ranks, z, valid):
        ww = w.expand(p.shape[0], -1).to(p.dtype)
        return ww, ww, enc._shifted_window(ww, ranks, z, valid, torch.ones(ww.shape[0], 1))
    enc._window_source = forced
    try:
        return enc.read(obs, comp, actions=None, mode='swap')
    finally:
        enc._window_source = orig


@pytest.mark.parametrize('stage', [1, 2])
def test_read_depends_on_window_and_done_on_prompt(stage):
    enc = build_encoder(stage)
    enc.eval()
    p1, n = make_prompt()
    p2, _ = make_prompt(T=200, seed=7)
    obs = make_obs(B=2)
    with torch.no_grad():
        c1 = enc.compile_prompt(p1, compact=True)
        c2 = enc.compile_prompt(p2, compact=True)
        K = c1['n']
        e0 = torch.zeros(1, K + 1)
        e0[0, 0] = 1.0
        eK = torch.zeros(1, K + 1)
        eK[0, K - 1] = 1.0
        done = torch.zeros(1, K + 1)
        done[0, K] = 1.0
        a, _ = _read_with_window(enc, c1, obs, e0)
        b, _ = _read_with_window(enc, c1, obs, eK)
        assert (a - b).abs().max() > 1e-5                             # the read follows the window
        done2 = torch.zeros(1, c2['n'] + 1)
        done2[0, -1] = 1.0
        d1, _ = _read_with_window(enc, c1, obs, done)
        d2, _ = _read_with_window(enc, c2, obs, done2)
        assert (d1 - d2).abs().max() > 1e-5                           # (ii) DONE read is the prompt's last key


def test_posterior_done_mask():
    enc = build_encoder(2)
    enc.train()
    enc.progress = 0.2
    prompt, n = make_prompt()
    comp = enc.compile_prompt(prompt)
    ok = torch.tensor([False, True, False])
    _, aux = enc.read(make_obs(), comp, actions=torch.randn(3, 16, 10), mode='train', done_ok=ok)
    assert float(aux['q'][0, -1]) < 1e-6 and float(aux['q'][2, -1]) < 1e-6
    assert torch.allclose(aux['q'].sum(1), torch.ones(3), atol=1e-4)


def test_scaffold_train_vs_eval_and_necessity_feature():
    enc = build_encoder(2, scaffold=True)
    prompt, n = make_prompt()
    obs = make_obs(B=2)
    enc.train()
    enc.progress = 0.0                                                # p_drop = 0
    comp = enc.compile_prompt(prompt)
    cond, aux = enc.read(obs, comp, actions=torch.randn(2, 16, 10), mode='train')
    assert aux['nec_feat'].shape == (2, D) and torch.isfinite(enc.necessity_logit(aux['nec_feat'])).all()
    enc.eval()
    with torch.no_grad():
        cc = enc.compile_prompt(prompt, compact=True)
        s1 = enc.scaffold(enc.encode_current(obs)[0], (cc['s']), torch.ones(cc['n'], dtype=torch.bool), 0.0, False)
    assert torch.allclose(s1, enc.scaffold.null.unsqueeze(0).expand(2, -1, -1))   # inference: null tokens only


def test_static_map_ema_moves_toward_still_cells():
    enc = build_encoder(2)
    enc.train()
    enc.progress = 0.3
    before = enc.static_map.clone()
    prompt, n = make_prompt()
    comp = enc.compile_prompt(prompt)
    enc.read(make_obs(), comp, actions=torch.randn(3, 16, 10), mode='train')
    assert not torch.allclose(before, enc.static_map)
    assert float(enc.static_map.min()) >= 0.0 and float(enc.static_map.max()) <= 1.0


# ---------------------------------------------------------------------------------------- v7.3 policy helpers
def _bare_policy(**cfg_over):
    from ksp7.policy import DEFAULT_TRAIN7, KSP7Policy
    pol = object.__new__(KSP7Policy)
    torch.nn.Module.__init__(pol)
    cfg = dict(DEFAULT_TRAIN7)
    cfg.update(cfg_over)
    pol.ksp7_train_cfg = cfg
    pol.register_buffer('use_s', torch.zeros((), dtype=torch.float64))
    pol.register_buffer('use_unlock', torch.full((), -1.0, dtype=torch.float64))
    pol._cf_bank, pol._cf_cache = {}, None
    pol._hard_neg = {'A': ['B', 'C']}
    pol._rng, pol._cf_stats = None, dict(swaps=0, hard=0)
    return pol


def test_monotone_and_rate_terms():
    from ksp7.policy import KSP7Policy
    er = torch.tensor([1.0, 2.0, 1.5, 4.0])
    ep = torch.tensor([0, 0, 0, 1])
    t = torch.tensor([0.0, 20.0, 40.0, 0.0])
    mono, rate = KSP7Policy._monotone(er, ep, t, 20.0)
    assert float(mono) == pytest.approx(0.5 / 3, abs=1e-6)          # only (t=20 -> t=40) goes backwards by 0.5
    er2 = torch.tensor([1.0, 6.0, 6.0, 4.0])                          # +5 keys in one second: cap = 2
    _, rate2 = KSP7Policy._monotone(er2, ep, t, 20.0)
    assert float(rate2) > 0.9


def test_flat_start_prefers_clock_consistent_posterior():
    pol = _bare_policy()
    ranks = torch.arange(1, 6, dtype=torch.float32)
    valid = torch.ones(5, dtype=torch.bool)
    t = torch.tensor([0.0, 100.0])
    T = torch.tensor([100.0, 100.0])
    good = torch.zeros(2, 6)
    good[0, 0] = 1.0                                                  # start -> first key
    good[1, 4] = 1.0                                                  # end -> last key
    bad = torch.zeros(2, 6)
    bad[:, 5] = 1.0                                                   # DONE everywhere (the P1 collapse)
    lg = pol._flat_start(good, good, ranks, valid, t, T, 0.0)
    lb = pol._flat_start(bad, bad, ranks, valid, t, T, 0.0)
    assert float(lg) < float(lb)


def test_adaptive_unlock_and_deadline():
    pol = _bare_policy(use_ema=2, cf_every=2, hard_frac=1.0, use_threshold=0.05)   # alpha = 1
    assert pol._compression(0.05) == (0.0, False)
    pol._update_use(0.01, 1.0, True, 0.15)
    assert float(pol.use_unlock) < 0
    pol._update_use(0.2, 1.0, True, 0.25)
    assert float(pol.use_unlock) == pytest.approx(0.25)
    shift, unlocked = pol._compression(0.3)
    assert unlocked and shift == pytest.approx(0.15)
    pol2 = _bare_policy()
    shift, unlocked = pol2._compression(0.45)                         # never used by 0.4T -> unlock at the deadline
    assert unlocked and shift == pytest.approx(0.3) and float(pol2.use_unlock) == pytest.approx(0.4)


def _bank_stub(pol):
    # v7.4: _swap_prompt compiles the raw bank entry with the encoder's camera keys (_bank_load); this test checks only
    # WHICH entry is chosen, so the bare policy gets a camera-key stub and an identity loader
    import types
    pol.obs_encoder = types.SimpleNamespace(rgb_keys=['agentview_rgb', 'eye_in_hand_rgb'])
    pol._bank_load = lambda entry, rgb: entry
    return pol


def test_swap_prompt_prefers_cached_hard_negatives():
    pol = _bank_stub(_bare_policy(hard_frac=1.0))
    pol._cf_bank = {'A': {'id': 'A'}, 'B': {'id': 'B'}, 'D': {'id': 'D'}}
    picks = {pol._swap_prompt('A')[0]['id'] for _ in range(20)}
    assert picks == {'B'} and pol._swap_prompt('A')[1] is True        # C not cached, D not a neighbour
    pol0 = _bank_stub(_bare_policy(hard_frac=0.0))
    pol0._cf_bank = dict(pol._cf_bank)
    picks0 = {pol0._swap_prompt('A')[0]['id'] for _ in range(50)}
    assert 'A' not in picks0 and picks0 <= {'B', 'D'}


def test_raw_bank_roundtrip_uint8():
    from ksp7.policy import KSP7Policy
    rgb = torch.rand(1, 5, 3, 8, 8)
    prompt = dict(obs={'agentview_rgb': rgb, 'ee_pos': torch.randn(1, 5, 3)}, action=torch.randn(1, 40, 10),
                  metadata={'ksp7_n': torch.tensor([[2]])})
    e = KSP7Policy._bank_store(prompt, {'agentview_rgb'})
    assert e['obs']['agentview_rgb'].dtype == torch.uint8
    back = KSP7Policy._bank_load(e, {'agentview_rgb'})
    assert (back['obs']['agentview_rgb'] - rgb).abs().max() <= 0.5 / 255 + 1e-6
    assert torch.equal(back['obs']['ee_pos'], prompt['obs']['ee_pos'])


def test_biased_composer_eval_equals_train_with_spread_window():
    """Review H1: the native MHA fast path (eval, no grad) casts a float mask to bool; the composer must disable it."""
    from ksp7.modules import BiasedComposer
    torch.manual_seed(0)
    rows = dict(act=slice(10, 12), next=slice(12, 14), scaf=slice(14, 16))
    M, group, nq, d = 2, 3, 16, 32
    comp = BiasedComposer(nq, group, d, heads=4)
    query = torch.randn(2, nq, d)
    mem = torch.randn(2, M + 1, group, d)
    w = torch.tensor([[0.6, 0.4, 0.0], [0.3, 0.3, 0.4]])
    bias = BiasedComposer.build_bias(w, w.flip(1), rows, nq, M, group, tau=0.5)
    comp.train()
    a, fa = comp(query, mem, bias)
    comp.eval()
    with torch.no_grad():
        b, fb = comp(query, mem, bias)
    assert torch.allclose(a, b, atol=1e-5) and torch.allclose(fa, fb, atol=1e-5)
    assert torch.backends.mha.get_fastpath_enabled()                  # restored for everyone else


def test_local_soft_argmax_removes_contraction_bias():
    """v7.3.1 (critique §5): a diffuse but correctly peaked association contracts the global soft-argmax (mu ~ m x),
    i.e. a spurious scale < 1 (P1b: agentview 0.925); the local 3x3 soft-argmax does not."""
    g = 7
    xy = grid_coords(g)
    f_cur, f_key = _shifted_scene(g, held_rows=())
    step = 2.0 / g
    kw = dict(coords=xy, scale=torch.tensor(6.0), gate_logit=torch.zeros(49), lam=2.0, sigma=torch.tensor(0.15),
              irls_steps=3)
    loc = relational_maps(f_cur, f_key, local_argmax=True, **kw)
    glo = relational_maps(f_cur, f_key, local_argmax=False, **kw)
    th_l, th_g = loc['theta'][0, 0], glo['theta'][0, 0]
    assert abs(float(th_l[2]) - step) < 0.03 and abs(float(th_l[0]) - 1.0) < 0.03
    assert float(th_g[0]) < 0.9                                        # the old estimator's contraction
    assert float(loc['m_loc'].min()) > 0.0 and loc['gmap'].shape[-1] == 2 * 32 + 15


def test_probe_mix_window_fixes_progress_and_ego():
    enc = build_encoder(2)
    enc.eval()
    prompt, n = make_prompt()
    obs = make_obs(B=2)
    with torch.no_grad():
        c = enc.compile_prompt(prompt, compact=True)
        K = c['n']
        e0 = torch.zeros(1, K + 1)
        e0[0, 0] = 1.0
        eK = torch.zeros(1, K + 1)
        eK[0, K - 1] = 1.0
        enc.probe_mix_window = e0
        a, _ = _read_with_window(enc, c, obs, e0)
        b, _ = _read_with_window(enc, c, obs, eK)
        enc.probe_mix_window = None
    assert (a - b).abs().max() > 1e-6          # still differs through the key content / bias, not progress / ego



# ---------------------------------------------------------------------------------------------------- v7.4
def test_pose_gap_zero_at_key_and_frames():
    from ksp7.geometry import pose_gap
    torch.manual_seed(0)
    q = torch.nn.functional.normalize(torch.randn(3, 4), dim=-1)
    w, x, y, z = q.unbind(-1)
    R = torch.stack([torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     torch.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     torch.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)
    t = torch.randn(3, 3)
    for frame in ('base', 'ee'):
        dt, dR = pose_gap(R, t, R, t, frame)
        diag_t = dt[torch.arange(3), torch.arange(3)]
        diag_R = dR[torch.arange(3), torch.arange(3)]
        assert diag_t.abs().max() < 1e-6 and torch.allclose(diag_R, torch.eye(3).expand(3, 3, 3), atol=1e-5)
    dt_b, _ = pose_gap(R[:1], t[:1], R, t, 'base')
    dt_e, _ = pose_gap(R[:1], t[:1], R, t, 'ee')
    assert torch.allclose(dt_b.norm(dim=-1), dt_e.norm(dim=-1), atol=1e-5)          # a rotation of the same vector


@pytest.mark.parametrize('stage', [1, 2])
def test_prop_gap_enters_and_reads_the_current_pose(stage):
    """gamma depends on the current pose: moving the current EE changes the cond (v7.4 H-B fix)."""
    enc = build_encoder(stage)
    enc.eval()
    prompt, n = make_prompt()
    obs = make_obs(B=2)
    obs2 = {k: v.clone() for k, v in obs.items()}
    obs2['ee_pos'][:, -1] += 0.05
    with torch.no_grad():
        c = enc.compile_prompt(prompt, compact=True)
        cur = enc.encode_current(obs)
        gam, drop = enc._prop_gap(c, cur[3], cur[2])
        assert gam.shape == (2, c['n'], 22) and not drop.any()
        enc.start_filter((0.6, 0.3, 0.1))
        a, _ = enc.read(obs, c, actions=None, mode='eval')
        enc.start_filter((0.6, 0.3, 0.1))
        b, _ = enc.read(obs2, c, actions=None, mode='eval')
    assert (a - b).abs().max() > 1e-6


def test_abs_pose_control_stage1_runs():
    enc = build_encoder(1, abs_pose_control=True)
    enc.train()
    enc.progress = 0.2
    prompt, n = make_prompt()
    comp = enc.compile_prompt(prompt)
    cond, aux = enc.read(make_obs(), comp, actions=torch.randn(3, 16, 10), mode='train')
    assert torch.isfinite(cond).all()


def test_s_hard_update_ignores_random_swaps_and_unlocks():
    pol = _bare_policy(use_ema=2, cf_every=2, hard_frac=1.0, use_threshold=0.1)
    assert pol._update_use(5.0, 10.0, False, 0.2) is None and float(pol.use_s) == 0.0      # random swap: no update
    r = pol._update_use(2.0, 10.0, True, 0.2)
    assert r == pytest.approx(0.2) and float(pol.use_unlock) == pytest.approx(0.2)


def test_tau_follows_progress_in_eval():
    enc = build_encoder(2)
    enc.eval()
    enc.progress = 0.154
    assert enc.composer_tau() > 0.8 and enc.tau() > 0.8
    enc.progress = 1.0
    assert enc.composer_tau() == pytest.approx(0.25) and enc.tau() == pytest.approx(0.25)


def test_pose_gap_ee_frame_direction():
    """Review (a): column convention, v_local = R_now^T v_world. R_now = Rz(90 deg), dt_world = (1, 0, 0) -> (0, -1, 0)."""
    from ksp7.geometry import pose_gap
    Rz = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    dt, _ = pose_gap(Rz[None], torch.zeros(1, 3), torch.eye(3)[None], torch.tensor([[1.0, 0.0, 0.0]]), 'ee')
    assert torch.allclose(dt[0, 0], torch.tensor([0.0, -1.0, 0.0]), atol=1e-6)



# ---------------------------------------------------------------------------------------------------- v7.5
def test_velocity_removed_in_train_and_eval():
    enc = build_encoder(2)                                            # v7.5 default vel_dropout = 1.0
    obs = make_obs(B=2)
    obs2 = {k: v.clone() for k, v in obs.items()}
    obs2['ee_pos'][:, 0] -= 0.05                                      # different velocity, same latest pose
    for train in (True, False):
        enc.train(train)
        with torch.no_grad():
            a = enc.encode_current(obs)[0]
            b = enc.encode_current(obs2)[0]
        vel_rows = [2, 3, 7, 8]
        assert torch.allclose(a[:, vel_rows], b[:, vel_rows])


def test_goal_group_unbiased_bias():
    from ksp7.modules import BiasedComposer
    rows = dict(act=slice(10, 12), next=slice(12, 14))
    M, group, nq = 2, 3, 16
    w = torch.tensor([[1.0, 0.0, 0.0]])                               # all weight on key 0, none on DONE
    b0 = BiasedComposer.build_bias(w, w, rows, nq, M, group, tau=1.0)
    b1 = BiasedComposer.build_bias(w, w, rows, nq, M, group, tau=1.0, goal_unbiased=True)
    goal = slice(nq + 2 * group, nq + 3 * group)
    assert float(b0[0, 0, goal].max()) < -10 and float(b1[0, :nq, goal].abs().max()) == 0.0


@pytest.mark.parametrize('stage', [1, 2])
def test_ego_prev_token_sees_the_previous_frame(stage):
    enc = build_encoder(stage)
    enc.eval()
    prompt, n = make_prompt()
    obs = make_obs(B=2)
    obs2 = {k: v.clone() for k, v in obs.items()}
    obs2['ee_pos'][:, 0] -= 0.05                                      # only the previous frame moves
    with torch.no_grad():
        c = enc.compile_prompt(prompt, compact=True)
        enc.start_filter((0.6, 0.3, 0.1))
        a, _ = enc.read(obs, c, actions=None, mode='eval')
        enc.start_filter((0.6, 0.3, 0.1))
        b, _ = enc.read(obs2, c, actions=None, mode='eval')
    assert (a - b).abs().max() > 1e-6                                 # motion reaches the cond only via gamma(t-1)
    assert a.shape[1] == enc.output_shape()[0]


def test_necessity_safe_feature_runs():
    enc = build_encoder(2, nec_detach_gap=True)
    enc.train()
    enc.progress = 0.1
    prompt, n = make_prompt()
    comp = enc.compile_prompt(prompt)
    _, aux = enc.read(make_obs(), comp, actions=torch.randn(3, 16, 10), mode='train')
    assert aux['nec_feat'].shape == (3, D) and torch.isfinite(aux['nec_feat']).all()


# ---------------------------------------------------------------------------------------------------- v7.6
def test_bilinear_target_centres_and_mass():
    from ksp7.encoder import KSP7ObsEncoder
    xy = grid_coords(7)
    tgt, valid = KSP7ObsEncoder._bilinear_target(xy, 7)
    assert valid.all() and torch.allclose(tgt, torch.eye(49), atol=1e-5)     # a cell centre maps onto itself
    off = xy + torch.tensor([1.0 / 7, 0.0])                                  # half a cell to the right
    t2, v2 = KSP7ObsEncoder._bilinear_target(off, 7)
    assert torch.allclose(t2[v2].sum(1), torch.ones(int(v2.sum())), atol=1e-5)
    assert float(t2[0, 0]) == pytest.approx(0.5, abs=1e-4) and float(t2[0, 1]) == pytest.approx(0.5, abs=1e-4)


def test_equivariance_loss_finite_with_grads():
    enc = build_encoder(2)
    enc.train()
    enc.progress = 0.1
    prompt, n = make_prompt()
    comp = enc.compile_prompt(prompt)
    assert {'l_eq_corr', 'l_eq_fit', 'l_eq_fine'} <= set(comp)
    loss = comp['l_eq_corr'] + comp['l_eq_fit'] + comp['l_eq_fine']
    assert torch.isfinite(loss)
    loss.backward()
    assert enc.log_scale.grad is not None and any(p.grad is not None for p in enc.proj_c.parameters())


def test_equivariance_only_on_the_true_prompt():
    enc = build_encoder(2)
    enc.train()
    prompt, n = make_prompt()
    with torch.no_grad():
        comp = enc.compile_prompt(prompt, update_stats=False)
    assert 'l_eq_corr' not in comp
    enc.eval()
    with torch.no_grad():
        assert 'l_eq_corr' not in enc.compile_prompt(prompt, compact=True)


def test_hard_window_straight_through():
    from ksp7.encoder import KSP7ObsEncoder
    q = torch.softmax(torch.randn(4, 6), dim=1).requires_grad_(True)
    h = KSP7ObsEncoder._hard_window(q)
    assert torch.allclose(h.sum(1), torch.ones(4), atol=1e-5)
    assert ((h.detach() > 0).sum(1) <= 3).all()
    (h * torch.arange(6.0)).sum().backward()
    assert q.grad is not None and q.grad.abs().sum() > 0


def test_hard_window_arm_runs():
    enc = build_encoder(2, hard_window=True)
    enc.train()
    enc.progress = 0.3
    prompt, n = make_prompt()
    comp = enc.compile_prompt(prompt)
    cond, aux = enc.read(make_obs(), comp, actions=torch.randn(3, 16, 10), mode='train')
    assert torch.isfinite(cond).all()


# ---------------------------------------------------------------------------------------- v7.6 round 3 (Fable §7)
def test_key_pose_noise_training_only_and_shared():
    enc = build_encoder(2, gap_noise_p=1.0, eq_enable=False)
    enc.train()
    enc.progress = 0.3
    prompt, n = make_prompt()
    comp = enc.compile_prompt(prompt)
    cur = enc.encode_current(make_obs())
    _, _, width_now, pose_now = cur
    enc._gap_drop_reuse = False
    g1, _ = enc._prop_gap(comp, pose_now, width_now)                       # fresh draw
    g1b, _ = enc._prop_gap(comp, pose_now, width_now, apply_dropout=False)  # t-1 style call reuses it
    assert torch.allclose(g1, g1b)
    enc.eval()
    g0, _ = enc._prop_gap(comp, pose_now, width_now)
    assert not torch.allclose(g0, g1)                                       # noise only in training
    enc.train()
    enc._gap_drop_reuse = False
    g2, _ = enc._prop_gap(comp, pose_now, width_now)
    assert not torch.allclose(g1, g2)                                       # new step -> new draw


def test_gate_topk_keeps_ceil_rho_n():
    enc = build_encoder(2, gate_mode='hc', gate_topk=True, gate_topk_rho=0.4, eq_enable=False)
    enc.train()
    enc.progress = 0.3
    prompt, n = make_prompt()
    enc._topk_rho = 0.5
    comp = enc.compile_prompt(prompt)
    assert int(comp['keep'].sum()) == max(1, math.ceil(0.5 * n))
    assert comp['is_event'] is not None and comp['is_event'].shape[0] == n
    enc.eval()
    with torch.no_grad():
        comp = enc.compile_prompt(prompt)
    assert int(comp['keep'].sum()) == max(1, math.ceil(0.4 * n))


def test_eq_every_skips_when_not_due():
    enc = build_encoder(2)
    enc.train()
    enc.progress = 0.3
    prompt, _ = make_prompt()
    enc._eq_due = False
    assert 'l_eq_corr' not in enc.compile_prompt(prompt)
    enc._eq_due = True
    assert 'l_eq_corr' in enc.compile_prompt(prompt)



# ---------------------------------------------------------------------------------------- v7.7 (Fable round 4, §8)
def test_softtopk_exact_budget_and_keep_count():
    enc = build_encoder(2, eq_enable=False, gate_topk_rho=0.4)
    enc.train()
    enc.progress = 0.5
    prompt, n = make_prompt()
    enc._topk_rho = 0.4
    comp = enc.compile_prompt(prompt)
    assert abs(float(comp['pi'].sum()) - 0.4 * n) < 0.01 * n + 1e-3
    assert int(comp['keep'].sum()) == math.ceil(0.4 * n) and bool(comp['keep'].reshape(-1)[-1])
    assert enc.key_rec.net[0].in_features == 23 and enc.rec_loss(comp)[0].shape == (n,)
    enc._topk_rho = None                                  # before the unlock: everything kept, no gate noise
    comp = enc.compile_prompt(prompt)
    assert int(comp['keep'].sum()) == n and torch.all(comp['z'] == 1)
    enc.eval()
    with torch.no_grad():
        comp = enc.compile_prompt(prompt)
    assert int(comp['keep'].sum()) == math.ceil(0.4 * n)


def test_softtopk_no_collapse_under_constant_downward_pressure():
    """Simulates the G-b failure: 1000 Adam steps of a pure 'close every gate' loss on a scorer head. With the centred,
    bounded log alpha and the exact per-prompt threshold, sum(pi) stays at rho* n and the keep count never changes."""
    from ksp.model.key_state_encoder import expected_l0
    from ksp7.encoder import KSP7ObsEncoder
    torch.manual_seed(0)
    n, rho = 12, 0.4
    beta, gamma, zeta = 2.0 / 3.0, -0.1, 1.1
    feats = torch.randn(n, 16)
    head = torch.nn.Linear(16, 1)
    opt = torch.optim.Adam(head.parameters(), lr=3e-3)
    for _ in range(1000):
        raw = head(feats).reshape(1, n)
        la = 6.0 * torch.tanh((raw - raw.mean(1, keepdim=True)) / 6.0)
        tau = KSP7ObsEncoder._budget_threshold(la.detach(), rho, beta, gamma, zeta)
        pi = expected_l0(la - tau, beta, gamma, zeta)
        loss = pi.sum()                                     # constant downward gradient on every gate
        opt.zero_grad()
        loss.backward()
        opt.step()
        assert abs(float(pi.sum()) - rho * n) < 0.05
    assert float(la.abs().max()) <= 6.0 + 1e-5


def test_first_hit_weights_rows_and_identity():
    from ksp7.modules import first_hit_weights
    z = torch.rand(9)
    wn, ln, wp, lp = first_hit_weights(z)
    assert torch.allclose(wn.sum(1) + ln, torch.ones(9), atol=1e-5)
    assert torch.allclose(wp.sum(1) + lp, torch.ones(9), atol=1e-5)
    assert torch.all(torch.triu(wn) == wn) and torch.all(torch.tril(wp, -1) == wp)
    wn, ln, wp, lp = first_hit_weights(torch.ones(5))
    assert torch.allclose(wn, torch.eye(5)) and torch.allclose(wp, torch.diag(torch.ones(4), -1))
    assert torch.allclose(ln, torch.zeros(5)) and torch.allclose(lp, torch.tensor([1., 0, 0, 0, 0]))


def test_rec_loss_grad_into_gates_and_all_keys_reference():
    enc = build_encoder(2, eq_enable=False)
    enc.train()
    enc.progress = 0.5
    enc._topk_rho = 0.4
    prompt, n = make_prompt()
    comp = enc.compile_prompt(prompt)
    err, l = enc.rec_loss(comp)
    assert err.shape == (n,) and torch.isfinite(l)
    l.backward()
    assert enc.scorer.head.weight.grad is not None and float(enc.scorer.head.weight.grad.abs().sum()) > 0
    with torch.no_grad():
        _, l_all = enc.rec_loss(comp, z=torch.ones(n))
    assert torch.isfinite(l_all)


# ---------------------------------------------------------------------------------------- round 7 (Fable §11)
def test_eval_window_prior_is_memoryless_and_legacy_is_filter():
    enc = build_encoder(2)
    assert enc.cfg['eval_window'] == 'prior'
    enc.eval()
    prompt, n = make_prompt()
    obs = make_obs(B=2)
    with torch.no_grad():
        comp = enc.compile_prompt(prompt, compact=True)
        enc.compiled = comp
        enc.start_filter((0.6, 0.3, 0.1))
        _, a1 = enc.read(obs, comp, actions=None, mode='eval')
        _, a2 = enc.read(obs, comp, actions=None, mode='eval')
    assert torch.allclose(a1['w'], a2['w'], atol=1e-5)          # same observation -> same window (no memory)
    from ksp7.encoder import LEGACY_PRE_V77
    assert LEGACY_PRE_V77['eval_window'] == 'filter'      # runs prepared before v7.7 keep their temporal filter


# ---------------------------------------------------------------------------------------- v8 EKP
def make_effect_prompt(T=170, seed=0):
    from ksp7.effects import effect_metadata, effect_plan, to_prompt_plan
    rng = np.random.default_rng(seed)
    a = np.zeros((T, 10), dtype=np.float32)
    a[:, :3] = rng.normal(0, 0.01, (T, 3))
    a[:, 3:9] = [1, 0, 0, 0, 1, 0]
    a[:, 9] = -1
    a[60:140, 9] = 1
    pos = np.zeros((T, 3))
    pos[60:140, 0] = np.linspace(0, 0.2, 80)
    pos[140:, 0] = 0.2
    ep = effect_plan(a, pos, np.tile([1., 0, 0, 0, 1, 0], (T, 1)))
    plan = to_prompt_plan(ep, a)
    F_ = len(plan.frame_steps)
    g = torch.Generator().manual_seed(seed)
    obs = {'agentview_rgb': torch.rand(1, F_, 3, 224, 224, generator=g),
           'eye_in_hand_rgb': torch.rand(1, F_, 3, 224, 224, generator=g),
           'ee_pos': torch.as_tensor(pos[plan.frame_steps], dtype=torch.float32).unsqueeze(0),
           'ee_ori': torch.tensor([1., 0, 0, 0, 1, 0]).expand(1, F_, 6).clone(),
           'gripper_states': torch.rand(1, F_, 2, generator=g) * 0.04}
    meta = {k: torch.as_tensor(v).unsqueeze(0) for k, v in plan.as_metadata().items()}
    meta.update({k: torch.as_tensor(v).unsqueeze(0) for k, v in effect_metadata(ep).items()})
    act = torch.as_tensor(plan.chunk_actions.reshape(1, -1, 10))
    return dict(obs=obs, action=act, action_raw=act, metadata=meta), ep


def build_v8_encoder(**over):
    cfg = dict(v8=True, use_gate=False, gate_mode='hc', rec_enable=False, goal_unbiased=True)
    cfg.update(over)
    return build_encoder(2, **cfg)


def test_v8_effect_logits_progress_and_grads():
    enc = build_v8_encoder()
    enc.train()
    enc.progress = 0.5
    prompt, ep = make_effect_prompt()
    comp = enc.compile_prompt(prompt)
    assert comp['n'] == ep.n and set(comp['coarse_pre']) == set(enc.rgb_keys)
    enc._v8_label_j = torch.tensor([0.0, float('nan'), 2.0])
    cond, aux = enc.read(make_obs(), comp, actions=torch.randn(3, 16, 10), mode='train')
    assert aux['g_logit'].shape == (3, ep.n) and aux['j'].shape == (3,)
    assert torch.allclose(aux['wt'].sum(1), torch.ones(3), atol=1e-4)
    loss = cond.float().pow(2).mean() + torch.nn.functional.binary_cross_entropy_with_logits(
        aux["g_logit"], torch.ones_like(aux["g_logit"]))
    loss.backward()
    assert enc.g_head[0].weight.grad is not None and float(enc.g_head[0].weight.grad.abs().sum()) > 0


def test_v8_eval_memoryless_and_history_ablation():
    enc = build_v8_encoder()
    enc.eval()
    prompt, ep = make_effect_prompt()
    with torch.no_grad():
        comp = enc.compile_prompt(prompt, compact=True)
        enc.compiled = comp
        o1, o2 = make_obs(B=2, seed=1), make_obs(B=2, seed=2)
        _, a1 = enc.read(o1, comp, actions=None, mode='eval')
        _, a2 = enc.read(o2, comp, actions=None, mode='eval')
        _, a1b = enc.read(o1, comp, actions=None, mode='eval')
        assert torch.allclose(a1['wt'], a1b['wt'], atol=1e-5)             # memoryless
        enc.reset()
        enc.v8_history = True
        js = []
        for o in (o1, o2, o1):
            _, a = enc.read(o, comp, actions=None, mode='eval')
            js.append(enc._v8_jmax.clone())
        assert (js[1] >= js[0] - 1e-6).all() and (js[2] >= js[1] - 1e-6).all()


def test_v8_labels_validity_and_label_progress():
    import types
    from ksp7.policy import KSP7Policy
    prompt, ep = make_effect_prompt()
    n = ep.n
    y = torch.zeros(3, 8)
    y[0, :n] = 1.0
    y[1, :1] = 1.0
    kinds = torch.full((3, 8), -1, dtype=torch.long)
    kinds[:, :n] = torch.as_tensor(ep.kinds)
    kinds[2, 0] = 2                                                        # a demo with other key kinds -> invalid
    meta = dict(eff_y=y, eff_kinds=kinds, eff_m=torch.tensor([n, n, n]))
    dummy = types.SimpleNamespace(device=torch.device('cpu'))
    out = KSP7Policy._v8_labels(dummy, meta, prompt, dict(n=n))
    assert out['valid'].tolist() == [True, True, False]
    assert out['label_j'][0] == n and out['label_j'][1] == 1 and torch.isnan(out['label_j'][2])


def test_v8_inbound_arm_gets_gradients():
    enc = build_v8_encoder(v8_inbound=True)
    enc.train()
    enc.progress = 0.5
    prompt, ep = make_effect_prompt()
    assert 'ksp8_inbound' in prompt['metadata']
    comp = enc.compile_prompt(prompt)
    cond, aux = enc.read(make_obs(), comp, actions=torch.randn(3, 16, 10), mode='train')
    cond.float().pow(2).mean().backward()
    assert enc.inbound_tok.weight.grad is not None and float(enc.inbound_tok.weight.grad.abs().sum()) > 0


# ----------------------------------------------------------------------------------------------- v8.2 (§M)
def make_world_prompt(T=170, seed=0, labels=True):
    """Pick-and-place demo with a synthetic world track: every candidate in the prompt, teacher keys and targets."""
    from ksp7 import world as W
    rng = np.random.default_rng(seed)
    a = np.zeros((T, 10), dtype=np.float32)
    a[:, :3] = rng.normal(0, 0.01, (T, 3))
    a[:, 3:9] = [1, 0, 0, 0, 1, 0]
    a[:, 9] = -1
    a[60:140, 9] = 1
    w = W.WorldTrack(np.zeros((T, 2, 3)), np.tile([1.0, 0, 0, 0], (T, 2, 1)), np.zeros((T, 2), bool), np.zeros((T, 0)))
    w.held[62:142, 0] = True
    w.obj_pos[62:140, 0, 0] = np.linspace(0, 0.2, 78)
    w.obj_pos[140:, 0, 0] = 0.2
    cand = W.candidates(a)
    lay = W.frame_layout(cand)
    chunks = W.candidate_chunks(a, cand)
    F_ = len(lay['frame_steps'])
    g = torch.Generator().manual_seed(seed)
    obs = {'agentview_rgb': torch.rand(1, F_, 3, 224, 224, generator=g),
           'eye_in_hand_rgb': torch.rand(1, F_, 3, 224, 224, generator=g),
           'ee_pos': torch.randn(1, F_, 3, generator=g) * 0.1,
           'ee_ori': torch.tensor([1., 0, 0, 0, 1, 0]).expand(1, F_, 6).clone(),
           'gripper_states': torch.rand(1, F_, 2, generator=g) * 0.04}
    md = W.prompt_metadata(cand, lay)
    if labels:
        md.update(W.label_metadata(w, cand, lay))
    meta = {k: torch.as_tensor(v).unsqueeze(0) for k, v in md.items()}
    act = torch.as_tensor(chunks.reshape(1, -1, 10))
    return dict(obs=obs, action=act, action_raw=act, metadata=meta), cand, md


def build_v82_encoder(**over):
    cfg = dict(v8=True, v82=True, use_gate=False, gate_mode='hc', rec_enable=False, goal_unbiased=True)
    cfg.update(over)
    return build_encoder(2, **cfg)


def test_v82_teacher_and_compiled_keys_train_and_grads():
    enc = build_v82_encoder()
    enc.train()
    prompt, cand, md = make_world_prompt()
    teacher = np.flatnonzero(md['ksp8_teacher_kind'] >= 0)
    enc.progress = 0.0                                              # p_teacher = 1
    comp = enc.compile_prompt(prompt)
    assert comp['v82_used_teacher'] and comp['n'] == len(teacher)
    assert comp['kept_indices'].tolist() == teacher.tolist()
    assert comp['v82_self_logit'].shape == (len(md['ksp8_self_index']), len(cand['steps']))
    assert comp['v82_h_logit'].shape == (len(cand['steps']),)
    assert comp['v82_teacher_index'].tolist() == list(range(len(teacher)))
    cond, aux = enc.read(make_obs(), comp, actions=torch.randn(3, 16, 10), mode='train')
    assert aux['g_logit'].shape == (3, comp['n']) and aux['j'].shape == (3,)
    F_ = torch.nn.functional
    sy = torch.as_tensor(md['ksp8_self_y']).float()
    loss = (cond.float().pow(2).mean() + F_.binary_cross_entropy_with_logits(aux['g_logit'], torch.ones_like(aux['g_logit']))
            + F_.binary_cross_entropy_with_logits(comp['v82_self_logit'], sy)
            + F_.binary_cross_entropy_with_logits(comp['v82_h_logit'], torch.as_tensor(md['ksp8_change']).float()))
    loss.backward()
    det = enc.effect_det
    for name, prm in (('inp', det.inp[0].weight), ('inp_c', det.inp_c[0].weight), ('head_g', det.head_g[0].weight),
                      ('head_c', det.head_c[0].weight)):
        assert prm.grad is not None and float(prm.grad.abs().sum()) > 0, name
    # p_teacher = 0.5 at the end; with the teacher forced off the keys come from the compile (any count >= 1)
    enc.progress = 1.0
    enc.cfg['v82_teacher_ramp'] = (0.0, 0.0, 0.0)
    comp2 = enc.compile_prompt(prompt)
    assert not comp2['v82_used_teacher'] and comp2['n'] >= 1 and comp2['v82_pr'] is not None
    assert len(comp2['v82_teacher_index']) == comp2['n']


def test_v82_eval_compiles_without_labels_and_traces():
    enc = build_v82_encoder()
    enc.eval()
    prompt, cand, md = make_world_prompt(labels=False)
    with torch.no_grad():
        comp = enc.compile_prompt(prompt, compact=True)
        enc.compiled = comp
        cond, aux = enc.read(make_obs(B=2), comp, mode='eval')
    assert comp['n'] >= 1 and len(comp['key_steps']) == comp['n']
    assert enc.compiled_info['key_steps'] == comp['key_steps'].tolist()
    assert aux['g_logit'].shape == (2, comp['n'])


def test_v8_oracle_progress_and_window_shift_drive_the_window():
    enc = build_v8_encoder()
    enc.eval()
    prompt, ep = make_effect_prompt()
    with torch.no_grad():
        comp = enc.compile_prompt(prompt, compact=True)
        enc.compiled = comp
        enc.v8_oracle = True
        enc.v8_oracle_j = torch.tensor([0.0, 1.0])
        _, aux = enc.read(make_obs(B=2), comp, mode='eval')
        assert aux['wt'][0].argmax().item() == 0 and aux['wt'][1].argmax().item() == 1
        enc.v8_window_shift = 1.0
        _, aux = enc.read(make_obs(B=2), comp, mode='eval')
        assert aux['wt'][0].argmax().item() == 1
        enc.v8_oracle, enc.v8_window_shift = False, 0.0
