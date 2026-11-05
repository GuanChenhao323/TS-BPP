"""Server tests for KSP v11 (need torch, timm, diffusers and behavior_prompting); skipped elsewhere.

Run: cd $CODE/implementation && PYTHONPATH=.:$BPP_ROOT python -m pytest -q ksp11/tests/test_ksp11_server.py
     (KSP11_SPATIAL_WEIGHTS=<local timm DINOv3 ViT-B/16 weights> additionally runs the real-backbone test)
Tiny randomly initialised content ViT (vit_tiny_patch16_224, d = 192) exactly as the ksp10 server tests, and a tiny
stand-in for the frozen DINO backbone (2-layer vit_tiny with 4 register tokens = 5 prefix tokens; patch 16 at 224 for
dinov3_b16, patch 14 at 196 for dinov2_b14 -> 14 x 14 patches) substituted through ksp11.spatial.build_timm_model, so
everything runs on CPU without weights files. Covers (brief §10): backbone 196 tokens / frozen / deterministic; the clear
timm error; SlowPathway shapes with C = 10 candidates and the budget pooling branch; zero gates -> zero outputs; the
dual softmax recovers an identity correspondence; the no-grad attention mass equals the explicit weights; cond dim and
cond_layout; [L2 cond ; zeros] at init and the L2 loss (P7 regression, U-Net cond columns copied) with RNG isolation;
slow off == L2; forward_train with every trainable parameter reached and the train-log diagnostics; optimizer groups;
the ablation variants; budget on / off; augmented prompts (src_map); warm start from an L2-like checkpoint; prompt
caching; trace keys + summarize_trace11 on a real trace; every shipped ksp11 config builds and reads.
v11.1 (spec §2.9; the stand-in has dynamic_img_size like spatial.build_timm_model): Phi at 448 on the same instance (+ the
real DINOv3 with KSP11_SPATIAL_WEIGHTS); prepare_corr = the deterministic eval transform and the label geometry against the
real torchvision ops; Correspondence vs the numpy twins, frozen no-grad, the identity adapter, exact-match recovery, an
aux-loss step through the adapter; zero_residual = identity; the slow pathway per corr mode; world-view key frames,
footprints and the cache; corr: learned = the v11.0 path; the checkpoint hint; the aux loss from agent D's label rows,
its log and its targets; P7 with the adapter; the gradient order under zero_weight + zero_residual; agentview_world
normalisation; the corr ablation variants.
v11.1b (brief M2 + Fable's amendment): corr_dst_frame run_start key images (release -> its hold's grasp chunk,
transit_end -> its run's start; raw / event variants), the next-rest aux targets of the destination kinds and their log,
the required ksp11_corr_px_dst / _vis_dst rows, the block's event_rule check, footprint_rule into the footprints / omega,
the v11.1 values as variants. corr_input 448 is pinned where a test checks the 448 path (the default is 224, 748943d).
v11.2 (brief M3): matcher.offset_features vs its numpy twin (no NaN into the gradient); readout_offset off = the v11.1b
Correspondence / encoder (width, names, state dict, output), on = MLP_r + 67 inputs that move only R when the end effector
moves; the camera required and opened at construction; KSP11Policy hands over the raw ee_pos (predict_action) and the
ksp11_ee_* rows (training: e from the labels, the camera check logged, the rows stripped); obs_dropout: p = 1 zeroes
exactly the agentview tokens of both tokenizer outputs while p_t / the localisation / the corr current features stay,
eval mode and p = 0 change nothing (no hook at p = 0), the draw leaves the base RNG stream alone, a deep copy (EMA) keeps
its own hook.
v12 (brief M6): gate_mode v11 / servo_residual off = the v11.3 encoder / policy (state dict, output, no hook, no log
key); select_explicit_soft / gate_loss / servo_features vs their numpy twins (tau -> 0: the argmax scaled by g); the v12
gate init from a private stream; the gradient reaches the candidate gate through the slots under v12 only (z off); a v12
training step (L = L_diff + gate_weight L_gate, P7: L_diff = v11's); servo: the state dict = the old set + W (loads a v11
state dict, the warm-start rule, optimiser / EMA / deep copy), step 0 = off bit for bit and W moves after one step, the
hook's epsilon / sample identity (x0 moves by exactly the shift; repeated rows), the 'servo' knockout and the trace; the
ksp11_chain_aux_v12 switches through one training step.
v13 (brief M7): next_choice / select_explicit_next / servo_active / servo_features_v13 vs their numpy twins (the brief's
toy prompt; d = 0 has a bounded gradient); every new switch at its default = the v12 encoder / policy bit for bit; servo
v13: the state dict = the old set + servo13.* (no global RNG draw; optimiser / EMA / deep copy), step 0 = off bit for bit
with l_servo = l_servo_zero and the head moving after one step, the exact L_servo gradient on fc2 with the diffusion loss
detached, the unchanged hook (+ servo_eps_rms), the knockout and the trace, the RAW gripper width handed over; matcher off
runs no matcher block and keeps every parameter in the graph (DDP); the v13 / R0 screen switches through a training step;
kf_select next in the slow pathway (by hand, g-independent) and the servo's own next pointer under argmax.
servo_apply input (Fable 2026-10-30): the U-Net pre-hook feeds x_t - sqrt(abar_t) s (every call form, repeated rows) and
leaves the output, identity (i) with the scheduler's add_noise, s = 0 / no shift / deep copy / 'sample' refused, the
state dict of output; identity (ii) against diffusers' DDIM (eta 0 / 1) and DDPM on BPP's schedule, a residual oracle
ending at the action (clip_sample on / off); step 0 = off bit for bit with servo_eps_rms None and the head moving; the
'servo' knockout = servo off bit for bit in both modes; the v13 / R0 screen test runs servo_apply input as the yamls.
The M6 servo tests build each policy right after a reseed (_seeded_policy: the executor's K11_P1j report).
v14 (brief M10, the metric servo; a long-focal test camera F14 and end effectors at 0.1 x N(0, 1) so the targets are
valid): corr_to_px / backproject_plane / servo_features_v14 / ServoHead14 / servo_shift_v14 vs their numpy twins (invalid
rows 0 with a finite zero gradient, kappa not detached, no global RNG draw, theta parameter / buffer); the state dict =
servo off's + servo14.{fc1, fc2, theta} (every model.* key unchanged; the warm start lists exactly those five; optimiser
groups, servo_lr_scale, deep copy); step 0 = off bit for bit with the v14 log keys and every parameter reached (DDP);
the exact L_servo gradient on fc2 (servo dims, valid rows); the pre-hook's (B, 10) shift zero outside the servo dims
(xy / xyz); the 'corr' / 'servo' knockouts and the trace against the numpy chain; the RAW prompt ee_pos (not the
normalised one) and its 1e-3 agreement with the labels' ee_pos_chunks; BPP's action normaliser x scale + offset ->
_servo_action_scale = scale; the v14 / v14z screen switches through a training step; servo_dims / servo_rot ignored
outside v14 (bit for bit).
v14 servo_z_at (brief M11): event -> cand_pt = the block's ee_events row of a native candidate (the prompt demo's own
event-step end effector) and the chunk's prompt ee_pos of a 1 Hz one, the trace's target back-projected at that height,
the 'corr' knockout at that point; chunk = M10 (cand_pt = prompt_ee[chunks], output / trace bit-identical whatever
ee_events holds); the training check against the labels' ee_pos_events (1e-3; eval never compares, chunk never reads
it), servo_zc_event_frac in the train log, a native candidate without an ee_events row refused; servo_z_at ignored
outside v14.
v14 servo_point (brief M12): matcher.corr_point = keyframes.corr_point_np for every rule (soft = corr_stats' m_soft bit for
bit, a finite graph, the zero-mass row's gradient 0); servo_point soft = M11's _servo14 bit for bit (loss, every gradient,
the trace) against M11's own lines; hard -> the back-projection of the argmax centre, local5 inside the 5 x 5 window's box,
prior5 with the forward-projected cand_pt as its prior ('corr' knockout unchanged); the point-rule diagnostics
(servo_cos_far_<rule>, the configured one = servo_cos_far; the oracle keys against a numpy recomputation from the label
rows) present on a log step with label rows and absent without them.
v11.3 (brief M4): z_source prompt -> Z (B, K_s, D) identical for two current batches / every row with one prompt, moved by
other key frames, = the Perceiver over the key-frame tokens of both views; off -> Z exactly 0; R equal to current's in both;
backward with every slow parameter in the graph (the current-side matcher / gate / Perceiver by 0 x: DDP) and the expected
zero / non-zero gradients; the encoder: same state dict as current, L2 and R slots bit-identical, compiled info z_source,
a training step reaching every parameter with the train-log keys of current; corr: learned forces current.
"""

import os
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
from behavior_prompting.train_network.model.prompt.prompt_obs_encoder import PairPromptTransformerTokenizer  # noqa: E402
from behavior_prompting.train_network.model.vision.transformer_obs_encoder import TransformerObsEncoder  # noqa: E402

from ksp10.policy import RAW_ACTION_META, KSP10ObsEncoder, KSP10Policy  # noqa: E402
from ksp11 import config as C11  # noqa: E402
from ksp11 import eval as E11  # noqa: E402
from ksp11 import keyframes as KF  # noqa: E402
from ksp11 import spatial as SP  # noqa: E402
from ksp11 import trace as TR  # noqa: E402
from ksp11.matcher import (FOURIER_FREQS, OFFSET_DIM, CorrAdapter, Correspondence, DualSoftmaxReadout,  # noqa: E402
                           SlowPathway, attention_mass, offset_features, omega_from_footprint, residual_outputs,
                           select_explicit)
from ksp11.policy import KSP11ObsEncoder, KSP11Policy  # noqa: E402

D = 192
N_CHUNKS = 8
B = 3
TINY = dict(plateau_hidden=16, topk_change=4)
SMALL = dict(matcher_dim=64, matcher_heads=4, matcher_d_rope=8)
CONFIGS = Path(__file__).resolve().parents[1] / 'configs'
EVENTS = [(25, 'grasp'), (105, 'release')]                 # source chunks 1 and 5
UID = 'libero_goal::task_a::demo_0'
CONTRACT_KEYS = ('ksp11_gates', 'ksp11_g', 'ksp11_kappa', 'ksp11_m', 'ksp11_kind', 'ksp11_budget', 'ksp11_n_transit')


@pytest.fixture(autouse=True)
def tiny_dino(request, monkeypatch):
    """Substitute a tiny random DINO stand-in (no weights file) except in the test_real_* tests."""
    if request.node.name.startswith('test_real_'):
        yield
        return
    import timm

    def build(name, weights, input_size):
        patch = 16 if name == 'dinov3_b16' else 14
        # dynamic_img_size as spatial.build_timm_model asks for it: the v11.1 explicit path runs 448 / 392 px
        return timm.create_model('vit_tiny_patch16_224', pretrained=False, num_classes=0, img_size=int(input_size),
                                 patch_size=patch, reg_tokens=4, depth=2, dynamic_img_size=True)
    monkeypatch.setattr(SP, 'build_timm_model', build)
    monkeypatch.setattr(SP, 'resolve_weights', lambda path: 'tiny-test-weights')
    yield


# ------------------------------------------------------------------------------------------------ builders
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


def l2_view():
    """The ksp10 config of the fast path (= ksp10_L2_B_pooled + the tiny Stage 0 sizes)."""
    return C11.ksp10_view(C11.resolve(dict(TINY)))


def build(cls, cfg=None, seed=0, p_drop=0.0, small=True):
    torch.manual_seed(seed)
    sm = shape_meta()
    vit = _TinyRandomViTEncoder(sm, model_name='vit_tiny_patch16_224', pretrained=False, n_emb=D,
                                feature_aggregation='cls', concat_time_dimension=False, use_group_norm=True)
    tok = PairPromptTransformerTokenizer(sm, vit, n_emb=D, concat_prompt_and_receding=False,
                                         merge_prompt_tokens='obs_and_action',
                                         prompt_attention_pool=AttentionPoolLatent(D, num_heads=4, mlp_ratio=4.0,
                                                                                   pool_type='token'),
                                         use_pool_modality_pos_embed=True)
    kwargs = dict(n_emb=D, prompt_with_obs_decoder_n_layer=2, prompt_with_obs_decoder_n_head=4,
                  use_attention_sink=True, flatten_output=True, p_drop_attn=p_drop)
    c = dict(TINY)
    if cls is KSP11ObsEncoder:
        if small:
            c.update(SMALL)
        c.update(cfg or {})
        return cls(sm, tok, ksp11=c, **kwargs)
    c.update(cfg or {})
    return cls(sm, tok, ksp10=c, **kwargs)


def shared_state(v11):
    return {k: v for k, v in v11.state_dict().items() if not k.startswith('ksp11_')}


def demo_actions(n, seed=0, pause=(2, 3)):
    g = np.random.default_rng(seed)
    a = np.zeros((n, 20, 10), np.float32)
    a[..., :3] = 0.01 * g.normal(size=(n, 20, 3))
    a[..., 3:9] = [1, 0, 0, 0, 1, 0]
    a[..., 9] = -1.0
    a[1, 5:, 9] = 1.0                                       # grasp in chunk 1, release in chunk 5 (commands)
    a[2:5, :, 9] = 1.0
    a[5, :5, 9] = 1.0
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


N_OBJ = 3


def kf_block(prompt, events=EVENTS, uid=UID, src_map='identity', seed=True, batch_dim=False, world=True,
             has_world=None, labels=False):
    """The ksp11_kf block of a prompt (keyframes.pack_events): native frames = noisy copies of the prompt's 1 Hz frames
    of the event chunks (stand-ins for the source demo's 20 Hz frames). v11.1 (agent D's contract): world=True adds
    agentview_world (8, 3, 224, 224) [0, 1] (stand-in: half the native agentview frame; zeros where absent) + has_world
    (8,) (default True for every event); labels=True adds obj_idx (8,), obj_pos_chunks (n, 3, 3), ee_pos_chunks (n, 3),
    n_obj (1,) (object e % 3 for event e; object j moves (j + 1) cm per chunk)."""
    obs = prompt['obs']
    n = int(obs['agentview_rgb'].shape[1])
    g = torch.Generator().manual_seed(11)

    def nat(key):
        if not events:
            return np.zeros((0, 3, 224, 224), np.float32)
        return torch.stack([(obs[key][0, min(s // 20, n - 1)] + 0.05 * torch.rand(3, 224, 224, generator=g)).clamp(0, 1)
                            for s, _ in events]).numpy()
    sm = np.arange(n) if isinstance(src_map, str) else src_map
    av = nat('agentview_rgb')
    blk = KF.pack_events(events, av, nat('eye_in_hand_rgb'),
                         seed=KF.seed_from_uid(uid) if seed else np.zeros(8, np.uint8), src_map=sm)
    out = {k: torch.as_tensor(v) for k, v in blk.items()}
    E = min(len(events), KF.N_KF_MAX)
    if world:
        hw = torch.zeros(KF.N_KF_MAX, dtype=torch.bool)
        hw[:E] = True if has_world is None else torch.as_tensor(np.asarray(has_world, bool)[:E])
        aw = torch.zeros(KF.N_KF_MAX, 3, 224, 224)
        if E:
            aw[:E] = 0.5 * torch.as_tensor(av[:E])
        out['agentview_world'], out['has_world'] = aw * hw[:, None, None, None], hw
    if labels:
        oi = torch.full((KF.N_KF_MAX,), -1, dtype=torch.long)
        oi[:E] = torch.arange(E) % N_OBJ
        t = torch.arange(n, dtype=torch.float32)[:, None]
        pos = torch.stack([torch.cat([0.1 * j + 0.01 * (j + 1) * t, torch.zeros(n, 1), torch.full((n, 1), 0.8)], 1)
                           for j in range(N_OBJ)], 1)                               # (n, n_obj, 3)
        out.update(obj_idx=oi, obj_pos_chunks=pos, ee_pos_chunks=pos[:, 0] + 0.02, n_obj=torch.as_tensor([N_OBJ]))
    if not seed:
        out.pop('seed')
    if batch_dim:
        out = {k: v.unsqueeze(0) for k, v in out.items()}
    return out


def corr_rows(b=B, seed=0):
    """Batch rows of the aux-loss labels (agent D): ksp11_corr_px (B, 3, 2) upright-256 pixels (NaN = missing),
    ksp11_corr_vis (B, 3); v11.1b ksp11_corr_px_dst / ksp11_corr_vis_dst (the next-rest pixels: a second draw; object 0
    invisible at its rest in row 1 while visible now, object 1 visible at its rest in the last row while invisible now)."""
    g = torch.Generator().manual_seed(100 + seed)
    px = 20.0 + 216.0 * torch.rand(b, N_OBJ, 2, generator=g)
    vis = torch.ones(b, N_OBJ, dtype=torch.bool)
    px[0, 2] = float('nan')
    vis[0, 2] = False
    vis[-1, 1] = False
    px_dst = 20.0 + 216.0 * torch.rand(b, N_OBJ, 2, generator=g)
    vis_dst = torch.ones(b, N_OBJ, dtype=torch.bool)
    vis_dst[1, 0] = False
    return px, vis, px_dst, vis_dst


def inputs(n=N_CHUNKS, b=B, seed=0, world=True, kf=True, **kfkw):
    g = torch.Generator().manual_seed(seed)
    prompt = {'obs': {'agentview_rgb': torch.rand(1, n, 3, 224, 224, generator=g),
                      'eye_in_hand_rgb': torch.rand(1, n, 3, 224, 224, generator=g),
                      'ee_pos': torch.randn(1, n, 3, generator=g), 'ee_ori': torch.randn(1, n, 6, generator=g),
                      'gripper_states': torch.randn(1, n, 2, generator=g)},
              'action': demo_actions(n, seed), 'metadata': {}}
    prompt['metadata'][RAW_ACTION_META] = prompt['action']
    if world:
        prompt['metadata']['ksp9_world'] = worlds(n, seed).float() / 255.0
    if kf:
        prompt['metadata']['ksp11_kf'] = kf_block(prompt, **kfkw)
    obs = {'agentview_rgb': torch.rand(b, 2, 3, 224, 224, generator=g),
           'eye_in_hand_rgb': torch.rand(b, 2, 3, 224, 224, generator=g),
           'ee_pos': torch.randn(b, 2, 3, generator=g), 'ee_ori': torch.randn(b, 2, 6, generator=g),
           'gripper_states': torch.randn(b, 2, 2, generator=g)}
    return prompt, obs


def _eval(enc):
    enc.eval()
    enc.current_world_img = worlds(B, 1).float() / 255.0
    return enc


def _policy(enc, train=None, norm=True):
    nm = Normalizer()
    for key in ['agentview_rgb', 'eye_in_hand_rgb', 'ee_pos', 'ee_ori', 'gripper_states', 'action']:
        f = SingleFieldLinearNormalizer.create_identity()
        nm[key] = f
        nm.prompt_normalizer[key] = f
    sm = shape_meta()
    kw = dict(num_inference_steps=2, diffusion_step_embed_dim=16, down_dims=(16, 32), n_groups=4, input_pertub=0.1)
    train = dict(train or dict(total_train_steps=10), log_path=os.devnull)
    if isinstance(enc, KSP11ObsEncoder):
        pol = KSP11Policy(sm, DDPMScheduler(num_train_timesteps=8, clip_sample=False), enc, ksp11_train=train, **kw)
    else:
        pol = KSP10Policy(sm, DDPMScheduler(num_train_timesteps=8, clip_sample=False), enc, ksp10_train=train, **kw)
    if norm:
        pol.set_normalizer(nm)
    return pol


def _batch(seed=0, n=N_CHUNKS, b=B, src_in_block=True, labels=False, dst=True):
    prompt, obs = inputs(n=n, b=b, seed=seed, world=False, kf=False)
    prompt['metadata'] = {}
    batch = dict(obs=dict(obs, prompt=prompt), action=torch.randn(b, 16, 10))
    prompt['metadata']['ksp9_world'] = worlds(n, seed)
    prompt['metadata']['ksp9_src_chunk'] = torch.arange(n).unsqueeze(0)
    prompt['metadata']['ksp11_kf'] = kf_block(prompt, src_map='identity' if src_in_block else None, batch_dim=True,
                                              labels=labels)
    if labels:
        px, vis, px_dst, vis_dst = corr_rows(b, seed)
        batch['ksp11_corr_px'], batch['ksp11_corr_vis'] = px, vis
        if dst:                                             # v11.1b: the next-rest rows (KSP11Dataset adds them)
            batch['ksp11_corr_px_dst'], batch['ksp11_corr_vis_dst'] = px_dst, vis_dst
    if not src_in_block:
        prompt['metadata']['ksp11_kf'].pop('src_map', None)
    batch['ksp9_query_world'] = worlds(b, seed + 1)
    batch['ksp9_query_world_prev'] = worlds(b, seed + 1)
    batch['ksp9_query_has_prev'] = torch.as_tensor([False] + [True] * (b - 1))
    return batch


def expected_random(tr, k=2, n=N_CHUNKS):
    """Random controls = min(kf_random, chunks no other candidate uses) (the untrained HSMM's segmentation varies)."""
    kinds, chunks = np.asarray(tr['ksp11_kind']), np.asarray(tr['ksp11_chunk'])
    used = set(chunks[kinds != KF.type_index('random')].tolist())
    return min(k, n - len(used))


def copy_l2_unet(src, dst):
    """dst (v11 policy) U-Net <- src (L2 policy) U-Net; a cond Linear (out, dsed + 22 D) goes into the first columns of
    (out, dsed + 36 D) (the extra columns only ever see Mish(0) = 0)."""
    s, d = src.state_dict(), dst.state_dict()
    out = dict(d)
    for k, v in d.items():
        if not k.startswith('model.'):
            continue
        w = s[k]
        if w.shape == v.shape:
            out[k] = w.clone()
        else:
            assert w.dim() == 2 and w.shape[0] == v.shape[0] and w.shape[1] < v.shape[1], k
            nv = v.clone()
            nv[:, :w.shape[1]] = w
            out[k] = nv
    dst.load_state_dict(out, strict=True)


# ------------------------------------------------------------------------------------------------ backbone
def test_real_backbone_196_tokens_frozen_deterministic():
    path = os.environ.get('KSP11_SPATIAL_WEIGHTS')
    if not path:
        pytest.skip('set KSP11_SPATIAL_WEIGHTS to the local DINOv3 ViT-B/16 timm weights')
    bb = SP.FrozenSpatialBackbone('dinov3_b16', path, 224)
    assert bb.weights_loaded and bb.dim == 768 and bb.prefix >= 1
    bb.train()
    assert not bb.training and not bb.model.training and not any(p.requires_grad for p in bb.parameters())
    x = torch.rand(2, 3, 224, 224)
    a, b = bb(x), bb(x)
    assert a.shape == (2, 196, 768) and torch.equal(a, b) and not a.requires_grad and torch.isfinite(a).all()


def test_tiny_backbone_prefix_grid_and_unloaded_refusal(monkeypatch):
    bb = SP.FrozenSpatialBackbone('dinov3_b16', '', 224)
    assert bb.prefix == 5 and bb.n_patches == 196 and not any(p.requires_grad for p in bb.parameters())
    tok = bb(torch.rand(3, 3, 212, 212))                    # resized to 224 inside
    assert tok.shape == (3, 196, bb.dim) and torch.allclose(tok.mean(-1), torch.zeros(3, 196), atol=1e-4)
    assert bb(torch.rand(0, 3, 224, 224)).shape == (0, 196, bb.dim)
    b2 = SP.FrozenSpatialBackbone('dinov2_b14', '', 196)
    assert b2(torch.rand(1, 3, 224, 224)).shape == (1, 196, b2.dim)
    with pytest.raises(ValueError):
        SP.FrozenSpatialBackbone('dinov2_b14', '', 224)
    monkeypatch.setattr(SP, 'resolve_weights', lambda path: None)
    nb = SP.FrozenSpatialBackbone('dinov3_b16', '', 224)
    with pytest.raises(RuntimeError, match='no weights'):
        nb(torch.rand(1, 3, 224, 224))
    nb.load_state_dict(bb.state_dict())                    # a checkpoint fills the weights
    assert nb.weights_loaded and torch.allclose(nb(torch.rand(1, 3, 224, 224)).float().std(), torch.tensor(1.0),
                                                 atol=0.2)


def test_real_timm_without_dinov3_raises_a_clear_error(monkeypatch):
    monkeypatch.setattr(SP, '_timm_has', lambda arch: False)
    with pytest.raises(RuntimeError, match='1.0.20'):
        SP.build_timm_model('dinov3_b16', None, 224)


def test_real_backbone_448_784_tokens_same_instance():
    """v11.1 (spec §2.9): the real DINOv3 (timm Eva, RoPE) at 448 px through dynamic_img_size -> 28 x 28 tokens; the
    224 path of the same instance is unaffected."""
    path = os.environ.get('KSP11_SPATIAL_WEIGHTS')
    if not path:
        pytest.skip('set KSP11_SPATIAL_WEIGHTS to the local DINOv3 ViT-B/16 timm weights')
    bb = SP.FrozenSpatialBackbone('dinov3_b16', path, 224)
    assert bb.dynamic and bb.patch == 16
    y = torch.rand(1, 3, 224, 224)
    before = bb(y)
    x = torch.rand(2, 3, 448, 448)
    a, b = bb(x, size=448), bb(x, size=448)
    assert a.shape == (2, 784, 768) and torch.equal(a, b) and torch.isfinite(a).all() and not a.requires_grad
    assert torch.equal(bb(y), before) and before.shape == (1, 196, 768)


def test_tiny_backbone_448_path_and_the_224_path_unchanged():
    bb = SP.FrozenSpatialBackbone('dinov3_b16', '', 224)
    assert bb.dynamic and bb.patch == 16 and bb.n_patches == 196 and bb.tokens_at(448) == 784
    x = torch.rand(2, 3, 224, 224)
    a = bb(x)
    assert torch.equal(a, bb(x, size=None)) and torch.equal(a, bb(x, size=224)) and a.shape == (2, 196, bb.dim)
    t = bb(torch.rand(2, 3, 448, 448), size=448)
    assert t.shape == (2, 784, bb.dim) and torch.isfinite(t).all() and not t.requires_grad
    assert bb(x, size=448).shape == (2, 784, bb.dim)                     # resized to 448 inside
    assert bb(torch.rand(0, 3, 224, 224), size=448).shape == (0, 784, bb.dim)
    assert torch.equal(bb(x), a)                                        # the 448 calls left the 224 path alone
    b2 = SP.FrozenSpatialBackbone('dinov2_b14', '', 196)
    assert b2(torch.rand(1, 3, 224, 224), size=392).shape == (1, 784, b2.dim)
    big = SP.FrozenSpatialBackbone('dinov3_b16', '', 448)
    assert big.n_patches == 784 and big(torch.rand(1, 3, 448, 448)).shape == (1, 784, big.dim)
    with pytest.raises(ValueError):
        SP.FrozenSpatialBackbone('dinov3_b16', '', 336)
    with pytest.raises(ValueError):
        bb(x, size=440)                                                  # not a multiple of the patch
    bb.dynamic = False                                                   # a model without dynamic_img_size
    with pytest.raises(ValueError, match='dynamic'):
        bb(x, size=448)
    assert torch.equal(bb(x), a)


def _fake_encoder_with_eval_transform(key='agentview_rgb'):
    from types import SimpleNamespace as NS
    tv = pytest.importorskip('torchvision')
    tf = nn.Sequential(tv.transforms.CenterCrop(int(224 * 0.95)), tv.transforms.Resize(224, antialias=True))
    return NS(obs_encoder=NS(prompt_obs_encoder=NS(key_eval_transform_map={key: tf}))), tf


def test_prepare_corr_is_the_deterministic_eval_transform_and_matches_patch_of_pixel():
    """prepare_corr = BPP's eval CenterCrop + Resize (no random draw, also while training) + resize to the corr input;
    a blob drawn at (u, v) of a 256 frame lands where spatial.corr_coords_of_pixel says after the REAL ops (the dataset's
    256 -> 224 F.interpolate, torchvision CenterCrop / Resize, prepare_corr's resize)."""
    enc, tf = _fake_encoder_with_eval_transform()
    assert SP.eval_crop_size(enc, 'agentview_rgb') == 212 and SP.eval_crop_size(enc, 'nope') is None
    img = torch.rand(3, 3, 224, 224)
    st = torch.get_rng_state()
    out = SP.prepare_corr(img, 'agentview_rgb', enc, 448)
    assert torch.equal(torch.get_rng_state(), st)                        # no random number drawn
    ref = torch.nn.functional.interpolate(tf(img), size=(448, 448), mode='bilinear', align_corners=False,
                                          antialias=True)
    assert out.shape == (3, 3, 448, 448) and torch.allclose(out, ref) and torch.equal(out, SP.prepare_corr(
        img, 'agentview_rgb', enc, 448))
    assert SP.prepare_corr(img[:0], 'agentview_rgb', enc, 448).shape == (0, 3, 448, 448)
    assert SP.prepare_corr(img, 'agentview_rgb', enc, 224).shape == (3, 3, 224, 224)
    for i, j in ((40, 200), (128, 128), (215, 37), (90, 60)):
        im = torch.zeros(1, 3, 256, 256)
        im[..., i - 1:i + 2, j - 1:j + 2] = 1.0
        x224 = torch.nn.functional.interpolate(im, size=(224, 224), mode='bilinear', align_corners=False)
        q = SP.prepare_corr(x224, 'agentview_rgb', enc, 448)[0, 0].double()
        w = q / q.sum()
        rows, cols = torch.meshgrid(torch.arange(448.0), torch.arange(448.0), indexing='ij')
        centroid = np.array([float((w * (cols + 0.5)).sum()), float((w * (rows + 0.5)).sum())])
        xy, ins = SP.corr_coords_of_pixel([j + 0.5, i + 0.5], 448)
        assert ins and np.allclose(centroid, xy, atol=0.35), (i, j, centroid, xy)


# ------------------------------------------------------------------------------------------------ slow pathway
KINDS10 = ['first', 'grasp', 'transit_start', 'release', 'transit_end', 'grasp', 'release', 'random', 'random', 'last']


def _slow(cfg=None, d_feat=32, d=48):
    c = C11.resolve(dict(SMALL, **(cfg or {})))
    torch.manual_seed(0)
    return SlowPathway(c, d_feat, d, perceiver_heads=4, dropout=0.0).eval(), c


def make_kf(slow, grid, d_feat=32, kinds_list=KINDS10, seed=0):
    g = torch.Generator().manual_seed(seed)
    Cn, Np = len(kinds_list), grid * grid
    X = torch.randn(Cn, Np, d_feat, generator=g)
    kinds = torch.as_tensor([KF.type_index(k) for k in kinds_list])
    p = np.linspace(0.0, 2.0, Cn)
    F_ = torch.rand(Cn, Np, generator=g)
    F_hat = F_ / F_.amax(-1, keepdim=True)
    gg, log_g = slow.candidate_gates(kinds, torch.zeros(Cn), torch.rand(Cn, generator=g), X.mean(1),
                                     torch.as_tensor(KF.frac(p), dtype=torch.float32))
    vA = slow.prompt_view(X, kinds, 0, F_hat if slow.footprint else None, grid, p, log_g)
    widx = torch.nonzero((kinds == KF.type_index('grasp')) | (kinds == KF.type_index('release'))).reshape(-1)
    XW = torch.randn(len(widx), Np, d_feat, generator=g)
    vW = slow.prompt_view(XW, kinds[widx], 1, None, grid, p[widx.numpy()], log_g[widx])
    return dict(views=[vA, vW], g=gg, log_g=log_g, wrist_idx=widx, kinds=kinds)


def make_corr(slow, kf, kinds_list=KINDS10, d_feat=32, grid=28, seed=1):
    """kf + the v11.1 explicit path's prompt side (corr_view per view): agentview key frames of the CORR_KINDS
    candidates with random footprints, wrist key frames of the corr candidates among the wrist frames (uniform omega)."""
    g = torch.Generator().manual_seed(seed)
    kinds = kf['kinds']
    N = grid * grid
    cand = [j for j, k in enumerate(kinds_list) if k in KF.CORR_KINDS]
    F_ = torch.rand(len(cand), N, generator=g)
    vA = slow.corr_view(torch.randn(len(cand), N, d_feat, generator=g), F_ / F_.amax(-1, keepdim=True), kinds[cand],
                        cand, cand)
    widx = kf['wrist_idx'].tolist()
    wpos = [i for i, j in enumerate(widx) if kinds_list[j] in KF.CORR_KINDS]
    wc = [widx[i] for i in wpos]
    vW = slow.corr_view(torch.randn(len(wc), N, d_feat, generator=g), None, kinds[wc], wc, wpos)
    return dict(kf, corr=dict(views=[vA, vW]))


@pytest.mark.parametrize('corr', ['learned', 'frozen'])
@pytest.mark.parametrize('grid', [14, 7])
def test_slow_pathway_shapes_c10_zero_gates_and_budget_branch(grid, corr):
    slow, cfg = _slow(dict(gate_init='zero', corr=corr))       # legacy tanh gates
    kf = make_kf(slow, grid)
    assert kf['views'][0]['C'] == 10 and kf['views'][1]['C'] == 4 and kf['views'][0]['N_p'] == grid * grid
    assert torch.allclose(kf['g'], torch.sigmoid(torch.tensor(-2.0)).expand(10))       # b_g = -2, zero-init last layer
    cur = dict(A=torch.randn(B, 196, 32), W=torch.randn(B, 196, 32))
    cur_corr = None
    n_a = n_w = None
    if corr == 'learned':                                   # v11.0: the readout over every candidate
        assert slow.readout is not None and slow.corr is None and slow.n_zero_residual == 0
        n_a, n_w = 10, 4
    else:                                                   # v11.1: CORR_KINDS only (no first / last), 28 x 28 grid
        assert slow.readout is None and isinstance(slow.corr, Correspondence) and slow.corr.adapter is None
        kf = make_corr(slow, kf)
        cur_corr = dict(A=torch.randn(B, 784, 32), W=torch.randn(B, 784, 32))
        n_a, n_w = 8, 4
    p_t = torch.tensor([0.0, 0.7, 1.9])
    with torch.no_grad():
        res = slow(kf, cur, p_t, cur_corr=cur_corr)
    assert res['Z'].shape == (B, 4, 48) and res['R'].shape == (B, 10, 48)
    assert float(res['Z'].abs().max()) == 0.0 and float(res['R'].abs().max()) == 0.0         # tanh(0) = 0 (P7)
    va, vw = res['views']
    assert va['kappa'].shape == (B, n_a) and vw['kappa'].shape == (B, n_w)
    for v in (va, vw):
        assert float(v['kappa'].min()) >= 0.0 and float(v['kappa'].max()) <= 1.0
        assert float(v['m'].min()) >= 0.0 and float(v['m'].max()) <= 1.0
        if corr == 'frozen':
            assert v['m_hard'].shape == v['m'].shape and float(v['H'].min()) >= 0.0 and float(v['H'].max()) <= 1.0
            assert v['q'].shape == (B, v['corr_C'], 784) and torch.allclose(v['heat'].sum(-1), torch.ones(B, v['corr_C']))
    assert va['valid'].all() and vw['valid'][:, :2].all() and not vw['valid'][:, 2:].any()   # wrist: grasp / release
    with torch.no_grad():
        slow.a_1.fill_(0.3)
        slow.a_2.fill_(0.3)
        res = slow(kf, cur, p_t, cur_corr=cur_corr)
    assert float(res['Z'].abs().max()) > 0 and float(res['R'][:, :5].abs().min()) > 0
    assert float(res['R'][:, 5 + 2:].abs().max()) == 0.0          # wrist transit / random slots stay empty
    assert torch.allclose(res['gammas'][0], torch.tanh(torch.tensor(0.3)))
    if corr == 'frozen':                                    # no current tokens at corr_input -> empty explicit slots
        with torch.no_grad():
            res0 = slow(kf, cur, p_t)
        assert float(res0['R'].abs().max()) == 0.0 and float(res0['Z'].abs().max()) > 0


def _corr(mode='frozen', d_feat=32, d=48, **kw):
    torch.manual_seed(0)
    return Correspondence(d_feat, d, mode=mode, heads=4, **kw).eval()


KINDS4 = torch.as_tensor([KF.type_index(k) for k in ('grasp', 'release', 'transit_start', 'random')])


def test_correspondence_matches_the_numpy_twin_and_the_frozen_path_has_no_grad():
    co = _corr('frozen', tau=0.05, alpha=8.0)
    g = torch.Generator().manual_seed(3)
    Xk = torch.randn(4, 784, 32, generator=g)
    Xc = torch.randn(2, 784, 32, generator=g).requires_grad_(True)
    F_ = torch.rand(4, 784, generator=g)
    F_hat = F_ / F_.amax(-1, keepdim=True)
    keys = co.keys(Xk, F_hat, KINDS4)
    out = co(Xc, keys, torch.full((4,), 0.3))
    q_np = KF.dual_softmax_q_np(Xc.detach().numpy(), Xk.numpy(), KF.omega_np(F_hat.numpy(), 784, 8.0), 0.05)
    st = KF.corr_stats_np(q_np)
    assert out['q'].shape == (2, 4, 784) and np.allclose(out['q'].numpy(), q_np, atol=1e-5)
    for k in ('kappa', 'm_soft', 'm_hard', 'H', 'heat'):
        assert np.allclose(out[k].numpy(), st[k], atol=1e-4), k
    assert out['r'].shape == (2, 4, 48) and out['heat'].shape == (2, 4, 49) and keys['grid'] == 28
    assert not out['q'].requires_grad and not keys['Kn'].requires_grad and out['r'].requires_grad
    out['r'].sum().backward()
    assert Xc.grad is None and all(p.grad is not None for p in co.mlp_r.parameters())
    assert co.adapter is None and {n.split('.')[0] for n, _ in co.named_parameters()} == {'mlp_r'}
    assert co.mlp_r.fc1.in_features == 2 * 32 + 1 + 1 + 49 + len(KF.KINDS)                  # g is not an input
    assert _corr('frozen', gate_input=True).mlp_r.fc1.in_features == co.mlp_r.fc1.in_features + 1
    assert torch.allclose(omega_from_footprint(None, 784, alpha=8.0, C=3), torch.full((3, 784), 1 / 784))
    hard = omega_from_footprint(F_hat, 784, alpha=8.0, mode='hard', thr=0.25)
    assert torch.allclose(hard, torch.as_tensor(KF.omega_np(F_hat.numpy(), 784, 8.0, 'hard', 0.25), dtype=torch.float32))
    assert torch.allclose(keys['omega'], torch.as_tensor(KF.omega_np(F_hat.numpy(), 784, 8.0), dtype=torch.float32),
                          atol=1e-6)
    with pytest.raises(ValueError):
        co(torch.randn(2, 196, 32), keys)                                # current and key grids differ


def test_correspondence_adapter_is_the_identity_at_init():
    fz, la = _corr('frozen'), _corr('learned_aux')
    la.mlp_r.load_state_dict(fz.mlp_r.state_dict())
    assert isinstance(la.adapter, CorrAdapter)
    assert all(float(lin.weight.abs().max()) == 0.0 for lin in (la.adapter.attn.out_proj, la.adapter.ffn.fc2))
    g = torch.Generator().manual_seed(4)
    Xk, Xc = torch.randn(4, 196, 32, generator=g), torch.randn(2, 196, 32, generator=g)
    assert torch.equal(la.adapter(Xc), Xc)
    a = fz(Xc, fz.keys(Xk, None, KINDS4), torch.ones(4))
    b = la(Xc, la.keys(Xk, None, KINDS4), torch.ones(4))
    for k in ('q', 'kappa', 'm_soft', 'm_hard', 'H', 'heat', 'r'):
        assert torch.allclose(a[k], b[k], atol=1e-6), k
    assert b['q'].requires_grad and not a['q'].requires_grad


def test_correspondence_exact_match_recovers_u_star():
    """Key patch v* of candidate 2 = current patch u* of row 1 and omega one-hot at v* (hard mask): argmax q = u*,
    kappa ~ 1 at a small tau, m_hard = the centre of u*."""
    co = Correspondence(64, 48, mode='frozen', tau=0.01, omega='hard', hard_thr=0.25, heads=4).eval()
    g = torch.Generator().manual_seed(5)
    Xc, Xk = torch.randn(2, 784, 64, generator=g), torch.randn(3, 784, 64, generator=g)
    u_star, v_star = 17 * 28 + 5, 3 * 28 + 20
    Xk[2, v_star] = Xc[1, u_star]
    F_hat = torch.zeros(3, 784)
    F_hat[2, v_star] = 1.0
    keys = co.keys(Xk, F_hat, KINDS4[:3])
    assert float(keys['omega'][2, v_star]) == 1.0 and torch.allclose(keys['omega'][0], torch.full((784,), 1 / 784))
    out = co(Xc, keys, torch.ones(3))
    assert int(out['q'][1, 2].argmax()) == u_star and float(out['kappa'][1, 2]) > 0.99
    assert torch.allclose(out['m_hard'][1, 2], torch.as_tensor(KF.patch_centres(28)[u_star], dtype=torch.float32))
    assert float(out['H'][1, 2]) < 0.02


def test_aux_loss_decreases_on_a_gradient_step_through_the_adapter():
    co = _corr('learned_aux').train()
    g = torch.Generator().manual_seed(6)
    Xk, Xc = torch.randn(4, 196, 32, generator=g), torch.randn(3, 196, 32, generator=g)
    tgt = torch.randint(0, 196, (3, 4), generator=g)
    tgt[0, 1] = -1

    def loss():
        out = co(Xc, co.keys(Xk, None, KINDS4), torch.ones(4))
        return Correspondence.aux_loss(out['q'], out['kappa'], tgt), out
    l0, out = loss()
    assert np.isclose(float(l0), KF.aux_loss_np(out['q'].detach().numpy(), tgt.numpy()), rtol=1e-4)
    l0.backward()
    assert all(p.grad is None for p in co.mlp_r.parameters())           # the aux loss does not reach MLP_r
    params = [p for p in co.adapter.parameters() if p.grad is not None]
    gn = torch.sqrt(sum((p.grad.double() ** 2).sum() for p in params))
    assert float(gn) > 0 and float(co.adapter.ffn.fc2.weight.grad.abs().max()) > 0
    with torch.no_grad():
        for p in params:
            p -= (0.02 * p.grad / gn).to(p.dtype)
    l1, _ = loss()
    assert float(l1) < float(l0), (float(l0), float(l1))
    z = Correspondence.aux_loss(out['q'], out['kappa'], torch.full((3, 4), -1))
    assert float(z) == 0.0 and z.requires_grad
    v = torch.ones(3, 4, dtype=torch.bool)
    v[:, 0] = False
    assert np.isclose(float(Correspondence.aux_loss(out['q'], out['kappa'], tgt, v)),
                      KF.aux_loss_np(out['q'].detach().numpy(), np.where(v.numpy(), tgt.numpy(), -1)), rtol=1e-4)


def test_matcher_zero_residual_is_the_identity_at_init():
    slow, _ = _slow(dict(matcher_init='zero_residual'))
    assert slow.n_zero_residual == 4 * len(slow.matcher.blocks)
    for blk in slow.matcher.blocks:
        assert all(float(lin.weight.abs().max()) == 0.0 and float(lin.bias.abs().max()) == 0.0
                   for lin in residual_outputs(blk))
    g = torch.Generator().manual_seed(7)
    K, Q = torch.randn(3, 49, 64, generator=g), torch.randn(2, 196, 64, generator=g)
    keys = slow.matcher.encode_keys(K)
    assert torch.equal(keys['final'], K) and all(torch.equal(m, K) for m in keys['mids'])
    with torch.no_grad():
        Qp, mass = slow.matcher(Q, keys, p_q=torch.tensor([0.1, 0.9]), p_k=torch.linspace(0, 2, 3 * 49),
                                logit_bias=torch.zeros(3 * 49), last_weights=True)
    assert torch.equal(Qp, Q) and mass.shape == (2, 3 * 49)             # the attention itself is still computed
    d, _ = _slow(dict(matcher_init='default'))
    assert d.n_zero_residual == 0 and float(d.matcher.blocks[0].ffn.fc2.weight.abs().max()) > 0
    lr, _ = _slow(dict(corr='learned', matcher_init='zero_residual'))  # corr: learned forces matcher_init default
    assert lr.n_zero_residual == 0 and lr.readout is not None


def test_dual_softmax_recovers_an_identity_correspondence():
    ro = DualSoftmaxReadout(16, tau0=0.05, alpha0=50.0, beta0=0.0).eval()
    g = torch.Generator().manual_seed(1)
    Kp = torch.randn(1, 196, 64, generator=g)
    Qp = Kp.clone()                                        # current patch u == key patch u
    vstar = 3 * 14 + 10
    F_hat = torch.zeros(1, 196)
    F_hat[0, vstar] = 1.0
    with torch.no_grad():
        kappa, m, omega = ro.correspond(Qp, Kp, F_hat, None)
    centre = torch.as_tensor(KF.patch_centres(14)[vstar], dtype=torch.float32)
    assert float(omega[0, 0, vstar]) > 0.99 and float(kappa[0, 0]) > 0.5
    assert torch.allclose(m[0, 0], centre, atol=0.03)
    _, _, om = ro.correspond(Qp, Kp, torch.ones(1, 196), None)
    assert torch.allclose(om.sum(-1), torch.ones(1, 1))


def test_attention_mass_equals_the_explicit_weights():
    slow, _ = _slow()
    blk = slow.matcher.blocks[0]
    q = torch.randn(2, 196, 64)
    kv = torch.randn(1, 3 * 49, 64)
    p_q, p_k = torch.tensor([0.2, 1.4]), torch.linspace(0, 2, 3 * 49)
    bias = torch.log(torch.full((3 * 49,), 0.3))
    with torch.no_grad():
        _, w = blk.cross(q, kv, None, p_q=p_q, p_keys=p_k, logit_bias=bias[None], need_weights=True,
                         average_attn_weights=True, force_paired=True)
        m = attention_mass(blk.cross, q, kv, p_q, p_k, bias[None], rows=1)
    assert torch.allclose(m, w.float().mean(1), atol=1e-5) and torch.allclose(m.sum(-1), torch.ones(2), atol=1e-5)


def test_select_explicit_matches_the_numpy_twin():
    kinds = torch.as_tensor([KF.type_index(k) for k in KINDS10])
    g = torch.Generator().manual_seed(2)
    kappa, gg, r = torch.rand(3, 10, generator=g), torch.rand(10, generator=g), torch.randn(3, 10, 5, generator=g)
    s, v, c = select_explicit(kinds, kappa, gg, r)
    sn, vn, cn = KF.select_explicit_np(kinds.numpy(), kappa.numpy(), gg.numpy(), r.numpy())
    assert np.allclose(s.numpy(), sn, atol=1e-6) and np.array_equal(v.numpy(), vn) and np.array_equal(c.numpy(), cn)


# ------------------------------------------------------------------------------------------------ encoder (eval)
def test_cond_is_l2_then_zeros_at_init_and_trace_keys():
    v11 = _eval(build(KSP11ObsEncoder, dict(gate_init='zero')))           # legacy tanh gates
    l2 = _eval(build(KSP10ObsEncoder, l2_view()))
    l2.load_state_dict(shared_state(v11), strict=True)
    assert tuple(v11.output_shape()) == (1, 36 * D) and tuple(l2.output_shape()) == (1, 22 * D)
    assert v11.cond_layout() == dict(l2=22 * D, slow=4 * D, explicit=10 * D)
    pol = _policy(v11)
    assert int(pol.obs_feature_dim) == 36 * D and pol.cond_layout() == v11.cond_layout()
    prompt, obs = inputs()
    with torch.no_grad():
        v11.prompt(prompt)
        a, meta = v11(dict(obs), need_weights=True)
        l2.prompt(prompt)
        b, _ = l2(dict(obs), need_weights=True)
    assert a.shape == (B, 36 * D) and torch.equal(a[:, :22 * D], b)
    assert int(torch.count_nonzero(a[:, 22 * D:])) == 0
    tr = v11.trace
    for k in CONTRACT_KEYS:
        assert k in tr, k
    C = len(tr['ksp11_kind'])
    assert tr['ksp11_gates'].tolist() == [0.0, 0.0] and np.allclose(tr['ksp11_g'], 1 / (1 + np.exp(2.0)), atol=1e-6)
    assert tr['ksp11_kappa'].shape == (B, C) and tr['ksp11_m'].shape == (B, C, 2)
    # v11.1 (corr frozen): kappa / m / m_hard / H of the explicit candidates, NaN for first / last
    explicit = np.isin(tr['ksp11_kind'], [KF.type_index(k) for k in KF.CORR_KINDS])
    assert tr['ksp11_m_hard'].shape == (B, C, 2) and tr['ksp11_H'].shape == (B, C)
    assert np.isfinite(tr['ksp11_kappa'][:, explicit]).all() and np.isnan(tr['ksp11_kappa'][:, ~explicit]).all()
    assert np.isnan(tr['ksp11_m'][:, ~explicit]).all() and np.isfinite(tr['ksp11_H'][:, explicit]).all()
    assert tr['ksp11_kappa_w'].shape == (B, 2) and np.isfinite(tr['ksp11_kappa_w']).all()    # wrist: grasp / release
    assert tr['ksp11_attn_kind'].shape == (B, 7) and np.allclose(tr['ksp11_attn_kind'].sum(1), 1.0, atol=1e-4)
    kinds = [KF.KINDS[int(k)] for k in tr['ksp11_kind']]
    assert kinds.count('grasp') == 1 and kinds.count('release') == 1
    assert kinds.count('random') == expected_random(tr) and 'first' in kinds and 'last' in kinds
    assert isinstance(tr['ksp11_n_transit'], int) and tr['ksp11_n_transit'] >= 1
    info = v11.compiled_info['ksp11']
    assert info['C'] == C and info['C_wrist'] == 2 and sorted(s for s in info['native_steps'] if s is not None) == [25, 105]
    with torch.no_grad():                                   # non-zero gates: the slow slots appear, L2 unchanged
        v11.ksp11_slow.a_1.fill_(0.5)
        v11.ksp11_slow.a_2.fill_(0.5)
        a2, _ = v11(dict(obs), need_weights=True)     # same attention path as b (need_weights=False differs by ~2e-7)
    assert torch.equal(a2[:, :22 * D], b) and float(a2[:, 22 * D:].abs().max()) > 0


@pytest.mark.parametrize('corr', ['frozen', 'learned'])
def test_prompt_compiles_the_key_frames_once_per_rollout(corr):
    enc = _eval(build(KSP11ObsEncoder, dict(corr=corr)))
    calls = dict(compile=0, phi=0, phi_corr=0)
    oc, op, oq = enc._compile_keyframes, enc._phi, enc._phi_corr

    def c(*a, **k):
        calls['compile'] += 1
        return oc(*a, **k)

    def p(*a, **k):
        calls['phi'] += 1
        return op(*a, **k)

    def q(*a, **k):
        calls['phi_corr'] += 1
        return oq(*a, **k)
    enc._compile_keyframes, enc._phi, enc._phi_corr = c, p, q
    prompt, obs = inputs()
    with torch.no_grad():
        enc.prompt(prompt)
        for _ in range(3):
            out, _ = enc(dict(obs))
    # v11.1: one 448-px forward per view at compile (the explicit key frames) and per call (the current frames)
    n_corr = 2 + 3 * 2 if corr == 'frozen' else 0
    assert calls == dict(compile=1, phi=2 + 3 * 2, phi_corr=n_corr) and out.shape == (B, 36 * D)


@pytest.mark.parametrize('budget,pooled', [(196, True), (100000, False)])
def test_budget_rule_in_the_encoder(budget, pooled):
    enc = _eval(build(KSP11ObsEncoder, dict(patch_budget=budget)))
    prompt, obs = inputs()
    with torch.no_grad():
        enc.prompt(prompt)
        out, _ = enc(dict(obs))
    info = enc._cache['kf']['info']
    assert info['budget'] is pooled and info['grid'] == (7 if pooled else 14)
    assert info['tokens'] == (info['C'] + info['C_wrist']) * info['grid'] ** 2
    assert enc._cache['kf']['views'][0]['N_p'] == info['grid'] ** 2 and bool(enc.trace['ksp11_budget']) is pooled
    assert torch.isfinite(out).all()


def test_augmented_prompt_maps_events_through_src_map_and_metadata_fallback():
    enc = _eval(build(KSP11ObsEncoder, {}))
    src = np.array([0, 1, 1, 1, 2, 3, 4, 5])                # a pause repeats source chunk 1
    prompt, obs = inputs(events=[(25, 'grasp'), (65, 'release'), (150, 'grasp')], src_map=src)
    with torch.no_grad():
        enc.prompt(prompt)
    info = enc._cache['kf']['info']
    nat = {s: ch for s, ch, k in zip(info['native_steps'], info['chunks'], info['kinds']) if s is not None}
    assert nat == {25: 1, 65: 5}                            # source chunk 3 -> prompt chunk 5; chunk 7 absent -> skipped
    assert info['n_events'] == 3 and info['n_events_used'] == 2
    blk = dict(prompt['metadata']['ksp11_kf'])
    blk.pop('src_map')
    prompt['metadata'] = dict(prompt['metadata'], ksp11_kf=blk, ksp9_src_chunk=torch.as_tensor(src))
    enc.reset()
    with torch.no_grad():
        enc.prompt(prompt)
    assert enc._cache['kf']['info']['native_steps'] == info['native_steps']


def test_missing_block_or_seed_is_an_error():
    enc = _eval(build(KSP11ObsEncoder, {}))
    prompt, obs = inputs(kf=False)
    with pytest.raises(ValueError, match='ksp11_kf'):
        with torch.no_grad():
            enc.prompt(prompt)
    enc.reset()
    prompt, obs = inputs()                                  # kf block with its seed (kf_block seed=True default)
    prompt['metadata']['ksp11_kf'].pop('seed')
    with pytest.raises(ValueError, match='seed'):
        with torch.no_grad():
            enc.prompt(prompt)
    enc0 = _eval(build(KSP11ObsEncoder, dict(kf_random=0)))
    with torch.no_grad():
        enc0.prompt(prompt)                                 # no random controls: no seed needed
    assert 'random' not in enc0._cache['kf']['info']['kinds']


def test_slow_off_is_exactly_l2():
    off = build(KSP11ObsEncoder, dict(slow='off'))
    assert off.ksp11_spatial is None and off.ksp11_slow is None and not off.ksp11_parameter_names()
    assert tuple(off.output_shape()) == (1, 22 * D) and off.cond_layout() == dict(l2=22 * D, slow=0, explicit=0)
    l2 = build(KSP10ObsEncoder, l2_view())
    l2.load_state_dict(off.state_dict(), strict=True)
    _eval(off)
    _eval(l2)
    prompt, obs = inputs(kf=False)                          # slow off needs no key-frame block
    with torch.no_grad():
        off.prompt(prompt)
        a, _ = off(dict(obs))
        l2.prompt(prompt)
        b, _ = l2(dict(obs))
    assert torch.equal(a, b)
    po, pl = _policy(build(KSP11ObsEncoder, dict(slow='off'), p_drop=0.1)), _policy(build(KSP10ObsEncoder, l2_view(), p_drop=0.1))
    po.load_state_dict(pl.state_dict(), strict=True)
    po.train()
    pl.train()
    batch = _batch()
    torch.manual_seed(5)
    la = pl.compute_loss(batch)
    torch.manual_seed(5)
    lb = po.compute_loss(batch)
    assert torch.equal(la, lb)


# ------------------------------------------------------------------------------------------------ training
def test_l2_regression_at_fresh_init_cond_loss_and_rng_isolation():
    """P7 / spec §3.5 (legacy gate_init zero): slow on, a_1 = a_2 = 0: cond = [L2 cond ; zeros], loss = L2's (U-Net cond
    columns copied), and the global RNG stream after the step is L2's (the slow path draws from its own stream)."""
    v11 = build(KSP11ObsEncoder, dict(gate_init='zero'), p_drop=0.1)
    l2 = build(KSP10ObsEncoder, l2_view(), p_drop=0.1)
    l2.load_state_dict(shared_state(v11), strict=True)
    p11, p2 = _policy(v11), _policy(l2)
    copy_l2_unet(p2, p11)
    conds = {}
    for name, p in (('l2', p2), ('v11', p11)):
        orig = p.diffusion_loss
        p.diffusion_loss = (lambda o, nm: (lambda cond, native: (conds.__setitem__(nm, cond.detach().clone()),
                                                                 o(cond, native))[1]))(orig, name)
        p.train()
    batch = _batch()
    torch.manual_seed(7)
    la = p2.compute_loss(batch)
    ra = torch.rand(4)
    torch.manual_seed(7)
    lb = p11.compute_loss(batch)
    rb = torch.rand(4)
    # the cond is compared exactly below; the loss differs only by the GEMM accumulation over a longer cond (zero
    # columns): fp32 relative 1e-5
    assert torch.allclose(la, lb, rtol=1e-5, atol=0), (float(la), float(lb))
    assert torch.equal(ra, rb)
    assert conds['v11'].shape == (B, 36 * D) and torch.equal(conds['v11'][:, :22 * D], conds['l2'])
    assert int(torch.count_nonzero(conds['v11'][:, 22 * D:])) == 0


def test_zero_weight_p7_through_zero_unet_columns():
    """Fable 2026-10-19 fix: gates fixed at 1, the new U-Net cond columns zero-initialised. Step 0: the cond's L2 dims equal
    L2's, its slow / explicit dims are non-zero, every U-Net cond Linear's new columns are exactly 0, and the loss and the
    global RNG stream equal L2's."""
    v11 = build(KSP11ObsEncoder, {}, p_drop=0.1)
    l2 = build(KSP10ObsEncoder, l2_view(), p_drop=0.1)
    l2.load_state_dict(shared_state(v11), strict=True)
    p11, p2 = _policy(v11), _policy(l2)
    assert p11.ksp11_zeroed_cond_layers > 0
    copy_l2_unet(p2, p11)                                   # L2 columns copied, the new columns stay 0
    extra = v11.cond_layout()['slow'] + v11.cond_layout()['explicit']
    cl = [m for n, m in p11.model.named_modules() if n.endswith('cond_encoder.1')]
    assert len(cl) == p11.ksp11_zeroed_cond_layers
    assert all(float(m.weight[:, m.in_features - extra:].abs().max()) == 0.0 for m in cl)
    conds = {}
    for name, p in (('l2', p2), ('v11', p11)):
        orig = p.diffusion_loss
        p.diffusion_loss = (lambda o, nm: (lambda cond, native: (conds.__setitem__(nm, cond.detach().clone()),
                                                                 o(cond, native))[1]))(orig, name)
        p.train()
    batch = _batch()
    torch.manual_seed(7)
    la = p2.compute_loss(batch)
    ra = torch.rand(4)
    torch.manual_seed(7)
    lb = p11.compute_loss(batch)
    rb = torch.rand(4)
    assert torch.allclose(la, lb, rtol=1e-5, atol=0), (float(la), float(lb))
    assert torch.equal(ra, rb)
    assert conds['v11'].shape == (B, 36 * D) and torch.equal(conds['v11'][:, :22 * D], conds['l2'])
    assert int(torch.count_nonzero(conds['v11'][:, 22 * D:26 * D])) > 0          # Z enters (gamma_1 = 1)


@pytest.mark.parametrize('gate', ['zero_weight', 'zero'])
def test_slow_pathway_gradient_after_one_update(gate):
    """The deadlock of K11_P1_screen and its fix (v11.0 path, corr: learned). Step 0: the slow pathway gets no gradient
    in both modes (zero_weight: W_new = 0 blocks the path back; zero: tanh(a) = 0). zero_weight: W_new itself gets a
    gradient, and after one update of W_new a second backward reaches the slow pathway (matcher tokenizer, Perceiver,
    candidate gate). zero: W_new gets no gradient (its input is 0), so after the same update the slow pathway still gets
    none."""
    enc = build(KSP11ObsEncoder, dict(gate_init=gate, corr='learned'), p_drop=0.0)
    pol = _policy(enc, dict(total_train_steps=100))
    pol.train()
    pol.ksp_step.fill_(50)
    extra = enc.cond_layout()['slow'] + enc.cond_layout()['explicit']
    cl = [m for n, m in pol.model.named_modules() if n.endswith('cond_encoder.1')]
    s = enc.ksp11_slow
    probe = dict(queries=s.perceiver.queries, W_in=s.tokenizer.W_in.weight, gate_last=s.gate.mlp[-1].weight)   # the gate MLP last layer is zero-initialised: it is the first gate layer to get a gradient
    batch = _batch(src_in_block=False)
    torch.manual_seed(3)
    pol.compute_loss(batch).backward()
    w_new_grad = [float(m.weight.grad[:, m.in_features - extra:].abs().max()) for m in cl]
    assert all(p.grad is None or float(p.grad.abs().max()) == 0.0 for p in probe.values())
    with torch.no_grad():                                   # one plain SGD update of the U-Net cond Linear weights
        for m in cl:
            m.weight -= 1.0 * m.weight.grad
    pol.zero_grad(set_to_none=True)
    torch.manual_seed(3)
    pol.compute_loss(batch).backward()
    second = {k: (0.0 if p.grad is None else float(p.grad.abs().max())) for k, p in probe.items()}
    if gate == 'zero_weight':
        assert all(x > 0 for x in w_new_grad), w_new_grad
        assert all(x > 0 for x in second.values()), second
    else:
        assert all(x == 0.0 for x in w_new_grad), w_new_grad
        assert all(x == 0.0 for x in second.values()), second


def test_v11_1_gradient_order_under_zero_weight_and_zero_residual():
    """v11.1 defaults (corr frozen, matcher_init zero_residual, readout_gate_input off, gate_init zero_weight). Step 0:
    only W_new. After an update of W_new: the Perceiver queries, W_in (the identity matcher passes the current tokens
    through) and MLP_r of the explicit path; the candidate gate's only gradient path (log g in the cross-attention
    logits) is still blocked by the zero cross out_proj, which itself gets a gradient. After an update of the cross
    out_proj as well, the candidate gate gets a gradient: no deadlock, just a two-step order."""
    enc = build(KSP11ObsEncoder, {}, p_drop=0.0)
    pol = _policy(enc, dict(total_train_steps=100))
    pol.train()
    pol.ksp_step.fill_(50)
    s = enc.ksp11_slow
    assert s.n_zero_residual > 0 and s.corr is not None and not s.corr.gate_input
    extra = enc.cond_layout()['slow'] + enc.cond_layout()['explicit']
    cl = [m for n, m in pol.model.named_modules() if n.endswith('cond_encoder.1')]
    cross = [b.cross.out_proj for b in s.matcher.blocks]
    probe = dict(queries=s.perceiver.queries, W_in=s.tokenizer.W_in.weight, mlp_r=s.corr.mlp_r.fc1.weight,
                 gate_last=s.gate.mlp[-1].weight)
    batch = _batch(src_in_block=False)

    def grads():
        pol.zero_grad(set_to_none=True)
        torch.manual_seed(3)
        pol.compute_loss(batch).backward()
        return {k: (0.0 if p.grad is None else float(p.grad.abs().max())) for k, p in probe.items()}
    first = grads()
    assert all(x == 0.0 for x in first.values()), first
    assert all(float(m.weight.grad[:, m.in_features - extra:].abs().max()) > 0 for m in cl)
    with torch.no_grad():
        for m in cl:
            m.weight -= 1.0 * m.weight.grad
    second = grads()
    assert second['queries'] > 0 and second['W_in'] > 0 and second['mlp_r'] > 0, second
    assert second['gate_last'] == 0.0, second
    assert all(float(o.weight.grad.abs().max()) > 0 for o in cross)
    with torch.no_grad():
        for o in cross:
            o.weight -= 1.0 * o.weight.grad
    third = grads()
    assert third['gate_last'] > 0, third


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA bf16 check')
def test_l2_regression_bf16_cuda():
    v11 = build(KSP11ObsEncoder, {}, p_drop=0.1)
    l2 = build(KSP10ObsEncoder, l2_view(), p_drop=0.1)
    l2.load_state_dict(shared_state(v11), strict=True)
    p11, p2 = _policy(v11).cuda(), _policy(l2).cuda()
    copy_l2_unet(p2, p11)
    p11.train()
    p2.train()
    from behavior_prompting.common.pytorch_util import move_batch_to_device
    batch = move_batch_to_device(_batch(), torch.device('cuda'))
    with torch.autocast('cuda', dtype=torch.bfloat16), torch.no_grad():
        torch.manual_seed(7)
        la = float(p2.compute_loss(batch))
        torch.manual_seed(7)
        lb = float(p11.compute_loss(batch))
    assert abs(la - lb) / max(abs(la), 1e-12) <= 2e-2


@pytest.mark.parametrize('gate,corr', [('zero_weight', 'frozen'), ('zero', 'frozen'), ('zero_weight', 'learned_aux'),
                                       ('zero_weight', 'learned')])
def test_forward_train_reaches_every_parameter_and_logs_the_diagnostics(gate, corr):
    enc = build(KSP11ObsEncoder, dict(gate_init=gate, corr=corr), p_drop=0.1)
    pol = _policy(enc, dict(total_train_steps=100))
    pol.train()
    pol.ksp_step.fill_(50)
    recs = []
    pol._log = recs.append
    loss = pol.compute_loss(_batch(src_in_block=False))     # src_map from ksp9_src_chunk (KSP11Policy)
    loss.backward()
    assert torch.isfinite(loss)
    names = [n for n, p in pol.named_parameters() if p.requires_grad and p.grad is None]
    assert not names, names[:10]                            # DDP: every trainable parameter is reached
    assert not any(p.requires_grad for p in enc.ksp11_spatial.parameters())
    assert not any(p.requires_grad for p in enc.ksp9_world_vit.parameters())
    s = enc.ksp11_slow
    if gate == 'zero':
        assert float(s.a_1.grad.abs()) > 0 and float(s.a_2.grad.abs()) > 0
    else:                       # Fable 2026-10-19: no deadlock - W_new (zero at init) gets a gradient at step 0
        extra = enc.cond_layout()['slow'] + enc.cond_layout()['explicit']
        cl = [m for n, m in pol.model.named_modules() if n.endswith('cond_encoder.1')]
        assert cl and all(float(m.weight[:, m.in_features - extra:].abs().max()) == 0.0 for m in cl)
        assert all(float(m.weight.grad[:, m.in_features - extra:].abs().max()) > 0 for m in cl)
    rec = [r for r in recs if 'l_diff' in r][-1]
    assert abs(rec['loss'] - rec['l_diff']) < 1e-9 and 'l_corr' not in rec   # L_diff only (no label rows)
    g0 = 0.0 if gate == 'zero' else 1.0
    assert rec['ksp11_gamma_1'] == g0 and rec['ksp11_a_2'] == g0 and rec['ksp11_n_transit'] >= 0
    assert 'ksp11_g_first' in rec and 'ksp11_kappa_grasp' in rec and 'ksp11_attn_grasp' in rec
    assert 'ksp11_budget' in rec and rec['ksp11_C'] >= 4
    if corr == 'learned':                                                # v11.0: kappa of every candidate
        assert 'ksp11_kappa_first' in rec and 'ksp11_H_grasp' not in rec and 'ksp11_C_corr' not in rec
    else:                                                                # v11.1: the explicit candidates only
        assert 'ksp11_kappa_first' not in rec and 0.0 <= rec['ksp11_H_grasp'] <= 1.0
        assert rec['ksp11_C_corr'] >= 2 and rec['ksp11_corr_world_frac'] > 0                # world-view key frames
        assert 'ksp11_t_phi_corr' in rec and 'ksp11_t_corr' in rec                          # profiled step
    if corr == 'learned_aux':                                            # A is reached through r (L_diff)
        assert all(p.grad is not None for p in s.corr.adapter.parameters())


def test_optimizer_groups_cover_every_parameter_once():
    enc = build(KSP11ObsEncoder, {})
    pol = _policy(enc, norm=False)
    groups = enc.get_optim_groups(lr=1e-4, weight_decay=1e-6)
    ids = [id(p) for g in groups for p in g['params']]
    assert len(ids) == len(set(ids))
    want = {id(p) for n, p in enc.named_parameters() if not n.endswith('_dummy_variable')}   # BPP's frozen dummies
    assert want <= set(ids)
    assert {id(p) for p in enc.ksp11_spatial.parameters()} <= set(ids)                      # frozen Phi included
    no_decay = {id(p) for g in groups if g['weight_decay'] == 0.0 for p in g['params']}
    s = enc.ksp11_slow
    gates = (s.a_1, s.a_2) if s.gated else ()                 # zero_weight: a_1 / a_2 are constant buffers
    assert s.gated or ('ksp11_slow.a_1' not in dict(enc.named_parameters()))
    ro = (s.readout.log_tau, s.readout.alpha, s.readout.beta) if s.readout is not None else ()   # corr: learned only
    for p in gates + ro + (s.perceiver.queries, s.tokenizer.E_type.weight, s.tokenizer.E_view.weight,
                           s.gate.mlp[-1].bias):
        assert id(p) in no_decay
    assert id(s.tokenizer.W_in.weight) not in no_decay
    from behavior_prompting.train_network.utils.training_utils import validate_optimizer_parameters
    opt = pol.get_optimizer(lr=1e-4, weight_decay=1e-6, betas=[0.95, 0.999])
    validate_optimizer_parameters(opt, pol)


VARIANTS = dict(gate_one=dict(gate_init='one', cand_gate='off'), no_explicit=dict(explicit_readout='off'),
                no_footprint=dict(footprint_prior='off'), no_rope_m=dict(matcher_rope='off'),
                no_wrist=dict(kf_wrist='none'), synthicl=dict(explicit_readout='off', footprint_prior='off',
                                                              cand_gate='off', matcher_rope='off'),
                m3=dict(matcher_layers=3), dinov2=dict(spatial_backbone='dinov2_b14', spatial_input=196, corr_input=448),
                wrist_all=dict(kf_wrist='all'),
                # v11.1 (spec §2.9); corr_input 224 is the default since 748943d, 448 the ablation
                corr_learned=dict(corr='learned'), corr_aux=dict(corr='learned_aux'), corr_224=dict(corr_input=224),
                corr_448=dict(corr_input=448), corr_raw=dict(corr_key_view='raw'), corr_hard=dict(corr_omega='hard'),
                gate_input=dict(readout_gate_input='on'), matcher_default=dict(matcher_init='default'),
                dinov2_224=dict(spatial_backbone='dinov2_b14', spatial_input=196, corr_input=224),
                # v11.1b (brief M2 + amendment): the v11.1 behaviour and single switches back
                v11_1_values=dict(C11.V11_1_VALUES), event_v110=dict(kf_event_rule='v11_0'),
                footprint_v111=dict(footprint_rule='v11_1'), dst_event=dict(corr_dst_frame='event'),
                # v13 (brief M7): the progress-indexed slot selection alone (Z on, matcher on)
                kf_next=dict(kf_select='next'))


@pytest.mark.parametrize('name', sorted(VARIANTS))
def test_ablation_variants_build_and_read(name):
    enc = _eval(build(KSP11ObsEncoder, VARIANTS[name]))
    s = enc.ksp11_slow
    prompt, obs = inputs()
    with torch.no_grad():
        enc.prompt(prompt)
        out, _ = enc(dict(obs))
    assert out.shape == (B, 36 * D) and torch.isfinite(out).all()
    extra = out[:, 22 * D:]
    R = out[:, 26 * D:]
    info = enc._cache['kf']['info']
    if name == 'gate_one':
        assert not s.gated and s.gate is None and float(extra.abs().max()) > 0
        assert 'ksp11_slow.a_1' not in dict(enc.named_parameters())
    else:                        # zero_weight (default): Z / R non-zero; P7 holds through the zero U-Net cond columns
        assert not s.gated and float(extra[:, :4 * D].abs().max()) > 0
    if name in ('no_explicit', 'synthicl'):
        assert s.readout is None and float(R.abs().max()) == 0.0 and float(s.a_2) == 0.0
    if name in ('no_footprint', 'synthicl'):
        assert s.tokenizer.MLP_fp is None and (s.readout is None or float(s.readout.alpha) == 0.0)
        assert s.corr is None or s.corr.alpha == 0.0
        if s.corr is not None:                                  # uniform omega without the footprint prior
            om = enc._cache['kf']['corr']['views'][0]['keys']['omega']
            assert torch.allclose(om, torch.full_like(om, 1.0 / om.shape[-1]))
    if name in ('no_rope_m', 'synthicl'):
        assert all(b.cross.rope is None for b in s.matcher.blocks)
    if name == 'no_wrist':
        assert info['C_wrist'] == 0 and not enc.wrist_on and info['corr_C_wrist'] == 0
    if name == 'wrist_all':                                    # every frame on the wrist; the explicit ones correspond
        assert info['C_wrist'] == info['C'] and info['corr_C_wrist'] == info['corr_C']
    if name == 'm3':
        assert len(s.matcher.blocks) == 3
    if name == 'dinov2':                                        # 448 -> the 28 x 28 grid at 392 px
        assert enc.ksp11_spatial.input_size == 196 and enc.corr_px == 392
        assert enc._cache['kf']['corr']['views'][0]['N'] == 784
    if name == 'dinov2_224':
        assert enc.corr_px == 196 and enc._cache['kf']['corr']['views'][0]['N'] == 196
    if name == 'corr_learned':                                  # v11.0
        assert s.readout is not None and s.corr is None and enc._cache['kf']['corr'] is None
        assert s.n_zero_residual == 0 and enc.ksp11_cfg['corr_input'] == 224
    elif name not in ('no_explicit', 'synthicl'):               # v11.1
        cv = enc._cache['kf']['corr']['views'][0]
        assert s.corr is not None and cv['N'] == C11.corr_grid(enc.corr_input) ** 2
        assert cv['N'] == (784 if name in ('corr_448', 'dinov2') else 196)
        assert len(info['corr_key_chunk']) == info['corr_C']                      # v11.1b
        if name in ('v11_1_values', 'dst_event'):
            assert set(info['corr_key_chunk']) == {-1}                           # the own frames (v11.1)
        assert (s.corr.adapter is not None) == (name == 'corr_aux')
        assert s.corr.gate_input == (name == 'gate_input') and (s.n_zero_residual > 0) == (name != 'matcher_default')
        assert set(info['corr_key_view_used']) <= ({'raw'} if name == 'corr_raw' else {'world', 'raw'})
        if name == 'corr_hard':
            om = cv['keys']['omega']
            nz = om > 0
            assert torch.allclose((om * nz).sum(-1), torch.ones(om.shape[0]))
            assert all(torch.allclose(om[c][nz[c]], om[c][nz[c]][:1].expand(int(nz[c].sum()))) for c in range(len(om)))


def test_warm_start_from_an_l2_like_checkpoint(tmp_path):
    dill = pytest.importorskip('dill')
    try:
        from omegaconf import OmegaConf
        from ksp11.workspace import warm_start_ksp11
    except ImportError as exc:
        pytest.skip(str(exc))
    p2 = _policy(build(KSP10ObsEncoder, l2_view()), norm=False)
    cfg = OmegaConf.create(dict(model=dict(obs_encoder=dict(ksp9=dict(world_proj='fixed')), ksp9_train=dict(stage=0))))
    torch.save(dict(cfg=cfg, state_dicts=dict(model=p2.state_dict())), tmp_path / 's0.ckpt', pickle_module=dill)
    enc = build(KSP11ObsEncoder, {})
    p11 = _policy(enc, norm=False)
    rep = warm_start_ksp11(p11, tmp_path / 's0.ckpt')
    assert rep['new_keys']['ksp11_slow'] > 0 and rep['new_keys']['ksp11_spatial'] > 0 and not rep['unexpected']
    assert rep['reshaped_reinitialised'] and all(k.startswith('model.') for k in rep['reshaped_reinitialised'])
    assert rep['cond_layout'] == enc.cond_layout() and rep['spatial_backbone']['weights_loaded']
    assert not any(p.requires_grad for p in enc.ksp11_spatial.parameters())
    assert any(p.requires_grad for p in enc.ksp11_slow.parameters())
    extra = enc.cond_layout()['slow'] + enc.cond_layout()['explicit']
    cl = [m for n, m in p11.model.named_modules() if n.endswith('cond_encoder.1')]
    assert cl and all(float(m.weight[:, m.in_features - extra:].abs().max()) == 0.0 for m in cl)   # zero_weight
    sd2 = p2.state_dict()
    for k, v in p11.state_dict().items():
        if k.startswith('obs_encoder.') and not k.startswith('obs_encoder.ksp11_') and k in sd2 and hasattr(v, 'shape'):
            assert torch.equal(v, sd2[k]), k


def test_summarize_trace11_on_a_real_trace():
    enc = _eval(build(KSP11ObsEncoder, {}))
    prompt, obs = inputs()
    rows = []
    with torch.no_grad():
        enc.prompt(prompt)
        for _ in range(3):
            enc(dict(obs))
            rows.append(dict(enc.trace))
    arr = TR.summarize_trace11([0, 12, 24], rows, 1)
    C = len(arr['kind'])
    assert arr['gates'].shape == (3, 2) and arr['kappa'].shape == (3, C) and arr['m'].shape == (3, C, 2)
    assert arr['attn_kind'].shape == (3, 7) and arr['m_hard'].shape == (3, C, 2) and arr['H'].shape == (3, C)
    s = TR.trace_summary11(arr, inserted=np.zeros(N_CHUNKS, bool))
    assert s['calls'] == 3 and s['n_candidates'] == C and s['count_by_kind']['random'] == expected_random(rows[0])
    assert s['g_by_kind']['grasp'] == pytest.approx(0.1192, abs=1e-3) and s['attn_mass_by_kind'] is not None
    assert s['n_inserted_candidates'] == 0 and s['g_inserted'] is None
    assert s['kappa_by_kind']['first'] is None and 0.0 <= s['kappa_by_kind']['grasp'] <= 1.0      # v11.1 NaN rule
    assert 0.0 <= s['H_by_kind']['release'] <= 1.0 and s['m_mean'] is not None
    import json
    json.dumps(s, allow_nan=False)


def test_corr_compile_world_view_key_frames_footprints_and_cache():
    """v11.1 prompt side (corr frozen): the explicit candidates (keyframes.corr_order) get 448-px key frames from the
    world view - the block's agentview_world for native events with has_world, the prompt's ksp9_world (resized to the
    raw frame size) for 1 Hz candidates, the raw frame otherwise - and omega from the F_early / F_late footprints upsampled
    to 28 x 28 (wrist: uniform); corr_key_view raw takes the raw frames. (corr_input 448 pinned since the default is 224
    (748943d); corr_dst_frame event = the v11.1 frames, run_start: test_corr_dst_frame_run_start_*.)"""
    enc = _eval(build(KSP11ObsEncoder, dict(corr_input=448, corr_dst_frame='event')))
    seen = []
    oq = enc._phi_corr

    def cap(img, key):
        seen.append((key, img.detach().clone()))
        return oq(img, key)
    enc._phi_corr = cap
    prompt, obs = inputs(has_world=[True, False])               # grasp: world view; release: none -> raw
    with torch.no_grad():
        enc.prompt(prompt)
        enc(dict(obs))
    comp = enc._cache
    kf = comp['kf']
    cands, info = kf['cands'], kf['info']
    sel = KF.corr_order(cands)
    assert info['corr_cands'] == sel.tolist() and info['corr_C'] == len(sel) and info['corr_grid'] == 28
    assert np.array_equal(kf['corr']['order'], sel) and len(kf['corr']['obj']) == len(sel)
    assert (np.asarray(kf['corr']['obj']) == -1).all()          # no label fields in the block -> no objects
    blk = prompt['metadata']['ksp11_kf']
    w224 = torch.nn.functional.interpolate(prompt['metadata']['ksp9_world'].float(), size=(224, 224),
                                           mode='bilinear', align_corners=False)
    (kA, imgA), (kW, imgW) = seen[0], seen[1]                    # compile: agentview, wrist key frames
    assert kA == 'agentview_rgb' and kW == 'eye_in_hand_rgb' and imgA.shape == (len(sel), 3, 224, 224)
    for i, (j, used) in enumerate(zip(sel, info['corr_key_view_used'])):
        c = cands[int(j)]
        if not c['is_native']:
            assert used == 'world' and torch.allclose(imgA[i], w224[c['chunk']])
        elif c['event'] == 0:
            assert used == 'world' and torch.allclose(imgA[i], blk['agentview_world'][0])
        else:
            assert used == 'raw' and torch.allclose(imgA[i], blk['agentview'][1])
    assert imgW.shape == (2, 3, 224, 224) and torch.allclose(imgW[0], blk['wrist'][0])   # wrist: raw native frames
    assert len(seen) == 4 and seen[2][1].shape == (B, 3, 224, 224)                     # + the current frames (A, W)
    # omega = softmax(8 F^) of the v11.1 footprints on the 28 x 28 grid; uniform on the wrist
    D_ch = KF.patch_change_norms(comp['Wp'].detach().float().cpu().numpy())
    Fr = KF.footprints(D_ch, cands, np.asarray(comp['ev']['phase']), n_patches=196)
    om = KF.omega_np(KF.footprint_hat(KF.upsample_footprint(Fr[sel], 14, 28)), 784, 8.0)
    vA, vW = kf['corr']['views']
    assert torch.allclose(vA['keys']['omega'], torch.as_tensor(om, dtype=torch.float32), atol=1e-6)
    assert torch.allclose(vW['keys']['omega'], torch.full((2, 784), 1 / 784))
    assert vA['keys']['Kn'].shape == (len(sel), 784, enc.ksp11_spatial.dim) and not vA['keys']['Kn'].requires_grad
    assert np.allclose(kf['F'].cpu().numpy(), KF.pool_footprints(Fr) if info['budget'] else Fr, atol=1e-7)   # Perceiver
    # corr_key_view raw: every key frame is the raw frame
    raw = _eval(build(KSP11ObsEncoder, dict(corr_input=448, corr_key_view='raw')))
    with torch.no_grad():
        raw.prompt(prompt)
    assert set(raw._cache['kf']['info']['corr_key_view_used']) == {'raw'}


def test_corr_learned_is_the_v11_0_path():
    """corr: learned = v11.0: the DualSoftmaxReadout on the matcher outputs (g into MLP_r), no 448-px pass, the v11.0
    footprints, the default matcher init, the v11.0 trace (kappa of every candidate, no m_hard / H)."""
    enc = _eval(build(KSP11ObsEncoder, dict(corr='learned')))
    s = enc.ksp11_slow
    assert isinstance(s.readout, DualSoftmaxReadout) and s.corr is None and s.n_zero_residual == 0
    assert not enc.corr_on and not any(k.startswith('ksp11_slow.corr.') for k in enc.state_dict())
    assert s.readout.mlp_r.fc1.in_features == 4 * 8 + 1 + len(KF.KINDS) + 1                 # + g (v11.0)
    calls = []
    enc._phi_corr = lambda *a, **k: calls.append(1)
    prompt, obs = inputs()
    with torch.no_grad():
        enc.prompt(prompt)
        enc(dict(obs))
    comp = enc._cache
    assert not calls and comp['kf']['corr'] is None and 'corr_C' not in comp['kf']['info']
    D_ch = KF.patch_change_norms(comp['Wp'].detach().float().cpu().numpy())
    F0 = KF.footprints(D_ch, comp['kf']['cands'], np.asarray(comp['ev']['phase']), n_patches=196, mode='v11_0')
    assert np.allclose(comp['kf']['F'].cpu().numpy(), KF.pool_footprints(F0) if comp['kf']['info']['budget'] else F0,
                       atol=1e-7)
    tr = enc.trace
    assert 'ksp11_m_hard' not in tr and 'ksp11_H' not in tr and np.isfinite(tr['ksp11_kappa']).all()
    assert tr['ksp11_kappa'].shape == (B, len(comp['kf']['cands']))


def test_a_v11_0_checkpoint_into_a_v11_1_encoder_names_the_remedy():
    old, new = build(KSP11ObsEncoder, dict(corr='learned')), build(KSP11ObsEncoder, {})
    with pytest.raises(RuntimeError, match='corr: learned'):
        new.load_state_dict(old.state_dict(), strict=True)
    with pytest.raises(RuntimeError, match='trained with'):
        old.load_state_dict(new.state_dict(), strict=True)
    rep = new.load_state_dict(old.state_dict(), strict=False)            # non-strict: no hint, the usual report
    assert any(k.startswith('ksp11_slow.corr.') for k in rep.missing_keys)
    assert any(k.startswith('ksp11_slow.readout.') for k in rep.unexpected_keys)


def test_learned_aux_loss_from_the_label_rows_and_its_log():
    """corr: learned_aux + agent D's label rows: loss = L_diff + corr_weight L_corr (targets from the block's obj_idx /
    obj_pos_chunks and the rows' pixels through patch_of_pixel), logged l_corr / corr_valid_frac; the gradient reaches
    the adapter's zero-initialised projections. Without the rows: L_diff only. corr frozen ignores the rows."""
    enc = build(KSP11ObsEncoder, dict(corr='learned_aux'), p_drop=0.0)
    pol = _policy(enc, dict(total_train_steps=100, corr_weight=0.5))
    assert pol.ksp11_train_cfg == dict(corr_weight=0.5, obs_dropout=0.0, gate_weight=0.1, servo_weight=1.0,
                                       servo_lr_scale=1.0)                                           # + v12, v13, lr_scale
    assert 'corr_weight' not in pol.ksp9_train_cfg
    pol.train()
    recs, l_diffs = [], []
    pol._log = recs.append
    orig = pol.diffusion_loss
    pol.diffusion_loss = lambda cond, native: (lambda l: (l_diffs.append(l.detach()), l)[1])(orig(cond, native))
    batch = _batch(labels=True)

    def step(b):
        pol.ksp_step.fill_(50)
        pol._ksp_step_host = None
        pol.zero_grad(set_to_none=True)
        torch.manual_seed(3)
        return pol.compute_loss(b)
    loss = step(batch)
    rec = [r for r in recs if 'l_diff' in r][-1]
    assert 'l_corr' in rec and 0.0 < rec['corr_valid_frac'] <= 1.0 and rec['corr_weight'] == 0.5
    assert rec['corr_n_valid'] > 0 and np.isfinite(rec['l_corr']) and rec['l_corr'] > 0
    assert 0 < rec['corr_n_valid_dst'] <= rec['corr_n_valid']          # v11.1b next_rest: the release's labels
    assert abs(rec['loss'] - (rec['l_diff'] + 0.5 * rec['l_corr'])) < 1e-5
    assert abs(float(loss) - (float(l_diffs[-1]) + 0.5 * rec['l_corr'])) < 1e-5
    assert enc._corr_out is None and enc._corr_rows is None                 # nothing leaks into the next call
    loss.backward()
    ad = enc.ksp11_slow.corr.adapter
    assert float(ad.ffn.fc2.weight.grad.abs().max()) > 0 and float(ad.attn.out_proj.weight.grad.abs().max()) > 0
    # no label rows: L_diff only (warned once)
    recs.clear()
    loss2 = step(_batch())
    rec2 = [r for r in recs if 'l_diff' in r][-1]
    assert 'l_corr' not in rec2 and abs(rec2['loss'] - rec2['l_diff']) < 1e-9 and torch.isfinite(loss2)
    # corr frozen: the rows are consumed (stripped) but give no loss
    fz = build(KSP11ObsEncoder, {}, p_drop=0.0)
    pf = _policy(fz, dict(total_train_steps=100))
    pf.train()
    rf = []
    pf._log = rf.append
    pf.ksp_step.fill_(50)
    torch.manual_seed(3)
    pf.compute_loss(_batch(labels=True))
    assert 'l_corr' not in [r for r in rf if 'l_diff' in r][-1]


def test_corr_targets_inside_the_encoder_match_the_pure_rule(monkeypatch):
    """The encoder's aux targets = spatial.corr_targets(keyframes.candidate_objects(...), rows) on the corr grid of the
    prepare_corr geometry: native events take the block's obj_idx (per valid event), transit candidates the moving-object
    rule on obj_pos_chunks, random candidates none. (The tiny test encoder's eval transform is nn.Identity: no crop.)
    corr_input 448 pinned (the default is 224 since 748943d); corr_dst_target current = the v11.1 targets (one
    corr_targets call on the current rows; next_rest: test_corr_aux_destination_targets_*)."""
    enc = build(KSP11ObsEncoder, dict(corr='learned_aux', corr_input=448, corr_dst_target='current'), p_drop=0.0)
    assert enc.corr_crop == 224 and enc.corr_model_px == 224 and enc.corr_input == 448
    pol = _policy(enc, dict(total_train_steps=100))
    pol.train()
    pol.ksp_step.fill_(50)
    captured = {}
    seen_kf = {}
    orig, orig_compile = SP.corr_targets, enc._compile_corr

    def spy(obj, px, vis, *a, **k):
        captured.update(obj=np.asarray(obj).copy(), args=a, kw=k, out=orig(obj, px, vis, *a, **k))
        return captured['out']

    def spy_compile(*a, **k):
        out = orig_compile(*a, **k)
        seen_kf.update(cands=a[2], blk=a[1], phase=a[6], corr=out)
        return out
    monkeypatch.setattr(SP, 'corr_targets', spy)
    enc._compile_corr = spy_compile
    torch.manual_seed(3)
    pol.compute_loss(_batch(labels=True))
    obj = captured['obj']
    cands, sel = seen_kf['cands'], seen_kf['corr']['order']
    assert captured['out'].shape == (B, len(sel)) and len(obj) == len(sel)
    blk = seen_kf['blk']
    rows = np.flatnonzero(blk['valid'])
    want = KF.candidate_objects(cands, sel, seen_kf['phase'], event_obj=blk['obj_idx'][rows],
                                obj_pos=blk['obj_pos_chunks'], ee_pos=blk['ee_pos_chunks'], n_obj=blk['n_obj'])
    assert np.array_equal(obj, want)
    runs = KF.transit_runs(seen_kf['phase'])
    for j, o in zip(sel, obj):
        c = cands[int(j)]
        if c['kind'] == 'random':
            assert o == -1
        elif c['is_native']:
            assert o == int(c['event']) % N_OBJ                              # kf_block: obj_idx of event e = e % 3
        else:          # object 2 moves fastest (3 cm / chunk); a 1-chunk run at the very end moves nothing -> nearest EE
            s, e = runs[int(c['transit'])]
            moved = (e + 1 if e + 1 < N_CHUNKS else e) > s
            assert o == (N_OBJ - 1 if moved else 0), (c, o)
    px, vis, _, _ = corr_rows(B, 0)
    assert captured['args'] == (448,) and captured['kw'] == dict(crop_size=224, model=224)
    assert np.array_equal(captured['out'], orig(obj, px.numpy(), vis.numpy(), 448, crop_size=224, model=224))
    assert (captured['out'] >= 0).any()


def test_p7_holds_with_the_adapter_and_without_labels():
    """zero_weight P7 with corr: learned_aux (the adapter is the identity, the explicit slots enter through zero U-Net
    columns): without label rows the loss and the RNG stream equal L2's."""
    v11 = build(KSP11ObsEncoder, dict(corr='learned_aux'), p_drop=0.1)
    l2 = build(KSP10ObsEncoder, l2_view(), p_drop=0.1)
    l2.load_state_dict(shared_state(v11), strict=True)
    p11, p2 = _policy(v11), _policy(l2)
    copy_l2_unet(p2, p11)
    p11.train()
    p2.train()
    batch = _batch()
    torch.manual_seed(7)
    la = p2.compute_loss(batch)
    ra = torch.rand(4)
    torch.manual_seed(7)
    lb = p11.compute_loss(batch)
    rb = torch.rand(4)
    assert torch.allclose(la, lb, rtol=1e-5, atol=0) and torch.equal(ra, rb)


# ------------------------------------------------------------------------------------------------ v11.1b
def test_corr_dst_frame_run_start_takes_the_prompt_frame_before_the_arrival():
    """v11.1b corr_dst_frame run_start (brief M2 part 2 + Fable's amendment): the agentview key image of a release is the
    prompt's world frame of its hold's grasp chunk (EVENTS: grasp chunk 1), that of a transit_end the world frame of its
    run's start; every other explicit candidate keeps its frame. The world frames get a distinct offset per chunk, so
    the image that reached the corr forward names its chunk. info['corr_key_chunk'] = keyframes.corr_key_chunks (-1 =
    own frame); corr_key_view raw takes the raw frame of that chunk; corr_dst_frame event = the v11.1 frames; the wrist
    key frames are unchanged."""
    prompt, obs = inputs()
    n = N_CHUNKS
    prompt['metadata']['ksp9_world'] = (0.5 * prompt['metadata']['ksp9_world']
                                        + (torch.arange(n, dtype=torch.float32) / 16.0)[:, None, None, None])
    w224 = torch.nn.functional.interpolate(prompt['metadata']['ksp9_world'].float(), size=(224, 224), mode='bilinear',
                                           align_corners=False)
    assert all(not torch.allclose(w224[a], w224[b]) for a in range(n) for b in range(n) if a != b)
    blk = prompt['metadata']['ksp11_kf']

    def compiled(cfg):
        enc = _eval(build(KSP11ObsEncoder, cfg))
        seen = []
        oq = enc._phi_corr

        def cap(img, key):
            seen.append((key, img.detach().clone()))
            return oq(img, key)
        enc._phi_corr = cap
        with torch.no_grad():
            enc.prompt(prompt)
        return enc._cache, seen
    comp, seen = compiled(dict(corr_dst_frame='run_start'))
    kf = comp['kf']
    cands, info = kf['cands'], kf['info']
    sel = KF.corr_order(cands)
    phase = np.asarray(comp['ev']['phase'])
    runs = KF.transit_runs(phase)
    want = KF.corr_key_chunks(cands, sel, phase, 'run_start')
    assert info['corr_key_chunk'] == want.tolist() and len(want) == len(sel)
    (kA, imgA), (kW, imgW) = seen[0], seen[1]
    assert kA == 'agentview_rgb' and imgA.shape == (len(sel), 3, 224, 224) and kW == 'eye_in_hand_rgb'
    n_dst = 0
    for i, j in enumerate(sel):
        c = cands[int(j)]
        if c['kind'] == 'release':
            # v11_1c (default since f663287): the start of the transit run that ENDS inside its hold [c_g + 1, c_r]
            # (c_g = 1: EVENTS step 25 -> chunk 1); no such run -> the hold's grasp chunk (the v11_1b rule)
            inside = [a for a, b in runs if 1 + 1 <= b <= int(c['chunk'])]          # EXEC-FIX: stale v11_1b expectation
            assert want[i] == (inside[-1] if inside else 1)
            assert not torch.allclose(imgA[i], blk['agentview_world'][1])        # not the release's own world frame
        elif c['kind'] == 'transit_end':
            assert want[i] == runs[int(c['transit'])][0]
        else:
            assert want[i] == -1
            if c['kind'] == 'grasp':
                assert torch.allclose(imgA[i], blk['agentview_world'][0])        # its native world frame, as before
            else:                                                # transit_start / random: their chunk's world frame
                assert torch.allclose(imgA[i], w224[c['chunk']])
            continue
        n_dst += 1
        assert info['corr_key_view_used'][i] == 'world' and torch.allclose(imgA[i], w224[int(want[i])])
        if int(want[i]) != int(c['chunk']):
            assert not torch.allclose(imgA[i], w224[c['chunk']])
    assert n_dst >= 1
    assert kf['corr']['kinds'] == [cands[int(j)]['kind'] for j in sel]
    assert kf['corr']['dst'].tolist() == [cands[int(j)]['kind'] in KF.DST_KINDS for j in sel]
    assert torch.allclose(imgW[0], blk['wrist'][0]) and torch.allclose(imgW[1], blk['wrist'][1])   # wrist: unchanged
    # corr_key_view raw: the raw prompt frame of that chunk
    comp_r, seen_r = compiled(dict(corr_dst_frame='run_start', corr_key_view='raw'))
    for i, ch in enumerate(comp_r['kf']['info']['corr_key_chunk']):
        if ch >= 0:
            assert comp_r['kf']['info']['corr_key_view_used'][i] == 'raw'
            assert torch.allclose(seen_r[0][1][i], prompt['obs']['agentview_rgb'][0, ch])
    # corr_dst_frame event (v11.1): the own frames
    comp_e, seen_e = compiled(dict(corr_dst_frame='event'))
    assert set(comp_e['kf']['info']['corr_key_chunk']) == {-1}
    for i, j in enumerate(KF.corr_order(comp_e['kf']['cands'])):
        c = comp_e['kf']['cands'][int(j)]
        if c['kind'] == 'release':
            assert torch.allclose(seen_e[0][1][i], blk['agentview_world'][1])
        elif c['kind'] == 'transit_end':
            assert torch.allclose(seen_e[0][1][i], w224[c['chunk']])
    # corr: learned (v11.0) forces event: no explicit path at all
    lr = build(KSP11ObsEncoder, dict(corr='learned', corr_dst_frame='run_start'))
    assert lr.corr_dst_frame == 'event' and lr.corr_dst_target == 'current' and lr.footprint_rule == 'v11_0'


def test_corr_aux_destination_targets_from_the_next_rest_rows(monkeypatch):
    """v11.1b corr_dst_target next_rest (brief M2 part 3): the aux targets that reach the loss take the release /
    transit_end columns from ksp11_corr_px_dst / _vis_dst and the grasp / transit_start / random columns from
    ksp11_corr_px / _vis; n_valid over the merged targets, corr_n_valid_dst logged; 'current' = the v11.1 targets."""
    captured = {}
    orig_loss = Correspondence.aux_loss

    def spy_loss(q, kappa, target, valid=None, eps=KF.CORR_LOSS_EPS):
        captured['target'] = target.detach().cpu().numpy().copy()
        return orig_loss(q, kappa, target, valid, eps)
    monkeypatch.setattr(Correspondence, 'aux_loss', staticmethod(spy_loss))

    def run(cfg):
        enc = build(KSP11ObsEncoder, dict(corr='learned_aux', **cfg), p_drop=0.0)
        pol = _policy(enc, dict(total_train_steps=100))
        pol.train()
        recs, seen = [], {}
        pol._log = recs.append
        orig = enc._compile_corr

        def spy_compile(*a, **k):
            out = orig(*a, **k)
            seen.update(cands=a[2], corr=out)
            return out
        enc._compile_corr = spy_compile
        pol.ksp_step.fill_(50)
        pol._ksp_step_host = None
        torch.manual_seed(3)
        pol.compute_loss(_batch(labels=True))
        return enc, seen, [r for r in recs if 'l_diff' in r][-1]
    enc, seen, rec = run({})                                     # the default corr_dst_target next_rest
    corr, cands = seen['corr'], seen['cands']
    sel, obj, dst = corr['order'], corr['obj'], np.asarray(corr['dst'], bool)
    assert dst.tolist() == [cands[int(j)]['kind'] in KF.DST_KINDS for j in sel] and dst.any() and (~dst).any()
    px, vis, pxd, visd = (t.numpy() for t in corr_rows(B, 0))
    kw = dict(crop_size=enc.corr_crop, model=enc.corr_model_px)
    cur = SP.corr_targets(obj, px, vis, enc.corr_input, **kw)
    nxt = SP.corr_targets(obj, pxd, visd, enc.corr_input, **kw)
    tgt = captured['target']
    assert tgt.shape == (B, len(sel)) and np.array_equal(tgt[:, dst], nxt[:, dst])
    assert np.array_equal(tgt[:, ~dst], cur[:, ~dst])
    rel = [i for i, j in enumerate(sel) if cands[int(j)]['kind'] == 'release']
    gr = [i for i, j in enumerate(sel) if cands[int(j)]['kind'] == 'grasp']
    assert rel and gr
    # release = object 1 (kf_block: event e -> object e % 3): invisible now in the last row, visible at its rest
    assert cur[-1, rel[0]] == -1 and tgt[-1, rel[0]] >= 0
    # grasp = object 0: visible now in row 1, invisible at its rest -> the grasp keeps the current label
    assert nxt[1, gr[0]] == -1 and tgt[1, gr[0]] >= 0
    assert rec['corr_n_valid'] == int((tgt >= 0).sum()) and rec['corr_n_valid_dst'] == int((tgt[:, dst] >= 0).sum())
    assert rec['corr_n_valid_dst'] > 0
    # corr_dst_target current: the v11.1 targets (current rows everywhere), no destination count
    enc_c, seen_c, rec_c = run(dict(corr_dst_target='current'))
    cur_c = SP.corr_targets(seen_c['corr']['obj'], px, vis, enc_c.corr_input, **kw)
    assert np.array_equal(captured['target'], cur_c) and rec_c['corr_n_valid_dst'] == 0


def test_corr_rows_need_the_next_rest_rows_under_next_rest():
    """KSP11Policy._corr_rows: next_rest + the px rows without ksp11_corr_px_dst / _vis_dst -> ValueError naming the keys;
    current ignores them; shapes must match; no rows at all -> None (no aux loss)."""
    nxt = _policy(build(KSP11ObsEncoder, dict(corr='learned_aux')))
    cur = _policy(build(KSP11ObsEncoder, dict(corr='learned_aux', corr_dst_target='current')))
    px, vis, pxd, visd = corr_rows()
    full = dict(ksp11_corr_px=px, ksp11_corr_vis=vis, ksp11_corr_px_dst=pxd, ksp11_corr_vis_dst=visd)
    r = nxt._corr_rows(full)
    assert set(r) == {'px', 'vis', 'px_dst', 'vis_dst'} and np.array_equal(r['px_dst'], pxd.numpy())
    assert r['vis_dst'].dtype == bool and r['vis_dst'].tolist() == visd.tolist()
    assert set(cur._corr_rows(full)) == {'px', 'vis'}
    part = dict(ksp11_corr_px=px, ksp11_corr_vis=vis)
    with pytest.raises(ValueError, match='ksp11_corr_px_dst'):
        nxt._corr_rows(part)
    assert set(cur._corr_rows(part)) == {'px', 'vis'}
    with pytest.raises(ValueError, match='shapes'):
        nxt._corr_rows(dict(full, ksp11_corr_px_dst=pxd[:2]))
    assert nxt._corr_rows({}) is None
    pol = _policy(build(KSP11ObsEncoder, dict(corr='learned_aux'), p_drop=0.0), dict(total_train_steps=100))
    pol.train()
    pol.ksp_step.fill_(50)
    with pytest.raises(ValueError, match='ksp11_corr_px_dst'):
        pol.compute_loss(_batch(labels=True, dst=False))


def test_block_event_rule_must_be_the_encoders():
    """v11.1b: a ksp11_kf block carries the rule its events were detected with (event_rule); the encoder refuses another
    rule (one rule for training and evaluation) and accepts its own; blocks without the field (older callers) pass."""
    prompt, obs = inputs()
    blk = prompt['metadata']['ksp11_kf']
    enc = _eval(build(KSP11ObsEncoder, {}))                              # kf_event_rule v11_1 (default)
    blk['event_rule'] = torch.as_tensor(KF.event_rule_record('v11_0', 0.01))
    with pytest.raises(ValueError, match='expects v11_1'):
        with torch.no_grad():
            enc.prompt(prompt)
    enc.reset()
    blk['event_rule'] = torch.as_tensor(KF.event_rule_record('v11_1', 0.01, 0.5, 10))
    with torch.no_grad():
        enc.prompt(prompt)
    old = _eval(build(KSP11ObsEncoder, dict(kf_event_rule='v11_0')))
    blk['event_rule'] = torch.as_tensor(KF.event_rule_record('v11_0', 0.01))[None]      # with a batch dim
    with torch.no_grad():
        old.prompt(prompt)
    md = _eval(build(KSP11ObsEncoder, dict(kf_grip_min_dwell=20)))
    blk['event_rule'] = torch.as_tensor(KF.event_rule_record('v11_1', 0.01, 0.5, 10))
    with pytest.raises(ValueError, match='min_dwell 20'):
        with torch.no_grad():
            md.prompt(prompt)
    assert enc.event_rule == dict(rule='v11_1', open_frac=0.5, min_dwell=10) and enc.kf_grip_delta == 0.01


@pytest.mark.parametrize('rule', ['v11_1b', 'v11_1', 'v11_0'])
def test_footprint_rule_reaches_the_footprints(rule):
    """v11.1b footprint_rule: comp['kf']['F'] (the Perceiver path's footprints, budget-pooled) and the explicit path's
    omega are keyframes.footprints with that mode (v11_1b = the default)."""
    enc = _eval(build(KSP11ObsEncoder, dict(footprint_rule=rule)))
    assert enc.footprint_rule == rule and enc.footprint_tau_hold == 2.0
    prompt, obs = inputs()
    with torch.no_grad():
        enc.prompt(prompt)
    comp = enc._cache
    D_ch = KF.patch_change_norms(comp['Wp'].detach().float().cpu().numpy())
    Fr = KF.footprints(D_ch, comp['kf']['cands'], np.asarray(comp['ev']['phase']), n_patches=196, mode=rule)
    assert np.allclose(comp['kf']['F'].cpu().numpy(), KF.pool_footprints(Fr) if comp['kf']['info']['budget'] else Fr,
                       atol=1e-7)
    sel = KF.corr_order(comp['kf']['cands'])
    om = KF.omega_np(KF.footprint_hat(Fr[sel]), 196, 8.0)                 # corr_input 224: the 14 x 14 grid
    assert np.allclose(comp['kf']['corr']['views'][0]['keys']['omega'].cpu().numpy(), om, atol=1e-6)


def test_with_keyframes_normalises_the_world_view_like_agentview(monkeypatch):
    enc = build(KSP11ObsEncoder, {})
    pol = _policy(enc)
    prompt, _ = inputs()
    norm = pol.normalizer.get_prompt_normalizer()
    seen = []
    orig = norm.normalize

    def spy(d):
        seen.extend(d.keys())
        return orig(d)
    monkeypatch.setattr(norm, 'normalize', spy)
    out = pol._with_keyframes(prompt)
    blk = out['metadata']['ksp11_kf']
    assert seen.count('agentview_rgb') == 2 and seen.count('eye_in_hand_rgb') == 1      # agentview + agentview_world
    assert torch.allclose(blk['agentview_world'], prompt['metadata']['ksp11_kf']['agentview_world'])   # identity norm
    assert prompt['metadata']['ksp11_kf'] is not blk                                  # the input is not mutated


@pytest.mark.parametrize('path', sorted(CONFIGS.glob('ksp11_*.yaml')), ids=lambda p: p.stem)
def test_every_shipped_ksp11_config_builds_and_reads(path, tmp_path):
    yaml = pytest.importorskip('yaml')
    cfg = yaml.safe_load(path.read_text())['encoder']
    if cfg.get('corr_camera'):                   # v11.2 / v13: the shipped relative corr_camera path -> a test camera file
        cfg = dict(cfg, corr_camera=str(camera_npz(tmp_path)[0]))
    enc = _eval(build(KSP11ObsEncoder, cfg, small=False))
    lay = enc.cond_layout()
    assert tuple(enc.output_shape()) == (1, sum(lay.values()))
    prompt, obs = inputs()
    if enc.need_e:                               # a direct encoder call: the raw ee_pos (KSP11Policy hands it over)
        enc.set_ee_pos(obs['ee_pos'])
    if enc.servo_gated:                          # v13 / v14: the raw gripper_states (the servo's phase)
        enc.set_gripper_states(obs['gripper_states'])
    if enc.servo14_on:                           # v14: the prompt's raw ee_pos in the block (KSP11Policy adds it)
        from ksp11.policy import with_prompt_ee
        if enc.servo_z_at == 'event':            # brief M11: the block's ee_events (keyframe_block(ee_pos=) fills them)
            with torch.no_grad(), pytest.raises(ValueError, match='native candidate'):
                enc.prompt(with_prompt_ee(prompt))
            prompt = _with_ee_events(prompt)
        prompt = with_prompt_ee(prompt)
    with torch.no_grad():
        enc.prompt(prompt)
        out, _ = enc(dict(obs))
    assert out.shape == (B, sum(lay.values())) and torch.isfinite(out).all()
    if enc.slow and C11.gates_learnable(enc.ksp11_cfg):
        assert float(out[:, lay['l2']:].abs().max()) == 0.0


def test_knockout_zeroes_only_the_requested_slots():
    """EXEC-FIX (Fable 90a2a23 item 4b): eval-only ksp11_knockout zeroes the Z and / or R slot vectors of the cond and
    nothing else (default zero_weight: both are non-zero at init)."""
    enc = _eval(build(KSP11ObsEncoder, {}))
    lay = enc.cond_layout()
    l2, sz = lay['l2'], lay['slow']
    prompt, obs = inputs()
    outs = {}
    for ko in ('none', 'Z', 'R', 'both'):
        enc.ksp11_knockout = ko
        with torch.no_grad():
            torch.manual_seed(0)
            enc.prompt(prompt)
            outs[ko], _ = enc(dict(obs))
    enc.ksp11_knockout = 'none'
    a = outs['none']
    Zs, Rs = slice(l2, l2 + sz), slice(l2 + sz, None)
    assert int(torch.count_nonzero(a[:, Zs])) > 0 and int(torch.count_nonzero(a[:, Rs])) > 0
    for ko, o in outs.items():
        assert torch.equal(o[:, :l2], a[:, :l2])
        assert (int(torch.count_nonzero(o[:, Zs])) == 0) == (ko in ('Z', 'both'))
        assert (int(torch.count_nonzero(o[:, Rs])) == 0) == (ko in ('R', 'both'))
        if ko == 'Z':
            assert torch.equal(o[:, Rs], a[:, Rs])
        if ko == 'R':
            assert torch.equal(o[:, Zs], a[:, Zs])


# ------------------------------------------------------------------------------------------------ v11.2
def camera_npz(tmp_path, f=120.0, c=128.0, dz=12.0):
    """A constant agentview camera file (tools/ksp11/labels.py write_camera) for the tiny test encoder: P = K4 [I | (0, 0,
    dz)], so the test end effectors (N(0, 1) positions) project near the centre of the 256 frame. -> (path, P)."""
    K = np.array([[f, 0.0, c, 0.0], [0.0, f, c, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
    ext = np.eye(4)
    ext[2, 3] = dz
    P = K @ ext
    path = tmp_path / 'cam_agentview.npz'
    E11.labels_module().write_camera(path, P, 256, n_episodes=1)
    return path, P


def test_offset_features_match_the_numpy_twin_and_never_carry_nan():
    """matcher.offset_features = keyframes.offset_features_np (the readout's Fourier table); a row without a valid e is
    all zeros (the flag too); a NaN e gives a finite, zero gradient to m_soft on its row (e is zeroed first)."""
    assert np.array_equal(np.asarray(FOURIER_FREQS, np.float64), KF.FOURIER_FREQS)
    assert OFFSET_DIM == KF.OFFSET_FEATURES == 67
    g = torch.Generator().manual_seed(9)
    ms, mh = torch.rand(3, 4, 2, generator=g), torch.rand(3, 4, 2, generator=g)
    e = torch.rand(3, 2, generator=g)
    e[2] = float('nan')
    ev = torch.tensor([True, False, True])
    out = offset_features(ms, mh, e, ev)
    ref = KF.offset_features_np(ms.numpy(), mh.numpy(), e.numpy(), ev.numpy())
    assert out.shape == (3, 4, OFFSET_DIM) and out.dtype == torch.float32 and np.allclose(out.numpy(), ref, atol=1e-5)
    assert float(out[1:].abs().max()) == 0.0 and torch.equal(out[0, :, -1], torch.ones(4))
    z = offset_features(ms, mh)                                          # no end effector (the wrist view)
    assert z.shape == (3, 4, OFFSET_DIM) and float(z.abs().max()) == 0.0
    leaf = ms.clone().requires_grad_(True)
    offset_features(leaf, mh, e).sum().backward()                        # e_valid None: every finite e
    assert torch.isfinite(leaf.grad).all() and float(leaf.grad[2].abs().max()) == 0.0
    assert float(leaf.grad[0].abs().max()) > 0


def test_correspondence_offset_off_is_v11_1b_and_on_reads_e():
    off, on = _corr('frozen'), _corr('frozen', offset=True)
    assert not off.offset and on.offset
    assert off.mlp_r.fc1.in_features == 2 * 32 + 1 + 1 + 49 + len(KF.KINDS)                 # the v11.1b width
    assert on.mlp_r.fc1.in_features == off.mlp_r.fc1.in_features + OFFSET_DIM
    assert [n for n, _ in off.named_parameters()] == [n for n, _ in on.named_parameters()]  # the same names
    ref = _corr('frozen')
    assert all(torch.equal(a, b) for a, b in zip(off.state_dict().values(), ref.state_dict().values()))
    g = torch.Generator().manual_seed(10)
    Xk, Xc = torch.randn(4, 196, 32, generator=g), torch.randn(2, 196, 32, generator=g)
    keys = off.keys(Xk, None, KINDS4)
    a = off(Xc, keys, torch.ones(4))
    b = off(Xc, keys, torch.ones(4), torch.rand(2, 2, generator=g), torch.ones(2, dtype=torch.bool))
    assert torch.equal(a['r'], b['r'])                                                      # e is ignored when off
    kon = on.keys(Xk, None, KINDS4)
    e1, yes = torch.tensor([[0.2, 0.3], [0.6, 0.6]]), torch.ones(2, dtype=torch.bool)
    r1 = on(Xc, kon, torch.ones(4), e1, yes)['r']
    r2 = on(Xc, kon, torch.ones(4), e1 + 0.1, yes)['r']
    r0 = on(Xc, kon, torch.ones(4))['r']                                                    # no e: zeros + flag 0
    rv = on(Xc, kon, torch.ones(4), e1, torch.tensor([False, True]))['r']
    assert not torch.allclose(r1, r2) and not torch.allclose(r1, r0)
    assert torch.equal(rv[0], r0[0]) and torch.allclose(rv[1], r1[1])


def test_readout_offset_camera_is_required_and_opened_at_construction(tmp_path):
    with pytest.raises(ValueError, match='corr_camera'):
        build(KSP11ObsEncoder, dict(readout_offset='on'))
    with pytest.raises(FileNotFoundError, match='corr_camera'):
        build(KSP11ObsEncoder, dict(readout_offset='on', corr_camera=str(tmp_path / 'absent.npz')))
    bad = tmp_path / 'bad.npz'
    np.savez(bad, other=np.eye(4))
    with pytest.raises(ValueError, match='cam_agentview'):
        build(KSP11ObsEncoder, dict(readout_offset='on', corr_camera=str(bad)))
    lr = build(KSP11ObsEncoder, dict(readout_offset='on', corr='learned'))                 # forced off: no camera
    assert not lr.readout_offset and lr.corr_camera_P is None


def test_readout_offset_off_is_the_v11_1b_encoder_and_on_moves_only_r(tmp_path):
    """readout_offset off (the default): no camera, the v11.1b MLP_r and state dict; on: e = the camera projection of
    the raw ee_pos (a direct encoder call needs set_ee_pos), trace ksp11_e = ee_coords(project_ee(ee_pos)); moving the
    end effector moves only the explicit slots R (L2 and Z unchanged)."""
    path, P = camera_npz(tmp_path)
    off = build(KSP11ObsEncoder, {})
    ref = build(KSP11ObsEncoder, dict(readout_offset='off', corr_camera=None))
    assert not off.readout_offset and off.corr_camera_P is None and not off.ksp11_slow.corr.offset
    sd_off, sd_ref = off.state_dict(), ref.state_dict()
    assert list(sd_off) == list(sd_ref) and all(torch.equal(sd_off[k], sd_ref[k]) for k in sd_off)
    enc = _eval(build(KSP11ObsEncoder, dict(readout_offset='on', corr_camera=str(path))))
    assert enc.readout_offset and enc.ksp11_slow.corr.offset and np.array_equal(enc.corr_camera_P, P)
    assert enc.ksp11_slow.corr.mlp_r.fc1.in_features == off.ksp11_slow.corr.mlp_r.fc1.in_features + OFFSET_DIM
    assert set(enc.state_dict()) == set(sd_off)                                             # no new buffer / name
    prompt, obs = inputs()
    with torch.no_grad():
        enc.prompt(prompt)
        with pytest.raises(ValueError, match='set_ee_pos'):
            enc(dict(obs))
    outs, trs = [], []
    ee2 = obs['ee_pos'].clone()
    ee2[:, -1, 0] += 0.5                                                                    # the end effector moves +x
    for ee in (obs['ee_pos'], ee2):
        enc.set_ee_pos(ee)
        with torch.no_grad():
            enc.prompt(prompt)
            out, _ = enc(dict(obs))
        outs.append(out)
        trs.append(dict(enc.trace))
    kw = dict(crop_size=enc.corr_crop, model=enc.corr_model_px)
    want = SP.ee_coords(SP.project_ee(obs['ee_pos'][:, -1].double().numpy(), P), enc.corr_input, **kw)[0]
    assert np.allclose(trs[0]['ksp11_e'], want, atol=1e-6) and trs[0]['ksp11_e_valid'].all()
    assert (trs[1]['ksp11_e'][:, 0] > trs[0]['ksp11_e'][:, 0]).all()                       # +x -> right in the image
    assert np.allclose(trs[1]['ksp11_e'][:, 1], trs[0]['ksp11_e'][:, 1])
    lay = enc.cond_layout()
    cut = lay['l2'] + lay['slow']
    assert torch.equal(outs[0][:, :cut], outs[1][:, :cut]) and not torch.allclose(outs[0][:, cut:], outs[1][:, cut:])
    arr = TR.summarize_trace11([0, 12], trs, 1)                                             # the eval trace summary
    assert arr['e'].shape == (2, 2) and arr['e_valid'].tolist() == [True, True]


def _scaled_ee_normalizer():
    """Identity normalisers except ee_pos: x -> 0.5 x + 0.1 (current obs and prompt), so the RAW ee_pos is
    distinguishable from what the encoder's receding dict carries."""
    nm = Normalizer()
    stats = dict(min=torch.tensor([-1.0]), max=torch.tensor([1.0]), mean=torch.tensor([0.0]), std=torch.tensor([1.0]))
    for key in ['agentview_rgb', 'eye_in_hand_rgb', 'ee_pos', 'ee_ori', 'gripper_states', 'action']:
        f = (SingleFieldLinearNormalizer.create_manual(torch.tensor([0.5]), torch.tensor([0.1]), dict(stats))
             if key == 'ee_pos' else SingleFieldLinearNormalizer.create_identity())
        nm[key] = f
        nm.prompt_normalizer[key] = f
    return nm


def test_readout_offset_policy_hands_over_the_raw_ee_pos_and_the_label_rows(tmp_path):
    """KSP11Policy: predict_action -> the encoder gets the RAW ee_pos of the last obs step for that call only (the
    normaliser scales the receding one); compute_loss with the ksp11_ee_* rows -> e from the labels while training, the
    camera check logged (2 px off -> 2 sqrt 2), the rows stripped before BPP; without the rows -> the camera; every
    trainable parameter reached (learned_aux + the offset readout)."""
    path, P = camera_npz(tmp_path)
    enc = build(KSP11ObsEncoder, dict(readout_offset='on', corr_camera=str(path), corr='learned_aux'), p_drop=0.0)
    pol = _policy(enc, dict(total_train_steps=100), norm=False)
    pol.set_normalizer(_scaled_ee_normalizer())
    seen = []
    orig = enc._ee_point

    def spy(Bn, device):
        seen.append(dict(rows=None if enc._ee_rows is None else dict(enc._ee_rows),
                         raw=None if enc._ee_raw is None else np.array(enc._ee_raw), training=enc.training))
        return orig(Bn, device)
    enc._ee_point = spy
    # evaluation (the rollout's call): predict_action under inference mode
    pol.eval()
    enc.current_world_img = worlds(B, 1).float() / 255.0
    prompt, obs = inputs()
    with torch.inference_mode():
        pol.prompt(prompt)
        res = pol.predict_action(dict(obs))
    assert res['action'].shape == (B, 16, 10) and len(seen) == 1
    assert not seen[0]['training'] and seen[0]['rows'] is None
    assert np.allclose(seen[0]['raw'], obs['ee_pos'][:, -1].double().numpy())              # raw, not 0.5 x + 0.1
    assert enc._ee_raw is None and enc.trace['ksp11_e_valid'].all()
    # training with the label rows
    pol.train()
    recs, native = [], {}
    pol._log = recs.append
    orig_dl = pol.diffusion_loss
    pol.diffusion_loss = lambda cond, nat: (native.update(keys=sorted(nat)), orig_dl(cond, nat))[1]
    batch = _batch(labels=True)
    raw = batch['obs']['ee_pos'][:, -1].double().numpy()
    cam_px = SP.project_ee(raw, P)
    batch['ksp11_ee_px'] = torch.as_tensor(cam_px + 2.0, dtype=torch.float32)
    batch['ksp11_ee_vis'] = torch.tensor([True, True, False])

    def step(b):
        pol.ksp_step.fill_(50)
        pol._ksp_step_host = None
        pol.zero_grad(set_to_none=True)
        torch.manual_seed(3)
        return pol.compute_loss(b)
    loss = step(batch)
    s = seen[-1]
    assert s['training'] and s['rows'] is not None and np.allclose(s['rows']['px'], cam_px + 2.0, atol=1e-4)
    assert s['rows']['vis'].tolist() == [True, True, False] and np.allclose(s['raw'], raw)
    assert not [k for k in native['keys'] if str(k).startswith(('ksp11_ee_', 'ksp11_corr_'))]
    rec = [r for r in recs if 'l_diff' in r][-1]
    assert rec['ksp11_e_from_labels'] == 1.0 and abs(rec['ksp11_e_valid_frac'] - 2.0 / 3.0) < 1e-6
    assert abs(rec['ksp11_e_cam_err_px'] - 2.0 * np.sqrt(2.0)) < 1e-3
    assert enc._ee_rows is None and enc._ee_raw is None                                   # cleared after the call
    loss.backward()
    names = [n for n, p in pol.named_parameters() if p.requires_grad and p.grad is None]
    assert not names, names[:10]
    # training without the rows: the camera projection of the raw ee_pos
    recs.clear()
    assert torch.isfinite(step(_batch()))
    rec = [r for r in recs if 'l_diff' in r][-1]
    assert rec['ksp11_e_from_labels'] == 0.0 and 'ksp11_e_cam_err_px' not in rec and rec['ksp11_e_valid_frac'] == 1.0


def _tokens_after_hooks(enc):
    """What the prompt decoder / U-Net receive from BPP's tokenizer on receding-only calls: a forward hook registered
    AFTER the dropout hook sees its rewritten output."""
    got = []

    def hook(module, args, output):
        obs = args[0] if args else None
        if isinstance(output, tuple) and len(output) == 2 and isinstance(obs, dict) and 'prompt' not in obs:
            got.append(tuple(t.detach().clone() for t in output))
    enc.obs_encoder.register_forward_hook(hook)
    return got


def _train_step_capture(p, seed=3, via_config=False):
    """One training compute_loss (decoder dropout 0.1: base-stream draws) with obs_dropout p (set on the encoder, or
    through the train config) -> the tokenizer outputs, the localisation dicts, the corr current features, the log, the
    loss and the next base-stream draws."""
    enc = build(KSP11ObsEncoder, {}, p_drop=0.1)
    pol = _policy(enc, dict(total_train_steps=100, obs_dropout=p) if via_config else dict(total_train_steps=100))
    if p and not via_config:
        enc.set_obs_dropout(p)
    got = _tokens_after_hooks(enc)
    locs, cur = [], []
    ol, oc = enc._localize, enc._corr_current
    enc._localize = lambda *a, **k: (lambda r: (locs.append(r), r)[1])(ol(*a, **k))
    enc._corr_current = lambda *a, **k: (lambda r: (cur.append(r), r)[1])(oc(*a, **k))
    pol.train()
    pol.ksp_step.fill_(50)
    recs = []
    pol._log = recs.append
    torch.manual_seed(seed)
    loss = pol.compute_loss(_batch())
    probe = torch.rand(4)
    return dict(enc=enc, pol=pol, got=got, locs=locs, cur=cur, recs=recs, loss=loss.detach(), probe=probe)


def test_obs_dropout_p1_zeroes_only_the_agentview_tokens_in_training():
    """p = 1, training: the agentview token of both obs steps is exactly 0 in BOTH tokenizer outputs (prompt-decoder
    query and U-Net cond tokens) of every row; the wrist / low-dim tokens, p_t / k* / rho_t / static / w_t of the
    localiser and the correspondence's current features equal p = 0; obs_dropout_frac 1 logged; the base RNG stream
    after the step is p = 0's."""
    a, z = _train_step_capture(1.0), _train_step_capture(0.0)
    assert a['enc'].obs_dropout_installed and not z['enc'].obs_dropout_installed
    lay = z['enc']._obs_dropout_layout()
    assert lay['names']['receding'] == ['agentview_rgb', 'eye_in_hand_rgb', 'ee_ori', 'ee_pos', 'gripper_states']
    assert lay['receding'] == (5, 0) and lay['prompt'] == (5, 0)
    assert len(a['got']) == len(z['got']) == 1
    (pa, ra), (pz, rz) = a['got'][0], z['got'][0]
    assert ra.shape == rz.shape == (B, 2 * 5, D) and pa.shape == pz.shape
    av = torch.zeros(ra.shape[1], dtype=torch.bool)
    av[[0, 5]] = True                                       # agentview_rgb T-1 and T-0 (BPP's get_obs_names order)
    for x, y in ((pa, pz), (ra, rz)):
        assert float(x[:, av].abs().max()) == 0.0 and float(y[:, av].abs().max()) > 0
        assert torch.equal(x[:, ~av], y[:, ~av])            # wrist + low-dim tokens bit-identical
    la, lz = a['locs'][0], z['locs'][0]
    assert np.array_equal(la['p_t'], lz['p_t']) and np.array_equal(la['k_star'], lz['k_star'])
    assert np.array_equal(np.asarray(la['static']), np.asarray(lz['static']))
    assert torch.equal(torch.as_tensor(la['rho_t']), torch.as_tensor(lz['rho_t'])) and torch.equal(la['w_t'], lz['w_t'])
    ca, cz = a['cur'][0], z['cur'][0]
    assert torch.equal(ca['A'], cz['A']) and (ca['W'] is None) == (cz['W'] is None)
    assert ca['W'] is None or torch.equal(ca['W'], cz['W'])
    rec_a = [r for r in a['recs'] if 'l_diff' in r][-1]
    rec_z = [r for r in z['recs'] if 'l_diff' in r][-1]
    assert rec_a['obs_dropout_frac'] == 1.0 and 'obs_dropout_frac' not in rec_z
    assert torch.equal(a['probe'], z['probe'])              # the slow stream drew the mask, not the base stream
    assert not torch.allclose(a['loss'], z['loss'])         # the head saw other tokens


def test_obs_dropout_draws_from_the_slow_stream_only():
    """p = 0.5 through the train config (KSP11Policy installs the hook): the base RNG stream after the step equals
    p = 0's; the logged fraction is the realised one; the kept rows' tokens equal p = 0's."""
    a, z = _train_step_capture(0.5, via_config=True), _train_step_capture(0.0)
    assert a['enc'].obs_dropout_installed and a['pol'].ksp11_train_cfg['obs_dropout'] == 0.5
    assert torch.equal(a['probe'], z['probe'])
    frac = [r for r in a['recs'] if 'l_diff' in r][-1]['obs_dropout_frac']
    assert min(abs(frac - k / 3.0) for k in range(4)) < 1e-6
    (pa, ra), (pz, rz) = a['got'][0], z['got'][0]
    dropped = ra[:, 0].abs().amax(-1) == 0
    assert abs(float(dropped.float().mean()) - frac) < 1e-6 and torch.equal(ra[~dropped], rz[~dropped])
    assert torch.equal(pa[~dropped], pz[~dropped]) and bool((pa[dropped][:, [0, 5]] == 0).all())


def test_obs_dropout_is_training_only_absent_at_p0_and_follows_a_deep_copy():
    """Eval mode: even p = 1 zeroes nothing (outputs equal the no-hook encoder); set_obs_dropout(0) removes the hook;
    p = 0 through the config installs nothing; a deep copy (the EMA model) carries one hook bound to the copy."""
    import copy
    enc = build(KSP11ObsEncoder, {})
    pol = _policy(enc, dict(total_train_steps=100, obs_dropout=0.3))
    assert pol.ksp11_train_cfg['obs_dropout'] == 0.3 and enc.obs_dropout_installed and enc._obs_dropout_p == 0.3
    got = _tokens_after_hooks(enc)
    _eval(enc)
    prompt, obs = inputs()
    outs = []
    for p in (0.3, 1.0, 0.0):
        enc.set_obs_dropout(p)
        with torch.no_grad():
            enc.prompt(prompt)
            outs.append(enc(dict(obs))[0])
    assert not enc.obs_dropout_installed and len(enc.obs_encoder._forward_hooks) == 1      # only the capture hook
    assert torch.equal(outs[0], outs[2]) and torch.equal(outs[1], outs[2]) and len(got) == 3
    assert all(torch.equal(g[0], got[2][0]) and torch.equal(g[1], got[2][1]) for g in got)
    assert float(got[0][1][:, 0].abs().max()) > 0                                           # agentview tokens kept
    p0 = _policy(build(KSP11ObsEncoder, {}), dict(total_train_steps=100))
    assert p0.ksp11_train_cfg['obs_dropout'] == 0.0 and not p0.obs_encoder.obs_dropout_installed
    assert len(p0.obs_encoder.obs_encoder._forward_hooks) == 0                             # p = 0: nothing installed
    enc.set_obs_dropout(0.5)
    twin = copy.deepcopy(enc)
    mine = [h for h in twin.obs_encoder._forward_hooks.values()
            if getattr(h, '__func__', None) is KSP11ObsEncoder._obs_dropout_hook]
    assert len(mine) == 1 and mine[0].__self__ is twin and twin._obs_dropout_p == 0.5
    for bad in (1.5, -0.1, float('nan')):
        with pytest.raises(ValueError):
            enc.set_obs_dropout(bad)


# ------------------------------------------------------------------------------------------------ v11.3
@pytest.mark.parametrize('corr', ['frozen', 'learned_aux'])
def test_z_source_prompt_is_blind_to_the_current_frame_and_off_is_zero(corr):
    """SlowPathway (eval, zero_weight gates = 1): prompt -> Z (B, K_s, D) equal for two different current batches with
    the same prompt and for every row, = the Perceiver over the key-frame tokens K' of both views (token axis), moved by
    other key frames; off -> Z exactly 0; R equal to current's on the same inputs in both (R never reads Z)."""
    slow, _ = _slow(dict(corr=corr))
    assert slow.z_source == 'current' and not slow.gated
    kf = make_corr(slow, make_kf(slow, 14))
    g = torch.Generator().manual_seed(9)

    def cur_in():
        return (dict(A=torch.randn(B, 196, 32, generator=g), W=torch.randn(B, 196, 32, generator=g)),
                dict(A=torch.randn(B, 784, 32, generator=g), W=torch.randn(B, 784, 32, generator=g)))
    (c1, k1), (c2, k2) = cur_in(), cur_in()
    p_t = torch.tensor([0.0, 0.7, 1.9])

    def run(z, kf_=kf, c=c1, k=k1):
        slow.z_source = z
        with torch.no_grad():
            return slow(kf_, c, p_t, cur_corr=k)
    cur1, cur2 = run('current'), run('current', c=c2, k=k2)
    assert not torch.allclose(cur1['Z'], cur2['Z'])                       # current: Z reads the current frame
    pr1, pr2 = run('prompt'), run('prompt', c=c2, k=k2)
    assert pr1['Z'].shape == (B, 4, 48) and torch.equal(pr1['Z'], pr2['Z']) and float(pr1['Z'].abs().max()) > 0
    assert torch.equal(pr1['Z'], pr1['Z'][:1].expand(B, -1, -1))         # one Z per prompt, every row
    with torch.no_grad():
        want = slow.perceiver(torch.cat([kf['views'][v]['keys']['final'].reshape(1, -1, slow.d_m) for v in (0, 1)], 1))
    assert torch.allclose(pr1['Z'][0], want[0], atol=1e-6)
    kf2 = make_corr(slow, make_kf(slow, 14, seed=1))                     # other key frames -> another Z
    assert not torch.allclose(run('prompt', kf_=kf2)['Z'], pr1['Z'])
    off = run('off')
    assert off['Z'].shape == (B, 4, 48) and int(torch.count_nonzero(off['Z'])) == 0
    for res in (pr1, pr2, off):
        assert res['R'].shape == (B, 10, 48)
    assert torch.equal(pr1['R'], cur1['R']) and torch.equal(off['R'], cur1['R']) and torch.equal(pr2['R'], cur2['R'])
    assert float(cur1['R'].abs().max()) > 0
    slow.z_source = 'current'


@pytest.mark.parametrize('z', ['prompt', 'off'])
def test_z_source_backward_keeps_every_slow_parameter_in_the_graph(z):
    """Training-mode backward through Z and R (learned_aux): every trainable slow parameter has a gradient (DDP without
    find_unused_parameters); the current-side matcher (self_q, cross) and the candidate gate get exactly 0 (they only
    reach Z through 0 x Qp); prompt: the Perceiver and the key-side tokenizer get a real gradient; off: the Perceiver /
    tokenizer exactly 0, the explicit readout a real one."""
    slow, _ = _slow(dict(z_source=z, corr='learned_aux'))
    slow.train()
    assert slow.z_source == z
    kf = make_corr(slow, make_kf(slow, 14))
    g = torch.Generator().manual_seed(4)
    cur = dict(A=torch.randn(B, 196, 32, generator=g), W=torch.randn(B, 196, 32, generator=g))
    cur_corr = dict(A=torch.randn(B, 784, 32, generator=g), W=torch.randn(B, 784, 32, generator=g))
    res = slow(kf, cur, torch.tensor([0.0, 0.7, 1.9]), cur_corr=cur_corr)
    loss = (res['Z'] * torch.randn(res['Z'].shape, generator=g)).sum() + \
        (res['R'] * torch.randn(res['R'].shape, generator=g)).sum()
    assert torch.isfinite(loss)
    loss.backward()
    names = [n for n, p in slow.named_parameters() if p.requires_grad and p.grad is None]
    assert not names, names[:10]
    gmax = lambda p: float(p.grad.abs().max())                            # noqa: E731
    for blk in slow.matcher.blocks:
        assert gmax(blk.self_q.out_proj.weight) == 0.0 and gmax(blk.cross.out_proj.weight) == 0.0
    assert all(gmax(p) == 0.0 for p in slow.gate.parameters())
    assert gmax(slow.corr.mlp_r.fc1.weight) > 0
    if z == 'prompt':
        assert gmax(slow.perceiver.queries) > 0 and gmax(slow.tokenizer.W_in.weight) > 0
    else:
        assert all(gmax(p) == 0.0 for p in slow.perceiver.parameters())
        assert all(gmax(p) == 0.0 for p in slow.tokenizer.parameters())
        assert int(torch.count_nonzero(res['Z'])) == 0


@pytest.mark.parametrize('z', ['prompt', 'off'])
def test_z_source_encoder_layout_trace_and_training_step(z):
    """KSP11ObsEncoder: the state dict of current (names, values: no new parameter, no RNG draw); eval: L2 and R slots
    bit-identical to current, Z exactly 0 (off) / one Z for every row that does not move with the current frame
    (prompt); compiled info z_source; a training step: finite loss, every trainable parameter reached, the train-log keys
    of current. corr: learned forces current."""
    ev, ref = _eval(build(KSP11ObsEncoder, dict(z_source=z))), _eval(build(KSP11ObsEncoder, {}))
    assert ev.ksp11_slow.z_source == z and ref.ksp11_slow.z_source == 'current'
    sd, sr = ev.state_dict(), ref.state_dict()
    assert list(sd) == list(sr) and all(torch.equal(sd[k], sr[k]) for k in sd)
    assert ev.cond_layout() == ref.cond_layout() and tuple(ev.output_shape()) == tuple(ref.output_shape())
    lay = ev.cond_layout()
    l2, sz = lay['l2'], lay['slow']
    prompt, obs = inputs()
    obs2 = {k: torch.rand(v.shape, generator=torch.Generator().manual_seed(21)) for k, v in obs.items()}
    with torch.no_grad():
        ev.prompt(prompt)
        a, _ = ev(dict(obs))
        a2, _ = ev(dict(obs2))
        ref.prompt(prompt)
        b, _ = ref(dict(obs))
    assert ev.compiled_info['ksp11']['z_source'] == z and ref.compiled_info['ksp11']['z_source'] == 'current'
    assert torch.equal(a[:, :l2], b[:, :l2]) and torch.equal(a[:, l2 + sz:], b[:, l2 + sz:])     # L2 and R unchanged
    assert float(b[:, l2:l2 + sz].abs().max()) > 0
    Za, Za2 = a[:, l2:l2 + sz], a2[:, l2:l2 + sz]
    if z == 'off':
        assert int(torch.count_nonzero(Za)) == 0 and int(torch.count_nonzero(Za2)) == 0
    else:
        assert float(Za.abs().max()) > 0 and torch.equal(Za, Za[:1].expand_as(Za)) and torch.equal(Za2, Za)
        assert not torch.equal(a2[:, :l2], a[:, :l2])                    # the current frame did change
    keys_z = None
    for zz in (z, 'current'):
        enc = build(KSP11ObsEncoder, dict(z_source=zz), p_drop=0.1)
        pol = _policy(enc, dict(total_train_steps=100))
        pol.train()
        pol.ksp_step.fill_(50)
        recs = []
        pol._log = recs.append
        loss = pol.compute_loss(_batch(src_in_block=False))
        loss.backward()
        assert torch.isfinite(loss)
        names = [n for n, p in pol.named_parameters() if p.requires_grad and p.grad is None]
        assert not names, names[:10]                                     # DDP: every trainable parameter is reached
        keys = {k for k in [r for r in recs if 'l_diff' in r][-1] if not str(k).startswith('ksp11_t_')}
        if zz == z:
            keys_z = keys
    assert keys_z == keys and not [k for k in keys_z if 'z_source' in str(k)]   # the train log gets nothing new
    lr = build(KSP11ObsEncoder, dict(corr='learned', z_source=z))
    assert lr.ksp11_slow.z_source == 'current' and lr.ksp11_cfg['z_source'] == 'current'


# ------------------------------------------------------------------------------------------------ v12 (brief M6)
from ksp11.matcher import (SERVO_PHI_DIM, apply_servo_shift, gate_loss, select_explicit_soft,  # noqa: E402
                           selection_weights, servo_features)

SERVO_KEYS = {'obs_encoder.ksp11_slow.servo.W.weight', 'obs_encoder.ksp11_slow.servo.W.bias'}


def _sd_eq(a, b) -> bool:
    """torch.equal that tolerates the non-tensor entries BPP's policy state dict carries (executor, Phase 1k bring-up:
    `_extra_training_split_info = None` in servo off and on alike): both None -> equal."""
    if a is None or b is None:
        return a is None and b is None
    return torch.equal(a, b)


def test_v12_switches_off_are_the_v11_3_encoder_and_policy():
    """gate_mode v11 / servo_residual off (pinned or by default): the same state dict (names, values), the same output,
    no servo module / hook, no new train-log key."""
    ref = _eval(build(KSP11ObsEncoder, {}))
    pin = _eval(build(KSP11ObsEncoder, dict(gate_mode='v11', gate_tau_sel=0.1, servo_residual='off')))
    assert ref.gate_mode == pin.gate_mode == 'v11' and not ref.servo_on and ref.ksp11_slow.servo is None
    assert float(ref.ksp11_slow.gate.mlp[-1].weight.abs().max()) == 0.0               # v11: the zero last layer
    sr, sp = ref.state_dict(), pin.state_dict()
    assert list(sr) == list(sp) and all(torch.equal(sr[k], sp[k]) for k in sr)
    assert not [k for k in sr if '.servo.' in k]
    prompt, obs = inputs()
    with torch.no_grad():
        ref.prompt(prompt)
        a, _ = ref(dict(obs))
        pin.prompt(prompt)
        b, _ = pin(dict(obs))
    assert torch.equal(a, b) and 'ksp11_servo_shift' not in ref.trace
    assert ref._servo_shift is None and ref._gate_out is None
    pol = _policy(build(KSP11ObsEncoder, {}), dict(total_train_steps=100))
    assert not pol.servo_hook_installed
    pol.train()
    pol.ksp_step.fill_(50)
    recs = []
    pol._log = recs.append
    pol.compute_loss(_batch())
    rec = [r for r in recs if 'l_diff' in r][-1]
    assert not {'l_gate', 'g_active_mean', 'servo_W_norm', 'servo_shift_rms'} & set(rec)


def test_v12_select_explicit_soft_matches_the_numpy_twin_and_tends_to_the_argmax():
    g = torch.Generator().manual_seed(5)
    kinds = torch.as_tensor([KF.type_index(k) for k in KINDS10])
    kappa, gg, r = torch.rand(B, 10, generator=g), torch.rand(10, generator=g), torch.randn(B, 10, 6, generator=g)
    for tau in (0.1, 1e-4):
        s, v, c, W = select_explicit_soft(kinds, kappa, gg, r, tau)
        rs, rv, rc, rW = KF.select_explicit_soft_np(kinds.numpy(), kappa.numpy(), gg.numpy(), r.numpy(), tau)
        assert np.allclose(s.numpy(), rs, atol=1e-5) and np.allclose(W.numpy(), rW, atol=1e-5)
        assert np.array_equal(v.numpy(), rv) and np.array_equal(c.numpy(), rc)
        assert W.shape == (B, 4, 10) and s.dtype == r.dtype
    s11, v11, c11 = select_explicit(kinds, kappa, gg, r)
    s, v, c, W = select_explicit_soft(kinds, kappa, gg, r, 1e-4)
    assert torch.equal(c, c11) and torch.equal(v, v11) and torch.allclose(s[:, -1], s11[:, -1])
    for j in range(4):
        assert torch.allclose(s[:, j], gg[c11[:, j]][:, None] * s11[:, j], atol=1e-5)    # tau -> 0: g_best r_best
    oh = selection_weights(c11, 10)
    assert torch.allclose(W, oh, atol=1e-5) and np.array_equal(oh.numpy(), KF.selection_weights_np(c11.numpy(), 10))


def test_v12_gate_init_is_small_normal_from_a_private_stream():
    """gate_mode v12: the last gate layer ~ N(0, 0.01^2) (b_g stays -2: g differs across candidates from step 1), drawn
    from a private generator: every other parameter and the global RNG stream equal v11's at the same seed."""
    outs = {}
    for mode in ('v11', 'v12'):
        c = C11.resolve(dict(SMALL, gate_mode=mode))
        torch.manual_seed(0)
        slow = SlowPathway(c, 32, 48, perceiver_heads=4, dropout=0.0)
        outs[mode] = (slow, torch.rand(4))
    (s11, r11), (s12, r12) = outs['v11'], outs['v12']
    assert torch.equal(r11, r12)
    w = s12.gate.mlp[-1].weight
    assert float(s11.gate.mlp[-1].weight.abs().max()) == 0.0 and 0.004 < float(w.std()) < 0.02
    assert torch.allclose(s12.gate.mlp[-1].bias, torch.tensor([-2.0]))
    a, b = s11.state_dict(), s12.state_dict()
    assert list(a) == list(b) and all(torch.equal(a[k], b[k]) for k in a if k != 'gate.mlp.2.weight')
    kf = make_kf(s12, 14)
    assert float(kf['g'].std()) > 0                                                # g differs across candidates


@pytest.mark.parametrize('mode', ['v11', 'v12'])
def test_v12_gradient_reaches_the_candidate_gate_through_the_slots(mode):
    """readout_gate_input off, z_source off (no Perceiver path to g): a loss on R reaches the candidate gate under v12
    (soft selection, slot = sum w g r) and not under v11 (argmax, slot = r)."""
    slow, _ = _slow(dict(gate_mode=mode, z_source='off'))
    kf = make_corr(slow, make_kf(slow, 14))
    cur = dict(A=torch.randn(B, 196, 32), W=torch.randn(B, 196, 32))
    cur_corr = dict(A=torch.randn(B, 784, 32), W=torch.randn(B, 784, 32))
    res = slow(kf, cur, torch.tensor([0.0, 0.7, 1.9]), cur_corr=cur_corr)
    w = torch.randn(res['R'].shape, generator=torch.Generator().manual_seed(4))
    (res['R'] * w).sum().backward()
    grads = [p.grad for p in slow.gate.parameters()]
    if mode == 'v12':
        assert any(gr is not None and float(gr.abs().max()) > 0 for gr in grads)
        assert res['views'][0]['sel_w'].shape == (B, 4, res['views'][0]['corr_C'])
    else:
        assert all(gr is None or float(gr.abs().max()) == 0.0 for gr in grads)


def test_v12_gate_loss_matches_the_numpy_twin_on_a_toy_prompt():
    """Candidates at world coordinates 2, 5, 9 (+ a random control at 4.8, outside the loss); p_t 4.6 -> only 5 is
    active, 8.7 -> only 9 (radius 0.5: the executor's K11_P1j report found the old 8.2 stale after 1.0 -> 0.5); the
    gradient pushes the active gate up and the inactive ones down."""
    kinds = torch.as_tensor([KF.type_index(k) for k in ('grasp', 'transit_start', 'release', 'random')])
    p_c = np.array([2.0, 5.0, 9.0, 4.8])
    p_t = torch.tensor([4.6, 8.7])
    g = torch.tensor([0.1, 0.7, 0.2, 0.9], requires_grad=True)
    out = gate_loss(g, kinds, p_c, p_t)
    l_np, _, _ = KF.gate_loss_np(g.detach().numpy(), kinds.numpy(), p_c, p_t.numpy())
    assert abs(float(out['l_gate']) - l_np) < 1e-5
    assert out['y'].tolist() == [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    gate_loss(g, kinds, p_c, p_t[:1])['l_gate'].backward()                         # one row: p_t 4.6
    assert float(g.grad[3]) == 0.0 and float(g.grad[0]) > 0 and float(g.grad[2]) > 0 and float(g.grad[1]) < 0
    none = gate_loss(g[3:], kinds[3:], p_c[3:], p_t)
    assert float(none['l_gate']) == 0.0 and none['l_gate'].requires_grad


def test_v12_training_step_adds_the_gate_loss_keeps_p7_and_reaches_every_parameter():
    """gate_mode v12 (+ matcher_init default): loss = L_diff + gate_weight L_gate, logged l_gate / gate_weight /
    g_active_mean / g_inactive_mean; L_diff equals v11's at the same seed (P7: the U-Net cond columns are zero); every
    trainable parameter is reached and the gate's last layer gets a gradient from step 0; nothing stays stashed."""
    ld = {}
    for mode in ('v11', 'v12'):
        cfg = dict(gate_mode='v12', matcher_init='default') if mode == 'v12' else {}
        enc = build(KSP11ObsEncoder, cfg, p_drop=0.1)
        pol = _policy(enc, dict(total_train_steps=100, gate_weight=0.5))
        pol.train()
        pol.ksp_step.fill_(50)
        recs = []
        pol._log = recs.append
        torch.manual_seed(3)
        loss = pol.compute_loss(_batch(src_in_block=False))
        rec = [r for r in recs if 'l_diff' in r][-1]
        ld[mode] = rec['l_diff']
        if mode == 'v11':
            assert 'l_gate' not in rec
            continue
        assert rec['gate_weight'] == 0.5 and rec['l_gate'] > 0 and 'g_inactive_mean' in rec
        assert abs(float(loss) - (rec['l_diff'] + 0.5 * rec['l_gate'])) < 1e-4
        assert abs(rec['loss'] - float(loss)) < 1e-4
        for k in ('g_active_mean', 'g_inactive_mean'):
            assert rec[k] is None or 0.0 < rec[k] < 1.0
        loss.backward()
        names = [n for n, p in pol.named_parameters() if p.requires_grad and p.grad is None]
        assert not names, names[:10]
        assert float(enc.ksp11_slow.gate.mlp[-1].weight.grad.abs().max()) > 0
        assert enc._gate_out is None and not enc._gate_loss_on
    assert abs(ld['v11'] - ld['v12']) <= 1e-6 * max(1.0, abs(ld['v11']))


def _servo_pair(tmp_path, seed=0, **extra):
    path, _ = camera_npz(tmp_path)
    base = dict(readout_offset='on', corr_camera=str(path), **extra)
    return (build(KSP11ObsEncoder, base, seed=seed), build(KSP11ObsEncoder, dict(base, servo_residual='on'), seed=seed))


def _seeded_policy(enc, train=None, norm=True, seed=0):
    """_policy(enc) with the global RNG reseeded first: two policies built this way get the same U-Net init whatever was
    built in between (the U-Net draws from the global stream at construction)."""
    torch.manual_seed(seed)
    return _policy(enc, train, norm=norm)


def test_servo_features_match_the_numpy_twin_and_never_carry_nan():
    g = torch.Generator().manual_seed(12)
    sel = torch.softmax(torch.randn(3, 4, 5, generator=g), -1)
    sel[:, 1] = 0.0                                                                  # release absent
    kappa, m = torch.rand(3, 5, generator=g), torch.rand(3, 5, 2, generator=g)
    e = torch.rand(3, 2, generator=g)
    e[2] = float('nan')
    ev, p_t = torch.tensor([True, False, True]), torch.tensor([0.3, 1.7, 2.0])
    out = servo_features(sel, kappa, m, e, ev, p_t)
    ref = KF.servo_features_np(sel.numpy(), kappa.numpy(), m.numpy(), e.numpy(), ev.numpy(), p_t.numpy())
    assert out.shape == (3, SERVO_PHI_DIM) == (3, 22) and np.allclose(out.numpy(), ref, atol=1e-5)
    assert float(out[1:].abs()[:, :20].max()) == 0.0 and out[:, 21].tolist() == [1.0, 0.0, 0.0]
    leaf = m.clone().requires_grad_(True)
    servo_features(sel, kappa, leaf, e, None, p_t).sum().backward()
    assert torch.isfinite(leaf.grad).all() and float(leaf.grad[2].abs().max()) == 0.0
    assert float(leaf.grad[0].abs().max()) > 0
    z = servo_features(torch.zeros(3, 4, 0), torch.zeros(3, 0), torch.zeros(3, 0, 2), e, ev, None)
    assert z.shape == (3, 22) and float(z[:, :21].abs().max()) == 0.0


def test_servo_state_dict_is_the_old_set_plus_w_optimiser_ema_and_deep_copy(tmp_path):
    """servo_residual on adds exactly obs_encoder.ksp11_slow.servo.W.{weight, bias} (zeros, 10 x 22) to the policy
    state dict, every other key / value as off at the same seed (no random draw); a saved off (v11) state dict loads
    with exactly these two missing (the Stage 0 warm-start rule accepts them); BPP's optimiser (+ its validation) and the
    EMA's parameter list reach W; a deep copy (EMA / eval copies) carries its own hook."""
    import copy
    from behavior_prompting.train_network.utils.training_utils import validate_optimizer_parameters
    from ksp11.warmstart import check_ksp11_keys
    off, on = _servo_pair(tmp_path)
    # each policy from the same seed (the K11_P1j report: built back to back, the second U-Net took the RNG stream after
    # the first one, so 66 model.* tensors differed - a test-order effect, not the servo)
    p_off, p_on = _seeded_policy(off, norm=False), _seeded_policy(on, norm=False)
    assert on.servo_on and not off.servo_on and p_on.servo_hook_installed and not p_off.servo_hook_installed
    so, sn = p_off.state_dict(), p_on.state_dict()
    assert set(sn) == set(so) | SERVO_KEYS and not set(so) & SERVO_KEYS
    assert [k for k in sn if k in so] == list(so) and all(_sd_eq(so[k], sn[k]) for k in so)
    W = on.ksp11_slow.servo.W
    assert tuple(W.weight.shape) == (10, 22) and float(W.weight.abs().max()) == 0 and float(W.bias.abs().max()) == 0
    keys = p_on.load_state_dict(so, strict=False)
    assert set(keys.missing_keys) == SERVO_KEYS and not keys.unexpected_keys
    check_ksp11_keys(keys.missing_keys, [], [], 'fixed')
    opt = p_on.get_optimizer(lr=1e-4, weight_decay=1e-6, betas=[0.95, 0.999])
    ids = {id(p) for gr in opt.param_groups for p in gr['params']}
    assert {id(W.weight), id(W.bias)} <= ids and {id(W.weight), id(W.bias)} <= {id(p) for p in p_on.parameters()}
    validate_optimizer_parameters(opt, p_on)
    cp = copy.deepcopy(p_on)
    hooks = [h for h in cp.model._forward_hooks.values() if getattr(h, '__func__', None) is KSP11Policy._servo_hook]
    assert len(hooks) == 1 and hooks[0].__self__ is cp and cp.obs_encoder.ksp11_slow.servo is not None
    with pytest.raises(ValueError, match='prediction_type'):
        KSP11Policy(shape_meta(), DDPMScheduler(num_train_timesteps=8, prediction_type='v_prediction'),
                    _servo_pair(tmp_path)[1], ksp11_train=dict(total_train_steps=10, log_path=os.devnull),
                    num_inference_steps=2, diffusion_step_embed_dim=16, down_dims=(16, 32), n_groups=4)


def test_servo_step0_loss_equals_off_and_w_moves_after_one_step(tmp_path):
    """W = 0: the training loss of servo on equals off bit for bit (same seed); W and b get a gradient at step 0 (direct
    path), every trainable parameter is reached, one optimiser step makes W != 0 and the next step logs servo_W_norm /
    servo_shift_rms > 0."""
    off, on = _servo_pair(tmp_path)
    out = []
    for enc in (off, on):
        pol = _seeded_policy(enc, dict(total_train_steps=100))         # the same U-Net init for both (see above)
        pol.train()
        pol.ksp_step.fill_(50)
        recs = []
        pol._log = recs.append
        torch.manual_seed(3)
        out.append((pol, recs, pol.compute_loss(_batch())))
    assert torch.equal(out[0][2], out[1][2])
    pol, recs, loss = out[1]
    rec = [r for r in recs if 'l_diff' in r][-1]
    assert rec['servo_W_norm'] == 0.0 and rec['servo_shift_rms'] == 0.0 and 0.0 < rec['servo_phi_valid_frac'] <= 1.0
    W = on.ksp11_slow.servo.W
    opt = pol.get_optimizer(lr=1e-2, weight_decay=0.0, betas=[0.9, 0.999])
    opt.zero_grad()
    loss.backward()
    assert float(W.weight.grad.abs().max()) > 0 and float(W.bias.grad.abs().max()) > 0
    names = [n for n, p in pol.named_parameters() if p.requires_grad and p.grad is None]
    assert not names, names[:10]
    opt.step()
    assert float(W.weight.abs().max()) > 0
    recs.clear()
    pol.ksp_step.fill_(50)
    pol._ksp_step_host = None
    torch.manual_seed(3)
    assert torch.isfinite(pol.compute_loss(_batch()))
    rec = [r for r in recs if 'l_diff' in r][-1]
    assert rec['servo_W_norm'] > 0 and rec['servo_shift_rms'] > 0
    assert on._servo_shift is None and on._servo_phi is None                       # cleared after the call


@pytest.mark.parametrize('pred', ['epsilon', 'sample'])
def test_servo_hook_shifts_the_implied_x0_by_exactly_the_shift(tmp_path, pred):
    """The U-Net hook: epsilon -> output - sqrt(abar_t) / sqrt(1 - abar_t) s, so the scheduler's x0 moves by exactly s
    (scalar t of the denoising loop and a per-row t of training); sample -> output + s; the rows repeated by
    train_diffusion_n_samples take their row's shift; a call without a shift is an error."""
    on = _servo_pair(tmp_path)[1]
    sched = DDPMScheduler(num_train_timesteps=8, clip_sample=False, prediction_type=pred)
    pol = KSP11Policy(shape_meta(), sched, on, ksp11_train=dict(total_train_steps=10, log_path=os.devnull),
                      num_inference_steps=2, diffusion_step_embed_dim=16, down_dims=(16, 32), n_groups=4)
    g = torch.Generator().manual_seed(7)
    x = torch.randn(B, 16, 10, generator=g)
    cond = torch.randn(B, int(np.prod(on.output_shape())), generator=g)
    s = 0.1 * torch.randn(B, 10, generator=g)
    with torch.no_grad():
        with pytest.raises(RuntimeError, match='servo shift'):
            pol.model(x, 1, local_cond=None, global_cond=cond)
        on._servo_shift = s
        for t in (0, 3, 7):
            raw = pol.model.forward(x, t, local_cond=None, global_cond=cond)           # hooks bypassed
            sh = pol.model(x, t, local_cond=None, global_cond=cond)
            x0r = sched.step(raw, t, x).pred_original_sample
            x0s = sched.step(sh, t, x).pred_original_sample
            assert torch.allclose(x0s - x0r, s[:, None, :].expand_as(x0r), atol=1e-4), t
        tt = torch.tensor([0, 3, 7])
        raw = pol.model.forward(x, tt, local_cond=None, global_cond=cond)
        sh = pol.model(x, tt, local_cond=None, global_cond=cond)
        if pred == 'epsilon':
            coef = torch.as_tensor(KF.servo_coef_np(sched.alphas_cumprod.numpy(), tt.numpy()), dtype=torch.float32)
            assert torch.allclose(raw - sh, coef[:, None, None] * s[:, None, :], atol=1e-5)
        else:
            assert torch.allclose(sh - raw, s[:, None, :].expand_as(raw), atol=1e-6)
        x2, c2 = torch.repeat_interleave(x, 2, 0), torch.repeat_interleave(cond, 2, 0)
        t2 = torch.repeat_interleave(tt, 2, 0)
        d2 = pol.model(x2, t2, local_cond=None, global_cond=c2) - pol.model.forward(x2, t2, local_cond=None,
                                                                                    global_cond=c2)
        want = apply_servo_shift(torch.zeros(2 * B, 16, 10), t2, torch.repeat_interleave(s, 2, 0),
                                 sched.alphas_cumprod, pred)
        assert torch.allclose(d2, want, atol=1e-5)
    on._servo_shift = None


def test_servo_knockout_zeroes_the_shift_and_the_trace_carries_shift_and_phi(tmp_path):
    """predict_action: trace ksp11_servo_shift (B, 10) = W phi + b of ksp11_servo_phi (B, 22); the 'servo' knockout
    zeroes the shift (phi unchanged) and changes the actions (same sampling noise); the stash is cleared after the call;
    the knockout on a servo-off encoder and an unknown knockout are errors."""
    off, on = _servo_pair(tmp_path)
    pol = _policy(on)
    W = on.ksp11_slow.servo.W
    with torch.no_grad():
        W.weight.copy_(0.1 * torch.randn(W.weight.shape, generator=torch.Generator().manual_seed(8)))
        W.bias.fill_(0.05)
    pol.eval()
    on.current_world_img = worlds(B, 1).float() / 255.0
    prompt, obs = inputs()
    acts, trs = {}, {}
    for ko in ('none', 'servo'):
        on.ksp11_knockout = ko
        with torch.inference_mode():
            pol.prompt(prompt)
            torch.manual_seed(0)
            acts[ko] = pol.predict_action(dict(obs))['action']
        trs[ko] = dict(on.trace)
    on.ksp11_knockout = 'none'
    sh, phi = trs['none']['ksp11_servo_shift'], trs['none']['ksp11_servo_phi']
    assert sh.shape == (B, 10) and phi.shape == (B, 22) and np.abs(sh).max() > 0
    want = phi @ W.weight.detach().numpy().T + W.bias.detach().numpy()
    assert np.allclose(sh, want, atol=1e-5) and phi[:, 21].all()                    # e valid (camera projection)
    assert np.all(trs['servo']['ksp11_servo_shift'] == 0) and np.allclose(trs['servo']['ksp11_servo_phi'], phi)
    assert not torch.allclose(acts['none'], acts['servo'])
    assert on._servo_shift is None and on._servo_phi is None
    arr = TR.summarize_trace11([0], [trs['none']], 0)
    assert arr['servo_shift'].shape == (1, 10) and TR.trace_summary11(arr)['servo_shift_rms'] > 0
    ev = _eval(off)
    ev.set_ee_pos(obs['ee_pos'])
    for ko, match in (('servo', 'servo_residual'), ('bogus', 'ksp11_knockout')):
        ev.ksp11_knockout = ko
        with torch.no_grad(), pytest.raises(ValueError, match=match):
            ev.prompt(prompt)
            ev(dict(obs))
    ev.ksp11_knockout = 'none'


def test_v12_screen_config_training_step_reaches_every_parameter(tmp_path):
    """ksp11_chain_aux_v12's switches (learned_aux, readout_offset, gate_mode v12, matcher_init default, servo on) on the
    small test encoder, with the corr label rows: finite loss = L_diff + corr_weight L_corr + gate_weight L_gate, every
    trainable parameter reached, the v12 train-log keys present."""
    path, _ = camera_npz(tmp_path)
    enc = build(KSP11ObsEncoder, dict(corr='learned_aux', readout_offset='on', corr_camera=str(path), gate_mode='v12',
                                      matcher_init='default', servo_residual='on'), p_drop=0.1)
    pol = _policy(enc, dict(total_train_steps=100))
    pol.train()
    pol.ksp_step.fill_(50)
    recs = []
    pol._log = recs.append
    torch.manual_seed(3)
    loss = pol.compute_loss(_batch(labels=True))
    assert torch.isfinite(loss)
    rec = [r for r in recs if 'l_diff' in r][-1]
    assert {'l_gate', 'g_active_mean', 'g_inactive_mean', 'servo_W_norm', 'servo_shift_rms', 'l_corr'} <= set(rec)
    want = rec['l_diff'] + rec['corr_weight'] * rec['l_corr'] + rec['gate_weight'] * rec['l_gate']
    assert abs(float(loss) - want) < 1e-4
    loss.backward()
    names = [n for n, p in pol.named_parameters() if p.requires_grad and p.grad is None]
    assert not names, names[:10]


# ------------------------------------------------------------------------------------------------ v13 (brief M7)
import torch.nn.functional as F  # noqa: E402

from ksp11.matcher import (SERVO13_PHI_DIM, ServoHead13, next_choice, select_explicit_next, servo_active,  # noqa: E402
                           servo_features_v13)

SERVO13_KEYS = {f'obs_encoder.ksp11_slow.servo13.{n}.{p}' for n in ('fc1', 'fc2') for p in ('weight', 'bias')}
V13 = dict(kf_select='next', servo_residual='on', servo_version='v13', z_source='off', matcher='off')


def _v13cfg(tmp_path, **extra):
    """The ksp11_chain_aux_v13 switches (corr frozen unless extra says otherwise) with a test camera file."""
    return dict(V13, corr_camera=str(camera_npz(tmp_path)[0]), **extra)


def _pair13(tmp_path, train=None, p_drop=0.0, norm=True, **extra):
    """[(policy, encoder)] for servo_residual off and on (every other v13 switch equal), each policy built right after its
    encoder from the same seed: the U-Nets are identical as long as the servo head draws nothing from the global stream.
    norm=False = no normalizer set (BPP's optimizer check counts the fitted normalizer's frozen params as model
    parameters it never optimises: executor, Phase 1k bring-up - the state-dict / optimizer tests build without one, as
    the v12 test does)."""
    out = []
    for servo in ('off', 'on'):
        enc = build(KSP11ObsEncoder, dict(_v13cfg(tmp_path, **extra), servo_residual=servo), p_drop=p_drop)
        out.append((_policy(enc, dict(train or dict(total_train_steps=100)), norm=norm), enc))
    return out


def test_v13_next_selection_matches_the_numpy_twin_and_needs_no_g():
    """next_choice / select_explicit_next = keyframes.select_next_np / select_explicit_next_np on the brief's toy prompt
    (grasps at 0.1 / 2.1, releases at 0.9 / 2.9; p_t 0.3 / 0.5 / 2.95 / 3.5 and a NaN row -> the largest kappa), p_c as
    numpy or tensor; one-hot weights; the random slot as select_explicit; the gradient reaches the chosen readouts only."""
    names = ('first', 'grasp', 'release', 'random', 'grasp', 'release', 'transit_start', 'random')
    kinds = torch.as_tensor([KF.type_index(k) for k in names])
    p_c = np.array([0.0, 0.1, 0.9, 1.5, 2.1, 2.9, 1.2, 2.5])
    g = torch.Generator().manual_seed(13)
    kappa = torch.rand(5, len(names), generator=g)
    r = torch.randn(5, len(names), 6, generator=g).requires_grad_(True)
    p_t = torch.tensor([0.3, 0.5, 2.95, 3.5, float('nan')])
    s, v, c, W = select_explicit_next(kinds, kappa, p_c, p_t, r)
    rs, rv, rc, rW = KF.select_explicit_next_np(kinds.numpy(), kappa.numpy(), p_c, p_t.numpy(), r.detach().numpy())
    assert np.array_equal(c.numpy(), rc) and np.array_equal(v.numpy(), rv) and np.allclose(W.numpy(), rW)
    assert np.allclose(s.detach().numpy(), rs, atol=1e-6) and W.dtype == torch.float32 and W.shape == (5, 4, len(names))
    assert c[:4, 0].tolist() == [1, 4, 4, 4] and c[:4, 1].tolist() == [2, 2, 5, 5]      # grasp / release
    assert int(c[4, 0]) == (1 if float(kappa[4, 1]) >= float(kappa[4, 4]) else 4)      # no p_t: the largest kappa
    assert (c[:, 2] == 6).all() and (c[:, 3] == -1).all()                               # one transit_start, no end
    assert torch.equal(next_choice(kinds, kappa, p_c, p_t), c)
    assert torch.equal(next_choice(kinds, kappa, torch.as_tensor(p_c), p_t), c)
    assert torch.equal(next_choice(kinds, kappa, p_c, None)[:, :2], next_choice(kinds, kappa, p_c, torch.full((5,),
                                                                                                         float('nan')))[:, :2])
    (s[:, :4] ** 2).sum().backward()
    hit = torch.zeros(5, len(names), dtype=torch.bool)
    for b in range(5):
        for j in range(4):
            if int(c[b, j]) >= 0:
                hit[b, int(c[b, j])] = True
    assert torch.equal(r.grad.abs().sum(-1) > 0, hit)


def test_v13_servo_active_and_features_match_the_numpy_twins_with_a_bounded_gradient():
    """servo_active / servo_features_v13 = their numpy twins (open -> grasp, closed -> release, the fallbacks; an
    invalid e and a missing candidate zero the first 5 entries, the phase stays); the gradient into m_soft is finite
    and bounded by ~1 / SERVO_UNIT_EPS, also with the end effector exactly on the match (d = 0)."""
    chosen = torch.tensor([[2, 0, 1, 3], [-1, 0, 1, 3], [2, -1, 1, -1], [4, 0, 1, 3]])
    closed = torch.tensor([False, True, True, False])
    active = servo_active(chosen, closed)
    assert np.array_equal(active.numpy(), KF.servo_active_np(chosen.numpy(), closed.numpy()))
    assert active.tolist() == [2, 0, -1, 4]
    g = torch.Generator().manual_seed(14)
    kappa, m = torch.rand(4, 5, generator=g), torch.rand(4, 5, 2, generator=g)
    e = torch.rand(4, 2, generator=g)
    e[1] = float('nan')                                                    # row 1: e invalid
    e[3] = m[3, 4]                                                         # row 3: d = 0 exactly
    out = servo_features_v13(active, kappa, m, e, None, closed)
    ref = KF.servo_features_v13_np(active.numpy(), kappa.numpy(), m.numpy(), e.numpy(), None, closed.numpy())
    assert out.shape == (4, SERVO13_PHI_DIM) == (4, 6) and out.dtype == torch.float32
    assert np.allclose(out.numpy(), ref, atol=1e-6)
    assert out[:, 4].tolist() == [1.0, 0.0, 0.0, 1.0] and out[:, 5].tolist() == [0.0, 1.0, 1.0, 0.0]
    assert float(out[1:3, :5].abs().max()) == 0.0 and float(out[3, :2].abs().max()) == 0.0
    leaf = m.clone().requires_grad_(True)
    servo_features_v13(active, kappa, leaf, e, None, closed).sum().backward()
    assert torch.isfinite(leaf.grad).all() and float(leaf.grad.abs().max()) <= 2.0 / KF.SERVO_UNIT_EPS
    assert float(leaf.grad[0, 2].abs().max()) > 0 and float(leaf.grad[1:3].abs().max()) == 0.0
    assert abs(float(leaf.grad[3, 4, 0]) - 1.0 / KF.SERVO_UNIT_EPS) < 1e-2        # d = 0: du/dd = 1 / eps, d|d| = 0
    z = servo_features_v13(torch.full((4,), -1), torch.zeros(4, 0), torch.zeros(4, 0, 2), e, None, closed)
    assert z.shape == (4, 6) and float(z[:, :5].abs().max()) == 0.0 and z[:, 5].tolist() == [0.0, 1.0, 1.0, 0.0]


def test_v13_switches_at_their_defaults_are_the_v12_encoder_and_policy():
    """kf_select argmax / matcher on / servo_version v12 / servo_grip_thr 0.06 / servo_apply output (+ train servo_weight
    1.0) pinned = the default encoder / policy: the same state dict (names, values), the same output, no servo13 module,
    the same training loss bit for bit and the same train-log keys (none of the v13 ones)."""
    pins = dict(kf_select='argmax', matcher='on', servo_version='v12', servo_grip_thr=0.06, servo_apply='output')
    ref, pin = _eval(build(KSP11ObsEncoder, {})), _eval(build(KSP11ObsEncoder, pins))
    s = ref.ksp11_slow
    assert (s.kf_select, s.matcher_on, s.servo_version, s.servo13, s.servo13_on) == ('argmax', True, 'v12', None, False)
    assert not ref.servo13_on and not ref.need_e and ref._grip_raw is None
    sr, sp = ref.state_dict(), pin.state_dict()
    assert list(sr) == list(sp) and all(torch.equal(sr[k], sp[k]) for k in sr)
    assert not [k for k in sr if '.servo13.' in k]
    prompt, obs = inputs()
    with torch.no_grad():
        ref.prompt(prompt)
        a, _ = ref(dict(obs))
        pin.prompt(prompt)
        b, _ = pin(dict(obs))
    assert torch.equal(a, b) and 'ksp11_servo_active' not in ref.trace and 'ksp11_attn_kind' in ref.trace
    losses, keys = {}, {}
    for name, cfg, train in (('ref', {}, {}), ('pin', pins, dict(servo_weight=1.0))):
        pol = _policy(build(KSP11ObsEncoder, cfg, p_drop=0.1), dict(total_train_steps=100, **train))
        pol.train()
        pol.ksp_step.fill_(50)
        recs = []
        pol._log = recs.append
        torch.manual_seed(3)
        losses[name] = pol.compute_loss(_batch(src_in_block=False))
        keys[name] = {k for k in [r for r in recs if 'l_diff' in r][-1] if not str(k).startswith('ksp11_t_')}
    assert torch.equal(losses['ref'], losses['pin']) and keys['ref'] == keys['pin']
    assert not set(TR.V13_LOG_KEYS) & keys['ref']


def test_v13_state_dict_is_the_old_set_plus_servo13_optimiser_ema_and_deep_copy(tmp_path):
    """servo_version v13 adds exactly obs_encoder.ksp11_slow.servo13.{fc1, fc2}.{weight, bias} (no servo.W.*: v12
    checkpoints keep their own keys) to the policy state dict, every other key / value as servo off at the same seed;
    ServoHead13 draws nothing from the global RNG stream (fc1 from a private generator: U(+-1 / sqrt 6), fc2 zero); an
    off state dict loads with exactly these four missing (the warm-start rule accepts them); BPP's optimiser (fc1 / fc2
    weights decayed, biases not) / its validation / the EMA's parameter list reach them; a deep copy has its own hook."""
    import copy
    from behavior_prompting.train_network.utils.training_utils import validate_optimizer_parameters
    from ksp11.warmstart import check_ksp11_keys
    torch.manual_seed(5)
    state = torch.get_rng_state()
    h1 = ServoHead13(6, 10)
    assert torch.equal(torch.get_rng_state(), state)                                   # no global draw
    torch.manual_seed(5)
    assert torch.equal(ServoHead13(6, 10).fc1.weight, h1.fc1.weight)                   # deterministic in the seed
    (p_off, off), (p_on, on) = _pair13(tmp_path, norm=False)          # no normalizer: BPP's optimizer check (see _pair13)
    assert on.servo13_on and on.need_e and not off.servo13_on and not off.need_e
    s = on.ksp11_slow
    assert s.servo is None and isinstance(s.servo13, ServoHead13) and off.ksp11_slow.servo13 is None
    assert p_on.servo_hook_installed and not p_off.servo_hook_installed
    so, sn = p_off.state_dict(), p_on.state_dict()
    assert set(sn) == set(so) | SERVO13_KEYS and not set(so) & SERVO13_KEYS and not set(sn) & SERVO_KEYS
    assert [k for k in sn if k in so] == list(so) and all(_sd_eq(so[k], sn[k]) for k in so)
    h = s.servo13
    assert tuple(h.fc1.weight.shape) == (32, 6) and tuple(h.fc2.weight.shape) == (10, 32)
    assert float(h.fc2.weight.abs().max()) == 0.0 and float(h.fc2.bias.abs().max()) == 0.0
    assert 0.0 < float(h.fc1.weight.abs().max()) <= 1.0 / np.sqrt(6.0) + 1e-6 and float(h.fc1.weight.std()) > 0.1
    keys = p_on.load_state_dict(so, strict=False)
    assert set(keys.missing_keys) == SERVO13_KEYS and not keys.unexpected_keys
    check_ksp11_keys(keys.missing_keys, [], [], 'fixed')
    opt = p_on.get_optimizer(lr=1e-4, weight_decay=1e-6, betas=[0.95, 0.999])
    ids = {id(p) for gr in opt.param_groups for p in gr['params']}
    mine = {id(p) for p in h.parameters()}
    assert mine <= ids and mine <= {id(p) for p in p_on.parameters()}
    no_decay = {id(p) for gr in opt.param_groups if gr['weight_decay'] == 0.0 for p in gr['params']}
    assert id(h.fc1.weight) not in no_decay and id(h.fc2.weight) not in no_decay
    assert id(h.fc1.bias) in no_decay and id(h.fc2.bias) in no_decay
    validate_optimizer_parameters(opt, p_on)
    cp = copy.deepcopy(p_on)
    hooks = [x for x in cp.model._forward_hooks.values() if getattr(x, '__func__', None) is KSP11Policy._servo_hook]
    assert len(hooks) == 1 and hooks[0].__self__ is cp and cp.obs_encoder.ksp11_slow.servo13 is not None


def test_v13_servo_lr_scale_gives_the_head_its_own_groups(tmp_path):
    """train servo_lr_scale (Fable 2026-10-30, Phase 1k smoke): 20 -> BPP's optimizer with the four servo13 tensors moved into
    their own groups at lr x 20 (fc weights decayed, biases not; nothing else in those groups), every other parameter in
    a group with its old lr and decay (the ksp9 beta group keeps its own beta_lr_scale; the same (lr, decay, count)
    multiset as the untouched optimizer), BPP's validation passes, a LambdaLR warm-up scales the servo groups with the
    rest; 1 (the default) and the servo off -> BPP's optimizer untouched (no servo-only group). Executor 2026-10-30:
    param-group dicts are compared by identity (== on them compares tensors)."""
    from behavior_prompting.train_network.utils.training_utils import validate_optimizer_parameters
    base, wd = 1e-4, 1e-6
    (p_off, _), (p_on, on) = _pair13(tmp_path, dict(total_train_steps=100, servo_lr_scale=20.0), norm=False)
    head = on.ksp11_slow.servo13
    mine = {id(p) for p in head.parameters()}
    opt = p_on.get_optimizer(lr=base, weight_decay=wd, betas=[0.95, 0.999])
    validate_optimizer_parameters(opt, p_on)
    servo_groups = [g for g in opt.param_groups if any(id(p) in mine for p in g['params'])]
    assert len(servo_groups) == 2 and all(g['lr'] == pytest.approx(base * 20.0) for g in servo_groups)
    assert all(id(p) in mine for g in servo_groups for p in g['params'])              # servo tensors only
    assert {id(p) for g in servo_groups for p in g['params']} == mine
    by_wd = {float(g['weight_decay']): {id(p) for p in g['params']} for g in servo_groups}
    assert by_wd[wd] == {id(head.fc1.weight), id(head.fc2.weight)} and by_wd[0.0] == {id(head.fc1.bias), id(head.fc2.bias)}
    others = [g for g in opt.param_groups if not any(g is h for h in servo_groups)]    # identity: == compares tensors
    assert len(others) + 2 == len(opt.param_groups) and all(g['params'] for g in opt.param_groups)
    assert not any(id(p) in mine for g in others for p in g['params'])
    assert p_on.ksp11_servo_lr == pytest.approx(base * 20.0)
    # the other parameters keep their groups: the same (lr, weight_decay, size) multiset as the untouched optimizer (the
    # ksp9 beta group sits at base x beta_lr_scale in both - not the base lr, not touched by servo_lr_scale)
    ref = p_off.get_optimizer(lr=base, weight_decay=wd, betas=[0.95, 0.999])

    def sig(o, skip):            # (lr, weight_decay, #non-servo params) of every group holding a non-servo parameter
        rows = [(g['lr'], float(g['weight_decay']), len([p for p in g['params'] if id(p) not in skip])) for g in o.param_groups]
        return sorted(r for r in rows if r[2])
    assert sig(opt, mine) == sig(ref, set())
    ratios_ref = {round(g['lr'] / base) for g in ref.param_groups}                 # {1} or {1, beta_lr_scale}
    assert 20 not in ratios_ref
    # the scheduler scales every group: after the warm-up's first step each lr is (1 / warmup) x its initial lr
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: min(1.0, (step + 1) / 10.0))
    sched.step()
    for g in opt.param_groups:
        assert g['lr'] == pytest.approx(0.2 * g['initial_lr'])
    assert {round(g['initial_lr'] / base) for g in opt.param_groups} == ratios_ref | {20}
    # scale 1 (the default) / servo off: BPP's optimizer as is - no servo-only group, no attribute
    (_, _), (q_on, qon) = _pair13(tmp_path, dict(total_train_steps=100), norm=False)
    o1 = q_on.get_optimizer(lr=base, weight_decay=wd, betas=[0.95, 0.999])
    qmine = {id(p) for p in qon.ksp11_slow.servo13.parameters()}
    assert all(not all(id(p) in qmine for p in g['params']) for g in o1.param_groups) and not hasattr(q_on, 'ksp11_servo_lr')
    assert len(o1.param_groups) == len(ref.param_groups) and sig(o1, qmine) == sig(ref, set())
    validate_optimizer_parameters(o1, q_on)
    assert len(p_off.get_optimizer(lr=base, weight_decay=wd, betas=[0.95, 0.999]).param_groups) == len(ref.param_groups)


@pytest.mark.parametrize('w', [0.0, 1.0])
def test_v13_step0_loss_equals_off_l_servo_is_its_zero_baseline_and_the_head_moves(tmp_path, w):
    """fc2 = 0: servo_weight 0 -> the step-0 training loss of servo on equals off bit for bit; servo_weight 1 -> loss =
    L_diff + L_servo with L_diff = off's bit for bit and l_servo = l_servo_zero > 0 (s = 0); logged servo_weight,
    servo13_W_norm 0, servo_shift_rms 0, servo_gain 0, servo_eps_rms 0, servo_closed_frac / servo_phi_valid_frac /
    servo_closed_cmd_agree in [0, 1]; every trainable parameter is reached, fc1 with an exact 0 below the zero fc2, fc2
    with a real gradient; one optimiser step -> fc2 != 0 and the next step logs servo13_W_norm / servo_shift_rms /
    servo_gain / servo_eps_rms > 0; nothing stays stashed."""
    pairs = _pair13(tmp_path, dict(total_train_steps=100, servo_weight=w))
    res = []
    for pol, enc in pairs:
        pol.train()
        pol.ksp_step.fill_(50)
        recs = []
        pol._log = recs.append
        torch.manual_seed(3)
        batch = _batch()                         # its action rows come from the global stream: seeded, kept
        res.append((recs, pol.compute_loss(batch), batch))
    (r_off, l_off, b_off), (r_on, l_on, b_on) = res
    assert torch.equal(b_off['action'], b_on['action'])
    rec_off, rec = [r for r in r_off if 'l_diff' in r][-1], [r for r in r_on if 'l_diff' in r][-1]
    assert rec['l_diff'] == rec_off['l_diff'] and 'l_servo' not in rec_off
    assert abs(rec['l_servo'] - rec['l_servo_zero']) < 1e-6 and rec['l_servo_zero'] > 0 and rec['servo_weight'] == w
    t = b_on['action'].double().mean(1).numpy()                                    # identity normaliser
    assert abs(rec['l_servo_zero'] - KF.servo_loss_np(np.zeros_like(t), t)[1]) < 1e-5
    assert abs(rec['l_servo_const'] - KF.servo_loss_np(np.zeros_like(t), t)[2]) < 1e-5
    assert rec['l_servo_const'] <= rec['l_servo_zero']
    if w == 0.0:
        assert torch.equal(l_on, l_off) and abs(rec['loss'] - rec['l_diff']) < 1e-9
    else:
        assert abs(float(l_on) - (rec['l_diff'] + rec['l_servo'])) < 1e-5 and abs(rec['loss'] - float(l_on)) < 1e-5
    assert rec['servo13_W_norm'] == 0.0 and rec['servo_shift_rms'] == 0.0 and rec['servo_gain'] == 0.0
    assert rec['servo_eps_rms'] == 0.0 and 0.0 <= rec['servo_closed_frac'] <= 1.0
    assert 0.0 < rec['servo_phi_valid_frac'] <= 1.0 and 0.0 <= rec['servo_closed_cmd_agree'] <= 1.0
    pol, enc = pairs[1]
    h = enc.ksp11_slow.servo13
    opt = pol.get_optimizer(lr=1e-2, weight_decay=0.0, betas=[0.9, 0.999])
    opt.zero_grad()
    l_on.backward()
    names = [n for n, p in pol.named_parameters() if p.requires_grad and p.grad is None]
    assert not names, names[:10]
    assert float(h.fc1.weight.grad.abs().max()) == 0.0 and float(h.fc1.bias.grad.abs().max()) == 0.0
    assert float(h.fc2.weight.grad.abs().max()) > 0 and float(h.fc2.bias.grad.abs().max()) > 0
    opt.step()
    assert float(h.fc2.weight.abs().max()) > 0
    r_on.clear()
    pol.ksp_step.fill_(50)
    pol._ksp_step_host = None
    torch.manual_seed(3)
    assert torch.isfinite(pol.compute_loss(_batch()))
    rec = [r for r in r_on if 'l_diff' in r][-1]
    assert rec['servo13_W_norm'] > 0 and rec['servo_shift_rms'] > 0 and rec['servo_gain'] > 0
    assert rec['servo_eps_rms'] > 0 and rec['l_servo'] != rec['l_servo_zero']
    assert enc._servo_shift is None and enc._servo_phi is None and enc._servo_out is None
    assert enc._servo_target is None and enc._grip_raw is None and enc._grip_cmd is None and enc._servo_eps is None


def test_v13_l_servo_reaches_the_servo_head_directly_with_the_diffusion_loss_detached(tmp_path):
    """With the diffusion loss detached, the gradient on fc2 is exactly that of L_servo = mean_b |W h_b + b - t_b|^2 at
    W = 0, b = 0 (h = GELU(fc1 phi), t = the mean over the horizon of the normalised actions, identity normaliser):
    dW = -(2 / B) t^T h, db = -(2 / B) sum_b t_b; fc1 gets exactly 0 (below the zero fc2)."""
    pol, enc = _pair13(tmp_path)[1]
    pol.train()
    pol.ksp_step.fill_(50)
    pol._log = lambda r: None
    orig = pol.diffusion_loss
    pol.diffusion_loss = lambda cond, native: orig(cond, native).detach()
    h = enc.ksp11_slow.servo13
    seen = {}
    handle = h.register_forward_hook(lambda mod, args, out: seen.update(phi=args[0].detach().clone()))
    batch = _batch()
    torch.manual_seed(3)
    loss = pol.compute_loss(batch)
    handle.remove()
    loss.backward()
    phi = seen['phi']
    hid = F.gelu(F.linear(phi, h.fc1.weight, h.fc1.bias)).detach()
    t = batch['action'].float().mean(1)
    n = int(phi.shape[0])
    assert phi.shape == (B, 6) and n == B
    assert torch.allclose(h.fc2.weight.grad, -(2.0 / n) * t.t() @ hid, atol=1e-5)
    assert torch.allclose(h.fc2.bias.grad, -(2.0 / n) * t.sum(0), atol=1e-5)
    assert float(h.fc1.weight.grad.abs().max()) == 0.0 and float(h.fc1.bias.grad.abs().max()) == 0.0


def test_v13_hook_shifts_the_implied_x0_by_exactly_the_shift_and_logs_its_eps_size(tmp_path):
    """servo_version v13 keeps the M6 hook: epsilon -> the scheduler's x0 moves by exactly s (scalar and per-row t); on
    a training log step the hook also leaves servo_eps_rms = the rms of the correction it applied (coef(t) s)."""
    pol, enc = _pair13(tmp_path)[1]
    sched = pol.noise_scheduler
    g = torch.Generator().manual_seed(17)
    x = torch.randn(B, 16, 10, generator=g)
    cond = torch.randn(B, int(np.prod(enc.output_shape())), generator=g)
    s = 0.1 * torch.randn(B, 10, generator=g)
    tt = torch.tensor([0, 3, 7])
    with torch.no_grad():
        enc._servo_shift = s
        pol.eval()
        for t in (0, 3, 7):
            raw = pol.model.forward(x, t, local_cond=None, global_cond=cond)       # hooks bypassed
            sh = pol.model(x, t, local_cond=None, global_cond=cond)
            x0r = sched.step(raw, t, x).pred_original_sample
            x0s = sched.step(sh, t, x).pred_original_sample
            assert torch.allclose(x0s - x0r, s[:, None, :].expand_as(x0r), atol=1e-4), t
        assert enc._servo_eps is None                                                 # eval: no diagnostic
        pol.train()
        enc._ksp11_log_step = True
        raw = pol.model.forward(x, tt, local_cond=None, global_cond=cond)
        sh = pol.model(x, tt, local_cond=None, global_cond=cond)
        coef = torch.as_tensor(KF.servo_coef_np(sched.alphas_cumprod.numpy(), tt.numpy()), dtype=torch.float32)
        assert torch.allclose(raw - sh, coef[:, None, None] * s[:, None, :], atol=1e-5)
        assert enc._servo_eps > 0 and abs(enc._servo_eps - float((sh - raw).pow(2).mean().sqrt())) < 1e-5
    enc._servo_shift = enc._servo_eps = None


def test_v13_matcher_off_runs_no_matcher_block_and_keeps_every_parameter_in_the_graph():
    """matcher off (z_source off): no matcher block runs (prompt-side encode_keys nor the current side: spies), the
    encoder output equals matcher on's under z_source off (Z = 0 there, R reads the frozen correspondence only), the state
    dict is matcher on's (names and values); a training step (kf_select next) reaches every trainable parameter (the DDP
    check of these tests) with exactly zero gradients on the matcher, the tokenizer, the candidate gate and the
    Perceiver (their 0 x attachment)."""
    on = _eval(build(KSP11ObsEncoder, dict(z_source='off')))
    off = _eval(build(KSP11ObsEncoder, dict(z_source='off', matcher='off')))
    assert on.ksp11_slow.matcher_on and not off.ksp11_slow.matcher_on
    so, sf = on.state_dict(), off.state_dict()
    assert list(so) == list(sf) and all(torch.equal(so[k], sf[k]) for k in so)
    calls = []
    m = off.ksp11_slow.matcher
    orig = m.encode_keys
    m.encode_keys = lambda K: (calls.append('keys'), orig(K))[1]
    m.register_forward_pre_hook(lambda mod, args: calls.append('forward'))
    prompt, obs = inputs()
    with torch.no_grad():
        on.prompt(prompt)
        a, _ = on(dict(obs))
        off.prompt(prompt)
        b, _ = off(dict(obs))
    assert not calls and torch.equal(a, b)
    assert off._cache['kf']['views'][0]['keys'] is None and 'ksp11_attn_kind' not in off.trace
    lay = off.cond_layout()
    assert int(torch.count_nonzero(b[:, lay['l2']:lay['l2'] + lay['slow']])) == 0
    enc = build(KSP11ObsEncoder, dict(z_source='off', matcher='off', kf_select='next'), p_drop=0.1)
    pol = _policy(enc, dict(total_train_steps=100))
    pol.train()
    pol.ksp_step.fill_(50)
    pol._log = lambda r: None
    torch.manual_seed(3)
    loss = pol.compute_loss(_batch(src_in_block=False))
    assert torch.isfinite(loss)
    loss.backward()
    names = [n for n, p in pol.named_parameters() if p.requires_grad and p.grad is None]
    assert not names, names[:10]                                         # DDP: every trainable parameter is reached
    s = enc.ksp11_slow
    for mod in (s.matcher, s.tokenizer, s.gate, s.perceiver):
        assert all(float(p.grad.abs().max()) == 0.0 for p in mod.parameters() if p.requires_grad), type(mod).__name__


def test_v13_knockout_servo_and_the_trace(tmp_path):
    """predict_action under servo_version v13: trace ksp11_servo_phi (B, 6), ksp11_servo_shift (B, 10) = the head of phi,
    ksp11_servo_active (prompt candidate indices of the phase's kinds), ksp11_servo_closed (RAW width < 0.06 per row); the
    'servo' knockout zeroes the shift (phi unchanged) and changes the actions; every stash is cleared after the call;
    summarize_trace11 carries the new keys."""
    enc = build(KSP11ObsEncoder, _v13cfg(tmp_path))
    pol = _policy(enc)
    h = enc.ksp11_slow.servo13
    with torch.no_grad():
        h.fc2.weight.copy_(0.1 * torch.randn(h.fc2.weight.shape, generator=torch.Generator().manual_seed(8)))
        h.fc2.bias.fill_(0.05)
    pol.eval()
    enc.current_world_img = worlds(B, 1).float() / 255.0
    prompt, obs = inputs()
    q = torch.tensor([[0.04, -0.04], [0.015, -0.015], [0.031, -0.031]])            # widths 0.08 / 0.03 / 0.062
    obs['gripper_states'] = q[:, None].repeat(1, 2, 1)
    acts, trs = {}, {}
    for ko in ('none', 'servo'):
        enc.ksp11_knockout = ko
        with torch.inference_mode():
            pol.prompt(prompt)
            torch.manual_seed(0)
            acts[ko] = pol.predict_action(dict(obs))['action']
        trs[ko] = dict(enc.trace)
    enc.ksp11_knockout = 'none'
    tr = trs['none']
    sh, phi = tr['ksp11_servo_shift'], tr['ksp11_servo_phi']
    assert sh.shape == (B, 10) and phi.shape == (B, 6) and np.abs(sh).max() > 0
    assert tr['ksp11_servo_closed'].tolist() == [False, True, False] and phi[:, 5].tolist() == [0.0, 1.0, 0.0]
    assert phi[:, 4].all()                                                          # a key state and a valid e
    with torch.no_grad():
        want = h(torch.as_tensor(phi)).numpy()
    assert np.allclose(sh, want, atol=1e-5)
    kinds, act = np.asarray(tr['ksp11_kind']), np.asarray(tr['ksp11_servo_active'])
    assert act.shape == (B,) and (act >= 0).all()                                   # the prompt has a grasp and a release
    for b in range(B):
        allowed = KF.SERVO_CLOSED_KINDS if tr['ksp11_servo_closed'][b] else KF.SERVO_OPEN_KINDS
        assert KF.KINDS[int(kinds[act[b]])] in allowed, (b, act[b])
    assert np.all(trs['servo']['ksp11_servo_shift'] == 0) and np.allclose(trs['servo']['ksp11_servo_phi'], phi)
    assert not torch.allclose(acts['none'], acts['servo'])
    assert enc._servo_shift is None and enc._servo_phi is None and enc._grip_raw is None and enc._ee_raw is None
    arr = TR.summarize_trace11([0], [tr], 0)
    assert arr['servo_phi'].shape == (1, 6) and arr['servo_closed'].tolist() == [False]
    assert TR.trace_summary11(arr)['servo_active_frac'] == 1.0


def _scaled_grip_normalizer():
    """Identity normalisers except gripper_states: x -> 10 x + 1 (current obs and prompt), so the RAW finger qpos is
    distinguishable from what the encoder's receding dict carries."""
    nm = Normalizer()
    stats = dict(min=torch.tensor([-1.0]), max=torch.tensor([1.0]), mean=torch.tensor([0.0]), std=torch.tensor([1.0]))
    for key in ['agentview_rgb', 'eye_in_hand_rgb', 'ee_pos', 'ee_ori', 'gripper_states', 'action']:
        f = (SingleFieldLinearNormalizer.create_manual(torch.tensor([10.0]), torch.tensor([1.0]), dict(stats))
             if key == 'gripper_states' else SingleFieldLinearNormalizer.create_identity())
        nm[key] = f
        nm.prompt_normalizer[key] = f
    return nm


def test_v13_the_policy_hands_over_the_raw_gripper_width(tmp_path):
    """The servo's phase reads the RAW width (gripper_states q0 - q1 of the last obs step) that KSP11Policy hands over -
    predict_action and compute_loss; the normaliser maps x -> 10 x + 1 in the encoder's receding dict - closed = width <
    servo_grip_thr (0.05 here, 0.06 by default); a direct encoder call without it is an error; every stash is cleared."""
    enc = build(KSP11ObsEncoder, _v13cfg(tmp_path, servo_grip_thr=0.05))
    pol = _policy(enc, dict(total_train_steps=100), norm=False)
    pol.set_normalizer(_scaled_grip_normalizer())
    pol.eval()
    enc.current_world_img = worlds(B, 1).float() / 255.0
    prompt, obs = inputs()
    q = torch.tensor([[0.04, -0.04], [0.02, -0.02], [0.026, -0.026]])               # widths 0.08 / 0.04 / 0.052
    obs['gripper_states'] = q[:, None].repeat(1, 2, 1)
    with torch.inference_mode():
        pol.prompt(prompt)
        pol.predict_action(dict(obs))
    assert enc.trace['ksp11_servo_closed'].tolist() == [False, True, False] and enc._grip_raw is None
    pol.train()                                     # training: the batch rows' raw width (+ the target, the command)
    pol.ksp_step.fill_(50)
    recs, seen = [], []
    pol._log = recs.append
    orig = enc._grip_closed
    enc._grip_closed = lambda Bn, device: (seen.append(np.array(enc._grip_raw)), orig(Bn, device))[1]
    batch = _batch()
    batch['obs']['gripper_states'] = obs['gripper_states'].clone()
    torch.manual_seed(3)
    assert torch.isfinite(pol.compute_loss(batch))
    assert np.allclose(seen[-1], [0.08, 0.04, 0.052])
    rec = [r for r in recs if 'l_diff' in r][-1]
    assert abs(rec['servo_closed_frac'] - 1.0 / 3.0) < 1e-6 and 'servo_closed_cmd_agree' in rec
    assert enc._grip_raw is None and enc._servo_target is None and enc._grip_cmd is None
    del enc._grip_closed
    ev = _eval(build(KSP11ObsEncoder, _v13cfg(tmp_path)))                             # servo_grip_thr 0.06
    ev.set_ee_pos(obs['ee_pos'])
    with torch.no_grad():
        ev.prompt(prompt)
        with pytest.raises(ValueError, match='set_gripper_states'):
            ev(dict(obs))
        ev.set_gripper_states(obs['gripper_states'])
        out, _ = ev(dict(obs))
    assert torch.isfinite(out).all() and ev.trace['ksp11_servo_closed'].tolist() == [False, True, True]


@pytest.mark.parametrize('explicit', ['on', 'off'])
def test_v13_screen_switches_training_step(tmp_path, explicit):
    """ksp11_chain_aux_v13 (explicit_readout on) / _R0 (off: the servo alone) switches, servo_apply input as both yamls
    (Fable 2026-10-30), on the small encoder with the label rows: the pre-hook installed (no output hook), loss = L_diff +
    corr_weight L_corr + servo_weight L_servo, every trainable parameter reached (DDP), the v13 train-log keys with
    servo_eps_rms None, e from the ksp11_ee_* rows although readout_offset is off; R0: the correspondence is built and
    trained (the servo reads it) and the R slots of the cond are exactly 0, explicit on: R is non-zero."""
    path, P = camera_npz(tmp_path)
    enc = build(KSP11ObsEncoder, dict(V13, corr_camera=str(path), corr='learned_aux', explicit_readout=explicit,
                                      servo_apply='input'), p_drop=0.1)
    s = enc.ksp11_slow
    assert s.corr is not None and s.corr.adapter is not None and enc.corr_on and enc.corr_aux and not enc.readout_offset
    assert float(s.a_2) == (1.0 if explicit == 'on' else 0.0)
    pol = _policy(enc, dict(total_train_steps=100))
    assert pol.servo_pre_hook_installed and not pol.servo_hook_installed
    pol.train()
    pol.ksp_step.fill_(50)
    recs = []
    pol._log = recs.append
    batch = _batch(labels=True)
    raw = batch['obs']['ee_pos'][:, -1].double().numpy()
    batch['ksp11_ee_px'] = torch.as_tensor(SP.project_ee(raw, P), dtype=torch.float32)
    batch['ksp11_ee_vis'] = torch.ones(B, dtype=torch.bool)
    torch.manual_seed(3)
    loss = pol.compute_loss(batch)
    assert torch.isfinite(loss)
    rec = [r for r in recs if 'l_diff' in r][-1]
    assert {'l_servo', 'l_servo_zero', 'l_servo_const', 'servo_weight', 'servo13_W_norm', 'servo_shift_rms',
            'servo_closed_frac', 'l_corr', 'servo_eps_rms'} <= set(rec) and rec['servo_eps_rms'] is None
    assert rec['ksp11_e_from_labels'] == 1.0 and 'l_gate' not in rec
    want = rec['l_diff'] + rec['corr_weight'] * rec['l_corr'] + rec['servo_weight'] * rec['l_servo']
    assert abs(float(loss) - want) < 1e-4 and abs(rec['loss'] - want) < 1e-4
    loss.backward()
    names = [n for n, p in pol.named_parameters() if p.requires_grad and p.grad is None]
    assert not names, names[:10]
    assert float(s.corr.adapter.ffn.fc2.weight.grad.abs().max()) > 0                # the aux loss trains the adapter
    ev = _eval(enc)
    prompt, obs = inputs()
    ev.set_ee_pos(obs['ee_pos'])
    ev.set_gripper_states(obs['gripper_states'])
    with torch.no_grad():
        ev.prompt(prompt)
        out, _ = ev(dict(obs))
    lay = ev.cond_layout()
    R = out[:, lay['l2'] + lay['slow']:]
    assert (int(torch.count_nonzero(R)) == 0) == (explicit == 'off')
    assert int(torch.count_nonzero(out[:, lay['l2']:lay['l2'] + lay['slow']])) == 0       # z_source off
    assert 'ksp11_kappa' in ev.trace and ev.trace['ksp11_servo_phi'].shape == (B, 6)


def test_v13_kf_select_next_slots_follow_the_progress_pointer_not_g():
    """SlowPathway, kf_select next: each view's chosen = keyframes.select_next_np on the corr view's candidates (p_c =
    kf['p'] at cv['cand'], p_t per row; the agentview's grasp / release by hand), chosen_next = chosen, another g leaves
    R unchanged; under kf_select argmax the v13 servo still gets the agentview's next pointer (chosen_next) while the
    slots keep the argmax rule (the wrist view gets none)."""
    p_t = torch.tensor([0.0, 0.9, 2.5])
    g = torch.Generator().manual_seed(4)
    cur = dict(A=torch.randn(B, 196, 32, generator=g), W=torch.randn(B, 196, 32, generator=g))
    cur_corr = dict(A=torch.randn(B, 784, 32, generator=g), W=torch.randn(B, 784, 32, generator=g))
    kinds = np.asarray([KF.type_index(k) for k in KINDS10])
    p_c = np.linspace(0.0, 2.0, len(KINDS10))                                    # make_kf's candidate coordinates
    slow, _ = _slow(dict(kf_select='next', z_source='off'))
    kf = make_corr(slow, make_kf(slow, 14))
    kf['p'] = p_c
    with torch.no_grad():
        res = slow(kf, cur, p_t, cur_corr=cur_corr)
        res2 = slow(dict(kf, g=torch.rand(len(KINDS10), generator=g)), cur, p_t, cur_corr=cur_corr)
    for view in res['views']:
        cand = np.asarray(view['cand'])
        want = KF.select_next_np(kinds[cand], p_c[cand], p_t.numpy(), view['kappa'].numpy())
        assert np.array_equal(view['chosen'].numpy(), want) and torch.equal(view['chosen_next'], view['chosen'])
    va = res['views'][0]
    assert va['chosen'][:, 0].tolist() == [0, 4, 4] and va['chosen'][:, 1].tolist() == [2, 2, 5]
    assert torch.equal(res['R'], res2['R']) and int(torch.count_nonzero(res['Z'])) == 0
    c = C11.resolve(dict(SMALL, z_source='off', servo_residual='on', servo_version='v13', corr_camera='/x.npz'))
    torch.manual_seed(0)
    s13 = SlowPathway(c, 32, 48, perceiver_heads=4, dropout=0.0, action_dim=10).eval()
    assert s13.kf_select == 'argmax' and isinstance(s13.servo13, ServoHead13) and s13.servo is None
    kf13 = make_corr(s13, make_kf(s13, 14))
    kf13['p'] = p_c
    with torch.no_grad():
        r13 = s13(kf13, cur, p_t, cur_corr=cur_corr)
    va = r13['views'][0]
    cand = np.asarray(va['cand'])
    assert np.array_equal(va['chosen_next'].numpy(), KF.select_next_np(kinds[cand], p_c[cand], p_t.numpy(),
                                                                       va['kappa'].numpy()))
    g13 = kf13['g'].detach().numpy()[cand]
    assert np.array_equal(va['chosen'].numpy(), KF.select_explicit_np(kinds[cand], va['kappa'].numpy(), g13,
                                                                      np.zeros((B, len(cand), 1)))[2])
    assert r13['views'][1]['chosen_next'] is None


# ------------------------------------------------------------------- servo_apply input (Fable 2026-10-30, after M7 risk 1)
from ksp11.matcher import servo_input_shift  # noqa: E402


def test_v13_servo_apply_input_pre_hook_feeds_the_residual_and_leaves_the_output(tmp_path):
    """servo_apply input: KSP11Policy installs the U-Net forward PRE-hook (with kwargs) and no output hook; the U-Net
    receives x_t - sqrt(abar_t) s (scalar / 0-dim / per-row t, positional or the sample= / timestep= keywords, rows
    repeated by train_diffusion_n_samples) and returns exactly its output on that input; with x_t = add_noise(a, eps, t)
    the input is add_noise(a - s, eps, t) (identity (i): BPP's loss on the residual, same noise); s = 0 feeds the input
    unchanged (P7); a call without a shift is an error; the state dict is servo_apply output's (names and values); a
    deep copy carries its own pre-hook (bound to the copy, reading the copy's shift); 'sample' prediction is refused."""
    import copy
    enc = build(KSP11ObsEncoder, _v13cfg(tmp_path, servo_apply='input'))
    pol = _policy(enc, dict(total_train_steps=100))
    assert enc.servo_apply == 'input' and pol.servo_pre_hook_installed and not pol.servo_hook_installed
    sched, ac = pol.noise_scheduler, pol.noise_scheduler.alphas_cumprod
    seen = []
    spy = pol.model.register_forward_pre_hook(                       # registered after the servo pre-hook: sees its args
        lambda mod, args, kwargs: seen.append((args[0] if args else kwargs['sample']).detach().clone()), with_kwargs=True)
    g = torch.Generator().manual_seed(17)
    x = torch.randn(B, 16, 10, generator=g)
    cond = torch.randn(B, int(np.prod(enc.output_shape())), generator=g)
    s = 0.1 * torch.randn(B, 10, generator=g)
    pol.eval()
    with torch.no_grad():
        with pytest.raises(RuntimeError, match='servo shift'):
            pol.model(x, 1, local_cond=None, global_cond=cond)
        enc._servo_shift = s
        for t in (0, 3, 7, torch.tensor(5)):
            seen.clear()
            out = pol.model(x, t, local_cond=None, global_cond=cond)
            assert len(seen) == 1 and torch.allclose(seen[0], x - ac[int(t)].sqrt() * s[:, None, :], atol=1e-6), t
            assert torch.equal(out, pol.model.forward(seen[0], t, local_cond=None, global_cond=cond)), t
        tt = torch.tensor([0, 3, 7])
        seen.clear()
        out = pol.model(sample=x, timestep=tt, global_cond=cond)                  # ConditionalUnet1D's keywords
        assert torch.allclose(seen[0], x - ac[tt].sqrt()[:, None, None] * s[:, None, :], atol=1e-6)
        assert torch.equal(out, pol.model.forward(seen[0], tt, global_cond=cond))
        a, eps = torch.randn(B, 16, 10, generator=g), torch.randn(B, 16, 10, generator=g)
        seen.clear()
        pol.model(sched.add_noise(a, eps, tt), tt, local_cond=None, global_cond=cond)
        assert torch.allclose(seen[0], sched.add_noise(a - s[:, None, :], eps, tt), atol=1e-5)    # identity (i)
        x2, c2, t2 = (torch.repeat_interleave(v, 2, 0) for v in (x, cond, tt))
        seen.clear()
        pol.model(x2, t2, local_cond=None, global_cond=c2)
        s2 = torch.repeat_interleave(s, 2, 0)
        assert torch.allclose(seen[0], x2 - ac[t2].sqrt()[:, None, None] * s2[:, None, :], atol=1e-6)
        enc._servo_shift = torch.zeros(B, 10)
        seen.clear()
        pol.model(x, 3, local_cond=None, global_cond=cond)
        assert torch.equal(seen[0], x)                                              # s = 0: the input itself (P7)
    spy.remove()
    enc._servo_shift = None
    ref = _policy(build(KSP11ObsEncoder, _v13cfg(tmp_path)), dict(total_train_steps=100))       # servo_apply output
    assert ref.servo_hook_installed and not ref.servo_pre_hook_installed
    sr, si = ref.state_dict(), pol.state_dict()
    assert list(sr) == list(si) and all(_sd_eq(sr[k], si[k]) for k in sr)
    cp = copy.deepcopy(pol)
    hooks = [h for h in cp.model._forward_pre_hooks.values() if getattr(h, '__func__', None) is KSP11Policy._servo_pre_hook]
    assert len(hooks) == 1 and hooks[0].__self__ is cp and cp.servo_pre_hook_installed and not cp.servo_hook_installed
    cp.eval()
    with torch.no_grad():
        cp.obs_encoder._servo_shift = s
        got = cp.model(x, 3, local_cond=None, global_cond=cond)
        want = cp.model.forward(servo_input_shift(x, 3, s, cp.noise_scheduler.alphas_cumprod), 3, local_cond=None,
                                global_cond=cond)
        assert torch.equal(got, want)
        with pytest.raises(RuntimeError, match='servo shift'):                   # the original reads its own encoder
            pol.model(x, 3, local_cond=None, global_cond=cond)
    cp.obs_encoder._servo_shift = None
    with pytest.raises(ValueError, match='servo_apply input'):
        KSP11Policy(shape_meta(), DDPMScheduler(num_train_timesteps=8, prediction_type='sample'),
                    build(KSP11ObsEncoder, _v13cfg(tmp_path, servo_apply='input')),
                    ksp11_train=dict(total_train_steps=10, log_path=os.devnull), num_inference_steps=2,
                    diffusion_step_embed_dim=16, down_dims=(16, 32), n_groups=4)


def _bpp_scheduler(kind, clip=False):
    """BPP's noise scheduler (behavior_prompting config/model/diffusion_unet_base.yaml: T 50, beta 1e-4 .. 0.02,
    squaredcos_cap_v2, set_alpha_to_one, steps_offset 0, epsilon) with its 16 inference steps set (leading spacing);
    kind 'ddpm' = the same schedule through DDPMScheduler."""
    from diffusers import DDIMScheduler
    kw = dict(num_train_timesteps=50, beta_start=0.0001, beta_end=0.02, beta_schedule='squaredcos_cap_v2',
              clip_sample=clip, prediction_type='epsilon')
    sch = DDPMScheduler(**kw) if kind == 'ddpm' else DDIMScheduler(set_alpha_to_one=True, steps_offset=0, **kw)
    sch.set_timesteps(16)
    return sch


@pytest.mark.parametrize('kind', ['ddim', 'ddim_eta1', 'ddpm'])
def test_v13_servo_input_shift_keeps_diffusers_steps_on_the_residual_chain(kind):
    """Identity (ii) against diffusers itself on BPP's scheduler (float64 samples): a fixed nonlinear toy epsilon net
    taken at matcher.servo_input_shift(x_t, t, s) and the scheduler's step on x_t give x_{t-1} = z_{t-1} +
    sqrt(abar_{t-1}) s at every step (z = the same steps on the residual from z_first = x_first - sqrt(abar_first) s;
    eta 1 / DDPM: the same variance noise) and end at z_0 + s; a residual oracle (the true epsilon of r = a - s) ends at
    the action a, also under clip_sample True (BPP's setting; a inside [-1, 1]: the clamp never acts)."""
    sch = _bpp_scheduler('ddpm' if kind == 'ddpm' else 'ddim')
    ac = sch.alphas_cumprod
    ts = [int(t) for t in sch.timesteps]
    assert ts == list(range(45, -1, -3))                                     # leading: prev_timestep = the next one
    g = torch.Generator().manual_seed(21)
    Bn, H, A = 4, 16, 10
    M = torch.randn(A, A, generator=g, dtype=torch.float64) / A ** 0.5
    c = torch.randn(50, A, generator=g, dtype=torch.float64)

    def net(z, t):
        return torch.tanh(z @ M + c[int(t)])
    s = 0.4 * torch.randn(Bn, A, generator=g, dtype=torch.float64)

    def step(sched, e, t, x, i):
        if kind == 'ddim':
            return sched.step(e, t, x).prev_sample
        if kind == 'ddim_eta1':
            vn = torch.randn(x.shape, generator=torch.Generator().manual_seed(100 + i), dtype=torch.float64)
            return sched.step(e, t, x, eta=1.0, variance_noise=vn).prev_sample
        return sched.step(e, t, x, generator=torch.Generator().manual_seed(100 + i)).prev_sample

    def abar_prev(i):
        return float(ac[ts[i + 1]]) if i + 1 < len(ts) else 1.0               # set_alpha_to_one / DDPM's one
    x = torch.randn(Bn, H, A, generator=g, dtype=torch.float64)
    z = servo_input_shift(x, sch.timesteps[0], s, ac)
    for i, t in enumerate(sch.timesteps):                    # (diffusers takes sqrt(abar) in float32: atol 1e-5)
        x = step(sch, net(servo_input_shift(x, t, s, ac), t), t, x, i)
        z = step(sch, net(z, t), t, z, i)
        assert torch.allclose(x, z + abar_prev(i) ** 0.5 * s[:, None, :], atol=1e-5), (kind, int(t))
    assert torch.allclose(x, z + s[:, None, :], atol=1e-5)
    a = 0.9 * (2 * torch.rand(Bn, H, A, generator=g, dtype=torch.float64) - 1)
    r = a - s[:, None, :]
    for clip in (False, True):
        sc = _bpp_scheduler('ddpm' if kind == 'ddpm' else 'ddim', clip=clip)
        x = torch.randn(Bn, H, A, generator=g, dtype=torch.float64)
        for i, t in enumerate(sc.timesteps):
            zt = servo_input_shift(x, t, s, sc.alphas_cumprod)
            oracle = (zt - float(sc.alphas_cumprod[int(t)]) ** 0.5 * r) / (1 - float(sc.alphas_cumprod[int(t)])) ** 0.5
            x = step(sc, oracle, t, x, i)
        assert torch.allclose(x, a, atol=1e-5), (kind, clip)


@pytest.mark.parametrize('w', [0.0, 1.0])
def test_v13_servo_apply_input_step0_equals_off_and_the_head_moves(tmp_path, w):
    """servo_apply input, fc2 = 0 (s = 0): the U-Net input is unchanged, so servo_weight 0 -> the step-0 training loss
    equals servo off bit for bit; servo_weight 1 -> L_diff = off's bit for bit and L_servo = l_servo_zero; the record
    carries servo_eps_rms None (an output-hook quantity); every trainable parameter is reached, fc1 with an exact 0, fc2
    with a real gradient (L_diff reaches it through the U-Net's input even at w 0); one optimiser step -> s != 0 (the
    next step logs servo_shift_rms > 0, servo_eps_rms still None); nothing stays stashed."""
    pairs = _pair13(tmp_path, dict(total_train_steps=100, servo_weight=w), servo_apply='input')
    assert pairs[1][0].servo_pre_hook_installed and not pairs[1][0].servo_hook_installed
    assert not pairs[0][0].servo_pre_hook_installed and not pairs[0][0].servo_hook_installed     # servo off: no hook
    res = []
    for pol, enc in pairs:
        pol.train()
        pol.ksp_step.fill_(50)
        recs = []
        pol._log = recs.append
        torch.manual_seed(3)
        batch = _batch()                         # its action rows come from the global stream: seeded, kept
        res.append((recs, pol.compute_loss(batch), batch))
    (r_off, l_off, b_off), (r_on, l_on, b_on) = res
    assert torch.equal(b_off['action'], b_on['action'])
    rec_off, rec = [r for r in r_off if 'l_diff' in r][-1], [r for r in r_on if 'l_diff' in r][-1]
    assert rec['l_diff'] == rec_off['l_diff'] and 'servo_eps_rms' not in rec_off
    assert 'servo_eps_rms' in rec and rec['servo_eps_rms'] is None
    assert abs(rec['l_servo'] - rec['l_servo_zero']) < 1e-6 and rec['l_servo_zero'] > 0 and rec['servo_weight'] == w
    assert rec['servo13_W_norm'] == 0.0 and rec['servo_shift_rms'] == 0.0
    if w == 0.0:
        assert torch.equal(l_on, l_off) and abs(rec['loss'] - rec['l_diff']) < 1e-9
    else:
        assert abs(float(l_on) - (rec['l_diff'] + rec['l_servo'])) < 1e-5
    pol, enc = pairs[1]
    h = enc.ksp11_slow.servo13
    opt = pol.get_optimizer(lr=1e-2, weight_decay=0.0, betas=[0.9, 0.999])
    opt.zero_grad()
    l_on.backward()
    names = [n for n, p in pol.named_parameters() if p.requires_grad and p.grad is None]
    assert not names, names[:10]
    assert float(h.fc1.weight.grad.abs().max()) == 0.0 and float(h.fc1.bias.grad.abs().max()) == 0.0
    assert float(h.fc2.weight.grad.abs().max()) > 0 and float(h.fc2.bias.grad.abs().max()) > 0
    opt.step()
    assert float(h.fc2.weight.abs().max()) > 0
    r_on.clear()
    pol.ksp_step.fill_(50)
    pol._ksp_step_host = None
    torch.manual_seed(3)
    assert torch.isfinite(pol.compute_loss(_batch()))
    rec = [r for r in r_on if 'l_diff' in r][-1]
    assert rec['servo_shift_rms'] > 0 and rec['servo13_W_norm'] > 0 and rec['servo_eps_rms'] is None
    assert enc._servo_shift is None and enc._servo_phi is None and enc._servo_out is None and enc._servo_eps is None
    assert enc._servo_target is None and enc._grip_raw is None and enc._grip_cmd is None


@pytest.mark.parametrize('apply', ['output', 'input'])
def test_v13_servo_knockout_is_servo_off_in_both_modes(tmp_path, apply):
    """A non-zero head (fc2 != 0) under servo_apply output and input, predict_action with the same sampling noise: the
    'servo' knockout zeroes s and the actions equal servo off's bit for bit (same U-Net init: _pair13); without the
    knockout they differ; the trace carries the head's shift (zeros under the knockout, phi unchanged); every stash is
    cleared after the call."""
    (p_off, off), (p_on, on) = _pair13(tmp_path, servo_apply=apply)
    assert p_on.servo_pre_hook_installed == (apply == 'input') and p_on.servo_hook_installed == (apply == 'output')
    h = on.ksp11_slow.servo13
    with torch.no_grad():
        h.fc2.weight.copy_(0.1 * torch.randn(h.fc2.weight.shape, generator=torch.Generator().manual_seed(8)))
        h.fc2.bias.fill_(0.05)
    prompt, obs = inputs()
    acts, trs = {}, {}
    for name, pol, enc, ko in (('off', p_off, off, 'none'), ('on', p_on, on, 'none'), ('ko', p_on, on, 'servo')):
        pol.eval()
        enc.current_world_img = worlds(B, 1).float() / 255.0
        if enc.servo_on:
            enc.ksp11_knockout = ko
        with torch.inference_mode():
            pol.prompt(prompt)
            torch.manual_seed(0)
            acts[name] = pol.predict_action(dict(obs))['action']
        trs[name] = dict(enc.trace)
    on.ksp11_knockout = 'none'
    assert torch.equal(acts['ko'], acts['off']) and not torch.allclose(acts['on'], acts['off'])
    sh = trs['on']['ksp11_servo_shift']
    assert np.abs(sh).max() > 0 and np.all(trs['ko']['ksp11_servo_shift'] == 0)
    assert np.allclose(trs['ko']['ksp11_servo_phi'], trs['on']['ksp11_servo_phi'])
    with torch.no_grad():
        assert np.allclose(sh, h(torch.as_tensor(trs['on']['ksp11_servo_phi'])).numpy(), atol=1e-5)
    assert on._servo_shift is None and on._servo_phi is None and on._grip_raw is None and on._ee_raw is None


# ------------------------------------------------------------------- v14 (brief M10: the metric servo)
from ksp11.matcher import (SERVO14_PHI_DIM, ServoHead14, backproject_plane, corr_to_px, servo_features_v14,  # noqa: E402
                           servo_shift_v14)
from ksp11.policy import PROMPT_EE_FIELD, with_prompt_ee  # noqa: E402

SERVO14_KEYS = {f'obs_encoder.ksp11_slow.servo14.{k}' for k in ('fc1.weight', 'fc1.bias', 'fc2.weight', 'fc2.bias',
                                                                 'theta')}
V14 = dict(V13, servo_version='v14')
F14 = 4000.0         # the v14 tests' focal length: every corr pixel back-projects within ~0.4 m of the optical axis


def _v14cfg(tmp_path, **extra):
    """The ksp11_chain_aux_v14 switches (corr frozen unless extra says otherwise) with a long-focal test camera (with the
    end effectors scaled to 0.1 x N(0, 1), _batch14 / _small_ee, every target is within the 1.5 m validity radius)."""
    return dict(V14, corr_camera=str(camera_npz(tmp_path, f=F14)[0]), **extra)


def _pair14(tmp_path, train=None, p_drop=0.0, norm=True, **extra):
    """[(policy, encoder)] for servo_residual off and on (every other v14 switch equal), as _pair13."""
    out = []
    for servo in ('off', 'on'):
        enc = build(KSP11ObsEncoder, dict(_v14cfg(tmp_path, **extra), servo_residual=servo), p_drop=p_drop)
        out.append((_policy(enc, dict(train or dict(total_train_steps=100)), norm=norm), enc))
    return out


def _small_ee(prompt, obs, k=0.1):
    """The test end effectors at the table scale (the prompt's and the current rows')."""
    prompt['obs']['ee_pos'] = k * prompt['obs']['ee_pos']
    obs['ee_pos'] = k * obs['ee_pos']
    return prompt, obs


def _batch14(seed=0, **kw):
    b = _batch(seed=seed, **kw)
    _small_ee(b['obs']['prompt'], b['obs'])
    return b


def _set_head14(h, seed=8, theta=None):
    with torch.no_grad():
        h.fc2.weight.copy_(0.5 * torch.randn(h.fc2.weight.shape, generator=torch.Generator().manual_seed(seed)))
        h.fc2.bias.fill_(0.3)
        if theta is not None:
            h.theta.fill_(float(theta))


def test_v14_geometry_and_features_match_the_numpy_twins_with_a_finite_graph(tmp_path):
    """corr_to_px / backproject_plane / servo_features_v14 / ServoHead14 / servo_shift_v14 = their numpy twins
    (spatial.corr_to_px, keyframes.backproject_np, servo_features_v14_np, servo_rotate_np, servo_shift_v14_np): the
    invalid rows (behind, far, NaN; singular) are 0 with a finite, zero gradient; the graph runs m -> target -> phi / u;
    kappa_a is not detached; the head draws nothing from the global stream, theta is a parameter (servo_rot learned) or a
    zero buffer (off), R(0) = I; the shift is exactly 0 outside the servo dims and on invalid rows."""
    P = camera_npz(tmp_path)[1]
    side, off = SP.center_crop_box(224, SP.CROP_RATIO, 212)
    g = torch.Generator().manual_seed(31)
    m = torch.rand(6, 2, generator=g)
    px = corr_to_px(m, side=side, off=off, src=256, model=224)
    assert px.dtype == torch.float64
    assert np.allclose(px.numpy(), SP.corr_to_px(m.numpy(), 224, crop_size=212, src=256, model=224), atol=1e-9)
    z = torch.tensor([0.5, -0.3, -20.0, 0.1, float('nan'), 0.2], dtype=torch.float64)    # row 2 behind, row 4 NaN
    ref = torch.tensor([[0.0, 0.0, 0.5], [0.0, 0.0, -0.3], [0.0, 0.0, 0.0], [500.0, 0.0, 0.1], [0.0, 0.0, 0.0],
                        [0.0, 0.0, 0.2]], dtype=torch.float64)                             # row 3 far
    leaf = m.clone().requires_grad_(True)
    X, ok = backproject_plane(corr_to_px(leaf, side=side, off=off, src=256, model=224), z, P, ref, max_dist=50.0)
    Xn, okn, rn = KF.backproject_np(px.numpy(), z.numpy(), P, ref.numpy(), max_dist=50.0, with_reason=True)
    assert np.array_equal(ok.numpy(), okn) and ok.tolist() == [True, True, False, False, False, True]
    assert [KF.BP_REASONS[int(r)] for r in rn] == ['ok', 'ok', 'behind', 'far', 'nan', 'ok']
    assert np.allclose(X.detach().numpy()[okn], Xn[okn], atol=1e-9) and float(X.detach()[~ok].abs().max()) == 0.0
    assert np.allclose(SP.project_ee(X.detach().numpy()[okn], P), px.numpy()[okn], atol=1e-6)
    X.sum().backward()
    assert torch.isfinite(leaf.grad).all() and float(leaf.grad[~ok].abs().max()) == 0.0
    assert float(leaf.grad[ok].abs().min()) > 0
    S = torch.tensor([[0.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 5.0], [0.0, 0.0, 0.0, 1.0]])
    q = torch.tensor([[0.0, 0.3], [0.1, 0.3]], dtype=torch.float64, requires_grad=True)
    Xs, oks = backproject_plane(q, torch.tensor([0.5, 0.5]), S)                          # row 0: singular
    assert oks.tolist() == [False, True]
    Xs.sum().backward()
    assert torch.isfinite(q.grad).all()
    # phi / u / dist / dz
    ee = torch.tensor([[0.1, 0.2, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.3, 0.3, 0.9], [0.0, 0.0, 1.0]],
                      dtype=torch.float64)
    Xt = torch.tensor([[0.4, 0.2, 0.95], [0.0, -1.0, 1.8], [0.5, 0.0, 1.0], [0.3, 0.3, 0.9], [float('nan'), 0.0, 1.0]],
                      dtype=torch.float64, requires_grad=True)
    kap = torch.tensor([0.7, 0.4, 0.9, 0.5, 0.8], requires_grad=True)
    valid, closed = torch.tensor([True, True, False, True, True]), torch.tensor([False, True, True, False, False])
    f = servo_features_v14(Xt, ee, kap, valid, closed)
    want = KF.servo_features_v14_np(Xt.detach().numpy(), ee.numpy(), kap.detach().numpy(), valid.numpy(), closed.numpy())
    for got, w in zip((f['phi'], f['u'], f['dist'], f['dz']), want):
        assert np.allclose(got.detach().numpy(), w, atol=1e-6)
    assert f['phi'].shape == (5, SERVO14_PHI_DIM) == (5, 5) and f['phi'].dtype == torch.float32
    assert f['valid'].tolist() == [True, True, False, True, False]
    (f['u'].sum() + f['phi'].sum()).backward()
    assert torch.isfinite(Xt.grad).all() and float(Xt.grad[[2, 4]].abs().max()) == 0.0
    assert float(Xt.grad.abs().max()) <= 2.0 / KF.SERVO_UNIT_EPS + 2.0                 # row 3 (d = 0): du/dd = 1 / eps
    assert float(kap.grad[0]) == 1.0 and float(kap.grad[2]) == 0.0                      # kappa_a is not detached
    # the head
    torch.manual_seed(5)
    state = torch.get_rng_state()
    h = ServoHead14(1)
    assert torch.equal(torch.get_rng_state(), state)                                    # no global draw
    assert set(h.state_dict()) == {'fc1.weight', 'fc1.bias', 'fc2.weight', 'fc2.bias', 'theta'}
    assert isinstance(h.theta, nn.Parameter) and float(h.theta) == 0.0 and tuple(h.fc1.weight.shape) == (32, 5)
    assert tuple(h.fc2.weight.shape) == (1, 32) and float(h.fc2.weight.abs().max()) == 0.0
    assert 0.0 < float(h.fc1.weight.abs().max()) <= 1.0 / np.sqrt(5.0) + 1e-6
    ho = ServoHead14(2, rot='off')
    assert 'theta' in ho.state_dict() and 'theta' not in dict(ho.named_parameters())
    assert tuple(ho.fc2.weight.shape) == (2, 32)
    u = torch.tensor([[1.0, 0.0], [0.6, 0.8]])
    assert torch.equal(h.rotate(u), u) and torch.equal(ho.rotate(u), u)                   # R(0) = I exactly
    with torch.no_grad():
        h.theta.fill_(0.3)
    assert np.allclose(h.rotate(u).detach().numpy(), KF.servo_rotate_np(u.numpy(), 0.3), atol=1e-6)
    # the shift on the servo dims only
    gq = torch.tensor([[2.0], [-1.0], [3.0]], requires_grad=True)
    ur = torch.tensor([[0.6, 0.8], [1.0, 0.0], [0.0, 1.0]])
    sc, vv = torch.linspace(0.5, 1.4, 10), torch.tensor([True, True, False])
    s = servo_shift_v14(gq, ur, sc, vv, 'xy', 10)
    assert np.allclose(s.detach().numpy(), KF.servo_shift_v14_np(gq.detach().numpy(), ur.numpy(), sc.numpy(),
                                                                  vv.numpy(), 'xy', 10), atol=1e-6)
    assert s.shape == (3, 10) and float(s.detach()[:, 2:].abs().max()) == 0.0 and float(s.detach()[2].abs().max()) == 0.0
    s.sum().backward()
    assert float(gq.grad[2]) == 0.0 and float(gq.grad[0]) != 0.0
    gz = torch.tensor([[2.0, 0.5], [-1.0, -0.2], [3.0, 1.0]])
    sz = servo_shift_v14(gz, ur, sc, torch.ones(3, dtype=torch.bool), 'xyz', 10)
    assert np.allclose(sz.numpy(), KF.servo_shift_v14_np(gz.numpy(), ur.numpy(), sc.numpy(), None, 'xyz', 10), atol=1e-6)
    assert float(sz[:, 3:].abs().max()) == 0.0 and float(sz[:, 2].abs().min()) > 0
    with pytest.raises(ValueError):
        servo_shift_v14(gz, ur, sc, vv, 'xy', 10)                                         # n_out 2 under xy


def test_v14_state_dict_is_the_old_set_plus_servo14_optimiser_ema_and_deep_copy(tmp_path):
    """servo_version v14 adds exactly obs_encoder.ksp11_slow.servo14.{fc1, fc2}.{weight, bias} + theta (no servo13.* /
    servo.W.*) to the policy state dict, every other key / value (every model.* key included) as servo off at the same
    seed; an off state dict loads with exactly these five missing and the warm-start rule accepts them; BPP's optimiser
    (fc weights decayed; the biases and theta not) / its validation / the EMA's parameter list reach them; servo_lr_scale
    moves the five into their own groups; a deep copy has its own pre-hook; servo_rot off = theta a buffer (the same
    keys), servo_dims xyz = fc2 (2, 32)."""
    import copy
    from behavior_prompting.train_network.utils.training_utils import validate_optimizer_parameters
    from ksp11.warmstart import check_ksp11_keys
    (p_off, off), (p_on, on) = _pair14(tmp_path, norm=False, servo_apply='input')
    s = on.ksp11_slow
    assert on.servo14_on and on.servo_gated and on.need_e and not on.servo13_on and not off.servo_on
    assert s.servo is None and s.servo13 is None and isinstance(s.servo14, ServoHead14) and off.ksp11_slow.servo14 is None
    assert p_on.servo_pre_hook_installed and not p_on.servo_hook_installed
    so, sn = p_off.state_dict(), p_on.state_dict()
    assert set(sn) == set(so) | SERVO14_KEYS and not set(sn) & (SERVO13_KEYS | SERVO_KEYS)
    assert [k for k in sn if k in so] == list(so) and all(_sd_eq(so[k], sn[k]) for k in so)
    assert any(k.startswith('model.') for k in so)
    keys = p_on.load_state_dict(so, strict=False)
    assert set(keys.missing_keys) == SERVO14_KEYS and not keys.unexpected_keys
    check_ksp11_keys(keys.missing_keys, [], [], 'fixed')
    h = s.servo14
    opt = p_on.get_optimizer(lr=1e-4, weight_decay=1e-6, betas=[0.95, 0.999])
    ids = {id(p) for gr in opt.param_groups for p in gr['params']}
    no_decay = {id(p) for gr in opt.param_groups if gr['weight_decay'] == 0.0 for p in gr['params']}
    assert {id(p) for p in h.parameters()} <= ids and {id(p) for p in h.parameters()} <= {id(p) for p in p_on.parameters()}
    assert {id(h.theta), id(h.fc1.bias), id(h.fc2.bias)} <= no_decay
    assert id(h.fc1.weight) not in no_decay and id(h.fc2.weight) not in no_decay
    validate_optimizer_parameters(opt, p_on)
    cp = copy.deepcopy(p_on)
    hooks = [x for x in cp.model._forward_pre_hooks.values() if getattr(x, '__func__', None) is KSP11Policy._servo_pre_hook]
    assert len(hooks) == 1 and hooks[0].__self__ is cp and cp.obs_encoder.ksp11_slow.servo14 is not None
    (_, _), (q_on, qon) = _pair14(tmp_path, dict(total_train_steps=100, servo_lr_scale=20.0), norm=False)
    hq = qon.ksp11_slow.servo14
    mine = {id(p) for p in hq.parameters()}
    o = q_on.get_optimizer(lr=1e-4, weight_decay=1e-6, betas=[0.95, 0.999])
    sg = [gr for gr in o.param_groups if any(id(p) in mine for p in gr['params'])]
    assert len(sg) == 2 and all(gr['lr'] == pytest.approx(2e-3) for gr in sg)
    assert {id(p) for gr in sg for p in gr['params']} == mine
    by_wd = {float(gr['weight_decay']): {id(p) for p in gr['params']} for gr in sg}
    assert by_wd[0.0] == {id(hq.fc1.bias), id(hq.fc2.bias), id(hq.theta)}
    validate_optimizer_parameters(o, q_on)
    (_, _), (r_on, ron) = _pair14(tmp_path, norm=False, servo_rot='off', servo_dims='xyz')
    hr = ron.ksp11_slow.servo14
    assert set(r_on.state_dict()) == set(sn) and 'theta' not in dict(hr.named_parameters())
    assert tuple(hr.fc2.weight.shape) == (2, 32)


@pytest.mark.parametrize('w', [0.0, 1.0])
def test_v14_step0_loss_equals_off_and_the_head_moves(tmp_path, w):
    """servo_apply input, fc2 = 0 (s = 0): servo_weight 0 -> the step-0 training loss equals servo off bit for bit;
    servo_weight 1 -> L_diff = off's bit for bit and L_servo = l_servo_zero (the valid rows' |t_xy|^2); the v14 train-log
    keys (servo14_W_norm / servo_theta_deg / servo_shift_rms 0, servo_valid_frac > 0, servo_eps_rms None) without the
    v13-only ones; every trainable parameter reached (DDP), fc1 and theta with an exact 0 below g = 0, fc2 with a real
    gradient; one optimiser step -> s != 0 on the next step; every stash cleared."""
    pairs = _pair14(tmp_path, dict(total_train_steps=100, servo_weight=w), servo_apply='input')
    res = []
    for pol, enc in pairs:
        pol.train()
        pol.ksp_step.fill_(50)
        recs = []
        pol._log = recs.append
        torch.manual_seed(3)
        batch = _batch14()
        res.append((recs, pol.compute_loss(batch), batch))
    (r_off, l_off, b_off), (r_on, l_on, b_on) = res
    assert torch.equal(b_off['action'], b_on['action'])
    rec_off, rec = [r for r in r_off if 'l_diff' in r][-1], [r for r in r_on if 'l_diff' in r][-1]
    assert rec['l_diff'] == rec_off['l_diff'] and 'l_servo' not in rec_off
    assert rec['servo_valid_frac'] > 0 and abs(rec['l_servo'] - rec['l_servo_zero']) < 1e-6 and rec['l_servo_zero'] > 0
    assert rec['l_servo_const'] <= rec['l_servo_zero'] + 1e-9 and rec['servo_weight'] == w
    assert rec['servo14_W_norm'] == 0.0 and rec['servo_theta_deg'] == 0.0 and rec['servo_shift_rms'] == 0.0
    assert 'servo_eps_rms' in rec and rec['servo_eps_rms'] is None
    assert set(TR.V14_LOG_KEYS) <= set(rec) and not {'servo_gain', 'servo13_W_norm', 'servo_phi_valid_frac'} & set(rec)
    assert rec['servo_cos_far'] in (None, 0.0) and rec['servo_g_far'] in (None, 0.0)
    if w == 0.0:
        assert torch.equal(l_on, l_off) and abs(rec['loss'] - rec['l_diff']) < 1e-9
    else:
        assert abs(float(l_on) - (rec['l_diff'] + rec['l_servo'])) < 1e-5
    pol, enc = pairs[1]
    h = enc.ksp11_slow.servo14
    opt = pol.get_optimizer(lr=1e-2, weight_decay=0.0, betas=[0.9, 0.999])
    opt.zero_grad()
    l_on.backward()
    names = [n for n, p in pol.named_parameters() if p.requires_grad and p.grad is None]
    assert not names, names[:10]
    assert float(h.fc1.weight.grad.abs().max()) == 0.0 and float(h.theta.grad.abs()) == 0.0
    assert float(h.fc2.weight.grad.abs().max()) > 0 and float(h.fc2.bias.grad.abs().max()) > 0
    opt.step()
    assert float(h.fc2.weight.abs().max()) > 0
    r_on.clear()
    pol.ksp_step.fill_(50)
    pol._ksp_step_host = None
    torch.manual_seed(3)
    assert torch.isfinite(pol.compute_loss(_batch14()))
    rec = [r for r in r_on if 'l_diff' in r][-1]
    assert rec['servo_shift_rms'] > 0 and rec['servo14_W_norm'] > 0 and rec['l_servo'] != rec['l_servo_zero']
    assert enc._servo_shift is None and enc._servo_phi is None and enc._servo_out is None and enc._act_scale is None
    assert enc._servo_target is None and enc._grip_raw is None and enc._ee_raw is None


def test_v14_l_servo_reaches_the_gain_head_on_the_servo_dims_only(tmp_path):
    """With the diffusion loss detached, the gradient on fc2 is exactly that of L_servo = (1 / n_v) sum_valid |g_b u_b -
    t_b,xy|^2 at fc2 = 0 (identity normaliser: scale 1; theta 0): dL/dg_b = -(2 / n_v) t_b,xy . u_b on the valid rows,
    fc2.W.grad = dg h, fc2.b.grad = sum dg; fc1 and theta get exactly 0; the target's other dims never enter."""
    pol, enc = _pair14(tmp_path)[1]
    pol.train()
    pol.ksp_step.fill_(50)
    pol._log = lambda r: None
    orig = pol.diffusion_loss
    pol.diffusion_loss = lambda cond, native: orig(cond, native).detach()
    h = enc.ksp11_slow.servo14
    seen = {}
    o14 = enc._servo14
    enc._servo14 = lambda *a, **k: seen.setdefault('out', o14(*a, **k))
    torch.manual_seed(3)
    batch = _batch14()
    loss = pol.compute_loss(batch)
    del enc._servo14
    loss.backward()
    out = seen['out']
    v = out['valid']
    n_v = int(v.sum())
    assert n_v > 0
    hid = F.gelu(F.linear(out['phi'].detach(), h.fc1.weight, h.fc1.bias)).detach()
    t = batch['action'].float().mean(1)
    dg = -(2.0 / n_v) * (t[:, :2] * out['u'].detach()).sum(-1) * v.float()
    assert torch.allclose(h.fc2.weight.grad, dg[None] @ hid, atol=1e-5)
    assert torch.allclose(h.fc2.bias.grad, dg.sum().reshape(1), atol=1e-5)
    assert float(h.fc1.weight.grad.abs().max()) == 0.0 and float(h.theta.grad.abs()) == 0.0


@pytest.mark.parametrize('dims', ['xy', 'xyz'])
def test_v14_pre_hook_shift_is_zero_outside_the_servo_dims(tmp_path, dims):
    """servo_apply input, a non-zero head: the U-Net pre-hook receives a (B, action_dim = 10) shift that is exactly 0
    outside the servo dims (xy: indices 0-1; xyz: 0-2; rot6d 3-8 and the gripper 9 always 0) and non-zero on them for the
    valid rows; it equals the trace's shift and servo_shift_v14_np of the trace's g and u (identity normaliser)."""
    enc = build(KSP11ObsEncoder, _v14cfg(tmp_path, servo_apply='input', servo_dims=dims))
    pol = _policy(enc)
    _set_head14(enc.ksp11_slow.servo14, theta=0.2)
    seen = []
    spy = pol.model.register_forward_pre_hook(
        lambda mod, args, kwargs: seen.append(pol.obs_encoder._servo_shift.detach().clone()), with_kwargs=True)
    pol.eval()
    enc.current_world_img = worlds(B, 1).float() / 255.0
    prompt, obs = _small_ee(*inputs())
    with torch.inference_mode():
        pol.prompt(prompt)
        torch.manual_seed(0)
        pol.predict_action(dict(obs))
    spy.remove()
    k = len(KF.SERVO_DIMS[dims])
    assert seen and all(tuple(x.shape) == (B, 10) for x in seen)
    assert all(float(x[:, k:].abs().max()) == 0.0 for x in seen)
    tr = enc.trace
    v = np.asarray(tr['ksp11_servo_valid'], bool)
    s = seen[0].numpy()
    assert v.any() and (np.abs(s[v, :k]).sum(-1) > 0).all() and not s[~v].any()
    assert np.allclose(tr['ksp11_servo_shift'], s, atol=1e-6)
    want = KF.servo_shift_v14_np(tr['ksp11_servo_g'], tr['ksp11_servo_u'], None, v, dims, 10)
    assert np.allclose(s, want, atol=1e-5) and tr['ksp11_servo_g'].shape == (B, KF.SERVO14_N_OUT[dims])


def test_v14_knockouts_corr_and_servo_and_the_trace(tmp_path):
    """predict_action under servo_version v14: the trace carries ksp11_servo_target (B, 3) = the numpy chain (the active
    candidate's m -> corr_to_px -> backproject_plane at the prompt's own ee height of its chunk), u, dist / dz against the
    raw ee_pos, g, shift, active, closed, valid (no ksp11_servo_phi; ksp11_e kept); 'servo' zeroes the shift (geometry
    unchanged, the actions change); 'corr' puts the target at the prompt's own ee_pos of the active chunk (3-D) with the
    same phase / active key state and another shift; 'corr' on a v13 checkpoint is an error; stashes cleared."""
    enc = build(KSP11ObsEncoder, _v14cfg(tmp_path))
    pol = _policy(enc)
    _set_head14(enc.ksp11_slow.servo14)
    pol.eval()
    enc.current_world_img = worlds(B, 1).float() / 255.0
    prompt, obs = _small_ee(*inputs())
    acts, trs = {}, {}
    for ko in ('none', 'servo', 'corr'):
        enc.ksp11_knockout = ko
        with torch.inference_mode():
            pol.prompt(prompt)
            torch.manual_seed(0)
            acts[ko] = pol.predict_action(dict(obs))['action']
        trs[ko] = dict(enc.trace)
    enc.ksp11_knockout = 'none'
    tr = trs['none']
    for key, shape in (('ksp11_servo_target', (B, 3)), ('ksp11_servo_u', (B, 2)), ('ksp11_servo_dist', (B,)),
                       ('ksp11_servo_dz', (B,)), ('ksp11_servo_g', (B, 1)), ('ksp11_servo_shift', (B, 10)),
                       ('ksp11_servo_active', (B,)), ('ksp11_servo_closed', (B,)), ('ksp11_servo_valid', (B,))):
        assert np.asarray(tr[key]).shape == shape, key
    assert 'ksp11_servo_phi' not in tr and 'ksp11_e' in tr
    v, act, chunk = np.asarray(tr['ksp11_servo_valid'], bool), np.asarray(tr['ksp11_servo_active']), tr['ksp11_chunk']
    assert v.all() and (act >= 0).all()
    pe = prompt['obs']['ee_pos'][0].double().numpy()
    ee = obs['ee_pos'][:, -1].double().numpy()
    rows = np.arange(B)
    px = SP.corr_to_px(np.asarray(tr['ksp11_m'], np.float64)[rows, act], 224, crop_size=enc.corr_crop,
                       src=enc.corr_camera_size, model=enc.corr_model_px)
    want, ok = SP.backproject_plane(px, pe[chunk[act], 2], enc.corr_camera_P, ref=ee)
    assert ok.all() and np.allclose(tr['ksp11_servo_target'], want, atol=1e-4)
    d = want - ee
    assert np.allclose(tr['ksp11_servo_dist'], np.linalg.norm(d[:, :2], axis=1), atol=1e-4)
    assert np.allclose(tr['ksp11_servo_dz'], d[:, 2], atol=1e-4)
    assert np.abs(tr['ksp11_servo_shift']).max() > 0 and np.all(trs['servo']['ksp11_servo_shift'] == 0)
    assert np.allclose(trs['servo']['ksp11_servo_target'], tr['ksp11_servo_target'])
    assert not torch.allclose(acts['none'], acts['servo'])
    tc = trs['corr']
    assert np.array_equal(tc['ksp11_servo_active'], act) and np.array_equal(tc['ksp11_servo_closed'], tr['ksp11_servo_closed'])
    assert np.asarray(tc['ksp11_servo_valid'], bool).all()
    assert np.allclose(tc['ksp11_servo_target'], pe[chunk[act]], atol=1e-6)            # WHERE as the prompt knows it
    assert not np.allclose(tc['ksp11_servo_shift'], tr['ksp11_servo_shift'])
    assert enc._servo_shift is None and enc._grip_raw is None and enc._ee_raw is None and enc._act_scale is None
    arr = TR.summarize_trace11([0], [tr], 0)
    assert arr['servo_target'].shape == (1, 3) and arr['servo_valid'].tolist() == [True] and 'servo_phi' not in arr
    assert TR.trace_summary11(arr)['servo_valid_frac'] == 1.0
    e13 = _eval(build(KSP11ObsEncoder, _v13cfg(tmp_path)))
    e13.ksp11_knockout = 'corr'
    e13.set_ee_pos(obs['ee_pos'])
    e13.set_gripper_states(obs['gripper_states'])
    with torch.no_grad():
        e13.prompt(prompt)
        with pytest.raises(ValueError, match="'corr'"):
            e13(dict(obs))


def test_v14_prompt_ee_is_the_raw_prompt_tensor_and_agrees_with_the_labels(tmp_path):
    """The target plane's source: the prompt's RAW obs ee_pos - with an ee normaliser x -> 0.5 x + 0.1 the compiled
    kf['prompt_ee'] is the raw tensor at evaluation (pol.prompt) and in training (compute_loss), the input prompt is not
    mutated; training with the labels' ee_pos_chunks: agreement within 1e-3 passes (prompt_ee_label_err logged in the
    compiled info), 1 cm off is a ValueError, eval mode never compares; a direct encoder call without the block field
    (with_prompt_ee) or without the raw current ee_pos (set_ee_pos) is an error."""
    enc = build(KSP11ObsEncoder, _v14cfg(tmp_path))
    pol = _policy(enc, dict(total_train_steps=100), norm=False)
    pol.set_normalizer(_scaled_ee_normalizer())
    pol.eval()
    enc.current_world_img = worlds(B, 1).float() / 255.0
    prompt, obs = _small_ee(*inputs())
    with torch.inference_mode():
        pol.prompt(prompt)
        pol.predict_action(dict(obs))
    raw = prompt['obs']['ee_pos'][0].double().numpy()
    assert np.allclose(enc._cache['kf']['prompt_ee'], raw, atol=1e-6)                  # RAW, not 0.5 x + 0.1
    assert PROMPT_EE_FIELD not in prompt['metadata']['ksp11_kf']                        # the input is not mutated
    pol.train()
    pol.ksp_step.fill_(50)
    pol._log = lambda r: None
    batch = _batch14()
    pe_raw = batch['obs']['prompt']['obs']['ee_pos'].clone()                           # (1, n, 3)
    blk = batch['obs']['prompt']['metadata']['ksp11_kf']
    blk['ee_pos_chunks'] = pe_raw + 0.0005                                             # the labels agree (< 1e-3)
    seen = {}
    orig = enc._prompt_ee
    enc._prompt_ee = lambda b, n, info: seen.update(pe=orig(b, n, info), info=info) or seen['pe']
    torch.manual_seed(3)
    assert torch.isfinite(pol.compute_loss(batch))
    del enc._prompt_ee
    assert np.allclose(seen['pe'], pe_raw[0].double().numpy(), atol=1e-6)
    assert abs(seen['info']['prompt_ee_label_err'] - 0.0005) < 1e-5
    blk['ee_pos_chunks'] = pe_raw + 0.01                                               # 1 cm off: not the same frames
    torch.manual_seed(3)
    with pytest.raises(ValueError, match='ee_pos_chunks'):
        pol.compute_loss(batch)
    enc.eval()                                                                          # eval mode: never compared
    pe_np = pe_raw[0].double().numpy()
    assert np.allclose(enc._prompt_ee(dict(prompt_ee=pe_np, ee_pos_chunks=pe_np + 0.01), len(pe_np), {}), pe_np)
    enc.train()
    with pytest.raises(ValueError, match='ee_pos_chunks'):
        enc._prompt_ee(dict(prompt_ee=pe_np, ee_pos_chunks=pe_np + 0.01), len(pe_np), {})
    ev = _eval(build(KSP11ObsEncoder, _v14cfg(tmp_path)))
    ev.set_gripper_states(obs['gripper_states'])
    with torch.no_grad():
        with pytest.raises(ValueError, match='with_prompt_ee'):
            ev.prompt(prompt)
        ev.prompt(with_prompt_ee(prompt))
        with pytest.raises(ValueError, match='set_ee_pos'):
            ev(dict(obs))
        ev.set_ee_pos(obs['ee_pos'])
        out, _ = ev(dict(obs))
    assert torch.isfinite(out).all() and np.asarray(ev.trace['ksp11_servo_valid'], bool).all()


def test_v14_action_scale_is_the_normalisers_linear_coefficient(tmp_path):
    """BPP's LinearNormalizer convention, checked here (brief M10): an action field built by
    SingleFieldLinearNormalizer.create_manual(scale, offset) normalises x -> x scale + offset, and
    KSP11Policy._servo_action_scale() returns exactly scale (N(1) - N(0)); without an 'action' field: None or ones (scale
    1); predict_action's shift = g R(theta) u scale[0:2] (servo_shift_v14_np of the trace with that scale)."""
    enc = build(KSP11ObsEncoder, _v14cfg(tmp_path))
    pol = _policy(enc, norm=False)
    got0 = pol._servo_action_scale()
    assert got0 is None or torch.allclose(got0.cpu(), torch.ones(10))
    sc, of = torch.linspace(0.5, 1.4, 10), torch.linspace(-0.2, 0.2, 10)
    stats = dict(min=-torch.ones(10), max=torch.ones(10), mean=torch.zeros(10), std=torch.ones(10))
    nm = Normalizer()
    for key in ['agentview_rgb', 'eye_in_hand_rgb', 'ee_pos', 'ee_ori', 'gripper_states']:
        f = SingleFieldLinearNormalizer.create_identity()
        nm[key] = f
        nm.prompt_normalizer[key] = f
    fa = SingleFieldLinearNormalizer.create_manual(sc, of, dict(stats))
    nm['action'] = fa
    nm.prompt_normalizer['action'] = fa
    pol.set_normalizer(nm)
    x = torch.randn(3, 16, 10, generator=torch.Generator().manual_seed(2))
    assert torch.allclose(pol.normalizer['action'].normalize(x).cpu(), x * sc + of, atol=1e-5)   # x scale + offset
    got = pol._servo_action_scale()
    assert tuple(got.shape) == (10,) and torch.allclose(got.cpu(), sc, atol=1e-6)
    _set_head14(enc.ksp11_slow.servo14)
    pol.eval()
    enc.current_world_img = worlds(B, 1).float() / 255.0
    prompt, obs = _small_ee(*inputs())
    with torch.inference_mode():
        pol.prompt(prompt)
        pol.predict_action(dict(obs))
    tr = enc.trace
    want = KF.servo_shift_v14_np(tr['ksp11_servo_g'], tr['ksp11_servo_u'], sc.numpy(), tr['ksp11_servo_valid'], 'xy', 10)
    assert np.allclose(tr['ksp11_servo_shift'], want, atol=1e-5) and np.abs(want).max() > 0


@pytest.mark.parametrize('dims', ['xy', 'xyz'])
def test_v14_screen_switches_training_step(tmp_path, dims):
    """ksp11_chain_aux_v14 / _v14z switches (corr learned_aux, servo_apply input) on the small encoder with the label
    rows (+ ee_pos_chunks = the prompt's): loss = L_diff + corr_weight L_corr + servo_weight L_servo, every trainable
    parameter reached (DDP), the v14 train-log keys (servo_eps_rms None, no v13-only key), e from the ksp11_ee_* rows for
    the trace while the servo reads the raw ee_pos; the head's width by servo_dims; every stash cleared."""
    path, P = camera_npz(tmp_path, f=F14)
    enc = build(KSP11ObsEncoder, dict(V14, corr_camera=str(path), corr='learned_aux', servo_apply='input',
                                      servo_dims=dims), p_drop=0.1)
    s = enc.ksp11_slow
    assert s.corr is not None and s.corr.adapter is not None and enc.corr_aux and not enc.readout_offset
    pol = _policy(enc, dict(total_train_steps=100))
    assert pol.servo_pre_hook_installed and not pol.servo_hook_installed
    pol.train()
    pol.ksp_step.fill_(50)
    recs = []
    pol._log = recs.append
    batch = _batch14(labels=True)
    raw = batch['obs']['ee_pos'][:, -1].double().numpy()
    batch['ksp11_ee_px'] = torch.as_tensor(SP.project_ee(raw, P), dtype=torch.float32)
    batch['ksp11_ee_vis'] = torch.ones(B, dtype=torch.bool)
    batch['obs']['prompt']['metadata']['ksp11_kf']['ee_pos_chunks'] = batch['obs']['prompt']['obs']['ee_pos'].clone()
    torch.manual_seed(3)
    loss = pol.compute_loss(batch)
    assert torch.isfinite(loss)
    rec = [r for r in recs if 'l_diff' in r][-1]
    assert {'l_servo', 'l_servo_zero', 'l_servo_const', 'servo_weight', 'l_corr', 'servo_eps_rms'} <= set(rec)
    assert set(TR.V14_LOG_KEYS) <= set(rec) and rec['servo_eps_rms'] is None
    assert not {'servo_gain', 'servo13_W_norm', 'servo_phi_valid_frac', 'l_gate'} & set(rec)
    assert rec['ksp11_e_from_labels'] == 1.0 and rec['servo_valid_frac'] > 0
    want = rec['l_diff'] + rec['corr_weight'] * rec['l_corr'] + rec['servo_weight'] * rec['l_servo']
    assert abs(float(loss) - want) < 1e-4 and abs(rec['loss'] - want) < 1e-4
    loss.backward()
    names = [n for n, p in pol.named_parameters() if p.requires_grad and p.grad is None]
    assert not names, names[:10]
    h = s.servo14
    assert tuple(h.fc2.weight.shape) == (KF.SERVO14_N_OUT[dims], 32) and float(h.fc2.weight.grad.abs().max()) > 0
    assert float(s.corr.adapter.ffn.fc2.weight.grad.abs().max()) > 0
    assert enc._servo_shift is None and enc._act_scale is None and enc._ee_raw is None and enc._servo_target is None


def test_v14_keys_are_ignored_outside_v14_and_the_defaults_are_unchanged(tmp_path):
    """servo_dims / servo_rot (brief M11: and servo_z_at event, on a block whose ee_events are NaN; brief M12: and
    servo_point prior5) under servo_version v13 (and the pinned defaults on the default encoder): the same state dict
    (names, values), the same output and trace keys (v13's ksp11_servo_phi, no v14 key), no prompt_ee / cand_pt in the
    compiled prompt side."""
    prompt, obs = inputs()
    for base in ({}, None):
        if base is None:
            a = _eval(build(KSP11ObsEncoder, _v13cfg(tmp_path)))
            b = _eval(build(KSP11ObsEncoder, _v13cfg(tmp_path, servo_dims='xyz', servo_rot='off', servo_z_at='event',
                                                     servo_point='prior5')))
            for e in (a, b):
                e.set_ee_pos(obs['ee_pos'])
                e.set_gripper_states(obs['gripper_states'])
        else:
            a = _eval(build(KSP11ObsEncoder, {}))
            b = _eval(build(KSP11ObsEncoder, dict(servo_dims='xy', servo_rot='learned', servo_z_at='chunk',
                                                  servo_point='soft')))
        assert not a.servo14_on and not b.servo14_on and a.ksp11_slow.servo14 is None and b.ksp11_slow.servo14 is None
        sa, sb = a.state_dict(), b.state_dict()
        assert list(sa) == list(sb) and all(torch.equal(sa[k], sb[k]) for k in sa)
        assert not [k for k in sa if '.servo14.' in k]
        with torch.no_grad():
            a.prompt(prompt)
            oa, _ = a(dict(obs))
            b.prompt(prompt)
            ob, _ = b(dict(obs))
        assert torch.equal(oa, ob) and set(a.trace) == set(b.trace) and 'ksp11_servo_target' not in a.trace
        assert 'prompt_ee' not in a._cache['kf'] and 'cand_pt' not in b._cache['kf']
        if base is None:
            assert a.servo_gated and a.servo13_on and 'ksp11_servo_phi' in a.trace


# ------------------------------------------------------------------- v14 servo_z_at (brief M11)
EE_EV_OFF = np.array([0.004, -0.006, -0.03])      # the event-step end effector vs its chunk's first step (3 cm lower)


def _with_ee_events(prompt, off=EE_EV_OFF):
    """brief M11: the prompt (a new dict) with its ksp11_kf block's ee_events = the prompt's obs ee_pos of each valid
    event's chunk + off - the stand-in for the demo's own full-rate ee_pos at the event step (ksp11.eval.keyframe_block
    (ee_pos=) fills it); padding rows NaN. Unbatched (inputs) and batched (_batch) blocks."""
    meta = dict(prompt['metadata'])
    blk = dict(meta['ksp11_kf'])
    steps, valid = blk['steps'].reshape(-1), blk['valid'].reshape(-1).bool()
    pe = prompt['obs']['ee_pos'].reshape(-1, 3).float()
    ev = torch.full((KF.N_KF_MAX, 3), float('nan'))
    for j in torch.nonzero(valid).reshape(-1).tolist():
        ev[j] = pe[min(int(steps[j]) // 20, pe.shape[0] - 1)] + torch.as_tensor(off, dtype=torch.float32)
    blk['ee_events'] = ev.reshape(tuple(blk['ee_events'].shape))
    meta['ksp11_kf'] = blk
    return dict(prompt, metadata=meta)


def _servo_trace14(enc, pol, prompt, obs, kos=('none', 'corr')):
    """{knockout: trace} of one predict_action per knockout (eval), + the compiled prompt side."""
    pol.eval()
    enc.current_world_img = worlds(B, 1).float() / 255.0
    trs = {}
    for ko in kos:
        enc.ksp11_knockout = ko
        with torch.inference_mode():
            pol.prompt(prompt)
            torch.manual_seed(0)
            pol.predict_action(dict(obs))
        trs[ko] = dict(enc.trace)
    enc.ksp11_knockout = 'none'
    return trs, dict(enc._cache['kf'])


def test_v14_servo_z_at_event_takes_the_event_step_end_effector_and_chunk_is_m10(tmp_path):
    """brief M11, predict_action on a block whose ee_events sit 3 cm below their chunks' first steps: servo_z_at event ->
    the compiled cand_pt = the ee_events row of each native (grasp / release) candidate and the prompt's RAW ee_pos of the
    chunk for the 1 Hz ones (cand_zev = is_native); the trace's target = the numpy chain (m -> corr_to_px ->
    backproject_plane) at THAT height, its z = the event-step height for a native active candidate and the chunk's for a
    1 Hz one; the 'corr' knockout's target = cand_pt of the active candidate (the demo's own event-step end effector).
    servo_z_at chunk on the same block = M10: cand_pt = prompt_ee[chunks], the target at the chunk height, and the
    encoder output / trace bit-identical to a block whose ee_events are all NaN (never read)."""
    prompt0, obs = _small_ee(*inputs())
    prompt = _with_ee_events(prompt0)
    pe = prompt['obs']['ee_pos'][0].double().numpy()
    ee = obs['ee_pos'][:, -1].double().numpy()
    ev = prompt['metadata']['ksp11_kf']['ee_events'].double().numpy()
    assert np.isfinite(ev[:2]).all() and np.isnan(ev[2:]).all() and np.isnan(
        prompt0['metadata']['ksp11_kf']['ee_events'].numpy()).all()
    encs = {}
    for z_at in ('chunk', 'event'):
        enc = build(KSP11ObsEncoder, _v14cfg(tmp_path, servo_z_at=z_at))
        pol = _policy(enc)
        _set_head14(enc.ksp11_slow.servo14)
        assert enc.servo_z_at == z_at
        trs, kf = _servo_trace14(enc, pol, prompt, obs)
        encs[z_at] = enc
        cands, chunks = kf['cands'], np.asarray(kf['chunks'], np.int64)
        native = np.asarray([c['is_native'] for c in cands])
        assert native.sum() == 2 and (~native).any()                    # EVENTS: one grasp, one release (+ 1 Hz ones)
        want_pt = pe[chunks].copy()
        if z_at == 'event':
            for j in np.flatnonzero(native):                            # rows = flatnonzero(valid) = the event index
                want_pt[j] = ev[int(cands[j]['event'])]
        assert kf['cand_pt'].dtype == np.float64 and np.allclose(kf['cand_pt'], want_pt, atol=1e-6)
        assert np.array_equal(kf['cand_zev'], native if z_at == 'event' else np.zeros(len(cands), bool))
        if z_at == 'chunk':
            assert np.array_equal(kf['cand_pt'], np.asarray(kf['prompt_ee'], np.float64)[chunks])   # M10 bit for bit
        tr = trs['none']
        v, act = np.asarray(tr['ksp11_servo_valid'], bool), np.asarray(tr['ksp11_servo_active'])
        assert v.all() and (act >= 0).all()
        px = SP.corr_to_px(np.asarray(tr['ksp11_m'], np.float64)[np.arange(B), act], 224, crop_size=enc.corr_crop,
                           src=enc.corr_camera_size, model=enc.corr_model_px)
        want, ok = SP.backproject_plane(px, want_pt[act, 2], enc.corr_camera_P, ref=ee)
        assert ok.all() and np.allclose(tr['ksp11_servo_target'], want, atol=1e-4)
        nat_a = native[act]
        z_want = pe[chunks[act], 2] + np.where(nat_a & (z_at == 'event'), EE_EV_OFF[2], 0.0)
        assert np.allclose(tr['ksp11_servo_target'][:, 2], z_want, atol=1e-5)
        tc = trs['corr']
        assert np.array_equal(tc['ksp11_servo_active'], act) and np.asarray(tc['ksp11_servo_valid'], bool).all()
        assert np.allclose(tc['ksp11_servo_target'], want_pt[act], atol=1e-6)      # WHERE as the prompt knows it
    # chunk never reads ee_events: the same output / trace on the all-NaN block (direct encoder calls)
    enc = encs['chunk']
    enc.set_ee_pos(obs['ee_pos'])
    enc.set_gripper_states(obs['gripper_states'])
    outs = []
    for p in (prompt, prompt0):
        with torch.no_grad():
            enc.prompt(with_prompt_ee(p))
            o, _ = enc(dict(obs))
        outs.append((o, dict(enc.trace)))
    assert torch.equal(outs[0][0], outs[1][0])
    for key in ('ksp11_servo_target', 'ksp11_servo_shift', 'ksp11_servo_u', 'ksp11_servo_g', 'ksp11_servo_active'):
        assert np.array_equal(np.asarray(outs[0][1][key]), np.asarray(outs[1][1][key]), equal_nan=True), key
    # a 1 Hz active candidate keeps its chunk's height under event: one grasp only, rows open / closed / closed (the
    # closed rows take the next transit_end when the untrained segmentation has one, else they are invalid)
    p1, o1 = _small_ee(*inputs(events=[(25, 'grasp')]))
    p1 = _with_ee_events(p1)
    o1['gripper_states'][:, -1] = torch.tensor([[0.04, -0.04], [0.01, -0.01], [0.01, -0.01]])
    e1 = build(KSP11ObsEncoder, _v14cfg(tmp_path, servo_z_at='event'))
    _set_head14(e1.ksp11_slow.servo14)
    trs1, kf1 = _servo_trace14(e1, _policy(e1), p1, o1, kos=('none',))
    tr1 = trs1['none']
    v1, a1 = np.asarray(tr1['ksp11_servo_valid'], bool), np.asarray(tr1['ksp11_servo_active'])
    nat1 = np.asarray([kf1['cands'][int(a)]['is_native'] if a >= 0 else False for a in a1])
    ch1 = np.asarray(kf1['chunks'], np.int64)[np.maximum(a1, 0)]
    pe1 = p1['obs']['ee_pos'][0].double().numpy()
    assert v1[0] and nat1[0] and kf1['cands'][int(a1[0])]['kind'] == 'grasp'
    assert np.isclose(tr1['ksp11_servo_target'][0, 2], pe1[ch1[0], 2] + EE_EV_OFF[2], atol=1e-5)
    oth = v1 & ~nat1
    assert np.allclose(tr1['ksp11_servo_target'][oth, 2], pe1[ch1[oth], 2], atol=1e-5)


def test_v14_servo_z_at_event_training_check_and_the_event_fraction(tmp_path):
    """brief M11, training (compute_loss): under servo_z_at event the block's ee_events must agree with the labels'
    ee_pos_events within PROMPT_EE_TOL (0.5 mm passes with ee_events_label_err in the compiled info; 1 cm at the release
    is a ValueError naming row 1 / step 105); eval mode never compares; a native candidate without a finite ee_events
    row is refused; servo_z_at chunk never reads either field (the same mismatch trains: M10). servo_zc_event_frac (a
    V14_LOG_KEYS key, in the train log) = the valid rows whose active candidate is native under event, 0 under chunk;
    _servo14's z_event = native(active)."""
    from ksp11.policy import PROMPT_EE_TOL
    assert PROMPT_EE_TOL == 1e-3 and 'servo_zc_event_frac' in TR.V14_LOG_KEYS
    for z_at in ('event', 'chunk'):
        enc = build(KSP11ObsEncoder, _v14cfg(tmp_path, servo_z_at=z_at))
        pol = _policy(enc, dict(total_train_steps=100))
        pol.train()
        pol.ksp_step.fill_(50)
        recs = []
        pol._log = recs.append
        batch = _batch14()
        batch['obs']['prompt'] = _with_ee_events(batch['obs']['prompt'])
        blk = batch['obs']['prompt']['metadata']['ksp11_kf']
        ev = blk['ee_events'].clone()                                        # (1, 8, 3)
        blk['ee_pos_events'] = ev + 0.0005                                   # the labels agree (< 1e-3)
        seen = {}
        o_cp, o14 = enc._cand_points, enc._servo14
        enc._cand_points = lambda b, c, r, pe, info: seen.update(info=info, cands=c) or o_cp(b, c, r, pe, info)
        enc._servo14 = lambda *a, **k: seen.setdefault('out', o14(*a, **k))
        torch.manual_seed(3)
        assert torch.isfinite(pol.compute_loss(batch))
        del enc._cand_points, enc._servo14
        rec = [r for r in recs if 'l_diff' in r][-1]
        assert set(TR.V14_LOG_KEYS) <= set(rec)
        out = seen['out']
        vm, act = out['valid'].cpu().numpy(), out['active'].cpu().numpy()
        cand = np.asarray(out['cand'], np.int64)
        nat = np.asarray([bool(seen['cands'][int(cand[a])]['is_native']) if a >= 0 else False for a in act])
        zev = out['z_event'].cpu().numpy()
        assert vm.any()
        if z_at == 'event':
            assert np.array_equal(zev, nat) and abs(seen['info']['ee_events_label_err'] - 0.0005) < 1e-5
            assert rec['servo_zc_event_frac'] == pytest.approx(float(nat[vm].mean())) and nat[vm].any()
        else:
            assert not zev.any() and 'ee_events_label_err' not in seen['info']
            assert rec['servo_zc_event_frac'] == 0.0
        bad = ev + 0.0005
        bad[0, 1, 2] += 0.01                                                 # 1 cm off at the release (row 1)
        blk['ee_pos_events'] = bad
        torch.manual_seed(3)
        if z_at == 'chunk':
            assert torch.isfinite(pol.compute_loss(batch))                   # never compared under chunk (M10)
            continue
        with pytest.raises(ValueError, match=r'ee_pos_events differ by .* at event row 1 \(step 105'):
            pol.compute_loss(batch)
        kb = enc._kf_block(batch['obs']['prompt'], torch.device('cpu'))
        rows = np.flatnonzero(kb['valid'])
        pe = batch['obs']['prompt']['obs']['ee_pos'].reshape(-1, 3).double().numpy()
        enc.eval()                                                           # eval mode: never compared
        pts, fe = enc._cand_points(kb, seen['cands'], rows, pe, {})
        assert np.array_equal(fe, np.asarray([c['is_native'] for c in seen['cands']]))
        enc.train()
        with pytest.raises(ValueError, match='ee_pos_events'):
            enc._cand_points(kb, seen['cands'], rows, pe, {})
        with pytest.raises(ValueError, match='native candidate'):            # a block built without ee_pos
            enc._cand_points(dict(kb, ee_events=np.full((KF.N_KF_MAX, 3), np.nan), ee_pos_events=None),
                             seen['cands'], rows, pe, {})



# ------------------------------------------------------------------- v14 servo_point (brief M12)
from ksp11.matcher import corr_point, corr_stats  # noqa: E402
from ksp11.tests.test_v14_np import _q44, _x44  # noqa: E402


def test_v14_corr_point_matches_the_numpy_twin_with_a_finite_graph():
    """matcher.corr_point = keyframes.corr_point_np for every rule (the hand 4 x 4 grid of test_v14_np and random 14 x 14
    masses with a zero-mass row; random / NaN / off-image priors); soft = corr_stats' m_soft and hard = its m_hard bit for
    bit (hard carries no gradient); the window rules' gradient is finite, exactly 0 on the zero-mass row and ~0 outside
    the window (the index set is data, kappa cancels); float32 under a bf16 autocast."""
    G = 14
    x14 = torch.as_tensor(KF.patch_centres(G), dtype=torch.float32)
    g = torch.Generator().manual_seed(12)
    q = torch.rand(3, 5, G * G, generator=g) ** 8
    q[0, 4] = 0.0
    pr = torch.rand(3, 5, 2, generator=g, dtype=torch.float64) * 1.2 - 0.1
    pr[1, 1] = float('nan')
    pr[2, 2] = torch.tensor([3.0, -2.0], dtype=torch.float64)
    pr44 = np.full((2, 4, 2), np.nan)
    pr44[0, 3] = _x44(3, 3)
    st = corr_stats(q, x14, G)
    for qq, GG, prior in ((torch.as_tensor(_q44(), dtype=torch.float32), 4, torch.as_tensor(pr44)), (q, G, pr)):
        x = torch.as_tensor(KF.patch_centres(GG), dtype=torch.float32)
        for rule in KF.SERVO_POINT_RULES:
            kw = dict(prior=prior, prior_r=0.3) if rule == 'prior5' else {}
            leaf = qq.clone().requires_grad_(True)
            with torch.autocast(device_type='cpu', dtype=torch.bfloat16):
                out = corr_point(leaf, x, GG, rule, **kw)
            want = KF.corr_point_np(qq.double().numpy(), x.double().numpy(), GG, rule,
                                    **({} if not kw else dict(prior=prior.numpy(), prior_r=0.3)))
            assert out['point'].dtype == torch.float32 and tuple(out['point'].shape) == tuple(qq.shape[:2]) + (2,)
            assert np.allclose(out['point'].detach().numpy(), want['point'], atol=1e-5), (rule, GG)
            assert np.allclose(out['mass'].detach().numpy(), want['mass'], atol=1e-5), (rule, GG)
            assert np.array_equal(out['idx'].numpy(), want['idx']) and np.array_equal(out['prior_ok'].numpy(),
                                                                                       want['prior_ok']), (rule, GG)
            if GG == G and rule == 'soft':
                assert torch.equal(out['point'].detach(), st['m_soft'])
            if GG == G and rule == 'hard':
                assert torch.equal(out['point'], st['m_hard'])
            if rule == 'hard':
                assert not out['point'].requires_grad
                continue
            out['point'].sum().backward()
            gr = leaf.grad
            assert torch.isfinite(gr).all(), rule
            if GG == G and rule != 'soft':
                assert float(gr[0, 4].abs().max()) == 0.0                      # zero mass: the argmax centre, no grad
                k = KF.SERVO_POINT_K[rule]
                u = torch.arange(G * G)
                r0, c0 = out['idx'][..., None] // G, out['idx'][..., None] % G
                win = ((u // G - r0).abs() <= k) & ((u % G - c0).abs() <= k)
                assert float(gr[~win].abs().max()) <= 1e-4 * max(float(gr.abs().max()), 1.0)
                assert float(gr[1, 0].abs().max()) > 0
    with pytest.raises(ValueError, match='servo_point'):
        corr_point(q, x14, G, 'local7')
    with pytest.raises(ValueError, match='prior5 needs'):
        corr_point(q, x14, G, 'prior5')


def _v14aux(tmp_path, **extra):
    """The ksp11_chain_aux_v14 training switches (corr learned_aux, servo_apply input) on the test camera."""
    path, P = camera_npz(tmp_path, f=F14)
    return dict(V14, corr_camera=str(path), corr='learned_aux', servo_apply='input', **extra), P


def _batch14_labels(P, b=B, seed=0, shift_x=0.0, grip_open=False, labels=True):
    """_batch14 with the label rows (labels=True: ksp11_corr_px / _vis (+ _dst), ksp11_ee_px / _vis = the camera
    projection of the raw ee_pos, ee_pos_chunks = the prompt's: the 1e-3 check passes); shift_x moves every current
    end effector by shift_x m along world x (far rows); grip_open sets every last-step width to 8 cm (open: the active
    key state is the grasp, whose object 0 is labelled and visible in every row)."""
    batch = _batch14(seed=seed, b=b, labels=labels)
    if shift_x:
        batch['obs']['ee_pos'][..., 0] += shift_x
    if grip_open:
        batch['obs']['gripper_states'][:, -1] = torch.tensor([0.04, -0.04])
    raw = batch['obs']['ee_pos'][:, -1].double().numpy()
    batch['ksp11_ee_px'] = torch.as_tensor(SP.project_ee(raw, P), dtype=torch.float32)
    batch['ksp11_ee_vis'] = torch.ones(b, dtype=torch.bool)
    if labels:
        batch['obs']['prompt']['metadata']['ksp11_kf']['ee_pos_chunks'] = batch['obs']['prompt']['obs']['ee_pos'].clone()
    return batch


def _m11_servo14_lines(enc):
    """M11's _servo14 point / geometry lines (c82a7bb, verbatim) as stand-ins for the refactored helpers: the point =
    m_soft (vA['m']), the target = backproject_plane(corr_to_px(m_a), z_c, corr_camera, ref=ee) with the 1.5 m rule;
    (u / dist only for the diagnostics, through servo_features_v14 as in _servo14; the diagnostics' recomputed rules,
    exact_soft False, go to the encoder's own helper)."""
    own = enc._servo14_points

    def points(vA, rule, prior=None, exact_soft=True):
        if not exact_soft:
            return own(vA, rule, prior, exact_soft=False)
        return dict(point=vA['m'], mass=torch.ones_like(vA['kappa']))

    def direction(m_a, P_a, ee):
        side, off = enc.corr_crop_box
        px = corr_to_px(m_a, side=side, off=off, src=enc.corr_camera_size, model=enc.corr_model_px)
        X, ok = backproject_plane(px, P_a[:, 2], enc.corr_camera_P, ref=ee)
        with torch.no_grad():
            e_ok = torch.isfinite(ee).all(-1)
            near = (X - torch.where(e_ok[:, None], ee, torch.zeros_like(ee))).norm(dim=-1) <= KF.SERVO14_MAX_DIST
        f = servo_features_v14(X, ee, X.new_zeros(int(X.shape[0])), ok & e_ok & near)
        return dict(u=f['u'], dist=f['dist'], ok=f['valid'], X=X)
    return points, direction


def test_v14_servo_point_soft_is_m11_bit_for_bit(tmp_path):
    """servo_point soft (the default and every yaml's pin) = M11's v14 exactly: two identical learned_aux encoders
    (labels, a non-zero head), one with _servo14_points / _servo14_dir replaced by M11's own lines -> the training loss,
    l_servo and EVERY parameter gradient torch.equal (the servo's gradient reaches the correspondence through m_soft as
    before), the configured point IS vA['m'], and predict_action's servo trace (target, u, g, shift, valid) array_equal."""
    cfg, P = _v14aux(tmp_path)
    runs = []
    for ref in (False, True):
        enc = build(KSP11ObsEncoder, cfg)
        assert enc.servo_point == 'soft' and enc.servo14_on
        pol = _policy(enc, dict(total_train_steps=100))
        _set_head14(enc.ksp11_slow.servo14, theta=0.2)
        seen = []
        if ref:
            enc._servo14_points, enc._servo14_dir = _m11_servo14_lines(enc)
        else:
            o_pts = enc._servo14_points
            enc._servo14_points = lambda vA, rule, prior=None, **k: seen.append(
                (vA, k.get('exact_soft', True), o_pts(vA, rule, prior, **k))) or seen[-1][2]
        pol.train()
        pol.ksp_step.fill_(50)
        recs = []
        pol._log = recs.append
        torch.manual_seed(3)
        loss = pol.compute_loss(_batch14_labels(P, shift_x=0.5))
        loss.backward()
        grads = {n: (None if p.grad is None else p.grad.detach().clone()) for n, p in pol.named_parameters()}
        rec = [r for r in recs if 'l_diff' in r][-1]
        pol.eval()
        enc.current_world_img = worlds(B, 1).float() / 255.0
        prompt, obs = _small_ee(*inputs())
        with torch.inference_mode():
            pol.prompt(prompt)
            torch.manual_seed(0)
            act = pol.predict_action(dict(obs))['action']
        runs.append(dict(loss=loss.detach(), grads=grads, rec=rec, tr=dict(enc.trace), act=act, seen=seen))
    a, b = runs
    used = [(vA, out) for vA, exact, out in a['seen'] if exact]
    assert used and all(out['point'] is vA['m'] for vA, out in used)                    # the M11 tensor itself
    assert len(used) < len(a['seen'])                                                   # + the diag's recomputations
    assert torch.equal(a['loss'], b['loss']) and float(a['rec']['l_servo']) == float(b['rec']['l_servo'])
    assert float(a['rec']['l_servo']) > 0
    assert list(a['grads']) == list(b['grads'])
    for n in a['grads']:
        ga, gb = a['grads'][n], b['grads'][n]
        assert (ga is None) == (gb is None) and (ga is None or torch.equal(ga, gb)), n
    assert float(runs[0]['grads']['obs_encoder.ksp11_slow.corr.adapter.ffn.fc2.weight'].abs().max()) > 0
    for key in ('ksp11_servo_target', 'ksp11_servo_u', 'ksp11_servo_g', 'ksp11_servo_shift', 'ksp11_servo_valid',
                'ksp11_servo_active'):
        assert np.array_equal(np.asarray(a['tr'][key]), np.asarray(b['tr'][key]), equal_nan=True), key
    assert torch.equal(a['act'], b['act'])
    for k in ('servo_cos_far', 'servo_dist_mean', 'servo_valid_frac', 'servo_kappa_mean'):
        assert a['rec'][k] == b['rec'][k], k


def test_v14_servo_point_hard_local5_prior5_targets(tmp_path):
    """predict_action under servo_point hard: the trace's target = the numpy chain (corr_to_px -> backproject_plane at
    cand_pt[a]'s height) of the active candidate's ARGMAX centre (ksp11_m_hard); local5: the point = corr_point_np(q,
    'local5') of the correspondence the encoder saw, inside the 5 x 5 window's box around m_hard (Chebyshev <= 2 / G),
    the target its back-projection, pt_mass its window mass; prior5: the prior handed to corr_point = the forward
    projection of cand_pt (spatial.project_ee + ee_coords in the corr frame), the point = corr_point_np('prior5') with
    it; the 'corr' knockout's target stays cand_pt[a] under every rule."""
    G = 14
    x = KF.patch_centres(G)
    for rule in ('hard', 'local5', 'prior5'):
        enc = build(KSP11ObsEncoder, _v14cfg(tmp_path, servo_point=rule))
        assert enc.servo_point == rule
        pol = _policy(enc)
        _set_head14(enc.ksp11_slow.servo14)
        seen, outs = [], []
        o_pts, o14 = enc._servo14_points, enc._servo14
        enc._servo14_points = lambda vA, r, prior=None, **k: seen.append((vA['q'].detach().clone(), r, prior,
                                                                          o_pts(vA, r, prior, **k))) or seen[-1][3]
        enc._servo14 = lambda *a, **k: outs.append(o14(*a, **k)) or outs[-1]
        trs, kf = _servo_trace14(enc, pol, *_small_ee(*inputs()))
        del enc._servo14_points, enc._servo14
        prompt, obs = _small_ee(*inputs())
        ee = obs['ee_pos'][:, -1].double().numpy()
        tr = trs['none']
        v, act = np.asarray(tr['ksp11_servo_valid'], bool), np.asarray(tr['ksp11_servo_active'])
        assert v.any() and (act >= 0).all()
        cpt = np.asarray(kf['cand_pt'], np.float64)
        q, r_seen, prior, cp = seen[0]
        assert r_seen == rule and len(outs) >= 2                                      # 'none', then 'corr'
        out = outs[0]
        a_e = out['active'].cpu().numpy()
        cand = np.asarray(out['cand'], np.int64)
        assert np.array_equal(cand[a_e], act)
        rows = np.arange(B)
        if rule == 'hard':
            pt = np.asarray(tr['ksp11_m_hard'], np.float64)[rows, act]
        else:
            kw = {}
            if rule == 'prior5':
                cam = SP.project_ee(cpt[cand], enc.corr_camera_P)
                want_pr, _ = SP.ee_coords(cam, 224, src=enc.corr_camera_size, crop_size=enc.corr_crop,
                                          model=enc.corr_model_px)
                assert prior is not None and np.allclose(prior.cpu().numpy(), want_pr, atol=1e-9, equal_nan=True)
                kw = dict(prior=want_pr, prior_r=KF.SERVO_PRIOR_R)
            else:
                assert prior is None
            want = KF.corr_point_np(q.double().numpy(), x, G, rule, **kw)
            pt = want['point'][rows, a_e]
            assert np.allclose(cp['point'].detach().numpy()[rows, a_e], pt, atol=1e-5)
            assert np.allclose(out['pt_mass'].detach().numpy(), want['mass'][rows, a_e], atol=1e-5)
            mh = np.asarray(tr['ksp11_m_hard'], np.float64)[rows, act]
            if rule == 'local5':
                assert (np.abs(pt - mh) <= 2.0 / G + 1e-6).all() and (pt >= 0.5 / G - 1e-6).all()
                assert (pt <= 1.0 - 0.5 / G + 1e-6).all()
        px = SP.corr_to_px(pt, 224, crop_size=enc.corr_crop, src=enc.corr_camera_size, model=enc.corr_model_px)
        want_X, ok = SP.backproject_plane(px, cpt[act, 2], enc.corr_camera_P, ref=ee)
        assert np.array_equal(ok, v) and np.allclose(tr['ksp11_servo_target'][v], want_X[v], atol=1e-4), rule
        tc = trs['corr']
        assert np.allclose(tc['ksp11_servo_target'], cpt[act], atol=1e-6)               # WHERE as the prompt knows it
        assert 'ksp11_servo_point' not in tr and not [k for k in tr if 'pt_mass' in k]  # nothing new in the trace


@pytest.mark.parametrize('rule', ['soft', 'local5'])
def test_v14_point_rule_diagnostics_with_and_without_label_rows(tmp_path, rule):
    """A log step (learned_aux, a non-zero head, every current end effector 0.5 m off along x: far rows; every gripper
    open: the active key state = the grasp, object 0, labelled in every row) -> V14_LOG_KEYS (+ servo_cos_far_<r> for
    every rule, the configured one = servo_cos_far, servo_pt_mass_mean: 1 under soft, in (0, 1] under local5;
    servo_prior_frac) and V14_ORACLE_LOG_KEYS: servo_oracle_rows = the far valid rows, servo_pt_err_<configured> /
    servo_wrong_mode_frac / servo_cos_far_oracle = a numpy recomputation from the label rows (px of object 0 -> ee_coords
    -> corr_to_px -> backproject_plane at cand_pt[a]'s height; m_hard vs 2 / G; s_o = g R(theta) u_o). The same step
    without label rows (and corr frozen with them): no oracle key at all, the point-rule keys still there."""
    cfg, P = _v14aux(tmp_path, servo_point=rule)
    enc = build(KSP11ObsEncoder, cfg)
    pol = _policy(enc, dict(total_train_steps=100))
    h = enc.ksp11_slow.servo14
    _set_head14(h, theta=0.1)
    pol.train()
    pol.ksp_step.fill_(50)
    recs = []
    pol._log = recs.append
    b = 6
    batch = _batch14_labels(P, b=b, shift_x=0.5, grip_open=True)
    seen = {}
    o14 = enc._servo14
    enc._servo14 = lambda res, kf, **k: seen.update(res=res, kf=kf, out=o14(res, kf, **k)) or seen['out']
    torch.manual_seed(3)
    assert torch.isfinite(pol.compute_loss(batch))
    del enc._servo14
    rec = [r for r in recs if 'l_diff' in r][-1]
    assert set(TR.V14_LOG_KEYS) <= set(rec) and set(TR.V14_ORACLE_LOG_KEYS) <= set(rec)
    assert {f'servo_cos_far_{r}' for r in KF.SERVO_POINT_RULES} <= set(TR.V14_LOG_KEYS)
    out, kf, vA = seen['out'], seen['kf'], seen['res']['views'][0]
    vm = out['valid'].cpu().numpy()
    far = vm & (out['dist'].detach().cpu().numpy() > KF.SERVO14_FAR)
    assert far.any() and rec['servo_cos_far'] is not None
    assert rec[f'servo_cos_far_{rule}'] == pytest.approx(rec['servo_cos_far'], abs=1e-6)
    for r in KF.SERVO_POINT_RULES:
        assert rec[f'servo_cos_far_{r}'] is None or -1.0 - 1e-6 <= rec[f'servo_cos_far_{r}'] <= 1.0 + 1e-6, r
    if rule == 'soft':
        assert rec['servo_pt_mass_mean'] == 1.0
    else:
        assert 0.0 < rec['servo_pt_mass_mean'] <= 1.0 + 1e-6
    assert rec['servo_prior_frac'] is not None and 0.0 <= rec['servo_prior_frac'] <= 1.0
    # the oracle by hand: the grasp (object 0) of every row, its current label pixel
    a_e = out['active'].cpu().numpy()
    cand = np.asarray(out['cand'], np.int64)
    assert (a_e >= 0).all() and all(kf['cands'][int(cand[a])]['kind'] == 'grasp' for a in a_e)
    obj, dst = np.asarray(kf['corr']['obj'], np.int64), np.asarray(kf['corr']['dst'], bool)
    assert (obj[a_e] == 0).all() and not dst[a_e].any()
    lp = batch['ksp11_corr_px'][:, 0].double().numpy()
    xn, _ = SP.ee_coords(lp, 224, src=SP.LABEL_FRAME, crop_size=enc.corr_crop, model=enc.corr_model_px)
    ee = batch['obs']['ee_pos'][:, -1].double().numpy()
    z = np.asarray(kf['cand_pt'], np.float64)[cand[a_e], 2]
    pxo = SP.corr_to_px(xn, 224, crop_size=enc.corr_crop, src=enc.corr_camera_size, model=enc.corr_model_px)
    Xo, oko = SP.backproject_plane(pxo, z, P, ref=ee)
    assert rec['servo_oracle_rows'] == int(far.sum())
    X = out['target'].detach().double().cpu().numpy()
    okp = far & oko
    err = np.linalg.norm(X - Xo, axis=1)[okp]
    assert okp.any() and rec[f'servo_pt_err_{rule}'] == pytest.approx(float(np.median(err)), abs=1e-5)
    mh = vA['m_hard'].detach().double().cpu().numpy()[np.arange(b), a_e]
    wrong = np.linalg.norm(mh - xn, axis=1) > KF.SERVO_WRONG_MODE_PATCHES / 14.0
    assert rec['servo_wrong_mode_frac'] == pytest.approx(float(wrong[far].mean()), abs=1e-6)
    _, uo, _, _ = KF.servo_features_v14_np(np.where(oko[:, None], Xo, 0.0), ee, np.zeros(b), oko)
    so = out['g'].detach().double().cpu().numpy()[:, :1] * KF.servo_rotate_np(uo, float(h.theta))
    t = batch['action'].double().mean(1).numpy()[:, :2]
    nrm = np.linalg.norm(so, axis=1) * np.linalg.norm(t, axis=1)
    cos = np.where(nrm > 1e-12, (so * t).sum(1) / np.maximum(nrm, 1e-12), 0.0)
    assert rec['servo_cos_far_oracle'] == pytest.approx(float(cos[far].mean()), abs=1e-5)
    for r in KF.SERVO_POINT_RULES:
        e_r = rec[f'servo_pt_err_{r}']
        assert e_r is None or (np.isfinite(e_r) and e_r >= 0.0), r
    # without the label rows (learned_aux: no aux loss either) / with corr frozen: no oracle key, the rest unchanged
    for no_lab_cfg, lab in ((cfg, False), (dict(cfg, corr='frozen'), True)):
        e2 = build(KSP11ObsEncoder, no_lab_cfg)
        p2 = _policy(e2, dict(total_train_steps=100))
        _set_head14(e2.ksp11_slow.servo14, theta=0.1)
        p2.train()
        p2.ksp_step.fill_(50)
        r2 = []
        p2._log = r2.append
        torch.manual_seed(3)
        assert torch.isfinite(p2.compute_loss(_batch14_labels(P, b=b, shift_x=0.5, grip_open=True, labels=lab)))
        rr = [r for r in r2 if 'l_diff' in r][-1]
        assert set(TR.V14_LOG_KEYS) <= set(rr) and not set(TR.V14_ORACLE_LOG_KEYS) & set(rr)
        assert rr[f'servo_cos_far_{rule}'] == pytest.approx(rr['servo_cos_far'], abs=1e-6)


# ------------------------------------------------------------------- v15 where_cond / servo_shift / servo_dir (brief M13)
from ksp11.matcher import SERVO15_PHI_DIM, WHERE_DIM, where_features_v15  # noqa: E402
from ksp11.tests.test_v15_np import _delta_rows, _where_rows  # noqa: E402


def test_v15_where_features_and_the_delta_direction_match_the_numpy_twins_with_a_finite_graph():
    """matcher.where_features_v15 = keyframes.where_features_v15_np (the hand rows of test_v15_np + random rows; float32
    under a bf16 autocast) with a finite gradient everywhere - exactly 0 on the invalid / NaN rows and on the exactly zero
    relocation (the exact norm's double-where), non-zero to X and kappa on the valid rows (neither detached), none to P_a
    / ee (data); servo_features_v14(origin=P_a) = servo_features_v14_np(origin=P_a) (phi 6, u the relocation's unit, 0 on
    the zero-delta rows, valid_shift), origin None = v14 bit for bit; ServoHead14(phi_dim=6) draws nothing globally."""
    for rows in (_where_rows(), None):
        if rows is None:
            g = np.random.default_rng(3)
            X = g.normal(0.0, 0.4, (30, 3))
            P_a = X + g.normal(0.0, 0.05, (30, 3)) * (g.random((30, 1)) > 0.3)
            rows = (X, P_a, g.normal(0.0, 0.5, (30, 3)), g.random(30), g.random(30) > 0.2, g.random(30) > 0.5)
        Xn, Pn, en, kn, vn, cn = rows
        Xt = torch.tensor(Xn, dtype=torch.float64, requires_grad=True)
        kt = torch.tensor(np.nan_to_num(kn), dtype=torch.float32, requires_grad=True)
        with torch.autocast(device_type='cpu', dtype=torch.bfloat16):
            f = where_features_v15(Xt, torch.tensor(Pn), torch.tensor(en), kt, torch.tensor(vn), torch.tensor(cn))
        want = KF.where_features_v15_np(Xn, Pn, en, np.nan_to_num(kn), vn, cn)
        assert f.dtype == torch.float32 and tuple(f.shape) == (len(Xn), WHERE_DIM) == want.shape
        assert np.allclose(f.detach().numpy(), want, atol=1e-6) and torch.isfinite(f).all()
        (f * torch.linspace(0.5, 1.5, WHERE_DIM)).sum().backward()
        ok = torch.as_tensor(want[:, 8] > 0)
        assert torch.isfinite(Xt.grad).all() and torch.isfinite(kt.grad).all() and float(kt.grad[ok].abs().min()) > 0
        if bool((~ok).any()):                               # invalid / NaN rows: exactly no gradient
            assert float(Xt.grad[~ok].abs().max()) == 0.0 and float(kt.grad[~ok].abs().max()) == 0.0
    zero = torch.tensor([[0.3, 0.1, 0.8]], dtype=torch.float64, requires_grad=True)       # X = P_a = ee exactly
    fz = where_features_v15(zero, zero.detach().clone(), zero.detach().clone(), torch.tensor([0.5]), torch.tensor([True]))
    fz.sum().backward()
    assert torch.equal(fz[0, :7], torch.zeros(7)) and torch.isfinite(zero.grad).all()
    # the delta direction
    Xn, Pn, en, kn, vn, cn = _delta_rows()
    Xt = torch.tensor(Xn, dtype=torch.float64, requires_grad=True)
    kt = torch.tensor(kn, dtype=torch.float32)
    goal = servo_features_v14(Xt, torch.tensor(en), kt, torch.tensor(vn), torch.tensor(cn))
    dlt = servo_features_v14(Xt, torch.tensor(en), kt, torch.tensor(vn), torch.tensor(cn), origin=torch.tensor(Pn))
    w = KF.servo_features_v14_np(Xn, en, kn, vn, cn, origin=Pn)
    for key, ref in zip(('phi', 'u', 'dist', 'dz'), w):
        assert np.allclose(dlt[key].detach().numpy(), ref, atol=1e-6), key
    assert tuple(dlt['phi'].shape) == (7, SERVO15_PHI_DIM) and tuple(goal['phi'].shape) == (7, SERVO14_PHI_DIM)
    assert torch.equal(dlt['phi'][:, :5], goal['phi']) and torch.equal(dlt['valid'], goal['valid'])
    assert set(goal) == {'phi', 'u', 'dist', 'dz', 'valid'}
    assert dlt['valid_shift'].tolist() == [True, False, True, False, True, False, False]
    (dlt['u'].sum() + dlt['phi'].sum()).backward()
    assert torch.isfinite(Xt.grad).all()
    torch.manual_seed(5)
    state = torch.get_rng_state()
    h = ServoHead14(1, phi_dim=SERVO15_PHI_DIM)
    assert torch.equal(torch.get_rng_state(), state) and tuple(h.fc1.weight.shape) == (32, 6)
    assert tuple(h(dlt['phi'].detach()).shape) == (7, 1) and float(h.fc2.weight.abs().max()) == 0.0


# M12's v14 servo methods (ae338a3 = the tip of cvpr27-v11 before brief M13; verbatim minus their docstrings): the
# bit-for-bit reference of the defaults (test_v15_defaults_are_m12_bit_for_bit binds them onto one of two encoders)
M12_SERVO14_SRC = r'''
def _servo14(self, res: dict, kf: dict, *, zero: bool, corr_ko: bool, log_now: bool) -> dict:
    vA = res['views'][0]
    B = int(res['Z'].shape[0])
    dev = res['Z'].device
    closed = self._grip_closed(B, dev)
    if vA is not None and vA.get('chosen_next') is not None:
        chosen, kappa, m = vA['chosen_next'], vA['kappa'], vA['m']
        cand = np.asarray(vA['cand'], np.int64).reshape(-1)
    else:                                     # no agentview explicit candidate: every row invalid
        chosen = torch.full((B, len(KF.EXPLICIT_KINDS)), -1, dtype=torch.long, device=dev)
        kappa, m = torch.zeros(B, 0, device=dev), torch.zeros(B, 0, 2, device=dev)
        cand = np.zeros(0, np.int64)
    active = servo_active(chosen, closed)
    raw = self._ee_raw
    if raw is None:
        raise ValueError(f'ksp11 servo_version v14: no RAW end-effector position for this call (KSP11Policy.'
                         f'compute_loss / predict_action hand the raw {EE_KEY} over; a direct encoder call needs '
                         'encoder.set_ee_pos(raw ee_pos)) - the label rows are never used for the servo')
    raw = np.asarray(raw, np.float64).reshape(-1, 3)
    if raw.shape[0] != B:
        raise ValueError(f'ksp11 servo_version v14: {raw.shape[0]} end-effector positions for {B} current rows')
    ee = torch.as_tensor(raw, dtype=torch.float64, device=dev)
    cpt = None if kf is None else kf.get('cand_pt')
    if cpt is None or kf.get('prompt_ee') is None:
        raise ValueError('ksp11 servo_version v14: the compiled prompt side has no prompt_ee / cand_pt (the prompt '
                         'ee_pos and the per-candidate servo points)')
    nan = float('nan')
    rows = torch.arange(B, device=dev)
    a0 = active.clamp_min(0)
    pt = None                                 # brief M12: the point rule's inputs for the diagnostics
    if len(cand):
        # (C_e, 3): servo_z_at chunk = the prompt ee_pos of each candidate's chunk (M10's pe[chunk] bit for bit);
        # event = a native candidate's own event-step end effector (brief M11, _cand_points)
        cpt_e = np.asarray(cpt, np.float64)[cand]
        pts = torch.as_tensor(cpt_e, device=dev)
        zev = torch.as_tensor(np.asarray(kf['cand_zev'], bool).reshape(-1)[cand], device=dev)
        # brief M12: the configured rule's point of every candidate (soft: vA['m'] itself, M11 bit for bit)
        prior = self._servo14_prior(cpt_e, dev) if self.servo_point == 'prior5' else None
        cp = self._servo14_points(vA, self.servo_point, prior)
        P_a, m_a, kap_a = pts[a0], cp['point'][rows, a0], kappa[rows, a0]
        pt_mass = cp['mass'][rows, a0]
        zev_a = zev[a0] & (active >= 0)
        pt = dict(vA=vA, kf=kf, cpt=cpt_e, prior=prior, rows=rows, a0=a0, active=active, mass=pt_mass)
    else:
        P_a = torch.full((B, 3), nan, dtype=torch.float64, device=dev)
        m_a, kap_a = m.new_zeros(B, 2), kappa.new_zeros(B)
        pt_mass = kappa.new_zeros(B)
        zev_a = torch.zeros(B, dtype=torch.bool, device=dev)
    P_a = torch.where((active >= 0)[:, None], P_a, torch.full_like(P_a, nan))
    if corr_ko:                               # the 'corr' knockout: WHERE as the prompt knows it (3-D)
        ok = torch.isfinite(P_a).all(-1)
        X = torch.where(ok[:, None], P_a, torch.zeros_like(P_a))
        ok = ok & self._servo14_near(X, ee)
    else:
        geo = self._servo14_dir(m_a, P_a, ee)  # the back-projection + the 1.5 m rule (shared with the diag)
        X, ok = geo['X'], geo['ok']
    valid = (active >= 0) & ok
    feat = servo_features_v14(X, ee, kap_a, valid, closed)
    head = self.ksp11_slow.servo14
    g = head(feat['phi'])
    u_rot = head.rotate(feat['u'])
    s_head = servo_shift_v14(g, u_rot, self._act_scale, feat['valid'], self.servo_dims, int(self.action_dim))
    s = torch.zeros_like(s_head) if zero else s_head
    self._servo_phi, self._servo_shift = feat['phi'], s
    dims = list(KF.SERVO_DIMS[self.servo_dims])
    vm = feat['valid']
    t = None
    tgt = self._servo_target
    if tgt is not None:                       # KSP11Policy.compute_loss (training and eval-mode validation losses)
        t = torch.as_tensor(tgt, device=dev).float()
        if tuple(t.shape) != tuple(s_head.shape):
            raise ValueError(f'ksp11 servo v14: target {tuple(t.shape)} for a shift of {tuple(s_head.shape)}')
        with torch.autocast(device_type=dev.type, enabled=False):
            w = vm.float()
            err = (s_head[:, dims].float() - t[:, dims]).pow(2).sum(-1)
            l_servo = (err * w).sum() / w.sum().clamp_min(1.0)       # the valid rows' mean; 0 (in the graph) without
        with torch.no_grad():
            td = t[:, dims][vm]
            n_v = int(td.shape[0])
            l0 = float(td.pow(2).sum(-1).mean()) if n_v else None
            lc = float((td - td.mean(0, keepdim=True)).pow(2).sum(-1).mean()) if n_v else None
        self._servo_out = dict(l_servo=l_servo, l_servo_zero=l0, l_servo_const=lc)
    if log_now and self.training:
        if pt is not None:
            pt.update(P_a=P_a, ee=ee)
        self._servo_diag = self._servo14_diag(head, s, s_head, t, g, feat, kap_a, closed, dims, zev_a, pt=pt)
    return dict(phi=feat['phi'], shift=s, active=active, closed=closed, cand=cand, target=X.float(), u=u_rot,
                dist=feat['dist'], dz=feat['dz'], g=g, valid=vm, kappa=kap_a, z_event=zev_a, pt_mass=pt_mass)

def _servo14_diag(self, head, s, s_head, t, g, feat, kap_a, closed, dims, zev_a=None,
                  pt: Optional[dict] = None) -> Dict[str, Optional[float]]:
    with torch.no_grad():
        B = int(s.shape[0])
        vm = feat['valid']
        dist = feat['dist'].float()
        far, near = vm & (dist > KF.SERVO14_FAR), vm & (dist < KF.SERVO14_NEAR)

        def mean(x, mask):
            return float(x[mask].float().mean()) if bool(mask.any()) else None
        fc2 = head.fc2
        d = dict(servo14_W_norm=float(torch.sqrt(fc2.weight.float().pow(2).sum() + fc2.bias.float().pow(2).sum())),
                 servo_theta_deg=float(torch.rad2deg(head.theta.detach().float())),
                 servo_shift_rms=float(s.detach()[:, dims].float().pow(2).mean().sqrt()) if B else 0.0,
                 servo_valid_frac=float(vm.float().mean()) if B else 0.0,
                 servo_closed_frac=float(closed.float().mean()) if B else 0.0)
        cmd = self._grip_cmd
        if cmd is not None and len(np.asarray(cmd).reshape(-1)) == B and B:
            c = np.asarray(cmd, np.float64).reshape(-1) > 0
            d['servo_closed_cmd_agree'] = float(np.mean(c == closed.cpu().numpy()))
        n_v = int(vm.sum())
        d.update(servo_dist_mean=mean(dist, vm), servo_frac_far=float(far.sum()) / n_v if n_v else None,
                 servo_kappa_mean=mean(kap_a.detach(), vm))
        zv = torch.zeros_like(vm) if zev_a is None else zev_a.to(vm.device)
        d['servo_zc_event_frac'] = mean(zv.float(), vm)                # brief M11
        cosine = None
        if t is not None:
            txy = t[:, :2].float()

            def cosine(s_):                    # per row: cos(s_xy, t_xy), 0 where either is the zero vector
                sxy_ = s_.detach()[:, :2].float()
                nn_ = sxy_.norm(dim=-1) * txy.norm(dim=-1)
                return torch.where(nn_ > 1e-12, (sxy_ * txy).sum(-1) / nn_.clamp_min(1e-12), torch.zeros_like(nn_))
            sxy = s_head.detach()[:, :2].float()
            cos = cosine(s_head)
            tn = txy.norm(dim=-1)
            rf = far & (tn > 1e-6)
            d.update(servo_cos_far=mean(cos, far), servo_cos_near=mean(cos, near),
                     servo_ratio_far=mean(sxy.norm(dim=-1) / tn.clamp_min(1e-6), rf))
        g0 = g.detach()[:, 0].float()
        d.update(servo_g_far=mean(g0, far), servo_g_near=mean(g0, near))
        d.update(self._servo14_point_diag(head, g, far, vm, cosine, pt, mean))
    return d

def _servo14_point_diag(self, head, g, far, vm, cosine, pt: Optional[dict], mean) -> Dict[str, Optional[float]]:
    rules = KF.SERVO_POINT_RULES
    d: Dict[str, Optional[float]] = {}
    if pt is None:
        if cosine is not None:
            d.update({f'servo_cos_far_{r}': None for r in rules})
        d.update(servo_pt_mass_mean=None, servo_prior_frac=None)
        if self.training and self._corr_rows is not None:
            d.update(servo_cos_far_oracle=None, servo_wrong_mode_frac=None, servo_oracle_rows=0,
                     **{f'servo_pt_err_{r}': None for r in rules})
        return d
    vA, rows, a0, P_a, ee = pt['vA'], pt['rows'], pt['a0'], pt['P_a'], pt['ee']
    dev = P_a.device
    prior = pt['prior'] if pt.get('prior') is not None else self._servo14_prior(pt['cpt'], dev)
    A = int(self.action_dim)
    geo = {}
    for r in rules:
        cp = self._servo14_points(vA, r, prior, exact_soft=False)
        gr = self._servo14_dir(cp['point'].detach()[rows, a0], P_a, ee)
        gr['prior_ok'] = cp['prior_ok'][rows, a0]
        geo[r] = gr
        if cosine is not None:
            s_r = servo_shift_v14(g.detach(), head.rotate(gr['u']), self._act_scale, gr['ok'], self.servo_dims, A)
            d[f'servo_cos_far_{r}'] = mean(cosine(s_r), far)
    d['servo_pt_mass_mean'] = mean(pt['mass'].detach(), vm)
    d['servo_prior_frac'] = mean(geo['prior5']['prior_ok'].float(), vm)
    if self.training and self._corr_rows is not None:
        d.update(self._servo14_oracle(pt, geo, head, g, far, cosine, mean))
    return d

def _servo14_oracle(self, pt: dict, geo: dict, head, g, far, cosine, mean) -> Dict[str, Optional[float]]:
    rules = KF.SERVO_POINT_RULES
    lab_rows = self._corr_rows
    vA, kf, rows, a0, P_a, ee = pt['vA'], pt['kf'], pt['rows'], pt['a0'], pt['P_a'], pt['ee']
    dev = P_a.device
    B = int(P_a.shape[0])
    px = np.asarray(lab_rows['px'], np.float64)
    vis = np.asarray(lab_rows['vis'], bool)
    if px.ndim != 3 or px.shape[0] != B or vis.shape != px.shape[:2]:
        raise ValueError(f"ksp11 servo v14 oracle: label rows {px.shape} / {vis.shape} for {B} current rows")
    corr = kf.get('corr') or {}
    obj = np.asarray(corr.get('obj', ()), np.int64).reshape(-1)
    act = pt['active'].detach().cpu().numpy().astype(np.int64)
    a0n = np.maximum(act, 0)
    n_obj = int(px.shape[1])
    o = np.full(B, -1, np.int64)
    if len(obj):
        o = np.where(act >= 0, obj[np.minimum(a0n, len(obj) - 1)], -1)
    use_dst = np.zeros(B, bool)
    if self.corr_dst_target == 'next_rest' and len(obj):
        dst = np.asarray(corr.get('dst', np.zeros(len(obj), bool)), bool).reshape(-1)
        use_dst = (act >= 0) & dst[np.minimum(a0n, len(dst) - 1)]
    bi, oi = np.arange(B), np.clip(o, 0, max(n_obj - 1, 0))
    known = (o >= 0) & (o < n_obj)
    lp = px[bi, oi] if n_obj else np.full((B, 2), np.nan)
    lv = vis[bi, oi] if n_obj else np.zeros(B, bool)
    if use_dst.any():
        pd, vd = np.asarray(lab_rows['px_dst'], np.float64), np.asarray(lab_rows['vis_dst'], bool)
        lp = np.where(use_dst[:, None], pd[bi, oi], lp)
        lv = np.where(use_dst, vd[bi, oi], lv)
    xn, _ = SP.ee_coords(lp, self.corr_input, src=SP.LABEL_FRAME, crop_size=self.corr_crop, model=self.corr_model_px)
    lab = known & lv & np.isfinite(xn).all(-1)
    lab_t = torch.as_tensor(lab, device=dev)
    orc = far & lab_t
    xo = torch.as_tensor(np.where(lab[:, None], xn, 0.0), dtype=torch.float64, device=dev)
    go = self._servo14_dir(xo, P_a, ee)
    d: Dict[str, Optional[float]] = dict(servo_oracle_rows=int(orc.sum()))
    if cosine is not None:
        s_o = servo_shift_v14(g.detach(), head.rotate(go['u']), self._act_scale, go['ok'] & lab_t, self.servo_dims,
                              int(self.action_dim))
        d['servo_cos_far_oracle'] = mean(cosine(s_o), orc)
    for r in rules:
        okp = orc & geo[r]['ok'] & go['ok']
        err = (geo[r]['X'] - go['X']).norm(dim=-1)[okp]
        d[f'servo_pt_err_{r}'] = float(np.median(err.cpu().numpy())) if int(err.numel()) else None
    G = int(round(math.sqrt(int(vA['q'].shape[-1]))))
    dd = (vA['m_hard'].detach()[rows, a0].double() - xo).norm(dim=-1)
    d['servo_wrong_mode_frac'] = mean((dd > KF.SERVO_WRONG_MODE_PATCHES / G).float(), orc)
    return d
'''


def _m12_bind(enc):
    """Bind M12's _servo14 / _servo14_diag / _servo14_point_diag / _servo14_oracle (M12_SERVO14_SRC, executed in
    ksp11.policy's own namespace) onto enc: its v14 servo then runs exactly the code before brief M13."""
    import __future__
    import types
    import ksp11.policy as PM
    ns = dict(vars(PM))
    exec(compile(M12_SERVO14_SRC, 'policy.py@ae338a3', 'exec', flags=__future__.annotations.compiler_flag,
                 dont_inherit=True), ns)
    for name in ('_servo14', '_servo14_diag', '_servo14_point_diag', '_servo14_oracle'):
        setattr(enc, name, types.MethodType(ns[name], enc))
    return enc


V15_A = dict(where_cond='on', servo_shift='off')                 # brief M13 screen A (ksp11_chain_aux_v15)
V15_B = dict(where_cond='on', servo_dir='delta')                 # screen B (ksp11_chain_aux_v15s)
WHERE_KEYS = {'obs_encoder.ksp11_slow.where.weight', 'obs_encoder.ksp11_slow.where.bias'}


def _timing(k) -> bool:
    """A wall-clock key of the train log (KSP9Policy._step_log's time / step_seconds, the profiler's t_* and the slow
    path's ksp11_t_*): never compared between runs."""
    return k in ('time', 'step_seconds') or str(k).startswith(('t_', 'ksp11_t_'))


def _same(x, y) -> bool:
    """Bit-for-bit equality of two log / trace values (tensors, arrays, lists, numbers, None; NaN == NaN)."""
    if torch.is_tensor(x) or torch.is_tensor(y):
        return torch.is_tensor(x) and torch.is_tensor(y) and torch.equal(x, y)
    if x is None or y is None:
        return x is None and y is None
    a, b = np.asarray(x), np.asarray(y)
    if a.shape != b.shape:
        return False
    if a.dtype.kind in 'fc' and b.dtype.kind in 'fc':
        return bool(np.array_equal(a, b, equal_nan=True))
    return bool(np.array_equal(a, b))


def _direct_cond(enc, prompt, obs, ko='none'):
    """The encoder's eval cond (B, sum(cond_layout())) of one direct call (the raw ee_pos / gripper states / prompt ee
    handed over as KSP11Policy does), under the knockout ko."""
    enc.eval()
    enc.current_world_img = worlds(B, 1).float() / 255.0
    enc.ksp11_knockout = ko
    enc.set_ee_pos(obs['ee_pos'])
    enc.set_gripper_states(obs['gripper_states'])
    try:
        with torch.no_grad():
            enc.prompt(with_prompt_ee(prompt))
            out, _ = enc(dict(obs))
    finally:
        enc.ksp11_knockout = 'none'
        enc.set_ee_pos(None)
        enc.set_gripper_states(None)
    return out


def _train_step(pol, batch, seed=3):
    """One log-step compute_loss in training mode -> (loss, the last log record, the _servo14 output, kf)."""
    enc = pol.obs_encoder
    pol.train()
    pol.ksp_step.fill_(50)
    pol._ksp_step_host = None
    recs = []
    pol._log = recs.append
    seen = {}
    bound = '_servo14' in enc.__dict__                           # an instance-bound reference (M12_SERVO14_SRC)
    o14 = enc._servo14
    enc._servo14 = lambda res, kf, **k: seen.update(kf=kf, out=o14(res, kf, **k)) or seen['out']
    try:
        torch.manual_seed(seed)
        loss = pol.compute_loss(batch)
    finally:
        if bound:
            enc._servo14 = o14
        else:
            del enc._servo14
    return loss, [r for r in recs if 'l_diff' in r][-1], seen.get('out'), seen.get('kf')


def test_v15_defaults_are_m12_bit_for_bit(tmp_path):
    """brief M13 (a): where_cond off / servo_shift on / servo_dir goal (absent, and pinned explicitly) on the v14 screen's
    learned_aux switches with label rows and a non-zero head = M12's v14 exactly: against an identical encoder running
    M12's own _servo14 / _servo14_diag / _servo14_point_diag / _servo14_oracle (M12_SERVO14_SRC) -> the training loss,
    EVERY parameter gradient and every log-record key / value (the wall-clock keys aside; no where_* / servo_delta_zero_frac
    key) equal; predict_action's actions and every trace key (no ksp11_where_*: the trace target included) equal; the
    direct eval cond torch.equal; no where module; the state dict and the global RNG stream after construction equal."""
    cfg, P = _v14aux(tmp_path)
    runs = []
    for ref, extra in ((True, {}), (False, {}), (False, dict(C11.V15_DEFAULTS))):
        enc = build(KSP11ObsEncoder, dict(cfg, **extra))
        rng = torch.get_rng_state()
        assert not enc.where_on and enc.servo_shift_on and enc.servo_dir == 'goal' and enc.ksp11_slow.where is None
        if ref:
            _m12_bind(enc)
        pol = _policy(enc, dict(total_train_steps=100))
        _set_head14(enc.ksp11_slow.servo14, theta=0.2)
        loss, rec, _, _ = _train_step(pol, _batch14_labels(P, shift_x=0.5))
        loss.backward()
        grads = {n: (None if p.grad is None else p.grad.detach().clone()) for n, p in pol.named_parameters()}
        pol.eval()
        enc.current_world_img = worlds(B, 1).float() / 255.0
        prompt, obs = _small_ee(*inputs())
        with torch.inference_mode():
            pol.prompt(prompt)
            torch.manual_seed(0)
            act = pol.predict_action(dict(obs))['action']
        tr = dict(enc.trace)
        runs.append(dict(loss=loss.detach(), rec=rec, grads=grads, act=act, tr=tr, rng=rng,
                         cond=_direct_cond(enc, prompt, obs), sd=pol.state_dict()))
    a = runs[0]
    assert not [k for k in a['rec'] if k.startswith('where_') or k == 'servo_delta_zero_frac']
    assert set(TR.V14_LOG_KEYS) <= set(a['rec']) and set(TR.V14_ORACLE_LOG_KEYS) <= set(a['rec'])
    assert not [k for k in a['tr'] if k.startswith('ksp11_where_')] and float(a['rec']['l_servo']) > 0
    for b in runs[1:]:
        assert torch.equal(a['loss'], b['loss']) and torch.equal(a['act'], b['act']) and torch.equal(a['cond'], b['cond'])
        assert torch.equal(a['rng'], b['rng'])
        ka = {k for k in a['rec'] if not _timing(k)}
        assert ka == {k for k in b['rec'] if not _timing(k)}
        bad = [k for k in ka if not _same(a['rec'][k], b['rec'][k])]
        assert not bad, bad
        assert list(a['grads']) == list(b['grads'])
        for n in a['grads']:
            ga, gb = a['grads'][n], b['grads'][n]
            assert (ga is None) == (gb is None) and (ga is None or torch.equal(ga, gb)), n
        assert set(a['tr']) == set(b['tr'])
        for k in a['tr']:
            assert _same(a['tr'][k], b['tr'][k]), k
        assert list(a['sd']) == list(b['sd']) and all(_sd_eq(a['sd'][k], b['sd'][k]) for k in a['sd'])
    assert float(runs[0]['grads']['obs_encoder.ksp11_slow.corr.adapter.ffn.fc2.weight'].abs().max()) > 0


def test_v15_where_cond_on_servo_shift_off(tmp_path):
    """brief M13 (b), screen A (where_cond on, servo_shift off; learned_aux, servo_apply input): no servo14 module, the
    where Linear (10 -> sum(cond_layout()) = 36 D, weight and bias 0, no global draw) the only new state (the warm start
    accepts the two keys); the U-Net input equals the un-shifted x_t exactly on every call; the init cond and the step-0
    loss equal where_cond off's exactly (zero projection); no l_servo* key, no head key (V14_HEAD_LOG_KEYS), the
    head-free v14 keys (servo_shift_rms 0) and V15_LOG_KEYS (where_W_norm / where_inj_rms 0 at init) present, the label
    keys (where_delta_err / where_oracle_rows against a numpy recomputation, the M12 oracle keys with g := 1) only with
    label rows; the gradient reaches W, every parameter is reached (DDP); after one optimiser step the cond moves, the
    'where' knockout returns exactly the where_cond off cond of the same weights, the 'servo' knockout raises."""
    from ksp11.warmstart import check_ksp11_keys
    cfg, P = _v14aux(tmp_path, **V15_A)
    cfg_off = dict(cfg, where_cond='off')
    pa_enc = build(KSP11ObsEncoder, cfg)
    rng_a = torch.get_rng_state()
    off_enc = build(KSP11ObsEncoder, cfg_off)
    assert torch.equal(rng_a, torch.get_rng_state())                      # the projection draws nothing
    for e, on in ((pa_enc, True), (off_enc, False)):
        assert e.servo14_on and not e.servo_shift_on and e.ksp11_slow.servo14 is None and e.where_on == on
    w = pa_enc.ksp11_slow.where
    lay = pa_enc.cond_layout()
    assert isinstance(w, nn.Linear) and (w.in_features, w.out_features) == (WHERE_DIM, sum(lay.values())) == (10, 36 * D)
    assert float(w.weight.abs().max()) == 0.0 and float(w.bias.abs().max()) == 0.0 and off_enc.ksp11_slow.where is None
    torch.manual_seed(0)                                                  # the U-Net is drawn from the global RNG
    pol = _policy(pa_enc, dict(total_train_steps=100, servo_weight=0.0))
    torch.manual_seed(0)
    pol_off = _policy(off_enc, dict(total_train_steps=100, servo_weight=0.0))
    sa, so = pol.state_dict(), pol_off.state_dict()
    assert set(sa) == set(so) | WHERE_KEYS and not [k for k in sa if '.servo14.' in k]
    assert all(_sd_eq(sa[k], so[k]) for k in so)
    keys = pol.load_state_dict(so, strict=False)
    assert set(keys.missing_keys) == WHERE_KEYS and not keys.unexpected_keys
    check_ksp11_keys(keys.missing_keys, [], [], 'fixed')
    prompt, obs = _small_ee(*inputs())
    assert torch.equal(_direct_cond(pa_enc, prompt, obs), _direct_cond(off_enc, prompt, obs))     # W = 0, b = 0
    # the U-Net input is x_t exactly (before / after the servo pre-hook), the step-0 loss = where_cond off's. The two
    # compared calls must be in the same runtime state (executor, F15 §1a: a policy's first training call differs from
    # its later ones - the slow stream is forked on it and the frozen backbone's mode settles): one warm-up call each,
    # then both slow streams re-forked from _train_step's seed
    _train_step(pol, _batch14_labels(P, b=6, shift_x=0.5, grip_open=True))
    _train_step(pol_off, _batch14_labels(P, b=6, shift_x=0.5, grip_open=True))
    pa_enc._slow_rng_state = off_enc._slow_rng_state = None
    before, after = [], []
    h0 = pol.model.register_forward_pre_hook(lambda m, a, k: before.append((a[0] if a else k['sample']).detach().clone()),
                                             with_kwargs=True, prepend=True)
    h1 = pol.model.register_forward_pre_hook(lambda m, a, k: after.append((a[0] if a else k['sample']).detach().clone()),
                                             with_kwargs=True)
    batch = _batch14_labels(P, b=6, shift_x=0.5, grip_open=True)
    loss, rec, out, kf = _train_step(pol, batch)
    h0.remove()
    h1.remove()
    assert before and len(before) == len(after) and all(torch.equal(x, y) for x, y in zip(before, after))
    loss_off, rec_off, _, _ = _train_step(pol_off, _batch14_labels(P, b=6, shift_x=0.5, grip_open=True))
    assert torch.equal(loss, loss_off) and rec['l_diff'] == rec_off['l_diff']
    assert not {'l_servo', 'l_servo_zero', 'l_servo_const'} & set(rec) and not set(TR.V14_HEAD_LOG_KEYS) & set(rec)
    assert set(TR.V14_LOG_KEYS) - set(TR.V14_HEAD_LOG_KEYS) <= set(rec) and set(TR.V14_ORACLE_LOG_KEYS) <= set(rec)
    assert rec['servo_shift_rms'] == 0.0 and rec['servo_eps_rms'] is None and rec['servo_valid_frac'] > 0
    assert set(TR.V15_LOG_KEYS) <= set(rec) and set(TR.V15_ORACLE_LOG_KEYS) <= set(rec)
    assert not set(TR.V15_LOG_KEYS) & set(rec_off) and 'servo_delta_zero_frac' not in rec
    assert rec['where_W_norm'] == 0.0 and rec['where_inj_rms'] == 0.0 and rec['where_cond_rms'] > 0
    assert abs(float(loss) - (rec['l_diff'] + rec['corr_weight'] * rec['l_corr'])) < 1e-4
    for r in KF.SERVO_POINT_RULES:                                        # g := 1: the unit directions' cosines
        c = rec[f'servo_cos_far_{r}']
        assert c is None or -1.0 - 1e-6 <= c <= 1.0 + 1e-6, r
    # the where diagnostics by hand: the grasp (object 0) of every row, its label pixel back-projected at P_a's height
    v = out['valid'].cpu().numpy()
    X, Pa = out['X'].detach().double().cpu().numpy(), out['P_a'].detach().double().cpu().numpy()
    ee = batch['obs']['ee_pos'][:, -1].double().numpy()
    dl = np.where(v[:, None], X - Pa, 0.0)[:, :2]
    dn = np.linalg.norm(dl, axis=1)
    assert v.any() and rec['where_valid_frac'] == pytest.approx(float(v.mean()), abs=1e-6)
    assert rec['where_delta_mean'] == pytest.approx(float(dn[v].mean()), abs=1e-6)
    assert rec['where_delta_big_frac'] == pytest.approx(float((dn[v] > KF.WHERE_BIG).mean()), abs=1e-6)
    a_e, cand = out['active'].cpu().numpy(), np.asarray(out['cand'], np.int64)
    assert (a_e >= 0).all() and (np.asarray(kf['corr']['obj'], np.int64)[a_e] == 0).all()
    lp = batch['ksp11_corr_px'][:, 0].double().numpy()
    xn, _ = SP.ee_coords(lp, 224, src=SP.LABEL_FRAME, crop_size=pa_enc.corr_crop, model=pa_enc.corr_model_px)
    pxo = SP.corr_to_px(xn, 224, crop_size=pa_enc.corr_crop, src=pa_enc.corr_camera_size, model=pa_enc.corr_model_px)
    Xo, oko = SP.backproject_plane(pxo, np.asarray(kf['cand_pt'], np.float64)[cand[a_e], 2], P, ref=ee)
    err = np.linalg.norm(dl - (Xo - Pa)[:, :2], axis=1)[v & oko]
    assert (v & oko).any() and rec['where_delta_err'] == pytest.approx(float(np.median(err)), abs=1e-6)
    assert rec['where_oracle_rows'] == int(v.sum())
    # the gradient reaches W (and every parameter: DDP); one step moves the cond
    opt = pol.get_optimizer(lr=1e-2, weight_decay=0.0, betas=[0.9, 0.999])
    opt.zero_grad()
    loss.backward()
    names = [n for n, p in pol.named_parameters() if p.requires_grad and p.grad is None]
    assert not names, names[:10]
    assert float(w.weight.grad.abs().max()) > 0 and float(w.bias.grad.abs().max()) > 0
    opt.step()
    assert float(w.weight.abs().max()) > 0
    moved = _direct_cond(pa_enc, prompt, obs)
    ref = build(KSP11ObsEncoder, cfg_off)                                 # where_cond off with A's (stepped) weights
    ks = ref.load_state_dict({k: v_ for k, v_ in pa_enc.state_dict().items() if '.where.' not in k}, strict=False)
    assert not ks.missing_keys and not ks.unexpected_keys
    base = _direct_cond(ref, prompt, obs)
    assert not torch.equal(moved, base) and torch.equal(_direct_cond(pa_enc, prompt, obs, ko='where'), base)
    with pytest.raises(ValueError, match='nothing to knock out'):
        _direct_cond(pa_enc, prompt, obs, ko='servo')
    with pytest.raises(ValueError, match="'where' needs a where_cond on"):
        _direct_cond(ref, prompt, obs, ko='where')
    # without the label rows: no label key (the rest unchanged); a log step's record after the step: W moved
    _, rec2, _, _ = _train_step(pol, _batch14_labels(P, b=6, shift_x=0.5, grip_open=True, labels=False))
    assert set(TR.V15_LOG_KEYS) <= set(rec2) and not set(TR.V15_ORACLE_LOG_KEYS) & set(rec2)
    assert not set(TR.V14_ORACLE_LOG_KEYS) & set(rec2) and rec2['where_W_norm'] > 0 and rec2['where_inj_rms'] > 0
    assert pa_enc._servo_shift is None and pa_enc._servo_out is None and pa_enc._act_scale is None
    with pytest.raises(ValueError, match='servo_lr_scale'):
        _policy(build(KSP11ObsEncoder, cfg), dict(total_train_steps=100, servo_lr_scale=20.0))


def test_v15_servo_dir_delta(tmp_path):
    """brief M13 (c), screen B (where_cond on, servo_dir delta, servo_weight 0): the head reads phi (B, 6) (fc1 6 -> 32);
    predict_action's shift = g (X - P_a)_xy's bounded unit (servo_features_v14_np(origin=P_a)) on the rows with a
    relocation, parallel to (X - P_a)_xy (goal: to (X - ee)_xy); the policy refuses servo_weight > 0; at step 0 the loss
    equals screen A's exactly (no L_servo term: servo_weight 0, s = 0, the zero projection), l_servo / l_servo_zero are
    logged, loss = l_diff + corr; servo_delta_zero_frac logged; L_diff alone reaches fc2; with a non-zero head the
    configured rule's far cosine still equals servo_cos_far."""
    cfg, P = _v14aux(tmp_path, **V15_B)
    with pytest.raises(ValueError, match='servo_dir delta needs train servo_weight 0'):
        _policy(build(KSP11ObsEncoder, cfg), dict(total_train_steps=100))
    enc = build(KSP11ObsEncoder, cfg)
    h = enc.ksp11_slow.servo14
    assert enc.servo_dir == 'delta' and enc.servo_shift_on and h.fc1.in_features == SERVO15_PHI_DIM == 6
    torch.manual_seed(0)                                                  # the U-Net is drawn from the global RNG
    pol = _policy(enc, dict(total_train_steps=100, servo_weight=0.0))
    enc_a = build(KSP11ObsEncoder, _v14aux(tmp_path, **V15_A)[0])
    torch.manual_seed(0)
    pa = _policy(enc_a, dict(total_train_steps=100, servo_weight=0.0))
    batch_kw = dict(b=6, shift_x=0.5, grip_open=True)
    # the same runtime state for the two compared calls (see test_v15_where_cond_on_servo_shift_off): one warm-up call
    # each, then both slow streams re-forked from _train_step's seed
    _train_step(pol, _batch14_labels(P, **batch_kw))
    _train_step(pa, _batch14_labels(P, **batch_kw))
    enc._slow_rng_state = enc_a._slow_rng_state = None
    loss, rec, out, _ = _train_step(pol, _batch14_labels(P, **batch_kw))
    loss_a, rec_a, _, _ = _train_step(pa, _batch14_labels(P, **batch_kw))
    assert tuple(out['phi'].shape) == (6, SERVO15_PHI_DIM)
    assert torch.equal(loss, loss_a) and rec['l_diff'] == rec_a['l_diff']
    assert {'l_servo', 'l_servo_zero', 'servo_weight', 'servo_delta_zero_frac'} <= set(rec) and rec['servo_weight'] == 0.0
    assert abs(rec['l_servo'] - rec['l_servo_zero']) < 1e-6                              # s = 0 at init
    assert abs(rec['loss'] - (rec['l_diff'] + rec['corr_weight'] * rec['l_corr'])) < 1e-5
    assert set(TR.V14_LOG_KEYS) <= set(rec) and set(TR.V15_LOG_KEYS) <= set(rec)
    assert 0.0 <= rec['servo_delta_zero_frac'] <= 1.0
    pol.zero_grad()
    loss.backward()
    assert float(h.fc2.weight.grad.abs().max()) > 0                                      # the gain from L_diff alone
    # predict_action: the direction is the relocation
    for sdir in ('delta', 'goal'):
        e = enc if sdir == 'delta' else build(KSP11ObsEncoder, dict(cfg, servo_dir='goal'))
        p = pol if sdir == 'delta' else _policy(e, dict(total_train_steps=100, servo_weight=0.0))
        _set_head14(e.ksp11_slow.servo14, theta=0.0)
        trs, kf = _servo_trace14(e, p, *_small_ee(*inputs()), kos=('none',))
        tr = trs['none']
        _, obs = _small_ee(*inputs())
        ee = obs['ee_pos'][:, -1].double().numpy()
        v, act = np.asarray(tr['ksp11_servo_valid'], bool), np.asarray(tr['ksp11_servo_active'])
        assert v.any() and (act >= 0).all()
        X = np.asarray(tr['ksp11_servo_target'], np.float64)                         # NaN on invalid rows
        Pa = np.asarray(kf['cand_pt'], np.float64)[act]
        origin = Pa if sdir == 'delta' else None
        phi, u, _, _ = KF.servo_features_v14_np(X, ee, np.zeros(B), v, origin=origin)
        ok = KF.servo_delta_np(X, Pa, v)[2] if sdir == 'delta' else v
        s = np.asarray(tr['ksp11_servo_shift'], np.float64)
        want = KF.servo_shift_v14_np(tr['ksp11_servo_g'], u, None, ok, 'xy', 10)
        assert np.allclose(tr['ksp11_servo_u'], u, atol=1e-4) and np.allclose(s, want, atol=1e-4)
        ref = (X - Pa)[:, :2] if sdir == 'delta' else (X - ee)[:, :2]
        cross = s[:, 0] * ref[:, 1] - s[:, 1] * ref[:, 0]
        assert ok.any() and np.abs(s[ok, :2]).sum() > 0 and np.allclose(cross[ok], 0.0, atol=1e-6), sdir
        if sdir == 'delta':
            assert phi.shape == (B, 6) and np.allclose(phi[v, 5], np.minimum(np.linalg.norm(ref[v], axis=1), 0.6),
                                                       atol=1e-6)
            assert np.allclose(np.asarray(tr['ksp11_where_delta'])[v], ref[v], atol=1e-5)   # the cond sees this delta
    # a non-zero head on a log step: the configured rule's far cosine = servo_cos_far under delta too
    _set_head14(h, theta=0.1)
    _, rec3, _, _ = _train_step(pol, _batch14_labels(P, **batch_kw))
    assert rec3['servo_cos_far'] is not None
    assert rec3['servo_cos_far_soft'] == pytest.approx(rec3['servo_cos_far'], abs=1e-6)


def test_v15_corr_knockout_gives_a_zero_relocation_and_the_trace_keys(tmp_path):
    """brief M13 (d): under where_cond on the trace carries ksp11_where_delta (B, 2) (m; = (X - P_a)_xy of the trace's
    target and cand_pt[a]) and ksp11_where_valid (B,); the 'corr' knockout (X := P_a) gives exactly Δ = 0 on every
    valid row (and moves the cond: d = P_a - ee only); summarize_trace11 / trace_summary11 carry them; servo_shift off has
    no ksp11_servo_g."""
    cfg, _ = _v14aux(tmp_path, **V15_A)
    enc = build(KSP11ObsEncoder, cfg)
    pol = _policy(enc, dict(total_train_steps=100, servo_weight=0.0))
    with torch.no_grad():
        enc.ksp11_slow.where.weight.copy_(0.1 * torch.randn(enc.ksp11_slow.where.weight.shape,
                                                            generator=torch.Generator().manual_seed(4)))
    trs, kf = _servo_trace14(enc, pol, *_small_ee(*inputs()), kos=('none', 'corr'))
    for ko, tr in trs.items():
        assert set(TR.V15_TRACE_KEYS) <= set(tr) and 'ksp11_servo_g' not in tr, ko
        assert np.asarray(tr['ksp11_where_delta']).shape == (B, 2) and np.asarray(tr['ksp11_where_valid']).shape == (B,)
        assert np.array_equal(tr['ksp11_where_valid'], tr['ksp11_servo_valid'])
        assert not np.asarray(tr['ksp11_servo_shift']).any()
    tn, tc = trs['none'], trs['corr']
    v = np.asarray(tc['ksp11_where_valid'], bool)
    assert v.all() and np.array_equal(np.asarray(tc['ksp11_where_delta'])[v], np.zeros((int(v.sum()), 2), np.float32))
    act, vn = np.asarray(tn['ksp11_servo_active']), np.asarray(tn['ksp11_where_valid'], bool)
    assert (act >= 0).all() and vn.any()
    want = (np.asarray(tn['ksp11_servo_target'], np.float64) - np.asarray(kf['cand_pt'], np.float64)[act])[:, :2]
    assert np.allclose(np.asarray(tn['ksp11_where_delta'])[vn], want[vn], atol=1e-5) and np.abs(want[vn]).max() > 1e-3
    assert np.isnan(np.asarray(tn['ksp11_where_delta'])[~vn]).all()
    b0 = int(np.flatnonzero(vn)[0])
    arr = TR.summarize_trace11([0], [tn], b0)
    assert arr['where_delta'].shape == (1, 2) and arr['where_valid'].tolist() == [True]
    s = TR.trace_summary11(arr)
    assert s['where_valid_frac'] == 1.0 and s['where_delta_mean'] == pytest.approx(float(np.linalg.norm(want[b0])),
                                                                                    abs=1e-5)
    prompt, obs = _small_ee(*inputs())
    assert not torch.equal(_direct_cond(enc, prompt, obs), _direct_cond(enc, prompt, obs, ko='corr'))


# ------------------------------------------------------------------- v17 ee_frame anchor / servo_point p2p (brief M15)
from ksp11.matcher import p2p_q  # noqa: E402
from ksp11.policy import EE_KEY  # noqa: E402

# M13's read() (5c35aed, verbatim; only super().read -> KSP10ObsEncoder.read(self, ...): the code is exec'd outside the
# class body) - the reference of the brief-M15 split into _parent_read / _slow_pre / _slow_post
M13_READ_SRC = r'''
def read(self, receding: dict, comp: dict, *, mask: Optional[torch.Tensor] = None, need_weights: bool = False,
         average_attn_weights: bool = False, use_ema: bool = False, world=None, world_prev=None, has_prev=None):
    # v11.2 Part B: the rows whose agentview tokens the tokenizer hook zeroes inside the parent's read (None: no
    # dropout this call; nothing drawn)
    drop = self._draw_obs_dropout(receding)
    self._obs_drop_mask, self._obs_drop_hits = drop, 0
    try:
        out, meta, loc = KSP10ObsEncoder.read(self, receding, comp, mask=mask, need_weights=need_weights,
                                      average_attn_weights=average_attn_weights, use_ema=use_ema, world=world,
                                      world_prev=world_prev, has_prev=has_prev)
    finally:
        self._obs_drop_mask = None
    if drop is not None:                      # the hook must have rewritten exactly the one tokenizer call: a
        if self._obs_drop_hits != 1:          # dropout that silently did not happen is an error   # FABLE-REVIEW
            raise RuntimeError(f'ksp11 obs_dropout: the tokenizer output was rewritten {self._obs_drop_hits} times '
                               'in this read (expected 1: is the forward hook installed?)')
        self._obs_drop_diag = dict(obs_dropout_frac=float(drop.float().mean()) if drop.numel() else 0.0)
    if not self.slow:
        return out, meta, loc
    kf = comp['kf']
    p_t = None
    if loc is not None and loc.get('p_t_used') is not None:
        p_t = torch.as_tensor(np.asarray(loc['p_t_used'], np.float64), device=out.device, dtype=torch.float32)
    log_now = (not self.training) or bool(getattr(self, '_ksp11_log_step', True))
    want = bool(need_weights or log_now)
    # v11.2 Part A: the end effector of every current row (deterministic: labels / camera, no random number); v13:
    # whenever the offset readout or the servo reads it
    ee = self._ee_point(int(out.shape[0]), out.device) if self.need_e else None
    with self._slow_rng(out.device):
        cur = dict(A=self._phi(receding[self.world_key][:, -1], self.world_key, is_prompt=False),
                   W=(self._phi(receding[self.wrist_key][:, -1], self.wrist_key, is_prompt=False)
                      if self.wrist_on else None))
        cur_corr = self._corr_current(receding, kf) if self.corr_on else None
        res = self.ksp11_slow(kf, cur, p_t, want_weights=want, timer=self._timed, cur_corr=cur_corr, ee=ee)
    res['ee'] = ee
    if self.corr_aux and self._corr_rows is not None:
        self._corr_aux(kf, res)
    ko = getattr(self, 'ksp11_knockout', 'none')    # EXEC-FIX (Fable 90a2a23 item 4b): eval-only slot knockout
    if ko not in KNOCKOUTS:                          # v12: an unknown value is an error (was ignored)  # FABLE-REVIEW
        raise ValueError(f'ksp11_knockout must be one of {KNOCKOUTS}, got {ko!r}')
    if ko == 'servo' and not self.servo_on:
        raise ValueError("ksp11_knockout 'servo' needs a servo_residual on checkpoint")
    if ko == 'corr' and not self.servo14_on:          # v14: the target point without the correspondence
        raise ValueError("ksp11_knockout 'corr' needs a servo_version v14 checkpoint (the metric servo's target point)")
    if ko == 'servo' and not self.servo_shift_on:     # v15: no gain head, the shift is 0 already
        raise ValueError("ksp11_knockout 'servo': servo_shift off: nothing to knock out (no gain head, the U-Net input "
                         'is never shifted)')
    if ko == 'where' and not self.where_on:           # v15: the where projection on the U-Net cond
        raise ValueError("ksp11_knockout 'where' needs a where_cond on checkpoint (the where projection of the U-Net "
                         'global cond)')
    if self.gate_mode == 'v12' and self._gate_loss_on:          # v12 Part B: the auxiliary gate target
        self._gate_target(kf, p_t, log_now)
    if self.servo_on:                                           # v12 Part D: phi and the shift W phi
        res['servo'] = self._servo(res, p_t, zero=ko == 'servo', log_now=log_now, kf=kf, corr_ko=ko == 'corr')
    Z, R = res['Z'], res['R']
    if ko in ('Z', 'both'):
        Z = torch.zeros_like(Z)
    if ko in ('R', 'both'):
        R = torch.zeros_like(R)
    out = torch.cat([out, Z.reshape(Z.shape[0], -1).to(out.dtype), R.reshape(R.shape[0], -1).to(out.dtype)], 1)
    if self.where_on:                             # v15: the where conditioning, after the concat and the knockouts
        out = self._where_inject(out, res['servo'], kf, knocked=ko == 'where', log_now=log_now)
    if log_now:                                   # flat ksp11_* keys in meta (and in the eval trace)
        tr = self._slow_trace(kf, res)
        meta.update(tr)
        if self.training:
            self._slow_diag = self._slow_diag_from(kf, tr)
    return out, meta, loc

'''
V17 = dict(where_cond='off', servo_shift='off', ee_frame='anchor', servo_z_at='event')    # ksp11_chain_aux_v17 (+ rule)


def _m13_read_bind(enc):
    """Bind M13's read (M13_READ_SRC, executed in ksp11.policy's namespace) onto enc. The one added line hands the
    running read's prompt side to the p2p diagnostics (brief M15's _slow_pre does it around _servo; M13's read predates
    the p2p rule, whose servo_cos_far_p2p / servo_pt_err_p2p keys the shared diagnostics now compute for every v14
    config) - it changes no tensor."""
    import __future__
    import types
    import ksp11.policy as PM
    ns = dict(vars(PM))
    src = M13_READ_SRC.replace("    if self.servo_on:", "    self._p2p_kf, self._p2p_cache = kf, None\n    if self.servo_on:", 1)
    assert src != M13_READ_SRC
    exec(compile(src, 'policy.py@5c35aed', 'exec', flags=__future__.annotations.compiler_flag,
                 dont_inherit=True), ns)
    enc.read = types.MethodType(ns['read'], enc)
    return enc


def _tok_spy(enc):
    """A forward pre-hook on BPP's tokenizer recording the receding ee_pos it is called with -> (list, handle)."""
    seen = []

    def hook(module, args):
        if args and isinstance(args[0], dict) and EE_KEY in args[0]:
            seen.append(args[0][EE_KEY].detach().clone())
    return seen, enc.obs_encoder.register_forward_pre_hook(hook)


@pytest.mark.parametrize('which', ['chain', 'v14aux', 'v15A'])
def test_v17_defaults_are_m13_bit_for_bit(tmp_path, which):
    """brief M15 (b): ee_frame absolute (absent, and the three V17 keys pinned at their defaults) = M13 exactly - against
    an identical encoder running M13's own read() (M13_READ_SRC): the training loss, EVERY parameter gradient, every
    log-record key / value (the wall-clock keys aside; no ee_frame_* key), predict_action's actions, every trace key (no
    V17_TRACE_KEYS) and the direct eval cond torch.equal; no ksp11_* state change; the global RNG stream after
    construction equal - on the ksp11_chain defaults, the v14 screen's learned_aux switches (servo_point soft, a non-zero
    head, label rows) and v15 A (where_cond on, servo_shift off)."""
    if which == 'chain':
        cfg, P = {}, None
    else:
        cfg, P = _v14aux(tmp_path, **(V15_A if which == 'v15A' else {}))
    runs = []
    for ref, extra in ((True, {}), (False, {}), (False, dict(C11.V17_DEFAULTS))):
        enc = build(KSP11ObsEncoder, dict(cfg, **extra))
        rng = torch.get_rng_state()
        assert not enc.ee_frame_on and enc._loc_memo is None
        if ref:
            _m13_read_bind(enc)
        pol = _policy(enc, dict(total_train_steps=100, servo_weight=0.0 if which == 'v15A' else 1.0))
        if which == 'v14aux':
            _set_head14(enc.ksp11_slow.servo14, theta=0.2)
        if which == 'v15A':
            with torch.no_grad():
                enc.ksp11_slow.where.weight.copy_(0.1 * torch.randn(enc.ksp11_slow.where.weight.shape,
                                                                    generator=torch.Generator().manual_seed(4)))
        if which == 'chain':
            pol.train()
            pol.ksp_step.fill_(50)
            pol._ksp_step_host = None
            recs = []
            pol._log = recs.append
            torch.manual_seed(3)
            loss = pol.compute_loss(_batch(src_in_block=False))
            rec = [r for r in recs if 'l_diff' in r][-1]
            prompt, obs = inputs()
        else:
            loss, rec, _, _ = _train_step(pol, _batch14_labels(P, shift_x=0.5))
            prompt, obs = _small_ee(*inputs())
        loss.backward()
        grads = {n: (None if p.grad is None else p.grad.detach().clone()) for n, p in pol.named_parameters()}
        pol.eval()
        enc.current_world_img = worlds(B, 1).float() / 255.0
        with torch.inference_mode():
            pol.prompt(prompt)
            torch.manual_seed(0)
            act = pol.predict_action(dict(obs))['action']
        tr = dict(enc.trace)
        cond = _direct_cond(enc, prompt, obs) if which != 'chain' else None
        runs.append(dict(loss=loss.detach(), rec=rec, grads=grads, act=act, tr=tr, rng=rng, cond=cond,
                         sd=pol.state_dict()))
    a = runs[0]
    assert not [k for k in a['rec'] if k.startswith('ee_frame_')] and not set(TR.V17_TRACE_KEYS) & set(a['tr'])
    for b in runs[1:]:
        assert torch.equal(a['loss'], b['loss']) and torch.equal(a['act'], b['act']) and torch.equal(a['rng'], b['rng'])
        assert (a['cond'] is None and b['cond'] is None) or torch.equal(a['cond'], b['cond'])
        ka = {k for k in a['rec'] if not _timing(k)}
        assert ka == {k for k in b['rec'] if not _timing(k)}
        bad = [k for k in ka if not _same(a['rec'][k], b['rec'][k])]
        assert not bad, bad
        assert list(a['grads']) == list(b['grads'])
        for n in a['grads']:
            ga, gb = a['grads'][n], b['grads'][n]
            assert (ga is None) == (gb is None) and (ga is None or torch.equal(ga, gb)), n
        assert set(a['tr']) == set(b['tr'])
        for k in a['tr']:
            assert _same(a['tr'][k], b['tr'][k]), k
        assert list(a['sd']) == list(b['sd']) and all(_sd_eq(a['sd'][k], b['sd'][k]) for k in a['sd'])


def _anchor_pair(tmp_path, rule='soft', **extra):
    """(anchor encoder, absolute twin) on the v17 switches (learned_aux, servo_apply input, servo_shift off), identical
    weights (v17 adds no parameter), each in a policy whose ee_pos normaliser is x -> 0.5 x + 0.1."""
    cfg, P = _v14aux(tmp_path, servo_point=rule, **V17, **extra)
    out = []
    for frame in ('anchor', 'absolute'):
        enc = build(KSP11ObsEncoder, dict(cfg, ee_frame=frame))
        pol = _policy(enc, dict(total_train_steps=100, servo_weight=0.0), norm=False)
        pol.set_normalizer(_scaled_ee_normalizer())
        out.append((pol, enc))
    (pa, ea), (pb, eb) = out
    sa, sb = pa.state_dict(), pb.state_dict()
    assert list(sa) == list(sb) and all(_sd_eq(sa[k], sb[k]) for k in sa)
    return out, P


def test_v17_anchor_frame_edit_memo_knockout_and_trace(tmp_path, monkeypatch):
    """brief M15 (a), (c), (e) on predict_action (eval): the tokenizer sees receding ee_pos = N(ee) + 0.5 (P_a - X_a)_xy
    on the rows with a valid anchor (every obs step the same shift, z untouched; = keyframes.ee_frame_edit_np of the
    trace's X_a / P_a) and N(ee) bit for bit elsewhere; ksp10's _localize runs ONCE per read (counted on the class) and
    the localisation (every non-ksp11 trace key) equals the absolute twin's; the 'ee_frame' knockout restores the raw
    token and gives exactly the absolute twin's actions and cond; 'ee_frame' on the absolute twin raises; the trace
    carries V17_TRACE_KEYS (shape / kind / applied flag), the absolute twin none; _ee_scale is cleared after the call."""
    (pa, ea), (pb, eb) = _anchor_pair(tmp_path)[0]
    calls = []
    orig = KSP10ObsEncoder._localize

    def counted(self, *a, **k):
        calls.append(self)
        return orig(self, *a, **k)
    monkeypatch.setattr(KSP10ObsEncoder, '_localize', counted)
    prompt, obs = _small_ee(*inputs())
    obs['ee_pos'][..., 0] += 0.05                                   # relocate the current end effectors a little
    res = {}
    for name, pol, enc, ko in (('anchor', pa, ea, 'none'), ('ko', pa, ea, 'ee_frame'), ('abs', pb, eb, 'none')):
        seen, h = _tok_spy(enc)
        pol.eval()
        enc.current_world_img = worlds(B, 1).float() / 255.0
        enc.ksp11_knockout = ko
        try:
            with torch.inference_mode():
                pol.prompt(prompt)
                calls.clear()
                seen.clear()
                torch.manual_seed(0)
                act = pol.predict_action(dict(obs))['action']
        finally:
            h.remove()
            enc.ksp11_knockout = 'none'
        assert [c for c in calls if c is enc] == [enc], name                     # (c) the localiser ran once
        assert len(seen) == 1, name                                               # one tokenizer call
        assert enc._ee_scale is None and enc._loc_memo is None
        res[name] = dict(act=act, tok=seen[-1], tr=dict(enc.trace), cond=_direct_cond(enc, prompt, obs, ko=ko))
    N = 0.5 * obs['ee_pos'].double() + 0.1                                       # the normalised receding ee_pos
    tr = res['anchor']['tr']
    assert set(TR.V17_TRACE_KEYS) <= set(tr) and not set(TR.V17_TRACE_KEYS) & set(res['abs']['tr'])
    v = np.asarray(tr['ksp11_ee_frame_valid'], bool)
    X, Pa = np.asarray(tr['ksp11_anchor_X'], np.float64), np.asarray(tr['ksp11_anchor_P'], np.float64)
    assert v.shape == (B,) and X.shape == Pa.shape == (B, 3) and v.any() and bool(tr['ksp11_ee_frame_applied'])
    assert np.array_equal(v, np.asarray(tr['ksp11_servo_valid'], bool)) and np.isnan(X[~v]).all()
    act_i = np.asarray(tr['ksp11_servo_active'])
    kinds = np.asarray(tr['ksp11_kind'])
    assert np.array_equal(np.asarray(tr['ksp11_anchor_kind']), np.where(act_i >= 0, kinds[np.maximum(act_i, 0)], -1))
    sh = np.asarray(tr['ksp11_ee_frame_shift'], np.float64)
    assert sh.shape == (B, 2) and np.allclose(sh[v], (Pa - X)[v][:, :2], atol=1e-6) and not sh[~v].any()
    assert np.abs(sh[v]).max() > 1e-3
    want, _ = KF.ee_frame_edit_np(N.numpy(), np.where(v[:, None], X, 0.0), np.where(v[:, None], Pa, 0.0), v,
                                  np.full(3, 0.5))
    tok = res['anchor']['tok'].double()
    assert np.allclose(tok.numpy(), want, atol=1e-6)                             # (a) the edit, every obs step
    assert torch.equal(res['anchor']['tok'][torch.as_tensor(~v)], res['abs']['tok'][torch.as_tensor(~v)])
    assert torch.equal(res['anchor']['tok'][..., 2], res['abs']['tok'][..., 2])  # z untouched
    d = (res['anchor']['tok'] - res['abs']['tok']).double()
    assert torch.allclose(d[:, 0], d[:, 1], atol=1e-6)                           # the same shift on every obs step
    # (e) the knockout: the raw token, the absolute twin's actions and cond exactly; the trace's flag
    assert torch.equal(res['ko']['tok'], res['abs']['tok']) and torch.equal(res['ko']['act'], res['abs']['act'])
    assert torch.equal(res['ko']['cond'], res['abs']['cond']) and not torch.equal(res['anchor']['cond'], res['abs']['cond'])
    assert not bool(res['ko']['tr']['ksp11_ee_frame_applied']) and not np.asarray(res['ko']['tr']['ksp11_ee_frame_shift']).any()
    # (c) the memoised localisation = the un-memoised one (the absolute twin's every non-ksp11 trace key)
    for k in res['abs']['tr']:
        if not str(k).startswith('ksp11_'):
            assert _same(res['anchor']['tr'][k], res['abs']['tr'][k]), k
    with pytest.raises(ValueError, match="'ee_frame': an ee_frame absolute checkpoint - nothing to knock out"):
        _direct_cond(eb, prompt, obs, ko='ee_frame')


def test_v17_anchor_training_step_diagnostics_and_the_gradient_switch(tmp_path):
    """brief M15 training (learned_aux, label rows, far rows): the log record carries V17_LOG_KEYS (valid fraction =
    servo_valid_frac, the mean |shift_xy| > 0) and V17_ORACLE_LOG_KEYS (ee_frame_anchor_err = the median |X_a -
    X_oracle|_xy recomputed from the label rows, oracle rows > 0), no l_servo* / where_* key, servo_shift_rms 0; the
    loss is finite and every trainable parameter is reached (DDP); ee_frame_grad off vs on: the same loss (the forward
    is identical), but on adds an L_diff path through X_a into the correspondence adapter (its gradient differs); the
    absolute twin's loss differs (the token moved); a pt_jitter config is refused at resolve; the policy refuses a
    non-zero servo_weight under anchor."""
    (pa, ea), (pb, eb) = _anchor_pair(tmp_path)[0]
    cfg, P = _v14aux(tmp_path, servo_point='soft', **V17)
    losses, ad = {}, {}
    for name, grad in (('off', 'off'), ('on', 'on')):
        enc = build(KSP11ObsEncoder, dict(cfg, ee_frame_grad=grad))
        assert enc.ee_frame_on and enc.ee_frame_grad == (grad == 'on')
        pol = _policy(enc, dict(total_train_steps=100, servo_weight=0.0, corr_weight=0.0), norm=False)
        pol.set_normalizer(_scaled_ee_normalizer())
        batch = _batch14_labels(P, shift_x=0.5)
        loss, rec, out, kf = _train_step(pol, batch)
        loss.backward()
        losses[name] = loss.detach()
        ad[name] = {n: p.grad.detach().clone() for n, p in enc.named_parameters()
                    if n.startswith('ksp11_slow.corr.adapter.') and p.grad is not None}
        assert set(TR.V17_LOG_KEYS) <= set(rec) and set(TR.V17_ORACLE_LOG_KEYS) <= set(rec)
        assert not [k for k in rec if k.startswith(('l_servo', 'where_'))] and rec['servo_shift_rms'] == 0.0
        assert rec['ee_frame_valid_frac'] == pytest.approx(rec['servo_valid_frac'], abs=1e-9) and rec['ee_frame_valid_frac'] > 0
        assert rec['ee_frame_shift_mean'] > 0 and 0.0 <= rec['ee_frame_shift_big_frac'] <= 1.0
        assert rec['ee_frame_oracle_rows'] > 0 and np.isfinite(rec['ee_frame_anchor_err'])
        # the oracle error by hand: the label pixel of the active candidate's object -> ee_coords -> corr_to_px ->
        # backproject_plane at cand_pt[a]'s height; |X_a - X_o|_xy on the valid labelled rows
        a_e = out['active'].cpu().numpy()
        cand = np.asarray(out['cand'], np.int64)
        # kf['corr']['obj'] / ['dst'] are indexed like the explicit candidates (the active index a, as _oracle_point)
        obj = np.asarray(kf['corr']['obj'], np.int64)[np.maximum(a_e, 0)]
        dst = np.asarray(kf['corr']['dst'], bool)[np.maximum(a_e, 0)]
        oi = np.clip(obj, 0, None)
        lp = np.where(dst[:, None], batch['ksp11_corr_px_dst'].double().numpy()[np.arange(B), oi],
                      batch['ksp11_corr_px'].double().numpy()[np.arange(B), oi])
        lv = np.where(dst, batch['ksp11_corr_vis_dst'].numpy()[np.arange(B), oi],
                      batch['ksp11_corr_vis'].numpy()[np.arange(B), oi]).astype(bool)
        xn, _ = SP.ee_coords(lp, 224, src=SP.LABEL_FRAME, crop_size=enc.corr_crop, model=enc.corr_model_px)
        z = np.asarray(kf['cand_pt'], np.float64)[cand[np.maximum(a_e, 0)], 2]
        pxo = SP.corr_to_px(xn, 224, crop_size=enc.corr_crop, src=enc.corr_camera_size, model=enc.corr_model_px)
        Xo, oko = SP.backproject_plane(pxo, z, P, ref=batch['obs']['ee_pos'][:, -1].double().numpy())
        known = (obj >= 0) & (obj < batch['ksp11_corr_px'].shape[1])
        vm = out['valid'].cpu().numpy() & (a_e >= 0) & known & lv & np.isfinite(xn).all(-1)
        okp = vm & oko
        err = np.linalg.norm((out['X'].detach().double().cpu().numpy() - Xo)[:, :2], axis=1)[okp]
        assert rec['ee_frame_oracle_rows'] == int(vm.sum()) and okp.any()
        assert rec['ee_frame_anchor_err'] == pytest.approx(float(np.median(err)), abs=1e-6)
        unused = [n for n, p in pol.named_parameters() if p.requires_grad and p.grad is None]
        assert not unused, unused[:5]
    assert torch.equal(losses['off'], losses['on'])
    assert ad['off'].keys() == ad['on'].keys() and ad['on']
    assert any(not torch.equal(ad['off'][n], ad['on'][n]) for n in ad['on'])
    lb, _, _, _ = _train_step(pb, _batch14_labels(P, shift_x=0.5))
    la, _, _, _ = _train_step(pa, _batch14_labels(P, shift_x=0.5))
    assert not torch.equal(la.detach(), lb.detach())
    with pytest.raises(ValueError, match='pt_jitter'):
        build(KSP11ObsEncoder, dict(cfg, pt_jitter=0.1))
    with pytest.raises(ValueError, match='ee_frame anchor'):
        _policy(build(KSP11ObsEncoder, cfg), dict(total_train_steps=100, servo_weight=1.0))


def test_v17_ee_obs_scale_is_the_normalisers_linear_coefficient(tmp_path):
    """KSP11Policy._ee_obs_scale = normalizer['ee_pos']'s per-dim coefficient (0.5 for x -> 0.5 x + 0.1; 1 for the
    identity), None (+ a warning) without a fitted field; compute_loss / predict_action hand it to the encoder for the
    call only."""
    (pa, ea), _ = _anchor_pair(tmp_path)[0]
    assert torch.allclose(pa._ee_obs_scale().cpu(), torch.full((3,), 0.5))
    cfg, _ = _v14aux(tmp_path, servo_point='soft', **V17)
    pid = _policy(build(KSP11ObsEncoder, cfg), dict(total_train_steps=100, servo_weight=0.0))
    assert torch.allclose(pid._ee_obs_scale().cpu(), torch.ones(3))
    pnone = _policy(build(KSP11ObsEncoder, cfg), dict(total_train_steps=100, servo_weight=0.0), norm=False)
    with pytest.warns(UserWarning, match='ee_frame anchor'):
        assert pnone._ee_obs_scale() is None
    seen = []
    orig = ea._ee_frame
    ea._ee_frame = lambda st, rec: seen.append(None if ea._ee_scale is None else ea._ee_scale.clone()) or orig(st, rec)
    prompt, obs = _small_ee(*inputs())
    pa.eval()
    ea.current_world_img = worlds(B, 1).float() / 255.0
    with torch.inference_mode():
        pa.prompt(prompt)
        pa.predict_action(dict(obs))
    del ea._ee_frame
    assert len(seen) == 1 and torch.allclose(seen[0].cpu(), torch.full((3,), 0.5)) and ea._ee_scale is None


def test_v17_p2p_q_matches_the_numpy_twin_with_a_finite_graph():
    """matcher.p2p_q = keyframes.p2p_q_np (random unit tokens, a -1 query -> a zero row; float32 under a bf16 autocast);
    the gradient reaches both token sets, finite, and is exactly 0 on the -1 candidate's key tokens; corr_point 'p2p' on
    it = local5 = p2p_point_np's point / mass."""
    g = torch.Generator().manual_seed(2)
    Qn = F.normalize(torch.randn(2, 196, 16, generator=g), dim=-1).requires_grad_(True)
    Kn = F.normalize(torch.randn(3, 196, 16, generator=g), dim=-1).requires_grad_(True)
    idx = torch.tensor([5, 190, -1])
    with torch.autocast(device_type='cpu', dtype=torch.bfloat16):
        q = p2p_q(Qn, Kn, idx, 0.05)
    want = KF.p2p_q_np(Qn.detach().double().numpy(), Kn.detach().double().numpy(), idx.numpy(), 0.05)
    assert q.dtype == torch.float32 and q.shape == (2, 3, 196) and np.allclose(q.detach().numpy(), want, atol=1e-5)
    x = torch.as_tensor(KF.patch_centres(14), dtype=torch.float32)
    out = corr_point(q, x, 14, 'p2p')
    o_np = KF.p2p_point_np(want, KF.patch_centres(14), 14, idx.numpy() >= 0)
    ok = o_np['valid']
    assert np.allclose(out['point'].detach().numpy()[ok], o_np['point'][ok], atol=1e-5)
    assert np.allclose(out['mass'].detach().numpy(), o_np['mass'], atol=1e-5)
    out['point'][:, :2].sum().backward()
    assert torch.isfinite(Qn.grad).all() and torch.isfinite(Kn.grad).all() and float(Qn.grad.abs().max()) > 0
    assert float(Kn.grad[2].abs().max()) == 0.0 and float(Kn.grad[0, 5].abs().max()) > 0
    assert float(Kn.grad[0, :5].abs().max()) == 0.0                         # only the query patch of a key frame


@pytest.mark.parametrize('min_mass', [0.0, 1.0])
def test_v17_servo_point_p2p_targets_and_validity(tmp_path, min_mass):
    """servo_point p2p in the encoder (v17 switches, a training step): the active candidate's target = the numpy chain
    from the step's own tensors - query patches keyframes.p2p_query_idx_np(cand_pt) on the prompt key grid, q' =
    p2p_q_np(vA['Qn'], the key view's Kn, corr_tau), point = p2p_point_np, -> corr_to_px -> backproject_plane at
    cand_pt[a]'s height - on every valid row; the validity = the geometry's AND the p2p rule's (p2p_min_mass 1.0: no
    window ever holds the whole mass -> no valid anchor, the token is the raw one: ee_frame_valid_frac 0); the train log
    carries servo_cos_far_p2p / servo_pt_err_p2p; servo_pt_mass_mean is the p2p window mass."""
    cfg, P = _v14aux(tmp_path, servo_point='p2p', p2p_min_mass=min_mass, **V17)
    enc = build(KSP11ObsEncoder, cfg)
    pol = _policy(enc, dict(total_train_steps=100, servo_weight=0.0))
    seen = {}
    o14 = enc._servo14
    enc._servo14 = lambda res, kf, **k: seen.update(res=res, kf=kf, out=o14(res, kf, **k)) or seen['out']
    pol.train()
    pol.ksp_step.fill_(50)
    recs = []
    pol._log = recs.append
    batch = _batch14_labels(P, shift_x=0.5)
    torch.manual_seed(3)
    assert torch.isfinite(pol.compute_loss(batch))
    del enc._servo14
    rec = [r for r in recs if 'l_diff' in r][-1]
    assert {'servo_cos_far_p2p', 'servo_pt_err_p2p'} <= set(rec) and 'servo_pt_mass_mean' in rec
    out, kf, vA = seen['out'], seen['kf'], seen['res']['views'][0]
    cv = kf['corr']['views'][0]
    cand = np.asarray(out['cand'], np.int64)
    G = int(cv['keys']['grid'])
    side, off = enc.corr_crop_box
    idx = KF.p2p_query_idx_np(np.asarray(kf['cand_pt'], np.float64)[cand], enc.corr_camera_P, side, off,
                              enc.corr_camera_size, enc.corr_model_px, G)
    qn = KF.p2p_q_np(vA['Qn'].detach().double().numpy(), cv['keys']['Kn'].detach().double().numpy(), idx,
                     float(enc.ksp11_slow.corr.tau))
    o = KF.p2p_point_np(qn, KF.patch_centres(G), G, idx >= 0, min_mass)
    a_e = out['active'].cpu().numpy()
    a0 = np.maximum(a_e, 0)
    pt = o['point'][np.arange(B), a0]
    ok_p = o['valid'][np.arange(B), a0] & (a_e >= 0)
    z = np.asarray(kf['cand_pt'], np.float64)[cand[a0], 2]
    px = SP.corr_to_px(np.where(ok_p[:, None], pt, np.nan), 224, crop_size=enc.corr_crop, src=enc.corr_camera_size,
                       model=enc.corr_model_px)
    Xw, okw = SP.backproject_plane(px, z, P, ref=batch['obs']['ee_pos'][:, -1].double().numpy())
    v = out['valid'].cpu().numpy()
    assert np.array_equal(v, ok_p & okw)
    X = out['X'].detach().double().cpu().numpy()
    assert np.allclose(X[v], Xw[v], atol=1e-4)
    if min_mass >= 1.0:
        assert not v.any() and rec['ee_frame_valid_frac'] == 0.0 and rec['ee_frame_shift_mean'] is None
    else:
        assert v.any() and (idx >= 0).any()
        mm = o['mass'][np.arange(B), a0]
        assert rec['servo_pt_mass_mean'] == pytest.approx(float(mm[v].mean()), abs=1e-5)
