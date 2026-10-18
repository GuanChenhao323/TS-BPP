"""KSP v7.2 observation encoder: A (KeyTokenizer + KeyGate) and B (stage 1 GenericReader / stage 2 Relational Gap
Reader) with the latent progress model (hindsight posterior, cumulative-link prior, window, test-time filter).

Used only by ksp7.policy.KSP7Policy, which calls `compile_prompt` and `read` directly. The constructor accepts the
BPP pair-prompt tokenizer config (as `obs_encoder`) only to obtain the per-camera CLIP ViTs; its other modules are
discarded. Spec: docs/collaboration/design/v7_2_FINAL_spec.md.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from timm.layers.attention_pool import AttentionPoolLatent

from behavior_prompting.train_network.model.common.module_attr_mixin import ModuleAttrMixin

from ksp.model.key_state_encoder import expected_l0, hard_concrete, install_capture

from .geometry import grid_coords, gripper_width, pose_gap, relative_pose, rot6d_to_matrix, similarity_apply
from .modules import EffectDetector, KeyReconstructor, effect_cells, first_hit_weights
from . import world as W
from .modules import (GAP_EXTRA_CHANNELS, THETA_I, BiasedComposer, Composer, GapEncoder, GapTokenPool, GenericReader,
                      HindsightPosterior, KeyScorer, Scaffold, SetNetPrior, interp_table, mlp, pe2d, relational_maps,
                      window_weights)

# Runs prepared before v7.7 store only their variant overrides (no cfg_version); they are rebuilt with the gate they
# were trained with. v7.5 (C0) checkpoints additionally need goal_unbiased=False (probe/eval flag --legacy-v75).
LEGACY_PRE_V77: Dict = dict(gate_mode='hc', rec_enable=False, eval_window='filter')

DEFAULT_KSP7: Dict = dict(
    cfg_version='v7.7',
    stage=2,                       # 1 = generic reader (ablation B9), 2 = Relational Gap Reader
    wrist_key='eye_in_hand_rgb',
    pos_key='ee_pos', ori_key='ee_ori', gripper_key='gripper_states',
    d=768, dc=256, grid=7, grid_fine=14, spatial_tokens_s1=4,
    fine_level=True, window_fine_k=4, top_m=6,
    corr_scale_init=16.0, lam_tikhonov=0.5, irls_steps=3, sigma_init=0.15,
    gap_dim=128, gap_tokens=4, setnet_dim=256, max_rank=50, prior_gain=4.0,
    # gate (spec §2.4, schedules §4)
    gamma=-0.1, zeta=1.1, beta_start=2.0 / 3.0, beta_end=1.0 / 3.0, beta_anneal=(0.4, 0.7), hard_phase_start=0.7,
    scorer_bias_init=2.0, use_gate=True, use_changepoint_feature=True,
    fixed_keep_method=None, fixed_keep_fraction=0.35,   # B11 control: 'changepoint' | 'arclength' | 'uniform'
    # window (§3.8, §4)
    jitter_p=0.15, prior_window_max=0.3, prior_window_ramp=(0.3, 0.6), tau_ramp=(0.1, 0.4), tau_end=0.25,
    window_off=False,              # B4: uniform window over kept keys
    hindsight_off=False,           # B5: posterior ignores future actions (prior-only window)
    relation_off=False,            # B1: F~ = mean key feature (no correspondence)
    difference_off=False,          # B2: feed aligned key features instead of the gap map
    ego_split_off=False,           # B6: no ego/object decomposition (theta = identity)
    mlp_prior=False,               # B3: unstructured softmax prior instead of the cumulative link
    # proprio scaling (inputs are relative quantities)
    pos_scale_step=100.0, pos_scale_chunk=10.0, rot_scale=10.0, grip_scale=25.0,
    # test-time filter
    eps_backjump=0.05, kappa=1.0,
    # ---- v7.3 (docs/collaboration/design/v7_3_spec.md) ----
    reader_bias=True,              # (i) stage 2: window as attention bias over the top-M key token groups (False = v7.2 mixture)
    read_slots=4,                  # act-read and next-read query slots each
    composer_tau_ramp=(0.1, 0.5), composer_tau_end=0.25,
    done_from_last=True,           # (ii) DONE read = last kept key's tokens + learned offset (False = v7.2 constant)
    scaffold=False, scaffold_tokens=4, scaffold_drop_ramp=(0.2, 0.6),  # (iv) v7.5: OFF (it starved the windowed path)
    scaffold_gp=True,              # v7.5 arm C-B: scaffold keys without gp
    static_layer=True,             # F4: attached / ego / independent motion layers (False = v7.2 two-layer split)
    static_delta=0.08, static_temp=0.03, static_momentum=0.99, irls_normalize=True, lam_rel=2.0,
    hard_phase_cap=0.85,           # review M5: deterministic gates at the latest from 0.85T (raw progress)
    local_argmax=True,             # v7.3.1: local soft-argmax for the association (no contraction bias)
    # ---- v7.4 (docs/collaboration/design/v7_4_decision_fable.md §2) ----
    prop_gap=True,                 # proprioceptive gap gamma_i (key post/first pose vs CURRENT pose, action frame)
    prop_gap_tokens=True,          # gp_i tokens in key groups / scaffold keys / S1 columns (False = only g~ + ego, V10)
    gap_frame='base',              # 'base' (LIBERO OSC deltas) | 'ee' (UMI, actions relative to the current EE)
    gap_dropout=0.0,               # per-sample: gamma -> 0, gp -> null (V4)
    vel_dropout=1.0,               # v7.5: explicit velocity tokens removed (1.0 = always null); C-vel 0, C-veldrop 0.5
    ego_prev=True,                 # v7.5: extra query token Lin(22 -> d)(sum_i w~_i gamma_i(t-1)) (motion via gap history)
    goal_unbiased=True,            # v7.6: H' adopted - the DONE / last-key group is visible to every query row (bias 0)
    nec_detach_gap=False,          # v7.5 arm C-nec: necessity feature from a layer-1 pass with the visual gap tokens detached
    static_from_prompt=True,       # M_c statistic from the prompt's own first -> post pairs (moving chunks only)
    static_motion_min=0.03,        # m of EE motion within a chunk for it to count
    abs_pose_control=False,        # S1 CONTROL ONLY (V7): absolute pose tokens as BPP (never a method candidate)
    # ---- v7.6 (docs/collaboration/design/v7_6_decision_fable.md §2) ----
    eq_enable=True,                # association equivariance L_eq on the prompt's post frames (stage 2, training)
    eq_rot_deg=15.0, eq_scale=(0.85, 1.15), eq_trans=0.15, eq_fine=True,
    hard_window=False,
    # v7.6 round 3 (Fable §7.3.1): key-pose noise on the gamma poses (training only; clean at test). With prob p per
    # prompt: common frame offset (misregistration) dt ~ N(0, frame_m)^3, dR ~ N(0, frame_deg) about the key centroid,
    # plus per-key jitter N(0, key_m)^3 (placement noise); shared by the t and t-1 gaps and the swap read of the step.
    gap_noise_p=0.0, gap_noise_frame_m=0.02, gap_noise_frame_deg=3.0, gap_noise_key_m=0.01,
    # v7.6 round 3 §7.4.1 fallback: straight-through top-ceil(rho* n) gating on log alpha (policy budget_mode='topk');
    # gate_topk_rho = the kept fraction used at evaluation (= keep_budget)
    gate_topk=False, gate_topk_rho=0.4,
    # v7.7 (Fable round 4, decision §8.3): 'softtopk' = centred, bounded log alpha (B*tanh((s - mean s)/B)) with a
    # per-prompt detached threshold so sum(pi) = rho* n exactly; keep = top-ceil(rho* n) (training hard phase and eval;
    # eval rho = gate_topk_rho). 'hc' = the v7.2-v7.6 hard-concrete gate (C0 / E_geo / S2_nc and the dual ablations).
    gate_mode='softtopk', gate_bound=6.0,
    # round 7 (§11 M1): test-time window source. 'prior' = memoryless p from the current gaps (re-localises in one step
    # after a perturbation); 'filter' = the temporal belief (monotone transition + back-jump eps). Eval override:
    # eval_run.py --window-source.
    eval_window='prior',
    # v8 (EKP, design/v8_insight_fable.md §C/§H): effect keys (plan mode 'effect') read through an effect function
    # g_k = sigma(MLP(footprint-pooled post/pre similarities, confidence, gripper gap, gamma)); progress
    # j = sum_k prod_{i<=k} g_i; window on the pending key j (0-based) and the next one; no prior/posterior/filter.
    v8=False, v8_window_tau=0.5, v8_foot_tau=0.1, v8_grip_mask=0.3, v8_teacher_p=0.5,
    v8_inbound=False,              # §J arm: per-key inbound path statistics (net displacement, rotation) in the key token
    # v8.2 (design/v8_insight_fable.md §M): ONE learned effect function E (ksp7.modules.EffectDetector) compiles the
    # prompt's candidate changes into keys (a key = a change that persists), tracks progress on the live scene and
    # windows the read. Prompt plan mode 'world'. v82_compile: 'full' | 'change_only' (S82_nopersist ablation).
    # Training memory = teacher keys with p_teacher = 1 until v82_teacher_ramp[0], linear to v82_teacher_ramp[2] at
    # v82_teacher_ramp[1]; otherwise the keys E compiles (no gradient through the selection).
    v82=False, v82_d=64, v82_compile='full', v82_teacher_ramp=(0.2, 0.5, 0.5),
    rec_enable=True,               # v7.7 KeyReconstructor (prompt self-reconstruction L_rec; weight in the policy)             # arm: straight-through hard key sample from q (window = k with 0.2 on k +- 1)
    abs_pos_scale=5.0,
)

PROP_GAP_DIM = 22

I6 = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)


def _lin(progress: float, start: float, end: float, v0: float, v1: float) -> float:
    if progress <= start:
        return v0
    if progress >= end:
        return v1
    return v0 + (v1 - v0) * (progress - start) / (end - start)


class KSP7ObsEncoder(ModuleAttrMixin):
    def __init__(self, shape_meta: dict, obs_encoder, n_emb: int = 768, ksp7: Optional[dict] = None, **unused):
        super().__init__()
        user = dict(ksp7 or {})
        cfg = dict(DEFAULT_KSP7)
        if 'cfg_version' not in user:
            cfg.update(LEGACY_PRE_V77)
        cfg.update(user)
        self.cfg = cfg
        d = int(cfg['d'])
        if d != n_emb:
            raise ValueError('ksp7.d must equal n_emb')
        vit = getattr(obs_encoder, 'prompt_obs_encoder', obs_encoder)
        self.vit = vit
        self.rgb_keys: List[str] = list(vit.ordered_rgb_keys)
        if cfg['wrist_key'] not in self.rgb_keys or len(self.rgb_keys) != 2:
            raise ValueError(f'expected two cameras incl. {cfg["wrist_key"]}, got {self.rgb_keys}')
        # drop low-dim projections of the BPP tokenizer: KSP7 never feeds absolute poses (DDP: no unused params)
        vit.key_projection_map = nn.ModuleDict({k: v for k, v in vit.key_projection_map.items() if k in self.rgb_keys})
        self._capture = {}
        for k in self.rgb_keys:
            m = vit.key_model_map[k]
            if not hasattr(m, 'blocks'):
                raise ValueError('KSP7 needs a timm ViT backbone')
            self._capture[k] = install_capture(m.blocks[-2])
        self.ln_pen = nn.ModuleDict({k: nn.LayerNorm(d) for k in self.rgb_keys})
        for k in self.rgb_keys:
            norm = getattr(vit.key_model_map[k], 'norm', None)
            if isinstance(norm, nn.LayerNorm):
                with torch.no_grad():
                    self.ln_pen[k].weight.copy_(norm.weight)
                    self.ln_pen[k].bias.copy_(norm.bias)
        self.cam_index = {k: i for i, k in enumerate(self.rgb_keys)}
        self.wrist = cfg['wrist_key']

        # current-observation tokens (2 frames x {cam0 CLS, cam1 CLS, rel pos, rel rot, gripper})
        self.cur_pos = mlp(3, d, d, ln_out=True)
        self.cur_rot = mlp(6, d, d, ln_out=True)
        self.cur_grip = mlp(2, d, d, ln_out=True)
        self.cur_type = nn.Parameter(torch.randn(10, d) * 0.02)
        self.vel_null = nn.Parameter(torch.randn(2, d) * 0.02)                   # v7.4 velocity dropout
        G = PROP_GAP_DIM if cfg['prop_gap'] else 0
        self.G = G
        if G:
            self.gap_prop_tok = mlp(G, d, d, ln_out=True)                         # v7.4 gp_i
            self.gp_null = nn.Parameter(torch.randn(d) * 0.02)

        # A: prompt tokens
        self.act_tok = mlp(200, 1024, d, ln_out=True)
        self.prop_tok = mlp(13, d, d, ln_out=True)
        self.sum_mod = nn.Parameter(torch.randn(6, d) * 0.02)
        self.sum_pool = AttentionPoolLatent(d, num_heads=8, mlp_ratio=4.0, pool_type='token')
        self.scorer = KeyScorer(d, bias_init=cfg['scorer_bias_init'])
        if cfg['rec_enable']:
            self.key_rec = KeyReconstructor()
        self.table = nn.Parameter(torch.randn(cfg['max_rank'] + 1, d) * 0.02)

        g, gf, dc, c = cfg['grid'], cfg['grid_fine'], cfg['dc'], cfg['gap_dim']
        self.register_buffer('coords', grid_coords(g), persistent=False)
        self.register_buffer('coords_f', grid_coords(gf), persistent=False)
        # device-resident constants: building them from Python lists in forward is a blocking H2D copy per call
        self.register_buffer('i6', torch.tensor(I6), persistent=False)
        self.register_buffer('theta_i', torch.tensor(THETA_I), persistent=False)
        self.register_buffer('theta_i2', torch.tensor(THETA_I * 2), persistent=False)
        norm_t = vit.model_normalization_transform if vit.use_vision_norm else None
        self._fast_norm = isinstance(norm_t, torchvision.transforms.Normalize)
        if self._fast_norm:
            # torchvision's normalize re-creates mean/std on the device and checks std == 0 on every call (3 host syncs)
            self.register_buffer('img_mean', torch.as_tensor(norm_t.mean, dtype=torch.float32).view(-1, 1, 1),
                                 persistent=False)
            self.register_buffer('img_std', torch.as_tensor(norm_t.std, dtype=torch.float32).view(-1, 1, 1),
                                 persistent=False)
            if (self.img_std == 0).any():
                raise ValueError('vision normalisation std must be non-zero')
        self.stage = int(cfg['stage'])
        if self.stage == 1:
            sg = cfg['spatial_tokens_s1']
            self.s1_proj = nn.Linear(d, d)
            self.register_buffer('s1_pe', pe2d(sg, d), persistent=False)
            self.s1_cam = nn.Parameter(torch.zeros(2, d))
            self.mem_type = nn.Parameter(torch.randn(4, d) * 0.02)       # s, a, p, spatial
            self.reader = GenericReader(d)
            self.s1_done_off = nn.Parameter(torch.randn(3, d) * 0.02)
            self.mem_type_x = nn.Parameter(torch.randn(2, d) * 0.02)       # v7.4 columns: gp, absolute (control)
            if G:
                self.s1_prog_gap = nn.Linear(G, d)
            if G and cfg['ego_prev']:
                self.ego_prev_tok = nn.Linear(G, d)
            if cfg['abs_pose_control']:
                self.abs_tok = mlp(11, d, d, ln_out=True)
            din = 2 * d + G
            self.prior = SetNetPrior(din, cfg['setnet_dim'], max_rank=cfg['max_rank'], gain=cfg['prior_gain'])
            self.posterior = HindsightPosterior(din)
            self.prior_mlp = mlp(din, 256, 1) if cfg['mlp_prior'] else None
            self.n_cond = 21 + (1 if (G and cfg['ego_prev']) else 0)
        elif self.stage == 2:
            self.proj_c = nn.ModuleDict({k: nn.Linear(d, dc) for k in self.rgb_keys})
            self.proj_f = nn.Linear(d, dc)
            self.log_scale = nn.Parameter(torch.full((2,), math.log(cfg['corr_scale_init'])))
            self.log_scale_f = nn.Parameter(torch.tensor(math.log(cfg['corr_scale_init'])))
            self.gate_logit = nn.Parameter(torch.zeros(2, g * g))
            self.log_sigma = nn.Parameter(torch.full((2,), math.log(cfg['sigma_init'])))
            self.gap_enc = GapEncoder(2 * dc + GAP_EXTRA_CHANNELS, c)        # 526 channels at dc = 256
            self.gap_enc_f = GapEncoder(2 * dc + GAP_EXTRA_CHANNELS, c)
            self.register_buffer('static_map', torch.full((2, g * g), 0.5))   # F4 M_c, EMA (not gradient-learned)
            self.fuse = nn.Linear(2 * c + 1, c)
            self.m_head = mlp(2 * c + 16 + G, 128, 1)
            if cfg['v8'] and cfg['v8_inbound']:
                self.inbound_tok = nn.Linear(4, d)
                nn.init.zeros_(self.inbound_tok.weight)
                nn.init.zeros_(self.inbound_tok.bias)
            if cfg['v8'] and cfg['v82']:
                self.effect_det = EffectDetector(len(self.rgb_keys), g * g, int(cfg['v82_d']))
            elif cfg['v8']:
                # v8 effect function; NO gamma input (review: a pose gap makes g solvable without vision on a fixed
                # layout) -> footprint similarities, confidence and the (masked) gripper gap only
                self.g_head = mlp(4 * len(self.rgb_keys) + 1, 128, 1)
            self.gap_pool = GapTokenPool(c, d, g, 2, cfg['gap_tokens'])
            din = 2 * c + 16 + G
            self.prior = SetNetPrior(din, cfg['setnet_dim'], max_rank=cfg['max_rank'], gain=cfg['prior_gain'])
            self.posterior = HindsightPosterior(din)
            self.prior_mlp = mlp(din, 256, 1) if cfg['mlp_prior'] else None
            self.done_gap = nn.Parameter(torch.randn(cfg['gap_tokens'], d) * 0.02)   # constant DONE / last-key offset
            self.ego_tok = nn.Linear(8 + G, d)
            if G and cfg['ego_prev']:
                self.ego_prev_tok = nn.Linear(G, d)
            if cfg['reader_bias']:
                A = int(cfg['read_slots'])
                S = int(cfg['scaffold_tokens']) if cfg['scaffold'] else 0
                EP = 1 if (G and cfg['ego_prev']) else 0
                self.read_slot = nn.Parameter(torch.randn(2 * A, d) * 0.02)
                self.n_query = 10 + 2 * A + 1 + 1 + EP + S
                self.rows = dict(act=slice(10, 10 + A), next=slice(10 + A, 10 + 2 * A),
                                 scaf=(slice(self.n_query - S, self.n_query) if S > 0 else None))
                self.group = cfg['gap_tokens'] + 2 + (1 if (G and cfg['prop_gap_tokens']) else 0)
                self.composer = BiasedComposer(self.n_query, self.group, d)
                self.scaffold = Scaffold(d, S) if cfg['scaffold'] else None
                self.n_cond = self.n_query
            else:
                self.composer = Composer(10 + 2 * cfg['gap_tokens'] + 4 + 1 + 1, d)
                self.scaffold = None
                self.n_cond = 10 + 2 * cfg['gap_tokens'] + 4 + 1 + 1
        else:
            raise ValueError('ksp7.stage must be 1 or 2')
        self.done_int = nn.Parameter(torch.randn(3, d) * 0.02)       # a, p, gp offsets of the DONE group
        self.nec_head = mlp(d, 256, 1)             # v7.3 (iii) prompt-necessity discriminator (true vs swapped prompt)

        # runtime state
        self.progress: float = 1.0
        self.compress_shift: Optional[float] = 0.0   # v7.3 (v): None = compression locked; set by the policy
        self._win_draw: Optional[dict] = None        # v7.3 review M1: random window draws shared by the true / swap reads
        self.probe_mix_window: Optional[torch.Tensor] = None   # diagnostics (P-b'): fixes the progress / ego mixture
        self._gap_drop: Optional[torch.Tensor] = None
        self._gap_drop_reuse = False
        self._gap_noise: Optional[dict] = None      # v7.6 r3 key-pose noise of the current step
        self._eq_due = True                          # set by the policy (L_eq every eq_every-th step)
        self._topk_rho: Optional[float] = None       # set by the policy in budget_mode='topk' (training)
        self.eval_window: Optional[str] = None        # eval override of cfg['eval_window'] ('prior' | 'filter')
        self._v8_label_j: Optional[torch.Tensor] = None   # v8 training: label progress per query (NaN = unknown)
        self.v8_history = False                       # v8 eval ablation: history-trusting progress (running max of j)
        self.v8_oracle = False                        # v8 diagnosis D5: window from the simulator's true progress
        self.v8_oracle_j: Optional[torch.Tensor] = None   # (B,) set by the rollout before every call
        self.v8_window_shift = 0.0                    # v8 diagnosis D6: window on j + shift
        self._v8_jmax: Optional[torch.Tensor] = None
        self.compiled: Optional[dict] = None
        self.belief: Optional[torch.Tensor] = None
        self.transition = (0.6, 0.3, 0.1)
        self.trace: Optional[dict] = None

    # ------------------------------------------------------------------------------------------- BPP interface
    def output_shape(self):
        return (self.n_cond * int(self.cfg['d']),)

    def supports_prompting(self) -> bool:
        return True

    def reset(self) -> None:
        self.compiled = None
        self.belief = None
        self.trace = None
        self._v8_jmax = None

    def get_optim_groups(self, lr: float, weight_decay: float) -> List[Dict]:
        backbone_lr = lr * self.vit.pretrained_lr_scale if self.vit.pretrained else lr
        backbone, decay, no_decay = [], [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith('vit.'):
                backbone.append(p)
            elif p.dim() >= 2 and not any(t in name for t in ('table', 'type', 'pos', 'mod', 'cam', 'done',
                                                                  'gate_logit', 'latent', 'sinks')):
                decay.append(p)
            else:
                no_decay.append(p)
        return [dict(params=backbone, weight_decay=0.0, lr=backbone_lr),
                dict(params=decay, weight_decay=weight_decay, lr=lr),
                dict(params=no_decay, weight_decay=0.0, lr=lr)]

    # ------------------------------------------------------------------------------------------- images
    def _encode_images(self, key: str, img: torch.Tensor, is_prompt: bool, augment: bool = True):
        """img (N, 3, H, W) -> CLS (N, d), penultimate patch tokens (N, P, d) after LN_pen. augment=False uses the
        deterministic eval transform also in training (v7.6 L_eq: the warp must be the only difference)."""
        vit = self.vit
        if self.training and augment:
            if not is_prompt:
                img = vit.key_non_prompt_train_image_transform_map[key](img)
            img = vit.key_train_transform_map[key](img)
        else:
            img = vit.key_eval_transform_map[key](img)
        if self._fast_norm:      # identical to torchvision Normalize(inplace=False): clone, sub_(mean), div_(std)
            img = img.sub(self.img_mean.to(img.dtype)).div(self.img_std.to(img.dtype))
        elif vit.use_vision_norm:
            img = vit.model_normalization_transform(img)
        blk = self._capture[key]
        blk._ksp_buffer = []
        blk._ksp_capture = True
        try:
            out = vit.key_model_map[key](img)
        finally:
            blk._ksp_capture = False
        pen = blk._ksp_buffer[0]
        blk._ksp_buffer = []
        prefix = int(getattr(vit.key_model_map[key], 'num_prefix_tokens', 1))
        return out[:, 0], self.ln_pen[key](pen[:, prefix:])

    @staticmethod
    def _grid(patches: torch.Tensor, g: int) -> torch.Tensor:
        """(N, P, d) patch tokens on a square grid -> (N, g*g, d) average-pooled."""
        N, P, d = patches.shape
        s = int(round(math.sqrt(P)))
        x = patches.reshape(N, s, s, d).permute(0, 3, 1, 2)
        x = F.adaptive_avg_pool2d(x.float(), g).to(patches.dtype)
        return x.permute(0, 2, 3, 1).reshape(N, g * g, d)

    def _coarse(self, key: str, patches: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.proj_c[key](self._grid(patches, self.cfg['grid'])).float(), dim=-1)

    def _fine(self, patches: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.proj_f(self._grid(patches, self.cfg['grid_fine'])).float(), dim=-1)

    # ------------------------------------------------------------------------------------------- schedules
    def gate_clock(self) -> float:
        """v7.3 review M5: the gate anneal runs on the compression clock (progress - shift) like lambda."""
        return self.progress - (self.compress_shift or 0.0)

    def _beta(self) -> float:
        c = self.cfg
        return _lin(self.gate_clock(), c['beta_anneal'][0], c['beta_anneal'][1], c['beta_start'], c['beta_end'])

    def tau(self) -> float:
        c = self.cfg
        # v7.4: read the schedule at self.progress in eval too (probe of a mid-training checkpoint = training tau);
        # deployment sets progress = 1.0 (KSP7Policy.prompt), i.e. tau_end
        return _lin(self.progress, c['tau_ramp'][0], c['tau_ramp'][1], 1.0, c['tau_end'])

    def prior_window_prob(self) -> float:
        c = self.cfg
        if self.compress_shift is None:
            return 0.0
        return _lin(self.progress - self.compress_shift, c['prior_window_ramp'][0], c['prior_window_ramp'][1], 0.0,
                    c['prior_window_max'])

    def composer_tau(self) -> float:
        c = self.cfg
        return _lin(self.progress, c['composer_tau_ramp'][0], c['composer_tau_ramp'][1], 1.0, c['composer_tau_end'])

    def scaffold_drop(self) -> float:
        c = self.cfg
        return _lin(self.progress, c['scaffold_drop_ramp'][0], c['scaffold_drop_ramp'][1], 0.0, 1.0)

    def necessity_logit(self, feat: torch.Tensor) -> torch.Tensor:
        return self.nec_head(feat.to(self.nec_head[0].weight.dtype)).squeeze(-1).float()

    # ------------------------------------------------------------------------------------------- A: compile
    def compile_prompt(self, prompt: dict, compact: bool = False, update_stats: bool = True) -> dict:
        """prompt: obs {rgb (1, F, 3, H, W), lowdim raw (1, F, k)}, action normalised (1, n*20, 10),
        metadata {ksp7_n, ksp7_post_index (n,), ksp7_changepoint (n,)} (batch dim 1 allowed)."""
        cfg = self.cfg
        if cfg['v8'] and cfg['v82']:
            return self._compile_v82(prompt, update_stats)
        meta = prompt['metadata']
        n = int(torch.as_tensor(meta['ksp7_n']).reshape(-1)[0])
        post_idx = torch.as_tensor(meta['ksp7_post_index']).reshape(-1).long().to(self.device)
        cp = torch.as_tensor(meta['ksp7_changepoint']).reshape(1, -1).float().to(self.device)
        ev = meta.get('ksp7_event_index') if hasattr(meta, 'get') else None
        is_event = (torch.as_tensor(ev).reshape(-1).to(self.device) >= 0) if ev is not None else None
        pv = meta.get('ksp8_partner') if hasattr(meta, 'get') else None
        partner = torch.as_tensor(pv).reshape(-1).long().to(self.device) if pv is not None else None
        if not cfg['use_changepoint_feature']:
            cp = torch.zeros_like(cp)
        obs = prompt['obs']
        cls, coarse, fine, s1sp, first_coarse, coarse_pre = {}, {}, None, {}, {}, {}
        stats = (self.stage == 2 and self.training and update_stats and cfg['static_layer']
                 and cfg['static_from_prompt'])
        for k in self.rgb_keys:
            img = obs[k][0]                                                    # (F, 3, H, W)
            c_, pen = self._encode_images(k, img, is_prompt=True)
            cls[k] = c_
            if self.stage == 2:
                coarse[k] = self._coarse(k, pen[post_idx])                     # (n, 49, dc)
                if cfg['v8']:
                    coarse_pre[k] = self._coarse(k, pen[:n])                    # v8: pre frames (n, 49, dc)
                if stats:
                    with torch.no_grad():
                        first_coarse[k] = self._coarse(k, pen[:n])
                if k == self.wrist and cfg['fine_level']:
                    fine = self._fine(pen[post_idx])                           # (n, 196, dc)
            else:
                sp = self._grid(pen[:n], cfg['spatial_tokens_s1'])            # first frames (n, 16, d)
                s1sp[k] = self.s1_proj(sp) + self.s1_pe.to(sp.dtype) + self.s1_cam[self.cam_index[k]].to(sp.dtype)
        pos, ori, grip = (obs[cfg[x]][0].float() for x in ('pos_key', 'ori_key', 'gripper_key'))
        first = torch.arange(n, device=self.device)
        rel = relative_pose(pos[first], ori[first], pos[post_idx], ori[post_idx])
        if stats:
            self._update_static_from_prompt(first_coarse, coarse, rel[:, :3].norm(dim=-1))
        rel_in = torch.cat([rel[:, :3] * cfg['pos_scale_chunk'],
                            (rel[:, 3:] - self.i6.to(rel.dtype)) * cfg['rot_scale'],
                            grip[first] * cfg['grip_scale'], grip[post_idx] * cfg['grip_scale']], dim=-1)
        p_tok = self.prop_tok(rel_in)
        if cfg['v8'] and cfg['v8_inbound'] and hasattr(meta, 'get') and meta.get('ksp8_inbound') is not None:
            inb = torch.as_tensor(meta['ksp8_inbound']).reshape(-1, 4).float().to(self.device)[:n]
            inb = inb * torch.tensor([10.0, 10.0, 10.0, 1.0], device=inb.device)           # m -> dm, rad
            p_tok = p_tok + self.inbound_tok(inb.to(self.inbound_tok.weight.dtype)).to(p_tok.dtype)                                          # (n, d)
        acts = prompt['action'].reshape(n, -1)
        if acts.shape[-1] != 200:
            raise ValueError(f'expected 20x10 actions per chunk, got {acts.shape}')
        a_tok = self.act_tok(acts.float())
        k0, k1 = self.rgb_keys
        mods = torch.stack([cls[k0][first], cls[k1][first], cls[k0][post_idx], cls[k1][post_idx], p_tok, a_tok],
                           dim=1) + self.sum_mod
        s = self.sum_pool(mods)                                                # (n, d)

        # gate
        beta = self._beta()
        gamma, zeta = cfg['gamma'], cfg['zeta']
        log_alpha = self.scorer(s.unsqueeze(0), cp).float()                    # (1, n)
        soft_topk = cfg['gate_mode'] == 'softtopk' and cfg['use_gate'] and not cfg['fixed_keep_method']
        rho_g = 1.0
        if soft_topk:
            # v7.7: no global DOF (centred), never saturated (bounded); "how many" = exact per-prompt threshold
            B_ = float(cfg['gate_bound'])
            log_alpha = B_ * torch.tanh((log_alpha - log_alpha.mean(dim=1, keepdim=True)) / B_)
            rho_g = (self._topk_rho if self._topk_rho is not None else 1.0) if self.training \
                else float(cfg['gate_topk_rho'])
            if rho_g < 1.0:
                tau = self._budget_threshold(log_alpha.detach(), rho_g, beta, gamma, zeta)
                log_alpha = log_alpha - tau
        pi = expected_l0(log_alpha, beta, gamma, zeta)
        keep = hard_concrete(log_alpha, beta, gamma, zeta, stochastic=False) > 0.5
        hard_phase = self.training and (self.gate_clock() >= cfg['hard_phase_start']
                                        or self.progress >= cfg['hard_phase_cap'])
        fixed = cfg['fixed_keep_method']
        if fixed:
            k = max(1, min(n, int(round(float(cfg['fixed_keep_fraction']) * n))))
            if fixed == 'uniform':
                idx = np.unique(np.round(np.linspace(0, n - 1, k)).astype(np.int64))
            else:
                from ksp.heuristics import heuristic_keep
                raw = prompt['action_raw'].reshape(n, -1, 10).float().cpu().numpy()
                idx = heuristic_keep(fixed, raw, k)
            keep = torch.zeros_like(keep)
            keep[0, torch.as_tensor(idx, device=keep.device)] = True
            z = keep.float()
        elif not cfg['use_gate']:
            z = torch.ones_like(log_alpha)
            keep = torch.ones_like(keep)
        elif soft_topk and rho_g >= 1.0:
            # before the unlock / budget ramp: every chunk kept, no gate noise (no "remove the noise" ratchet, §8.1)
            z = torch.ones_like(log_alpha)
            keep = torch.ones_like(keep)
            pi = pi.detach() * 0.0 + 1.0
        elif soft_topk:
            kk = max(1, min(n, int(math.ceil(rho_g * n))))
            sel = log_alpha.detach().clone()
            sel[:, -1] = float('inf')           # the last chunk (goal / DONE configuration) is always kept
            keep = torch.zeros_like(keep).scatter_(1, sel.topk(kk, dim=1).indices, True)
            if self.training and not hard_phase:
                z = hard_concrete(log_alpha, beta, gamma, zeta, stochastic=True)
            elif self.training:
                sur = torch.sigmoid(log_alpha)
                z = keep.float() + (sur - sur.detach())
            else:
                z = keep.float()
        elif self.training and not hard_phase:
            z = hard_concrete(log_alpha, beta, gamma, zeta, stochastic=True)
        else:
            z = keep.float()
            if hard_phase:
                # forward = hard keep; backward through sigmoid(log alpha) for EVERY chunk (no one-way ratchet)
                sur = torch.sigmoid(log_alpha)
                z = z + (sur - sur.detach())
        if cfg['gate_topk'] and cfg['use_gate'] and not fixed and not soft_topk:
            rho = self._topk_rho if self.training else float(cfg['gate_topk_rho'])
            if rho is not None and rho < 1.0:
                # v7.6 r3 fallback: exactly ceil(rho n) keys (highest log alpha); straight-through to every chunk
                kk = max(1, min(n, int(math.ceil(float(rho) * n))))
                top_idx = log_alpha.topk(kk, dim=1).indices
                keep = torch.zeros_like(keep).scatter_(1, top_idx, True)
                z = keep.float()
                if self.training:
                    sur = torch.sigmoid(log_alpha)
                    z = z + (sur - sur.detach())
        if self.training:
            # same rule without reading keep back to the host: if nothing is kept, keep the argmax chunk (first max)
            top = torch.arange(keep.shape[1], device=keep.device) == log_alpha.argmax(dim=1, keepdim=True)
            keep = keep | (~keep.any() & top)
        elif keep.sum() == 0:
            keep[0, int(log_alpha.argmax())] = True
            z = keep.float()
        widths_first = gripper_width(grip[first])
        widths_post = gripper_width(grip[post_idx])
        out = dict(n=n, s=s, a_tok=a_tok, p_tok=p_tok, z=z[0], log_alpha=log_alpha[0], pi=pi[0], keep=keep[0],
                   w_first=widths_first, w_post=widths_post, coarse=coarse, fine=fine, s1sp=s1sp,
                   gate_penalty=(pi.sum() if (cfg['use_gate'] and not fixed) else pi.sum() * 0.0), beta=beta,
                   # v7.4: key configurations (absolute, never tokenised; only differences to the current pose are)
                   is_event=is_event, acts=acts.detach().float(), rho_gate=rho_g, coarse_pre=coarse_pre,
                   partner=partner,
                   R_post=rot6d_to_matrix(ori[post_idx]), t_post=pos[post_idx],
                   R_first=rot6d_to_matrix(ori[first]), t_first=pos[first],
                   abs_first=torch.cat([pos[first] * cfg['abs_pos_scale'], ori[first] - self.i6.to(ori.dtype),
                                        grip[first] * cfg['grip_scale']], dim=-1))
        if self.stage == 2 and self.training and update_stats and cfg['eq_enable'] and self._eq_due:
            out.update(self._equivariance(obs, post_idx))
        if compact:
            out = self._compact(out)
        out['ranks'] = torch.cumsum(out['z'], dim=0)
        return out

    # ------------------------------------------------------------------------------------------- v8.2 compile
    def v82_teacher_p(self) -> float:
        r = self.cfg['v82_teacher_ramp']
        return _lin(self.progress, float(r[0]), float(r[1]), 1.0, float(r[2]))

    def _grip_mask(self, grip: torch.Tensor) -> torch.Tensor:
        """Training: the gripper gap is hidden from E with p = v8_grip_mask (per row) so E must read the scene."""
        if self.training and float(self.cfg['v8_grip_mask']) > 0:
            keep = (torch.rand(grip.shape[0], *([1] * (grip.dim() - 1)), device=grip.device)
                    >= float(self.cfg['v8_grip_mask'])).float()
            return grip * keep
        return grip

    def _compile_v82(self, prompt: dict, update_stats: bool = True) -> dict:
        """v8.2 (§M.5): encode the prompt frames once; E scores every candidate change (h: did the world change; g: does
        a scene frame show its POST state) against the prompt's own frames; keys = teacher keys (training, p_teacher)
        or the keys E compiles (ksp7.world.compile_keys; no gradient through the selection). Returns the usual
        compiled-prompt dict over the selected keys plus the v8.2 tables for the losses."""
        cfg = self.cfg
        meta = prompt['metadata']
        dev = self.device
        C = int(torch.as_tensor(meta['ksp7_n']).reshape(-1)[0])
        as_long = lambda k: torch.as_tensor(meta[k]).reshape(-1).long().to(dev)          # noqa: E731
        pre_all, post_all, self_idx = as_long('ksp8_pre_index'), as_long('ksp7_post_index'), as_long('ksp8_self_index')
        np_meta = {k: np.asarray(torch.as_tensor(meta[k]).reshape(-1).cpu()) for k in
                   ('ksp8_cand_steps', 'ksp8_cand_types', 'ksp8_self_steps', 'ksp8_pre_index', 'ksp7_post_index')}
        T = int(torch.as_tensor(meta['ksp8_T']).reshape(-1)[0])
        obs = prompt['obs']
        cls, f_all, pens = {}, {}, {}
        for k in self.rgb_keys:
            c_, pen = self._encode_images(k, obs[k][0], is_prompt=True)             # all prompt frames (F, ...)
            cls[k], pens[k] = c_, pen
            f_all[k] = self._coarse(k, pen)                                          # (F, 49, dc)
        pos, ori, grip = (obs[cfg[x]][0].float() for x in ('pos_key', 'ori_key', 'gripper_key'))
        width = gripper_width(grip)                                                  # (F,)
        f_pre = {k: f_all[k][pre_all] for k in self.rgb_keys}
        f_post = {k: f_all[k][post_all] for k in self.rgb_keys}
        f_self = {k: f_all[k][self_idx] for k in self.rgb_keys}
        if self.training and update_stats and cfg['static_layer'] and cfg['static_from_prompt']:
            with torch.no_grad():                                   # M_c from the candidates' own pre -> post pairs
                mot = relative_pose(pos[pre_all], ori[pre_all], pos[post_all], ori[post_all])[:, :3].norm(dim=-1)
                self._update_static_from_prompt(f_pre, f_post, mot)
        # E on every candidate: change head (key only) and the self table (S scene frames x C candidates)
        cells, dis = [], []
        for k in self.rgb_keys:
            c_, d_ = effect_cells(f_pre[k], f_post[k], f_self[k])
            cells.append(c_)
            dis.append(d_)
        h_logit, foot = self.effect_det.change(dis)                                  # (C,), per cam (C, N)
        grip_s = (width[self_idx].unsqueeze(1) - width[post_all].unsqueeze(0)) * cfg['grip_scale']   # (S, C)
        self_logit = self.effect_det.effect(cells, self._grip_mask(grip_s))         # (S, C)
        fsteps = np.asarray(torch.as_tensor(meta['ksp8_frame_steps']).reshape(-1).cpu())
        cand = dict(steps=np_meta['ksp8_cand_steps'], types=np_meta['ksp8_cand_types'], T=T,
                    pre=fsteps[np_meta['ksp8_pre_index']], post=fsteps[np_meta['ksp7_post_index']])
        with torch.no_grad():
            if self.training:                                    # the compile sees the scene, never a masked gripper
                g_nm = self.effect_det.effect(cells, grip_s)
            else:
                g_nm = self_logit
            hp = torch.sigmoid(h_logit.detach()).cpu().numpy()
            gp = torch.sigmoid(g_nm.detach()).float().cpu().numpy().T                  # (C, S)
            fp = foot[0].detach().float().cpu().numpy()
        compiled = W.compile_keys(hp, gp, cand, np_meta['ksp8_self_steps'], foot=fp, mode=cfg['v82_compile'])
        teacher = None
        if 'ksp8_teacher_kind' in meta:
            tk = np.asarray(torch.as_tensor(meta['ksp8_teacher_kind']).reshape(-1).cpu())
            tp = np.asarray(torch.as_tensor(meta['ksp8_partner']).reshape(-1).cpu())
            idx = np.flatnonzero(tk >= 0)
            pos_ = {int(k): i for i, k in enumerate(idx)}
            teacher = dict(index=idx, kinds=tk[idx], partner=np.asarray([pos_.get(int(tp[k]), -1) for k in idx]))
        use_teacher = bool(self.training and teacher is not None and len(teacher['index'])
                           and float(torch.rand(())) < self.v82_teacher_p())
        sel = teacher if use_teacher else compiled
        if len(sel['index']) == 0:                               # nothing compiled: fall back to the FINAL candidate
            sel = dict(index=np.array([C - 1]), kinds=np.array([W.KIND_FINAL]), partner=np.array([-1]))
        # alignment to the teacher keys (labels of the query rows are per teacher key)
        steps_c = cand['steps']
        if teacher is not None:
            t_index = (np.arange(len(sel['index'])) if use_teacher else
                       W.align_keys(steps_c[sel['index']], sel['kinds'], steps_c[teacher['index']], teacher['kinds']))
            m_ct = W.align_keys(steps_c[compiled['index']], compiled['kinds'], steps_c[teacher['index']],
                                teacher['kinds'])
            pr = W.precision_recall(m_ct, len(compiled['index']), len(teacher['index']))
        else:
            t_index, pr = np.full(len(sel['index']), -1), None
        selt = torch.as_tensor(sel['index'], dtype=torch.long, device=dev)
        first, post_idx = pre_all[selt], post_all[selt]
        n = int(selt.numel())
        rel = relative_pose(pos[first], ori[first], pos[post_idx], ori[post_idx])
        rel_in = torch.cat([rel[:, :3] * cfg['pos_scale_chunk'],
                            (rel[:, 3:] - self.i6.to(rel.dtype)) * cfg['rot_scale'],
                            grip[first] * cfg['grip_scale'], grip[post_idx] * cfg['grip_scale']], dim=-1)
        p_tok = self.prop_tok(rel_in)
        acts = prompt['action'].reshape(C, -1)
        if acts.shape[-1] != 200:
            raise ValueError(f'expected 20x10 actions per candidate, got {acts.shape}')
        acts = acts[selt]
        a_tok = self.act_tok(acts.float())
        k0, k1 = self.rgb_keys
        mods = torch.stack([cls[k0][first], cls[k1][first], cls[k0][post_idx], cls[k1][post_idx], p_tok, a_tok],
                           dim=1) + self.sum_mod
        s = self.sum_pool(mods)
        fine = None
        if self.wrist in self.rgb_keys and cfg['fine_level']:
            fine = self._fine(pens[self.wrist][post_idx])
        ones = torch.ones(n, device=dev)
        out = dict(n=n, s=s, a_tok=a_tok, p_tok=p_tok, z=ones, log_alpha=torch.zeros(n, device=dev), pi=ones,
                   keep=torch.ones(n, dtype=torch.bool, device=dev), w_first=width[first], w_post=width[post_idx],
                   coarse={k: f_post[k][selt] for k in self.rgb_keys}, fine=fine, s1sp={},
                   gate_penalty=h_logit.sum() * 0.0, beta=self._beta(), is_event=None, acts=acts.detach().float(),
                   rho_gate=1.0, coarse_pre={k: f_pre[k][selt] for k in self.rgb_keys},
                   partner=torch.as_tensor(sel['partner'], dtype=torch.long, device=dev),
                   R_post=rot6d_to_matrix(ori[post_idx]), t_post=pos[post_idx],
                   R_first=rot6d_to_matrix(ori[first]), t_first=pos[first],
                   abs_first=torch.cat([pos[first] * cfg['abs_pos_scale'], ori[first] - self.i6.to(ori.dtype),
                                        grip[first] * cfg['grip_scale']], dim=-1),
                   kept_indices=selt, ranks=torch.cumsum(ones, dim=0),
                   # v8.2 tables (losses / logs / traces)
                   v82_h_logit=h_logit, v82_self_logit=self_logit, v82_teacher_index=torch.as_tensor(
                       np.asarray(t_index, np.int64), device=dev), v82_used_teacher=use_teacher, v82_pr=pr,
                   key_steps=np.asarray(steps_c[sel['index']], np.int64), key_kinds=np.asarray(sel['kinds'], np.int64),
                   cand_steps=np.asarray(steps_c, np.int64), n_candidates=C)
        if self.training and update_stats and cfg['eq_enable'] and self._eq_due:
            out.update(self._equivariance(obs, post_idx))
        if not self.training:
            self.compiled_info = dict(n_chunks=C, kept_indices=selt, key_steps=out['key_steps'].tolist(),
                                      key_kinds=out['key_kinds'].tolist())
        return out

    @staticmethod
    def _compact(c: dict) -> dict:
        idx = c['keep'].nonzero(as_tuple=False).squeeze(-1)
        out = dict(c)
        out['kept_indices'] = idx
        out['n'] = int(idx.numel())
        for k in ('s', 'a_tok', 'p_tok', 'log_alpha', 'pi', 'w_first', 'w_post', 'R_post', 't_post', 'R_first',
                  't_first', 'abs_first'):
            out[k] = c[k][idx]
        out['z'] = torch.ones(out['n'], device=idx.device)
        out['keep'] = torch.ones(out['n'], dtype=torch.bool, device=idx.device)
        out['coarse'] = {k: v[idx] for k, v in c['coarse'].items()}
        if c.get('coarse_pre'):
            out['coarse_pre'] = {k: v[idx] for k, v in c['coarse_pre'].items()}
        if c.get('partner') is not None:                     # re-index grasp -> release pointers to kept keys
            n_old = c['partner'].numel()
            pos = torch.full((n_old,), -1, dtype=torch.long, device=idx.device)
            pos[idx] = torch.arange(idx.numel(), device=idx.device)
            p_old = c['partner'][idx]
            out['partner'] = torch.where(p_old >= 0, pos[p_old.clamp_min(0)], torch.full_like(p_old, -1))
        out['fine'] = c['fine'][idx] if c['fine'] is not None else None
        out['s1sp'] = {k: v[idx] for k, v in c['s1sp'].items()}
        if c.get('is_event') is not None:
            out['is_event'] = c['is_event'][idx]
        return out

    # ------------------------------------------------------------------------------------------- v7.6 L_eq
    def _random_similarity(self, device) -> torch.Tensor:
        cfg = self.cfg
        ang = (torch.rand((), device=device) * 2 - 1) * math.radians(float(cfg['eq_rot_deg']))
        lo, hi = cfg['eq_scale']
        sc = lo + (hi - lo) * torch.rand((), device=device)
        tr = (torch.rand(2, device=device) * 2 - 1) * float(cfg['eq_trans'])
        return torch.stack([sc * torch.cos(ang), sc * torch.sin(ang), tr[0], tr[1]])        # (a, e, tx, ty)

    @staticmethod
    def _bilinear_target(u: torch.Tensor, g: int):
        """u (N, 2) positions in [-1, 1] (x, y) -> (N, g*g) bilinear weights over cell centres, valid mask (N,)."""
        gx = (u[:, 0] + 1) / 2 * g - 0.5
        gy = (u[:, 1] + 1) / 2 * g - 0.5
        eps = 1e-4                    # border cell centres land on 0 / g-1 only up to float rounding (fp32: ~1e-7)
        valid = (gx >= -eps) & (gx <= g - 1 + eps) & (gy >= -eps) & (gy <= g - 1 + eps)
        x0, y0 = gx.floor().clamp(0, g - 1), gy.floor().clamp(0, g - 1)
        x1, y1 = (x0 + 1).clamp(max=g - 1), (y0 + 1).clamp(max=g - 1)
        fx, fy = (gx - x0).clamp(0, 1), (gy - y0).clamp(0, 1)
        tgt = torch.zeros(u.shape[0], g * g, device=u.device)
        for xx, yy, w in ((x0, y0, (1 - fx) * (1 - fy)), (x1, y0, fx * (1 - fy)), (x0, y1, (1 - fx) * fy),
                          (x1, y1, fx * fy)):
            tgt.scatter_add_(1, (yy * g + xx).long().unsqueeze(1), w.unsqueeze(1))
        return tgt, valid

    def _equivariance(self, obs: dict, post_idx: torch.Tensor) -> dict:
        """v7.6 §2.1: per camera warp the n post frames by ONE known random similarity T, encode original and warped
        frames with the deterministic transform, and supervise the association (CE of P^{k->c} to the bilinear target
        T(x_b)) and the IRLS similarity (|theta_hat - theta_T|_1). Label-free; never the identity transform."""
        cfg = self.cfg
        g, gf = cfg['grid'], cfg['grid_fine']
        l_corr, l_fit, l_corr_f = [], [], []
        for k in self.rgb_keys:
            ci = self.cam_index[k]
            img = obs[k][0][post_idx]                                                     # (n, 3, H, W)
            th = self._random_similarity(img.device)
            a, e, tx, ty = th
            A = torch.stack([torch.stack([a, -e]), torch.stack([e, a])])                  # x -> A x + t
            Ainv = torch.linalg.inv(A.float())
            tinv = -(Ainv @ torch.stack([tx, ty]).float())
            grid_theta = torch.cat([Ainv, tinv.unsqueeze(1)], dim=1).unsqueeze(0).expand(img.shape[0], -1, -1)
            grid = F.affine_grid(grid_theta.to(img.dtype), list(img.shape), align_corners=False)
            warped = F.grid_sample(img, grid, mode='bilinear', padding_mode='zeros', align_corners=False)
            _, pen_o = self._encode_images(k, img, is_prompt=True, augment=False)
            _, pen_w = self._encode_images(k, warped, is_prompt=True, augment=False)
            f_key = self._coarse(k, pen_o)                                                # (n, 49, dc)
            f_cur = self._coarse(k, pen_w)
            mapped = similarity_apply(th.float(), self.coords.float())                    # T(x_b) (49, 2)
            tgt, valid = self._bilinear_target(mapped, g)                                  # (49, 49 current cells)
            logits = torch.einsum('nad,ncd->nca', f_cur, f_key) * self.log_scale[ci].exp()  # key cell c over current a
            logp = torch.log_softmax(logits.float(), dim=-1)
            ce = -(tgt.unsqueeze(0) * logp).sum(-1)                                       # (n, 49)
            l_corr.append((ce * valid.float()).sum() / (valid.float().sum() * ce.shape[0]).clamp_min(1.0))
            r = relational_maps(f_cur, f_key.unsqueeze(1), self.coords, self.log_scale[ci].exp(), self.gate_logit[ci],
                                self._lam(), self.log_sigma[ci].exp(), cfg['irls_steps'], static=None,
                                normalize_weights=cfg['irls_normalize'], local_argmax=cfg['local_argmax'])
            l_fit.append((r['theta'][:, 0].float() - th.float()).abs().sum(-1).mean())
            if cfg['eq_fine'] and k == self.wrist and cfg['fine_level']:
                ff_k, ff_c = self._fine(pen_o), self._fine(pen_w)
                coords_f = self.coords_f.float()
                tgt_f, valid_f = self._bilinear_target(similarity_apply(th.float(), coords_f), gf)
                lf = torch.einsum('nad,ncd->nca', ff_c, ff_k) * self.log_scale_f.exp()
                ce_f = -(tgt_f.unsqueeze(0) * torch.log_softmax(lf.float(), dim=-1)).sum(-1)
                l_corr_f.append((ce_f * valid_f.float()).sum() / (valid_f.float().sum() * ce_f.shape[0]).clamp_min(1.0))
        out = dict(l_eq_corr=torch.stack(l_corr).mean(), l_eq_fit=torch.stack(l_fit).mean())
        out['l_eq_fine'] = torch.stack(l_corr_f).mean() if l_corr_f else out['l_eq_corr'] * 0.0
        return out

    @torch.no_grad()
    def _update_static_from_prompt(self, first_coarse: dict, post_coarse: dict, motion: torch.Tensor) -> None:
        """v7.4 §2.5: M_c from the prompt's own first_i -> post_i pairs of chunks whose EE moved > static_motion_min:
        appearance is consistent within an episode, so the fingers / held object match themselves while the scene
        moves (wrist) and the static background stays (agentview)."""
        cfg = self.cfg
        moving = (motion > float(cfg['static_motion_min'])).float()                     # (n,)
        denom = moving.sum()
        for k in self.rgb_keys:
            ci = self.cam_index[k]
            cos = torch.einsum('nad,ncd->nac', first_coarse[k], post_coarse[k])            # first cell a, post cell c
            hard = self.coords[cos.argmax(dim=1)] - self.coords                            # (n, 49, 2)
            still = (hard.norm(dim=-1) < float(cfg['static_delta'])).float()               # (n, 49)
            stat = (still * moving.unsqueeze(1)).sum(0) / denom.clamp_min(1.0)
            mom = float(cfg['static_momentum'])
            upd = self.static_map[ci] * mom + (1.0 - mom) * stat.to(self.static_map.dtype)
            self.static_map[ci].copy_(torch.where(denom > 0, upd, self.static_map[ci]))

    def _prop_gap(self, comp: dict, pose_now: tuple, width_now: torch.Tensor, apply_dropout: bool = True):
        """v7.4 gamma (B, n, 22): post and first configuration of every key relative to the current pose in the action
        frame [dt*10, (rot6d(dR) - I6)*10, (w_key - w_now)*25, |dt|*10] x {post, first}; plus the per-sample gap
        dropout mask (B,) (True = dropped)."""
        cfg = self.cfg
        R_now, t_now = pose_now[0], pose_now[1]
        feats = []
        keys = ((comp['R_post'], comp['t_post'], comp['w_post']), (comp['R_first'], comp['t_first'], comp['w_first']))
        if self.training and float(cfg['gap_noise_p']) > 0:
            keys = self._noisy_keys(comp, keys, fresh=(apply_dropout and not self._gap_drop_reuse))
        for R_k, t_k, w_k in keys:
            dt, dR = pose_gap(R_now.float(), t_now.float(), R_k.float(), t_k.float(), cfg['gap_frame'])
            dt = dt.clamp(-1.0, 1.0)
            r6 = dR[..., :2, :].reshape(*dR.shape[:-2], 6) - self.i6.to(dR.dtype)
            dw = (w_k.float().unsqueeze(0) - width_now.float().unsqueeze(1)).unsqueeze(-1)
            feats.append(torch.cat([dt * cfg['pos_scale_chunk'], r6 * cfg['rot_scale'], dw * cfg['grip_scale'],
                                    dt.norm(dim=-1, keepdim=True) * cfg['pos_scale_chunk']], dim=-1))
        gam = torch.cat(feats, dim=-1)                                                     # (B, n, 22)
        if not apply_dropout:
            return gam, None
        drop = torch.zeros(gam.shape[0], dtype=torch.bool, device=gam.device)
        if self.training and float(cfg['gap_dropout']) > 0:
            # the swap read of the same step reuses the true read's mask (same samples see / miss the gap)
            prev = getattr(self, '_gap_drop', None)
            if self._gap_drop_reuse and prev is not None and prev.shape[0] == gam.shape[0]:
                drop = prev
            else:
                drop = torch.rand(gam.shape[0], device=gam.device) < float(cfg['gap_dropout'])
                self._gap_drop = drop
            gam = gam * (~drop).float()[:, None, None]
        return gam, drop

    @staticmethod
    def _budget_threshold(log_alpha: torch.Tensor, rho: float, beta: float, gamma: float, zeta: float,
                          iters: int = 40) -> torch.Tensor:
        """v7.7: per-prompt tau (1, 1) with sum_i expected_l0(log_alpha_i - tau) = rho * n (bisection, no gradient)."""
        with torch.no_grad():
            n = log_alpha.shape[1]
            target = float(rho) * n
            lo = torch.full((log_alpha.shape[0], 1), -60.0, device=log_alpha.device)
            hi = torch.full((log_alpha.shape[0], 1), 60.0, device=log_alpha.device)
            for _ in range(iters):
                mid = 0.5 * (lo + hi)
                tot = expected_l0(log_alpha - mid, beta, gamma, zeta).sum(dim=1, keepdim=True)
                big = tot > target                      # too many kept -> raise the threshold
                lo = torch.where(big, mid, lo)
                hi = torch.where(big, hi, mid)
            return 0.5 * (lo + hi)

    def rec_loss(self, comp: dict, feas: Optional[torch.Tensor] = None, z: Optional[torch.Tensor] = None):
        """v7.7 §8.3(b) prompt self-reconstruction. Each chunk j is regenerated from the gaps (action frame, 11-d as
        gamma) of its first configuration to the first kept key at/after j (leftover -> DONE = last chunk) and to the
        last kept key before j (leftover -> zero gap = episode start), plus its gripper width. Gradient into z (ranking)
        and the MLP, not the poses. Returns per-chunk MSE (n,) and the masked mean."""
        cfg = self.cfg
        z = comp['z'].reshape(-1).float() if z is None else z.reshape(-1).float()
        n = z.shape[0]
        w_next, left_next, w_prev, _ = first_hit_weights(z)
        with torch.no_grad():
            dt, dR = pose_gap(comp['R_first'].float(), comp['t_first'].float(), comp['R_post'].float(),
                              comp['t_post'].float(), cfg['gap_frame'])                       # (n_first, n_post, .)
            dt = dt.clamp(-1.0, 1.0)
            r6 = dR[..., :2, :].reshape(n, n, 6) - self.i6.to(dR.dtype)
            dw = (comp['w_post'].float().unsqueeze(0) - comp['w_first'].float().unsqueeze(1)).unsqueeze(-1)
            f = torch.cat([dt * cfg['pos_scale_chunk'], r6 * cfg['rot_scale'], dw * cfg['grip_scale'],
                           dt.norm(dim=-1, keepdim=True) * cfg['pos_scale_chunk']], dim=-1)            # 11-d as gamma
        x_next = torch.einsum('ji,jif->jf', w_next, f) + left_next.unsqueeze(-1) * f[:, -1]
        x_prev = torch.einsum('ji,jif->jf', w_prev, f)
        x = torch.cat([x_next, x_prev, comp['w_first'].float().unsqueeze(-1) * cfg['grip_scale']], dim=-1)
        pred = self.key_rec(x.to(self.key_rec.net[0].weight.dtype)).float()
        err = (pred - comp['acts'].reshape(n, -1)).pow(2).mean(-1)                              # (n,)
        if feas is not None:
            m = feas.reshape(n, -1).float().mean(-1) > 0.5
            return err, (err * m).sum() / m.sum().clamp_min(1)
        return err, err.mean()

    def _noisy_keys(self, comp: dict, keys: tuple, fresh: bool) -> tuple:
        """v7.6 r3 §7.3.1 key-pose noise. One draw per training step (the true read, fresh=True); the t-1 gap and the
        swap read of the same step reuse it (per-key jitter redrawn only if the swap prompt has another n)."""
        cfg = self.cfg
        R_post, t_post = keys[0][0], keys[0][1]
        n, dev = t_post.shape[0], t_post.device
        st = self._gap_noise
        if fresh or st is None:
            on = bool(torch.rand(()) < float(cfg['gap_noise_p']))
            w = torch.randn(3, device=dev) * math.radians(float(cfg['gap_noise_frame_deg']))
            K = torch.zeros(3, 3, device=dev)
            K[0, 1], K[0, 2], K[1, 2] = -w[2], w[1], -w[0]
            K = K - K.T
            st = dict(on=on, dR=torch.linalg.matrix_exp(K), dt=torch.randn(3, device=dev) * float(cfg['gap_noise_frame_m']),
                      jit=torch.randn(n, 3, device=dev) * float(cfg['gap_noise_key_m']))
            self._gap_noise = st
        if not st['on']:
            return keys
        if st['jit'].shape[0] != n:
            st = dict(st, jit=torch.randn(n, 3, device=dev) * float(cfg['gap_noise_key_m']))
        dR, dt, jit = st['dR'], st['dt'], st['jit']
        c = t_post.float().mean(0)
        out = []
        for R_k, t_k, w_k in keys:
            t2 = (t_k.float() - c) @ dR.T + c + dt + jit
            out.append((dR @ R_k.float(), t2, w_k))
        return tuple(out)

    def _gp_tokens(self, gam: torch.Tensor, drop: torch.Tensor, dtype) -> torch.Tensor:
        gp = self.gap_prop_tok(gam.to(self.gap_prop_tok[0].weight.dtype)).to(dtype)        # (B, n, d)
        return torch.where(drop[:, None, None], self.gp_null.to(dtype).expand_as(gp), gp)

    # ------------------------------------------------------------------------------------------- current tokens
    def _current(self, obs: dict):
        cfg = self.cfg
        B = obs[self.rgb_keys[0]].shape[0]
        cls, pens = {}, {}
        for k in self.rgb_keys:
            img = obs[k]
            T = img.shape[1]
            c_, pen = self._encode_images(k, img.reshape(B * T, *img.shape[2:]), is_prompt=False)
            cls[k] = c_.reshape(B, T, -1)
            pens[k] = pen.reshape(B, T, *pen.shape[1:])[:, -1]                    # latest frame (B, P, d)
        pos, ori, grip = (obs[cfg[x]].float() for x in ('pos_key', 'ori_key', 'gripper_key'))
        T = pos.shape[1]
        rel = relative_pose(pos[:, :-1], ori[:, :-1], pos[:, 1:], ori[:, 1:]) if T > 1 else None
        zero = pos.new_zeros(B, 1, 9)
        zero[..., 3:] = self.i6.to(pos.dtype)
        rel = zero if rel is None else torch.cat([zero, rel], dim=1)             # (B, T, 9)
        rel = rel[:, -2:] if rel.shape[1] >= 2 else torch.cat([zero, rel], dim=1)
        if cfg['abs_pose_control']:
            # CONTROL ONLY (V7): absolute pose tokens as BPP instead of velocities
            pt = self.cur_pos(pos[:, -2:] * cfg['abs_pos_scale'])
            rt = self.cur_rot(ori[:, -2:] - self.i6.to(pos.dtype))
        else:
            pt = self.cur_pos(rel[..., :3] * cfg['pos_scale_step'])
            rt = self.cur_rot((rel[..., 3:] - self.i6.to(pos.dtype)) * cfg['rot_scale'])
        if float(cfg['vel_dropout']) >= 1.0:
            # v7.5: explicit velocity removed in training AND at deployment (no train/test mismatch)
            vd = torch.ones(B, 1, 1, dtype=torch.bool, device=pt.device)
            pt = torch.where(vd, self.vel_null[0].to(pt.dtype).expand_as(pt), pt)
            rt = torch.where(vd, self.vel_null[1].to(rt.dtype).expand_as(rt), rt)
        elif self.training and float(cfg['vel_dropout']) > 0:
            vd = (torch.rand(B, 1, 1, device=pt.device) < float(cfg['vel_dropout']))
            pt = torch.where(vd, self.vel_null[0].to(pt.dtype).expand_as(pt), pt)
            rt = torch.where(vd, self.vel_null[1].to(rt.dtype).expand_as(rt), rt)
        gt = self.cur_grip(grip[:, -2:] * cfg['grip_scale'])
        k0, k1 = self.rgb_keys
        toks = torch.stack([cls[k0][:, -2:], cls[k1][:, -2:], pt.to(cls[k0].dtype), rt.to(cls[k0].dtype),
                            gt.to(cls[k0].dtype)], dim=2)                       # (B, 2, 5, d)
        toks = toks.reshape(B, 10, -1) + self.cur_type.to(toks.dtype)
        width_now = gripper_width(grip[:, -1])
        pose_now = (rot6d_to_matrix(ori[:, -1]), pos[:, -1])
        if pos.shape[1] >= 2:
            pose_now = pose_now + (rot6d_to_matrix(ori[:, -2]), pos[:, -2], gripper_width(grip[:, -2]))
        return toks, pens, width_now, pose_now

    # ------------------------------------------------------------------------------------------- B: read
    def encode_current(self, obs: dict) -> tuple:
        """ViT + proprio tokens of the current observation; reuse it for several reads (counterfactual)."""
        return self._current(obs)

    def read(self, obs: Optional[dict], comp: dict, actions: Optional[torch.Tensor] = None, mode: str = 'train',
             current: Optional[tuple] = None, done_ok: Optional[torch.Tensor] = None,
             scaffold_tokens: Optional[torch.Tensor] = None) -> tuple:
        """mode: 'train' (window from the hindsight posterior / scheduled prior), 'swap' (counterfactual: window from
        the posterior on the swapped prompt, no gradient into it), 'eval' (window from the filtered belief).
        `current` = encode_current(obs) to avoid re-encoding the same observation. done_ok (B,) bool: DONE admissible
        for the posterior (v7.3 F3; None = always). scaffold_tokens: reuse the true read's scaffold tokens (swap pass:
        only the key / gap path is swapped, so S and the hinge measure the gap path, review H2)."""
        cur, pens, width_now, pose_now = current if current is not None else self._current(obs)
        gam = drop = None
        self._gam_prev = None
        if self.G:
            self._gap_drop_reuse = (mode == 'swap')
            gam, drop = self._prop_gap(comp, pose_now, width_now)
            if self.cfg['ego_prev']:
                if len(pose_now) >= 5:
                    gp_prev, _ = self._prop_gap(comp, (pose_now[2], pose_now[3]), pose_now[4], apply_dropout=False)
                else:
                    gp_prev = gam
                self._gam_prev = gp_prev * (~drop).float()[:, None, None]       # same gap-dropout samples
        if self.stage == 1:
            return self._read_s1(cur, comp, actions, mode, done_ok, gam, drop)
        return self._read_s2(cur, pens, width_now, comp, actions, mode, done_ok, scaffold_tokens, gam, drop)

    def _window_source(self, p, q, mode, ranks, z, valid):
        """returns (w, w_tilde, w_next)."""
        cfg = self.cfg
        B = p.shape[0]
        if cfg['window_off']:
            w = torch.cat([z.expand(B, -1) * valid.float(), torch.zeros_like(p[:, :1])], dim=1)
            w = w / w.sum(1, keepdim=True).clamp_min(1e-6)
            return w, w, w
        if mode == 'eval':
            src = self.eval_window or cfg.get('eval_window', 'filter')
            if src == 'prior':
                w = p
                self.belief = p.detach()              # traces read the belief; memoryless here
            elif src == 'filter':
                w = self._filter(p)
            else:
                raise ValueError(f"eval window source must be 'prior' or 'filter', got {src!r}")
        elif q is None:
            w = p.detach()
        else:
            w = q
        shift = torch.zeros(B, 1, device=p.device)
        if self.training and mode in ('train', 'swap') and q is not None and cfg['hard_window']:
            q = self._hard_window(q)
        if self.training and mode in ('train', 'swap') and q is not None:
            draw = self._win_draw if mode == 'swap' else None
            if draw is None or draw['use_prior'].shape[0] != B:
                use_prior = torch.rand(B, 1, device=p.device) < self.prior_window_prob()
                if cfg['jitter_p'] > 0:
                    j = torch.rand(B, 1, device=p.device) < cfg['jitter_p']
                    sgn = torch.where(torch.rand(B, 1, device=p.device) < 0.5, -1.0, 1.0)
                    jit = torch.where(j, sgn, torch.zeros_like(sgn))
                else:
                    jit = torch.zeros(B, 1, device=p.device)
                draw = dict(use_prior=use_prior, shift=jit)
                if mode == 'train':
                    self._win_draw = draw          # the swap read of the same step reuses these draws (review M1)
            w = torch.where(draw['use_prior'], p.detach(), q)
            shift = draw['shift']
        base = self._shifted_window(w, ranks, z, valid, torch.zeros_like(shift))
        wt = self._shifted_window(w, ranks, z, valid, shift, fallback=base)          # jitter off the ends -> unshifted
        base_n = self._shifted_window(w, ranks, z, valid, torch.ones_like(shift))
        wn = self._shifted_window(w, ranks, z, valid, shift + 1.0, fallback=base_n)
        return w, wt, wn

    @staticmethod
    def _hard_window(q: torch.Tensor) -> torch.Tensor:
        """v7.6 arm: straight-through Gumbel sample k ~ q; forward window 0.6 on k and 0.2 on k +- 1 (states clamped),
        backward through q (the composer reaches only the keys q selects, so a diffuse q costs L_diff)."""
        S = q.shape[1]
        gum = -torch.log(-torch.log(torch.rand_like(q).clamp_min(1e-9)).clamp_min(1e-9))
        k = (torch.log(q.clamp_min(1e-9)) + gum).argmax(1)
        idx = torch.arange(S, device=q.device).unsqueeze(0)
        hard = 0.6 * (idx == k[:, None]).float() + 0.2 * (idx == (k - 1).clamp_min(0)[:, None]).float() \
            + 0.2 * (idx == (k + 1).clamp(max=S - 1)[:, None]).float()
        hard = hard / hard.sum(1, keepdim=True)
        return hard + q - q.detach()

    @staticmethod
    def _shifted_window(w, ranks, z, valid, shift, fallback=None):
        """Window weights with a per-row shift (B, 1). Rows are independent, so all shifts run in one batched call
        (a loop over unique shifts with boolean row masks blocked the host several times per step)."""
        B = w.shape[0]
        return window_weights(w, ranks.expand(B, -1), z.expand(B, -1), valid.expand(B, -1), shift=shift,
                              fallback=fallback)

    def _priors(self, x, extra, comp, B):
        z = comp['z'].unsqueeze(0).expand(B, -1)
        # deterministic keep as the set mask: training sees the same candidate set as the compacted test prompt
        valid = comp['keep'].unsqueeze(0).expand(B, -1).bool()
        ranks = comp['ranks'].detach().unsqueeze(0).expand(B, -1)
        if self.prior_mlp is not None:
            logit = self.prior_mlp(x).squeeze(-1).float() + torch.log(z.float().clamp_min(1e-6))
            p = torch.cat([logit, torch.zeros_like(logit[:, :1])], dim=1).softmax(1)
        else:
            p = self.prior(x, extra, ranks, z, valid)
        return p, z, valid, ranks

    def _read_s1(self, cur, comp, actions, mode, done_ok=None, gam=None, drop=None):
        cfg = self.cfg
        B = cur.shape[0]
        n = comp['n']
        E = interp_table(self.table, comp['ranks'])                              # (n, d)
        phi = cur.mean(1)                                                         # (B, d)
        key = comp['s'] + E
        x = torch.cat([key.unsqueeze(0).expand(B, -1, -1), phi.unsqueeze(1).expand(-1, n, -1)], dim=-1)
        if gam is not None:
            x = torch.cat([x, gam.to(x.dtype)], dim=-1)
        extra = torch.stack([torch.zeros_like(comp['z']), comp['z']], dim=-1).unsqueeze(0).expand(B, -1, -1)
        p, z, valid, ranks = self._priors(x, extra, comp, B)
        q = None
        if actions is not None:
            acts = torch.zeros_like(actions) if cfg['hindsight_off'] else actions
            q = self.posterior(x, acts, z, valid, done_ok)
            if mode == 'swap':
                q = q.detach()
        w, wt, wn = self._window_source(p, q, mode, ranks[:1], comp['z'].unsqueeze(0), valid[:1])
        # memory columns: per chunk [s, a, p, spatial (2 cams x 16)] + ordinal PE
        k0, k1 = self.rgb_keys
        sp = torch.cat([comp['s1sp'][k0], comp['s1sp'][k1]], dim=1)              # (n, 32, d)
        base = torch.stack([comp['s'], comp['a_tok'], comp['p_tok']], dim=1) + self.mem_type[:3]
        sp = sp + self.mem_type[3]
        cols = [base, sp]
        if cfg['abs_pose_control']:
            cols.append((self.abs_tok(comp['abs_first'].float()).to(base.dtype) + self.mem_type_x[1]).unsqueeze(1))
        mem = torch.cat(cols, dim=1) + E.unsqueeze(1)                            # (n, 35[+1], d)
        mem = mem.unsqueeze(0).expand(B, -1, -1, -1)
        if gam is not None and cfg['prop_gap_tokens']:
            gp = self._gp_tokens(gam, drop, mem.dtype) + self.mem_type_x[0].to(mem.dtype) + E.to(mem.dtype)
            mem = torch.cat([mem, gp.unsqueeze(2)], dim=2)                       # per-sample gp column (v7.4)
        col_state = torch.arange(n, device=mem.device).repeat_interleave(mem.shape[2])
        mem = mem.reshape(B, -1, mem.shape[-1])
        done = None
        if cfg['done_from_last']:
            last = self._last_kept(valid[0])
            done = (base.index_select(0, last)[0] + E.index_select(0, last)[0]
                    + self.s1_done_off.to(base.dtype))                                         # (3, d)
        read = self.reader(cur, mem, col_state, wt, self.tau(), done=done)
        exp_rank = (wt[:, :-1] * ranks).sum(1) + wt[:, -1] * (ranks[:, -1] + 1)
        prog = interp_table(self.table, exp_rank).to(cur.dtype)
        if gam is not None:
            prog = prog + self.s1_prog_gap((wt[:, :n, None] * gam).sum(1)).to(cur.dtype)
        extra_tok = [prog.unsqueeze(1)]
        if gam is not None and cfg['ego_prev']:
            ep = self.ego_prev_tok((wt[:, :n, None] * self._gam_prev).sum(1).to(self.ego_prev_tok.weight.dtype))
            extra_tok.append(ep.to(cur.dtype).unsqueeze(1))
        cond = torch.cat([cur, read.to(cur.dtype)] + extra_tok, dim=1).reshape(B, -1)
        aux = dict(p=p, q=q, w=w, wt=wt, n=n, nec_feat=read.float().mean(1), ranks=ranks[0])
        return cond, aux

    @staticmethod
    def _last_kept(valid0: torch.Tensor) -> torch.Tensor:
        """Index of the last kept chunk (n - 1 if none) as a (1,) long tensor on the device, for index_select /
        index_fill (an int needs nonzero + a host read on every read)."""
        n = valid0.numel()
        idx = torch.arange(n, device=valid0.device)
        m = torch.where(valid0.bool(), idx, torch.full_like(idx, -1)).max()
        return torch.where(m < 0, torch.full_like(m, n - 1), m).reshape(1)

    def _relations_all(self, pens, comp):
        """coarse relations of every candidate for both cameras -> dict per cam."""
        cfg = self.cfg
        res = {}
        for k in self.rgb_keys:
            ci = self.cam_index[k]
            f_cur = self._coarse(k, pens[k])                                     # (B, 49, dc)
            B = f_cur.shape[0]
            f_key = comp['coarse'][k].unsqueeze(0).expand(B, -1, -1, -1)
            if cfg['relation_off']:
                f_key_in = f_key.mean(dim=2, keepdim=True).expand_as(f_key)
            else:
                f_key_in = f_key
            r = relational_maps(f_cur, f_key_in, self.coords, self.log_scale[ci].exp(), self.gate_logit[ci],
                                self._lam(), self.log_sigma[ci].exp(), cfg['irls_steps'],
                                theta=(self.theta_i.expand(B, f_key.shape[1], 4)
                                       if cfg['ego_split_off'] else None),
                                static=(self.static_map[ci] if cfg['static_layer'] else None),
                                static_delta=cfg['static_delta'], static_temp=cfg['static_temp'],
                                normalize_weights=cfg['irls_normalize'], local_argmax=cfg['local_argmax'])
            if self.training and cfg['static_layer'] and not cfg['static_from_prompt']:
                with torch.no_grad():
                    mom = float(cfg['static_momentum'])
                    self.static_map[ci].mul_(mom).add_((1.0 - mom) * r['still'].to(self.static_map.dtype))
            if cfg['difference_off']:
                g = r['gmap']
                dc = cfg['dc']
                # replace [F - F~ ; F * F~] by [F~ ; 0] (aligned key features, no difference)
                ft = f_cur.unsqueeze(1) - g[..., :dc]
                r['gmap'] = torch.cat([ft, torch.zeros_like(g[..., dc:2 * dc]), g[..., 2 * dc:]], dim=-1)
            r['f_cur'] = f_cur
            res[k] = r
        return res

    def _effect_logits(self, rel: dict, comp: dict, width_now: torch.Tensor, gam, B: int) -> torch.Tensor:
        """v8 effect function logits (B, n). Footprint F_k = cells where key k's PRE and POST frames disagree
        (softmax of 1 - cos over the 7x7 cells, temperature v8_foot_tau); r_post / r_pre = footprint-pooled best
        similarity of each key cell to the CURRENT frame; g sees [r_post, r_pre, r_post - r_pre, conf] per camera,
        the gripper gap to the key (masked with p = v8_grip_mask in training) and gamma."""
        cfg = self.cfg
        if cfg['v82']:
            # v8.2: the same E that compiled the keys reads the live scene (no confidence, no gamma)
            cells = [effect_cells(comp['coarse_pre'][k].float(), comp['coarse'][k].float(), rel[k]['f_cur'].float())[0]
                     for k in self.rgb_keys]                                    # per cam (B, n, 49, 4)
            grip = (width_now.float().unsqueeze(1) - comp['w_post'].float().unsqueeze(0)) * cfg['grip_scale']
            return self.effect_det.effect(cells, self._grip_mask(grip))
        feats = []
        for k in self.rgb_keys:
            f_cur = rel[k]['f_cur'].float()                                    # (B, 49, dc), unit norm
            f_post = comp['coarse'][k].float()                                 # (n, 49, dc)
            f_pre = comp['coarse_pre'][k].float()
            dis = 1.0 - (f_post * f_pre).sum(-1)                              # (n, 49)
            wfp = torch.softmax(dis / float(cfg['v8_foot_tau']), dim=-1)
            s_post = torch.einsum('nbd,Bad->Bnba', f_post, f_cur).amax(-1)    # (B, n, 49)
            s_pre = torch.einsum('nbd,Bad->Bnba', f_pre, f_cur).amax(-1)
            r_post = (s_post * wfp.unsqueeze(0)).sum(-1)
            r_pre = (s_pre * wfp.unsqueeze(0)).sum(-1)
            feats += [r_post, r_pre, r_post - r_pre, rel[k]['conf'].float()]
        grip = (width_now.float().unsqueeze(1) - comp['w_post'].float().unsqueeze(0)) * cfg['grip_scale']   # (B, n)
        if self.training and float(cfg['v8_grip_mask']) > 0:
            keep = (torch.rand(B, 1, device=grip.device) >= float(cfg['v8_grip_mask'])).float()
            grip = grip * keep
        x = torch.stack(feats + [grip], dim=-1)                                # (B, n, 4 * cams + 1)
        return self.g_head(x.to(self.g_head[0].weight.dtype)).squeeze(-1).float()

    @staticmethod
    def _v8_supersede(g: torch.Tensor, comp: dict) -> torch.Tensor:
        """A release supersedes its own grasp: g~_grasp = max(g_grasp, g_release) (grasp labels are 'holding')."""
        part = comp.get('partner')
        if part is None:
            return g
        part = part.to(g.device).long()
        gp = g[:, part.clamp_min(0)]
        return torch.where((part >= 0).unsqueeze(0), torch.maximum(g, gp), g)

    def _v8_window_progress(self, j_pred: torch.Tensor) -> torch.Tensor:
        """Progress used for the window: training = the label progress with prob v8_teacher_p (where known), else
        the detached prediction; eval = the prediction (or its running max with v8_history: the history-trusting
        ablation, PACE-like)."""
        if self.training:
            lab = self._v8_label_j
            j = j_pred.detach()
            if lab is not None and lab.shape == j.shape:
                lab = lab.to(j)
                use = torch.isfinite(lab) & (torch.rand_like(j) < float(self.cfg['v8_teacher_p']))
                j = torch.where(use, torch.nan_to_num(lab), j)
            return j
        if self.v8_oracle and self.v8_oracle_j is not None and self.v8_oracle_j.shape == j_pred.shape:
            return self.v8_oracle_j.to(j_pred) + float(self.v8_window_shift)
        if self.v8_history:
            prev = self._v8_jmax
            j = j_pred if (prev is None or prev.shape != j_pred.shape) else torch.maximum(prev, j_pred)
            self._v8_jmax = j.detach()
            return j + float(self.v8_window_shift)
        return j_pred + float(self.v8_window_shift)

    def _v8_window(self, j: torch.Tensor, n: int, valid0: torch.Tensor) -> torch.Tensor:
        """(B, n + 1) window over the keys and DONE, peaked at slot j (0-based pending key; n = DONE)."""
        s = torch.arange(n + 1, device=j.device, dtype=torch.float32)
        logit = -(s.unsqueeze(0) - j.float().clamp(0, n).unsqueeze(1)).abs() / float(self.cfg['v8_window_tau'])
        mask = torch.cat([valid0.reshape(1, -1), torch.ones(1, 1, dtype=torch.bool, device=j.device)], dim=1)
        logit = logit.masked_fill(~mask, -1e4)
        return torch.softmax(logit, dim=1)

    def _lam(self) -> float:
        return float(self.cfg['lam_rel'] if self.cfg['irls_normalize'] else self.cfg['lam_tikhonov'])

    def _static_fine(self, ci: int) -> torch.Tensor:
        g, gf = self.cfg['grid'], self.cfg['grid_fine']
        m = self.static_map[ci].reshape(1, 1, g, g)
        return F.interpolate(m, size=(gf, gf), mode='nearest').reshape(-1)

    def _read_s2(self, cur, pens, width_now, comp, actions, mode, done_ok=None, scaffold_tokens=None, gam=None,
                 drop=None):
        cfg = self.cfg
        B = cur.shape[0]
        n = comp['n']
        rel = self._relations_all(pens, comp)
        H = {k: self.gap_enc(rel[k]['gmap'], cfg['grid']) for k in self.rgb_keys}  # (B, n, 49, c)
        k0, k1 = self.rgb_keys
        th = torch.cat([rel[k0]['theta'], rel[k1]['theta']], dim=-1).float()
        th = th - self.theta_i2.to(th.dtype)
        v = torch.cat([th,
                       torch.stack([rel[k0]['e_ego'], rel[k0]['e_obj'], rel[k1]['e_ego'], rel[k1]['e_obj']], -1),
                       torch.stack([width_now.unsqueeze(1) - comp['w_post'].unsqueeze(0),
                                    width_now.unsqueeze(1) - comp['w_first'].unsqueeze(0)], -1) * cfg['grip_scale'],
                       torch.stack([rel[k0]['conf'], rel[k1]['conf']], -1)], dim=-1)          # (B, n, 16)
        g_sum = torch.cat([H[k0].mean(2).float(), H[k1].mean(2).float(), v], dim=-1)           # (B, n, 272)
        if gam is not None:
            g_sum = torch.cat([g_sum, gam.float()], dim=-1)                                     # (B, n, 294) v7.4
        g_logit = j_pred = None
        if cfg['v8']:
            # v8: effect function on the effect footprint, revocable state-only progress, window on the pending key
            m = torch.zeros(B, n, device=cur.device)
            z = comp['z'].unsqueeze(0).expand(B, -1)
            valid = comp['keep'].unsqueeze(0).expand(B, -1).bool()
            ranks = comp['ranks'].detach().unsqueeze(0).expand(B, -1)
            g_logit = self._effect_logits(rel, comp, width_now, gam, B)
            j_pred = torch.cumprod(self._v8_supersede(torch.sigmoid(g_logit.float()), comp), dim=1).sum(1)
            j_win = self._v8_window_progress(j_pred)
            wt = self._v8_window(j_win, n, valid[:1])
            wn = self._v8_window(j_win + 1.0, n, valid[:1])
            w, p, q = wt, wt, None
        else:
            m = torch.sigmoid(self.m_head(g_sum)).squeeze(-1)
            extra = torch.stack([m, comp['z'].unsqueeze(0).expand(B, -1)], dim=-1)
            p, z, valid, ranks = self._priors(g_sum, extra, comp, B)
            q = None
            if actions is not None:
                acts = torch.zeros_like(actions) if cfg['hindsight_off'] else actions
                q = self.posterior(g_sum, acts, z, valid, done_ok)
                if mode == 'swap':
                    q = q.detach()
            w, wt, wn = self._window_source(p, q, mode, ranks[:1], comp['z'].unsqueeze(0), valid[:1])

        # select the top-M chunk states by act + next weight (v7.3: the last kept key = the goal configuration is
        # always selected, first); fine level for the top window_fine_k of them
        M = min(int(cfg['top_m']), n)
        valid0 = valid[0]
        last = self._last_kept(valid0)
        score = (wt[:, :n] + wn[:, :n]).float().masked_fill(~valid0.unsqueeze(0), -1.0)
        if cfg['done_from_last']:
            score = score.clone()
            score.index_fill_(1, last, 1e4)
        sel = score.topk(M, dim=1).indices                                       # (B, M)
        Hw = torch.gather(H[self.wrist], 1, sel[..., None, None].expand(-1, -1, *H[self.wrist].shape[2:]))
        other = k0 if self.wrist == k1 else k1
        Ho = torch.gather(H[other], 1, sel[..., None, None].expand(-1, -1, *H[other].shape[2:]))
        Hf = torch.zeros_like(Hw)
        flag = torch.zeros(*Hw.shape[:3], 1, device=Hw.device, dtype=Hw.dtype)
        if cfg['fine_level'] and comp['fine'] is not None:
            kf = min(int(cfg['window_fine_k']), M)
            fsel = sel[:, :kf]                                                    # top by score (topk sorted)
            f_cur_f = self._fine(pens[self.wrist])                               # (B, 196, dc)
            f_key_f = comp['fine'][fsel]                                         # (B, kf, 196, dc)
            ci = self.cam_index[self.wrist]
            th_sel = torch.gather(rel[self.wrist]['theta'], 1, fsel[..., None].expand(-1, -1, 4))
            rf = relational_maps(f_cur_f, f_key_f, self.coords_f, self.log_scale_f.exp(), self.gate_logit[ci].new_zeros(
                self.coords_f.shape[0]), self._lam(), self.log_sigma[ci].exp(), 0, theta=th_sel,
                static=(self._static_fine(ci) if cfg['static_layer'] else None),
                static_delta=cfg['static_delta'] * cfg['grid'] / cfg['grid_fine'],
                static_temp=cfg['static_temp'], normalize_weights=cfg['irls_normalize'],
                local_argmax=cfg['local_argmax'])
            hf = self.gap_enc_f(rf['gmap'], cfg['grid_fine'])                    # (B, kf, 196, c)
            gf, g = cfg['grid_fine'], cfg['grid']
            hf = hf.reshape(B * kf, gf, gf, -1).permute(0, 3, 1, 2)
            hf = F.adaptive_avg_pool2d(hf.float(), g).to(Hw.dtype).permute(0, 2, 3, 1).reshape(B, kf, g * g, -1)
            Hf = torch.cat([hf, Hf[:, kf:]], dim=1)
            flag = torch.cat([torch.ones_like(flag[:, :kf]), flag[:, kf:]], dim=1)
        Hw = self.fuse(torch.cat([Hw, Hf, flag], dim=-1))
        cams = torch.stack([Ho, Hw] if self.wrist == k1 else [Hw, Ho], dim=2)   # (B, M, 2, 49, c) in rgb_keys order
        gap_tok = self.gap_pool(cams.reshape(B * M, 2, cams.shape[3], cams.shape[4])).reshape(B, M, -1, cur.shape[-1])

        wm = wt if self.probe_mix_window is None else self.probe_mix_window.to(wt).expand_as(wt)
        exp_rank = (wm[:, :n] * ranks).sum(1) + wm[:, n] * (ranks[:, -1] + 1)
        prog = interp_table(self.table, exp_rank).to(cur.dtype)
        ego_in = (wm[:, :n, None] * th).sum(1)
        if gam is not None:
            ego_in = torch.cat([ego_in, (wm[:, :n, None] * gam).sum(1)], dim=-1)               # window-weighted gap
        ego = self.ego_tok(ego_in.to(self.ego_tok.weight.dtype)).to(cur.dtype)
        ego_prev = None
        if gam is not None and cfg['ego_prev'] and cfg['reader_bias']:
            ego_prev = self.ego_prev_tok((wm[:, :n, None] * self._gam_prev).sum(1).to(
                self.ego_prev_tok.weight.dtype)).to(cur.dtype)
        aux = dict(p=p, q=q, w=w, wt=wt, n=n, m=m, sel=sel, ranks=ranks[0], g_logit=g_logit, j=j_pred,
                   e_att=torch.stack([rel[k0]['e_att'], rel[k1]['e_att']], -1),
                   e_ego=torch.stack([rel[k0]['e_ego'], rel[k1]['e_ego']], -1),
                   e_obj=torch.stack([rel[k0]['e_obj'], rel[k1]['e_obj']], -1),
                   conf=torch.stack([rel[k0]['conf'], rel[k1]['conf']], -1), theta=th,
                   r_att_map=torch.stack([rel[k0]['r_att'], rel[k1]['r_att']], 0))
        if cfg['reader_bias']:
            gp = (self._gp_tokens(gam, drop, cur.dtype) if (gam is not None and cfg['prop_gap_tokens']) else None)
            cond, feat, scaf = self._compose_biased(cur, comp, gap_tok, sel, wt, wn, ranks, prog, ego, valid0, last,
                                                    scaffold_tokens, gp, ego_prev)
            aux['nec_feat'] = feat
            aux['scaf'] = scaf
            return cond, aux

        # v7.2 mixture read (ablation B15)
        def mix(weights_all, toks_sel, done):
            ws = torch.gather(weights_all[:, :n], 1, sel)                        # (B, M)
            wd = weights_all[:, n:n + 1]
            tot = (ws.sum(1, keepdim=True) + wd).clamp_min(1e-6)
            return ((ws / tot)[..., None, None].to(toks_sel.dtype) * toks_sel).sum(1) + \
                (wd / tot)[..., None].to(toks_sel.dtype) * done.to(toks_sel.dtype)

        done_g = (gap_tok[:, 0] + self.done_gap.to(gap_tok.dtype)) if cfg['done_from_last'] else self.done_gap
        t_act = mix(wt, gap_tok, done_g)
        t_next = mix(wn, gap_tok, done_g)
        intent = torch.stack([comp['a_tok'], comp['p_tok']], dim=1)              # (n, 2, d)
        done_i = ((intent.index_select(0, last)[0] + self.done_int[:2]) if cfg['done_from_last']
                  else self.done_int[:2])
        i_act = torch.einsum('bn,nkd->bkd', wt[:, :n].to(intent.dtype), intent) + \
            wt[:, n:n + 1, None].to(intent.dtype) * done_i
        i_next = torch.einsum('bn,nkd->bkd', wn[:, :n].to(intent.dtype), intent) + \
            wn[:, n:n + 1, None].to(intent.dtype) * done_i
        toks = torch.cat([cur, t_act.to(cur.dtype), t_next.to(cur.dtype), i_act.to(cur.dtype),
                          i_next.to(cur.dtype), prog.unsqueeze(1), ego.unsqueeze(1)], dim=1)
        out = self.composer(toks)
        cond = out.reshape(B, -1)
        aux['nec_feat'] = out[:, 10:10 + 2 * cfg['gap_tokens']].float().mean(1)
        return cond, aux

    def _compose_biased(self, cur, comp, gap_tok, sel, wt, wn, ranks, prog, ego, valid0, last, scaffold_tokens=None,
                        gp=None, ego_prev=None):
        """v7.3 (i)/(ii)/(iv): key token groups + DONE group as composer memory, window as attention bias."""
        cfg = self.cfg
        B, M = sel.shape
        n = comp['n']
        dt = cur.dtype
        E = interp_table(self.table, ranks[0])                                   # (n, d)
        a_sel = comp['a_tok'][sel].to(dt)                                        # (B, M, d)
        p_sel = comp['p_tok'][sel].to(dt)
        parts = [gap_tok.to(dt), a_sel.unsqueeze(2), p_sel.unsqueeze(2)]
        if gp is not None:
            gp_sel = torch.gather(gp, 1, sel[..., None].expand(-1, -1, gp.shape[-1]))      # (B, M, d)
            parts.append(gp_sel.unsqueeze(2))
        groups = torch.cat(parts, dim=2) + E[sel].unsqueeze(2).to(dt)
        groups_safe = None
        if cfg['nec_detach_gap'] and self.training:
            # v7.5 arm C-nec: the necessity feature must not bend the correlation geometry (P1d: the head collapsed the
            # agentview correspondence to uniform) -> visual gap tokens detached in its own layer-1 pass
            safe = [gap_tok.detach().to(dt)] + parts[1:]
            groups_safe = torch.cat(safe, dim=2) + E[sel].unsqueeze(2).to(dt)
        e_done = interp_table(self.table, ranks[0].index_select(0, last) + 1.0)[0].to(dt)
        if cfg['done_from_last']:
            pos_last = (sel == last.reshape(1, 1)).float().argmax(1)             # position of the last key in sel
            g_last = gap_tok[torch.arange(B, device=sel.device), pos_last].to(dt)          # (B, 4, d)
            dparts = [g_last + self.done_gap.to(dt),
                      (comp['a_tok'].index_select(0, last)[0] + self.done_int[0]).to(dt).expand(B, 1, -1),
                      (comp['p_tok'].index_select(0, last)[0] + self.done_int[1]).to(dt).expand(B, 1, -1)]
            if gp is not None:
                dparts.append((gp.index_select(1, last) + self.done_int[2].to(dt)))         # (B, 1, d)
            done = torch.cat(dparts, dim=1)
        else:
            const = self.done_int if gp is not None else self.done_int[:2]
            done = torch.cat([self.done_gap, const], dim=0).to(dt).unsqueeze(0).expand(B, -1, -1)
        mem = torch.cat([groups, (done + e_done).unsqueeze(1)], dim=1)          # (B, M + 1, group, d)
        mem_safe = (torch.cat([groups_safe, (done + e_done).unsqueeze(1)], dim=1) if groups_safe is not None else None)

        def renorm(wall):
            ws = torch.gather(wall[:, :n], 1, sel)
            wd = wall[:, n:n + 1]
            tot = torch.cat([ws, wd], dim=1)
            return tot / tot.sum(1, keepdim=True).clamp_min(1e-8)

        A = int(cfg['read_slots'])
        bias = self.composer.build_bias(renorm(wt), renorm(wn), self.rows, self.n_query, M, self.group,
                                        self.composer_tau(), goal_unbiased=bool(cfg['goal_unbiased']))
        slots = self.read_slot.to(dt).unsqueeze(0).expand(B, -1, -1)
        if self.scaffold is not None and scaffold_tokens is not None:
            scaf = scaffold_tokens.detach()
        elif self.scaffold is not None:
            keys = (comp['s'] + E).to(dt)
            if gp is not None and cfg['scaffold_gp']:
                keys = keys.unsqueeze(0) + gp                                                # (B, n, d) v7.4
            scaf = self.scaffold(cur, keys, valid0, self.scaffold_drop(), self.training)
        else:
            scaf = cur.new_zeros(B, 0, cur.shape[-1])
        qparts = [cur, slots[:, :A], slots[:, A:], prog.unsqueeze(1), ego.unsqueeze(1)]
        if ego_prev is not None:
            qparts.append(ego_prev.unsqueeze(1))
        query = torch.cat(qparts + [scaf.to(dt)], dim=1)
        if query.shape[1] != self.n_query:
            raise AssertionError(f'composer expects {self.n_query} query tokens, got {query.shape[1]}')
        out, feat = self.composer(query, mem, bias)
        if mem_safe is not None:
            feat = self.composer.first_layer_feat(query.detach(), mem_safe, bias.detach())   # only [a, p, gp] rows
        return out.reshape(B, -1), feat, scaf

    # ------------------------------------------------------------------------------------------- test-time filter
    def start_filter(self, transition=None):
        if transition is not None:
            self.transition = tuple(float(x) for x in transition)
        self.belief = None

    def _filter(self, p: torch.Tensor) -> torch.Tensor:
        """b_t ∝ (A^T b_{t-1}) * p^kappa over kept keys + done; b_0 = e_1."""
        cfg = self.cfg
        B, S = p.shape
        if self.belief is None or self.belief.shape != p.shape:
            b = torch.zeros_like(p, dtype=torch.float32)
            b[:, 0] = 1.0
        else:
            b = self.belief
        ps, p1, p2 = self.transition
        eps = float(cfg['eps_backjump'])
        A = torch.zeros(S, S, device=p.device)
        for i in range(S):
            A[i, i] += ps
            A[i, min(i + 1, S - 1)] += p1
            A[i, min(i + 2, S - 1)] += p2
            if i > 0 and eps > 0:
                A[i, :i] += eps / i
        A = A / A.sum(1, keepdim=True)
        prior = b @ A
        post = prior * p.float().clamp_min(1e-3).pow(cfg['kappa'])
        post = post / post.sum(1, keepdim=True).clamp_min(1e-12)
        self.belief = post.detach()
        return post

    # ------------------------------------------------------------------------------------------- DDP helper
    def touch(self) -> torch.Tensor:
        """Zero-valued sum over every trainable parameter (keeps all of them in the graph for DDP)."""
        return sum(p.reshape(-1)[0] * 0.0 for p in self.parameters() if p.requires_grad)
