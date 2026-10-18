"""KSP v9 (TC-BPP) configuration: defaults (spec values), the four degradation switches, and the curriculum.

Pure python (no torch). Spec: docs/collaboration/design/v9_spec.md (§2, §3, §4, §5.3, §5.4).
Every value Opus had to choose is marked `# FABLE-REVIEW` here and listed in the worklog.
"""

from __future__ import annotations

import math
from typing import Dict, Optional

# --------------------------------------------------------------------------------------------- encoder / method
DEFAULT_KSP9: Dict = dict(
    cfg_version='v9.2',
    # v9.2 (spec §15): 'plateau' = two-regime plateau / transit chain (ksp9.plateau); 'gates' = v9.0/v9.1 boundary
    # gates + chord reconstruction (kept for the record)
    extractor='plateau',
    # world image: 'invisible' = robot-invisible render (obs/agentview_world_256; eval renders it per step);
    # 'masked' = arm mask + fill (v9.0/v9.1, ablation). Missing invisible renders fall back to masked LOUDLY.
    world_image='invisible',       # §16.1.2: 'masked_plate' = non-privileged (robot mask + last-seen background plate)
    plateau_hidden=64, plateau_log_sig_s=0.0, plateau_log_ratio=1.3862943611198906,   # sigma_c / sigma_s = 4 at init
    plateau_p_pt=0.2, plateau_p_tp=0.3,  # FABLE-REVIEW: initial switch probabilities per chunk (learnable)
    plateau_r_max=2.0,             # FABLE-REVIEW: bound of the residual likelihood-ratio MLP (nats); keeps L_seq proper
    plateau_sig_min=0.05,          # FABLE-REVIEW: floor of sigma_s in sigma0 units (invisible renders: exact zeros)
    band_c=2.0,                    # DEPRECATED (v9.2 §15.4 rest band); unused since §15.9 (threshold-free
                                   # localiser); kept so v92c checkpoint configs still resolve
    plateau_sigma0_ends=2,         # §15.6.2 + P1c: sigma0 = max(median |dw| of the FIRST 2 chunks (last ones are still settling),
    plateau_sigma0_floor_rel=0.02, #          0.02 x p90 |dw| of the demo) (robot-invisible: static |dw| = 0 exactly)
    plateau_x_max=30.0,            # FABLE-REVIEW: soft saturation of the scaled changes (x_max tanh(x / x_max))
    plateau_pause_frac=0.5,        # §15.6.1: plateaus >= 50 % inserted pause chunks have no unmatched penalty
    # ---- degradation switches (spec §5.4). absolute + absolute + off + off = the BPP R1 code path.
    prompt_pe='task',              # 'task' = PE(tau_i) replaces the 50 absolute slots | 'absolute' = BPP slots
    prompt_proprio='none',         # 'none' = prompt chunks carry images + delta actions only | 'absolute' = BPP
    bias='on',                     # cross-attention logit bias -beta * d(tau_i, tau_t) | 'off'
    world_mask='on',               # world images = arm-masked agentview | 'off' = raw agentview in the world branch
    # ---- world branch (§1, §2a.2)
    world_key='agentview_rgb',     # camera of the world branch (fixed third-person view)
    mask_key='agentview_robot_mask',   # FABLE-REVIEW: data256 key name of the arm mask (confirm in data256_report)
    mask_dilate_px=7,              # dilation radius at 256 px (scaled with the image height)
    mask_ref_px=256,
    fill='unmasked_mean',          # FABLE-REVIEW: fill colour = mean of the UNMASKED pixels (whole-image mean leaks arm colour)
    d_w=256,                       # chunk-level world vector width (half content Linear(LN(mean)), half coarse layout)
    layout_channels=8,             # FABLE-REVIEW: Conv(14x14 grid -> d_w/2) = 1x1 conv to 8 ch + Linear(8*P -> d_w/2)
    world_unit_norm=True,          # FABLE-REVIEW: w_bar is L2-normalised (event losses cannot shrink the projection)
    # v9.1 (spec §14.3.2): world vector head. 'fixed' = frozen-ViT patch tokens -> [mean-pool (768) ; fixed seeded
    # random projection of the 14x14 grid (layout)], each half L2-normalised, no trainable parameter (Stage 0).
    # 'trainable' = the same head with its matrices as parameters, initialised to the fixed values (Stage 1: released
    # together with the ViT, so the Stage 0 gates / comparator see the same features at the start of Stage 1).
    # 'learned_v90' = the v9.0 head (LN -> Linear d_w/2 ; Conv -> Linear d_w/2), ablation only.
    world_proj='fixed',            # §15.13: fixed everywhere (Stage 0 and 1); 'trainable' only reproduces the P2a
                                   # collapse (ablation), 'learned_v90' the v9.0 head
    patch_space='full',            # §15.13.4 / FABLE-REVIEW 18 (approved): every config sets 'proj' = the localiser's
                                   # seeded 768 -> 16 projection R^T LN(patch) for every patch-level quantity (top-k
                                   # change, reg, change map, metric) - the cache's space; train, G-a and eval must
                                   # share it. The code default stays 'full' ONLY because run configs saved before
                                   # the key existed (the online v9.4 smoke, v92c) must rebuild unchanged; 'full' =
                                   # those runs + the ablation
    hsmm_trainable_stage1='off',   # §15.15 (v9.5): HSMM parameters frozen at their Stage 0 values in Stage 1;
                                   # 'on' = the P2 ablation (drift to "all static")
    world_vit='frozen_copy',       # §15.13: the world branch has its own frozen ViT copy (construction / Stage 0
                                   # weights); 'shared' = the content ViT (P2a ablation: trained by L_diff)
    fixed_layout_dim=256, fixed_seed=0,
    topk_change=8,                 # top-k local patch-change magnitudes in the gate input (§3.1)
    # ---- boundary gates (§3.1): hard-concrete as ksp.model.key_state_encoder
    gate_beta=2.0 / 3.0, gate_gamma=-0.1, gate_zeta=1.1,
    gate_hidden=256,
    gate_bias_init=1.0,            # v9.1 §14.3.3: gates start open (sigma(1) = 0.73); the losses prune them
    force_last_gate=True,          # FABLE-REVIEW reading of "b_0 = b_{N-1} = 1": event 1 starts at chunk 0 by
                                   # construction and the gate before the LAST chunk is forced open -> K >= 2
    # ---- membership / descriptors (§3.2)
    sigma_m=0.5, tau_s=2.0,
    descriptor_mode='rank',        # FABLE-REVIEW: pre/post earliness by rank inside the event ('spec' = literal -i/tau_s)
    # ---- comparator (§2b.3)
    comp_hidden=256,
    # ---- task-coordinate PE (§2a.4)
    pe_k_freqs=8, pe_rho_freqs=8, pe_scale=1.0,
    # ---- attention bias (§2b.5)
    distance='continuous',         # §15.9.2: |p_i - p_t|, p = k + rho; 'split' = §2b.5 a|dk| + b|drho|[same k]
    localizer_phase='static_only', # §15.12.C: still -> plateau vertex only, changing -> unconstrained (online phase
                                   # from the last-chunk change); 'on' = §15.11 (changing -> polylines), 'off' = none
    localizer_metric='task_weighted',  # §15.12.B: nearest point in concat_p(w_p R x_p), w_p from the prompt's patch
    localizer_proj_dim=16,         #   change map (sqrt, floor 0.1 / P), R a fixed seeded 768 -> 16 projection;
    localizer_proj_seed=0,         #   'pooled' = the pooled world vector (v9.2)
    localizer_weight_floor=0.1,
    world_augment='off',           # §15.12.A: the world branch (prompt, partner, query, eval) always uses the
                                   # deterministic eval transform; 'on' = per-call crop / jitter (ablation)
    localizer_phase_stride_steps=20,   # history used by the online phase: one chunk (20 control steps)
    localizer='geometric',         # §15.10.2 (plateau extractor): Stage 1 localises with the parameter-free geometric
                                   # localiser, comparator MLP frozen and L_loc off; 'comparator' = the ablation
    dist_a=1.0, dist_b=0.5,        # split distance only
    beta_init=0.05,                # FABLE-REVIEW: softplus cannot be exactly 0 and is frozen at 0 for the first 10 %
                                   # of Stage 1 anyway; softplus^-1(0.05) keeps a usable gradient when it is released
    beta_lr_scale=10.0,            # FABLE-REVIEW: one scalar under Adam moves <= lr per step; 10x so beta can reach O(1)
    ema_span=3,                    # test-time EMA of s_k, alpha = 2 / (span + 1) = 0.5   # FABLE-REVIEW
    # ---- events on/off: 'auto' = needed iff prompt_pe == 'task' or bias == 'on'
    events='auto',
)

SWITCH_VALUES = dict(prompt_pe=('task', 'absolute'), prompt_proprio=('none', 'absolute'), bias=('on', 'off'),
                     world_mask=('on', 'off'))
BPP_SWITCHES = dict(prompt_pe='absolute', prompt_proprio='absolute', bias='off', world_mask='off')

# --------------------------------------------------------------------------------------------- training
DEFAULT_TRAIN9: Dict = dict(
    stage=1,                       # 0 = warm-up (events + comparator only), 1 = joint end-to-end
    total_train_steps=None,        # per rank; set by the workspace from the LR scheduler
    lambda_rec=1.0, lambda_inv=1.0, lambda_ord=0.1, lambda_pos=1.0, mu=1.0, lambda_loc=1.0,
    lambda_g=0.0,                  # v9.1 §14.3.4: 0 first (0.01 = configs/ksp9_stage0_mdl.yaml)
    # v9.1 §14.3.1 matching: 'curriculum' = forced_monotone for the first match_forced_frac of Stage 0, then
    # hungarian_adaptive (Stage 1: hungarian_adaptive throughout); or a fixed mode from ksp9.match.MATCH_MODES
    # ('hungarian_fixed' = v9.0 constant mu, ablation)
    match_mode='curriculum', match_forced_frac=0.3, mu_factor=2.0, mu_high_factor=10.0,
    mu_floor=0.05,                 # FABLE-REVIEW: floor of the median matched cost (cost units: RMS-normalised w_bar)
    rec_target_detach=True,        # v9.1 §14.3.2: L_rec target = detached W (the target cannot be reshaped by itself)
    # v9.2 plateau path: L = L_seq + L_static + L_inv (+ L_loc in Stage 1); no L_rec / L_gate
    lambda_seq=1.0,                # L_seq = -log p(w_1:N) / N                                         # FABLE-REVIEW (/N)
    lambda_static=1.0,             # L_static = BCE(q_i(P), 1) on pause-inserted chunks
    plateau_lambda_state=1.0,      # FABLE-REVIEW: |S_k - S'_k'| term of the plateau matching cost
    rec_normalize='variance',      # FABLE-REVIEW: L_rec / total prompt variance (1 - R^2); 'none' = spec literal
    inv_normalize='rms',           # FABLE-REVIEW: event deltas / prompt RMS deviation before the matching cost
    loc_self=True,                 # L_loc also on D's own chunks (spec §4 "simple samples")
    events_on_partner=True,        # FABLE-REVIEW: L_rec + L_gate on D' too (both demos go through the extractor)
    w_diff_start=0.1, w_diff_end=1.0, w_diff_ramp=0.2,     # Stage 1: w_diff 0.1 -> 1 over the first 20 %
    beta_freeze=0.1,               # Stage 1: beta fixed at 0 for the first 10 %
    log_every=50, log_path=None,
    profile=True,                  # §15.13.4: t_data / t_fwd / t_cpu_sync / t_bwd_prev on logged steps (CUDA-synced)
    stage1_event_losses='off',     # §15.15 (v9.5): Stage 1 loss = L_diff only (w_diff = 1 throughout); 'on' = the
                                   # v9.4 Stage 1 (L_diff ramp + L_seq + L_static + L_inv) for the P2 ablation
)


WORLD_IMAGES = ('invisible', 'masked_plate', 'masked')
RENDERED_WORLD = dict(invisible='agentview_world_256', masked_plate='agentview_plate_256')   # obs key per mode


def world_from_images(cfg: dict) -> bool:
    """World branch fed by precomputed / env-rendered world images (robot-invisible or the non-privileged plate)."""
    return cfg.get('world_image', 'invisible') in RENDERED_WORLD


def resolve(user: Optional[dict] = None, defaults: Optional[dict] = None) -> dict:
    """defaults updated with `user`; unknown keys and invalid switch values are errors."""
    base = dict(DEFAULT_KSP9 if defaults is None else defaults)
    user = dict(user or {})
    unknown = set(user) - set(base)
    if unknown:
        raise ValueError(f'unknown ksp9 keys {sorted(unknown)}')
    base.update(user)
    for key, allowed in SWITCH_VALUES.items():
        if key in base and base[key] not in allowed:
            raise ValueError(f'ksp9.{key} must be one of {allowed}, got {base[key]!r}')
    if base.get('extractor', 'plateau') not in ('plateau', 'gates'):
        raise ValueError("ksp9.extractor must be 'plateau' or 'gates'")
    if base.get('world_image', 'invisible') not in WORLD_IMAGES:
        raise ValueError(f"ksp9.world_image must be one of {WORLD_IMAGES}")
    if base.get('distance', 'continuous') not in ('continuous', 'split'):
        raise ValueError("ksp9.distance must be 'continuous' or 'split'")
    if base.get('localizer_phase', 'static_only') not in ('static_only', 'on', 'off'):
        raise ValueError("ksp9.localizer_phase must be 'static_only', 'on' or 'off'")
    if base.get('localizer_metric', 'task_weighted') not in ('task_weighted', 'pooled'):
        raise ValueError("ksp9.localizer_metric must be 'task_weighted' or 'pooled'")
    if base.get('world_augment', 'off') not in ('off', 'on'):
        raise ValueError("ksp9.world_augment must be 'off' or 'on'")
    if base.get('localizer', 'geometric') not in ('geometric', 'comparator'):
        raise ValueError("ksp9.localizer must be 'geometric' or 'comparator'")
    if base.get('hsmm_trainable_stage1', 'off') not in ('off', 'on'):
        raise ValueError("ksp9.hsmm_trainable_stage1 must be 'off' or 'on'")
    if base.get('patch_space', 'full') not in ('full', 'proj'):
        raise ValueError("ksp9.patch_space must be 'full' or 'proj'")
    if base.get('world_vit', 'frozen_copy') not in ('frozen_copy', 'shared'):
        raise ValueError("ksp9.world_vit must be 'frozen_copy' or 'shared'")
    if base.get('world_proj', 'fixed') not in ('fixed', 'trainable', 'learned_v90'):
        raise ValueError("ksp9.world_proj must be 'fixed', 'trainable' or 'learned_v90'")
    if base.get('match_mode', 'curriculum') not in ('curriculum', 'forced_monotone', 'hungarian_adaptive',
                                                    'hungarian_fixed'):
        raise ValueError('unknown match_mode')
    if base.get('events', 'auto') not in ('auto', 'on', 'off'):
        raise ValueError("ksp9.events must be 'auto', 'on' or 'off'")
    return base


def resolve_train(user: Optional[dict] = None) -> dict:
    cfg = resolve(user, DEFAULT_TRAIN9)
    if int(cfg['stage']) not in (0, 1):
        raise ValueError('ksp9_train.stage must be 0 or 1')
    return cfg


def is_bpp_degenerate(cfg: dict) -> bool:
    """absolute PE + absolute proprio + bias off + mask off (spec §5.4): the BPP R1 code path."""
    return all(cfg[k] == v for k, v in BPP_SWITCHES.items())


def events_enabled(cfg: dict) -> bool:
    mode = cfg.get('events', 'auto')
    if mode == 'on':
        return True
    if mode == 'off':
        if cfg['prompt_pe'] == 'task' or cfg['bias'] == 'on':
            raise ValueError("ksp9.events='off' is incompatible with prompt_pe='task' or bias='on'")
        return False
    return cfg['prompt_pe'] == 'task' or cfg['bias'] == 'on'


def softplus_inverse(y: float) -> float:
    """theta with softplus(theta) = y (y > 0)."""
    if y <= 0:
        raise ValueError('softplus^-1 needs y > 0')
    return float(y + math.log(-math.expm1(-y)))


def ema_alpha(span: int) -> float:
    return 2.0 / (float(span) + 1.0)


# --------------------------------------------------------------------------------------------- curriculum
def match_mode_at(stage: int, progress: float, cfg: Optional[dict] = None) -> str:
    """Concrete L_inv matching mode at training progress (v9.1 spec §14.3.1)."""
    c = dict(DEFAULT_TRAIN9)
    c.update(cfg or {})
    mode = c['match_mode']
    if mode != 'curriculum':
        return mode
    if int(stage) == 0 and float(progress) < float(c['match_forced_frac']):
        return 'forced_monotone'
    return 'hungarian_adaptive'


def curriculum(stage: int, progress: float, cfg: Optional[dict] = None) -> dict:
    """Schedule values at training progress in [0, 1] (spec §5.3).

    Stage 0: L_rec + L_inv + L_gate + L_loc; ViT frozen; beta fixed 0; no diffusion forward.
    Stage 1: L = w_diff(t) L_diff + event losses; w_diff linear 0.1 -> 1.0 over the first 20 % of the steps;
             beta fixed 0 for the first 10 %, then free (softplus, learnable).
             v9.5 (§15.15, stage1_event_losses off, default): L = L_diff, w_diff = 1 from the start; beta as above."""
    c = dict(DEFAULT_TRAIN9)
    c.update(cfg or {})
    p = min(1.0, max(0.0, float(progress)))
    if int(stage) == 0:
        return dict(stage=0, w_diff=0.0, diffusion=False, vit_frozen=True, beta_frozen=True, events=True,
                    match_mode=match_mode_at(0, p, c))
    ramp = float(c['w_diff_ramp'])
    frac = 1.0 if ramp <= 0 else min(1.0, p / ramp)
    w = float(c['w_diff_start']) + (float(c['w_diff_end']) - float(c['w_diff_start'])) * frac
    if c.get('stage1_event_losses', 'off') != 'on':
        w = float(c['w_diff_end'])                 # §15.15: L_diff alone - no ramp against absent event losses
    return dict(stage=1, w_diff=w, diffusion=True, vit_frozen=False, beta_frozen=p < float(c['beta_freeze']),
                events=True, match_mode=match_mode_at(1, p, c))


__all__ = ['WORLD_IMAGES', 'RENDERED_WORLD', 'world_from_images', 'DEFAULT_KSP9', 'DEFAULT_TRAIN9', 'BPP_SWITCHES', 'SWITCH_VALUES', 'resolve', 'resolve_train',
           'is_bpp_degenerate', 'events_enabled', 'softplus_inverse', 'ema_alpha', 'match_mode_at', 'curriculum']
