"""KSP v10 (WIBM) configuration: DEFAULT_KSP10 = DEFAULT_KSP9 (Stage 0 / world branch / localiser, v9.6 values) + the
v10 switches of spec §13 / brief §1, and the ksp9 view of a v10 config (what KSP9ObsEncoder.__init__ receives).

Pure python (no torch). Every value Opus had to choose is marked `# FABLE-REVIEW` and listed in the worklog
(docs/collaboration/worklog/2026-10-17_opus_ksp10.md).

Two names are shared with ksp9 but mean something else in v10 (the v10 meaning wins inside DEFAULT_KSP10; the ksp9
view below translates):
    events     v10: event tokens on | off.        ksp9: 'auto' | 'on' | 'off' = build the world branch.
    prompt_pe  v10: absolute | none (BPP's 50 learned slots; with rope: task too = the hybrid, spec §14).
               ksp9: task | absolute.
"""

from __future__ import annotations

from typing import Dict, Optional

from ksp9 import config as C9

# --------------------------------------------------------------------------------------------- v10 switches
V10_SWITCHES: Dict = dict(
    mem_split='paired',            # §4.6 key = S_i, value = S_i + M_i | 'pooled' = BPP's one pooled token (key = value)
    events='on',                   # §4.3 one event token per plateau boundary at p_e = k - 0.5 | 'off'
    u_pe='on',                     # §4.4 pe_u(u_i) on the memory entries | 'off'
    dup_norm='on',                 # §4.5 / §5.4 logit bias -log n_dup on chunk columns | 'off'
    rope='task',                   # §5.3 task-coordinate partial RoPE in the cross-attention | 'off'
    prompt_pe='none',              # 'absolute' = BPP's 50 learned slots added to keys and values (any rope; rope task
                                   # + absolute = the hybrid of spec §14: slots = fine index, RoPE = world coordinate)
    query_world_token='on',        # §5.1 c_t = world_mlp(w_t) | 'off'
    query_coord_token='on',        # §5.1 psi_t = coord_mlp([Fourier_p(p_t); static_t; rho_t]) | 'off'
    prompt_self_layers=2,          # §4.7 (default 2 per spec; ladder L3 sets 0, L4 sets 2)
    bias='off',                    # v9 path -beta |p_key - p_t| (ablation 'on')
    pt_jitter=0.0,                 # §6.2 training-only N(0, sigma^2) on p_t (default off)
    dup_pos_tol_m=0.001,           # §4.4 robot-static: max_s |dpos_s| < tol (sim 1 mm; real robot 3 mm)
    dup_grip_tol=0.005,            # §4.4 robot-static: |dgripper| < 0.005 (spec constant, exposed for the real robot)
    d_rope=32,                     # §5.3 rotated dims per 96-d head (16 frequency pairs)
    rope_period_min=0.5, rope_period_max=16.0,          # §5.3 periods geometric in [0.5, 16]
    u_freqs=8, u_freq_min=0.5, u_freq_max=8.0,          # §4.4 Fourier(u): 8 frequencies geometric in [0.5, 8]
    coord_freqs=8, coord_period_min=0.5, coord_period_max=16.0,   # §5.1 Fourier_p(p_t): 16-d, f in [1/16, 2]
    coord='world',                 # §9.7.1 'time' (BPP's clock through the same machinery) = second batch, not built
    coord_scheme='world',          # v10.1 §15.1: 'world' p = k + rho (v10) | 'ego_world' p = 2k + eta / 2k + 1 + rho
    ego_metric='task_weighted',    # v10.1 §15.1 wrist metric: per-plateau task-weighted patches | 'pooled' (CLS)
    ego_key='eye_in_hand_rgb',     # v10.1 wrist camera key of the task's shape_meta (never the world camera)
    ego_simplify_rel=0.0,          # v10.1 §15.1 (2026-10-18): eps-simplified arc length, eps = rel x RMS spread of the
                                   # plateau's wrist vertices; 0 = exact (the first E runs); offline option until G-a(eta) picks it
)

# v9 values that v10 fixes (brief §1, spec §3 / §6.1): Stage 0 / world branch / localiser exactly as the v9.6 smoke
V9_OVERRIDES: Dict = dict(
    prompt_proprio='absolute', hsmm_trainable_stage1='off', world_vit='frozen_copy', world_proj='fixed',
    patch_space='full', localizer_proj_dim=16, localizer='geometric', localizer_phase='static_only',
    localizer_metric='task_weighted', world_augment='off', world_image='invisible', extractor='plateau',
    distance='continuous', cfg_version='v10',
)

DEFAULT_KSP10: Dict = dict(C9.DEFAULT_KSP9)
DEFAULT_KSP10.update(V9_OVERRIDES)
DEFAULT_KSP10.update(V10_SWITCHES)

SWITCH_VALUES10 = dict(mem_split=('paired', 'pooled'), events=('on', 'off'), u_pe=('on', 'off'),
                       dup_norm=('on', 'off'), rope=('task', 'off'), prompt_pe=('absolute', 'none'),
                       query_world_token=('on', 'off'), query_coord_token=('on', 'off'),
                       prompt_self_layers=(0, 2), bias=('off', 'on'), coord_scheme=('world', 'ego_world'),
                       ego_metric=('task_weighted', 'pooled'))

# the ksp10_bpp_regression setting (spec §6.3, §13 last line): = the BPP R1 code path
BPP_SWITCHES10 = dict(mem_split='pooled', events='off', u_pe='off', dup_norm='off', rope='off', prompt_pe='absolute',
                      query_world_token='off', query_coord_token='off', prompt_self_layers=0, bias='off',
                      prompt_proprio='absolute', pt_jitter=0.0, coord_scheme='world')

DEFAULT_TRAIN10: Dict = dict(C9.DEFAULT_TRAIN9)
DEFAULT_TRAIN10.update(stage=1, stage1_event_losses='off')       # §6.2 / P5: Stage 1 = L_diff only


def resolve(user: Optional[dict] = None) -> dict:
    """DEFAULT_KSP10 updated with `user`; unknown keys and invalid values are errors."""
    base = dict(DEFAULT_KSP10)
    user = dict(user or {})
    unknown = set(user) - set(base)
    if unknown:
        raise ValueError(f'unknown ksp10 keys {sorted(unknown)}')
    base.update(user)
    for key, allowed in SWITCH_VALUES10.items():
        if base[key] not in allowed:
            raise ValueError(f'ksp10.{key} must be one of {allowed}, got {base[key]!r}')
    if base['coord'] != 'world':
        raise ValueError("ksp10.coord='time' (spec §9.7.1) is scheduled for the second implementation batch")
    # rope 'task' + prompt_pe 'absolute' is allowed (hybrid, spec §14, 2026-10-17): BPP's slots are added to the keys
    # (and once to the values) and the world coordinate additionally rotates q / k
    if base['coord_scheme'] == 'ego_world':       # v10.1 §15.1: the ego layer refines p, which needs the world layer
        if not world_branch_needed(base):
            raise ValueError("ksp10.coord_scheme='ego_world' needs the world branch (a switch that reads p / Stage 0)")
        if base['ego_key'] == base['world_key']:
            raise ValueError('ksp10.ego_key must be the wrist camera, not the world camera '
                             f"({base['world_key']!r})")
    if float(base['ego_simplify_rel']) < 0:
        raise ValueError('ksp10.ego_simplify_rel must be >= 0')
    if float(base['pt_jitter']) < 0:
        raise ValueError('ksp10.pt_jitter must be >= 0')
    if int(base['d_rope']) % 2 or int(base['d_rope']) <= 0:
        raise ValueError('ksp10.d_rope must be a positive even number')
    if base['extractor'] != 'plateau' or base['localizer'] != 'geometric':
        raise ValueError('ksp10 uses the v9.2 plateau extractor with the geometric localiser (Stage 0 as v9.6)')
    if base['world_vit'] != 'frozen_copy' or base['world_proj'] != 'fixed' or base['world_augment'] != 'off':
        raise ValueError('ksp10: the world branch is a frozen measurement (world_vit frozen_copy, world_proj fixed, '
                         'world_augment off; v9 §15.12.A / §15.13)')
    if base['hsmm_trainable_stage1'] != 'off':
        raise ValueError('ksp10: the HSMM is frozen in Stage 1 (v9 §15.15)')
    if base['prompt_proprio'] != 'absolute':
        raise ValueError('ksp10: the prompt content carries the absolute pose (v9 §15.16; spec §4.1)')
    # the ksp9 view must resolve too (ksp9 validates its own keys)
    C9.resolve(ksp9_view(base))
    return base


def resolve_train(user: Optional[dict] = None) -> dict:
    cfg = C9.resolve(user, DEFAULT_TRAIN10)
    if int(cfg['stage']) != 1:
        raise ValueError('ksp10 has no Stage 0 of its own: Stage 0 is ksp9_stage0 (loaded with init: stage0)')
    if cfg.get('stage1_event_losses', 'off') != 'off':
        raise ValueError('ksp10 Stage 1 loss = L_diff only (spec §6.2, P5)')
    return cfg


def world_branch_needed(cfg: dict) -> bool:
    """Anything that reads Stage 0 (plateaus, p_i, rho_i) or the localiser (p_t, static_t, w_t)."""
    return (cfg['events'] == 'on' or cfg['u_pe'] == 'on' or cfg['dup_norm'] == 'on' or cfg['rope'] == 'task'
            or cfg['query_world_token'] == 'on' or cfg['query_coord_token'] == 'on' or cfg['bias'] == 'on')


def query_localisation_needed(cfg: dict) -> bool:
    """The policy input depends on p_t / static_t / rho_t / w_t (training and evaluation)."""
    return (cfg['rope'] == 'task' or cfg['query_world_token'] == 'on' or cfg['query_coord_token'] == 'on'
            or cfg['bias'] == 'on')


def n_extra_query_tokens(cfg: dict) -> int:
    return int(cfg['query_world_token'] == 'on') + int(cfg['query_coord_token'] == 'on')


def uses_absolute_slots(cfg: dict) -> bool:
    """BPP's 50 learned slots on the prompt keys / values; independent of rope (hybrid, spec §14)."""
    return cfg['prompt_pe'] == 'absolute'


def type_embeddings_needed(cfg: dict) -> bool:
    """E_type (state / motion / event) exists with the paired memory (§4.6) or when event entries share the memory
    with pooled chunk entries (they must be told apart).                                          # FABLE-REVIEW"""
    return cfg['mem_split'] == 'paired' or cfg['events'] == 'on'


def is_bpp_equivalent(cfg: dict) -> bool:
    """ksp10_bpp_regression: every v10 switch off, BPP's absolute slots -> the BPP R1 computation (spec §6.3)."""
    return all(cfg[k] == v for k, v in BPP_SWITCHES10.items()) and not world_branch_needed(cfg)


def ksp9_view(cfg: dict) -> dict:
    """The dict KSP9ObsEncoder.__init__ receives: every ksp9 key of the v10 config, with
    events = 'on' iff the world branch is needed ('off' otherwise: no world ViT copy / HSMM / comparator modules),
    prompt_pe = 'absolute' (v10 never builds ksp9's TaskPE; the slots are used only when ksp10 says so),
    bias = the v10 bias switch (the v9 -beta|dp| path)."""
    out = {k: cfg[k] for k in C9.DEFAULT_KSP9 if k in cfg}
    out['events'] = 'on' if world_branch_needed(cfg) else 'off'
    out['prompt_pe'] = 'absolute'
    out['bias'] = cfg['bias']
    return out


def switches(cfg: dict) -> dict:
    """The resolved-config checklist of the runbook (Phase 0 item 4)."""
    keys = list(V10_SWITCHES) + list(V9_OVERRIDES)
    return {k: cfg[k] for k in keys if k in cfg}


__all__ = ['V10_SWITCHES', 'V9_OVERRIDES', 'DEFAULT_KSP10', 'DEFAULT_TRAIN10', 'SWITCH_VALUES10', 'BPP_SWITCHES10',
           'resolve', 'resolve_train', 'world_branch_needed', 'query_localisation_needed', 'n_extra_query_tokens',
           'uses_absolute_slots', 'type_embeddings_needed', 'is_bpp_equivalent', 'ksp9_view', 'switches']
