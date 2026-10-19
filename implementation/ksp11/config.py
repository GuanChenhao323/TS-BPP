"""KSP v11 configuration (brief §1): DEFAULT_KSP11 = DEFAULT_KSP10 (Stage 0 / world branch / localiser as v9.6, every
v10 key) + the L2 block (`ksp10_L2_B_pooled`, FIXED) + the v11 slow-path switches (spec §5), the ksp10 view of a v11
config (what KSP10ObsEncoder.__init__ receives) and the validation rules.

Pure python (no torch). Every value Opus had to choose is marked `# FABLE-REVIEW` and listed in the worklog
(docs/collaboration/worklog/2026-10-18_opus_ksp11.md); the v11 switch defaults themselves are the brief's (§1).

The L2 block is the fast path of v11 (spec §1.1, P7): a v11 config may not change it unless `allow_l2_override: True`
(ablations only, e.g. ksp11_bpp_regression = every v10 switch off through the ksp11 class).
"""

from __future__ import annotations

from typing import Dict, Optional

from ksp10 import config as C10

# --------------------------------------------------------------------------------------------- the L2 block
# = the v10 switch block of implementation/ksp10/configs/ksp10_L2_B_pooled.yaml (+ its implicit coord_scheme world);
# implementation/ksp11/tests/test_config.py asserts the equality with the yaml
L2_SWITCHES: Dict = dict(mem_split='pooled', events='off', u_pe='off', dup_norm='on', rope='task', prompt_pe='none',
                         query_world_token='on', query_coord_token='on', prompt_self_layers=0, bias='off',
                         coord_scheme='world')

# --------------------------------------------------------------------------------------------- v11 switches
V11_SWITCHES: Dict = dict(
    slow='on',                     # §2 slow pathway on | 'off' = exactly L2 (same cond dim as L2)
    kf_candidates='events',        # §2.1 physical event candidates | 'strided' = second batch (§4.4), not built
    kf_random=2,                   # §2.1 R random control candidates (training: dataset rng; eval: sha256(prompt uid))
    kf_wrist='grasp_release',      # §2.2 wrist frames for grasp / release only | 'none' (no wrist view) | 'all'
    spatial_backbone='dinov3_b16',  # §1.2 frozen Phi: DINOv3 ViT-B/16 (timm) | 'dinov2_b14' (fallback, 196 px)
    spatial_weights='',            # local weights file (timm format); '' = env KSP11_SPATIAL_WEIGHTS (launcher fills it)
    spatial_input=224,             # Phi input side: 224 (dinov3_b16) / 196 (dinov2_b14) -> both a 14 x 14 grid
    patch_budget=2048,             # §2.6 N_tok = sum_c N_p(c) <= 2048 (agentview + wrist), else every frame -> 7 x 7
    patch_pool_grid=7,             # §2.6 pooled grid (2 x 2 average pooling of the 14 x 14 grid)
    matcher_layers=2,              # §2.3 matcher blocks (ablation m3: 3)
    matcher_dim=384,               # §1.3 D_m
    matcher_heads=8,               # §1.3 H_m (head dim 48)
    matcher_rope='on',             # §2.3 world-coordinate RoPE in the current -> key-frame cross-attention | 'off'
    matcher_d_rope=16,             # spec §2.3: the first 1/3 of the 48-d matcher head (8 frequency pairs, periods as L2);
                                   # Fable review 2026-10-18 of the brief's 32 (2/3 rotated left too little pure content)
    footprint_prior='on',          # §2.4 world-change footprint prior (alpha) + footprint token term | 'off'
    footprint_alpha0=2.0, footprint_beta0=0.0,          # §2.4 alpha, beta initial values (learnable)
    explicit_readout='on',         # §2.4 dual-softmax explicit correspondence slots | 'off' (a_2 frozen 0)
    explicit_max=5,                # §2.4 grasp / release / transit_start / transit_end + one random summary
    perceiver_queries=4,           # §2.5 K_s
    perceiver_layers=2,            # §2.5
    gate_init='zero_weight',       # §2.5 (Fable 2026-10-19, K11_P1_screen): gates fixed at 1 and the new U-Net cond
                                   # columns (slow Z / explicit R) zero-initialised = ControlNet zero WEIGHTS: step 0 = L2
                                   # and the slow pathway gets a gradient from step 1 | 'zero' = tanh gates a_1 = a_2 = 0
                                   # (deadlocks: W_new and the slow pathway get no gradient) | 'one' = constants 1 +
                                   # candidate gate fixed 1 (no zero-init of W_new)
    cand_gate='on',                # §2.2 candidate gate g_c = sigmoid(MLP_g(.) + b_g) | 'off' (g = 1)
    cand_gate_bias0=-2.0,          # §2.2 b_g initial value (KEMO negative bias)
    dual_softmax_tau=0.1,          # §2.4 tau initial value (log tau learnable)
    kf_grip_delta=0.01,            # §1.2 gripper-width hysteresis (oracle_events.gripper_events_from_width)
    kf_cross_view='off',           # §2.3 view pairing: current view v -> key frames of view v only ('on' = second batch)
)

SWITCH_VALUES11 = dict(slow=('on', 'off'), kf_candidates=('events',), kf_wrist=('grasp_release', 'none', 'all'),
                       spatial_backbone=('dinov3_b16', 'dinov2_b14'), matcher_rope=('on', 'off'),
                       footprint_prior=('on', 'off'), explicit_readout=('on', 'off'), gate_init=('zero_weight', 'zero', 'one'),
                       cand_gate=('on', 'off'), kf_cross_view=('off',))

SPATIAL_INPUT = dict(dinov3_b16=224, dinov2_b14=196)       # §1.2: both give 14 x 14 = 196 patches
SPATIAL_GRID = 14
N_EXPLICIT_KINDS = 4                                       # grasp, release, transit_start, transit_end (+ random)

DEFAULT_KSP11: Dict = dict(C10.DEFAULT_KSP10)
DEFAULT_KSP11.update(L2_SWITCHES)
DEFAULT_KSP11.update(V11_SWITCHES)
DEFAULT_KSP11['allow_l2_override'] = False

DEFAULT_TRAIN11: Dict = dict(C10.DEFAULT_TRAIN10)          # brief §1: unchanged (L_diff only, P10)

SECOND_BATCH = dict(kf_candidates=('strided', 'learned top-k candidates (spec §4.4 "strided", second batch)'),
                    kf_cross_view=('on', 'cross-view correspondence (spec §2.3 "left as an ablation")'))


def ksp10_view(cfg: dict) -> dict:
    """The dict KSP10ObsEncoder.__init__ receives: every ksp10 key of the v11 config (the L2 block + the inherited
    Stage 0 / world branch / localiser keys)."""
    return {k: cfg[k] for k in C10.DEFAULT_KSP10}


def resolve(user: Optional[dict] = None) -> dict:
    """DEFAULT_KSP11 updated with `user`; unknown keys, invalid values and changes of the L2 block (without
    allow_l2_override) are errors. The ksp10 view must resolve as well (ksp10 / ksp9 validate their own keys)."""
    base = dict(DEFAULT_KSP11)
    user = dict(user or {})
    unknown = set(user) - set(base)
    if unknown:
        raise ValueError(f'unknown ksp11 keys {sorted(unknown)}')
    if not bool(user.get('allow_l2_override', False)):
        changed = sorted(k for k in L2_SWITCHES if k in user and user[k] != L2_SWITCHES[k])
        if changed:
            raise ValueError(f'ksp11: the L2 block (fast path, spec §1.1 / P7) is fixed; {changed} differ from '
                             'ksp10_L2_B_pooled (set allow_l2_override: True for an ablation)')
    base.update(user)
    for key, (value, what) in SECOND_BATCH.items():
        if base[key] == value:
            raise ValueError(f"ksp11.{key}={value!r}: {what} is not built in this implementation batch")
    for key, allowed in SWITCH_VALUES11.items():
        if base[key] not in allowed:
            raise ValueError(f'ksp11.{key} must be one of {allowed}, got {base[key]!r}')
    want = SPATIAL_INPUT[base['spatial_backbone']]
    if int(base['spatial_input']) != want:
        raise ValueError(f"ksp11.spatial_input must be {want} for {base['spatial_backbone']} (a 14 x 14 patch grid), "
                         f"got {base['spatial_input']}")
    for key in ('kf_random', 'patch_budget', 'matcher_layers', 'matcher_dim', 'matcher_heads', 'perceiver_queries',
                'perceiver_layers', 'patch_pool_grid', 'matcher_d_rope'):
        if int(base[key]) != base[key] or int(base[key]) < (0 if key == 'kf_random' else 1):
            raise ValueError(f'ksp11.{key} must be a {"non-negative" if key == "kf_random" else "positive"} '
                             f'integer, got {base[key]!r}')
    g = int(base['patch_pool_grid'])
    if SPATIAL_GRID % g or g >= SPATIAL_GRID:
        raise ValueError(f'ksp11.patch_pool_grid must divide {SPATIAL_GRID} and be smaller (2 x 2 pooling -> 7)')
    if int(base['matcher_dim']) % int(base['matcher_heads']) or int(base['matcher_dim']) % 4:
        raise ValueError('ksp11.matcher_dim must be divisible by matcher_heads and by 4 (2-D sine-cosine PE)')
    head = int(base['matcher_dim']) // int(base['matcher_heads'])
    if int(base['matcher_d_rope']) % 2 or int(base['matcher_d_rope']) > head:
        raise ValueError(f'ksp11.matcher_d_rope must be even and <= the matcher head dim ({head})')
    if int(base['explicit_max']) != N_EXPLICIT_KINDS + 1:
        raise ValueError(f'ksp11.explicit_max is structural (grasp / release / transit_start / transit_end + one '
                         f'random summary = {N_EXPLICIT_KINDS + 1}), got {base["explicit_max"]}')
    if not float(base['dual_softmax_tau']) > 0 or not float(base['kf_grip_delta']) > 0:
        raise ValueError('ksp11.dual_softmax_tau and kf_grip_delta must be > 0')
    view = C10.resolve(ksp10_view(base))
    if base['slow'] == 'on':
        if not C10.world_branch_needed(view):
            raise ValueError('ksp11 slow pathway needs the world branch (Stage 0 phases / k / rho for the transit '
                             'candidates and the world-change footprints)')
        if base['matcher_rope'] == 'on' and not C10.query_localisation_needed(view):
            raise ValueError('ksp11 matcher_rope needs p_t of the query rows (a localising fast path)')
    return base


def resolve_train(user: Optional[dict] = None) -> dict:
    return C10.resolve_train(user)


def slow_enabled(cfg: dict) -> bool:
    return cfg['slow'] == 'on'


def n_slow_tokens(cfg: dict) -> int:
    """Extra U-Net cond tokens: K_s Perceiver tokens + 2 views x explicit_max explicit slots (0 with slow off)."""
    return int(cfg['perceiver_queries']) + 2 * int(cfg['explicit_max']) if slow_enabled(cfg) else 0


def wrist_view(cfg: dict) -> bool:
    """kf_wrist 'none' removes the wrist view from the slow pathway (no wrist key frames, no current wrist tokens;
    its explicit slots stay empty).                                                               # FABLE-REVIEW"""
    return cfg['kf_wrist'] != 'none'


def gates_learnable(cfg: dict) -> bool:
    return cfg['gate_init'] == 'zero'


def cand_gate_enabled(cfg: dict) -> bool:
    """gate_init 'one' fixes the candidate gate at 1 as well (brief §4); 'zero' / 'zero_weight' keep it."""
    return cfg['cand_gate'] == 'on' and cfg['gate_init'] in ('zero', 'zero_weight')


def zero_init_new_cond(cfg: dict) -> bool:
    """gate_init 'zero_weight' (Fable 2026-10-19): the U-Net cond Linear columns of the slow / explicit dims start at 0."""
    return slow_enabled(cfg) and cfg['gate_init'] == 'zero_weight'


def switches(cfg: dict) -> dict:
    """Resolved-config checklist (runbook Phase 0): the v11 switches, the L2 block and the fixed v9 keys."""
    keys = list(V11_SWITCHES) + list(L2_SWITCHES) + list(C10.V9_OVERRIDES) + ['allow_l2_override']
    return {k: cfg[k] for k in keys if k in cfg}


__all__ = ['L2_SWITCHES', 'V11_SWITCHES', 'SWITCH_VALUES11', 'SPATIAL_INPUT', 'SPATIAL_GRID', 'N_EXPLICIT_KINDS',
           'DEFAULT_KSP11', 'DEFAULT_TRAIN11', 'ksp10_view', 'resolve', 'resolve_train', 'slow_enabled',
           'n_slow_tokens', 'wrist_view', 'gates_learnable', 'cand_gate_enabled', 'switches']
