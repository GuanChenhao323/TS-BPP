"""v11 configuration (pure python): the fixed L2 block equals ksp10_L2_B_pooled.yaml, resolve() rules, the ksp10 view."""
from pathlib import Path

import pytest

yaml = pytest.importorskip('yaml')

from ksp10 import config as C10  # noqa: E402
from ksp11 import config as C  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
L2_YAML = ROOT / 'implementation' / 'ksp10' / 'configs' / 'ksp10_L2_B_pooled.yaml'


def test_l2_block_is_the_l2_yaml():
    enc = yaml.safe_load(L2_YAML.read_text())['encoder']
    resolved = C10.resolve(enc)
    for k, v in C.L2_SWITCHES.items():
        assert resolved[k] == v, k
    # every v10 switch the yaml sets is in the L2 block (pt_jitter / dup_pos_tol_m are tolerances, not switches)
    assert {k for k in enc if k in C10.V10_SWITCHES} - {'pt_jitter', 'dup_pos_tol_m'} <= set(C.L2_SWITCHES)
    # ego_metric only acts under coord_scheme ego_world (the L2 block has coord_scheme world)
    assert set(C10.SWITCH_VALUES10) - {'ego_metric'} <= set(C.L2_SWITCHES)
    v11 = C.resolve({})
    view = C.ksp10_view(v11)
    assert set(view) == set(C10.DEFAULT_KSP10)
    assert {k: view[k] for k in C10.V10_SWITCHES} == {k: resolved[k] for k in C10.V10_SWITCHES}


def test_defaults_are_the_brief_values():
    cfg = C.resolve({})
    assert C.slow_enabled(cfg) and cfg['kf_random'] == 2 and cfg['kf_wrist'] == 'grasp_release'
    assert (cfg['spatial_backbone'], cfg['spatial_input'], cfg['patch_budget'], cfg['patch_pool_grid']) == \
        ('dinov3_b16', 224, 2048, 7)
    assert (cfg['matcher_layers'], cfg['matcher_dim'], cfg['matcher_heads'], cfg['matcher_d_rope']) == (2, 384, 8, 16)
    assert (cfg['footprint_alpha0'], cfg['footprint_beta0'], cfg['explicit_max'], cfg['perceiver_queries']) == \
        (2.0, 0.0, 5, 4)
    assert (cfg['gate_init'], cfg['cand_gate'], cfg['cand_gate_bias0'], cfg['dual_softmax_tau']) == \
        ('zero_weight', 'on', -2.0, 0.1)
    assert cfg['kf_grip_delta'] == 0.01 and cfg['kf_cross_view'] == 'off' and cfg['allow_l2_override'] is False
    assert C.n_slow_tokens(cfg) == 4 + 2 * 5 and C.n_slow_tokens(C.resolve(dict(slow='off'))) == 0
    # v11.1 (spec §2.9)
    assert (cfg['corr'], cfg['corr_input'], cfg['corr_key_view'], cfg['corr_omega']) == ('frozen', 448, 'world', 'soft')
    assert (cfg['corr_tau'], cfg['corr_alpha'], cfg['corr_hard_thr']) == (0.05, 8.0, 0.25)
    assert (cfg['matcher_init'], cfg['readout_gate_input']) == ('zero_residual', 'off')
    assert C.corr_enabled(cfg) and not C.corr_aux(cfg) and C.corr_aux(C.resolve(dict(corr='learned_aux')))
    assert not C.corr_enabled(C.resolve(dict(corr='learned'))) and not C.corr_enabled(C.resolve(dict(slow='off')))
    assert not C.corr_enabled(C.resolve(dict(explicit_readout='off')))
    assert {k: v for k, v in C.DEFAULT_TRAIN11.items() if k != 'corr_weight'} == C10.DEFAULT_TRAIN10
    assert C.DEFAULT_TRAIN11['corr_weight'] == 1.0 and C.TRAIN11_KEYS == ('corr_weight',)
    assert C.cand_gate_enabled(cfg) and not C.cand_gate_enabled(C.resolve(dict(gate_init='one')))
    assert C.cand_gate_enabled(C.resolve(dict(gate_init='zero')))
    assert C.zero_init_new_cond(cfg) and not C.gates_learnable(cfg)          # Fable 2026-10-19: zero weights
    assert not C.zero_init_new_cond(C.resolve(dict(gate_init='zero')))
    assert not C.zero_init_new_cond(C.resolve(dict(gate_init='one')))
    assert not C.zero_init_new_cond(C.resolve(dict(slow='off')))
    assert C.wrist_view(cfg) and not C.wrist_view(C.resolve(dict(kf_wrist='none')))


def test_resolve_errors():
    for bad in (dict(nope=1), dict(slow='maybe'), dict(spatial_backbone='clip'), dict(spatial_input=196),
                dict(spatial_backbone='dinov2_b14'), dict(kf_candidates='strided'), dict(kf_cross_view='on'),
                dict(matcher_dim=380), dict(matcher_d_rope=50), dict(matcher_d_rope=3), dict(patch_pool_grid=5),
                dict(explicit_max=4), dict(kf_random=-1), dict(dual_softmax_tau=0.0), dict(kf_wrist='both'),
                dict(corr='aux'), dict(corr_input=336), dict(corr_input='448'), dict(corr_key_view='plate'),
                dict(corr_tau=0.0), dict(corr_tau=float('nan')), dict(corr_tau='low'), dict(corr_alpha=-1.0),
                dict(corr_omega='mask'), dict(corr_hard_thr=0.0), dict(corr_hard_thr=1.5), dict(matcher_init='zero'),
                dict(readout_gate_input=True), dict(corr='learned', corr_input=336)):
        with pytest.raises(ValueError):
            C.resolve(bad)
    assert C.resolve(dict(spatial_backbone='dinov2_b14', spatial_input=196))['spatial_input'] == 196
    assert C.resolve(dict(corr_input=224.0))['corr_input'] == 224 and C.resolve(dict(corr_alpha=0))['corr_alpha'] == 0


def test_corr_learned_is_v11_0_and_the_corr_geometry():
    """corr: learned = v11.0 exactly (spec §2.9): the v11.1 keys that change the v11.0 computation are forced to their
    v11.0 values whatever the config says; the other corr keys are unused there."""
    want = dict(corr_input=224, corr_key_view='raw', matcher_init='default', readout_gate_input='on')
    assert C.LEARNED_FORCED == want
    for user in (dict(corr='learned'), dict(corr='learned', corr_input=448, corr_key_view='world',
                                            matcher_init='zero_residual', readout_gate_input='off')):
        cfg = C.resolve(user)
        assert {k: cfg[k] for k in want} == want and cfg['corr'] == 'learned'
        assert C.resolve(cfg) == cfg                                  # the resolved dict resolves to itself
    for corr in ('frozen', 'learned_aux'):                            # nothing is forced off the v11.0 path
        cfg = C.resolve(dict(corr=corr, corr_input=224, corr_key_view='raw', readout_gate_input='on'))
        assert (cfg['corr_input'], cfg['corr_key_view'], cfg['readout_gate_input']) == (224, 'raw', 'on')
    assert (C.corr_grid(224), C.corr_grid(448)) == (14, 28)
    assert (C.corr_pixels('dinov3_b16', 448), C.corr_pixels('dinov3_b16', 224)) == (448, 224)
    assert (C.corr_pixels('dinov2_b14', 448), C.corr_pixels('dinov2_b14', 224)) == (392, 196)
    with pytest.raises(ValueError):
        C.corr_grid(336)


def test_resolve_train_carries_the_corr_weight():
    t = C.resolve_train({})
    assert t['corr_weight'] == 1.0 and {k: v for k, v in t.items() if k != 'corr_weight'} == C10.resolve_train({})
    t10, t11 = C.split_train(C.resolve_train(dict(corr_weight=0.5, log_every=7)))
    assert t11 == dict(corr_weight=0.5) and 'corr_weight' not in t10 and t10['log_every'] == 7
    assert t10 == C10.resolve_train(t10)                              # KSP10Policy accepts the split dict
    for bad in (dict(corr_weight=-1.0), dict(corr_weight=float('inf')), dict(nope=1)):
        with pytest.raises(ValueError):
            C.resolve_train(bad)


def test_l2_block_refuses_changes_unless_overridden():
    with pytest.raises(ValueError, match='L2 block'):
        C.resolve(dict(rope='off'))
    with pytest.raises(ValueError, match='L2 block'):
        C.resolve(dict(mem_split='paired'))
    C.resolve(dict(rope='task'))                       # equal to the block: allowed
    # ablation path: every v10 switch off through the ksp11 class needs slow off (no world branch)
    bpp = dict(C10.BPP_SWITCHES10, world_mask='off', allow_l2_override=True)
    with pytest.raises(ValueError, match='world branch'):
        C.resolve(bpp)
    cfg = C.resolve(dict(bpp, slow='off'))
    assert C10.is_bpp_equivalent(C.ksp10_view(cfg)) and not C.slow_enabled(cfg)
    # matcher RoPE needs p_t of the query rows
    with pytest.raises(ValueError, match='p_t'):
        C.resolve(dict(allow_l2_override=True, rope='off', query_world_token='off', query_coord_token='off'))
    C.resolve(dict(allow_l2_override=True, rope='off', query_world_token='off', query_coord_token='off',
                   matcher_rope='off'))


def test_switches_checklist():
    s = C.switches(C.resolve({}))
    assert set(C.V11_SWITCHES) <= set(s) and set(C.L2_SWITCHES) <= set(s) and 'world_image' in s
