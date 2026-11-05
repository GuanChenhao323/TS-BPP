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
    assert (cfg['corr'], cfg['corr_input'], cfg['corr_key_view'], cfg['corr_omega']) == ('frozen', 224, 'world', 'soft')
    assert (cfg['corr_tau'], cfg['corr_alpha'], cfg['corr_hard_thr']) == (0.05, 8.0, 0.25)
    assert (cfg['matcher_init'], cfg['readout_gate_input']) == ('zero_residual', 'off')
    assert C.corr_enabled(cfg) and not C.corr_aux(cfg) and C.corr_aux(C.resolve(dict(corr='learned_aux')))
    assert not C.corr_enabled(C.resolve(dict(corr='learned'))) and not C.corr_enabled(C.resolve(dict(slow='off')))
    assert not C.corr_enabled(C.resolve(dict(explicit_readout='off')))
    assert {k: v for k, v in C.DEFAULT_TRAIN11.items() if k not in C.TRAIN11_KEYS} == C10.DEFAULT_TRAIN10
    assert C.DEFAULT_TRAIN11['corr_weight'] == 1.0 and C.TRAIN11_KEYS == ('corr_weight', 'obs_dropout', 'gate_weight',
                                                                         'servo_weight', 'servo_lr_scale')   # + v11.2, v12, v13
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
    want = dict(corr_input=224, corr_key_view='raw', matcher_init='default', readout_gate_input='on',
                footprint_rule='v11_0', corr_dst_frame='event', corr_dst_target='current',      # + v11.1b
                readout_offset='off')                                                           # + v11.2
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


def test_v11_1b_keys_defaults_validation_and_forcing():
    """v11.1b (brief M2 + amendment): defaults, the allowed values, types / ranges (stored as int / float), the v11.1
    values reachable, corr: learned forcing footprint_rule / corr_dst_frame / corr_dst_target (not kf_event_rule)."""
    cfg = C.resolve({})
    assert {k: cfg[k] for k in C.V11B_KEYS} == dict(
        kf_event_rule='v11_1', kf_grip_open_frac=0.5, kf_grip_min_dwell=10, footprint_rule='v11_1c',
        footprint_tau_hold=2.0, corr_dst_frame='run_start', corr_dst_target='next_rest', corr_rest_window=20,
        corr_rest_eps=0.002)
    assert set(C.V11B_KEYS) <= set(C.V11_SWITCHES) and set(C.V11B_KEYS) <= set(C.switches(cfg))
    assert (C.SWITCH_VALUES11['kf_event_rule'], C.SWITCH_VALUES11['footprint_rule']) == (('v11_1', 'v11_0'),
                                                                                        ('v11_1c', 'v11_1b', 'v11_1', 'v11_0'))
    assert (C.SWITCH_VALUES11['corr_dst_frame'], C.SWITCH_VALUES11['corr_dst_target']) == (('run_start', 'event'),
                                                                                           ('next_rest', 'current'))
    old = C.resolve(dict(C.V11_1_VALUES))                                 # the v11.1 behaviour stays reachable
    assert {k: old[k] for k in C.V11_1_VALUES} == C.V11_1_VALUES
    assert C.event_config(cfg) == dict(rule='v11_1', open_frac=0.5, min_dwell=10)
    assert C.event_config(old) == dict(rule='v11_0', open_frac=0.5, min_dwell=10)
    for bad in (dict(kf_event_rule='v11_2'), dict(kf_grip_open_frac=1.5), dict(kf_grip_open_frac=-0.1),
                dict(kf_grip_open_frac='half'), dict(kf_grip_open_frac=True), dict(kf_grip_open_frac=float('nan')),
                dict(kf_grip_min_dwell=-1), dict(kf_grip_min_dwell=2.5), dict(kf_grip_min_dwell='10'),
                dict(kf_grip_min_dwell=True), dict(footprint_rule='v11_2'), dict(footprint_tau_hold=0.0),
                dict(footprint_tau_hold=-1.0), dict(footprint_tau_hold=float('inf')), dict(corr_dst_frame='grasp'),
                dict(corr_dst_target='rest'), dict(corr_rest_window=0), dict(corr_rest_window=1.5),
                dict(corr_rest_eps=0.0), dict(corr_rest_eps=None)):
        with pytest.raises(ValueError):
            C.resolve(bad)
    c2 = C.resolve(dict(kf_grip_open_frac=1, kf_grip_min_dwell=0.0, footprint_tau_hold=3, corr_rest_window=5.0))
    assert (c2['kf_grip_open_frac'], c2['kf_grip_min_dwell'], c2['footprint_tau_hold'], c2['corr_rest_window']) == \
        (1.0, 0, 3.0, 5) and type(c2['kf_grip_min_dwell']) is int and type(c2['kf_grip_open_frac']) is float
    assert C.resolve(c2) == c2                                            # the resolved dict resolves to itself
    learned = C.resolve(dict(corr='learned', footprint_rule='v11_1b', corr_dst_frame='run_start',
                             corr_dst_target='next_rest', kf_event_rule='v11_1'))
    assert (learned['footprint_rule'], learned['corr_dst_frame'], learned['corr_dst_target']) == \
        ('v11_0', 'event', 'current') and learned['kf_event_rule'] == 'v11_1'
    for corr in ('frozen', 'learned_aux'):                                # not forced off the v11.0 path
        k = C.resolve(dict(corr=corr, footprint_rule='v11_0', corr_dst_frame='event', corr_dst_target='current'))
        assert (k['footprint_rule'], k['corr_dst_frame'], k['corr_dst_target']) == ('v11_0', 'event', 'current')
    # a config without the v11.1b keys (a pre-v11.1b checkpoint) is named by missing_v11b
    assert C.missing_v11b(None) == list(C.V11B_KEYS) and C.missing_v11b(dict(cfg)) == []
    assert C.missing_v11b(dict(kf_event_rule='v11_0')) == [k for k in C.V11B_KEYS if k != 'kf_event_rule']


def test_v11_2_keys_defaults_validation_and_forcing():
    """v11.2 (brief M3): readout_offset off / corr_camera None / train obs_dropout 0.0 by default (= v11.1b); readout_offset
    on needs corr_camera and the v11.1 explicit path; corr: learned forces it off; corr_camera is a path string (its file
    is opened by the encoder, never by resolve); obs_dropout is a number in [0, 1)."""
    cfg = C.resolve({})
    assert {k: cfg[k] for k in C.V112_KEYS} == dict(readout_offset='off', corr_camera=None)
    assert set(C.V112_KEYS) <= set(C.V11_SWITCHES) and set(C.V112_KEYS) <= set(C.switches(cfg))
    assert C.SWITCH_VALUES11['readout_offset'] == ('off', 'on') and not C.offset_enabled(cfg)
    on = C.resolve(dict(readout_offset='on', corr_camera='labels/cam_agentview.npz'))     # no file needed here
    assert C.offset_enabled(on) and on['corr_camera'] == 'labels/cam_agentview.npz' and C.resolve(on) == on
    assert C.offset_enabled(C.resolve(dict(readout_offset='on', corr_camera='/x.npz', corr='learned_aux')))
    for bad in (dict(readout_offset='on'), dict(readout_offset=True, corr_camera='/x.npz'),
                dict(readout_offset='yes', corr_camera='/x.npz'), dict(corr_camera=''), dict(corr_camera='  '),
                dict(corr_camera=3), dict(readout_offset='on', corr_camera='/x.npz', slow='off'),
                dict(readout_offset='on', corr_camera='/x.npz', explicit_readout='off')):
        with pytest.raises(ValueError):
            C.resolve(bad)
    with pytest.raises(ValueError, match='corr_camera'):
        C.resolve(dict(readout_offset='on'))
    # corr: learned (v11.0) forces readout_offset off - also without a camera
    for user in (dict(corr='learned', readout_offset='on'), dict(corr='learned', readout_offset='on', corr_camera='/x')):
        lr = C.resolve(user)
        assert lr['readout_offset'] == 'off' and not C.offset_enabled(lr)
    assert C.resolve(dict(corr_camera='/x.npz'))['readout_offset'] == 'off'               # unused camera: allowed
    # a config without the v11.2 keys (every pre-v11.2 checkpoint) resolves to the v11.1b behaviour
    assert C.missing_v11b(dict(cfg)) == [] and not C.offset_enabled(C.resolve({k: v for k, v in cfg.items()
                                                                                if k not in C.V112_KEYS}))
    # train key obs_dropout
    t = C.resolve_train({})
    assert t['obs_dropout'] == 0.0 and C.split_train(t)[1] == dict(corr_weight=1.0, obs_dropout=0.0,
                                                                                   gate_weight=0.1, servo_weight=1.0,
                                                                                   servo_lr_scale=1.0)
    t10, t11 = C.split_train(C.resolve_train(dict(obs_dropout=0.3)))
    assert t11['obs_dropout'] == 0.3 and 'obs_dropout' not in t10 and t10 == C10.resolve_train(t10)
    assert C.resolve_train(dict(obs_dropout=0))['obs_dropout'] == 0.0 and type(C.resolve_train(dict(obs_dropout=0))[
        'obs_dropout']) is float
    for bad in (1.0, 1.5, -0.1, float('nan'), True, '0.3', None):
        with pytest.raises(ValueError, match='obs_dropout'):
            C.resolve_train(dict(obs_dropout=bad))


def test_v11_3_z_source_defaults_validation_and_forcing():
    """v11.3 (brief M4): z_source current (= v11.2) by default; prompt / off need the slow pathway; off also needs the
    explicit readout (else the slow pathway has no output); corr: learned forces current; the cond layout
    (n_slow_tokens) never changes; a config without the key (pre-v11.3) is 'current'."""
    cfg = C.resolve({})
    assert C.V113_KEYS == ('z_source',) and cfg['z_source'] == 'current' and C.z_source(cfg) == 'current'
    assert set(C.V113_KEYS) <= set(C.V11_SWITCHES) and set(C.V113_KEYS) <= set(C.switches(cfg))
    assert C.SWITCH_VALUES11['z_source'] == ('current', 'prompt', 'off')
    assert C.LEARNED_FORCED_V113 == dict(z_source='current') and 'z_source' not in C.LEARNED_FORCED
    assert C.z_source({}) == 'current' and C.z_source({k: v for k, v in cfg.items() if k != 'z_source'}) == 'current'
    for z in ('prompt', 'off'):
        for extra in ({}, dict(corr='learned_aux'), dict(corr='learned_aux', readout_offset='on', corr_camera='/x.npz')):
            c = C.resolve(dict(extra, z_source=z))
            assert c['z_source'] == z and C.z_source(c) == z and C.resolve(c) == c
            assert C.n_slow_tokens(c) == C.n_slow_tokens(cfg) == 4 + 2 * 5
        lr = C.resolve(dict(corr='learned', z_source=z))                      # v11.0: R reads Qp itself
        assert lr['z_source'] == 'current' and C.resolve(lr) == lr
        with pytest.raises(ValueError, match='slow'):
            C.resolve(dict(z_source=z, slow='off'))
    assert C.resolve(dict(z_source='prompt', explicit_readout='off'))['z_source'] == 'prompt'
    with pytest.raises(ValueError, match='explicit_readout'):
        C.resolve(dict(z_source='off', explicit_readout='off'))
    assert C.resolve(dict(z_source='current', slow='off'))['z_source'] == 'current'          # L2 regression pin
    for bad in ('none', 'Off', True, None, 0):
        with pytest.raises(ValueError, match='z_source'):
            C.resolve(dict(z_source=bad))


def test_resolve_train_carries_the_corr_weight():
    t = C.resolve_train({})
    assert t['corr_weight'] == 1.0 and {k: v for k, v in t.items() if k not in C.TRAIN11_KEYS} == C10.resolve_train({})
    t10, t11 = C.split_train(C.resolve_train(dict(corr_weight=0.5, log_every=7)))
    assert t11 == dict(corr_weight=0.5, obs_dropout=0.0, gate_weight=0.1, servo_weight=1.0, servo_lr_scale=1.0) \
        and 'corr_weight' not in t10 and t10['log_every'] == 7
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


def test_v12_defaults_validation_and_forcing():
    """v12 (brief M6): gate_mode v11 / gate_tau_sel 0.1 / servo_residual off by default (= v11.3); gate_mode v12 needs the
    v11.1 explicit path and a learnable candidate gate; servo_residual on needs readout_offset on; corr: learned forces
    both off (LEARNED_FORCED_V12, LEARNED_FORCED / _V113 unchanged); gate_tau_sel a finite number > 0; the train key
    gate_weight 0.1, a finite number >= 0; a pre-v12 dict reads as v11 / off."""
    cfg = C.resolve({})
    assert C.V12_KEYS == ('gate_mode', 'gate_tau_sel', 'servo_residual') and set(C.V12_KEYS) <= set(C.V11_SWITCHES)
    assert (cfg['gate_mode'], cfg['gate_tau_sel'], cfg['servo_residual']) == ('v11', 0.1, 'off')
    assert C.gate_mode(cfg) == 'v11' and not C.servo_enabled(cfg) and set(C.V12_KEYS) <= set(C.switches(cfg))
    assert C.gate_mode({}) == 'v11' and not C.servo_enabled(dict(slow='on'))
    assert C.SWITCH_VALUES11['gate_mode'] == ('v11', 'v12') and C.SWITCH_VALUES11['servo_residual'] == ('off', 'on')
    assert C.LEARNED_FORCED_V12 == dict(gate_mode='v11', servo_residual='off')
    assert 'gate_mode' not in C.LEARNED_FORCED and 'gate_mode' not in C.LEARNED_FORCED_V113
    off = dict(corr='learned_aux', readout_offset='on', corr_camera='/x.npz')
    for extra in ({}, dict(corr='learned_aux'), off):
        c = C.resolve(dict(extra, gate_mode='v12'))
        assert C.gate_mode(c) == 'v12' and C.resolve(c) == c and C.n_slow_tokens(c) == C.n_slow_tokens(cfg)
    c = C.resolve(dict(off, gate_mode='v12', servo_residual='on', gate_tau_sel=0.05, matcher_init='default'))
    assert C.servo_enabled(c) and c['gate_tau_sel'] == 0.05 and C.resolve(c) == c
    assert C.servo_enabled(C.resolve(dict(off, servo_residual='on')))                    # the servo without B
    lr = C.resolve(dict(off, corr='learned', gate_mode='v12', servo_residual='on'))      # forced off (and no offset)
    assert (lr['gate_mode'], lr['servo_residual'], lr['readout_offset']) == ('v11', 'off', 'off') and C.resolve(lr) == lr
    for bad in (dict(slow='off'), dict(explicit_readout='off'), dict(cand_gate='off'), dict(gate_init='one')):
        with pytest.raises(ValueError, match='gate_mode v12'):
            C.resolve(dict(bad, gate_mode='v12'))
    for bad in ({}, dict(corr='learned_aux')):
        with pytest.raises(ValueError, match='servo_residual on needs readout_offset'):
            C.resolve(dict(bad, servo_residual='on'))
    for k, bad in (('gate_mode', 'v13'), ('gate_mode', True), ('servo_residual', True), ('servo_residual', 'yes')):
        with pytest.raises(ValueError, match=k):
            C.resolve({k: bad})
    for bad in (0.0, -0.1, float('nan'), float('inf'), True, '0.1', None):
        with pytest.raises(ValueError, match='gate_tau_sel'):
            C.resolve(dict(gate_tau_sel=bad))
    assert type(C.resolve(dict(gate_tau_sel=1))['gate_tau_sel']) is float
    t = C.resolve_train({})
    assert t['gate_weight'] == 0.1 and C.DEFAULT_TRAIN11['gate_weight'] == 0.1
    assert C.resolve_train(dict(gate_weight=0))['gate_weight'] == 0.0
    t10, t11 = C.split_train(C.resolve_train(dict(gate_weight=0.3)))
    assert t11['gate_weight'] == 0.3 and 'gate_weight' not in t10 and t10 == C10.resolve_train(t10)
    for bad in (-0.1, float('nan'), float('inf'), True, '0.1', None):
        with pytest.raises(ValueError, match='gate_weight'):
            C.resolve_train(dict(gate_weight=bad))


V13 = dict(corr='learned_aux', kf_select='next', servo_residual='on', servo_version='v13', z_source='off', matcher='off',
           corr_camera='labels/cam_agentview.npz')


def test_v13_defaults_validation_and_forcing():
    """v13 (brief M7): kf_select argmax / matcher on / servo_version v12 / servo_grip_thr 0.06 and train servo_weight 1.0 by
    default (= v12); a dict without the keys reads the same; the v13 servo needs corr_camera (not readout_offset) and
    builds the explicit path even with explicit_readout off (then z_source off is allowed); matcher off needs z_source
    off; kf_select next needs the explicit path and gate_mode v11; corr: learned forces argmax / matcher on; every new
    value is validated."""
    cfg = C.resolve({})
    assert C.V13_KEYS == ('kf_select', 'matcher', 'servo_version', 'servo_grip_thr', 'servo_apply')
    assert set(C.V13_KEYS) <= set(C.V11_SWITCHES) and set(C.V13_KEYS) <= set(C.switches(cfg))
    assert {k: cfg[k] for k in C.V13_KEYS} == dict(kf_select='argmax', matcher='on', servo_version='v12',
                                                    servo_grip_thr=0.06, servo_apply='output')
    assert (C.SWITCH_VALUES11['kf_select'], C.SWITCH_VALUES11['matcher'], C.SWITCH_VALUES11['servo_version'],
            C.SWITCH_VALUES11['servo_apply']) == (('argmax', 'next'), ('on', 'off'), ('v12', 'v13', 'v14'),
                                                  ('output', 'input'))      # brief M10: + v14
    old = {k: v for k, v in cfg.items() if k not in C.V13_KEYS}                      # a pre-v13 dict
    assert (C.kf_select(old), C.matcher_enabled(old), C.servo_version(old)) == ('argmax', True, 'v12')
    assert C.servo_apply(old) == C.servo_apply(cfg) == 'output'                       # the M6 hook
    assert not C.servo13_enabled(old) and not C.ee_needed(old) and C.corr_enabled(old) == C.corr_enabled(cfg)
    assert C.LEARNED_FORCED_V13 == dict(kf_select='argmax', matcher='on') and 'kf_select' not in C.LEARNED_FORCED_V12
    # pinned defaults resolve to exactly the default dict (every switch off = v12)
    assert C.resolve(dict(kf_select='argmax', matcher='on', servo_version='v12', servo_grip_thr=0.06,
                          servo_apply='output')) == cfg
    # servo_apply input (Fable 2026-10-30): where the shift enters the diffusion head only - the same derived switches,
    # for either servo version, and ignored with the servo off (the scheduler's prediction_type is KSP11Policy's check)
    for extra in (dict(V13), dict(readout_offset='on', corr_camera='/x.npz', servo_residual='on'), {}):
        a, b = C.resolve(dict(extra, servo_apply='input')), C.resolve(extra)
        assert C.servo_apply(a) == 'input' and {k: v for k, v in a.items() if k != 'servo_apply'} == \
            {k: v for k, v in b.items() if k != 'servo_apply'}
        assert (C.servo_enabled(a), C.servo13_enabled(a), C.ee_needed(a), C.n_slow_tokens(a)) == \
            (C.servo_enabled(b), C.servo13_enabled(b), C.ee_needed(b), C.n_slow_tokens(b))
    # the v13 screen: e needed without readout_offset, the explicit path built, the cond layout unchanged
    c = C.resolve(V13)
    assert C.servo13_enabled(c) and C.ee_needed(c) and not C.offset_enabled(c) and C.corr_enabled(c) and C.corr_aux(c)
    assert C.kf_select(c) == 'next' and not C.matcher_enabled(c) and C.resolve(c) == c
    assert C.n_slow_tokens(c) == C.n_slow_tokens(cfg)
    r0 = C.resolve(dict(V13, explicit_readout='off'))                                  # the servo alone (R stays 0)
    assert C.corr_enabled(r0) and C.corr_aux(r0) and r0['z_source'] == 'off' and C.n_slow_tokens(r0) == C.n_slow_tokens(cfg)
    assert not C.corr_enabled(C.resolve(dict(explicit_readout='off')))                 # without the v13 servo: as before
    # the v12 servo keeps its rule (readout_offset on) and its message; v13 needs the camera only
    v12 = C.resolve(dict(readout_offset='on', corr_camera='/x.npz', servo_residual='on', servo_version='v12'))
    assert C.servo_enabled(v12) and not C.servo13_enabled(v12) and C.ee_needed(v12)
    with pytest.raises(ValueError, match='servo_residual on needs readout_offset'):
        C.resolve(dict(servo_residual='on', servo_version='v12', corr_camera='/x.npz'))
    with pytest.raises(ValueError, match='corr_camera'):
        C.resolve(dict(V13, corr_camera=None))
    with pytest.raises(ValueError, match='slow'):
        C.resolve(dict(servo_residual='on', servo_version='v13', corr_camera='/x.npz', slow='off'))
    assert C.servo13_enabled(C.resolve(dict(servo_residual='on', servo_version='v13', corr_camera='/x.npz')))
    # matcher off needs z_source off; kf_select next needs the explicit path and gate_mode v11
    for z in ('current', 'prompt'):
        with pytest.raises(ValueError, match='matcher off needs z_source off'):
            C.resolve(dict(matcher='off', z_source=z))
    assert not C.matcher_enabled(C.resolve(dict(matcher='off', z_source='off')))
    with pytest.raises(ValueError, match='gate_mode v12'):
        C.resolve(dict(kf_select='next', gate_mode='v12'))
    with pytest.raises(ValueError, match='explicit path'):
        C.resolve(dict(kf_select='next', explicit_readout='off'))
    assert C.kf_select(C.resolve(dict(kf_select='next'))) == 'next'                    # alone (frozen corr, Z on)
    with pytest.raises(ValueError, match='p_t'):                                       # a fast path without p_t
        C.resolve(dict(allow_l2_override=True, rope='off', query_world_token='off', query_coord_token='off',
                       matcher_rope='off', kf_select='next'))
    # z_source off + explicit_readout off: an error without the v13 servo (message unchanged), allowed with it
    with pytest.raises(ValueError, match='explicit_readout'):
        C.resolve(dict(z_source='off', explicit_readout='off'))
    with pytest.raises(ValueError, match='explicit_readout'):
        C.resolve(dict(z_source='off', explicit_readout='off', servo_residual='on', servo_version='v12',
                       readout_offset='on', corr_camera='/x.npz'))
    # corr: learned (v11.0) forces argmax / matcher on (and z_source current, servo off): no conflict left
    lr = C.resolve(dict(V13, corr='learned'))
    assert (lr['kf_select'], lr['matcher'], lr['z_source'], lr['servo_residual']) == ('argmax', 'on', 'current', 'off')
    assert C.resolve(lr) == lr and not C.corr_enabled(lr)
    for k, bad in (('kf_select', 'nearest'), ('kf_select', True), ('matcher', 'no'), ('matcher', False),
                   ('servo_version', 'v15'), ('servo_version', 13), ('servo_apply', 'both'), ('servo_apply', True),
                   ('servo_apply', None)):
        with pytest.raises(ValueError, match=k):
            C.resolve({k: bad})
    for bad in (0.0, -0.01, float('nan'), float('inf'), True, '0.06', None):
        with pytest.raises(ValueError, match='servo_grip_thr'):
            C.resolve(dict(servo_grip_thr=bad))
    assert type(C.resolve(dict(servo_grip_thr=1))['servo_grip_thr']) is float
    # train servo_weight: 1.0 by default, a finite number >= 0 (0 = L_servo logged, not in the loss)
    t = C.resolve_train({})
    assert t['servo_weight'] == 1.0 and C.DEFAULT_TRAIN11['servo_weight'] == 1.0
    assert C.resolve_train(dict(servo_weight=0))['servo_weight'] == 0.0
    t10, t11 = C.split_train(C.resolve_train(dict(servo_weight=0.25)))
    assert t11['servo_weight'] == 0.25 and 'servo_weight' not in t10 and t10 == C10.resolve_train(t10)
    for bad in (-0.1, float('nan'), float('inf'), True, '1.0', None):
        with pytest.raises(ValueError, match='servo_weight'):
            C.resolve_train(dict(servo_weight=bad))
    # train servo_lr_scale (Fable 2026-10-30): 1.0 by default (= BPP's optimizer), a finite number > 0; split with the v11 keys
    assert t['servo_lr_scale'] == 1.0 and C.DEFAULT_TRAIN11['servo_lr_scale'] == 1.0 and 'servo_lr_scale' in C.TRAIN11_KEYS
    t10, t11 = C.split_train(C.resolve_train(dict(servo_lr_scale=20)))
    assert t11['servo_lr_scale'] == 20.0 and type(t11['servo_lr_scale']) is float and 'servo_lr_scale' not in t10
    assert t10 == C10.resolve_train(t10)
    for bad in (0, 0.0, -1.0, float('nan'), float('inf'), True, '20', None):
        with pytest.raises(ValueError, match='servo_lr_scale'):
            C.resolve_train(dict(servo_lr_scale=bad))


V14 = dict(V13, servo_version='v14')


def test_v14_defaults_validation_and_forcing():
    """v14 (brief M10): servo_dims xy / servo_rot learned by default (a dict without them reads the same) and IGNORED
    unless servo_version v14 (every v12 / v13 config resolves to the same derived switches with any value); servo_version
    v14 shares v13's rules (slow on, corr_camera, readout_offset may stay off, the explicit path also with
    explicit_readout off, z_source off allowed there); servo_gated_enabled = v13 | v14; corr: learned forces the servo
    off; every new value is validated and the error names the key."""
    cfg = C.resolve({})
    assert C.V14_KEYS == ('servo_dims', 'servo_rot', 'servo_z_at', 'servo_point')
    assert set(C.V14_KEYS) <= set(C.V11_SWITCHES)
    assert set(C.V14_KEYS) <= set(C.switches(cfg)) and not set(C.V14_KEYS) & set(C.V13_KEYS)
    assert (cfg['servo_dims'], cfg['servo_rot']) == ('xy', 'learned')
    assert C.SWITCH_VALUES11['servo_dims'] == ('xy', 'xyz') and C.SWITCH_VALUES11['servo_rot'] == ('learned', 'off')
    assert C.SERVO_GATED_VERSIONS == ('v13', 'v14')
    old = {k: v for k, v in cfg.items() if k not in C.V14_KEYS}                       # a pre-v14 dict
    assert (C.servo_dims(old), C.servo_rot(old)) == ('xy', 'learned')
    assert not C.servo14_enabled(old) and not C.servo_gated_enabled(old)
    assert C.resolve(dict(servo_dims='xy', servo_rot='learned')) == cfg                 # pinned defaults = defaults
    # ignored unless v14: the same derived switches with any value (v12 / v13 / off)
    for extra in (dict(V13), dict(readout_offset='on', corr_camera='/x.npz', servo_residual='on'), {}):
        ref = C.resolve(extra)
        for d, r in (('xyz', 'off'), ('xy', 'off'), ('xyz', 'learned')):
            a = C.resolve(dict(extra, servo_dims=d, servo_rot=r))
            assert {k: v for k, v in a.items() if k not in C.V14_KEYS} == \
                {k: v for k, v in ref.items() if k not in C.V14_KEYS}
            assert (C.servo_enabled(a), C.servo13_enabled(a), C.servo14_enabled(a), C.servo_gated_enabled(a),
                    C.ee_needed(a), C.corr_enabled(a), C.n_slow_tokens(a)) == \
                (C.servo_enabled(ref), C.servo13_enabled(ref), C.servo14_enabled(ref), C.servo_gated_enabled(ref),
                 C.ee_needed(ref), C.corr_enabled(ref), C.n_slow_tokens(ref))
    assert C.servo13_enabled(C.resolve(V13)) and C.servo_gated_enabled(C.resolve(V13))
    assert not C.servo14_enabled(C.resolve(V13))
    # the v14 screen: v13's derived switches with the v14 head
    c = C.resolve(V14)
    assert C.servo14_enabled(c) and C.servo_gated_enabled(c) and not C.servo13_enabled(c) and C.servo_enabled(c)
    assert C.ee_needed(c) and not C.offset_enabled(c) and C.corr_enabled(c) and C.corr_aux(c) and C.resolve(c) == c
    assert C.kf_select(c) == 'next' and not C.matcher_enabled(c) and C.n_slow_tokens(c) == C.n_slow_tokens(cfg)
    z = C.resolve(dict(V14, servo_dims='xyz', servo_rot='off'))
    assert (C.servo_dims(z), C.servo_rot(z)) == ('xyz', 'off') and C.servo14_enabled(z)
    r0 = C.resolve(dict(V14, explicit_readout='off'))                                  # the servo alone (R stays 0)
    assert C.corr_enabled(r0) and r0['z_source'] == 'off' and C.n_slow_tokens(r0) == C.n_slow_tokens(cfg)
    with pytest.raises(ValueError, match='corr_camera'):
        C.resolve(dict(V14, corr_camera=None))
    with pytest.raises(ValueError, match=r'servo_version v14\) needs the slow'):
        C.resolve(dict(servo_residual='on', servo_version='v14', corr_camera='/x.npz', slow='off'))
    with pytest.raises(ValueError, match=r'servo_version v13\) needs corr_camera'):     # v13's message names v13
        C.resolve(dict(V13, corr_camera=None))
    assert C.servo14_enabled(C.resolve(dict(servo_residual='on', servo_version='v14', corr_camera='/x.npz')))
    lr = C.resolve(dict(V14, corr='learned'))                                          # v11.0: the servo forced off
    assert lr['servo_residual'] == 'off' and not C.servo14_enabled(lr) and not C.servo_gated_enabled(lr)
    for k, bad in (('servo_dims', 'z'), ('servo_dims', 'xz'), ('servo_dims', True), ('servo_dims', None),
                   ('servo_rot', 'on'), ('servo_rot', False), ('servo_rot', 0)):
        with pytest.raises(ValueError, match=k):
            C.resolve({k: bad})


def test_v14_servo_z_at_default_validation_and_ignored_outside_v14():
    """brief M11: servo_z_at chunk by default (a dict without it reads chunk: every M10 checkpoint config resolves to
    M10's rule), 'event' accepted, anything else refused naming the key; ignored unless servo_version v14 (every other
    derived switch identical with either value, under v12 / v13 / off / v14); the pinned default = the default."""
    cfg = C.resolve({})
    assert cfg['servo_z_at'] == 'chunk' == C.DEFAULT_KSP11['servo_z_at'] and C.servo_z_at(cfg) == 'chunk'
    assert C.SWITCH_VALUES11['servo_z_at'] == ('chunk', 'event') and 'servo_z_at' in C.switches(cfg)
    assert C.servo_z_at({k: v for k, v in cfg.items() if k != 'servo_z_at'}) == 'chunk'           # a pre-M11 dict
    assert C.resolve(dict(servo_z_at='chunk')) == cfg
    for extra in ({}, dict(V13), dict(V14), dict(V14, servo_dims='xyz')):
        a, b = C.resolve(dict(extra, servo_z_at='chunk')), C.resolve(dict(extra, servo_z_at='event'))
        assert {k: v for k, v in a.items() if k != 'servo_z_at'} == {k: v for k, v in b.items() if k != 'servo_z_at'}
        assert (C.servo_z_at(a), C.servo_z_at(b)) == ('chunk', 'event')
        assert C.servo14_enabled(a) == C.servo14_enabled(b) and C.n_slow_tokens(a) == C.n_slow_tokens(b)
    ev = C.resolve(dict(V14, servo_z_at='event'))
    assert C.servo14_enabled(ev) and C.servo_z_at(ev) == 'event' and C.resolve(ev) == ev
    assert C.resolve(dict(V14, servo_z_at='event', corr='learned'))['servo_residual'] == 'off'    # v11.0: no servo
    for bad in ('step', 'events', 'Event', True, None, 0):
        with pytest.raises(ValueError, match='servo_z_at'):
            C.resolve(dict(V14, servo_z_at=bad))


def test_v14_servo_point_default_validation_and_ignored_outside_v14():
    """brief M12: servo_point soft by default (a dict without it reads soft: every M10 / M11 checkpoint config resolves
    to the m_soft point), the five rules accepted (= keyframes.SERVO_POINT_RULES), anything else refused naming the key;
    ignored unless servo_version v14 (every other derived switch identical with any value, under v12 / v13 / off / v14);
    the pinned default = the default."""
    from ksp11 import keyframes as KF
    cfg = C.resolve({})
    assert cfg['servo_point'] == 'soft' == C.DEFAULT_KSP11['servo_point'] and C.servo_point(cfg) == 'soft'
    assert C.SWITCH_VALUES11['servo_point'] == KF.SERVO_POINT_RULES == ('soft', 'hard', 'local3', 'local5', 'prior5',
                                                                        'p2p')                  # brief M15: + p2p
    assert 'servo_point' in C.switches(cfg) and 'servo_point' in C.V14_KEYS
    assert C.servo_point({k: v for k, v in cfg.items() if k != 'servo_point'}) == 'soft'          # a pre-M12 dict
    assert C.resolve(dict(servo_point='soft')) == cfg
    for extra in ({}, dict(V13), dict(V14), dict(V14, servo_dims='xyz', servo_z_at='event')):
        ref = C.resolve(dict(extra, servo_point='soft'))
        for rule in KF.SERVO_POINT_RULES:
            a = C.resolve(dict(extra, servo_point=rule))
            assert {k: v for k, v in a.items() if k != 'servo_point'} == \
                {k: v for k, v in ref.items() if k != 'servo_point'}
            assert C.servo_point(a) == rule and C.resolve(a) == a
            assert (C.servo14_enabled(a), C.servo_gated_enabled(a), C.n_slow_tokens(a), C.servo_z_at(a)) == \
                (C.servo14_enabled(ref), C.servo_gated_enabled(ref), C.n_slow_tokens(ref), C.servo_z_at(ref))
    assert C.servo14_enabled(C.resolve(dict(V14, servo_point='prior5')))
    assert C.resolve(dict(V14, servo_point='local5', corr='learned'))['servo_residual'] == 'off'    # v11.0: no servo
    for bad in ('argmax', 'local7', 'Soft', 'prior', True, None, 0, 5):
        with pytest.raises(ValueError, match='servo_point'):
            C.resolve(dict(V14, servo_point=bad))


V15A = dict(V14, where_cond='on', servo_shift='off')       # brief M13 screen A (+ corr_camera from V13)
V15B = dict(V14, where_cond='on', servo_dir='delta')       # screen B


def test_v15_defaults_validation_and_the_cross_key_rules():
    """brief M13: where_cond off / servo_shift on / servo_dir goal by default (a dict without them reads the same, the
    pinned defaults = the defaults); at their defaults ignored outside servo_version v14, any other value there an error
    naming the key (where_cond on without servo_residual on / v14, servo_shift off / servo_dir delta outside v14; corr:
    learned forces the servo off, so where_cond on is then refused too); servo_dir delta needs servo_shift on; the
    no-output rule extends to servo_shift off; the encoder x train rules (check_encoder_train): delta with servo_weight
    > 0 (the default 1.0 included) and servo_shift off with servo_lr_scale != 1 are errors, the screens' values pass,
    every non-v14 config passes whatever the train keys; every new value validated with the key in the message."""
    cfg = C.resolve({})
    assert C.V15_KEYS == ('where_cond', 'servo_shift', 'servo_dir') and set(C.V15_KEYS) <= set(C.V11_SWITCHES)
    assert set(C.V15_KEYS) <= set(C.switches(cfg)) and not set(C.V15_KEYS) & (set(C.V14_KEYS) | set(C.V13_KEYS))
    assert {k: cfg[k] for k in C.V15_KEYS} == C.V15_DEFAULTS == dict(where_cond='off', servo_shift='on', servo_dir='goal')
    assert (C.SWITCH_VALUES11['where_cond'], C.SWITCH_VALUES11['servo_shift'], C.SWITCH_VALUES11['servo_dir']) == \
        (('off', 'on'), ('on', 'off'), ('goal', 'delta'))
    old = {k: v for k, v in cfg.items() if k not in C.V15_KEYS}                       # a pre-v15 (M12) dict
    assert (C.where_cond(old), C.servo_shift(old), C.servo_dir(old)) == ('off', 'on', 'goal')
    assert not C.where_enabled(old) and not C.servo_shift_enabled(old)
    assert C.resolve(dict(C.V15_DEFAULTS)) == cfg
    for extra in ({}, dict(V13), dict(V14), dict(readout_offset='on', corr_camera='/x.npz', servo_residual='on')):
        assert C.resolve(dict(extra, **C.V15_DEFAULTS)) == C.resolve(extra)            # the defaults: nothing moves
    v14 = C.resolve(V14)
    assert C.servo_shift_enabled(v14) and not C.where_enabled(v14) and C.servo_dir(v14) == 'goal'
    # the two screens
    a, b = C.resolve(V15A), C.resolve(V15B)
    assert C.where_enabled(a) and not C.servo_shift_enabled(a) and C.servo_dir(a) == 'goal' and C.servo14_enabled(a)
    assert C.where_enabled(b) and C.servo_shift_enabled(b) and C.servo_dir(b) == 'delta'
    assert C.resolve(a) == a and C.resolve(b) == b
    assert C.n_slow_tokens(a) == C.n_slow_tokens(b) == C.n_slow_tokens(v14) == C.n_slow_tokens(cfg)   # same cond layout
    for k in ('servo_shift', 'servo_dir'):                                             # where_cond off, each alone
        one = C.resolve(dict(V14, **{k: dict(servo_shift='off', servo_dir='delta')[k]}))
        assert C.servo14_enabled(one) and not C.where_enabled(one)
    # outside v14: any non-default value is an error naming the key
    for extra in ({}, dict(V13), dict(readout_offset='on', corr_camera='/x.npz', servo_residual='on'),
                  dict(V14, servo_residual='off'), dict(V14, corr='learned'),
                  dict(V14, slow='off', allow_l2_override=False)):
        for k, val in (('where_cond', 'on'), ('servo_shift', 'off'), ('servo_dir', 'delta')):
            if extra.get('slow') == 'off':
                e = {kk: vv for kk, vv in extra.items() if kk not in ('servo_residual', 'servo_version', 'kf_select',
                                                                       'matcher', 'z_source', 'corr')}
            else:
                e = extra
            with pytest.raises(ValueError, match=rf'{k} .*needs servo_residual on and servo_version v14'):
                C.resolve(dict(e, **{k: val}))
    with pytest.raises(ValueError, match='servo_dir delta .*needs servo_shift on'):
        C.resolve(dict(V14, servo_shift='off', servo_dir='delta'))
    with pytest.raises(ValueError, match='servo_shift off with where_cond off'):       # no output at all
        C.resolve(dict(V14, servo_shift='off', explicit_readout='off'))
    assert C.resolve(dict(V15A, explicit_readout='off'))['servo_shift'] == 'off'      # the where cond is an output
    assert C.resolve(dict(V14, explicit_readout='off'))['servo_shift'] == 'on'         # v14 as before
    for k, bad in (('where_cond', 'yes'), ('where_cond', True), ('where_cond', None), ('servo_shift', 'none'),
                   ('servo_shift', False), ('servo_dir', 'relocation'), ('servo_dir', 'Delta'), ('servo_dir', 0)):
        with pytest.raises(ValueError, match=k):
            C.resolve(dict(V14, **{k: bad}))
    # the encoder x train rules
    t = C.resolve_train({})
    assert t['servo_weight'] == 1.0 and t['servo_lr_scale'] == 1.0
    C.check_encoder_train(v14, t)                                                     # v14: anything as before
    C.check_encoder_train(v14, C.resolve_train(dict(servo_lr_scale=20.0, servo_weight=0.5)))
    C.check_encoder_train(a, C.resolve_train(dict(servo_weight=0.0)))
    C.check_encoder_train(a, C.resolve_train(dict(servo_weight=1.0)))                 # A: no L_servo, the weight unused
    C.check_encoder_train(b, C.resolve_train(dict(servo_weight=0.0, servo_lr_scale=5.0)))   # B has a head to scale
    with pytest.raises(ValueError, match='servo_dir delta needs train servo_weight 0'):
        C.check_encoder_train(b, t)                                                   # the default weight 1.0
    with pytest.raises(ValueError, match='servo_weight'):
        C.check_encoder_train(b, C.resolve_train(dict(servo_weight=1e-6)))
    with pytest.raises(ValueError, match='servo_dir delta'):
        C.check_encoder_train(b, {})                                                  # a train dict without the key
    with pytest.raises(ValueError, match='servo_shift off .*servo_lr_scale must be 1.0'):
        C.check_encoder_train(a, C.resolve_train(dict(servo_weight=0.0, servo_lr_scale=20.0)))
    for enc in (cfg, C.resolve(V13), C.resolve(dict(slow='off'))):                    # not v14: never refused
        C.check_encoder_train(enc, C.resolve_train(dict(servo_weight=2.0, servo_lr_scale=20.0)))


V17 = dict(V14, servo_shift='off', ee_frame='anchor', servo_point='p2p', servo_z_at='event')   # brief M15 (v17 yaml)


def test_v17_defaults_validation_and_the_cross_key_rules():
    """brief M15: ee_frame absolute / ee_frame_grad off / p2p_min_mass 0.0 by default (a dict without them reads the
    same; the pinned defaults = the defaults, nothing moves under v12 / v13 / v14 / off); at their defaults ignored
    outside servo_version v14, any other value there an error naming the key; ee_frame anchor is tested alone (servo_shift
    on, where_cond on, readout_offset on are errors naming the key), and needs pt_jitter 0; p2p_min_mass a number in
    [0, 1]; servo_point p2p accepted (ignored outside v14); check_encoder_train: anchor needs train servo_weight 0 and
    servo_lr_scale 1.0 (both named), the v17 yaml's values pass; every bad value refused naming the key."""
    cfg = C.resolve({})
    assert C.V17_KEYS == ('ee_frame', 'ee_frame_grad', 'p2p_min_mass') and set(C.V17_KEYS) <= set(C.V11_SWITCHES)
    assert set(C.V17_KEYS) <= set(C.switches(cfg))
    assert not set(C.V17_KEYS) & (set(C.V15_KEYS) | set(C.V14_KEYS) | set(C.V13_KEYS))
    assert {k: cfg[k] for k in C.V17_KEYS} == C.V17_DEFAULTS == dict(ee_frame='absolute', ee_frame_grad='off',
                                                                     p2p_min_mass=0.0)
    assert (C.SWITCH_VALUES11['ee_frame'], C.SWITCH_VALUES11['ee_frame_grad']) == (('absolute', 'anchor'), ('off', 'on'))
    old = {k: v for k, v in cfg.items() if k not in C.V17_KEYS}                       # a pre-v17 (M13) dict
    assert (C.ee_frame(old), C.ee_frame_grad(old), C.p2p_min_mass(old)) == ('absolute', 'off', 0.0)
    assert not C.ee_frame_enabled(old) and C.resolve(dict(C.V17_DEFAULTS)) == cfg
    for extra in ({}, dict(V13), dict(V14), dict(V15A), dict(readout_offset='on', corr_camera='/x.npz',
                                                             servo_residual='on')):
        assert C.resolve(dict(extra, **C.V17_DEFAULTS)) == C.resolve(extra)            # the defaults: nothing moves
        assert not C.ee_frame_enabled(C.resolve(extra))
    a = C.resolve(V17)
    assert C.ee_frame_enabled(a) and C.servo14_enabled(a) and not C.servo_shift_enabled(a) and not C.where_enabled(a)
    assert C.servo_point(a) == 'p2p' and C.ee_frame_grad(a) == 'off' and C.p2p_min_mass(a) == 0.0 and C.resolve(a) == a
    assert C.n_slow_tokens(a) == C.n_slow_tokens(cfg)                                   # the same cond layout
    g = C.resolve(dict(V17, ee_frame_grad='on', p2p_min_mass=0.25))
    assert C.ee_frame_grad(g) == 'on' and C.p2p_min_mass(g) == 0.25 and isinstance(g['p2p_min_mass'], float)
    assert C.resolve(dict(V17, p2p_min_mass=1))['p2p_min_mass'] == 1.0
    for rule in ('soft', 'local5', 'prior5'):                                         # any point rule under anchor
        assert C.ee_frame_enabled(C.resolve(dict(V17, servo_point=rule)))
    assert C.resolve(dict(V13, servo_point='p2p'))['servo_point'] == 'p2p'            # ignored outside v14 (as M12)
    # p2p_min_mass / ee_frame_grad also act alone under v14 (the p2p rule without the anchor frame)
    assert not C.ee_frame_enabled(C.resolve(dict(V14, servo_point='p2p', p2p_min_mass=0.3)))
    # outside v14: any non-default value is an error naming the key
    for extra in ({}, dict(V13), dict(readout_offset='on', corr_camera='/x.npz', servo_residual='on'),
                  dict(V14, servo_residual='off'), dict(V14, corr='learned')):
        for k, val in (('ee_frame', 'anchor'), ('ee_frame_grad', 'on'), ('p2p_min_mass', 0.1)):
            with pytest.raises(ValueError, match=rf'{k} .*needs servo_residual on and servo_version v14'):
                C.resolve(dict(extra, **{k: val}))
    # anchor is tested alone
    for k, val in (('servo_shift', 'on'), ('where_cond', 'on'), ('readout_offset', 'on')):
        with pytest.raises(ValueError, match=rf'ee_frame anchor is tested alone: it needs {k}'):
            C.resolve(dict(V17, **{k: val}))
    with pytest.raises(ValueError, match='ee_frame anchor needs pt_jitter 0'):
        C.resolve(dict(V17, pt_jitter=0.1))
    assert C.resolve(dict(V14, pt_jitter=0.1))['pt_jitter'] == 0.1                    # absolute: as before
    for k, bad in (('ee_frame', 'relative'), ('ee_frame', 'Anchor'), ('ee_frame', None), ('ee_frame_grad', True),
                   ('ee_frame_grad', 'yes'), ('p2p_min_mass', -0.1), ('p2p_min_mass', 1.5), ('p2p_min_mass', 'x'),
                   ('p2p_min_mass', True), ('p2p_min_mass', float('nan')), ('servo_point', 'P2P')):
        with pytest.raises(ValueError, match=k):
            C.resolve(dict(V17, **{k: bad}))
    # the encoder x train rules
    t0 = C.resolve_train(dict(servo_weight=0.0))
    C.check_encoder_train(a, t0)
    with pytest.raises(ValueError, match='ee_frame anchor .*servo_weight 0 and servo_lr_scale 1.0'):
        C.check_encoder_train(a, C.resolve_train({}))                                  # the default weight 1.0
    with pytest.raises(ValueError, match='ee_frame anchor .*servo_lr_scale 20'):
        C.check_encoder_train(a, C.resolve_train(dict(servo_weight=0.0, servo_lr_scale=20.0)))
    with pytest.raises(ValueError, match='ee_frame anchor'):
        C.check_encoder_train(a, {})                                                  # a train dict without the key
    C.check_encoder_train(C.resolve(dict(V14, servo_point='p2p')), C.resolve_train({}))   # p2p alone: v14's rules
    C.check_encoder_train(C.resolve(V15A), C.resolve_train(dict(servo_weight=1.0)))  # v15 A unchanged
