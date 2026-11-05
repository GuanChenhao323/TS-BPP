"""v11 run configs (implementation/ksp11/configs/*.yaml) and the launcher's rules (pyyaml only; CPU).

Mirror of implementation/ksp10/tests/test_configs.py: the shipped set, every yaml resolves, ksp11_chain = the fixed L2
block + the v11 switches (its ksp10 view = ksp10_L2_B_pooled's encoder block), every copy of ksp11_chain differs from it
in EXACTLY the keys its header names (the header rule of ksp11_chain.yaml), ksp11_bpp_regression = ksp10_bpp_regression
through the ksp11 class, tools/ksp11/train_ksp11.py check_run_config / pin_spatial_weights.
"""
import ast
import hashlib
import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

yaml = pytest.importorskip('yaml')

from ksp10 import config as C10  # noqa: E402
from ksp11 import config as C  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
CONFIGS = ROOT / 'implementation' / 'ksp11' / 'configs'
CONFIGS10 = ROOT / 'implementation' / 'ksp10' / 'configs'
MAIN = 'ksp11_chain'
# copies of ksp11_chain: the dotted keys each one changes (= its header's "= ksp11_chain with ..." clause)
COPIES = {
    'ksp11_L2_regression': {'encoder.slow'},
    'ksp11_gate_one': {'encoder.gate_init', 'encoder.cand_gate'},
    'ksp11_no_explicit': {'encoder.explicit_readout'},
    'ksp11_no_footprint': {'encoder.footprint_prior'},
    'ksp11_no_rope_m': {'encoder.matcher_rope'},
    'ksp11_no_wrist': {'encoder.kf_wrist'},
    'ksp11_synthicl': {'encoder.cand_gate', 'encoder.explicit_readout', 'encoder.footprint_prior',
                       'encoder.matcher_rope'},
    'ksp11_m3': {'encoder.matcher_layers'},
    'ksp11_dinov2': {'encoder.spatial_backbone', 'encoder.spatial_input'},
    'ksp11_chain_plate': {'encoder.world_image', 'data.world_image'},
    'ksp11_combination': {'suite'},
    'ksp11_chain_aux': {'encoder.corr'},
    # v11.2 Screen B (brief M3) = ksp11_chain_aux + both v11.2 switches
    'ksp11_chain_aux_v112': {'encoder.corr', 'encoder.readout_offset', 'encoder.corr_camera', 'train.obs_dropout'},
    # v11.3 (brief M4) = ksp11_chain_aux_v112 + z_source off / prompt
    'ksp11_chain_aux_v113': {'encoder.corr', 'encoder.readout_offset', 'encoder.corr_camera', 'train.obs_dropout',
                             'encoder.z_source'},
    'ksp11_chain_aux_v113p': {'encoder.corr', 'encoder.readout_offset', 'encoder.corr_camera', 'train.obs_dropout',
                              'encoder.z_source'},
    # Screen D "ours" (Fable 2026-10-20) = ksp11_chain_aux_v112 with obs_dropout 0.0 (the augmented data forces R)
    'ksp11_chain_aux_v11D': {'encoder.corr', 'encoder.readout_offset', 'encoder.corr_camera'},
    # v12 (brief M6) = ksp11_chain_aux_v11D + gate_mode v12, matcher_init default, servo_residual on (+ z_source off)
    'ksp11_chain_aux_v12': {'encoder.corr', 'encoder.readout_offset', 'encoder.corr_camera', 'encoder.gate_mode',
                            'encoder.matcher_init', 'encoder.servo_residual'},
    'ksp11_chain_aux_v12_zoff': {'encoder.corr', 'encoder.readout_offset', 'encoder.corr_camera', 'encoder.gate_mode',
                                 'encoder.matcher_init', 'encoder.servo_residual', 'encoder.z_source'},
    # v13 (brief M7) = ksp11_chain_aux + kf_select next, the v13 servo applied as residual diffusion (servo_apply input,
    # Fable 2026-10-30), z_source off, matcher off, corr_camera (readout_offset off, gate_mode v11, obs_dropout 0.0,
    # servo_weight 1.0 = the pinned defaults); _R0 = that + explicit_readout off
    'ksp11_chain_aux_v13': {'encoder.corr', 'encoder.kf_select', 'encoder.servo_residual', 'encoder.servo_version',
                            'encoder.servo_apply', 'encoder.z_source', 'encoder.matcher', 'encoder.corr_camera',
                            'train.servo_lr_scale'},
    'ksp11_chain_aux_v13_R0': {'encoder.corr', 'encoder.kf_select', 'encoder.servo_residual', 'encoder.servo_version',
                               'encoder.servo_apply', 'encoder.z_source', 'encoder.matcher', 'encoder.corr_camera',
                               'encoder.explicit_readout', 'train.servo_lr_scale'},
    # v14 (brief M10) = ksp11_chain_aux_v13 with servo_version v14 and train servo_lr_scale 1.0 (= ksp11_chain's: not a
    # difference from the chain); servo_dims xy / servo_rot learned are the pinned defaults; _v14z = that + servo_dims xyz;
    # brief M11: both + servo_z_at event (the chain pins chunk)
    'ksp11_chain_aux_v14': {'encoder.corr', 'encoder.kf_select', 'encoder.servo_residual', 'encoder.servo_version',
                            'encoder.servo_apply', 'encoder.z_source', 'encoder.matcher', 'encoder.corr_camera',
                            'encoder.servo_z_at'},
    'ksp11_chain_aux_v14z': {'encoder.corr', 'encoder.kf_select', 'encoder.servo_residual', 'encoder.servo_version',
                             'encoder.servo_apply', 'encoder.z_source', 'encoder.matcher', 'encoder.corr_camera',
                             'encoder.servo_dims', 'encoder.servo_z_at'},
    # v15 (brief M13) = ksp11_chain_aux_v14 + where_cond on and train servo_weight 0.0, A with servo_shift off, B (_v15s)
    # with servo_dir delta (servo_lr_scale 1.0 = the chain's: not a difference)
    'ksp11_chain_aux_v15': {'encoder.corr', 'encoder.kf_select', 'encoder.servo_residual', 'encoder.servo_version',
                            'encoder.servo_apply', 'encoder.z_source', 'encoder.matcher', 'encoder.corr_camera',
                            'encoder.servo_z_at', 'encoder.where_cond', 'encoder.servo_shift', 'train.servo_weight'},
    'ksp11_chain_aux_v15s': {'encoder.corr', 'encoder.kf_select', 'encoder.servo_residual', 'encoder.servo_version',
                             'encoder.servo_apply', 'encoder.z_source', 'encoder.matcher', 'encoder.corr_camera',
                             'encoder.servo_z_at', 'encoder.where_cond', 'encoder.servo_dir', 'train.servo_weight'},
    # v17 (brief M15) = ksp11_chain_aux_v15 with where_cond off (= the chain's), servo_point p2p and ee_frame anchor;
    # _v17soft = that with servo_point soft (= the chain's: not a difference); ee_frame_grad off / p2p_min_mass 0.0 pinned
    'ksp11_chain_aux_v17': {'encoder.corr', 'encoder.kf_select', 'encoder.servo_residual', 'encoder.servo_version',
                            'encoder.servo_apply', 'encoder.z_source', 'encoder.matcher', 'encoder.corr_camera',
                            'encoder.servo_z_at', 'encoder.servo_shift', 'encoder.servo_point', 'encoder.ee_frame',
                            'train.servo_weight'},
    'ksp11_chain_aux_v17soft': {'encoder.corr', 'encoder.kf_select', 'encoder.servo_residual', 'encoder.servo_version',
                                'encoder.servo_apply', 'encoder.z_source', 'encoder.matcher', 'encoder.corr_camera',
                                'encoder.servo_z_at', 'encoder.servo_shift', 'encoder.ee_frame', 'train.servo_weight'},
}
V13_SCREENS = ('ksp11_chain_aux_v13', 'ksp11_chain_aux_v13_R0')
V14_SCREENS = ('ksp11_chain_aux_v14', 'ksp11_chain_aux_v14z')
V15_SCREENS = ('ksp11_chain_aux_v15', 'ksp11_chain_aux_v15s')        # brief M13: A (where cond, no shift), B (+ delta)
V17_SCREENS = ('ksp11_chain_aux_v17', 'ksp11_chain_aux_v17soft')    # brief M15: anchor + p2p, anchor + soft (control)
EXPECTED = {MAIN, 'ksp11_bpp_regression', *COPIES}
MISSING = object()


def load(name, root=CONFIGS):
    return yaml.safe_load((root / f'{name}.yaml').read_text())


def header(name) -> str:
    """The leading comment block of a yaml, one line of text."""
    out = []
    for line in (CONFIGS / f'{name}.yaml').read_text().splitlines():
        if not line.startswith('#'):
            break
        out.append(line.lstrip('#').strip())
    return ' '.join(out)


def flat(d, prefix=''):
    out = {}
    for k, v in (d or {}).items():
        if isinstance(v, dict):
            out.update(flat(v, f'{prefix}{k}.'))
        else:
            out[f'{prefix}{k}'] = v
    return out


def raw_diff(a, b):
    """Dotted keys whose values differ between two yaml dicts (the `name` excluded)."""
    fa, fb = flat(a), flat(b)
    return {k for k in set(fa) | set(fb) if fa.get(k, MISSING) != fb.get(k, MISSING)} - {'name'}


def resolved_diff(a, b):
    ea, eb = C.resolve(a['encoder']), C.resolve(b['encoder'])
    return {k for k in ea if ea[k] != eb[k]}


@pytest.fixture(scope='module')
def launcher():
    spec = importlib.util.spec_from_file_location('ksp11_launcher_test', ROOT / 'tools' / 'ksp11' / 'train_ksp11.py')
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except ImportError as exc:
        pytest.skip(str(exc))
    return mod


# ------------------------------------------------------------------------------------------------ the shipped set
def test_all_configs_exist_and_resolve():
    names = {p.stem for p in CONFIGS.glob('*.yaml')}
    assert names == EXPECTED
    for n in names:
        cfg = load(n)
        assert cfg['name'] == n
        C.resolve(cfg['encoder'])
        assert int(C.resolve_train(cfg['train'])['stage']) == int(cfg['stage']) == 1


def test_chain_is_the_l2_block_plus_the_v11_switches():
    chain, l2 = load(MAIN), load('ksp10_L2_B_pooled', CONFIGS10)
    enc = C.resolve(chain['encoder'])
    assert C.ksp10_view(enc) == C10.resolve(l2['encoder'])            # the fast path = ksp10_L2_B_pooled exactly
    assert {k: chain['encoder'][k] for k in l2['encoder']} == l2['encoder']
    assert set(chain['encoder']) - set(l2['encoder']) <= set(C.V11_SWITCHES)
    for k, v in C.L2_SWITCHES.items():
        assert enc[k] == v, k
    assert {k: enc[k] for k in C.V11_SWITCHES} == {k: C.DEFAULT_KSP11[k] for k in C.V11_SWITCHES}   # v11 defaults
    assert C.slow_enabled(enc) and C.zero_init_new_cond(enc) and not enc['allow_l2_override']
    # the L2 protocol: same data / train / init / training as the L2 run, Chain (v11.2: + the pinned v11 train key
    # obs_dropout 0.0, which KSP10Policy never sees)
    assert chain['data'] == l2['data'] and {k: v for k, v in chain['train'].items() if k not in C.TRAIN11_KEYS} == \
        l2['train'] and chain['train']['obs_dropout'] == 0.0
    assert chain['init'] == l2['init'] == 'stage0' and chain.get('training') == l2.get('training') == {}
    assert chain['suite'] == l2['suite'] == 'chain'


def test_l2_regression_is_the_chain_with_slow_off():
    reg = load('ksp11_L2_regression')
    assert raw_diff(load(MAIN), reg) == {'encoder.slow'} and reg['encoder']['slow'] == 'off'
    enc = C.resolve(reg['encoder'])
    assert not C.slow_enabled(enc) and C.n_slow_tokens(enc) == 0
    assert C.ksp10_view(enc) == C10.resolve(load('ksp10_L2_B_pooled', CONFIGS10)['encoder'])


@pytest.mark.parametrize('name', sorted(COPIES))
def test_copies_differ_from_the_chain_in_exactly_their_header_keys(name):
    main, cfg = load(MAIN), load(name)
    assert raw_diff(main, cfg) == COPIES[name], name
    # the resolved encoders differ in the same encoder keys (each change is effective, nothing else moves)
    assert resolved_diff(main, cfg) == {k.split('.', 1)[1] for k in COPIES[name] if k.startswith('encoder.')}
    head = header(name)
    assert 'ksp11_chain with' in head, name
    for key in COPIES[name]:
        value = flat(cfg)[key]
        assert f'{key.rsplit(".", 1)[-1]}: {value}' in head, (name, key, value)


def test_ablation_switch_values():
    e = {n: C.resolve(load(n)['encoder']) for n in COPIES}
    assert not C.zero_init_new_cond(e['ksp11_gate_one']) and not C.cand_gate_enabled(e['ksp11_gate_one'])
    assert e['ksp11_no_explicit']['explicit_readout'] == 'off' and e['ksp11_no_footprint']['footprint_prior'] == 'off'
    assert e['ksp11_no_rope_m']['matcher_rope'] == 'off' and not C.wrist_view(e['ksp11_no_wrist'])
    s = e['ksp11_synthicl']
    assert (s['explicit_readout'], s['footprint_prior'], s['cand_gate'], s['matcher_rope']) == ('off',) * 4
    assert e['ksp11_m3']['matcher_layers'] == 3
    assert (e['ksp11_dinov2']['spatial_backbone'], e['ksp11_dinov2']['spatial_input']) == ('dinov2_b14', 196)
    plate = load('ksp11_chain_plate')
    assert plate['encoder']['world_image'] == plate['data']['world_image'] == 'masked_plate'
    assert load('ksp11_combination')['suite'] == 'combination'
    for n in COPIES:                               # every copy keeps the fixed L2 block (no override)
        assert {k: e[n][k] for k in C.L2_SWITCHES} == C.L2_SWITCHES and not e[n]['allow_l2_override']


def test_v11_3_pins_and_the_two_z_source_screens():
    """v11.3 (brief M4): every ksp11_chain-family yaml pins z_source (current = v11.2 exactly, except the two v11.3
    screens); ksp11_chain_aux_v113 / _v113p = ksp11_chain_aux_v112 with only z_source off / prompt; bpp_regression
    (= ksp10's encoder block) pins nothing and resolves to current."""
    for n in {MAIN, *COPIES}:
        z = load(n)['encoder']['z_source']
        assert z == {'ksp11_chain_aux_v113': 'off', 'ksp11_chain_aux_v113p': 'prompt',
                     'ksp11_chain_aux_v12_zoff': 'off', 'ksp11_chain_aux_v13': 'off',
                     'ksp11_chain_aux_v13_R0': 'off', 'ksp11_chain_aux_v14': 'off',
                     'ksp11_chain_aux_v14z': 'off', 'ksp11_chain_aux_v15': 'off',
                     'ksp11_chain_aux_v15s': 'off', 'ksp11_chain_aux_v17': 'off',
                     'ksp11_chain_aux_v17soft': 'off'}.get(n, 'current'), (n, z)
    v112 = load('ksp11_chain_aux_v112')
    for n, z in (('ksp11_chain_aux_v113', 'off'), ('ksp11_chain_aux_v113p', 'prompt')):
        cfg = load(n)
        assert raw_diff(v112, cfg) == {'encoder.z_source'}
        enc = C.resolve(cfg['encoder'])
        assert C.z_source(enc) == z and C.offset_enabled(enc) and C.corr_aux(enc)
        assert C.n_slow_tokens(enc) == C.n_slow_tokens(C.resolve(v112['encoder']))      # same checkpoint shapes
        assert C.resolve_train(cfg['train'])['obs_dropout'] == 0.3
    b11 = load('ksp11_bpp_regression')
    assert 'z_source' not in b11['encoder'] and C.resolve(b11['encoder'])['z_source'] == 'current'


def test_v12_pins_and_the_two_v12_screens():
    """v12 (brief M6): every ksp11_chain-family yaml pins gate_mode / gate_tau_sel / servo_residual and train
    gate_weight at the defaults (v11 / 0.1 / off / 0.1), except the two v12 screens; ksp11_chain_aux_v12 =
    ksp11_chain_aux_v11D + gate_mode v12, matcher_init default, servo_residual on; _zoff = that + z_source off;
    bpp_regression pins nothing and resolves to the defaults."""
    v12 = ('ksp11_chain_aux_v12', 'ksp11_chain_aux_v12_zoff')
    v13 = V13_SCREENS + V14_SCREENS + V15_SCREENS + V17_SCREENS     # brief M7 / M10 / M13 / M15: v13 / v14, gate v11
    for n in {MAIN, *COPIES}:
        enc, train = load(n)['encoder'], load(n)['train']
        want = ('v12', 'on') if n in v12 else ('v11', 'on') if n in v13 else ('v11', 'off')
        assert (enc['gate_mode'], enc['servo_residual']) == want, n
        assert enc['gate_tau_sel'] == 0.1 and train['gate_weight'] == 0.1, n
    v11d = load('ksp11_chain_aux_v11D')
    a, b = load(v12[0]), load(v12[1])
    assert raw_diff(v11d, a) == {'encoder.gate_mode', 'encoder.matcher_init', 'encoder.servo_residual'}
    assert raw_diff(a, b) == {'encoder.z_source'} and b['encoder']['z_source'] == 'off'
    for cfg in (a, b):
        enc = C.resolve(cfg['encoder'])
        assert C.gate_mode(enc) == 'v12' and C.servo_enabled(enc) and enc['matcher_init'] == 'default'
        assert C.offset_enabled(enc) and C.corr_aux(enc) and enc['z_source'] in ('current', 'off')
        assert C.n_slow_tokens(enc) == C.n_slow_tokens(C.resolve(v11d['encoder']))       # same cond layout
        t = C.resolve_train(cfg['train'])
        assert t['gate_weight'] == 0.1 and t['obs_dropout'] == 0.0
    b11 = C.resolve(load('ksp11_bpp_regression')['encoder'])
    assert not set(C.V12_KEYS) & set(load('ksp11_bpp_regression')['encoder'])
    assert (b11['gate_mode'], b11['servo_residual']) == ('v11', 'off')


def test_v13_pins_and_the_two_v13_screens():
    """v13 (brief M7): every ksp11_chain-family yaml pins kf_select / matcher / servo_version / servo_grip_thr /
    servo_apply and train servo_weight at the defaults (argmax / on / v12 / 0.06 / output / 1.0), except the two v13
    screens; ksp11_chain_aux_v13 = ksp11_chain_aux + kf_select next, servo_residual on, servo_version v13, servo_apply
    input (Fable 2026-10-30: residual diffusion), z_source off, matcher off, corr_camera (the same placeholder as v112:
    readout_offset stays off); _R0 = that + explicit_readout off; bpp_regression pins nothing. (brief M10: the two v14
    screens are v13's switches with servo_version v14 and servo_lr_scale 1.0 - test_v14_pins_and_the_two_v14_screens.)"""
    v13 = V13_SCREENS
    for n in {MAIN, *COPIES}:
        enc, train = load(n)['encoder'], load(n)['train']
        want = (('next', 'off', 'v13', 'input') if n in v13 else ('next', 'off', 'v14', 'input')
                if n in V14_SCREENS + V15_SCREENS + V17_SCREENS else ('argmax', 'on', 'v12', 'output'))
        assert (enc['kf_select'], enc['matcher'], enc['servo_version'], enc['servo_apply']) == want, n
        # brief M13: the two v15 screens train servo_weight 0.0 (L_servo logged only)
        assert enc['servo_grip_thr'] == 0.06 and train['servo_weight'] == (0.0 if n in V15_SCREENS + V17_SCREENS
                                                                           else 1.0), n           # brief M15: + v17
        assert train['servo_lr_scale'] == (20.0 if n in v13 else 1.0), n      # Fable 2026-10-30: the head's LR x 20 on the screens
        assert C.servo_apply(C.resolve(enc)) == want[3], n
    aux, a, r0 = load('ksp11_chain_aux'), load(v13[0]), load(v13[1])
    assert raw_diff(aux, a) == {'encoder.kf_select', 'encoder.servo_residual', 'encoder.servo_version', 'encoder.z_source',
                                'encoder.matcher', 'encoder.corr_camera', 'encoder.servo_apply', 'train.servo_lr_scale'}
    assert raw_diff(a, r0) == {'encoder.explicit_readout'} and r0['encoder']['explicit_readout'] == 'off'
    assert a['encoder']['corr_camera'] == load('ksp11_chain_aux_v112')['encoder']['corr_camera'] == \
        'labels/cam_agentview.npz'
    for cfg in (a, r0):
        enc = C.resolve(cfg['encoder'])
        assert C.servo13_enabled(enc) and C.ee_needed(enc) and not C.offset_enabled(enc) and C.corr_aux(enc)
        assert C.corr_enabled(enc) and C.kf_select(enc) == 'next' and not C.matcher_enabled(enc)
        assert C.servo_apply(enc) == 'input' and 'servo_apply: input' in header(cfg['name'])
        assert (enc['gate_mode'], enc['z_source'], enc['readout_offset']) == ('v11', 'off', 'off')
        assert C.n_slow_tokens(enc) == C.n_slow_tokens(C.resolve(aux['encoder']))        # the same cond layout
        t = C.resolve_train(cfg['train'])
        assert (t['servo_weight'], t['obs_dropout'], t['corr_weight'], t['servo_lr_scale']) == (1.0, 0.0, 1.0, 20.0)
    assert not set(C.V13_KEYS) & set(load('ksp11_bpp_regression')['encoder'])
    assert 'servo_weight' not in load('ksp11_bpp_regression')['train']
    assert 'servo_lr_scale' not in load('ksp11_bpp_regression')['train']
    b11 = C.resolve(load('ksp11_bpp_regression')['encoder'])
    assert (b11['kf_select'], b11['matcher'], b11['servo_version'], b11['servo_apply']) == ('argmax', 'on', 'v12', 'output')


def test_v14_pins_and_the_two_v14_screens():
    """v14 (brief M10): every ksp11_chain-family yaml pins servo_dims / servo_rot at the defaults (xy / learned), except
    servo_dims xyz on ksp11_chain_aux_v14z; ksp11_chain_aux_v14 = ksp11_chain_aux_v13 with servo_version v14 and train
    servo_lr_scale 1.0 (BPP's optimizer for the head); _v14z = that + servo_dims xyz; both resolve to the v14 servo with
    the v13 screen's other switches (the camera, no readout_offset, the explicit path, the same cond layout); the
    headers name the F13 result; bpp_regression pins nothing and resolves to the defaults. (brief M11: both v14 screens
    also pin servo_z_at event - test_v14_servo_z_at_pins_event_on_the_two_v14_screens.)"""
    for n in {MAIN, *COPIES}:
        enc = load(n)['encoder']
        assert (enc['servo_dims'], enc['servo_rot']) == ('xyz' if n == 'ksp11_chain_aux_v14z' else 'xy', 'learned'), n
    v13, a, z = load('ksp11_chain_aux_v13'), load(V14_SCREENS[0]), load(V14_SCREENS[1])
    assert raw_diff(v13, a) == {'encoder.servo_version', 'train.servo_lr_scale', 'encoder.servo_z_at'}
    assert a['encoder']['servo_version'] == 'v14' and a['train']['servo_lr_scale'] == 1.0
    assert raw_diff(a, z) == {'encoder.servo_dims'} and z['encoder']['servo_dims'] == 'xyz'
    for cfg, dims in ((a, 'xy'), (z, 'xyz')):
        enc = C.resolve(cfg['encoder'])
        assert C.servo14_enabled(enc) and C.servo_gated_enabled(enc) and not C.servo13_enabled(enc)
        assert C.servo_dims(enc) == dims and C.servo_rot(enc) == 'learned' and C.servo_apply(enc) == 'input'
        assert C.ee_needed(enc) and not C.offset_enabled(enc) and C.corr_enabled(enc) and C.corr_aux(enc)
        assert C.kf_select(enc) == 'next' and not C.matcher_enabled(enc) and enc['z_source'] == 'off'
        assert C.n_slow_tokens(enc) == C.n_slow_tokens(C.resolve(v13['encoder']))       # the same cond layout
        t = C.resolve_train(cfg['train'])
        assert (t['servo_weight'], t['obs_dropout'], t['corr_weight'], t['servo_lr_scale']) == (1.0, 0.0, 1.0, 1.0)
        head = header(cfg['name'])
        assert 'F13' in head and 'servo_version: v14' in head and 'servo_lr_scale: 1.0' in head
    assert not set(C.V14_KEYS) & set(load('ksp11_bpp_regression')['encoder'])
    b11 = C.resolve(load('ksp11_bpp_regression')['encoder'])
    assert (b11['servo_dims'], b11['servo_rot']) == ('xy', 'learned') and not C.servo14_enabled(b11)


def test_v14_servo_z_at_pins_event_on_the_two_v14_screens():
    """brief M11: every ksp11_chain-family yaml pins servo_z_at - event on ksp11_chain_aux_v14 / _v14z, chunk (= M10's
    v14 rule, ignored outside v14) everywhere else; the two screens resolve to servo_z_at event under the v14 servo and
    differ from each other only in servo_dims; their headers say why (K14_servo_geom.md, 0.578 -> 0.667); every
    non-v14 copy resolves to the same derived switches as with the key absent; bpp_regression pins nothing (chunk)."""
    for n in {MAIN, *COPIES}:
        enc = load(n)['encoder']
        assert enc['servo_z_at'] == ('event' if n in V14_SCREENS + V15_SCREENS + V17_SCREENS else 'chunk'), n   # + v15 / v17
        assert C.servo_z_at(C.resolve(enc)) == enc['servo_z_at'], n
    a, z = load(V14_SCREENS[0]), load(V14_SCREENS[1])
    assert raw_diff(a, z) == {'encoder.servo_dims'}
    for cfg in (a, z):
        enc = C.resolve(cfg['encoder'])
        assert C.servo14_enabled(enc) and C.servo_z_at(enc) == 'event'
        head = header(cfg['name'])
        assert 'servo_z_at: event' in head and 'K14_servo_geom.md' in head and '0.578' in head and '0.667' in head
    chain = C.resolve(load(MAIN)['encoder'])
    assert chain['servo_z_at'] == 'chunk' and not C.servo14_enabled(chain)
    no_key = {k: v for k, v in load(MAIN)['encoder'].items() if k != 'servo_z_at'}
    assert C.resolve(no_key) == chain                                               # chunk = the default
    assert 'servo_z_at' not in load('ksp11_bpp_regression')['encoder']
    assert C.resolve(load('ksp11_bpp_regression')['encoder'])['servo_z_at'] == 'chunk'


def test_v14_servo_point_pins_soft_on_every_chain_yaml():
    """brief M12: every ksp11_chain-family yaml (the two v14 screens included) pins servo_point soft (= m_soft, M11's
    v14 rule; another rule is a decision after the diagnostics), so no copy's difference set changes; it resolves to
    soft everywhere, the v14 screens' headers say so; a chain without the key resolves identically; bpp_regression pins
    nothing (soft)."""
    for n in {MAIN, *COPIES}:
        enc = load(n)['encoder']
        want = 'p2p' if n == 'ksp11_chain_aux_v17' else 'soft'           # brief M15: the v17 screen's rule
        assert enc['servo_point'] == want, n
        assert C.servo_point(C.resolve(enc)) == want, n
    for n in V14_SCREENS:
        enc = C.resolve(load(n)['encoder'])
        assert C.servo14_enabled(enc) and C.servo_point(enc) == 'soft'
        head = header(n)
        assert 'servo_point: soft' in head and 'servo_cos_far_<rule>' in head, n
    chain = C.resolve(load(MAIN)['encoder'])
    no_key = {k: v for k, v in load(MAIN)['encoder'].items() if k != 'servo_point'}
    assert C.resolve(no_key) == chain and chain['servo_point'] == 'soft'
    assert 'servo_point' not in load('ksp11_bpp_regression')['encoder']
    assert C.resolve(load('ksp11_bpp_regression')['encoder'])['servo_point'] == 'soft'
    assert len({MAIN, *COPIES}) == 27 and len(EXPECTED) == 28                         # brief M15: + the two v17 yamls


def test_v15_pins_and_the_two_v15_screens():
    """brief M13: every ksp11_chain-family yaml pins where_cond / servo_shift / servo_dir - the defaults (off / on / goal)
    everywhere except the two v15 screens; ksp11_chain_aux_v15 (A) = ksp11_chain_aux_v14 + where_cond on, servo_shift
    off, train servo_weight 0.0; _v15s (B) = A with servo_shift on and servo_dir delta; both keep v14's other switches
    (servo_z_at event, servo_point soft, servo_dims xy, servo_rot learned, servo_lr_scale 1.0, the cond layout) and pass
    the encoder x train rules; the headers (<= 12 lines) cite K14 §10 / CORE §7; every non-v15 copy resolves exactly as
    with the keys absent; bpp_regression pins nothing (the defaults); 26 shipped yamls."""
    want = {'ksp11_chain_aux_v15': dict(where_cond='on', servo_shift='off', servo_dir='goal'),
            'ksp11_chain_aux_v15s': dict(where_cond='on', servo_shift='on', servo_dir='delta'),
            # brief M15: the v17 yamls keep servo_shift off (ee_frame anchor is tested alone: no where cond)
            'ksp11_chain_aux_v17': dict(where_cond='off', servo_shift='off', servo_dir='goal'),
            'ksp11_chain_aux_v17soft': dict(where_cond='off', servo_shift='off', servo_dir='goal')}
    for n in {MAIN, *COPIES}:
        cfg = load(n)
        enc = cfg['encoder']
        assert {k: enc[k] for k in C.V15_KEYS} == want.get(n, C.V15_DEFAULTS), n
        r = C.resolve(enc)
        C.check_encoder_train(r, C.resolve_train(cfg['train']))
        if n not in V15_SCREENS + V17_SCREENS:                # the pinned defaults = the keys absent
            assert C.resolve({k: v for k, v in enc.items() if k not in C.V15_KEYS}) == r, n
            assert not C.where_enabled(r) and C.servo_shift(r) == 'on' and C.servo_dir(r) == 'goal', n
    v14, a, b = load('ksp11_chain_aux_v14'), load(V15_SCREENS[0]), load(V15_SCREENS[1])
    assert raw_diff(v14, a) == {'encoder.where_cond', 'encoder.servo_shift', 'train.servo_weight'}
    assert raw_diff(a, b) == {'encoder.servo_shift', 'encoder.servo_dir'}
    for cfg, shift in ((a, 'off'), (b, 'on')):
        enc = C.resolve(cfg['encoder'])
        assert C.servo14_enabled(enc) and C.where_enabled(enc) and C.servo_shift(enc) == shift
        assert C.servo_shift_enabled(enc) == (shift == 'on')
        assert C.servo_dir(enc) == ('goal' if shift == 'off' else 'delta')
        assert (C.servo_z_at(enc), C.servo_point(enc), C.servo_dims(enc), C.servo_rot(enc)) == ('event', 'soft', 'xy',
                                                                                                'learned')
        assert C.servo_apply(enc) == 'input' and C.corr_aux(enc) and C.kf_select(enc) == 'next' and enc['z_source'] == 'off'
        assert C.n_slow_tokens(enc) == C.n_slow_tokens(C.resolve(v14['encoder']))       # the same cond layout
        t = C.resolve_train(cfg['train'])
        assert (t['servo_weight'], t['servo_lr_scale'], t['corr_weight'], t['obs_dropout']) == (0.0, 1.0, 1.0, 0.0)
        C.check_encoder_train(enc, t)
        with pytest.raises(ValueError, match='servo_weight' if shift == 'on' else 'servo_lr_scale'):
            C.check_encoder_train(enc, dict(t, servo_weight=1.0) if shift == 'on' else dict(t, servo_lr_scale=20.0))
        lines = (CONFIGS / f"{cfg['name']}.yaml").read_text().splitlines()
        n_head = next(i for i, line in enumerate(lines) if not line.startswith('#'))
        head = header(cfg['name'])
        assert n_head <= 12 and 'F14' in head and 'K14_servo_geom.md §10' in head and 'CORE §7' in head
        assert 'where_cond: on' in head and 'servo_weight: 0.0' in head
    assert 'servo_shift: off' in header(V15_SCREENS[0]) and 'servo_dir: delta' in header(V15_SCREENS[1])
    assert not set(C.V15_KEYS) & set(load('ksp11_bpp_regression')['encoder'])
    b11 = C.resolve(load('ksp11_bpp_regression')['encoder'])
    assert {k: b11[k] for k in C.V15_KEYS} == C.V15_DEFAULTS
    assert len(EXPECTED) == 28 and set(V15_SCREENS) <= EXPECTED


def test_v17_pins_and_the_two_v17_yamls():
    """brief M15: every ksp11_chain-family yaml pins ee_frame / ee_frame_grad / p2p_min_mass - the defaults (absolute /
    off / 0.0) everywhere except ee_frame anchor on the two v17 yamls; ksp11_chain_aux_v17 = ksp11_chain_aux_v15 with
    where_cond off, servo_point p2p, ee_frame anchor (servo_shift off, servo_z_at event, train servo_weight 0.0 /
    servo_lr_scale 1.0 kept); _v17soft = v17 with servo_point soft; both resolve to the anchor frame on the v14
    geometry (no head, no where cond, the same cond layout), pass the encoder x train rules (a non-zero servo_weight or
    servo_lr_scale is refused); the headers (<= 12 lines) cite CORE §7 11-05 / K16 §3; every non-v17 yaml resolves
    exactly as with the keys absent; bpp_regression pins nothing (the defaults); 28 shipped yamls."""
    for n in {MAIN, *COPIES}:
        cfg = load(n)
        enc = cfg['encoder']
        want = dict(C.V17_DEFAULTS, ee_frame='anchor') if n in V17_SCREENS else C.V17_DEFAULTS
        assert {k: enc[k] for k in C.V17_KEYS} == want, n
        r = C.resolve(enc)
        C.check_encoder_train(r, C.resolve_train(cfg['train']))
        assert C.ee_frame_enabled(r) == (n in V17_SCREENS), n
        if n not in V17_SCREENS:                                  # the pinned defaults = the keys absent
            assert C.resolve({k: v for k, v in enc.items() if k not in C.V17_KEYS}) == r, n
    v15, a, s = load('ksp11_chain_aux_v15'), load(V17_SCREENS[0]), load(V17_SCREENS[1])
    assert raw_diff(v15, a) == {'encoder.where_cond', 'encoder.servo_point', 'encoder.ee_frame'}
    assert raw_diff(a, s) == {'encoder.servo_point'}
    for cfg, rule in ((a, 'p2p'), (s, 'soft')):
        enc = C.resolve(cfg['encoder'])
        assert C.ee_frame_enabled(enc) and C.servo14_enabled(enc) and not C.servo_shift_enabled(enc)
        assert not C.where_enabled(enc) and C.servo_point(enc) == rule and C.ee_frame_grad(enc) == 'off'
        assert C.p2p_min_mass(enc) == 0.0 and C.servo_z_at(enc) == 'event' and enc['readout_offset'] == 'off'
        assert C.servo_apply(enc) == 'input' and C.corr_aux(enc) and C.kf_select(enc) == 'next' and enc['z_source'] == 'off'
        assert enc['pt_jitter'] == 0.0
        assert C.n_slow_tokens(enc) == C.n_slow_tokens(C.resolve(v15['encoder']))       # the same cond layout
        t = C.resolve_train(cfg['train'])
        assert (t['servo_weight'], t['servo_lr_scale'], t['corr_weight'], t['obs_dropout']) == (0.0, 1.0, 1.0, 0.0)
        C.check_encoder_train(enc, t)
        for bad in (dict(t, servo_weight=1.0), dict(t, servo_lr_scale=20.0)):
            with pytest.raises(ValueError, match='ee_frame anchor'):
                C.check_encoder_train(enc, bad)
        lines = (CONFIGS / f"{cfg['name']}.yaml").read_text().splitlines()
        n_head = next(i for i, line in enumerate(lines) if not line.startswith('#'))
        head = header(cfg['name'])
        assert n_head <= 12 and 'CORE §7 2026-11-05' in head and 'K16_matcher_generalisation.md §3' in head
        assert 'ee_frame: anchor' in head and 'servo_weight: 0.0' in head and 'servo_shift: off' in head
        assert max(len(line) for line in lines[:n_head]) <= 120
    assert 'servo_point: p2p' in header(V17_SCREENS[0]) and 'servo_point soft' in header(V17_SCREENS[1])
    assert not set(C.V17_KEYS) & set(load('ksp11_bpp_regression')['encoder'])
    b11 = C.resolve(load('ksp11_bpp_regression')['encoder'])
    assert {k: b11[k] for k in C.V17_KEYS} == C.V17_DEFAULTS
    assert len(EXPECTED) == 28 and set(V17_SCREENS) <= EXPECTED


def test_bpp_regression_is_the_ksp10_one_through_the_ksp11_class():
    b11, b10 = load('ksp11_bpp_regression'), load('ksp10_bpp_regression', CONFIGS10)
    assert b11['encoder'] == dict(b10['encoder'], allow_l2_override=True, slow='off')
    assert {k: v for k, v in b11.items() if k not in ('name', 'encoder')} == \
        {k: v for k, v in b10.items() if k not in ('name', 'encoder')}
    enc = C.resolve(b11['encoder'])
    view = C.ksp10_view(enc)
    assert view == C10.resolve(b10['encoder'])
    assert C10.is_bpp_equivalent(view) and not C10.world_branch_needed(view) and C10.n_extra_query_tokens(view) == 0
    assert not C.slow_enabled(enc) and C.n_slow_tokens(enc) == 0
    assert b11['data']['aug']['p_aug'] == 0.0 and not b11['data']['partner'] and not b11['data']['masks']
    assert b11['init'] is None


# ------------------------------------------------------------------------------------------------ launcher rules
def test_launcher_check_run_config(launcher):
    mod = launcher
    assert mod.CONFIG_DIR == CONFIGS and mod.KSP11_POLICY == 'ksp11.policy.KSP11Policy'
    assert (mod.KSP11_ENCODER, mod.KSP11_WORKSPACE) == ('ksp11.policy.KSP11ObsEncoder',
                                                        'ksp11.workspace.KSP11TrainPolicyWorkspace')

    def args(init='x.ckpt', suite='chain', allow=False):
        return NS(init_checkpoint=init, allow_no_init=allow, suite=suite)
    mod.check_run_config(mod.load_run_config(MAIN), args())
    for n in EXPECTED - {'ksp11_bpp_regression'}:
        cfg = mod.load_run_config(n)
        mod.check_run_config(cfg, args(suite=cfg['suite']))
    mod.check_run_config(mod.load_run_config('ksp11_bpp_regression'), args(init=None))
    mod.check_run_config(mod.load_run_config(MAIN), args(init=None, allow=True))      # plumbing smoke
    with pytest.raises(ValueError, match='suite'):                                    # a Combination run of the chain
        mod.check_run_config(mod.load_run_config(MAIN), args(suite='combination'))
    with pytest.raises(ValueError, match='init-checkpoint'):
        mod.check_run_config(mod.load_run_config(MAIN), args(init=None))
    with pytest.raises(ValueError, match='from scratch'):
        mod.check_run_config(mod.load_run_config('ksp11_bpp_regression'), args())


def test_launcher_pins_the_spatial_weights(launcher, tmp_path, monkeypatch):
    mod = launcher
    monkeypatch.delenv(mod.WEIGHTS_ENV, raising=False)
    chain = load(MAIN)['encoder']
    assert mod.pin_spatial_weights(load('ksp11_L2_regression')['encoder'], None, env='') == {}          # slow off
    with pytest.raises(ValueError, match='weights'):                                                    # no source
        mod.pin_spatial_weights(chain, None, env='')
    wrong = tmp_path / 'vit_base_patch14_dinov2.lvd142m.safetensors'                                    # other family
    wrong.write_bytes(b'dino-two')
    with pytest.raises(ValueError, match='dinov2'):
        mod.pin_spatial_weights(chain, str(wrong), env='')
    with pytest.raises(FileNotFoundError):                                                              # names no file
        mod.pin_spatial_weights(chain, str(tmp_path / 'absent'), env='')
    d = tmp_path / 'b16_weights'
    d.mkdir()
    (d / 'model.safetensors').write_bytes(b'weights')
    pin = mod.pin_spatial_weights(chain, str(d), env='')
    assert pin == dict(path=str((d / 'model.safetensors').resolve()), sha256=hashlib.sha256(b'weights').hexdigest(),
                       bytes=7, source='--spatial-weights', backbone='dinov3_b16')
    assert mod.pin_spatial_weights(chain, None, env=str(d))['source'] == f'${mod.WEIGHTS_ENV}'
    in_cfg = mod.pin_spatial_weights(dict(chain, spatial_weights=str(d)), None, env='')
    assert in_cfg['source'] == 'encoder.spatial_weights' and in_cfg['path'] == pin['path']
    d2 = tmp_path / 'vit_base_patch14_dinov2.lvd142m'
    d2.mkdir()
    (d2 / 'pytorch_model.bin').write_bytes(b'dino-two')
    assert mod.pin_spatial_weights(load('ksp11_dinov2')['encoder'], str(d2), env='')['backbone'] == 'dinov2_b14'


def test_launcher_pins_the_corr_camera(launcher, tmp_path, monkeypatch):
    """v11.2: --corr-camera (else the yaml's corr_camera against the working directory) -> the absolute file + sha256 of
    a valid corr_camera npz; nothing with readout_offset off; --corr-camera with it off is an error; prepare() wires it."""
    import numpy as np
    mod = launcher
    chain, v112 = load(MAIN)['encoder'], load('ksp11_chain_aux_v112')['encoder']
    assert v112['readout_offset'] == 'on' and v112['corr_camera'] == 'labels/cam_agentview.npz'
    assert mod.pin_corr_camera(chain, None) == {}                                   # readout_offset off
    with pytest.raises(ValueError, match='readout_offset'):
        mod.pin_corr_camera(chain, tmp_path / 'cam.npz')
    with pytest.raises(ValueError, match='corr_camera'):                            # on without any camera
        mod.pin_corr_camera(dict(v112, corr_camera=None), None)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError, match='labels/cam_agentview.npz'):        # the placeholder, not written yet
        mod.pin_corr_camera(v112, None)
    P = np.eye(4)
    P[0, 3] = 3.0
    lab = mod._labels_module()
    f = lab.write_camera(tmp_path / 'labels' / 'cam_agentview.npz', P, 256)
    pin = mod.pin_corr_camera(v112, None)
    assert pin == dict(path=str(f.resolve()), sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
                       bytes=f.stat().st_size, source='encoder.corr_camera', image_size=256)
    g = lab.write_camera(tmp_path / 'elsewhere' / 'cam.npz', P, 256)
    got = mod.pin_corr_camera(v112, g)
    assert got['source'] == '--corr-camera' and got['path'] == str(g.resolve())
    bad = tmp_path / 'bad.npz'
    np.savez(bad, other=np.eye(4))
    with pytest.raises(ValueError, match='cam_agentview'):
        mod.pin_corr_camera(v112, bad)
    assert mod.pin_corr_camera(dict(v112, corr='learned'), None) == {}               # forced off: no file needed
    assert mod.build_parser().parse_args(['--out', 'x', '--corr-camera', str(g)]).corr_camera == g
    assert mod.build_parser().parse_args(['--out', 'x']).corr_camera is None
    src = (ROOT / 'tools' / 'ksp11' / 'train_ksp11.py').read_text()                 # prepare's wiring
    assert "pin_corr_camera(encoder, getattr(args, 'corr_camera', None))" in src
    assert "encoder['corr_camera'] = camera['path']" in src and "protocol['corr_camera_sha256']" in src


def test_launcher_pins_the_corr_camera_for_the_v13_servo(launcher, tmp_path, monkeypatch):
    """v13: ksp11_chain_aux_v13 / _R0 keep readout_offset off, but the v13 servo needs the end effector e: the camera is
    pinned (the shipped placeholder must exist, or --corr-camera); a camera for neither readout_offset nor the servo is
    still an error."""
    import numpy as np
    mod = launcher
    monkeypatch.chdir(tmp_path)
    for name in ('ksp11_chain_aux_v13', 'ksp11_chain_aux_v13_R0'):
        enc = load(name)['encoder']
        assert enc['readout_offset'] == 'off' and enc['servo_residual'] == 'on' and enc['servo_version'] == 'v13'
        with pytest.raises(FileNotFoundError, match='labels/cam_agentview.npz'):
            mod.pin_corr_camera(enc, None)
    P = np.eye(4)
    lab = mod._labels_module()
    f = lab.write_camera(tmp_path / 'labels' / 'cam_agentview.npz', P, 256)
    pin = mod.pin_corr_camera(load('ksp11_chain_aux_v13')['encoder'], None)
    assert pin['path'] == str(f.resolve()) and pin['source'] == 'encoder.corr_camera' and pin['image_size'] == 256
    g = lab.write_camera(tmp_path / 'other' / 'cam.npz', P, 256)
    assert mod.pin_corr_camera(load('ksp11_chain_aux_v13_R0')['encoder'], g)['source'] == '--corr-camera'
    with pytest.raises(ValueError, match='servo_residual'):                         # neither reads a camera
        mod.pin_corr_camera(load('ksp11_chain_aux')['encoder'], g)
    with pytest.raises(ValueError, match='corr_camera'):                           # the v13 servo without a camera
        mod.pin_corr_camera(dict(load('ksp11_chain_aux_v13')['encoder'], corr_camera=None), None)
    for name in V14_SCREENS:                     # brief M10: the v14 target point is the corr_camera back-projection
        enc = load(name)['encoder']
        assert enc['readout_offset'] == 'off' and enc['servo_version'] == 'v14'
        assert mod.pin_corr_camera(enc, None)['path'] == str(f.resolve())
        with pytest.raises(ValueError, match='corr_camera'):
            mod.pin_corr_camera(dict(enc, corr_camera=None), None)


def test_launcher_weight_file_names_match_the_backbone_module(launcher):
    """train_ksp11.WEIGHT_FILES / WEIGHTS_ENV mirror ksp11.spatial (which imports torch): read them from its source."""
    tree = ast.parse((ROOT / 'implementation' / 'ksp11' / 'spatial.py').read_text())
    consts = {t.id: ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
              for t in node.targets if isinstance(t, ast.Name) and t.id in ('WEIGHT_FILES', 'WEIGHTS_ENV')}
    assert consts == dict(WEIGHT_FILES=launcher.WEIGHT_FILES, WEIGHTS_ENV=launcher.WEIGHTS_ENV)
