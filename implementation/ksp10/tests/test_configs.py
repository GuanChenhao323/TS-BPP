"""v10 run configs (implementation/ksp10/configs/*.yaml) and the launcher's rules (pyyaml only)."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

yaml = pytest.importorskip('yaml')

from ksp10 import config as C  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
CONFIGS = ROOT / 'implementation' / 'ksp10' / 'configs'
LADDER = ('ksp10_L1_A_abspe', 'ksp10_L2_B_pooled', 'ksp10_L3_full', 'ksp10_L4_full_selfenc')
HYBRID = ('ksp10_H_rope', 'ksp10_H_bias')          # spec §14 (2026-10-17): absolute slots + world-coordinate term
EGO = ('ksp10_E_full', 'ksp10_E_pooled')           # spec §15.5 (v10.1): L3 + coord_scheme ego_world
EXPECTED = {'ksp10_bpp_regression', *LADDER, *HYBRID, *EGO, 'ksp10_chain', 'ksp10_combination', 'ksp10_chain_plate',
            'ksp10_chain_noaug', 'ksp10_L2b_bias'}
SWITCHES = set(C.V10_SWITCHES)


def load(name):
    return yaml.safe_load((CONFIGS / f'{name}.yaml').read_text())


def launcher():
    spec = importlib.util.spec_from_file_location('ksp10_launcher_test', ROOT / 'tools' / 'ksp10' / 'train_ksp10.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_all_configs_exist_and_resolve():
    names = {p.stem for p in CONFIGS.glob('*.yaml')}
    assert names == EXPECTED
    for n in names:
        cfg = load(n)
        C.resolve(cfg['encoder'])
        assert int(C.resolve_train(cfg['train'])['stage']) == int(cfg['stage']) == 1


def _diff(a, b):
    ea, eb = C.resolve(a['encoder']), C.resolve(b['encoder'])
    return {k for k in ea if ea[k] != eb[k]}


def test_ladder_differs_only_in_the_v10_switches():
    base = load('ksp10_L3_full')
    for n in LADDER + HYBRID + EGO:
        c = load(n)
        assert _diff(base, c) <= SWITCHES, (n, _diff(base, c) - SWITCHES)
        assert c['data'] == base['data'] and c['train'] == base['train'] and c['init'] == 'stage0'
        assert c.get('training') == base.get('training') and c['suite'] == 'chain'


def test_ladder_switch_values_are_the_spec_rows():
    e = {n: C.resolve(load(n)['encoder']) for n in LADDER}
    l1, l2, l3, l4 = (e[n] for n in LADDER)
    assert (l1['mem_split'], l1['events'], l1['u_pe'], l1['dup_norm']) == ('paired', 'on', 'on', 'on')
    assert (l1['rope'], l1['prompt_pe'], l1['query_world_token'], l1['query_coord_token']) == ('off', 'absolute', 'off', 'off')
    assert (l2['mem_split'], l2['events'], l2['u_pe']) == ('pooled', 'off', 'off')
    assert (l2['rope'], l2['dup_norm'], l2['query_world_token'], l2['query_coord_token']) == ('task', 'on', 'on', 'on')
    assert l3['prompt_self_layers'] == 0 and l4['prompt_self_layers'] == 2
    assert _diff(load('ksp10_L3_full'), load('ksp10_L4_full_selfenc')) == {'prompt_self_layers'}
    for c in e.values():
        assert c['bias'] == 'off' and c['pt_jitter'] == 0.0 and c['dup_pos_tol_m'] == 0.001
        assert C.world_branch_needed(c)
    assert C.uses_absolute_slots(l1) and not any(C.uses_absolute_slots(c) for c in (l2, l3, l4))


def test_hybrid_configs():
    a = load('ksp10_L1_A_abspe')
    hr, hb = (C.resolve(load(n)['encoder']) for n in HYBRID)
    for h in (hr, hb):
        assert C.uses_absolute_slots(h) and h['prompt_pe'] == 'absolute' and not C.is_bpp_equivalent(h)
        assert (h['mem_split'], h['events'], h['u_pe'], h['dup_norm']) == ('paired', 'on', 'on', 'on')
        assert (h['query_world_token'], h['query_coord_token'], h['prompt_self_layers']) == ('on', 'on', 0)
        assert C.world_branch_needed(h) and C.query_localisation_needed(h) and C.n_extra_query_tokens(h) == 2
    assert (hr['rope'], hr['bias']) == ('task', 'off') and (hb['rope'], hb['bias']) == ('off', 'on')
    assert _diff(load('ksp10_H_rope'), load('ksp10_H_bias')) == {'rope', 'bias'}
    assert _diff(a, load('ksp10_H_rope')) == {'rope', 'query_world_token', 'query_coord_token'}
    assert _diff(load('ksp10_L3_full'), load('ksp10_H_rope')) == {'prompt_pe'}
    for n in HYBRID:
        c = load(n)
        assert c['data'] == a['data'] and c['train'] == a['train'] and c['init'] == a['init'] == 'stage0'
        assert c.get('training') == a.get('training') and c['suite'] == 'chain' and c['name'] == n
    assert C.resolve_train(load('ksp10_H_bias')['train'])['beta_freeze'] == 0.1   # beta = 0 for the first 10 %


def test_ego_configs():
    l3 = load('ksp10_L3_full')
    l2 = load('ksp10_L2_B_pooled')                     # E_* base = L2 (B only), rebased 2026-10-17 after the ladder
    ef, ep = (C.resolve(load(n)['encoder']) for n in EGO)
    assert _diff(l2, load('ksp10_E_full')) == {'coord_scheme', 'rope_period_max', 'coord_period_max'}
    assert _diff(load('ksp10_E_full'), load('ksp10_E_pooled')) == {'ego_metric'}
    for e in (ef, ep):                                 # the L2 memory: pooled chunk token, no events, no u
        assert e['mem_split'] == 'pooled' and e['events'] == 'off' and e['u_pe'] == 'off' and e['dup_norm'] == 'on'
        assert e['rope'] == 'task' and e['prompt_pe'] == 'none' and e['prompt_self_layers'] == 0
    for e in (ef, ep):
        assert e['coord_scheme'] == 'ego_world' and e['ego_key'] == 'eye_in_hand_rgb' != e['world_key']
        assert e['rope_period_max'] == e['coord_period_max'] == 32.0
        assert e['rope_period_min'] == e['coord_period_min'] == 0.5
        assert C.world_branch_needed(e) and C.query_localisation_needed(e) and not C.uses_absolute_slots(e)
        assert e['localizer_phase'] != 'off' and e['world_vit'] == 'frozen_copy'
    assert (ef['ego_metric'], ep['ego_metric']) == ('task_weighted', 'pooled')
    for n in EGO:
        c = load(n)
        assert c['name'] == n and c['data'] == l3['data'] and c['train'] == l3['train'] and c['init'] == 'stage0'
    for n in EXPECTED - set(EGO):                      # every other shipped config keeps the v10 coordinate
        assert C.resolve(load(n)['encoder'])['coord_scheme'] == 'world', n


def test_regression_is_the_bpp_path_without_extras():
    c = load('ksp10_bpp_regression')
    enc = C.resolve(c['encoder'])
    assert C.is_bpp_equivalent(enc) and not C.world_branch_needed(enc) and C.n_extra_query_tokens(enc) == 0
    assert c['data']['aug']['p_aug'] == 0.0 and not c['data']['partner'] and not c['data']['masks']
    assert c['init'] is None


MAIN = 'ksp10_L2_B_pooled'                          # Phase 1 rule b (2026-10-17): L2 = 61.2 >= 58.0 -> MAIN switches


def test_main_and_later_configs():
    l3 = load('ksp10_L3_full')
    main = load(MAIN)
    for n, suite in (('ksp10_chain', 'chain'), ('ksp10_combination', 'combination')):
        c = load(n)
        assert c['suite'] == suite and not _diff(main, c) and c['data'] == l3['data'] and c['init'] == 'stage0'
    plate = load('ksp10_chain_plate')
    assert _diff(l3, plate) == {'world_image'} and plate['data']['world_image'] == 'masked_plate'
    noaug = load('ksp10_chain_noaug')
    assert not _diff(l3, noaug) and noaug['data']['aug']['p_aug'] == 0.0
    assert {k: v for k, v in noaug['data'].items() if k != 'aug'} == {k: v for k, v in l3['data'].items() if k != 'aug'}
    for n in EXPECTED - {'ksp10_bpp_regression'}:
        c = load(n)
        enc = C.resolve(c['encoder'])
        # the v9.6 smoke world / localiser settings (online, full patch space, 16-d task-weighted metric)
        assert (enc['patch_space'], enc['localizer_proj_dim'], c['data']['world_source']) == ('full', 16, 'online')
        assert not c['data']['partner'] and c['data']['partner_diag_prob'] == 0.05 and c['data']['query_masks']


def test_launcher_config_rules():
    try:
        mod = launcher()
    except ImportError as exc:
        pytest.skip(str(exc))
    no_init = NS(init_checkpoint=None, allow_no_init=False)
    with pytest.raises(ValueError):
        mod.check_run_config(mod.load_run_config('ksp10_L3_full'), no_init)
    for n in EXPECTED - {'ksp10_bpp_regression'}:
        mod.check_run_config(mod.load_run_config(n), NS(init_checkpoint='x.ckpt', allow_no_init=False))
    mod.check_run_config(mod.load_run_config('ksp10_bpp_regression'), no_init)
    with pytest.raises(ValueError):
        mod.check_run_config(mod.load_run_config('ksp10_bpp_regression'), NS(init_checkpoint='x.ckpt',
                                                                              allow_no_init=False))
    assert mod.CONFIG_DIR == CONFIGS and mod.KSP10_POLICY == 'ksp10.policy.KSP10Policy'

def test_l2b_bias_is_l2_plus_bias():
    """L2b (2026-10-18): a copy of L2 with bias on; beta frozen for the first 10 % as in H_bias."""
    assert _diff(load('ksp10_L2_B_pooled'), load('ksp10_L2b_bias')) == {'bias'}
    assert load('ksp10_L2b_bias')['encoder']['bias'] == 'on'
    assert C.resolve_train(load('ksp10_L2b_bias')['train'])['beta_freeze'] == 0.1
