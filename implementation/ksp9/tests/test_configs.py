"""v9 run configs (implementation/ksp9/configs/*.yaml) and the launcher's config rules (needs pyyaml only)."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

yaml = pytest.importorskip('yaml')

from ksp9 import config as C  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
CONFIGS = ROOT / 'implementation' / 'ksp9' / 'configs'


def load(name):
    return yaml.safe_load((CONFIGS / f'{name}.yaml').read_text())


def launcher():
    spec = importlib.util.spec_from_file_location('ksp9_launcher_test', ROOT / 'tools' / 'ksp9' / 'train_ksp9.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_all_configs_resolve():
    names = sorted(p.stem for p in CONFIGS.glob('*.yaml'))
    assert {'ksp9_chain', 'ksp9_combination', 'ksp9_stage0', 'bpp_r1_regression', 'm0_tempo'} <= set(names)
    for n in names:
        cfg = load(n)
        enc = C.resolve(cfg['encoder'])
        tr = C.resolve_train(cfg['train'])
        assert int(cfg['stage']) == int(tr['stage'])
        if enc['world_mask'] == 'on':
            assert cfg['data']['masks']


def test_bpp_r1_regression_is_the_degenerate_path_without_extras():
    cfg = load('bpp_r1_regression')
    enc = C.resolve(cfg['encoder'])
    assert C.is_bpp_degenerate(enc) and not C.events_enabled(enc)
    assert cfg['data']['aug']['p_aug'] == 0.0 and not cfg['data']['partner'] and not cfg['data']['masks']
    m0 = load('m0_tempo')
    assert C.is_bpp_degenerate(C.resolve(m0['encoder'])) and m0['data']['aug']['p_aug'] == 0.5


def test_stage_configs():
    s0 = load('ksp9_stage0')
    assert s0['train']['stage'] == 0 and not s0['data']['query_masks']
    for n in ('ksp9_chain', 'ksp9_combination'):
        c = load(n)
        assert c['train']['stage'] == 1 and c['init'] == 'stage0' and c['data']['query_masks']
        # spec defaults, no silent overrides - except the documented world-cache patch space (§15.13.4): the default
        # stays 'full' so v9.4 online checkpoints (smoke) rebuild exactly; main runs read the cache -> 'proj'
        assert C.resolve(c['encoder']) == C.resolve({'patch_space': 'proj', 'localizer_proj_dim': 64,
                                                     'prompt_proprio': 'absolute'})       # §15.16 (v9.6)
        assert c['data']['world_source'] == 'cache' and c['data']['world_cache_root']
        assert C.resolve_train(c['train'])['stage1_event_losses'] == 'off' and not c['data']['partner']


def test_launcher_config_rules():
    try:
        mod = launcher()
    except ImportError as exc:          # the launcher imports tools/ksp/train_ksp.py (stdlib only) - should not fail
        pytest.skip(str(exc))
    args = NS(init_checkpoint=None, allow_no_init=False)
    with pytest.raises(ValueError):
        mod.check_run_config(mod.load_run_config('ksp9_chain'), args)
    mod.check_run_config(mod.load_run_config('ksp9_chain'), NS(init_checkpoint='x.ckpt', allow_no_init=False))
    mod.check_run_config(mod.load_run_config('bpp_r1_regression'), args)
    mod.check_run_config(mod.load_run_config('ksp9_stage0'), args)


def test_one_patch_space_for_train_ga_eval():
    """FABLE-REVIEW 18 (approved): every run config trains in the cache's patch space and reads the cache."""
    for n in ('ksp9_stage0', 'ksp9_chain', 'ksp9_combination'):
        c = load(n)
        assert c['encoder']['patch_space'] == 'proj' and c['encoder']['world_vit'] == 'frozen_copy', n
        assert c['data']['world_source'] == 'cache' and c['data']['world_cache_root'], n



def test_v95_smoke_config():
    """§15.15.7: online full patch space (validated localiser), HSMM fixed, L_diff only, init from Stage 0."""
    c = load('ksp9_chain_smoke_v95')
    enc = C.resolve(c['encoder'])
    assert enc['patch_space'] == 'full' and enc['localizer_proj_dim'] == 16 and enc['hsmm_trainable_stage1'] == 'off'
    assert enc['world_vit'] == 'frozen_copy' and enc['world_proj'] == 'fixed' and enc['world_augment'] == 'off'
    assert c['data']['world_source'] == 'online' and not c['data']['partner'] and c['init'] == 'stage0'
    assert C.resolve_train(c['train'])['stage1_event_losses'] == 'off'



def test_v96_smoke_and_ablation_configs():
    """§15.16: v9.6 = v9.5 + prompt_proprio absolute; PE-only (beta 0 all run) and absolute-PE + bias ablations."""
    v95, v96 = load('ksp9_chain_smoke_v95'), load('ksp9_chain_smoke_v96')
    e95, e96 = C.resolve(v95['encoder']), C.resolve(v96['encoder'])
    assert e96['prompt_proprio'] == 'absolute' and e95['prompt_proprio'] == 'none'
    assert {k for k in e96 if e96[k] != e95[k]} == {'prompt_proprio'}
    assert v96['data'] == v95['data'] and C.resolve_train(v96['train']) == C.resolve_train(v95['train'])
    pe = load('ksp9_chain_smoke_v96_peonly')
    assert C.resolve(pe['encoder']) == e96 and all(C.curriculum(1, p, C.resolve_train(pe['train']))['beta_frozen']
                                                  for p in (0.0, 0.5, 1.0))
    ab = C.resolve(load('ksp9_chain_smoke_v96_abspe')['encoder'])
    assert ab['prompt_pe'] == 'absolute' and ab['bias'] == 'on' and not C.is_bpp_degenerate(ab)
    for n in ('ksp9_stage0', 'ksp9_chain', 'ksp9_combination'):
        assert load(n)['encoder']['prompt_proprio'] == 'absolute'
