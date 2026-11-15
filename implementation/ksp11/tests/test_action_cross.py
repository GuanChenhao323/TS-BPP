"""Pairwise direction, cache, initial identity and action-gradient contracts."""
import pytest

from ksp11 import config as C


def test_recipe_is_single_slot_action_only():
    import yaml
    from pathlib import Path
    recipe = yaml.safe_load((Path(__file__).parents[1] / 'configs/ksp12_chain_action_cross.yaml').read_text())
    cfg = C.resolve(recipe['encoder'])
    assert C.corr_enabled(cfg) and not C.corr_aux(cfg)
    assert C.n_slow_tokens(cfg) == 2 and recipe['train']['corr_weight'] == 0
    assert recipe['training']['num_epochs'] == 7
    for changed in ({'r_only': 'off'}, {'explicit_max': 4}, {'corr_input': 448}, {'matcher_heads': 4}):
        with pytest.raises(ValueError):
            C.resolve(dict(cfg, **changed))


def make_cross():
    torch = pytest.importorskip('torch')
    from ksp11.cross_image import ActionConditionedCrossImage
    torch.manual_seed(123)
    module = ActionConditionedCrossImage(16, 24, 8, 4)
    return torch, module


def test_identity_and_simultaneous_shared_directions():
    torch, module = make_cross()
    x, y, z = torch.randn(2, 9, 16), torch.randn(2, 9, 16), torch.randn(2, 16)
    a, b = module(x, y, z)
    assert torch.equal(a, x) and torch.equal(b, y)
    torch.nn.init.normal_(module.attn.out_proj.weight, std=.03)
    torch.nn.init.normal_(module.ffn[-1].weight, std=.03)
    a, b = module(x, y, z)
    b2, a2 = module(y, x, z)
    torch.testing.assert_close(a, a2, rtol=0, atol=0)
    torch.testing.assert_close(b, b2, rtol=0, atol=0)
    torch.testing.assert_close(b, module._direction(y, x, z), rtol=0, atol=0)
    assert not torch.allclose(b, module._direction(y, a, z))


def test_context_detaches_l2_but_trains_event_and_context_after_zero_start():
    torch, module = make_cross()
    semantic = torch.randn(2, 24, requires_grad=True)
    kinds = torch.tensor([1, 2])
    x, y = torch.randn(2, 9, 16), torch.randn(2, 9, 16)
    optimizer = torch.optim.SGD(module.parameters(), lr=.01)
    for _ in range(2):
        optimizer.zero_grad()
        a, b = module(x, y, module.make_context(semantic, kinds, 0))
        (a.square().mean() + b.square().mean()).backward()
        optimizer.step()
    assert semantic.grad is None
    for p in (module.context[0].weight, module.event.weight, module.attn.in_proj_weight):
        assert p.grad is not None and p.grad.abs().sum() > 0


def test_correspondence_matches_frozen_start_and_recomputes_each_current():
    torch = pytest.importorskip('torch')
    pytest.importorskip('timm')
    from ksp11.matcher import Correspondence
    torch.manual_seed(7)
    cross = Correspondence(16, 24, mode='action_cross', heads=4)
    frozen = Correspondence(16, 24, mode='frozen', heads=4)
    x = torch.randn(2, 49, 16)
    raw = torch.randn(2, 49, 16, requires_grad=True)
    footprint, kinds = torch.rand(2, 49), torch.tensor([1, 2])
    cache = cross.keys(raw, footprint, kinds)
    semantic = torch.randn(2, 24, requires_grad=True)
    cache['context'] = cross.cross_image.make_context(semantic, kinds, 0)
    reference = frozen.correspond(x, frozen.keys(raw.detach(), footprint, kinds))
    out = cross(x, cache)
    torch.testing.assert_close(out['q'], reference['q'], rtol=1e-5, atol=1e-7)
    out['r'].square().mean().backward()
    assert cross.cross_image.attn.out_proj.weight.grad.abs().sum() > 0
    assert raw.grad is None and semantic.grad is None
    assert cache['Kn'] is None and cache['raw'].grad_fn is None
    with torch.no_grad():
        torch.nn.init.normal_(cross.cross_image.attn.out_proj.weight, std=.02)
        first = cross.correspond(x, cache)['q']
        second = cross.correspond(x.flip(1), cache)['q']
        torch.testing.assert_close(second, first.flip(-1), rtol=1e-4, atol=1e-7)
    assert set(cache) == {'Kn', 'omega', 'kinds', 'C', 'N', 'grid', 'raw', 'context'}


def test_pair_cache_is_immutable_and_candidates_are_isolated():
    torch = pytest.importorskip('torch')
    pytest.importorskip('timm')
    from ksp11.matcher import Correspondence
    cross = Correspondence(16, 24, mode='action_cross', heads=4)
    torch.nn.init.normal_(cross.cross_image.attn.out_proj.weight, std=.03)
    x, raw = torch.randn(2, 49, 16), torch.randn(2, 49, 16)
    kinds = torch.tensor([1, 2])
    cache = cross.keys(raw, torch.rand(2, 49), kinds)
    cache['context'] = cross.cross_image.make_context(torch.randn(2, 24), kinds, 0)
    before = cache['raw'].clone()
    first = cross.correspond(x, cache)['q']
    changed = dict(cache, raw=cache['raw'].clone(), context=cache['context'].clone())
    changed['raw'][1] += torch.randn_like(changed['raw'][1])
    changed['context'][1] += 2
    second = cross.correspond(x, changed)['q']
    torch.testing.assert_close(first[:, 0], second[:, 0], rtol=0, atol=0)
    assert not torch.allclose(first[:, 1], second[:, 1])
    y = raw[:1].expand(2, -1, -1)
    z = cache['context'][:1].expand(2, -1)
    _, adapted1 = cross.cross_image(x, y, z)
    _, adapted2 = cross.cross_image(x + torch.randn_like(x), y, z)
    assert not torch.allclose(adapted1, adapted2)
    torch.testing.assert_close(cache['raw'], before, rtol=0, atol=0)
