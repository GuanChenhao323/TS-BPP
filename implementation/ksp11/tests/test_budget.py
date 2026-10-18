"""v11 patch budget (spec §2.6, brief §2): all-or-nothing pooling per prompt (numpy only)."""
import numpy as np

from ksp11 import keyframes as KF


def test_budget_rule_chain_and_combination():
    # Chain (spec §2.6): 10 event candidates + 2 random (agentview) + 4 wrist (grasp / release) -> pooled
    assert KF.budget(12 + 4, 2048) and KF.tokens_after_budget(16, True) == 16 * 49
    assert KF.budget([196] * 14, 2048) and KF.tokens_after_budget(14, True) == 686          # the spec's 686
    # Combination: 6 + 2 random + 2 wrist = 10 frames = 1960 <= 2048 -> full resolution
    assert not KF.budget(10, 2048) and KF.tokens_after_budget(10, False) == 1960
    assert not KF.budget([196] * 10, 2048) and KF.budget([196] * 11, 2048)
    assert not KF.budget(0, 2048)


def test_budget_is_all_or_nothing_and_pooling_keeps_footprint_mass():
    # mixed per-frame counts are summed before the decision: one decision per prompt
    assert KF.budget([196, 196, 49], 400) and not KF.budget([196, 196], 400)
    F = np.full((3, 196), 1.0 / 196, np.float32)
    F[1] = np.random.default_rng(0).random(196)
    F[1] /= F[1].sum()
    Fp = KF.pool_footprints(F)
    assert np.allclose(Fp.sum(1), F.sum(1), atol=1e-5) and np.allclose(Fp[0], 1.0 / 49)
