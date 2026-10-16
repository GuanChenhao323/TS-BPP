"""max_train_steps must size the LR schedule and the KSP9 curriculum (v9.2 Stage 0 ran 3000 of 324 062 planned
steps: progress ended at 0.009, LR still in warm-up, match_forced_frac 0.3 never reached; 2026-10-16)."""
import pytest

pytest.importorskip('omegaconf')
pytest.importorskip('behavior_prompting')
from ksp9.workspace import capped_schedule  # noqa: E402


def test_stage0_cap():
    total, warm = capped_schedule(324062, 3000, 1, 1, 1, 0.05)
    assert (total, warm) == (3000, 150)


def test_cap_scales_with_world_and_epochs():
    assert capped_schedule(10**6, 5, 2, 1, 6, 0.05)[0] == 60


def test_uncapped_unchanged():
    assert capped_schedule(30478, None, 7, 1, 6, 0.05) == (30478, int(0.05 * 30478))
    assert capped_schedule(100, 10**6, 1, 1, 1, 0.05) == (100, 5)
