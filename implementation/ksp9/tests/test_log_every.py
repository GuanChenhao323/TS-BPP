"""Training-log cadence: log_every = 1 must log every step (v9.2 Stage 0 logged only step 1, 2026-10-16)."""
import pytest

pytest.importorskip('torch')
from ksp9.policy import log_due  # noqa: E402


def test_log_every_one_logs_every_step():
    assert all(log_due(s, 1) for s in range(1, 50))


def test_log_every_k_unchanged():
    for k in (2, 10, 50):
        assert [s for s in range(1, 200) if log_due(s, k)] == [s for s in range(1, 200) if s == 1 or s % k == 1]
