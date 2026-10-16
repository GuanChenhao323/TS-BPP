"""The step-time profiler must not register parameters: `self._bwd_hook_param = p0` registered an alias of the first
trainable parameter at policy level, reordered parameters() after BPP built the EMA, and the EMA step paired shadows with
the wrong parameters (Stage 0 proj runs, 2026-10-16: 'size of tensor a (768) must match ... tensor b (0)')."""
import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('omegaconf')
pytest.importorskip('behavior_prompting')
from ksp9.policy import KSP9Policy  # noqa: E402


def test_arm_bwd_timer_keeps_parameter_order():
    m = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Linear(4, 1))
    m.extra = torch.nn.Parameter(torch.zeros(()), requires_grad=False)
    before = [(n, id(p)) for n, p in m.named_parameters()]
    loss = m(torch.randn(2, 3)).sum()
    KSP9Policy._arm_bwd_timer(m, loss)
    assert [(n, id(p)) for n, p in m.named_parameters()] == before
    assert '_bwd_hook_param' not in m._parameters
    loss.backward()                                     # the hooks still fire
    assert getattr(m, '_t_bwd_end', None) is not None
