"""Epoch EMA checkpoint copies a state_dict that has non-tensor (dict) entries (Stage 0 crashed at its epoch end:
'dict' object has no attribute 'detach')."""
import collections

import pytest

torch = pytest.importorskip('torch')

from ksp9.workspace import cpu_state_copy  # noqa: E402


def test_cpu_state_copy_handles_dict_entries():
    sd = collections.OrderedDict(w=torch.ones(2, requires_grad=True), extra={'a': torch.zeros(1), 'b': 3})
    sd._metadata = {'': {'version': 1}}
    out = cpu_state_copy(sd)
    assert torch.equal(out['w'], torch.ones(2)) and not out['w'].requires_grad
    assert out['extra']['b'] == 3 and torch.equal(out['extra']['a'], torch.zeros(1))
    assert out._metadata == {'': {'version': 1}}
    out['extra']['b'] = 4
    assert sd['extra']['b'] == 3                         # deep copy
