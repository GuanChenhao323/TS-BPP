import hashlib
import json
import pickle
import sys
from types import SimpleNamespace as NS

import pytest


def test_pinned_normalizer_returns_saved_values_and_refuses_mutation(tmp_path):
    from tsbpp.pinned_normalizer import load_pinned_normalizer
    path = tmp_path / 'normalizer.pkl'
    value = {'scale': [1., 2.], 'offset': [.1, .2]}
    path.write_bytes(pickle.dumps(value))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert load_pinned_normalizer(path, digest) == value
    path.write_bytes(pickle.dumps({'scale': [10., 20.]}))
    with pytest.raises(ValueError, match='content changed'):
        load_pinned_normalizer(path, digest)


def test_optimizer_diagnostics_preserves_clipping_and_restores_scope(tmp_path, monkeypatch):
    torch = pytest.importorskip('torch')
    from ksp11.training_diagnostics import optimizer_diagnostics
    param = torch.nn.Parameter(torch.zeros(2))
    param.grad = torch.tensor([3., 4.])
    class Accelerator:
        def unwrap_model(self, model):
            return model
        def clip_grad_norm_(self, parameters, max_norm, norm_type=2):
            return torch.nn.utils.clip_grad_norm_(parameters, max_norm, norm_type)
    monkeypatch.setitem(sys.modules, 'accelerate', NS(Accelerator=Accelerator))
    monkeypatch.setenv('RANK', '0')
    old = Accelerator.clip_grad_norm_
    model = NS(named_parameters=lambda: [('obs_encoder.ksp11_slow.corr.cross_image.weight', param)])
    workspace = NS(model=model, optimizer=NS(param_groups=[{'lr': 2e-4}]), num_grad_steps=0,
                   cfg=NS(training=NS(use_ema=True)), output_dir=str(tmp_path))
    with optimizer_diagnostics(workspace):
        norm = Accelerator().clip_grad_norm_([param], .3)
    assert Accelerator.clip_grad_norm_ is old
    assert norm.item() == 5 and param.grad.norm().item() == pytest.approx(.3)
    record = json.loads((tmp_path / 'optimization.rank0.jsonl').read_text())
    assert record['module_gradient_norms_before_clip']['cross_image'] == 5
    assert record['clipped_fraction'] == 1 and record['learning_rates'] == [2e-4]
    with pytest.raises(RuntimeError):
        with optimizer_diagnostics(workspace):
            raise RuntimeError('test restoration')
    assert Accelerator.clip_grad_norm_ is old
