"""M16 EMA keep (storage hygiene): ksp11.workspace.prune_epoch_ema, the KSP11 on_training_epoch_end hook and the
tools/ksp11/train_ksp11.py --ema-keep-last / --ema-keep-epochs parsers.

ksp11.workspace imports omegaconf / behavior_prompting / the ksp9 workspace (torch) at module level. Where those are
missing (the CPU test box) the module is loaded with minimal stand-ins for exactly the imports that fail, restored after
each test; on the server the real module is used. prune_epoch_ema itself needs only the standard library.
Receipt rule tested here: ema_prune_receipt.json is written on EVERY call (also the keep_last None no-op and the
safety-gate refusal)."""
import argparse
import importlib
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
WS_FILE = REPO / 'implementation' / 'ksp11' / 'workspace.py'


# ------------------------------------------------------------------------------------------------ module loading
class _StubOmegaConf:
    @staticmethod
    def create(d):
        return d

    @staticmethod
    def select(cfg, key, default=None):
        node = cfg
        for part in key.split('.'):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    @staticmethod
    def to_container(c, resolve=True):
        return c


class _StubKSP9Workspace:
    def on_training_epoch_end(self, *, accelerator, ema_model, checkpoint_managers):
        return None


def _stub(name, **attrs):
    mod = types.ModuleType(name)
    mod.__dict__.update(attrs)
    return mod


def _importable(name):
    try:
        importlib.import_module(name)
        return True
    except Exception:            # noqa: BLE001 - torch / behavior_prompting missing on the CPU box
        return False


@pytest.fixture
def W(monkeypatch):
    try:
        import ksp11.workspace as real
        return real
    except Exception:            # noqa: BLE001
        pass
    stubs = {
        'omegaconf': dict(OmegaConf=_StubOmegaConf, open_dict=None),
        'behavior_prompting': {}, 'behavior_prompting.train_network': {},
        'behavior_prompting.train_network.workspace': dict(train_policy_workspace=_stub('tpw')),
        'tsbpp.resumable_workspace': dict(ResumableCrossEpisodeTrainPolicyWorkspace=object),
        'ksp9.workspace': dict(KSP9TrainPolicyWorkspace=_StubKSP9Workspace, ksp9_workspace_scope=None),
        'ksp9.data': dict(DEFAULT_DATA9={}),
        'ksp11.data': dict(ksp11_data_entry=None),
        'ksp11.warmstart': dict(check_ksp11_keys=None, new_key_counts=None, split_warm_start_keys=None),
    }
    for name, attrs in stubs.items():
        if not _importable(name):
            monkeypatch.setitem(sys.modules, name, _stub(name, **attrs))
    if 'ksp9.workspace' in sys.modules and not hasattr(sys.modules.get('ksp9'), 'workspace'):
        import ksp9
        monkeypatch.setattr(ksp9, 'workspace', sys.modules['ksp9.workspace'], raising=False)
    spec = importlib.util.spec_from_file_location('ksp11._workspace_m16_test', WS_FILE)
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = 'ksp11'
    spec.loader.exec_module(mod)
    return mod


def _launcher():
    spec = importlib.util.spec_from_file_location('ksp11_launcher_ema_test', REPO / 'tools' / 'ksp11' / 'train_ksp11.py')
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except ImportError as exc:
        pytest.skip(str(exc))
    return mod


def _ema(d, epoch, size=8):
    p = d / f'epoch_{epoch:04d}_ema.ckpt'
    p.write_bytes(b'x' * size)
    return p


def _ckdir(tmp_path, epochs=(1, 2, 3)):
    d = tmp_path / 'run' / 'checkpoints'
    d.mkdir(parents=True)
    for e in epochs:
        _ema(d, e)
    return d


def _names(d):
    return sorted(p.name for p in d.iterdir())


# ------------------------------------------------------------------------------------------------ prune_epoch_ema
def test_keep_last_1_keeps_newest_and_writes_receipt(W, tmp_path):
    d = _ckdir(tmp_path)
    out = W.prune_epoch_ema(d, newest_epoch=3, keep_last=1)
    assert out['deleted'] == [1, 2] and out['kept'] == [3] and out['reason'] is None
    assert not (d / 'epoch_0001_ema.ckpt').exists() and not (d / 'epoch_0002_ema.ckpt').exists()
    assert (d / 'epoch_0003_ema.ckpt').exists()
    receipt = json.loads((d / 'ema_prune_receipt.json').read_text())
    assert receipt['deleted'] == [1, 2] and receipt['kept'] == [3]
    assert receipt['newest_epoch'] == 3 and receipt['keep_last'] == 1 and receipt['keep_epochs'] == []
    assert receipt['utc'] and receipt == out


def test_keep_last_2(W, tmp_path):
    d = _ckdir(tmp_path)
    out = W.prune_epoch_ema(d, newest_epoch=3, keep_last=2)
    assert out['kept'] == [2, 3] and out['deleted'] == [1]
    assert _names(d) == ['ema_prune_receipt.json', 'epoch_0002_ema.ckpt', 'epoch_0003_ema.ckpt']


def test_keep_epochs_always_kept(W, tmp_path):
    d = _ckdir(tmp_path)
    out = W.prune_epoch_ema(d, newest_epoch=3, keep_last=1, keep_epochs=[1])
    assert out['kept'] == [1, 3] and out['deleted'] == [2] and out['keep_epochs'] == [1]
    assert (d / 'epoch_0001_ema.ckpt').exists() and not (d / 'epoch_0002_ema.ckpt').exists()


def test_receipt_overwritten_each_call(W, tmp_path):
    d = _ckdir(tmp_path, (1, 2))
    W.prune_epoch_ema(d, newest_epoch=2, keep_last=1)
    _ema(d, 3)
    W.prune_epoch_ema(d, newest_epoch=3, keep_last=1)
    receipt = json.loads((d / 'ema_prune_receipt.json').read_text())
    assert receipt['newest_epoch'] == 3 and receipt['deleted'] == [2] and receipt['kept'] == [3]


@pytest.mark.parametrize('case', ['missing', 'empty'])
def test_safety_gate_newest_missing_or_empty(W, tmp_path, case):
    d = _ckdir(tmp_path, (1, 2))
    if case == 'empty':
        _ema(d, 3, size=0)
    before = _names(d)
    out = W.prune_epoch_ema(d, newest_epoch=3, keep_last=1)
    assert out['deleted'] == [] and out['reason'] == 'newest EMA missing'
    assert out['kept'] == ([1, 2, 3] if case == 'empty' else [1, 2])
    assert _names(d) == sorted(before + ['ema_prune_receipt.json'])


def test_keep_last_none_is_noop_receipt_written(W, tmp_path):
    d = _ckdir(tmp_path)
    out = W.prune_epoch_ema(d, newest_epoch=3, keep_last=None)
    assert out['deleted'] == [] and out['kept'] == [1, 2, 3] and out['keep_last'] is None
    assert out['reason'] == 'keep_last None: keep all'
    assert json.loads((d / 'ema_prune_receipt.json').read_text())['kept'] == [1, 2, 3]
    assert all((d / f'epoch_{e:04d}_ema.ckpt').exists() for e in (1, 2, 3))


def test_other_files_and_sibling_dirs_untouched(W, tmp_path):
    d = _ckdir(tmp_path)
    others = [d / 'epoch_0001_ema.ckpt.tmp123', d / 'epoch_0004_ema.ckpt.tmp123', d / 'latest.ckpt',
              d / 'epoch_1_ema.ckpt', d / 'epoch_00002_ema.ckpt', d / 'xepoch_0001_ema.ckpt']
    for p in others:
        p.write_bytes(b'y')
    (d / 'training_state').mkdir()
    (d / 'training_state' / 'epoch_0001_ema.ckpt').write_bytes(b'z')
    sibling = d.parent / 'other'
    sibling.mkdir()
    _ema(sibling, 1)
    _ema(sibling, 2)
    out = W.prune_epoch_ema(d, newest_epoch=3, keep_last=1)
    assert out['deleted'] == [1, 2]
    assert all(p.exists() for p in others)
    assert (d / 'training_state' / 'epoch_0001_ema.ckpt').exists()
    assert _names(sibling) == ['epoch_0001_ema.ckpt', 'epoch_0002_ema.ckpt']


def test_newest_kept_even_if_higher_stale_epochs_exist(W, tmp_path):
    d = _ckdir(tmp_path, (1, 2, 5))         # epoch 5 left from an earlier attempt; newest written now is 3
    _ema(d, 3)
    out = W.prune_epoch_ema(d, newest_epoch=3, keep_last=1)
    assert 3 in out['kept'] and (d / 'epoch_0003_ema.ckpt').exists()


@pytest.mark.parametrize('bad', [0, -1, 1.0, '1', True])
def test_keep_last_validation(W, tmp_path, bad):
    d = _ckdir(tmp_path)
    with pytest.raises(ValueError):
        W.prune_epoch_ema(d, newest_epoch=3, keep_last=bad)
    assert all((d / f'epoch_{e:04d}_ema.ckpt').exists() for e in (1, 2, 3))


@pytest.mark.parametrize('bad', [['1'], [1.5], [True]])
def test_keep_epochs_validation(W, tmp_path, bad):
    d = _ckdir(tmp_path)
    with pytest.raises(ValueError):
        W.prune_epoch_ema(d, newest_epoch=3, keep_last=1, keep_epochs=bad)


# ------------------------------------------------------------------------------------------------ workspace hook
class _Acc:
    def __init__(self, main):
        self.is_main_process = main


def _workspace(W, tmp_path, monkeypatch, cfg, *, write_epoch=3, sizes=None):
    """A KSP11TrainPolicyWorkspace without __init__ whose ksp9 parent hook just writes epoch_{epoch}_ema.ckpt."""
    d = tmp_path / 'run' / 'checkpoints'
    d.mkdir(parents=True, exist_ok=True)
    calls = []

    def parent_hook(self, *, accelerator, ema_model, checkpoint_managers):
        calls.append(int(self.epoch))
        if accelerator.is_main_process:
            _ema(d, int(self.epoch))
        return 'stop-flag'

    monkeypatch.setattr(W.KSP9TrainPolicyWorkspace, 'on_training_epoch_end', parent_hook)
    ws = object.__new__(W.KSP11TrainPolicyWorkspace)
    ws.__dict__.update(cfg=W.OmegaConf.create(cfg), output_dir=str(tmp_path / 'run'), epoch=write_epoch)
    return ws, d, calls


def test_hook_prunes_after_parent_save(W, tmp_path, monkeypatch):
    ws, d, calls = _workspace(W, tmp_path, monkeypatch, dict(ksp9_save_epoch_ema=True, ksp11_ema_keep_last=1,
                                                             ksp11_ema_keep_epochs=[1]))
    _ema(d, 1)
    _ema(d, 2)
    stop = ws.on_training_epoch_end(accelerator=_Acc(True), ema_model=None, checkpoint_managers=None)
    assert stop == 'stop-flag' and calls == [3]
    assert _names(d) == ['ema_prune_receipt.json', 'epoch_0001_ema.ckpt', 'epoch_0003_ema.ckpt']


@pytest.mark.parametrize('cfg,main', [
    (dict(ksp9_save_epoch_ema=True, ksp11_ema_keep_last=None), True),
    (dict(ksp9_save_epoch_ema=True), True),                                  # pre-M16 config: no key -> keep all
    (dict(ksp9_save_epoch_ema=False, ksp11_ema_keep_last=1), True),
    (dict(ksp9_save_epoch_ema=True, ksp11_ema_keep_last=1), False),          # non-main rank
])
def test_hook_noop_cases(W, tmp_path, monkeypatch, cfg, main):
    ws, d, _ = _workspace(W, tmp_path, monkeypatch, cfg)
    _ema(d, 1)
    _ema(d, 2)
    ws.on_training_epoch_end(accelerator=_Acc(main), ema_model=None, checkpoint_managers=None)
    assert (d / 'epoch_0001_ema.ckpt').exists() and (d / 'epoch_0002_ema.ckpt').exists()
    assert not (d / 'ema_prune_receipt.json').exists()


def test_hook_prune_failure_never_fails_training(W, tmp_path, monkeypatch, caplog):
    ws, d, _ = _workspace(W, tmp_path, monkeypatch, dict(ksp9_save_epoch_ema=True, ksp11_ema_keep_last=1))

    def boom(*a, **k):
        raise OSError('disk gone')

    monkeypatch.setattr(W, 'prune_epoch_ema', boom)
    with caplog.at_level('WARNING'):
        stop = ws.on_training_epoch_end(accelerator=_Acc(True), ema_model=None, checkpoint_managers=None)
    assert stop == 'stop-flag' and 'EMA prune failed' in caplog.text


# ------------------------------------------------------------------------------------------------ CLI parsing
def test_cli_parsers():
    L = _launcher()
    assert L.parse_ema_keep_last('all') is None and L.parse_ema_keep_last('ALL') is None
    assert L.parse_ema_keep_last('2') == 2
    assert L.parse_ema_keep_epochs('2,7') == [2, 7] and L.parse_ema_keep_epochs('') == []
    assert L.parse_ema_keep_epochs(' 7, 2 ,2') == [2, 7]
    for bad in ('0', '-1', 'x', '1.5'):
        with pytest.raises(argparse.ArgumentTypeError):
            L.parse_ema_keep_last(bad)
    with pytest.raises(argparse.ArgumentTypeError):
        L.parse_ema_keep_epochs('2,x')


def test_cli_defaults_and_flags():
    L = _launcher()
    p = L.build_parser()
    a = p.parse_args(['--out', '/tmp/x'])
    assert a.ema_keep_last == 1 and a.ema_keep_epochs == []
    a = p.parse_args(['--out', '/tmp/x', '--ema-keep-last', 'all', '--ema-keep-epochs', '2,7'])
    assert a.ema_keep_last is None and a.ema_keep_epochs == [2, 7]
    with pytest.raises(SystemExit):
        p.parse_args(['--out', '/tmp/x', '--ema-keep-last', '0'])
