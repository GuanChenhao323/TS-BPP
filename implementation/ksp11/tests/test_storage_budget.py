"""M17 storage budget (storage hygiene): tools/ksp11/train_ksp11.py parse_storage_budget / resolve_storage_budget /
storage_budget_entry and the --storage-budget flag.

The launcher is loaded from its file the way test_ema_keep.py loads it (skip where its imports are missing). An invalid
$KSP11_STORAGE_BUDGET value raises argparse.ArgumentTypeError (the same parser as the CLI flag)."""
import argparse
import importlib.util
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]


def _launcher():
    spec = importlib.util.spec_from_file_location('ksp11_launcher_storage_test',
                                                  REPO / 'tools' / 'ksp11' / 'train_ksp11.py')
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except ImportError as exc:
        pytest.skip(str(exc))
    return mod


def test_parse_storage_budget():
    L = _launcher()
    assert L.parse_storage_budget('off') == 'off' and L.parse_storage_budget('OFF') == 'off'
    assert L.parse_storage_budget('400') == 400
    assert L.parse_storage_budget('1') == 1
    for bad in ('0', '401', '-5', 'abc', ''):
        with pytest.raises(argparse.ArgumentTypeError):
            L.parse_storage_budget(bad)


def test_resolve_storage_budget():
    L = _launcher()
    assert L.resolve_storage_budget('100', 'off') == (100, 'cli')
    assert L.resolve_storage_budget('off', '200') == ('off', 'cli')
    assert L.resolve_storage_budget(None, 'off') == ('off', 'env')
    assert L.resolve_storage_budget(None, '250') == (250, 'env')
    assert L.resolve_storage_budget(None, None) == (400, 'default')
    assert L.resolve_storage_budget(None, '') == (400, 'default')
    assert L.resolve_storage_budget(None, '  ') == (400, 'default')
    with pytest.raises(argparse.ArgumentTypeError):
        L.resolve_storage_budget(None, 'lots')
    with pytest.raises(argparse.ArgumentTypeError):
        L.resolve_storage_budget(None, '500')


def test_storage_budget_entry(tmp_path):
    L = _launcher()
    # the pre-M17 hard-coded dict
    assert L.storage_budget_entry(400, tmp_path) == dict(root=str(tmp_path), total_bytes=400_000_000_000,
                                                         reserve_bytes=16_000_000_000)
    assert L.storage_budget_entry(50, tmp_path)['total_bytes'] == 50_000_000_000
    assert L.storage_budget_entry('off', tmp_path) is None


def test_cli_flag():
    L = _launcher()
    p = L.build_parser()
    assert p.parse_args(['--out', '/tmp/x']).storage_budget is None
    assert p.parse_args(['--out', '/tmp/x', '--storage-budget', 'Off']).storage_budget == 'off'
    assert p.parse_args(['--out', '/tmp/x', '--storage-budget', '300']).storage_budget == 300
    with pytest.raises(SystemExit):
        p.parse_args(['--out', '/tmp/x', '--storage-budget', '401'])
