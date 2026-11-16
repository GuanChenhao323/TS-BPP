"""Exercise migrated commands and source locks in an isolated frozen checkout."""
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / 'tools/training'), str(ROOT / 'tools/experiments'), str(ROOT)]
import tools.training.backend as backend
import tools.training.cache as cache
import check_experiment_lock as checker


def test_remote_inspector_still_executes_on_stdin_without_a_source_file(tmp_path):
    script = (ROOT / 'tools/ops/inspect_formal_training.py').read_text()
    script = script.replace("ROOT = Path('/data/guanchenhao/ts_bpp')", f'ROOT = Path({str(tmp_path)!r})')
    result = subprocess.run([sys.executable, '-'], input=script, cwd='/',
                            env=dict(os.environ, PYTHONPATH=''), capture_output=True, text=True, check=True)
    assert json.loads(result.stdout) == {}


def test_hdf5_converter_remains_standalone_when_transferred(tmp_path):
    script = tmp_path / 'converter.py'
    shutil.copy2(ROOT / 'tools/data/compact_libero_hdf5.py', script)
    result = subprocess.run([sys.executable, str(script), '--help'], cwd='/',
                            env=dict(os.environ, PYTHONPATH=''), capture_output=True, text=True, check=True)
    assert 'usage:' in result.stdout


def test_frozen_snapshot_imports_and_commands_without_working_checkout(tmp_path):
    frozen, files = backend.snapshot(cache.Cache(tmp_path / 'cache'))
    assert 'tools/trainers/train_bpp_formal.py' in files
    assert not (frozen / 'tools/train_bpp_formal.py').exists()
    cwd = tmp_path / 'unrelated'; cwd.mkdir()
    # Isolated Python ignores ambient PYTHONPATH and the original working checkout.
    script = f'''
import importlib, pathlib, sys
root = pathlib.Path({str(frozen)!r})
sys.path[:0] = [str(root), str(root / 'implementation')]
for name in ('tools.trainers.train_bpp_formal', 'tools.evaluation.evaluate_author_bpp',
             'tools.checks.check_native_policy', 'tools.audits.libero_alignment_probe',
             'tools.training.backend', 'tools.training.evaluation',
             'ksp.eval.libero_rollout', 'ksp.eval.oracle_events'):
    module = importlib.import_module(name)
    assert pathlib.Path(module.__file__).is_relative_to(root), (name, module.__file__)
'''
    subprocess.run([sys.executable, '-I', '-c', script], cwd=cwd, check=True, capture_output=True, text=True)
    env = dict(os.environ, PYTHONPATH='', PYTHONDONTWRITEBYTECODE='1', TSBPP_PYTHON=sys.executable)
    for relative in ('tools/trainers/train_bpp_formal.py', 'tools/evaluation/evaluate_author_bpp.py',
                     'tools/checks/check_native_policy.py', 'tools/ksp/train_ksp.py',
                     'tools/ksp9/train_ksp9.py', 'tools/ksp10/train_ksp10.py', 'tools/ksp11/train_ksp11.py'):
        result = subprocess.run([sys.executable, str(frozen / relative), '--help'], cwd=cwd,
                                env=env, check=True, capture_output=True, text=True)
        assert 'usage:' in result.stdout
    result = subprocess.run(['bash', str(frozen / 'train.sh'), '--help'], cwd=cwd,
                            env=env, check=True, capture_output=True, text=True)
    assert 'usage:' in result.stdout
    backend.legacy.registered_source(frozen)


@pytest.mark.parametrize('relative', ['tools/trainers/train_bpp_formal.py',
    'tools/evaluation/evaluate_author_bpp.py', 'tools/checks/check_native_policy.py',
    'tools/_snapshot.py'])
def test_migrated_runtime_code_remains_in_training_identity(relative):
    before = {relative: 'old', 'tools/training/runner.py': 'controller'}
    after = dict(before, **{relative: 'changed'})
    assert backend.training_sources(before) != backend.training_sources(after)


def test_new_registrations_preserve_parent_protocol_and_evidence():
    current = backend.legacy.registered_source()
    provenance = current['source_layout_migration']
    parent = ROOT / provenance['parent_registration']
    assert checker.sha(parent) == provenance['parent_sha256']
    original = json.loads(parent.read_text())
    allowed = {'date', 'source_sha256', 'source_path_overrides', 'source_layout_migration', 'launcher_sha256'}
    assert {k:v for k,v in current.items() if k not in allowed} == {k:v for k,v in original.items() if k not in allowed}
    assert current['launcher_sha256'] == original['launcher_sha256']
    # When the real reference metadata is available, exercise its exact manifest.
    # It contains the old trainer; the evaluation helpers are additions, not moves.
    reference = ROOT / 'log/2026-11-15/action_cross/reference/resolved_config.yaml'
    if reference.is_file():
        assert checker.sha(reference) == current['reference_config_sha256']
        baseline_files = checker.load(reference)['training_state']['protocol']['implementation_files']
        variant = {'source_path_overrides':current['source_path_overrides'],
                   'source_sha256_overrides':current['source_sha256']}
        assert checker.registered_sources(baseline_files, variant) == current['source_sha256']


@pytest.mark.parametrize('moves,hashes', [
    ({'tools/missing.py':'tools/trainers/a.py'}, {'tools/trainers/a.py':'new'}),
    ({'tools/a.py':'../a.py'}, {'../a.py':'new'}),
    ({'tools/a.py':'tools/b.py'}, {'tools/b.py':'new'}),
    ({'tools/a.py':'tools/trainers/a.py'}, {}),
    ({'tools/a.py':'tools/trainers/a.py','tools/b.py':'tools/trainers/a.py'}, {'tools/trainers/a.py':'new'}),
])
def test_source_relocations_reject_missing_colliding_or_unhashed_paths(moves, hashes):
    with pytest.raises(ValueError):
        checker.registered_sources({'tools/a.py':'a', 'tools/b.py':'b'},
            {'source_path_overrides':moves, 'source_sha256_overrides':hashes})


def test_complete_preflight_checks_relocated_bytes_and_preserves_legacy_locks(tmp_path, monkeypatch):
    monkeypatch.setattr(checker, 'ROOT', tmp_path)
    def put(name, value):
        path = tmp_path / name; path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value)); return path
    old = 'tools/train_bpp_formal.py'; new = 'tools/trainers/train_bpp_formal.py'
    source = tmp_path / 'source'
    actual = put('source/' + new, 'source bytes')
    baseline = {'training_state': {'protocol': {'implementation_files': {old:'original-hash'}}}}
    put('baseline.json', baseline)
    hashes = {new:checker.sha(actual)}
    cfg = copy.deepcopy(baseline); cfg['training_state']['protocol']['implementation_files'] = hashes
    config = put('config.json', cfg)
    preparation = put('preparation.json', {'world_size':4, 'config_sha256':checker.sha(config), 'source_root':str(source)})
    variant = {'config_overrides':[], 'source_path_overrides':{old:new}, 'source_sha256_overrides':hashes}
    lock = {'reference_config':'baseline.json', 'reference_artifacts_sha256':{},
            'approved_variants':{'candidate':variant}, 'allowed_run_metadata_paths':[], 'preparation_fields':{'world_size':4}}
    path = put('lock.json', lock)
    args = SimpleNamespace(lock=path, variant='candidate', config=config, preparation=preparation,
        source_root=source, verify_assets=False, normalizer=None, selection=None, check_environment=False,
        eval_run=None, eval_trials=None)
    assert checker.check(args)[0] == []
    actual.write_text('modified')
    assert any('Source missing or changed' in e for e in checker.check(args)[0])
    actual.write_text(json.dumps('source bytes'))
    put('source/tools/trainers/unregistered.py', 'extra code')
    assert any('Unregistered source file' in e for e in checker.check(args)[0])
    # A legacy lock still retains its legacy entry; new paths are never inferred.
    assert checker.registered_sources({old:'original-hash'}, {'source_sha256_overrides':{}}) == {old:'original-hash'}
