import copy
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest

TOOLS = Path(__file__).parents[1]
sys.path.insert(0, str(TOOLS))
import action_cross_screen as screen
import evaluate_action_cross_screen as evaluate
import preflight_action_cross_assets as assets
import preflight_action_cross_inputs as inputs


def budget():
    return dict(training=dict(num_epochs=7, max_train_steps=None, gradient_accumulate_every=1,
                              seed=0, mixed_precision='bf16', lr_scheduler='cosine', lr_warmup_proportion=.05,
                              clip_grad_norm=.3, use_ema=True), training_state=dict(stop_after_epoch=2),
                dataloader=dict(batch_size=100), optimizer=dict(lr=5e-5),
                task=dict(dataset=dict(aug_query_frac=.5, aug_prompt_frac=.5, aug_task_weight=3,
                                       aug_epoch_rows='natural', normalizer_episodes='natural',
                                       generated_train_episode_uids=list(range(5233)))))


def test_screen_rejects_compressed_or_changed_budget():
    cfg = budget()
    screen.validate_budget(cfg, dict(world_size=4))
    for section, key, value in [('training', 'num_epochs', 2), ('training', 'max_train_steps', 3),
                               ('training_state', 'stop_after_epoch', 7), ('dataloader', 'batch_size', 50),
                               ('optimizer', 'lr', .0002)]:
        changed = copy.deepcopy(cfg)
        changed[section][key] = value
        with pytest.raises(ValueError):
            screen.validate_budget(changed, dict(world_size=4))
    with pytest.raises(ValueError):
        screen.validate_budget(cfg, dict(world_size=8))


def test_nas_normalization_covers_nested_paths_and_preserves_hashes():
    from nas_paths import normalize
    x = {'file': '/data/guanchenhao/weights.pt', 'nested': ['/home/guanchenhao/BPP'], 'sha256': 'abc'}
    y = normalize(x)
    assert y == {'file': '/mnt/data/gch/data_guanchenhao/weights.pt',
                 'nested': ['/mnt/data/gch/home_guanchenhao/BPP'], 'sha256': 'abc'}
    assert normalize(y) == y and x['file'].startswith('/data/')


def test_sampling_fingerprints_ignore_private_additions_and_not_object_addresses():
    import numpy as np
    import torch
    a = {'obs': {'x': torch.tensor([1., 2.]), 'uids': np.array(['task::a', 'task::b'], dtype=object)}}
    b = copy.deepcopy(a)
    b['ksp11_history'] = torch.tensor([123.])
    b['obs']['ksp11_kf'] = {'images': torch.tensor([456.])}
    assert inputs.fingerprint(a) == inputs.fingerprint(b)
    b['obs']['x'][0] = 3
    assert inputs.fingerprint(a) != inputs.fingerprint(b)


def test_reference_sampling_receipt_round_trips_without_type_mismatch(tmp_path):
    import torch
    producer = inputs.sampling_summary([dict(index=0, seed=901, batch='a', rng='b')], 26124,
        ['task'], {(False, True), (True, False)}, {'scale': torch.tensor([1., 2.])})
    path = tmp_path / 'reference_inputs.json'
    inputs.save(path, producer)
    assert json.loads(path.read_text()) == producer


def test_initial_probe_uses_native_action_horizon_and_padded_condition():
    import torch
    class NativePolicy:
        action_horizon, action_dim, obs_feature_dim = 16, 10, 6
        def eval(self):
            return self
        def model(self, action, timestep, local_cond, global_cond):
            assert action.shape == (2, 16, 10)
            assert global_cond.shape == (2, 6) and torch.equal(global_cond[:, 4:], torch.ones(2, 2))
            assert local_cond is None
            return action + global_cond[:, :1, None]
    output = inputs.initial_probe(NativePolicy(), 4)
    assert output.shape == (2, 16, 10) and torch.isfinite(output).all()


def test_eval_command_keeps_reference_protocol_and_removes_busy_override():
    reference = dict(command=['old/eval.py', '--checkpoint', 'old.ckpt', '--gpu', '4', '--allow-busy-gpu',
                              '--n-envs', '25', '--n-inits', '50', '--seed', '2', '--relocation',
                              '--relocation-params', '{"distance_m":0.05}', '--out', 'old'])
    command = evaluate.eval_command(reference, Path('/source'), {'bpp_root': '/bpp'}, '/new/epoch_0002_ema.ckpt',
                                    'digest', 3, '/out')
    assert '--allow-busy-gpu' not in command
    for flag, value in [('--n-envs', '25'), ('--n-inits', '50'), ('--seed', '2'), ('--gpu', '3'),
                        ('--state-key', 'ema_model'), ('--checkpoint-sha256', 'digest')]:
        assert command[command.index(flag) + 1] == value


def fake_trials(successes):
    result = {}
    for i in range(500):
        key = (f'task{i // 50}', i % 50, f'prompt{i % 10}', i % 10)
        result[key] = dict(trial_id=f'{key[0]}/{i % 50}', success=i < successes,
                           relocation={'applied': True}, transform={'frames': [0, 20]})
    return result


def test_paired_gate_requires_both_absolute_thresholds_and_actual_inputs():
    old, new = fake_trials(176), fake_trials(191)
    report = evaluate.paired_report(old, new, 'reloc_0.05')
    assert report['passed'] and report['difference_percentage_points'] == 3
    assert len(report['improvements']) == 15 and not report['regressions']
    assert not evaluate.paired_report(old, fake_trials(190), 'reloc_0.05')['passed']
    assert not evaluate.paired_report(fake_trials(303), fake_trials(302), 'clean')['passed']
    changed = copy.deepcopy(new)
    changed[next(iter(changed))]['relocation']['applied'] = False
    with pytest.raises(ValueError, match='Applied relocation'):
        evaluate.paired_report(old, changed, 'reloc_0.05')
    changed = copy.deepcopy(new)
    changed.pop(next(iter(changed)))
    with pytest.raises(ValueError, match='pairs differ'):
        evaluate.paired_report(old, changed, 'reloc_0.05')


@pytest.mark.parametrize("approved", [False, True])
def test_historical_exception_requires_approval_and_current_fingerprints(tmp_path, monkeypatch, approved):
    def put(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
        return str(path)
    natural = [f'task::demo_{i}' for i in range(6220)]
    aug = [f'task::aug_{i}' for i in range(5233)]
    nfile = put(tmp_path / 'natural.json', dict(task_uid='task', canonical_path=str(tmp_path / 'raw/a.hdf5'),
        episodes=[dict(episode_uid=u, demo_key=f'demo_{i}') for i, u in enumerate(natural)]))
    afile = put(tmp_path / 'aug.json', dict(task_uid='task', canonical_path=str(tmp_path / 'aug_raw/a.hdf5'),
        episodes=[dict(episode_uid=u, demo_key=f'aug_{i}', aug_of='demo_0', aug_distance=.05)
                  for i, u in enumerate(aug)], arrays={}))
    side = put(tmp_path / 'side.json', {})
    digest = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
    data = dict(manifest_paths=[nfile], train_episode_uids=natural, generated_train_episode_uids=aug,
                generated_manifest_paths=[dict(path=afile, sha256=digest(afile))],
                causal_sidecar_manifest=side, causal_sidecar_sha256=digest(side), extra_causal_sidecars=[])
    cfg = dict(task=dict(dataset=data), ksp9_data=dict(
        image_root_map={'from': str(tmp_path / 'raw'), 'to': str(tmp_path / 'images')},
        aug_image_root_map={'from': str(tmp_path / 'aug_raw'), 'to': str(tmp_path / 'aug_images')}))
    run, reference = tmp_path / 'run', tmp_path / 'reference'
    # JSON syntax is valid YAML and exercises the actual loader.
    put(run / 'resolved_config.yaml', cfg)
    put(reference / 'resolved_config.yaml', cfg)
    put(run / 'preparation.json', dict(reference=str(reference)))
    registry = Path(put(tmp_path / 'registry.json', {'historical_data_content_evidence': None, 'historical_fingerprint_exception': {'approved': approved}}))
    monkeypatch.setattr(assets, 'REGISTRY', registry)
    if approved:
        for folder in ('raw', 'aug_raw', 'images', 'aug_images'):
            path = tmp_path / folder / 'a.hdf5'
            path.parent.mkdir(parents=True)
            path.write_bytes(b'fixture content')
        assets.verify(run)
        result = json.loads((run / 'asset_preflight.json').read_text())
        assert result['status'] == 'passed' and result['current_content_matches_historical'] is None
        assert len(json.loads((run / 'current_data_fingerprints.json').read_text())['files']) == 4
        (tmp_path / 'raw/a.hdf5').write_bytes(b'changed')
        with pytest.raises(ValueError, match='changed since'):
            assets.verify(run)
    else:
        with pytest.raises(ValueError, match='historical Screen E'):
            assets.verify(run)
        result = json.loads((run / 'asset_preflight.json').read_text())
        assert result['status'] == 'checking'
    assert result['augmented_episodes_without_array_fingerprints'] == 5233


def test_failed_recheck_replaces_previous_asset_success(tmp_path, monkeypatch):
    path = tmp_path / 'asset_preflight.json'
    path.write_text(json.dumps(dict(status='passed')))
    monkeypatch.setattr(sys, 'argv', ['preflight', '--run', str(tmp_path)])
    assert assets.main() == 1  # resolved_config is absent on this attempt
    assert json.loads(path.read_text())['status'] == 'blocked'


def test_native_task_order_uses_task_names_not_dictionary_keys():
    class Adapter:
        dataset_index_to_task_name = {0: 'natural', 1: 'aug', 2: 'natural'}
        def __len__(self): return 3
    order = inputs.task_order(Adapter())
    assert order == ['natural', 'aug', 'natural']
    assert next(i for i, task in enumerate(order) if task in {'aug'}) == 1


def test_completed_asset_stage_can_resume_and_rejects_changed_data(tmp_path):
    import time
    data = tmp_path / 'data.hdf5'
    data.write_bytes(b'original')
    config = tmp_path / 'resolved_config.yaml'
    config.write_text('config')
    fingerprint = tmp_path / 'current_data_fingerprints.json'
    fingerprint.write_text(json.dumps({'files': [{'path': str(data), 'bytes': 8}]}))
    (tmp_path / 'asset_preflight.json').write_text(json.dumps(dict(status='passed',
        config_sha256=screen.checker.sha(config), current_fingerprints_sha256=screen.checker.sha(fingerprint))))
    screen.completed_assets(tmp_path)
    data.write_bytes(b'changed data')
    with pytest.raises(ValueError, match='Data changed'):
        screen.completed_assets(tmp_path)


def test_real_torchrun_parser_keeps_application_run_flag():
    from torch.distributed.run import parse_args
    prefix = screen.distributed_prefix('python')
    parsed = parse_args(prefix[3:] + ['/source/nas_runtime.py', '/source/probe.py',
                                     '--run', '/run', '--mode', 'smoke'])
    assert parsed.training_script == '/source/nas_runtime.py'
    assert parsed.training_script_args == ['/source/probe.py', '--run', '/run', '--mode', 'smoke']
    assert parsed.nproc_per_node == '4'
