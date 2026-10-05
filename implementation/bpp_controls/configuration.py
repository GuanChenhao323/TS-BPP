"""A separately named X10.2 training config from the reviewed native recipe."""
import copy

from omegaconf import OmegaConf, open_dict

from .workspace import control_source_receipt


def compose_history_control_config(protocol, selection, *, run_name, history_settings,
                                   data_settings, training_settings, training_state, workers=0):
    if selection['suite'] != protocol.suite or selection['time_protocol'] != 'r1_post_action':
        raise ValueError('Require the same reviewed suite and causal R1 protocol')
    if type(workers) is not int or not 0 <= workers <= 8:
        raise ValueError('Require explicit 0..8 workers')
    count = len(selection['task_uids'])
    train, val = selection['train_episode_uids'], selection['validation_episode_uids']
    if (not count or len(set(selection['task_uids'])) != count or len(selection['manifest_paths']) != count
            or selection['expected_train_demos'] != 20 or selection['expected_val_demos'] != 5
            or len(train) != 20 * count or len(val) != 5 * count
            or len(set(train + val)) != len(train) + len(val)):
        raise ValueError('Require the same complete declared task selection and disjoint 20/5 split')
    if set(history_settings) != {'history_heads', 'history_layers'}:
        raise ValueError('Declare the ordinary history attention architecture explicitly')
    required = {'clock_provider', 'model_version', 'unroll_steps', 'history_size',
                'max_history_seconds', 'query_stride'}
    if set(data_settings) != required or not data_settings['clock_provider']:
        raise ValueError('Control data uses explicit causal clocks, never semantic providers')
    if set(training_settings) != {'microbatch_size', 'validation_microbatch_size'} or any(
            type(value) is not int or value < 1 for value in training_settings.values()):
        raise ValueError('Require both positive logical microbatch sizes')
    if not isinstance(training_state.get('protocol'), dict):
        raise ValueError('Declare the same source/checkpoint/epoch protocol')
    cfg = copy.deepcopy(protocol.cfg)
    OmegaConf.set_readonly(cfg, False)
    native = OmegaConf.to_container(cfg.model, resolve=True)
    with open_dict(cfg):
        cfg._target_ = 'bpp_controls.workspace.ResumableHistoryMatchedWorkspace'
        cfg.model = dict(_target_='bpp_controls.factory.build_history_matched_policy', _recursive_=False,
            native_model_config=native, **copy.deepcopy(history_settings), unroll_steps=data_settings['unroll_steps'])
        cfg.exp_name = run_name
        cfg.logging.name = run_name
        cfg.logging.resume = False
        cfg.training.rollout_every = -1
        cfg.training.sample_every = -1
        cfg.dataloader.num_workers = workers
        cfg.val_dataloader.num_workers = workers
        # Preserve native unseen task-success checkpoint selection. The
        # control evaluation hook must supply it before an experiment can run.
        data = cfg.task.dataset
        data._target_ = 'tsbpp.canonical_libero_dataset.CanonicalLiberoDataset'
        for key in ('manifest_paths', 'task_uids', 'train_episode_uids', 'expected_train_demos',
                    'expected_val_demos', 'time_protocol', 'causal_sidecar_manifest', 'causal_sidecar_sha256'):
            data[key] = copy.deepcopy(selection[key])
        data.role, data.strict_distinct_episode, data.use_cache, data.val_ratio = 'train', False, False, 0.0
        cfg.history_control_data = copy.deepcopy(data_settings)
        cfg.history_control_training = copy.deepcopy(training_settings)
        cfg.training_state = copy.deepcopy(training_state)
        cfg.training_state.protocol.history_control_sources = control_source_receipt()
    return cfg
