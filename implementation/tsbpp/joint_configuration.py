"""Compose complete TS workspace configurations from the pinned BPP recipe.

This constructs a configuration, not an experiment-readiness certificate or
launcher. Explicit calibration, label and source receipts remain mandatory
inputs; missing semantic supervision is never supplied by this module.
"""
import copy

from omegaconf import OmegaConf, open_dict

from .joint_workspace import joint_execution_source_receipt


def compose_joint_training_config(protocol, selection, *, run_name, encoder_config,
                                  runtime_config, loss_weights, joint_data,
                                  joint_training, training_state,
                                  approved_sidecars, approved_prompt_pairs,
                                  progress_alignment_config=None,
                                  reference_progress_view="native", allow_legacy_reference_diagnostic=False,
                                  loss_supervision_provider=None, joint_evaluation=None, workers=0):
    """Preserve native optimization and data shapes, replace model/batch plumbing.

    This deliberately does not pass TS model changes through the BPP-only formal
    protocol validator. All configuration differences must be reported as TS
    method changes, not as an unchanged native policy reproduction.
    """
    if selection['suite'] != protocol.suite or type(workers) is not int or not 0 <= workers <= 8:
        raise ValueError('Require matching suite and 0..8 loader workers')
    tasks = selection['task_uids']
    train, val = selection['train_episode_uids'], selection['validation_episode_uids']
    if (not tasks or len(set(tasks)) != len(tasks)
            or len(selection['manifest_paths']) != len(tasks)
            or selection['expected_train_demos'] != 20 or selection['expected_val_demos'] != 5
            or len(train) != 20 * len(tasks) or len(val) != 5 * len(tasks)
            or len(set(train + val)) != len(train) + len(val)):
        raise ValueError('Require the complete declared R1 task selection and fixed disjoint 20/5 split')
    required = {'clock_provider', 'quality_provider', 'supervision_provider', 'pair_provider',
                'model_version', 'unroll_steps', 'history_size', 'max_history_seconds',
                'query_stride', 'supervision_mode'}
    if not required <= set(joint_data) or set(joint_data) - required - {'visual_history'} or not joint_data['clock_provider']:
        raise ValueError('Require explicit clock, quality, label and pair provider settings')
    sizes = {'microbatch_size', 'validation_microbatch_size'}
    if not sizes <= set(joint_training) or set(joint_training) - sizes - {'visual_protocol'}:
        raise ValueError('Require both explicit logical-batch microbatch sizes')
    if any(type(joint_training[key]) is not int or joint_training[key] < 1 for key in sizes):
        raise ValueError('Microbatch sizes must be positive integers')
    if 'visual_protocol' in joint_training:
        visual = joint_training['visual_protocol']
        if (set(visual) != {'name', 'deduplicate', 'checkpoint_frames'}
                or visual['name'] != 'episode-camera-view-temporally-consistent-v1'
                or type(visual['deduplicate']) is not bool or type(visual['checkpoint_frames']) is not int
                or visual['checkpoint_frames'] < 1):
            raise ValueError('Require the explicit approved temporal visual execution protocol')
    if joint_data.get('visual_history') == 'sparse_reference_current' and 'visual_protocol' not in joint_training:
        raise ValueError('Sparse RGB pools require the explicit shared visual execution protocol')
    if (training_state.get('stop_after_epoch') is not None
            or training_state.get('from_state') is not None):
        raise ValueError('Compose a complete initial run; resume belongs to the checked state loader')
    if not isinstance(training_state.get('protocol'), dict):
        raise ValueError('Require explicit source protocol and full-state persistence configuration')
    if selection['time_protocol'] != 'r1_post_action':
        raise ValueError('Joint causal training requires the reviewed R1 source-time protocol')
    cfg = copy.deepcopy(protocol.cfg)
    OmegaConf.set_readonly(cfg, False)
    native = OmegaConf.to_container(cfg.model, resolve=True)
    with open_dict(cfg):
        cfg._target_ = 'tsbpp.joint_workspace.ResumableJointTrainPolicyWorkspace'
        cfg.model = dict(_target_='tsbpp.structured_factory.build_joint_policy', _recursive_=False,
            native_model_config=native, encoder_config=copy.deepcopy(encoder_config),
            runtime_config=copy.deepcopy(runtime_config), loss_weights=copy.deepcopy(loss_weights),
            supervision_mode=joint_data['supervision_mode'], unroll_steps=joint_data['unroll_steps'],
            approved_sidecars=copy.deepcopy(approved_sidecars),
            approved_prompt_pairs=copy.deepcopy(approved_prompt_pairs),
            progress_alignment_config=copy.deepcopy(progress_alignment_config),
            reference_progress_view=reference_progress_view,
            allow_legacy_reference_diagnostic=allow_legacy_reference_diagnostic,
            loss_supervision_provider=copy.deepcopy(loss_supervision_provider))
        cfg.exp_name = run_name
        cfg.logging.name = run_name
        cfg.logging.resume = False
        cfg.training.rollout_every = protocol.cfg.training.rollout_every if joint_evaluation else -1
        cfg.training.sample_every = -1
        cfg.joint_evaluation = copy.deepcopy(joint_evaluation)
        cfg.dataloader.num_workers = workers
        cfg.val_dataloader.num_workers = workers
        # Checkpoint policy is caller-owned.  CVPR R1 launchers override this
        # native config namespace to k=0/final-EMA and disable training rollouts;
        # R0 reproduction may retain the upstream selection rule.
        data = cfg.task.dataset
        data._target_ = 'tsbpp.canonical_libero_dataset.CanonicalLiberoDataset'
        for key in ('manifest_paths', 'task_uids', 'train_episode_uids', 'expected_train_demos',
                    'expected_val_demos', 'time_protocol', 'causal_sidecar_manifest', 'causal_sidecar_sha256'):
            data[key] = copy.deepcopy(selection[key])
        for key in ('additional_manifest_paths', 'additional_train_episode_uids',
                    'additional_val_episode_uids'):
            if key in selection:
                data[key] = copy.deepcopy(selection[key])
        data.role = 'train'
        data.strict_distinct_episode = False
        data.use_cache = False
        data.val_ratio = 0.0
        cfg.joint_data = copy.deepcopy(joint_data)
        cfg.joint_training = copy.deepcopy(joint_training)
        cfg.training_state = copy.deepcopy(training_state)
        cfg.training_state.protocol.executed_ts_package = joint_execution_source_receipt()
    return cfg
