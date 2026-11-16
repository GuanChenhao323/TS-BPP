"""Full native-size X10.2 configuration and CPU constructor proof only.

No dataset, actor forward, workspace.run, validation, optimizer/EMA update,
checkpoint, real environment, GPU, or online download is performed.
The full-VAL draft is explicitly unapproved and cannot be used by this tool
for anything beyond construction and parameter/configuration inspection.
"""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_root), str(_root / "implementation")]

import argparse
import copy
import gc
import hashlib
import json
import os
import time


SUITES = {
    'chain': dict(run='bpp_r1_chain311_7epochs_seed0_20261001', tasks=311, epochs=7,
        registry='canonical_clock_registry_20261002_v1/chain311_clock_registry.json',
        registry_sha256='cc223433a252c70daa4fa83e244bb627448887100cc1f52d26fc315b37d44337',
        selection_file_sha256='23f64dc1bf38ca0da30d5e653500cecdeb85bd974a81677b9747faad7eaee243'),
    'combination': dict(run='bpp_r1_combination164_13epochs_seed0_20261001', tasks=164, epochs=13,
        registry='canonical_combination_clock_registry_20261003_v1/clock_registry.json',
        registry_sha256='26efb48d861e05b39739c7148e97d97930d0b70e1ab8f4cd1458eabd43dcda1f',
        selection_file_sha256='6d1b92001a8f64744233e3efef7a90d1cf930b464bfe14a6bde3f43f001c8f3a'),
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n',
                    encoding='ascii', newline='\n')


def parameter_shapes(module):
    return {name: list(parameter.shape) for name, parameter in module.named_parameters()}


def parameter_counts(module):
    return dict(total=sum(p.numel() for p in module.parameters()),
                trainable=sum(p.numel() for p in module.parameters() if p.requires_grad),
                frozen=sum(p.numel() for p in module.parameters() if not p.requires_grad))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, required=True)
    parser.add_argument('--bpp-root', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--native-reference-audit', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    for key, value in dict(CUDA_VISIBLE_DEVICES='', ACCELERATE_USE_CPU='true',
            HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', WANDB_MODE='disabled',
            PYTHONDONTWRITEBYTECODE='1', HF_HOME='/data/guanchenhao/hf_cache',
            TORCH_HOME='/data/guanchenhao/torch_cache', XDG_CACHE_HOME='/data/guanchenhao/xdg_cache',
            LIBERO_CONFIG_PATH='/data/guanchenhao/libero_config').items():
        os.environ[key] = value
    sys.dont_write_bytecode = True
    for path in (args.project_root / 'implementation', args.project_root,
                 args.bpp_root, args.bpp_root / 'deps' / 'LIBERO'):
        sys.path.insert(0, str(path))

    import hydra
    import torch
    from timm.models import get_pretrained_cfg
    from omegaconf import OmegaConf
    from behavior_prompting.train_network.model.diffusion.conditional_unet1d import ConditionalUnet1D
    from behavior_prompting.train_network.utils.training_utils import validate_optimizer_parameters
    from bpp_controls.configuration import compose_history_control_config
    from bpp_controls.workspace import control_source_receipt, ResumableHistoryMatchedWorkspace
    from tsbpp.formal_training_protocol import load_official_protocol
    from tools.trainers.train_bpp_formal import selection_from_snapshot

    torch.set_num_threads(4)
    started = time.monotonic()
    pretrained_cfg = get_pretrained_cfg('vit_base_patch16_clip_224.openai')
    if pretrained_cfg.hf_hub_id != 'timm/vit_base_patch16_clip_224.openai':
        raise ValueError('Native timm pretrain source differs from the reviewed cache')
    cache_root = Path(os.environ['HF_HOME']) / 'hub' / 'models--timm--vit_base_patch16_clip_224.openai'
    cache_revision = (cache_root / 'refs' / 'main').read_text().strip()
    cache_file = cache_root / 'snapshots' / cache_revision / 'pytorch_model.bin'
    if not cache_file.is_file():
        raise ValueError('Require the actual already-cached native pretrain; no download is permitted')
    before = control_source_receipt()
    native_files = {str(p.relative_to(args.bpp_root)): sha(p)
                    for p in sorted((args.bpp_root / 'behavior_prompting').rglob('*.py'))}
    selection_tool = args.project_root / 'tools' / 'trainers/train_bpp_formal.py'
    receipt = dict(control_and_shared=before, native_python=native_files, tool_sha256=sha(__file__),
        selection_tool_sha256=sha(selection_tool),
        cached_native_pretrain=dict(model='vit_base_patch16_clip_224.openai',
            repository=pretrained_cfg.hf_hub_id, revision=cache_revision, path=str(cache_file),
            bytes=cache_file.stat().st_size, sha256=sha(cache_file)))
    write_json(args.output / 'source_receipt.json', receipt)
    report = dict(schema='bpp-history-full-constructor-1', suites={}, formal_ready=False,
        production_validation_cap_changed=False, retained_TS_attempt_frame_equivalence_verified=False,
        actor_forward=False, dataset_instantiated=False, workspace_run_called=False,
        validation_performed=False, training_started=False, optimizer_or_ema_updated=False,
        checkpoint_written=False, online_download_permitted=False, cpu_only=True)
    write_json(args.output / 'report.json', report)

    for suite, expected in SUITES.items():
        suite_started = time.monotonic()
        run = args.data_root / 'runs' / expected['run']
        selection_path = run / 'selection.json'
        selection = json.loads(selection_path.read_text())
        preparation = json.loads((run / 'preparation.json').read_text())
        command = preparation['command']
        plan = Path(command[command.index('--plan') + 1])
        recomposed = selection_from_snapshot(plan, Path(selection['causal_sidecar_manifest']), suite)
        if recomposed != selection:
            raise ValueError('The full actual R1 selection no longer matches its source snapshot')
        selection_digest = hashlib.sha256(json.dumps(selection, sort_keys=True).encode()).hexdigest()
        selection_file_digest = sha(selection_path)
        if selection_file_digest != expected['selection_file_sha256']:
            raise ValueError('Actual selection changed from the reviewed root receipt')
        if (len(selection['task_uids']) != expected['tasks']
                or len(selection['train_episode_uids']) != expected['tasks'] * 20
                or len(selection['validation_episode_uids']) != expected['tasks'] * 5):
            raise ValueError('Require the whole reviewed task and 20/5 source budgets')
        registry = args.data_root / 'audit' / expected['registry']
        if sha(registry) != expected['registry_sha256']:
            raise ValueError('Reviewed physical-clock registry changed')
        protocol = load_official_protocol(args.bpp_root, suite)
        root_reference = OmegaConf.load(args.native_reference_audit / (suite + '_candidate.yaml'))
        state = OmegaConf.to_container(root_reference.training_state, resolve=True)
        state['protocol'] = dict(selection_sha256=selection_digest,
            causal_sidecar_sha256=selection['causal_sidecar_sha256'],
            comparison='separately_named_X10.2_canonical_sampled_history_control')
        cfg = compose_history_control_config(protocol, selection,
            run_name='constructor-only-history-control-' + suite,
            history_settings=dict(history_heads=8, history_layers=2),
            data_settings=dict(clock_provider=dict(
                _target_='tsbpp.canonical_clock_registry.ReviewedCanonicalClockProvider',
                registry_path=str(registry), registry_sha256=expected['registry_sha256']),
                model_version='constructor-only-history-control', unroll_steps=4,
                history_size=8, max_history_seconds=2.0, query_stride=12),
            training_settings=dict(microbatch_size=1, validation_microbatch_size=1),
            training_state=state, workers=0)
        native = OmegaConf.to_container(protocol.cfg, resolve=True)
        candidate = OmegaConf.to_container(cfg, resolve=True)
        inherited = {key: candidate[key] == native[key] for key in ('optimizer', 'ema', 'shape_meta')}
        inherited['native_model_recipe'] = candidate['model']['native_model_config'] == native['model']
        training_differences = {key: [value, candidate['training'][key]]
            for key, value in native['training'].items() if value != candidate['training'][key]}
        if not all(inherited.values()) or set(training_differences) != {'rollout_every', 'sample_every'}:
            raise ValueError('Control changed an inherited native architecture or training schedule')
        if (cfg.training.num_epochs != expected['epochs'] or cfg.training.max_val_steps != 64
                or cfg.dataloader.batch_size != 100 or cfg.val_dataloader.batch_size != 16):
            raise ValueError('Native epoch, batch, or production validation budget changed')
        production_path = args.output / (suite + '_production_candidate.yaml')
        OmegaConf.save(cfg, production_path)
        row = dict(status='production_configuration_composed_not_launched',
            tasks=expected['tasks'], train_episodes=20 * expected['tasks'],
            val_episodes=5 * expected['tasks'], epochs=expected['epochs'],
            selection_sorted_json_sha256=selection_digest, selection_file_sha256=selection_file_digest,
            plan_sha256=sha(plan), registry_sha256=sha(registry),
            inherited_exact=inherited, training_differences=training_differences,
            native_validation_cap=64, native_validation_query_cap=64 * 16,
            production_config_sha256=sha(production_path), official_sources=protocol.provenance,
            state_source_sha256=sha(args.native_reference_audit / (suite + '_candidate.yaml')),
            source_selection_files={str(path): sha(path) for path in
                (run / 'selection.json', run / 'preparation.json', plan,
                 Path(selection['causal_sidecar_manifest']), registry)},
            scheduler_length_measured=False,
            scheduler_note='Exact native cosine/warmup configuration; loader-derived length not instantiated')
        report['suites'][suite] = row
        write_json(args.output / 'report.json', report)
        # This executes the genuine full-size constructor and preserves its
        # native64 conflict. The one expected method guard is not bypassed.
        try:
            unexpected = ResumableHistoryMatchedWorkspace(cfg, output_dir=str(args.output / 'NEVER_RUN'))
        except ValueError as error:
            if str(error) != 'Require complete native epochs; evaluation uses the matched-input runner':
                raise
            row['production_constructor'] = dict(passed=False, expected_refusal=True, reason=str(error))
        else:
            del unexpected
            raise AssertionError('Production native64 unexpectedly passed the full-VAL guard')
        gc.collect()
        draft = copy.deepcopy(cfg)
        draft.training.max_val_steps = None
        draft_path = args.output / (suite + '_UNAPPROVED_full_val_constructor_draft.yaml')
        OmegaConf.save(draft, draft_path)
        row['unapproved_draft_config_sha256'] = sha(draft_path)
        workspace = ResumableHistoryMatchedWorkspace(draft, output_dir=str(args.output / 'NEVER_RUN'))
        policy, pair = workspace.model, workspace.model.obs_encoder.native_pair
        if any(parameter.device.type != 'cpu' for parameter in policy.parameters()):
            raise AssertionError('Constructor escaped the CPU-only boundary')
        if (policy.obs_feature_dim != 15360 or policy.action_dim != 10
                or policy.action_horizon != 16 or policy.unroll_steps != 4):
            raise AssertionError('Full-size native FiLM/action/U contract differs')
        optimizer = policy.get_optimizer(**cfg.optimizer)
        validate_optimizer_parameters(optimizer, policy)
        ids = [id(p) for group in optimizer.param_groups for p in group['params']]
        required = {id(p) for p in policy.parameters() if p.requires_grad}
        grouped_trainable = {id(p) for group in optimizer.param_groups for p in group['params'] if p.requires_grad}
        if len(ids) != len(set(ids)) or grouped_trainable != required:
            raise AssertionError('Native optimizer has missing or duplicate trainable parameters')
        native_groups = [dict(params=list(policy.model.parameters()))]
        native_groups.extend({**group, 'params': list(group['params'])}
                             for group in pair.get_optim_groups(cfg.optimizer.lr, cfg.optimizer.weight_decay))
        reference_optimizer = torch.optim.AdamW(native_groups, **cfg.optimizer)
        for index, group in enumerate(reference_optimizer.param_groups):
            actual = optimizer.param_groups[index]
            if ({k: v for k, v in actual.items() if k != 'params'}
                    != {k: v for k, v in group.items() if k != 'params'}
                    or [id(p) for p in actual['params']] != [id(p) for p in group['params']]):
                raise AssertionError('Native optimizer group membership or LR/decay/options changed')
        ema = hydra.utils.instantiate(cfg.ema, parameters=policy.parameters())
        if ema.optimization_step != 0 or len(ema.shadow_params) != len(list(policy.parameters())):
            raise AssertionError('EMA constructor differs or performed an update')
        for shadow, parameter in zip(ema.shadow_params, policy.parameters()):
            if (shadow.shape != parameter.shape or shadow.dtype != parameter.dtype
                    or shadow.device != parameter.device or not torch.isfinite(shadow).all()
                    or not torch.equal(shadow, parameter.detach())):
                raise AssertionError('Initial native EMA shadow is not the exact finite parameter copy')
        model_cfg = native['model']
        native_decoder = ConditionalUnet1D(input_dim=10, local_cond_dim=None, global_cond_dim=15360,
            **{key: model_cfg[key] for key in ('diffusion_step_embed_dim', 'down_dims', 'kernel_size',
                                            'n_groups', 'cond_predict_scale')})
        decoder_shapes = parameter_shapes(policy.model)
        if decoder_shapes != parameter_shapes(native_decoder):
            raise AssertionError('Native FiLM diffusion decoder parameter layout changed')
        shape_path = args.output / (suite + '_parameter_shapes.json')
        write_json(shape_path, parameter_shapes(policy))
        names = {id(p): name for name, p in policy.named_parameters()}
        groups_record = [{**OmegaConf.to_container(OmegaConf.create(
            {k: v for k, v in group.items() if k != 'params'}), resolve=True),
            'parameter_names': [names[id(p)] for p in group['params']],
            'parameter_elements': sum(p.numel() for p in group['params'])}
            for group in optimizer.param_groups]
        groups_path = args.output / (suite + '_optimizer_groups.json')
        write_json(groups_path, groups_record)
        row.update(status='full_size_unapproved_draft_constructor_passed_production_refused',
            draft_constructor_passed=True, draft_approved=False, parameter_counts=parameter_counts(policy),
            submodules={name: parameter_counts(module) for name, module in dict(
                native_pair=pair, native_decoder=policy.model, normalizer=policy.normalizer,
                history_features=policy.obs_encoder.history_features,
                history_temporal=policy.obs_encoder.history_temporal,
                history_readout=policy.obs_encoder.history_readout,
                history_norm=policy.obs_encoder.history_norm).items()},
            action_horizon=policy.action_horizon, action_dim=policy.action_dim,
            film_width=int(policy.obs_feature_dim), unroll_steps=policy.unroll_steps,
            optimizer_trainable_membership_exact_once=True, native_optimizer_groups_unchanged=True,
            native_decoder_parameter_shapes_equal=True, parameter_shapes_sha256=sha(shape_path),
            optimizer_groups_sha256=sha(groups_path), ema_shadow_parameters=len(ema.shadow_params),
            ema_shadow_elements=sum(p.numel() for p in ema.shadow_params), ema_optimization_step=0,
            ema_initial_shadow_exact_shape_dtype_device_values=True,
            native_optimizer_method=policy.get_optimizer.__func__.__qualname__,
            native_normalizer_class=type(policy.normalizer).__module__ + '.' + type(policy.normalizer).__name__,
            native_scheduler_class=type(policy.noise_scheduler).__module__ + '.' + type(policy.noise_scheduler).__name__,
            native_scheduler_config=dict(policy.noise_scheduler.config),
            seconds=time.monotonic() - suite_started)
        print(json.dumps(dict(suite=suite, status=row['status'], counts=row['parameter_counts'],
                              seconds=row['seconds'])), flush=True)
        write_json(args.output / 'report.json', report)
        del native_decoder, ema, optimizer, reference_optimizer, workspace, policy, pair, native_groups
        gc.collect()
    after = control_source_receipt()
    if (after != before or receipt['tool_sha256'] != sha(__file__)
            or receipt['selection_tool_sha256'] != sha(selection_tool)
            or receipt['cached_native_pretrain']['sha256'] != sha(cache_file)) or native_files != {
            str(p.relative_to(args.bpp_root)): sha(p)
            for p in sorted((args.bpp_root / 'behavior_prompting').rglob('*.py'))}:
        raise AssertionError('Inspected source changed during constructor proof')
    report.update(status='both_full_size_draft_constructors_passed_production_refused',
                  inspected_sources_unchanged=True, seconds=time.monotonic() - started)
    write_json(args.output / 'report.json', report)
    print(json.dumps(dict(status=report['status'], seconds=report['seconds'])), flush=True)


if __name__ == '__main__':
    main()
