"""Fixed-source REFSCALE diagnostic using the existing native step-profile lifecycle.

This is a bounded single-device diagnostic, not a six-rank training continuation.
Optimizer world-size scaling and the unsharded scheduler horizon follow
profile_ts_joint_step.py exactly. No old weights or optimizer state are loaded.
"""
import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import time
from types import SimpleNamespace
from unittest.mock import patch


def digest_tensor(tensor):
    import torch
    value = tensor.detach().contiguous().cpu()
    return hashlib.sha256(value.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def common_parameter_digest(policy):
    result = hashlib.sha256()
    excluded = ('obs_encoder.verifier.memory_norm.', 'obs_encoder.verifier.score_input_norm.')
    for name, parameter in policy.named_parameters():
        if name.startswith(excluded):
            continue
        result.update((name + str(parameter.shape) + str(parameter.dtype)).encode())
        result.update(digest_tensor(parameter).encode())
    return result.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--source-plan', type=Path, required=True)
    parser.add_argument('--source-plan-sha256', required=True)
    parser.add_argument('--common-initial-sha256')
    parser.add_argument('--arm', choices=list('ABCD'), required=True)
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--updates', type=int, choices=(20, 100), required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    from check_native_policy import idle_gpu
    permit = idle_gpu(args.gpu)
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu), WANDB_MODE='disabled',
                      HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    from train_ts_crpa_fullscale import prepared_record, sha, save_json
    original = prepared_record(args.run)
    import hydra
    import numpy as np
    import torch
    from accelerate import Accelerator
    from accelerate.utils import send_to_device
    from omegaconf import OmegaConf
    from behavior_prompting.train_network.model.common.lr_scheduler import get_scheduler
    from behavior_prompting.train_network.utils.training_utils import validate_optimizer_parameters
    from tsbpp.canonical_joint_batch import QueryStart
    from tsbpp.joint_task_batching import JointSourcePlan, JointBatchedByTaskDataset
    from tsbpp.joint_workspace import JointTrainPolicyWorkspace, joint_execution_source_receipt
    from tsbpp.logical_batch_gradients import backward_joint_logical_batch
    from tsbpp.gradient_diagnostics import gradient_coverage, effect_gradient_diagnostics
    from tsbpp.refscale_protocol import model_for_arm, CONTRACT_ID
    from tsbpp.refscale_diagnostics import VerifierActivationCapture, effect_objective_summary
    from tsbpp import structured_training
    from run_refscale_zero_update import jsonable
    from check_perf08_joint_reference import rng_receipt

    if args.out.exists() or sha(args.source_plan) != args.source_plan_sha256:
        raise ValueError('Require fresh output and the bound source plan')
    cfg_path = args.run / 'resolved_config.yaml'
    if sha(cfg_path) != original['config_sha256']:
        raise ValueError('Original configuration changed')
    cfg = OmegaConf.load(cfg_path)
    plan = json.loads(args.source_plan.read_text())
    if (plan['schema'] != 'tsbpp-refscale-short-source-plan-1' or plan['role'] != 'train'
            or plan['seed'] != cfg.training.seed or len(plan['plans']) != 100):
        raise ValueError('Require the preregistered 100-update TRAIN source plan')
    if (cfg.dataloader.batch_size != 100 or cfg.joint_training.microbatch_size != 100
            or cfg.joint_data.supervision_mode != 'weak_progress'
            or cfg.joint_data.supervision_provider or cfg.training.mixed_precision != 'bf16'
            or cfg.training.gradient_accumulate_every != 1):
        raise ValueError('Require the original W batch100 BF16 single-microbatch protocol')
    torch.set_num_threads(4)
    random.seed(cfg.training.seed)
    np.random.seed(cfg.training.seed)
    torch.manual_seed(cfg.training.seed)
    policy = hydra.utils.instantiate(OmegaConf.create(model_for_arm(
        OmegaConf.to_container(cfg.model, resolve=True), args.arm)))
    common_initial = common_parameter_digest(policy)
    if args.common_initial_sha256 and common_initial != args.common_initial_sha256:
        raise ValueError('Common model parameters differ before any optimizer update')
    optimizer_world = int(original['world_size'])
    optimizer_settings = OmegaConf.to_container(cfg.optimizer, resolve=True)
    for key in ('lr', 'obs_encoder_lr'):
        if key in optimizer_settings:
            optimizer_settings[key] *= optimizer_world
    optimizer = policy.get_optimizer(**optimizer_settings)
    validate_optimizer_parameters(optimizer, policy)
    dataset = hydra.utils.instantiate(cfg.task.dataset)
    policy.register_training_split_info(dataset.get_training_split_info())
    with (args.run / 'normalizer.pkl').open('rb') as stream:
        policy.set_normalizer(pickle.load(stream))
    adapter = JointTrainPolicyWorkspace._adapter(SimpleNamespace(cfg=cfg), dataset)
    source = JointBatchedByTaskDataset(adapter, OmegaConf.to_container(cfg.dataloader, resolve=True),
        balanced=cfg.training.group_dataloader_by_task.balanced)
    if len(source) != plan['native_epoch_batches']:
        raise ValueError('Native epoch quota changed')
    total_steps = len(source) * int(cfg.training.num_epochs)
    scheduler = get_scheduler(cfg.training.lr_scheduler, optimizer=optimizer,
        num_warmup_steps=int(cfg.training.lr_warmup_proportion * total_steps),
        num_training_steps=total_steps, last_epoch=-1)
    accelerator = Accelerator(mixed_precision='bf16', gradient_accumulation_steps=1,
        dynamo_plugin=hydra.utils.instantiate(cfg.training.compilation_plugin))
    if accelerator.num_processes != 1:
        raise ValueError('This explicit diagnostic uses one physical device')
    policy, optimizer, scheduler = accelerator.prepare(policy, optimizer, scheduler)
    native = accelerator.unwrap_model(policy)
    ema = hydra.utils.instantiate(cfg.ema, parameters=native.parameters())
    ema.to(accelerator.device)
    native.train()
    visual = OmegaConf.to_container(cfg.joint_training.visual_protocol, resolve=True)
    if visual.pop('name') != 'episode-camera-view-temporally-consistent-v1':
        raise ValueError('Unexpected visual protocol')
    args.out.mkdir(parents=True)
    norm_parameters = {name: p for name, p in native.named_parameters()
        if name.startswith(('obs_encoder.verifier.memory_norm.',
                            'obs_encoder.verifier.score_input_norm.'))}
    optimizer_ids = {id(p) for group in optimizer.param_groups for p in group['params']}
    if any(id(p) not in optimizer_ids for p in norm_parameters.values()):
        raise ValueError('Normalization parameter missing from the native optimizer')
    save_json(args.out / 'protocol.json', dict(contract_id=CONTRACT_ID, arm=args.arm,
        updates=args.updates, physical_world_size=1, optimizer_world_size=optimizer_world,
        query_batch=100, optimizer_settings=optimizer_settings, scheduler_total_steps=total_steps,
        scheduler_scope='Original unsharded horizon; does not emulate six-rank scheduler stepping',
        execution_scope='Existing single-device native step-profile lifecycle; no DDP equivalence claim',
        common_initial_parameters_sha256=common_initial, source_config_sha256=sha(cfg_path),
        source_plan_sha256=args.source_plan_sha256, normalizer_sha256=sha(args.run / 'normalizer.pkl'),
        tool_sha256=sha(Path(__file__)), executed_package=joint_execution_source_receipt(),
        normalization_parameters=sum(p.numel() for p in norm_parameters.values()),
        ema_parameter_count=len(ema.shadow_params), native_parameter_count=len(list(native.parameters())),
        initial_rng=rng_receipt(), formal_training_started=False, old_states_loaded=False))
    original_effect = structured_training.weak_locator_effect_loss
    original_prediction = native.diffusion_prediction
    original_history_views = native.encode_history_views
    rows = []
    try:
        for index, item in enumerate(plan['plans'][:args.updates]):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            selected = JointSourcePlan(item['task_name'], item['prompt_uid'],
                tuple(QueryStart(**q) for q in item['queries']), item['paired_prompt_uid'],
                item['third_prompt_uid'], tuple(item['selected_indices']))
            batch = send_to_device(source.materialize_plan(selected), accelerator.device)
            data_done = time.perf_counter()
            if len(batch['query_uids']) != 100:
                raise ValueError('Require the complete real query batch100')
            marked = index + 1 in (1, 20, 100)
            effects = []
            noise = []
            reference_contracts = []
            backbone_calls = [0]
            start_rng = rng_receipt()

            def capture_effect(locator_logits, effect_logits, targets, **kw):
                result = original_effect(locator_logits, effect_logits, targets, **kw)
                if 'effect_target' not in targets:
                    return result
                row = dict(logits=effect_logits.detach().cpu().clone(),
                    targets=targets['effect_target'].detach().cpu().clone(),
                    weights=targets['effect_weight'].detach().cpu().clone(),
                    valid=kw['effect_valid'].detach().cpu().clone())
                effects.append(row)
                effect_logits.register_hook(lambda grad, row=row:
                    row.update(actual_logit_gradient=grad.detach().cpu().clone()))
                return result

            def capture_prediction(*values, **kw):
                result = original_prediction(*values, **kw)
                randomness = result[2]
                noise.append(dict(noise=digest_tensor(randomness.noise),
                    perturbation=digest_tensor(randomness.perturbation),
                    timesteps=digest_tensor(randomness.timesteps),
                    normalized_actions=digest_tensor(values[1])))
                return result

            def capture_history_views(history):
                views = original_history_views(history)
                if history['history_pair_valid'].shape[1] != 1:
                    return views
                observed = history['history_pair_valid'][:, 0, -1]
                if not bool(observed.any()):
                    reference_contracts.append(dict(status='all_reference_rows_legitimately_absent'))
                    return views
                if 'rgb_features' not in history:
                    raise ValueError('Real reference probe requires production visual preparation')
                normalized = native.normalizer.normalize(history['history_obs'])
                same_observation = {key: value[:, 0, -1][observed].unsqueeze(1).expand(
                    -1, 2, *value.shape[3:]) for key, value in normalized.items()}
                same_rgb = {key: value[:, 0][observed].unsqueeze(1).expand(-1, 2, -1)
                    for key, value in history['rgb_features'].items()}
                before_calls = backbone_calls[0]
                expected = views.native_observations[:, 0][observed]
                with torch.no_grad():
                    current = native.obs_encoder.encode_current_observation(
                        same_observation, rgb_features=same_rgb).reshape(
                            len(expected), 2, expected.shape[1], expected.shape[2])[:, -1]
                mask = views.native_valid[:, 0][observed]
                difference = float((current - expected)[mask].detach().abs().max())
                if difference != 0. or backbone_calls[0] != before_calls:
                    raise AssertionError('Native reference/current mismatch or extra visual forward')
                reference_contracts.append(dict(status='same_real_observation_same_augmented_features',
                    supported_rows=int(observed.sum()), native_current_max_abs=difference,
                    extra_backbone_calls=backbone_calls[0]-before_calls))
                return views

            with ExitStack() as stack:
                if marked:
                    capture = stack.enter_context(VerifierActivationCapture(native.obs_encoder.verifier))
                    stack.enter_context(patch.object(structured_training, 'weak_locator_effect_loss',
                        side_effect=capture_effect))
                    stack.enter_context(patch.object(native, 'diffusion_prediction',
                        side_effect=capture_prediction))
                if index == 0:
                    visited = set()
                    for backbone in native.obs_encoder.current_encoder.key_model_map.values():
                        if id(backbone) in visited:
                            continue
                        visited.add(id(backbone))
                        def count_backbone(_module, _inputs, _output):
                            backbone_calls[0] += 1
                        handle = backbone.register_forward_hook(count_backbone)
                        stack.callback(handle.remove)
                    stack.enter_context(patch.object(native, 'encode_history_views',
                        side_effect=capture_history_views))
                objective = backward_joint_logical_batch(policy, native, batch,
                    microbatch_size=100, autocast=accelerator.autocast, backward=accelerator.backward,
                    no_sync=accelerator.no_sync,
                    visual_protocol=dict(visual, global_seed=int(cfg.training.seed), optimizer_step=index))
            coverage = gradient_coverage(native)
            gradients = effect_gradient_diagnostics(native, detailed=marked)
            if (not all(x['finite'] for x in coverage.values())
                    or not np.isfinite(objective['loss'])):
                raise RuntimeError('Nonfinite loss or parameter gradient')
            norm = accelerator.clip_grad_norm_(native.parameters(), cfg.training.clip_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            ema.step(native.parameters())
            torch.cuda.synchronize()
            ended = time.perf_counter()
            if not torch.isfinite(norm) or ema.optimization_step != index + 1:
                raise RuntimeError('Nonfinite global norm or incorrect full-model EMA update count')
            if marked:
                torch.save(effects, args.out / f'actual_effect_tensors.update{index+1:03d}.pt')
                save_json(args.out / f'diagnostic.update{index+1:03d}.json', jsonable(dict(
                    activations=dict(capture.records), diffusion_randomness=noise,
                    effects=[effect_objective_summary(x['logits'], x['targets'], x['weights'], x['valid'],
                        coefficient=native.loss_weights.match) for x in effects], gradients=gradients,
                    reference_contracts=reference_contracts,
                    observed_backbone_calls=backbone_calls[0] if index == 0 else None,
                    training_reports=objective['microbatch_reports'])))
            row = dict(update=index+1, arm=args.arm, seconds=ended-started,
                data_seconds=data_done-started, instrumented=marked, loss=objective['loss'],
                losses=objective['losses'], denominators=objective['denominators'],
                gradient_norm_before_clip=float(norm),
                clip_scale=min(1.,float(cfg.training.clip_grad_norm)/max(float(norm),1e-30)),
                effect_gradient_summary=gradients['summary'], gradient_coverage=coverage,
                ema_updates=ema.optimization_step, lr=scheduler.get_last_lr(),
                peak_cuda_allocated=torch.cuda.max_memory_allocated(),
                peak_cuda_reserved=torch.cuda.max_memory_reserved(),
                source_plan_index=index, prompt_uid=item['prompt_uid'],
                temporal_visual=objective['temporal_visual'],
                reference_support=[s['supervision'].get('reference_support')
                    for m in objective['microbatch_reports'] for s in m['steps']],
                start_rng=start_rng, end_rng=rng_receipt())
            rows.append(row)
            with (args.out / 'updates.jsonl').open('a') as stream:
                stream.write(json.dumps(row, allow_nan=False)+'\n')
            print(json.dumps({k:row[k] for k in ('update','arm','seconds','loss','gradient_norm_before_clip')}),flush=True)
            del batch, objective, effects
        save_json(args.out / 'summary.json', dict(status='bounded_updates_complete', arm=args.arm,
            optimizer_updates=args.updates, ema_updates=ema.optimization_step,
            common_initial_parameters_sha256=common_initial,
            optimizer_step_counts=sorted({int(x['step']) for x in optimizer.state.values() if 'step' in x}),
            closed_loop_evaluated=False, physical_accuracy=None, formal_training_started=False))
    finally:
        dataset.replay_buffer.close()
        accelerator.end_training()


if __name__ == '__main__':
    main()
