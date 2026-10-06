"""Bounded full-batch TS-BPP engineering profile; no rollout or success claim."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import time

from check_native_policy import idle_gpu
from profile_bpp_native_step import ModuleEvents, UtilizationSampler, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--source-root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--temporal-visual', action='store_true')
    parser.add_argument('--visual-chunk-size', type=int, default=16)
    parser.add_argument('--microbatch-size', type=int)
    parser.add_argument('--steps', type=int, default=2)
    parser.add_argument('--reference-receipts', action='store_true',
                        help='Save actual encoded reference masks and row sources for each full query batch')
    args = parser.parse_args()
    if args.gpu < 0 or args.out.exists() or args.steps < 2:
        raise ValueError('Require an idle GPU, a fresh output directory and at least two real updates')
    permit = idle_gpu(args.gpu)
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu), WANDB_MODE='disabled',
                     HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    import hydra
    import numpy as np
    import torch
    from accelerate import Accelerator
    from accelerate.utils import send_to_device
    from omegaconf import OmegaConf
    from torch.utils.data import DataLoader
    from tsbpp import logical_batch_gradients
    from tsbpp.canonical_joint_batch import CanonicalJointBatchAdapter
    from tsbpp.joint_task_batching import JointBatchedByTaskDataset, take_single_joint_batch
    from behavior_prompting.train_network.model.common.lr_scheduler import get_scheduler
    from behavior_prompting.train_network.utils.training_utils import validate_optimizer_parameters

    torch.set_num_threads(4)
    source = Path(logical_batch_gradients.__file__).resolve()
    if not source.is_relative_to(args.source_root.resolve()):
        raise ValueError('Profile imports must match the explicit source root')
    cfg_path = args.run / 'resolved_config.yaml'
    cfg = OmegaConf.load(cfg_path)
    optimizer_world_size = int(json.loads((args.run / 'preparation.json').read_text())['world_size'])
    microbatch_size = int(cfg.joint_training.microbatch_size) if args.microbatch_size is None else args.microbatch_size
    if microbatch_size < 1 or args.visual_chunk_size < 1:
        raise ValueError('Require positive execution-only query and visual chunk sizes')
    if args.reference_receipts and microbatch_size != 100:
        raise ValueError('Source-indexed reference receipts require the complete 100-row microbatch')
    if (cfg.dataloader.batch_size != 100 or cfg.training.mixed_precision != 'bf16'
            or cfg.training.gradient_accumulate_every != 1 or cfg.joint_data.unroll_steps not in (1,4)
            or cfg.joint_data.history_size != 8):
        raise ValueError('Require native batch100 bf16 and the declared U1/U4 lowdim8 configuration')
    args.out.mkdir(parents=True)
    report_path = args.out / 'report.json'
    report = dict(status='initializing', pid=os.getpid(), gpu_permit=permit,
                  started_utc=datetime.now(timezone.utc).isoformat(), steps=[], optimizer_updates=0,
                  configuration_sha256=hashlib.sha256(cfg_path.read_bytes()).hexdigest(),
                  logical_source=str(source), logical_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  physical_world_size=1, optimizer_world_size=optimizer_world_size, distributed_communication_measured=False,
                  temporal_unroll=int(cfg.joint_data.unroll_steps), history_size=8, query_rows=100,
                  microbatch_size=microbatch_size)
    write_json(report_path, report)
    sampler, recorder = None, None
    try:
        torch.manual_seed(int(cfg.training.seed))
        np.random.seed(int(cfg.training.seed))
        random.seed(int(cfg.training.seed))
        policy = hydra.utils.instantiate(cfg.model)
        optimizer_cfg = OmegaConf.to_container(cfg.optimizer, resolve=True)
        for key in ('lr', 'obs_encoder_lr'):
            if key in optimizer_cfg:
                optimizer_cfg[key] *= optimizer_world_size
        optimizer = policy.get_optimizer(**optimizer_cfg)
        validate_optimizer_parameters(optimizer, policy)
        dataset = hydra.utils.instantiate(cfg.task.dataset)
        policy.register_training_split_info(dataset.get_training_split_info())
        settings = cfg.joint_data
        clock = hydra.utils.instantiate(settings.clock_provider, dataset=dataset)
        quality = hydra.utils.instantiate(settings.quality_provider) if settings.quality_provider else None
        labels = hydra.utils.instantiate(settings.supervision_provider) if settings.supervision_provider else None
        pairs = hydra.utils.instantiate(settings.pair_provider) if settings.get('pair_provider') else None
        adapter = CanonicalJointBatchAdapter(dataset, clock_provider=clock, quality_provider=quality,
            supervision_provider=labels, pair_provider=pairs, model_version=settings.model_version,
            unroll_steps=settings.unroll_steps, history_size=settings.history_size,
            max_history_seconds=settings.max_history_seconds, query_stride=settings.query_stride,
            supervision_mode=settings.supervision_mode, visual_history=settings.get('visual_history', 'dense'))
        loader_cfg = OmegaConf.to_container(cfg.dataloader, resolve=True)
        grouped = JointBatchedByTaskDataset(adapter, loader_cfg,
            balanced=bool(cfg.training.group_dataloader_by_task.balanced))
        loader = DataLoader(grouped, **dict(loader_cfg, batch_size=1, collate_fn=take_single_joint_batch))
        with (args.run / 'normalizer.pkl').open('rb') as stream:
            policy.set_normalizer(pickle.load(stream))
        total_steps = len(loader) * int(cfg.training.num_epochs)
        report.update(scheduler_total_steps=total_steps,
                      scheduler_note='Retain original unsharded loader horizon; this single-device engineering profile does not emulate process-scaled scheduler stepping.')
        scheduler = get_scheduler(cfg.training.lr_scheduler, optimizer=optimizer,
            num_warmup_steps=int(cfg.training.lr_warmup_proportion * total_steps),
            num_training_steps=total_steps, last_epoch=-1)
        accelerator = Accelerator(mixed_precision='bf16', gradient_accumulation_steps=1,
            dynamo_plugin=hydra.utils.instantiate(cfg.training.compilation_plugin))
        policy, optimizer, scheduler = accelerator.prepare(policy, optimizer, scheduler)
        native = accelerator.unwrap_model(policy)
        ema = hydra.utils.instantiate(cfg.ema, parameters=native.parameters()) if cfg.training.use_ema else None
        if ema is not None:
            ema.to(accelerator.device)
        native.train()
        recorder = ModuleEvents(torch)
        for module, phase in ((native.obs_encoder.tokenizer, 'prompt_local_tokenization'),
                              (native.obs_encoder.structure_encoder, 'prompt_structure'),
                              (native.obs_encoder.progress_encoder.attention, 'progress_attention_partial'),
                              (native.obs_encoder.progress_encoder.mlp, 'progress_mlp_partial'),
                              (native.obs_encoder.progress_encoder.content_decoder, 'progress_content_decoder_partial'),
                              (native.progress_aligner, 'prompt_progress_alignment'),
                              (native.obs_encoder.current_encoder, 'history_and_current_native_vision'),
                              (native.obs_encoder.history_features, 'history_features_inclusive'),
                              (native.obs_encoder.evidence_encoder, 'execution_evidence'),
                              (native.obs_encoder.locator, 'locator'),
                              (native.obs_encoder.verifier, 'verifier'),
                              (native.obs_encoder.lookup, 'stage_lookup'),
                              (native.model, 'diffusion_single_noise_prediction')):
            recorder.attach(module, phase)
        sampler = UtilizationSampler(args.gpu)
        visited = set()
        for module in native.obs_encoder.current_encoder.key_model_map.values():
            if id(module) not in visited:
                recorder.attach(module, 'query_vision_backbone_inclusive_checkpoint_recompute')
                visited.add(id(module))
        sampler.thread.start()
        iterator = iter(loader)
        if args.reference_receipts:
            original_prepare = native.prepare_training_batch

            def prepare_with_receipt(raw_batch, **kwargs):
                prepared = original_prepare(raw_batch, **kwargs)
                records = []
                for step_index, step in enumerate(prepared['steps']):
                    reference = step.comparison_reference
                    for row, uid in enumerate(prepared['query_uids']):
                        identity = None if reference is None else reference.identities[row]
                        records.append(dict(
                            original_row=row, step_index=step_index, query_uid=uid,
                            observation_index=int(step.observation_index[row]),
                            observation_time=float(step.observation_time[row]),
                            query_valid=bool(step.query_valid[row]),
                            reference_identity=(None if identity is None else dict(
                                observation_index=identity.observation_index,
                                observation_time=identity.observation_time)),
                            reference_token_valid=(None if reference is None else
                                reference.valid[row].detach().cpu().tolist())))
                write_json(args.out / ('reference_rows.update' + str(index) + '.json'), dict(
                    optimizer_update_index=index, prompt_uid=prepared['prompt_uid'],
                    paired_prompt_uid=prepared.get('paired_prompt_uid'),
                    third_prompt_uid=prepared.get('third_prompt_uid'), rows=records))
                return prepared

            native.prepare_training_batch = prepare_with_receipt
        for index in range(args.steps):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            begin = time.perf_counter()
            batch = next(iterator)
            data_seconds = time.perf_counter() - begin
            if len(batch['query_uids']) != 100:
                raise ValueError('Require the actual complete 100-query batch')
            started = time.perf_counter()
            batch = send_to_device(batch, accelerator.device, non_blocking=True)
            torch.cuda.synchronize()
            h2d_seconds = time.perf_counter() - started
            backward_times = []
            def backward(loss, **kwargs):
                torch.cuda.synchronize()
                start = time.perf_counter()
                accelerator.backward(loss, **kwargs)
                torch.cuda.synchronize()
                backward_times.append(time.perf_counter() - start)
            started = time.perf_counter()
            objective = logical_batch_gradients.backward_joint_logical_batch(policy, native, batch,
                microbatch_size=microbatch_size, autocast=accelerator.autocast,
                backward=backward, no_sync=accelerator.no_sync,
                visual_protocol=(dict(global_seed=int(cfg.training.seed), optimizer_step=index,
                    deduplicate=True, checkpoint_frames=args.visual_chunk_size) if args.temporal_visual else None))
            torch.cuda.synchronize()
            logical_seconds = time.perf_counter() - started
            modules = recorder.read()
            started = time.perf_counter()
            norm = accelerator.clip_grad_norm_(native.parameters(), cfg.training.clip_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            torch.cuda.synchronize()
            optimizer_seconds = time.perf_counter() - started
            started = time.perf_counter()
            if ema is not None:
                ema.step(native.parameters())
            torch.cuda.synchronize()
            end = time.perf_counter()
            if not np.isfinite(objective['loss']) or not torch.isfinite(norm):
                raise ValueError('Nonfinite real full-batch loss or gradient norm')
            row = dict(index=index, warmup=index == 0, total_seconds=end-begin,
                data_assembly_fused_seconds=data_seconds, h2d_seconds=h2d_seconds,
                logical_forward_backward_seconds=logical_seconds,
                accelerator_backward_seconds=sum(backward_times), accelerator_backward_calls=len(backward_times),
                clip_optimizer_scheduler_zero_seconds=optimizer_seconds, ema_seconds=end-started,
                loss=objective['loss'], losses=objective['losses'], denominators=objective['denominators'],
                module_events=modules, peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                incomplete_module_events=sum(len(value) for value in recorder.pending.values()),
                peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
                task_uid=batch['adapter_diagnostics']['task_uid'], prompt_uid=batch['prompt_uid'],
                temporal_visual=objective['temporal_visual'],
                utilization_samples=[sample for sample in sampler.samples if begin <= sample['wall_clock'] <= end])
            if native.supervision_mode == 'weak_progress':
                row['reference_support'] = [step_report['supervision'].get('reference_support')
                    for micro in objective['microbatch_reports'] for step_report in micro['steps']]
            report['steps'].append(row)
            report.update(status='profiling', optimizer_updates=index+1)
            write_json(report_path, report)
            print(json.dumps({key:row[key] for key in ('index','total_seconds','loss','logical_forward_backward_seconds')}),flush=True)
            del batch, objective, row, modules
        del iterator, loader
        report.update(status='complete', finished_utc=datetime.now(timezone.utc).isoformat(),
            limitation='The first real update is warmup; remaining updates are measured. Inclusive CUDA events overlap and cannot be summed. No distributed communication, rollout or success evidence. Backward callback excludes deferred direct representation VJP. Model-level backbone hooks cover query calls and checkpoint recomputation; prompt uses direct forward_features/head and is excluded from those hooks.',
            optimizer_state_step_counts=sorted({int(state['step']) for state in optimizer.state.values() if 'step' in state}))
        if report['optimizer_state_step_counts'] != [args.steps]:
            raise ValueError('Optimizer state must confirm every declared engineering update')
        write_json(report_path, report)


    except Exception as error:
        report.update(status='failed', error=f'{type(error).__name__}: {error}')
        raise
    finally:
        if sampler is not None:
            sampler.stop.set()
            sampler.thread.join()
        if recorder is not None:
            recorder.close()
        write_json(report_path, report)


if __name__ == '__main__':
    main()
