"""One faithful full-model two-rank NCCL joint training engineering update.

Uses the actual native DDP options, logical replay/backward route, complete
real TRAIN prompt and B100/U4/H16 targets per rank. Unknown scientific labels
stay unknown. Every trainable gradient, updated parameter and EMA tensor is
checked for rank agreement; unused gradients are reported, never hidden.
No checkpoint, formal training, synthetic scientific labels or rollout.
"""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_root), str(_root / "implementation")]

import argparse
from datetime import datetime, timezone, timedelta
import gc
import hashlib
import json
import os
import subprocess
import time

from tools.checks.check_native_policy import idle_gpu
from tools.checks.check_joint_logical_batch import maximum_train_source


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def checked_json(path, expected):
    if sha(path) != expected:
        raise ValueError('Pinned input changed: ' + str(path))
    return json.loads(Path(path).read_text())


def validate_gpus(value):
    values = tuple(int(item) for item in value.split(','))
    if len(values) != 2 or len(set(values)) != 2 or any(v not in range(4) for v in values):
        raise ValueError('Require exactly two distinct authorized GPUs0-3')
    return values


def tensor_receipts(named_tensors):
    """Hash complete values, dtype/shape and explicit None gradients."""
    import torch
    rows = []
    for name, value in named_tensors:
        if value is None:
            rows.append(dict(name=name, present=False))
        else:
            finite = bool(torch.isfinite(value).all())
            if not finite:
                raise ValueError('Nonfinite synchronization tensor: ' + name)
            payload = value.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes()
            rows.append(dict(name=name, present=True, dtype=str(value.dtype), shape=list(value.shape),
                sha256=hashlib.sha256(payload).hexdigest(), nonzero=bool(value.any())))
    return rows


def assert_rank_receipts(receipts, *, stage):
    if len(receipts) != 2 or receipts[0] != receipts[1]:
        differences = []
        if len(receipts) == 2:
            names = {row['name'] for rows in receipts for row in rows}
            maps = [{row['name']: row for row in rows} for rows in receipts]
            differences = [name for name in sorted(names) if maps[0].get(name) != maps[1].get(name)]
        raise ValueError('DDP rank synchronization failed at ' + stage + ': ' + ', '.join(differences[:20]))
    return dict(stage=stage, exact_all_trainable_tensors=True, tensors=len(receipts[0]),
        present=sum(row['present'] for row in receipts[0]),
        nonzero=sum(row.get('nonzero', False) for row in receipts[0]),
        complete_tensor_receipts_sha256=hashlib.sha256(json.dumps(receipts[0],sort_keys=True).encode('ascii')).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpus', type=validate_gpus, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--libero-config', type=Path, required=True)
    parser.add_argument('--time-contract', type=Path, required=True)
    parser.add_argument('--time-sha256', required=True)
    parser.add_argument('--clock-registry', type=Path, required=True)
    parser.add_argument('--clock-sha256', required=True)
    parser.add_argument('--batch-size', type=int, default=100)
    parser.add_argument('--microbatch-size', type=int, default=1)
    parser.add_argument('--steps', type=int, default=1)
    args = parser.parse_args()
    local_rank = int(os.environ['LOCAL_RANK'])
    if local_rank not in (0,1) or os.environ.get('CUDA_VISIBLE_DEVICES') != ','.join(map(str,args.gpus)):
        raise ValueError('Launch must bind exactly the reviewed two visible GPUs')
    root_out = args.out
    args.out = root_out / ('rank' + str(local_rank))
    if (args.batch_size, args.microbatch_size, args.steps) != (100, 1, 1) or args.out.exists():
        raise ValueError('Require fixed B100/micro1/one update and fresh rank output')
    if not (args.libero_config / 'config.yaml').is_file():
        raise ValueError('Require the existing native LIBERO configuration')
    storage_root = Path('/data/guanchenhao/ts_bpp')
    storage_bytes = int(subprocess.check_output(['du','-sb',str(storage_root)],text=True).split()[0])
    if storage_bytes + 2_000_000_000 > 400_000_000_000:
        raise ValueError('Conservative storage reservation exceeds authorized400GB')
    physical_gpu = args.gpus[local_rank]
    gpu = idle_gpu(physical_gpu)
    os.environ.update(HF_HUB_OFFLINE='1',
        TRANSFORMERS_OFFLINE='1', WANDB_MODE='disabled', PYTHONDONTWRITEBYTECODE='1',
        LIBERO_CONFIG_PATH=str(args.libero_config))
    import dill
    import hydra
    import numpy as np
    from omegaconf import OmegaConf
    import torch
    from accelerate import Accelerator, InitProcessGroupKwargs
    from accelerate.utils import DistributedDataParallelKwargs
    import torch.distributed as dist
    from diffusers.training_utils import EMAModel
    from behavior_prompting.train_network.utils.training_utils import validate_optimizer_parameters
    from tsbpp.belief import BeliefConfig
    from tsbpp.canonical_joint_batch import CanonicalJointBatchAdapter, QueryStart
    from tsbpp.canonical_clock_registry import ReviewedCanonicalClockProvider
    from tsbpp.canonical_libero_dataset import CanonicalLiberoDataset
    from tsbpp.causal_replay import CausalReplayContract
    from tsbpp.formal_training_protocol import load_official_protocol
    from tsbpp.logical_batch_gradients import backward_joint_logical_batch
    from tsbpp.structured_factory import build_structured_encoder
    from tsbpp.structured_training import JointStructuredDiffusionPolicy

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    np.random.seed(0)
    accelerator = Accelerator(mixed_precision='bf16', gradient_accumulation_steps=1,
        kwargs_handlers=[InitProcessGroupKwargs(timeout=timedelta(seconds=180)),
            DistributedDataParallelKwargs(find_unused_parameters=True, static_graph=False)])
    if accelerator.num_processes != 2 or accelerator.device.type != 'cuda':
        raise ValueError('Require exactly two native CUDA ranks')
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(status='loading_reviewed_sources', pid=os.getpid(), gpu=gpu,
        started_utc=datetime.now(timezone.utc).isoformat(), command=sys.argv,
        optimizer_steps=0, ema_steps=0, target_optimizer_steps=args.steps, batch_size=args.batch_size,
        microbatch_size=args.microbatch_size, formal_ready=False, benchmark_training=False,
        supervision='unknown W; no effects, locator or invariance labels',
        checkpoint_saved=False, ema_used=True, native_precision='bf16',
        libero_config_sha256=sha(args.libero_config / 'config.yaml'),
        rank=accelerator.process_index, world_size=accelerator.num_processes,
        accelerator_device=str(accelerator.device), backend=dist.get_backend(),
        ddp_options=dict(find_unused_parameters=True,static_graph=False),
        storage_before_bytes=storage_bytes, storage_reservation_bytes=2_000_000_000, storage_limit_bytes=400_000_000_000)
    def save():
        (args.out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='ascii')
    save()
    dataset = None
    try:
        base = Path('/data/guanchenhao/ts_bpp')
        registry = checked_json(args.clock_registry, args.clock_sha256)
        contract = CausalReplayContract(args.time_contract, expected_sha256=args.time_sha256)
        source = maximum_train_source(contract, registry)
        task_uid = source['task_uid']
        inputs = dict(time_path=str(args.time_contract), time_sha256=args.time_sha256,
            clock_path=str(args.clock_registry), clock_sha256=args.clock_sha256,
            complete_contract_episode_count=len(contract.episodes),
            source_manifest_path=source['manifest_path'], source_manifest_sha256=source['source_hash'])
        official = load_official_protocol('/home/guanchenhao/BPP', 'chain')
        cfg = official.cfg
        if args.batch_size != cfg.dataloader.batch_size:
            raise ValueError('Require the official native logical batch size')
        report['native_batch_size'] = int(cfg.dataloader.batch_size)
        report['official_protocol'] = official.provenance
        report['source_inputs'] = inputs
        package = Path(__file__).resolve().parents[2] / 'implementation/tsbpp'
        report['source_sha256'] = {str(path): sha(path) for path in sorted(package.rglob('*.py'))}
        report['source_sha256'][str(Path(__file__).resolve())] = sha(__file__)
        dataset = CanonicalLiberoDataset(manifest_paths=[source['manifest_path']], task_uids=[task_uid],
            role='train', train_episode_uids=None, expected_train_demos=20, expected_val_demos=5,
            shape_meta=cfg.shape_meta, sample_type='task', action_padding=True,
            dataset_name='native_B100_joint_engineering', use_cache=False,
            cache_dir=str(args.out / 'forbidden_cache'), time_protocol='r1_post_action',
            causal_sidecar_manifest=inputs['time_path'], causal_sidecar_sha256=inputs['time_sha256'])
        clocks = ReviewedCanonicalClockProvider(dataset, registry_path=args.clock_registry,
                                                registry_sha256=args.clock_sha256)
        refs = dataset.replay_buffer.episodes
        prompt_position = next(index for index, ref in enumerate(refs)
                               if ref.episode_uid == source['source_uid'])
        prompt_uid = refs[prompt_position].episode_uid
        rows = np.asarray(dataset.sampler.indices)
        logical_lengths = np.asarray([ref.length - 1 for ref in refs])
        eligible = rows[(rows[:, 1] != prompt_position) & (rows[:, 0] >= 7)
                        & (rows[:, 0] + 3 * 12 + 16 <= logical_lengths[rows[:, 1]])]
        if len(eligible) < args.batch_size * accelerator.num_processes:
            raise ValueError('Insufficient distinct-episode native query starts for requested logical batch')
        selected_all = eligible[torch.randperm(len(eligible))[:args.batch_size * 2].numpy()]
        selected = selected_all[local_rank * args.batch_size:(local_rank + 1) * args.batch_size]
        queries = [QueryStart(refs[int(row[1])].episode_uid, int(row[0])) for row in selected]
        adapter = CanonicalJointBatchAdapter(dataset, clock_provider=clocks,
            model_version='B100-two-rank-real-history-engineering-seed0', query_stride=12)
        batch = adapter.build_batch(prompt_uid, queries)
        valid_targets = sum(int(step['action_valid'].sum()) for step in batch['steps'])
        if valid_targets != args.batch_size * 4 * 16:
            raise ValueError('Maximum-memory batch must contain complete real action horizons')
        report['batch'] = dict(prompt_uid=prompt_uid, prompt_source_length=refs[prompt_position].length,
            query_starts=[vars(query) for query in queries], unroll=4, history_size=8,
            horizon=16, query_stride=12, native_query_indices=selected.tolist(),
            valid_action_targets=valid_targets,
            prompt_actions=int(batch['prompt']['action_valid'].sum()),
            longest_prompt_scope='maximum TRAIN length of the complete pinned causal contract',
            complete_contract_episode_count=len(contract.episodes),
            selected_task_train_episode_count=len(refs),
            query_selection='native starts with complete eight-row histories and four real H16 targets')
        native = hydra.utils.instantiate(cfg.model.obs_encoder)
        encoder = build_structured_encoder(native, structure_config=dict(gradient_checkpointing=True,
            state_window_mode='nearest_observed', state_max_distance_seconds=1.0))
        params = OmegaConf.to_container(cfg.model, resolve=True)
        for key in ('_target_', 'shape_meta', 'noise_scheduler', 'obs_encoder'):
            params.pop(key)
        runtime = BeliefConfig(min_quality=1., min_locator_probability=1., max_locator_entropy=0.,
            min_completion_support=1., min_candidate_mass=1e-6, max_uncertain_steps=10,
            max_attempt_steps=100, max_elapsed_observations=1000, retry_budget=0)
        policy = JointStructuredDiffusionPolicy(cfg.shape_meta,
            hydra.utils.instantiate(cfg.model.noise_scheduler), encoder, runtime_config=runtime, **params)
        optimizer = policy.get_optimizer(lr=5e-5 * accelerator.num_processes, weight_decay=1e-6, betas=(.95, .999))
        validate_optimizer_parameters(optimizer, policy)
        optimized = [id(p) for group in optimizer.param_groups for p in group['params'] if p.requires_grad]
        trainable = [id(p) for p in policy.parameters() if p.requires_grad]
        if len(optimized) != len(set(optimized)) or set(optimized) != set(trainable):
            raise ValueError('Native optimizer must cover each trainable parameter exactly once')
        report.update(optimizer_class=type(optimizer).__name__, optimizer_complete_trainable_coverage=True)
        checkpoint = base / 'runs/bpp_r1_chain311_7epochs_seed0_20261001/checkpoints/epoch=0005-val_loss=0.013544.ckpt'
        expected = '70eb084dcb7f9fb400260a9c6750d40b6f91baff3a589a05184461518800ec9e'
        if sha(checkpoint) != expected:
            raise ValueError('TRAIN normalizer checkpoint changed')
        payload = torch.load(checkpoint, map_location='cpu', pickle_module=dill)
        state = {key[len('normalizer.'):]: value for key, value in payload['state_dicts']['model'].items()
                 if key.startswith('normalizer.')}
        policy.normalizer.load_state_dict(state, strict=True)
        del native, payload, state
        gc.collect()
        report['gpu_before_prepare'] = idle_gpu(physical_gpu, allow_self=True)
        policy, optimizer = accelerator.prepare(policy, optimizer)
        policy.train()
        if not isinstance(policy, torch.nn.parallel.DistributedDataParallel) or policy.static_graph or not policy.find_unused_parameters:
            raise ValueError('Accelerator did not prepare the actual native dynamic DDP model')
        raw = accelerator.unwrap_model(policy)
        ema = hydra.utils.instantiate(cfg.ema, parameters=raw.parameters())
        if not isinstance(ema, EMAModel):
            raise TypeError('Require the native complete-model EMA')
        report.update(parameter_count=sum(parameter.numel() for parameter in raw.parameters()),
            trained_actor_weights_loaded=False, normalizer_checkpoint_sha256=expected,
            runtime_calibrated=False, torch=torch.__version__, status='training_steps',
            optimizer_lr=optimizer.param_groups[0]['lr'], all_trainable_parameters=sum(p.numel() for p in raw.parameters() if p.requires_grad))
        def device_batch(value):
            if isinstance(value, torch.Tensor):
                return value.to(accelerator.device)
            if isinstance(value, dict):
                return {key: device_batch(item) for key, item in value.items()}
            if isinstance(value, (tuple, list)):
                return type(value)(device_batch(item) for item in value)
            return value
        batch = device_batch(batch)
        save()
        for step in range(args.steps):
            torch.cuda.reset_peak_memory_stats()
            started = time.monotonic()
            optimizer.zero_grad(set_to_none=True)
            accelerator.wait_for_everyone()
            result = backward_joint_logical_batch(policy, raw, batch, microbatch_size=args.microbatch_size,
                autocast=accelerator.autocast, backward=accelerator.backward, no_sync=accelerator.no_sync)
            gradients = dict(finite=True, lookup_nonzero=0, action_nonzero=0)
            for name, parameter in raw.named_parameters():
                if parameter.grad is not None:
                    gradients['finite'] &= bool(torch.isfinite(parameter.grad).all())
                    if name.startswith('obs_encoder.lookup.'):
                        gradients['lookup_nonzero'] += int(bool(parameter.grad.any()))
                    if name.startswith('model.'):
                        gradients['action_nonzero'] += int(bool(parameter.grad.any()))
            if not gradients['finite'] or not gradients['lookup_nonzero'] or not gradients['action_nonzero']:
                raise ValueError('Missing/nonfinite expected action and prompt-lookup gradients')
            def check_sync(values, stage):
                local = tensor_receipts(values)
                gathered = [None] * 2
                dist.all_gather_object(gathered, local)
                (args.out / (stage + '_tensor_receipts.json')).write_text(json.dumps(local,indent=2) + '\n',encoding='ascii')
                return assert_rank_receipts(gathered,stage=stage)
            gradient_sync = check_sync(((name,p.grad) for name,p in raw.named_parameters() if p.requires_grad), 'gradients')
            accelerator.clip_grad_norm_(raw.parameters(), cfg.training.clip_grad_norm)
            optimizer.step()
            if accelerator.optimizer_step_was_skipped:
                raise ValueError('Optimizer update was skipped')
            torch.cuda.synchronize()
            report['optimizer_steps'] = step + 1
            save()
            ema.step(raw.parameters())
            torch.cuda.synchronize()
            report['ema_steps'] = step + 1
            parameter_sync = check_sync(((name,p) for name,p in raw.named_parameters() if p.requires_grad), 'updated_parameters')
            ema_sync = check_sync(((str(i),p) for i,p in enumerate(ema.shadow_params)), 'complete_model_ema')
            row = dict(step=step + 1, seconds=time.monotonic() - started,
                loss=result['loss'], losses=result['losses'], denominators=result['denominators'],
                gradients=gradients, rank_sync=dict(gradients=gradient_sync, parameters=parameter_sync, ema=ema_sync), allocated_bytes=torch.cuda.max_memory_allocated(),
                reserved_bytes=torch.cuda.max_memory_reserved(), microbatches=result['microbatches'],
                nvml_current=idle_gpu(physical_gpu, allow_self=True),
                valid_action_targets=sum(item['valid_action_steps'] for item in result['microbatch_reports']))
            with (args.out / 'steps.jsonl').open('a', encoding='ascii', newline='\n') as stream:
                stream.write(json.dumps(row, allow_nan=False) + '\n')
            report.update(last_step=row, gradient_receipts_include_unused_parameters=True)
            save()
            print(json.dumps(row, allow_nan=False), flush=True)
        report.update(status='passed_native_size_engineering', finished_utc=datetime.now(timezone.utc).isoformat(),
            memory_scope='PyTorch allocator peaks and separately sampled current NVML memory; no NVML peak claim',
            remaining='multi-epoch/formal-DDP fitting, scientific effect/pair supervision and closed-loop evaluation')
        save()
        accelerator.wait_for_everyone()
        summaries = [None] * 2
        dist.all_gather_object(summaries, dict(rank=local_rank, last_step=report['last_step'],
            optimizer_steps=report['optimizer_steps'], ema_steps=report['ema_steps'],
            source_count=len(report['source_sha256']), valid_targets=report['batch']['valid_action_targets']))
        if accelerator.is_main_process:
            combined = dict(status='pending_visual_and_final_rank_coordination', ranks=summaries,
                formal_training=False, labels='unknown W; no synthetic scientific labels',
                native_ddp_options=report['ddp_options'])
            (root_out / 'combined_report.json').write_text(json.dumps(combined,indent=2) + '\n',encoding='ascii')
            render_ddp(combined, root_out / 'ddp_acceptance.png')
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            combined['status'] = 'passed_two_rank_full_model_engineering'
            (root_out / 'combined_report.json').write_text(json.dumps(combined,indent=2) + '\n',encoding='ascii')
    except Exception as error:
        report.update(status='failed', error=type(error).__name__ + ': ' + str(error),
                      finished_utc=datetime.now(timezone.utc).isoformat())
        save()
        if accelerator.is_main_process:
            (root_out / 'combined_report.json').write_text(json.dumps(dict(status='failed',
                error=report['error'], reporting_rank=local_rank, formal_training=False),indent=2) + '\n',encoding='ascii')
        raise
    finally:
        if dataset is not None:
            dataset.replay_buffer.close()


def render_ddp(report,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1,3,figsize=(11,3.6))
    rows = [item['last_step'] for item in report['ranks']]
    axes[0].bar(['rank0','rank1'],[row['allocated_bytes']/2**30 for row in rows])
    axes[0].set_ylabel('PyTorch allocated peak GiB')
    axes[1].bar(['rank0','rank1'],[row['seconds'] for row in rows])
    axes[1].set_ylabel('One update + exact synchronization audit seconds')
    stages = ['gradients','parameters','ema']
    axes[2].bar(stages,[rows[0]['rank_sync'][stage]['tensors'] for stage in stages])
    axes[2].set_ylabel('Complete tensors checked exactly equal across ranks')
    figure.suptitle('Two-rank full TS model NCCL engineering | real TRAIN B100/rank | unknown scientific labels')
    figure.tight_layout(); figure.savefig(path,dpi=130); plt.close(figure)


if __name__ == '__main__':
    main()
