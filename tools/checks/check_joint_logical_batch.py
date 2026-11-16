"""Native-size TS logical batch with real reviewed histories and optimizer/EMA.

This bounded engineering check selects the longest TRAIN episode in a complete,
explicitly pinned clock registry and pairs it with other TRAIN demos of its task.
It does not train a benchmark, produce semantic labels, calibrate deployment,
or establish memory across other LIBERO suites. No checkpoint
is saved. Complete prompts and actual action targets remain intact.
"""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_root), str(_root / "implementation")]

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
import time

from tools.checks.check_native_policy import idle_gpu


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


def maximum_train_source(contract, registry):
    """Select the true complete-contract TRAIN maximum; never inspect VAL RGB."""
    if registry['time_contract_sha256'] != contract.sha256:
        raise ValueError('Clock registry and causal contract differ')
    if set(registry['entries']) != set(contract.episodes):
        raise ValueError('Require complete clock coverage for the pinned contract')
    for uid, record in contract.episodes.items():
        row = registry['entries'][uid]
        if (row['role'] != record.source['split']
                or row['raw_length'] != record.source['raw_length']):
            raise ValueError('Registry role/length differs from the source contract')
    candidates = [(record.source['raw_length'], uid, record.source)
                  for uid, record in contract.episodes.items()
                  if record.source['split'] == 'train']
    if not candidates:
        raise ValueError('Require at least one TRAIN episode')
    return max(candidates, key=lambda item: (item[0], item[1]))[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--libero-config', type=Path, required=True)
    parser.add_argument('--time-contract', type=Path, required=True)
    parser.add_argument('--time-sha256', required=True)
    parser.add_argument('--clock-registry', type=Path, required=True)
    parser.add_argument('--clock-sha256', required=True)
    parser.add_argument('--batch-size', type=int, default=100)
    parser.add_argument('--microbatch-size', type=int, default=4)
    parser.add_argument('--steps', type=int, default=2)
    args = parser.parse_args()
    if min(args.batch_size, args.microbatch_size, args.steps) < 1 or args.out.exists():
        raise ValueError('Require positive sizes and a fresh output directory')
    if not (args.libero_config / 'config.yaml').is_file():
        raise ValueError('Require the existing native LIBERO configuration')
    gpu = idle_gpu(args.gpu)
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu), HF_HUB_OFFLINE='1',
        TRANSFORMERS_OFFLINE='1', WANDB_MODE='disabled', PYTHONDONTWRITEBYTECODE='1',
        LIBERO_CONFIG_PATH=str(args.libero_config))
    import dill
    import hydra
    import numpy as np
    from omegaconf import OmegaConf
    import torch
    from accelerate import Accelerator
    from diffusers.training_utils import EMAModel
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
    accelerator = Accelerator(mixed_precision='bf16')
    if accelerator.num_processes != 1:
        raise ValueError('This preflight requires exactly one process')
    args.out.mkdir(parents=True, exist_ok=False)
    report = dict(status='loading_reviewed_sources', pid=os.getpid(), gpu=gpu,
        started_utc=datetime.now(timezone.utc).isoformat(), command=sys.argv,
        optimizer_steps=0, ema_steps=0, target_optimizer_steps=args.steps, batch_size=args.batch_size,
        microbatch_size=args.microbatch_size, formal_ready=False, benchmark_training=False,
        supervision='unknown W; no effects, locator or invariance labels',
        checkpoint_saved=False, ema_used=True, native_precision='bf16',
        libero_config_sha256=sha(args.libero_config / 'config.yaml'))
    def save():
        (args.out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='ascii')
    save()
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
    try:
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
        if len(eligible) < args.batch_size:
            raise ValueError('Insufficient distinct-episode native query starts for requested logical batch')
        selected = eligible[torch.randperm(len(eligible))[:args.batch_size].numpy()]
        queries = [QueryStart(refs[int(row[1])].episode_uid, int(row[0])) for row in selected]
        adapter = CanonicalJointBatchAdapter(dataset, clock_provider=clocks,
            model_version='B100-real-history-preflight-seed0', query_stride=12)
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
        optimizer = policy.get_optimizer(lr=5e-5, weight_decay=1e-6, betas=(.95, .999))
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
        report['gpu_before_prepare'] = idle_gpu(args.gpu, allow_self=True)
        policy, optimizer = accelerator.prepare(policy, optimizer)
        policy.train()
        raw = accelerator.unwrap_model(policy)
        ema = hydra.utils.instantiate(cfg.ema, parameters=raw.parameters())
        if not isinstance(ema, EMAModel):
            raise TypeError('Require the native complete-model EMA')
        report.update(parameter_count=sum(parameter.numel() for parameter in raw.parameters()),
            trained_actor_weights_loaded=False, normalizer_checkpoint_sha256=expected,
            runtime_calibrated=False, torch=torch.__version__, status='training_steps')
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
            row = dict(step=step + 1, seconds=time.monotonic() - started,
                loss=result['loss'], losses=result['losses'], denominators=result['denominators'],
                gradients=gradients, allocated_bytes=torch.cuda.max_memory_allocated(),
                reserved_bytes=torch.cuda.max_memory_reserved(), microbatches=result['microbatches'],
                nvml_current=idle_gpu(args.gpu, allow_self=True),
                valid_action_targets=sum(item['valid_action_steps'] for item in result['microbatch_reports']))
            with (args.out / 'steps.jsonl').open('a', encoding='ascii', newline='\n') as stream:
                stream.write(json.dumps(row, allow_nan=False) + '\n')
            report.update(last_step=row)
            save()
            print(json.dumps(row, allow_nan=False), flush=True)
        report.update(status='passed_native_size_engineering', finished_utc=datetime.now(timezone.utc).isoformat(),
            memory_scope='PyTorch allocator peaks and separately sampled current NVML memory; no NVML peak claim',
            remaining='full-suite longest prompt, native multi-rank, all scientific labels and closed-loop evaluation')
        save()
    except Exception as error:
        report.update(status='failed', error=type(error).__name__ + ': ' + str(error),
                      finished_utc=datetime.now(timezone.utc).isoformat())
        save()
        raise
    finally:
        dataset.replay_buffer.close()


if __name__ == '__main__':
    main()
