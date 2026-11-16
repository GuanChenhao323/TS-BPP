"""One real U=4 batch through the full TS model; no fit or optimizer step.

Reuses the previously reviewed TRAIN selection and clock receipts. Unknown W
and quality remain unknown. Reports actual gradient coverage, including absent
head gradients, rather than treating this as all-objective E7.3 acceptance.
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
import traceback

from tools.checks.check_native_policy import idle_gpu


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            value.update(block)
    return value.hexdigest()


def checked_json(path, expected):
    if sha(path) != expected:
        raise ValueError('Pinned input changed: ' + str(path))
    return json.loads(Path(path).read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report = dict(status='starting', started_utc=datetime.now(timezone.utc).isoformat(),
        command=sys.argv, pid=os.getpid(), optimizer_steps=0, epochs_run=0,
        weak_labels_generated=False, formal_ready=False,
        purpose='full-size real-batch forward/backward engineering check with unknown W')
    dataset = None
    def save():
        (args.out / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    try:
        report['gpu_before'] = idle_gpu(args.gpu)
        os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu), HF_HUB_OFFLINE='1',
            TRANSFORMERS_OFFLINE='1', WANDB_MODE='disabled', PYTHONDONTWRITEBYTECODE='1')
        import h5py
        import hydra
        import numpy as np
        import torch
        import dill
        from omegaconf import OmegaConf
        from tsbpp.belief import BeliefConfig
        from tsbpp.canonical_joint_batch import CanonicalJointBatchAdapter, QueryStart, ReviewedEpisodeClock
        from tsbpp.canonical_libero_dataset import CanonicalLiberoDataset
        from tsbpp.formal_training_protocol import load_official_protocol
        from tsbpp.structured_factory import build_structured_encoder
        from tsbpp.structured_training import JointStructuredDiffusionPolicy

        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        torch.manual_seed(0)
        np.random.seed(0)
        base = Path('/data/guanchenhao/ts_bpp')
        prior_dir = base / 'audit/canonical_joint_batch_cpu_20261001_v1'
        prior_path = prior_dir / 'report.json'
        prior = checked_json(prior_path, 'cc7629afaa2692f6e0b85985022c8b716d238eb290677fb9e557d5c08345a75b')
        inputs = prior['source_inputs']
        plan = checked_json(inputs['plan_path'], inputs['plan_sha256'])
        checked_json(inputs['time_path'], inputs['time_sha256'])
        task = plan['tasks'][0]
        uids = [row['episode_uid'] for row in task['episodes']]
        if len(plan['tasks']) != 1 or [r['demo_key'] for r in task['episodes']] != ['demo_33', 'demo_14', 'demo_35']:
            raise ValueError('Fixed TRAIN selection changed')
        official = load_official_protocol('/home/guanchenhao/BPP', 'chain')
        cfg = official.cfg
        report['official_protocol'] = {k: official.provenance[k] for k in ('bpp_commit', 'config_tree_sha256')}
        report['inputs'] = inputs
        code = Path(__file__).resolve().parents[2] / 'implementation/tsbpp'
        report['source_sha256'] = {str(p): sha(p) for p in sorted(code.rglob('*.py'))}
        report['source_sha256'][str(Path(__file__).resolve())] = sha(__file__)
        dataset = CanonicalLiberoDataset(manifest_paths=[task['manifest_path']], task_uids=[task['task_uid']],
            role='train', train_episode_uids=uids, expected_train_demos=3, expected_val_demos=5,
            shape_meta=cfg.shape_meta, sample_type='task', action_padding=True,
            dataset_name='fixed_joint_real_batch_engineering', use_cache=False,
            cache_dir=str(args.out / 'forbidden_cache'), time_protocol='r1_post_action',
            causal_sidecar_manifest=inputs['time_path'], causal_sidecar_sha256=inputs['time_sha256'])
        receipt_by_uid = {}
        for row in prior['clock_receipts']:
            item = checked_json(row['path'], row['sha256'])
            receipt_by_uid[item['episode_uid']] = (row, item)
        clocks = {}
        for ref in dataset.replay_buffer.episodes:
            row, item = receipt_by_uid[ref.episode_uid]
            index = dataset.replay_buffer.get_causal_indices(ref.episode_uid)
            with h5py.File(ref.path, 'r') as handle:
                clock = handle[f'data/{ref.demo_key}/states'][:, 0]
            if hashlib.sha256(np.ascontiguousarray(clock).tobytes()).hexdigest() != item['clock_column_sha256']:
                raise ValueError('Reviewed actual clock changed')
            clocks[ref.episode_uid] = ReviewedEpisodeClock(ref.episode_uid, inputs['time_sha256'],
                index.source['source_hash'], row['sha256'], np.r_[clock[1:], clock[-1] + .05],
                clock, clock + .05, np.ones(ref.length, dtype=bool),
                index.action_has_stored_pre_obs.copy(), np.zeros(ref.length, dtype=bool))
        batch = CanonicalJointBatchAdapter(dataset, clock_provider=clocks.__getitem__,
            model_version='full-model-engineering-random-seed0', quality_provider=None,
            supervision_provider=None).build_batch(uids[0], [QueryStart(uid, 10) for uid in uids[1:]])
        assert not batch['adapter_diagnostics']['quality_known'].any()
        assert all(value is None for value in batch['supervision'])
        report['batch'] = dict(prompt_uid=uids[0], query_uids=uids[1:], unroll=4, batch_size=2,
            history_frames=8, action_horizon=16, prompt_actions=int(batch['prompt']['action_valid'].sum()),
            prompt_observations=len(batch['prompt']['chunk_valid']), quality_known=False,
            supervision='unknown', full_prompt_preserved=True, longest_prompt_tested=False)
        save()

        native_pair = hydra.utils.instantiate(cfg.model.obs_encoder)
        structure_config = dict(gradient_checkpointing=True, state_window_mode='nearest_observed',
                                state_max_distance_seconds=1.0)
        encoder = build_structured_encoder(native_pair, structure_config=structure_config)
        # Uncalibrated engineering values only: zero quality prevents activation
        # for this fixed unknown-quality batch, regardless of model predictions.
        runtime = BeliefConfig(min_quality=1.0, min_locator_probability=1.0,
            max_locator_entropy=0.0, min_completion_support=1.0, min_candidate_mass=1e-6,
            max_uncertain_steps=10, max_attempt_steps=100, max_elapsed_observations=1000, retry_budget=0)
        params = OmegaConf.to_container(cfg.model, resolve=True)
        for key in ('_target_', 'shape_meta', 'noise_scheduler', 'obs_encoder'):
            params.pop(key)
        policy = JointStructuredDiffusionPolicy(shape_meta=cfg.shape_meta,
            noise_scheduler=hydra.utils.instantiate(cfg.model.noise_scheduler), obs_encoder=encoder,
            runtime_config=runtime, **params)
        del native_pair
        # Only the saved TRAIN normalizer is reused, never trained actor weights.
        checkpoint = base / 'runs/bpp_r1_chain311_7epochs_seed0_20261001/checkpoints/epoch=0005-val_loss=0.013544.ckpt'
        expected = '70eb084dcb7f9fb400260a9c6750d40b6f91baff3a589a05184461518800ec9e'
        if sha(checkpoint) != expected:
            raise ValueError('Normalizer source checkpoint changed')
        payload = torch.load(checkpoint, map_location='cpu', pickle_module=dill)
        normalizer = {k[len('normalizer.'):]: v for k, v in payload['state_dicts']['model'].items()
                      if k.startswith('normalizer.')}
        loaded = policy.normalizer.load_state_dict(normalizer, strict=True)
        if loaded.missing_keys or loaded.unexpected_keys:
            raise ValueError('Normalizer strict loading failed')
        del payload, normalizer
        gc.collect()
        report.update(normalizer_checkpoint=str(checkpoint), normalizer_checkpoint_sha256=expected,
            trained_actor_weights_loaded=False, new_heads='random initialization, seed0',
            structure_config=structure_config, runtime_config=vars(runtime), runtime_calibrated=False,
            parameter_count=sum(p.numel() for p in policy.parameters()),
            condition_dim=int(policy.obs_feature_dim), torch=torch.__version__, python=sys.version)
        def to_device(value):
            if isinstance(value, torch.Tensor):
                return value.to('cuda')
            if isinstance(value, dict):
                return {k: to_device(v) for k, v in value.items()}
            if isinstance(value, list):
                return [to_device(v) for v in value]
            if isinstance(value, tuple):
                return tuple(to_device(v) for v in value)
            return value
        policy = policy.cuda().train()
        batch = to_device(batch)
        torch.cuda.reset_peak_memory_stats()
        report.update(status='forward_backward', device=torch.cuda.get_device_name())
        save()
        start_fb = time.monotonic()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss = policy(batch)
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite full-model loss')
        report['training_report'] = policy.get_training_report()
        report['loss'] = float(loss.detach())
        save()
        loss.backward()
        torch.cuda.synchronize()
        groups = {}
        for name, parameter in policy.named_parameters():
            key = name.split('.')[0] if not name.startswith('obs_encoder.') else '.'.join(name.split('.')[:2])
            group = groups.setdefault(key, dict(parameter_elements=0, trainable_tensors=0, with_grad=0, nonzero_grad=0, finite=True))
            group['parameter_elements'] += parameter.numel()
            group['trainable_tensors'] += int(parameter.requires_grad)
            if parameter.grad is not None:
                group['with_grad'] += 1
                group['finite'] &= bool(torch.isfinite(parameter.grad).all())
                group['nonzero_grad'] += int(bool(parameter.grad.any()))
        report['gradient_groups'] = groups
        if not all(g['finite'] for g in groups.values()):
            raise RuntimeError('Nonfinite parameter gradients')
        for key in ('model', 'obs_encoder.current_encoder', 'obs_encoder.structure_encoder'):
            if groups[key]['nonzero_grad'] == 0:
                raise RuntimeError('Expected action/selection gradient missing: ' + key)
        report.update(status='passed_unknown_supervision_engineering_batch',
            forward_backward_seconds=time.monotonic() - start_fb,
            peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
            remaining_e7_3='Reviewed auxiliary/invariance gradients, full task workspace/online runner, fit, maximum prompt/batch and checkpoint/EMA remain unverified')
    except BaseException as exc:
        report.update(status='failed', error=type(exc).__name__ + ': ' + str(exc), traceback=traceback.format_exc())
        raise
    finally:
        if dataset is not None:
            dataset.replay_buffer.close()
        if 'torch' in sys.modules and sys.modules['torch'].cuda.is_initialized():
            report['peak_cuda_allocated_bytes'] = sys.modules['torch'].cuda.max_memory_allocated()
            report['peak_cuda_reserved_bytes'] = sys.modules['torch'].cuda.max_memory_reserved()
        report.update(finished_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic() - started)
        save()
        print(json.dumps({k: report.get(k) for k in ('status', 'error', 'elapsed_seconds', 'loss')}), flush=True)


if __name__ == '__main__':
    main()
