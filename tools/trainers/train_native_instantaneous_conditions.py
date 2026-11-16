"""Full native-model TRAIN/VAL P-I learnability diagnostic, not the W benchmark.

All TS modules and loss weights are retained. Boundary and condition supervision
bootstrap prediction-owned states; effects train only on real admitted crossings.
No missing endpoint is fabricated to make an acceptance number positive.
"""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_root), str(_root / "implementation")]

import argparse
from datetime import datetime, timezone
import json
import os
import time

from tools.checks.check_native_policy import idle_gpu
from tools.checks.check_native_predicate_batch import sha, create_native_policy
from tools.evaluation.pi_diagnostic_metrics import (sampled_pairs, prompt_pool, require_zero_acceptance,
    fit_time_baselines, heldout_diagnostics, contrast_summary)


def plot(rows, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for key in ('action', 'boundary', 'locator', 'match'):
        axes[0].plot([r['optimizer_step'] for r in rows], [r['losses'][key] for r in rows], label=key)
    for key in ('locator', 'match'):
        axes[1].plot([r['optimizer_step'] for r in rows], [r['coverage'][key] for r in rows], label=key)
    for axis in axes:
        axis.set_xlabel('Actual optimizer updates')
        axis.grid(alpha=.2)
        axis.legend()
    axes[0].set_ylabel('Raw objective loss')
    axes[1].set_ylabel('Effective supervision weight')
    fig.suptitle('Full-model P-I diagnostic; no LIBERO success or necessity claim')
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--ontology', type=Path, required=True)
    parser.add_argument('--clock-registry', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, required=True)
    parser.add_argument('--zero-reports', nargs=2, type=Path, required=True)
    args = parser.parse_args()
    if args.steps < 1:
        raise ValueError('Require actual positive optimizer steps')
    gpu = idle_gpu(args.gpu)
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    args.output.mkdir(parents=True, exist_ok=False)
    import numpy as np
    import torch
    from tsbpp.native_instantaneous_conditions import NativeInstantaneousConditionSupervision
    from tsbpp.canonical_joint_batch import CanonicalJointBatchAdapter, QueryStart
    from tsbpp.canonical_clock_registry import ReviewedCanonicalClockProvider
    from tsbpp.canonical_libero_dataset import CanonicalLiberoDataset
    from tsbpp.formal_training_protocol import load_official_protocol
    from tools.trainers.train_ts_structure_pilot import device_batch, gradient_groups

    torch.set_num_threads(4)
    torch.manual_seed(0)
    np.random.seed(0)
    labels = NativeInstantaneousConditionSupervision(args.ontology, sha(args.ontology),
        approval_id='A04-user-20261003-P-I')
    acceptance = require_zero_acceptance(args.zero_reports, labels.sha256)
    source_manifest = json.loads(labels.source.path.read_text())
    selection_path = Path(source_manifest['selection_path'])
    if sha(selection_path) != source_manifest['selection_sha256']:
        raise ValueError('Native TRAIN/VAL selection changed')
    selection = json.loads(selection_path.read_text())
    task = source_manifest['task_indices'][0]
    task_uid = selection['task_uids'][task]
    train_uids = [uid for uid in selection['train_episode_uids'] if uid.startswith(task_uid + '::')]
    val_uids = [uid for uid in selection['validation_episode_uids'] if uid.startswith(task_uid + '::')]
    cfg = load_official_protocol('/home/guanchenhao/BPP', selection['suite']).cfg
    dataset = CanonicalLiberoDataset(manifest_paths=[selection['manifest_paths'][task]], task_uids=[task_uid],
        role='train', train_episode_uids=train_uids, expected_train_demos=20, expected_val_demos=5,
        shape_meta=cfg.shape_meta, sample_type='task', action_padding=True, use_cache=False,
        cache_dir=str(args.output / 'forbidden_cache'), time_protocol='r1_post_action',
        causal_sidecar_manifest=selection['causal_sidecar_manifest'],
        causal_sidecar_sha256=selection['causal_sidecar_sha256'])
    validation = dataset.get_validation_dataset()
    adapters = {}
    for role, data in (('train', dataset), ('val', validation)):
        clocks = ReviewedCanonicalClockProvider(data, registry_path=args.clock_registry,
            registry_sha256=sha(args.clock_registry))
        adapters[role] = CanonicalJointBatchAdapter(data, clock_provider=clocks, quality_provider=None,
            model_version='full_native_P_I_diagnostic', supervision_mode='privileged_diagnostic')
    pools = sampled_pairs(adapters['train'], labels, train_uids)
    prompts = prompt_pool(labels, train_uids)
    val_pools = sampled_pairs(adapters['val'], labels, val_uids)
    val_prompts = prompt_pool(labels, val_uids)
    baselines = fit_time_baselines(adapters['train'], labels, train_uids, pools)
    policy = create_native_policy(cfg, labels).cuda().train()
    optimizer = policy.get_optimizer(lr=5e-5, weight_decay=1e-6, betas=(.95, .999))
    report = dict(status='training_P_I_diagnostic', P_diagnostic='P-I', zero_acceptance=acceptance,
        pid=os.getpid(), gpu=gpu, optimizer_steps=0,
        target_optimizer_steps=args.steps, benchmark_training=False, formal_training_started=False,
        ontology_sha256=labels.sha256, train_episodes=20, validation_episodes=5,
        train_pair_counts=[len(p) for p in pools], validation_pair_counts=[len(p) for p in val_pools],
        prompt_pool=prompts, validation_prompt_pool=val_prompts, parameter_count=sum(p.numel() for p in policy.parameters()),
        supervision='exact native occupancy and instantaneous realization; raw bracket containment; P boundary positives only',
        inference_quality='unknown; conservative deployment blocking retained',
        invariance='unknown without qualified pairs', recovery='not trained by this diagnostic',
        first_effect_supervised_update=None, created_utc=datetime.now(timezone.utc).isoformat())
    def save():
        temp = args.output / 'report.json.tmp'
        temp.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        temp.replace(args.output / 'report.json')
    save()
    rows, rng, started = [], np.random.RandomState(0), time.monotonic()
    try:
        with (args.output / 'losses.jsonl').open('x') as stream:
            for step in range(args.steps):
                prompt = prompts[step % len(prompts)]
                query_pools = [[pair for pair in pool if pair[0] != prompt] for pool in pools]
                if any(not pool for pool in query_pools):
                    raise ValueError('A shared prompt requires distinct actual positive and negative query pairs')
                chosen = [pool[rng.randint(len(pool))] for pool in query_pools]
                batch = device_batch(adapters['train'].build_batch(prompt,
                    [QueryStart(uid, index) for uid, index in chosen]))
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    loss = policy(batch)
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite full-native P loss')
                loss.backward()
                gradients = gradient_groups(policy)
                training = policy.get_training_report()
                if not all(g['finite'] for g in gradients.values()):
                    raise RuntimeError('Nonfinite full-native gradients')
                coverage = {key: sum(s['supervision_weight_sums'][key] for s in training['steps'])
                            for key in ('boundary', 'locator', 'match', 'invariance')}
                if coverage['match'] > 0 and gradients['obs_encoder.verifier']['nonzero'] == 0:
                    raise RuntimeError('Admitted actual effects have no verifier gradient')
                if coverage['match'] > 0 and report['first_effect_supervised_update'] is None:
                    report['first_effect_supervised_update'] = step + 1
                optimizer.step()
                row = dict(optimizer_step=step + 1, elapsed_seconds=time.monotonic() - started,
                    losses=training['losses'], coverage=coverage, gradients=gradients,
                    prompt_uid=prompt, query_pairs=chosen, supervision=[s['supervision'] for s in training['steps']])
                stream.write(json.dumps(row, allow_nan=False) + '\n')
                stream.flush()
                rows.append(row)
                report.update(optimizer_steps=step + 1, latest=row)
                save()
                print(json.dumps(dict(optimizer_step=step + 1, losses=row['losses'], coverage=coverage,
                    first_effect_supervised_update=report['first_effect_supervised_update'])), flush=True)
                if (step + 1) % 5 == 0:
                    plot(rows, args.output / 'training_curves.png')
                if step == 19 and report['first_effect_supervised_update'] is None:
                    raise RuntimeError('Twenty real bootstrap updates still have no supported effect learning')
            report['checkpoint_phase'] = 'after_updates_before_validation'
            checkpoint_report = dict(report, status='optimizer_updates_complete_validation_pending')
            torch.save(dict(model=policy.state_dict(), optimizer=optimizer.state_dict(), report=checkpoint_report),
                       args.output / 'checkpoint.pt')
            policy.eval()
            results = []
            validation_prompt_order = val_prompts + [uid for uid in val_uids if uid not in val_prompts]
            with torch.no_grad():
                for target, pool in enumerate(val_pools):
                    chosen_indices = np.unique(np.linspace(0, len(pool) - 1, min(16, len(pool))).astype(int))
                    for pair_index in chosen_indices:
                        uid, index = pool[pair_index]
                        candidates = [p for p in validation_prompt_order if p != uid]
                        prompt = candidates[len(results) % len(candidates)]
                        batch = device_batch(adapters['val'].build_batch(prompt, [QueryStart(uid, index)]))
                        with torch.autocast('cuda', dtype=torch.bfloat16):
                            policy(batch)
                        results.append(dict(target=target, population_weight=len(pool) / len(chosen_indices),
                            query_uid=uid, query_index=index, prompt_uid=prompt, report=policy.get_training_report()))
            (args.output / 'validation.json').write_text(json.dumps(dict(
                sampling='deterministic stratified sampled-past subset; weights adjust class prevalence only, not probability sampling or admission',
                natural_pair_counts=[len(p) for p in val_pools], results=results), indent=2) + '\n')
            diagnostics = heldout_diagnostics(results, adapters['val'], labels, baselines)
            contrast_reports = []
            for uid in val_uids:
                annotation = labels.annotations[uid]
                if annotation['status'] != 'supported':
                    continue
                times = labels.source.arrays[uid]['observation_time']
                before = int(np.flatnonzero(np.isclose(times, annotation['intervals'][0, 0], atol=1e-7, rtol=0))[0])
                after = before + 1
                episode = adapters['val'].replay.causal_contract.episodes[uid]
                starts = [int(np.flatnonzero(episode.obs_source_index == raw)[0]) for raw in (before, after)]
                prompt = next(p for p in validation_prompt_order if p != uid)
                batch = device_batch(adapters['val'].build_batch(prompt, [QueryStart(uid, start) for start in starts]))
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                    policy(batch)
                contrast_reports.append(dict(query_uid=uid, prompt_uid=prompt, report=policy.get_training_report()))
            diagnostics['same_g_before_after'] = contrast_summary(contrast_reports)
            model_metric = diagnostics['native_effect_realization_balanced']
            time_metric = diagnostics['time_only_effect_balanced']
            diagnostics['grounding_checks'] = dict(
                effect_metrics_defined=model_metric['status'] == 'defined',
                model_AUROC_exceeds_time_control=(model_metric['AUROC'] > time_metric['AUROC']
                    if model_metric['AUROC'] is not None else None),
                model_AUPRC_exceeds_time_control=(model_metric['AUPRC'] > time_metric['AUPRC']
                    if model_metric['AUPRC'] is not None else None),
                necessary_structure='not_established_by_single_task_diagnostic',
                recovery='unverified', LIBERO_success='not_evaluated')
            (args.output / 'same_g_contrasts.json').write_text(json.dumps(contrast_reports, indent=2, allow_nan=False) + '\n')
            (args.output / 'diagnostics.json').write_text(json.dumps(diagnostics, indent=2, allow_nan=False) + '\n')
            report.update(status='completed_P_I_diagnostic', validation_performed=True, diagnostics=diagnostics)
    except Exception as error:
        report.update(status='failed_P_I_diagnostic', error=type(error).__name__ + ': ' + str(error))
        raise
    finally:
        dataset.replay_buffer.close()
        validation.replay_buffer.close()
        save()
        if rows:
            plot(rows, args.output / 'training_curves.png')


if __name__ == '__main__':
    main()
