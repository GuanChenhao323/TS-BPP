"""Read-only P-I same-g contrast with a shared actual sampled past reference.

The reference is sampled by the original rule on the earlier query, then reused
for the later query. Current/recent history stays causal and changes naturally.
This is an evaluation intervention, not a new training reference protocol.
"""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_root), str(_root / "implementation")]

import argparse
import json
import os

from tools.checks.check_native_policy import idle_gpu
from tools.checks.check_native_predicate_batch import sha, create_native_policy


def share_reference(batch):
    import torch
    raw = batch['comparison_reference']
    if (raw['source_uids'][0] != raw['source_uids'][1]
            or not bool(raw['valid'][0]) or len(raw['source_uids']) != 2):
        raise ValueError('Require two queries of one episode and an actual earlier-query reference')
    for key in ('observation_index', 'observation_time', 'valid'):
        raw[key][1] = raw[key][0].clone()
    for key, value in raw['history'].items():
        if isinstance(value, dict):
            for tensor in value.values():
                tensor[1] = tensor[0].clone()
                if not torch.equal(tensor[0], tensor[1]):
                    raise ValueError('Shared reference observations differ')
        else:
            value[1] = value[0].clone()
            if not torch.equal(value[0], value[1]):
                raise ValueError('Shared reference native history differs')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--ontology', type=Path, required=True)
    parser.add_argument('--clock-registry', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    gpu = idle_gpu(args.gpu)
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    if args.output.exists():
        raise ValueError('Preserve existing controlled contrast evidence')
    import numpy as np
    import torch
    from tsbpp.native_instantaneous_conditions import NativeInstantaneousConditionSupervision
    from tsbpp.canonical_joint_batch import CanonicalJointBatchAdapter, QueryStart
    from tsbpp.canonical_clock_registry import ReviewedCanonicalClockProvider
    from tsbpp.canonical_libero_dataset import CanonicalLiberoDataset
    from tsbpp.formal_training_protocol import load_official_protocol
    from tools.trainers.train_ts_structure_pilot import device_batch
    from tools.evaluation.pi_diagnostic_metrics import prompt_pool, contrast_summary

    torch.set_num_threads(4)
    torch.manual_seed(0)
    np.random.seed(0)
    labels = NativeInstantaneousConditionSupervision(args.ontology, sha(args.ontology),
        approval_id='A04-user-20261003-P-I')
    source_manifest = json.loads(labels.source.path.read_text())
    selection_path = Path(source_manifest['selection_path'])
    if sha(selection_path) != source_manifest['selection_sha256']:
        raise ValueError('P-I original selection changed')
    selection = json.loads(selection_path.read_text())
    task = source_manifest['task_indices'][0]
    uid_prefix = selection['task_uids'][task] + '::'
    train_uids = [uid for uid in selection['train_episode_uids'] if uid.startswith(uid_prefix)]
    val_uids = [uid for uid in selection['validation_episode_uids'] if uid.startswith(uid_prefix)]
    cfg = load_official_protocol('/home/guanchenhao/BPP', selection['suite']).cfg
    dataset = CanonicalLiberoDataset(manifest_paths=[selection['manifest_paths'][task]],
        task_uids=[selection['task_uids'][task]], role='train',
        train_episode_uids=train_uids, expected_train_demos=20, expected_val_demos=5,
        shape_meta=cfg.shape_meta, sample_type='task', action_padding=True, use_cache=False,
        cache_dir=str(args.output.parent / 'forbidden_eval_cache'), time_protocol='r1_post_action',
        causal_sidecar_manifest=selection['causal_sidecar_manifest'],
        causal_sidecar_sha256=selection['causal_sidecar_sha256'])
    validation = dataset.get_validation_dataset()
    clocks = ReviewedCanonicalClockProvider(validation, registry_path=args.clock_registry,
        registry_sha256=sha(args.clock_registry))
    adapter = CanonicalJointBatchAdapter(validation, clock_provider=clocks, quality_provider=None,
        model_version='P_I_shared_reference_evaluation', supervision_mode='privileged_diagnostic')
    prompts = prompt_pool(labels, val_uids)
    policy = create_native_policy(cfg, labels).cuda().eval()
    report = dict(schema='tsbpp-P-I-shared-reference-contrast-1', status='running',
        gpu=gpu, optimizer_steps=0, evaluation_only=True, training_protocol_changed=False,
        ontology_sha256=labels.sha256, checkpoint_sha256=sha(args.checkpoint),
        producer_sha256=sha(Path(__file__)),
        reference_rule='sample on earlier query using source identity/clocks only; reuse same observed reference',
        recent_history_control='same query episode, different genuine causal recent histories; not image-only intervention',
        initial_control='seed0 reconstructed constructor; no archived initial checkpoint exists',
        results={})
    try:
        for state in ('seed0_constructor_control', 'trained_20_updates'):
            if state == 'trained_20_updates':
                checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
                saved = checkpoint['report']
                if (saved['P_diagnostic'] != 'P-I' or saved['optimizer_steps'] != 20
                        or saved['ontology_sha256'] != labels.sha256
                        or saved['parameter_count'] != 636010402):
                    raise ValueError('Require the exact completed20-update full-model P-I checkpoint')
                policy.load_state_dict(checkpoint['model'], strict=True)
                del checkpoint
            rows = []
            for uid in val_uids:
                annotation = labels.annotations[uid]
                times = labels.source.arrays[uid]['observation_time']
                if annotation['status'] != 'supported' or len(annotation['intervals']) != 1:
                    raise ValueError('This read-only contrast requires the unchanged single drawer event')
                raw_before = int(np.flatnonzero(np.isclose(times, annotation['intervals'][0, 0],
                    atol=1e-7, rtol=0))[0])
                raw_after = raw_before + 1
                episode = adapter.replay.causal_contract.episodes[uid]
                starts = [int(np.flatnonzero(episode.obs_source_index == raw)[0])
                          for raw in (raw_before, raw_after)]
                prompt = next(p for p in prompts if p != uid)
                batch = adapter.build_batch(prompt, [QueryStart(uid, start) for start in starts])
                share_reference(batch)
                shared_index = int(batch['comparison_reference']['observation_index'][0])
                if not 0 <= shared_index < raw_before:
                    raise ValueError('Shared reference is not real strictly past evidence')
                batch = device_batch(batch)
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                    policy(batch)
                actual = policy.get_training_report()
                references = actual['steps'][0]['comparison_references']
                if references[0] != references[1] or references[0]['observation_index'] != shared_index:
                    raise ValueError('The actual model did not consume the same physical comparison reference')
                rows.append(dict(query_uid=uid, prompt_uid=prompt, shared_reference=references[0],
                    raw_query_indices=[raw_before, raw_after], report=actual))
            summary = contrast_summary(rows)
            summary['history_reference_control'] = 'identical observed comparison reference within each pair'
            report['results'][state] = dict(summary=summary, actual_reports=rows)
            print(json.dumps(dict(state=state, summary=summary), allow_nan=False), flush=True)
        if sha(args.checkpoint) != report['checkpoint_sha256'] or sha(args.ontology) != labels.sha256:
            raise ValueError('Read-only evaluation source changed')
        report['status'] = 'complete_read_only_evaluation'
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='ascii')
    finally:
        dataset.replay_buffer.close()
        validation.replay_buffer.close()


if __name__ == '__main__':
    main()
