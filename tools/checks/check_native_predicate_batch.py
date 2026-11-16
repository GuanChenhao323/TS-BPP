"""One complete native TS-BPP forward/backward with real offline P effects.

No optimizer update or benchmark score is claimed. Missing mapped losses are
reported explicitly, with the original full model and sampled-past references.
"""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_root), str(_root / "implementation")]

import argparse
import hashlib
import json
import os
import pickle

from tools.checks.check_native_policy import idle_gpu


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def create_native_policy(cfg, loss_labels):
    import hydra
    from omegaconf import OmegaConf
    from tsbpp.belief import BeliefConfig
    from tsbpp.structured_factory import build_structured_encoder
    from tsbpp.structured_training import JointStructuredDiffusionPolicy
    encoder = build_structured_encoder(hydra.utils.instantiate(cfg.model.obs_encoder),
        structure_config=dict(gradient_checkpointing=True, state_window_mode='nearest_observed',
                              state_max_distance_seconds=1.0))
    params = OmegaConf.to_container(cfg.model, resolve=True)
    for key in ('_target_', 'shape_meta', 'noise_scheduler', 'obs_encoder'):
        params.pop(key)
    policy = JointStructuredDiffusionPolicy(shape_meta=cfg.shape_meta,
        noise_scheduler=hydra.utils.instantiate(cfg.model.noise_scheduler), obs_encoder=encoder,
        runtime_config=BeliefConfig(min_quality=1., min_locator_probability=1.,
            max_locator_entropy=0., min_completion_support=1., min_candidate_mass=1e-6,
            max_uncertain_steps=10, max_attempt_steps=100, max_elapsed_observations=1000, retry_budget=0),
        supervision_mode='privileged_diagnostic', loss_supervision_provider=loss_labels,
        approved_sidecars={loss_labels.sha256: loss_labels.approval}, **params)
    normalizer = Path('/data/guanchenhao/ts_bpp/runs/bpp_r1_chain311_7epochs_seed0_20261001/normalizer.pkl')
    if sha(normalizer) != '0a09e2a84dee9542e77485d619c878c49ee28f7a23ab65f8982151ef44376605':
        raise ValueError('Pinned TRAIN normalizer changed')
    policy.set_normalizer(pickle.loads(normalizer.read_bytes()))
    return policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', required=True, type=int)
    parser.add_argument('--predicate-manifest', required=True, type=Path)
    parser.add_argument('--clock-registry', required=True, type=Path)
    parser.add_argument('--report', required=True, type=Path)
    ontology = parser.add_mutually_exclusive_group()
    ontology.add_argument('--condition-event-manifest', type=Path)
    ontology.add_argument('--instantaneous-condition-manifest', type=Path)
    parser.add_argument('--prompt-demo')
    args = parser.parse_args()
    if args.report.exists():
        raise ValueError('Require a fresh report')
    gpu = idle_gpu(args.gpu)
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    import hydra
    import torch
    from omegaconf import OmegaConf
    from tsbpp.belief import BeliefConfig
    from tsbpp.canonical_clock_registry import ReviewedCanonicalClockProvider
    from tsbpp.canonical_joint_batch import CanonicalJointBatchAdapter, QueryStart
    from tsbpp.canonical_libero_dataset import CanonicalLiberoDataset
    from tsbpp.formal_training_protocol import load_official_protocol
    from tsbpp.predicate_supervision import NativePredicateSupervision
    from tsbpp.native_condition_events import NativeConditionEventSupervision
    from tsbpp.native_instantaneous_conditions import NativeInstantaneousConditionSupervision
    from tsbpp.structured_factory import build_structured_encoder
    from tsbpp.structured_training import JointStructuredDiffusionPolicy
    from tools.trainers.train_ts_structure_pilot import device_batch, gradient_groups

    torch.set_num_threads(4)
    torch.manual_seed(0)
    labels = NativePredicateSupervision(args.predicate_manifest, sha(args.predicate_manifest),
        approval_id='A03-user-20261002-P-diagnostic')
    if args.instantaneous_condition_manifest:
        loss_labels = NativeInstantaneousConditionSupervision(args.instantaneous_condition_manifest,
            sha(args.instantaneous_condition_manifest), approval_id='A04-user-20261003-P-I')
    elif args.condition_event_manifest:
        loss_labels = NativeConditionEventSupervision(args.condition_event_manifest,
            sha(args.condition_event_manifest), approval_id=labels.approval)
    else:
        loss_labels = labels
    if ((args.instantaneous_condition_manifest or args.condition_event_manifest)
            and loss_labels.source.sha256 != labels.sha256):
        raise ValueError('Check queries and condition labels must use the same physical source bundle')
    protocol = json.loads(args.predicate_manifest.read_text())
    selection_path = Path(protocol['selection_path'])
    if sha(selection_path) != protocol['selection_sha256']:
        raise ValueError('Selected native source changed')
    selection = json.loads(selection_path.read_text())
    index = protocol['task_indices'][0]
    task_uid = selection['task_uids'][index]
    uids = [uid for uid in selection['train_episode_uids'] if uid.startswith(task_uid + '::')]
    cfg = load_official_protocol('/home/guanchenhao/BPP', selection['suite']).cfg
    dataset = CanonicalLiberoDataset(manifest_paths=[selection['manifest_paths'][index]], task_uids=[task_uid],
        role='train', train_episode_uids=uids, expected_train_demos=20, expected_val_demos=5,
        shape_meta=cfg.shape_meta, sample_type='task', action_padding=True, use_cache=False,
        cache_dir='/data/guanchenhao/ts_bpp/forbidden_predicate_check_cache',
        time_protocol='r1_post_action', causal_sidecar_manifest=selection['causal_sidecar_manifest'],
        causal_sidecar_sha256=selection['causal_sidecar_sha256'])
    try:
        clocks = ReviewedCanonicalClockProvider(dataset, registry_path=args.clock_registry,
            registry_sha256=sha(args.clock_registry))
        adapter = CanonicalJointBatchAdapter(dataset, clock_provider=clocks, quality_provider=None,
            model_version='native-predicate-gradient-check', supervision_mode='privileged_diagnostic')
        # Source labels select only this engineering coverage check, never a
        # training reference, stage input or formal query sampling distribution.
        queries = [QueryStart(uids[1], len(labels.arrays[uids[1]]['observation_time']) - 2),
                   QueryStart(uids[2], 30)]
        prompt_uid = next(uid for uid in uids if uid.endswith('::' + args.prompt_demo)) if args.prompt_demo else uids[0]
        batch = device_batch(adapter.build_batch(prompt_uid, queries))
        policy = create_native_policy(cfg, loss_labels)
        policy.cuda().train()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            loss = policy(batch)
        if not torch.isfinite(loss):
            raise RuntimeError('Nonfinite native TS loss')
        loss.backward()
        groups = gradient_groups(policy)
        if not all(row['finite'] for row in groups.values()):
            raise RuntimeError('Nonfinite native TS gradients')
        report = dict(status='forward_backward_complete', gpu=gpu, optimizer_steps=0,
            formal_training_started=False, predicate_manifest_sha256=labels.sha256,
            prompt_uid=prompt_uid, query_starts=[vars(query) for query in queries],
            condition_event_manifest_sha256=loss_labels.sha256,
            parameter_count=sum(p.numel() for p in policy.parameters()),
            training_report=policy.get_training_report(), gradient_groups=groups,
            peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated())
        args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        print(json.dumps(dict(status=report['status'], losses=report['training_report']['losses'],
            verifier_gradients=groups['obs_encoder.verifier'], formal_training_started=False)), flush=True)
    finally:
        dataset.replay_buffer.close()


if __name__ == '__main__':
    main()
