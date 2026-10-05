set -eu
ulimit -c 0
env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 LIBERO_CONFIG_PATH=/data/guanchenhao/libero_config PYTHONPATH=/home/guanchenhao/TS_BPP/tools:/home/guanchenhao/TS_BPP/implementation:/home/guanchenhao/BPP:/home/guanchenhao/BPP/deps/LIBERO:/home/guanchenhao/BPP/deps/robomimic /data/guanchenhao/envs/bpp-cu128/bin/python -B -u - <<'TSBPP_FIXED_CPU_BATCH'
"""One fixed real TRAIN batch, CPU only; no model/normalizer/label training."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time
import traceback

OUT = Path('/data/guanchenhao/ts_bpp/audit/canonical_joint_batch_cpu_20261001_v1')
CODE = Path('/home/guanchenhao/TS_BPP/implementation/tsbpp')
PLAN = Path('/data/guanchenhao/ts_bpp/audit/weak_stove_three_demo_pilot_20261001/selection.json')
TIME = Path('/data/guanchenhao/ts_bpp/audit/source_protocol_snapshot_20261001_v1/manifest.json')
PRIOR = PLAN.with_name('report.json')
TIME_SHA = 'c6886e014c3be0492382089ac45d75aacff020835265cdf24d17381ff7ad12dd'
SOURCES = {
    'canonical_joint_batch.py': '8eebe666fddd542834320f9672d5c93fb625f772799b1236a4f6c87f9b26e6ae',
    'canonical_libero_dataset.py': '7e6a3ae12b3b128c859f2da448d378c49a6f2948a48f163b6c16301390bcfcf8',
    'hdf5_replay.py': 'c2a74af2de1c7dbc675a74785abaa5a365303ed3187b7c50b4fcc57c501946c5',
    'causal_replay.py': '993df22f3c291aedac84b95db480d4e87b59f09732ca2789ae52e7ab1cba20bb',
    'causal_history.py': '759af46bf668c96e650c97e06f3a673356b262ddee27d6af4e9017d7965e87ae',
    'structured_batching.py': 'b3332e8a6665eb88ead7468298a539ef5488513007c145728998b9f2cd6f4f71',
    'structured_supervision.py': 'fdf1717d4ca188500d314e1342ddcbd25616909ad7e0471a128b653583d8eb9c',
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checked(path, digest):
    if sha(path) != digest:
        raise ValueError('Pinned input changed: ' + str(path))
    return json.loads(Path(path).read_text())


def write(name, value):
    with (OUT / name).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


OUT.mkdir(exist_ok=False)
started = time.monotonic()
record = dict(schema='tsbpp-real-canonical-joint-batch-1', status='running',
    started_utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(), python=sys.version,
    environment={k: os.environ.get(k) for k in ('CUDA_VISIBLE_DEVICES', 'OMP_NUM_THREADS',
        'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'LIBERO_CONFIG_PATH', 'PYTHONPATH')},
    formal_ready=False, model_loaded=False, normalizer_fitted=False, training_performed=False,
    labels_generated=False, other_sim_state_columns_read=False, source_hashes={})
dataset = None
try:
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('CPU-only invocation requires empty CUDA_VISIBLE_DEVICES')
    for name, digest in SOURCES.items():
        record['source_hashes'][name] = sha(CODE / name)
        if record['source_hashes'][name] != digest:
            raise ValueError('Tested dependency differs remotely: ' + name)
    plan = checked(PLAN, 'd48e70e61c50ce5393a0346298b194fb34999f146be659c6d62609dbd1f234c3')
    prior = checked(PRIOR, '3e45e95c960897e12877205c13ae8b1745c639efc6548a683ac47bf62e205007')
    checked(TIME, TIME_SHA)
    import h5py
    import numpy as np
    import torch
    from tsbpp.canonical_libero_dataset import CanonicalLiberoDataset
    from tsbpp.canonical_joint_batch import CanonicalJointBatchAdapter, QueryStart, ReviewedEpisodeClock
    from tsbpp.formal_training_protocol import load_official_protocol
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    record.update(cuda_initialized_before=torch.cuda.is_initialized(), torch_threads=torch.get_num_threads(),
                  torch_interop_threads=torch.get_num_interop_threads())
    task = plan['tasks'][0]
    if len(plan['tasks']) != 1 or [e['demo_key'] for e in task['episodes']] != ['demo_33', 'demo_14', 'demo_35']:
        raise ValueError('Fixed prior TRAIN selection changed')
    manifest = checked(task['manifest_path'], task['manifest_sha256'])
    uids = [e['episode_uid'] for e in task['episodes']]
    if any(e['role'] != 'train' for e in task['episodes']):
        raise ValueError('Unexpected role')
    official = load_official_protocol('/home/guanchenhao/BPP', 'chain')
    shape = official.cfg.shape_meta
    record['official_shape_source'] = dict(bpp_commit=official.provenance['bpp_commit'],
        config_tree_sha256=official.provenance['config_tree_sha256'],
        prompt_chunk_n_actions=shape.prompt_chunk_n_actions, action_horizon=shape.action.horizon,
        action_rep=shape.action.rep)
    dataset = CanonicalLiberoDataset(manifest_paths=[task['manifest_path']], task_uids=[task['task_uid']],
        role='train', train_episode_uids=uids, expected_train_demos=3, expected_val_demos=5,
        shape_meta=shape, sample_type='task', action_padding=True, dataset_name='fixed_real_cpu_batch',
        use_cache=False, cache_dir=str(OUT / 'forbidden_cache'),
        time_protocol='r1_post_action', causal_sidecar_manifest=str(TIME), causal_sidecar_sha256=TIME_SHA)
    record['source_inputs'] = dict(plan_path=str(PLAN), plan_sha256=sha(PLAN), time_path=str(TIME), time_sha256=TIME_SHA,
        prior_clock_material=str(PRIOR), prior_clock_material_sha256=sha(PRIOR),
        canonical_path=task['canonical_path'], canonical_sha256_recorded_not_rehashed=task['canonical_sha256_recorded'],
        source_manifest=task['manifest_path'], source_manifest_sha256=task['manifest_sha256'],
        role='train', prompt_uid=uids[0], query_uids=uids[1:], start_query=10, unroll_steps=4)
    clocks = {}
    receipts = []
    prior_by_uid = {item['episode_uid']: item for item in prior['episodes']}
    for ref in dataset.replay_buffer.episodes:
        index = dataset.replay_buffer.get_causal_indices(ref.episode_uid)
        with h5py.File(ref.path, 'r') as handle:
            command = handle[f'data/{ref.demo_key}/states'][:, 0]
        column_sha = hashlib.sha256(np.ascontiguousarray(command).tobytes()).hexdigest()
        if column_sha != prior_by_uid[ref.episode_uid]['clock']['read_column_sha256']:
            raise ValueError('Time column differs from the previous actual read')
        # These are explicit source-protocol premises, NOT per-action quality labels.
        receipt = dict(episode_uid=ref.episode_uid, source_manifest_sha256=index.source['source_hash'],
            time_contract_sha256=TIME_SHA, evidence_type=index.source.get('evidence_type'),
            clock_column_sha256=column_sha, raw_length=ref.length,
            command_first_last=[float(command[0]), float(command[-1])],
            dt_min_max=[float(np.diff(command).min()), float(np.diff(command).max())],
            observation_availability='obs[i] at command[i+1]; terminal at command[-1]+0.05',
            action_completion='command[i]+0.05; derived macro-control clock, not sensor timestamp',
            execution_mask_basis='All archived source commands are recorded executed under reviewed source protocol; not physical correctness audit',
            imitation_mask_basis='Preserve published R1 BC target inclusion: action_has_stored_pre_obs; no new completion/quality certification',
            manual_reset_basis='Reviewed contiguous single archived episode/source protocol and 20Hz clock; no intra-episode reset assumed, not a per-frame hidden-state proof',
            execution_valid_count=ref.length, imitation_valid_count=int(index.action_has_stored_pre_obs.sum()),
            manual_reset_count=0, privilege_use='Only states[:,0] for time; no other sim state used')
        name = ref.demo_key + '.clock_receipt.json'
        write(name, receipt)
        end = command + .05
        # Use actual following saved clock where it exists, preserve real terminal.
        observation = np.r_[command[1:], end[-1]]
        clocks[ref.episode_uid] = ReviewedEpisodeClock(ref.episode_uid, TIME_SHA,
            index.source['source_hash'], sha(OUT / name), observation, command, end,
            np.ones(ref.length, dtype=bool), index.action_has_stored_pre_obs.copy(), np.zeros(ref.length, dtype=bool))
        receipts.append(dict(path=str(OUT / name), sha256=sha(OUT / name)))
    batch = CanonicalJointBatchAdapter(dataset, clock_provider=clocks.__getitem__,
        model_version='cpu-data-contract-only-no-model', quality_provider=None, supervision_provider=None).build_batch(
            uids[0], [QueryStart(uid, 10) for uid in uids[1:]])
    prompt = batch['prompt']
    summaries = []
    for step in batch['steps']:
        meta, history = step['meta'], step['history']
        q = meta['observation_index']
        no_future_obs = bool((history['history_obs_source_index'] <= q[:, None, None]).all())
        hvalid = history['history_action_valid']
        no_future_actions = bool((history['history_action_source_index'][hvalid]
            < meta['action_index'][:, None].expand_as(hvalid)[hvalid]).all())
        current_before_target = bool((meta['action_index'] == q + 1).all())
        finite = all(bool(torch.isfinite(v).all()) for v in step['obs'].values())
        finite &= all(bool(torch.isfinite(v).all()) for v in history['history_obs'].values())
        finite &= bool(torch.isfinite(step['action'][step['action_valid']]).all())
        if not (no_future_obs and no_future_actions and current_before_target and finite):
            raise ValueError('Real batch violated causal/finite contract')
        summaries.append(dict(observation_index=q.tolist(), action_index=meta['action_index'].tolist(),
            observation_time=meta['observation_time'].tolist(), current_obs_source_indices=meta['current_obs_source_index'].tolist(),
            action_source_indices=meta['action_source_indices'].tolist(), action_valid=step['action_valid'].tolist(),
            bc_valid_steps=int(step['action_valid'].sum()), history_obs_source_indices=history['history_obs_source_index'].tolist(),
            history_action_source_indices=history['history_action_source_index'].tolist(),
            history_action_valid=history['history_action_valid'].tolist(),
            history_offsets=history['history_offsets'].tolist(), history_action_offsets=history['history_action_offsets'].tolist(),
            obs_shapes={k:list(v.shape) for k,v in step['obs'].items()}, action_shape=list(step['action'].shape),
            history_obs_shapes={k:list(v.shape) for k,v in history['history_obs'].items()},
            no_future_obs=no_future_obs, no_future_actions=no_future_actions,
            current_is_before_target_action=current_before_target, finite_valid_values=finite))
    d = batch['adapter_diagnostics']
    if d['quality_known'].any() or batch['observation_quality'].any() or batch['history_sufficient'].any():
        raise ValueError('Unknown quality was promoted')
    if any(v is not None for v in batch['supervision']) or d['formal_ready']:
        raise ValueError('Unexpected supervision/readiness claim')
    if (OUT / 'forbidden_cache').exists():
        raise ValueError('Unexpected cache creation')
    record.update(status='passed_engineering_batch_only', clock_receipts=receipts, steps=summaries,
        bc_valid_steps=sum(s['bc_valid_steps'] for s in summaries),
        quality_known=d['quality_known'].tolist(), observation_quality=batch['observation_quality'].tolist(),
        history_sufficient=batch['history_sufficient'].tolist(), quality_semantics=d['unknown_quality_semantics'],
        supervision_status=['unknown'] * 4, cache_created=False,
        prompt=dict(uid=batch['prompt_uid'], obs_shapes={k:list(v.shape) for k,v in prompt['chunk_obs'].items()},
            raw_obs_indices=d['prompt_raw_obs_indices'], obs_times={k:v.tolist() for k,v in prompt['obs_times'].items()},
            action_shape=list(prompt['actions'].shape), valid_action_counts=prompt['action_valid'].sum(-1).tolist(),
            valid_action_times=prompt['action_times'][prompt['action_valid']].tolist(),
            terminal_raw_index=d['prompt_terminal_raw_obs_index'], terminal_time=float(prompt['terminal_time']),
            terminal_shapes={k:list(v.shape) for k,v in prompt['terminal_obs'].items()},
            terminal_action=None, terminal_success=None, endpoint_fairness=d['endpoint_input_difference']))
except BaseException as exc:
    record.update(status='failed', error=type(exc).__name__+': '+str(exc), traceback=traceback.format_exc())
    raise
finally:
    if dataset is not None:
        dataset.replay_buffer.close()
    if 'torch' in sys.modules:
        record['cuda_initialized_after'] = sys.modules['torch'].cuda.is_initialized()
    record.update(finished_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.monotonic()-started,
                  peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    write('report.json', record)
    print(json.dumps({k:record.get(k) for k in ('status','error','elapsed_seconds','peak_rss_bytes','bc_valid_steps','cuda_initialized_after')}), flush=True)

TSBPP_FIXED_CPU_BATCH
