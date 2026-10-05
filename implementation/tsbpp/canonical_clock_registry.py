"""Pinned saved-source control clocks for canonical R1 train/validation batches.

The reviewed causal contract supplies the post-action observation convention.
The stored state clock supplies command times. Source-stratum contracts retain
their explicit timing assumption; a registry is not new per-UID RGB timestamp
verification, a success label, or an imitation-quality audit. This module reads
only the saved control-clock column and preserves the existing R1 index masks.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from .canonical_joint_batch import ReviewedEpisodeClock
from .causal_replay import CausalReplayContract
from .hdf5_replay import EpisodeRef, _local_dataset


SCHEMA = 'tsbpp-canonical-clock-registry-1'
TIMING_SCOPE = 'reviewed R1 contract plus saved 20Hz control clock; no new RGB timestamp evidence'


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode('ascii')).hexdigest()


def _read_clock(ref):
    with h5py.File(ref.path, 'r') as handle:
        states = _local_dataset(handle, f'data/{ref.demo_key}/states')
        if states.ndim != 2 or states.shape[0] != ref.length or states.shape[1] < 1:
            raise ValueError('Saved control-clock shape differs from the bound physical episode')
        clock = np.asarray(states[:, 0], dtype='<f8')
    if (ref.length < 2 or not np.isfinite(clock).all()
            or not np.allclose(np.diff(clock), .05, atol=1e-8, rtol=0)):
        raise ValueError('Require a finite uninterrupted saved 20Hz control clock')
    return clock


def build_clock_registry(contract):
    """Derive a timing-only receipt from every bound train/val source episode."""
    if not isinstance(contract, CausalReplayContract):
        raise TypeError('Require an already pinned and validated causal replay contract')
    entries = {}
    for uid, indices in contract.episodes.items():
        source = indices.source
        prefix = source['task_uid'] + '::'
        if not uid.startswith(prefix):
            raise ValueError('Episode UID does not bind its source task')
        ref = EpisodeRef(source['source_path'], source['task_uid'], uid[len(prefix):],
                         uid, source['split'], source['raw_length'])
        contract.validate_episode(ref)
        clock = _read_clock(ref)
        contract.validate_episode(ref)
        entries[uid] = dict(role=ref.role, raw_length=ref.length,
            source_manifest_sha256=source['source_hash'], source_index_sha256=source['arrays_sha256'],
            clock_sha256=hashlib.sha256(np.ascontiguousarray(clock, dtype='<f8').tobytes()).hexdigest(),
            clock_first=float(clock[0]), clock_last=float(clock[-1]))
    return dict(schema=SCHEMA, timing_scope=TIMING_SCOPE, time_contract_sha256=contract.sha256,
        evidence_type=contract.evidence_type, episode_count=len(entries),
        role_counts=dict(Counter(value['role'] for value in entries.values())), entries=entries,
        semantic_labels_generated=False, imitation_quality_verified=False,
        assumptions=dict(observation_availability='saved command time plus 0.05 seconds under reviewed R1 convention',
            execution='one recorded macro step per saved uninterrupted 20Hz state row',
            manual_reset='no within-episode reset under the existing saved-source protocol',
            imitation='existing causal index eligibility only; no semantic quality label'))


class ReviewedCanonicalClockProvider:
    """Hydra callable bound to one explicit registry and dataset role.

    The registry pins exact control-clock bytes. Clocks are reread on demand;
    no HDF5 handles, encoded tokens or unbounded per-epoch cache are retained.
    """
    def __init__(self, dataset, *, registry_path, registry_sha256):
        payload = Path(registry_path).read_bytes()
        if hashlib.sha256(payload).hexdigest() != registry_sha256:
            raise ValueError('Pinned canonical clock registry changed')
        registry = json.loads(payload)
        contract = dataset.replay_buffer.causal_contract
        if (dataset.role not in {'train', 'val'} or dataset.time_protocol != 'r1_post_action'
                or registry['schema'] != SCHEMA or registry['timing_scope'] != TIMING_SCOPE
                or registry['time_contract_sha256'] != contract.sha256
                or registry['evidence_type'] != contract.evidence_type
                or registry['semantic_labels_generated'] is not False
                or registry['imitation_quality_verified'] is not False
                or registry['episode_count'] != len(registry['entries'])
                or registry['role_counts'] != dict(Counter(row['role'] for row in registry['entries'].values()))):
            raise ValueError('Canonical clock registry does not bind this R1 dataset contract')
        self.dataset, self.contract, self.registry = dataset, contract, registry
        self.registry_sha256 = registry_sha256
        self.refs = {ref.episode_uid: ref for ref in dataset.replay_buffer.episodes if ref.role == dataset.role}
        if not self.refs or not self.refs.keys() <= registry['entries'].keys():
            raise ValueError('Clock registry lacks selected-role episode coverage')

    def __call__(self, uid):
        if uid not in self.refs:
            raise ValueError('Clock requested outside the selected dataset role')
        ref = self.refs[uid]
        indices = self.contract.validate_episode(ref)
        row = self.registry['entries'][uid]
        if (row['role'] != ref.role or row['raw_length'] != ref.length
                or row['source_manifest_sha256'] != indices.source['source_hash']
                or row['source_index_sha256'] != indices.source['arrays_sha256']):
            raise ValueError('Clock entry does not bind the selected physical episode')
        clock = _read_clock(ref)
        if (hashlib.sha256(np.ascontiguousarray(clock, dtype='<f8').tobytes()).hexdigest() != row['clock_sha256']
                or float(clock[0]) != row['clock_first'] or float(clock[-1]) != row['clock_last']):
            raise ValueError('Saved control clock differs from its pinned registry')
        self.contract.validate_episode(ref)
        receipt = _digest(dict(registry_sha256=self.registry_sha256, episode_uid=uid, entry=row))
        return ReviewedEpisodeClock(uid, self.contract.sha256, row['source_manifest_sha256'], receipt,
            clock + .05, clock, clock + .05, np.ones(ref.length, dtype=bool),
            indices.action_has_stored_pre_obs.copy(), np.zeros(ref.length, dtype=bool))
