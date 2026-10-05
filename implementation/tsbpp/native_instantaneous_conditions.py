"""Loss-only approved P-I provider over existing immutable original physical rows."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .predicate_supervision import NativePredicateSupervision
from .instantaneous_condition_events import (InstantaneousConditionEventSupervision,
    compile_instantaneous_events, instantaneous_realization)
from .structured_supervision import PrivilegedObservationProvenance


class NativeInstantaneousConditionSupervision:
    def __init__(self, manifest_path, expected_sha256, *, approval_id):
        self.path = Path(manifest_path)
        raw = self.path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected_sha256:
            raise ValueError('P-I ontology manifest changed')
        manifest = json.loads(raw)
        if (manifest['schema'] != 'tsbpp-native-instantaneous-condition-event-P-I-1'
                or manifest['status'] != 'complete' or manifest['approval_id'] != approval_id
                or manifest['P_diagnostic'] != 'P-I'
                or manifest['state_semantics'] != 'exact_anchor_native_occupancy'
                or manifest['effect_semantics'] != 'instantaneous_realization_since_reference'
                or manifest['event_semantics'] != 'raw_native_flip_bracket_containment'
                or manifest['latent_stage_labels'] is not False):
            raise ValueError('Require explicit approved P-I semantics, not a stable P-v2 alias')
        self.source = NativePredicateSupervision(manifest['source_predicate_manifest'],
            manifest['source_predicate_sha256'], approval_id=manifest['source_approval_id'])
        self.sha256, self.approval = expected_sha256, approval_id
        self.annotations = {uid: compile_instantaneous_events(arrays['observation_time'],
            arrays['predicate_values'], arrays['predicate_known']) for uid, arrays in self.source.arrays.items()}

    def __call__(self, request):
        if request.role not in {'train', 'val'} or request.time_contract_sha256 != self.source.time_sha256:
            raise ValueError('P-I requires the exact actual TRAIN/VAL physical source clock')
        records = self.source.records
        if request.prompt_uid not in records:
            return None
        source = records[request.prompt_uid]
        if source['role'] != request.role:
            raise ValueError('P-I prompt role differs from the requested split')
        # Recovery/error-correction query episodes can be present in the fair
        # BC dataset without a normal-demo P-I physical source.  Such rows are
        # explicitly unknown for P losses rather than suppressing supervision
        # for the other normal rows in the same task batch.
        for uid in request.query_uids:
            if uid not in records:
                continue
            if (records[uid]['role'] != request.role or records[uid]['task_uid'] != source['task_uid']
                    or records[uid]['atoms'] != source['atoms']):
                raise ValueError('P-I physical requirement or source-role binding differs')
        annotation = self.annotations[request.prompt_uid]
        if annotation['status'] != 'supported':
            return None
        patterns = annotation['patterns']
        count, events = len(request.query_uids), len(annotation['anchors'])
        query_mask = torch.zeros(count, len(patterns), dtype=torch.bool)
        query_weight = torch.zeros(count)
        effects, weights = torch.zeros(count, events), torch.zeros(count, events)
        for row, (uid, index, reference) in enumerate(zip(request.query_uids,
                request.observation_indices, request.comparison_references)):
            if uid not in records:
                continue
            arrays = self.source.arrays[uid]
            times, values = arrays['observation_time'], arrays['predicate_values']
            if not 0 <= index < len(times):
                continue
            if not np.isclose(times[index], request.query_windows[row][1], atol=1e-7, rtol=0):
                raise ValueError('P-I query index differs from its actual physical clock')
            if self.annotations[uid]['status'] != 'supported':
                continue
            allowed = (patterns == values[index]).all(-1)
            query_mask[row] = torch.from_numpy(allowed)
            query_weight[row] = float(allowed.any())
            if reference is None:
                continue
            anchor = reference.observation_index
            if not 0 <= anchor < index or not np.isclose(times[anchor], reference.observation_time, atol=1e-7, rtol=0):
                raise ValueError('P-I reference differs from actual independently sampled past observation')
            for event, changed in enumerate(annotation['changed']):
                effects[row, event], weights[row, event] = instantaneous_realization(
                    values, anchor, index, patterns[annotation['before'][event]],
                    patterns[annotation['after'][event]])
        provenance = PrivilegedObservationProvenance(request.prompt_uid, request.query_uids,
            source['source_sha256'], tuple(
                records[uid]['source_sha256'] if uid in records else request.query_source_sha256[row]
                for row, uid in enumerate(request.query_uids)),
            self.sha256, request.time_contract_sha256, self.approval,
            {'train': 'train', 'val': 'validation'}[request.role], 'obs_after_action',
            physical_reference_sha256=self.source.sha256, annotation_protocol_sha256=self.sha256,
            diagnostic_id='native_instantaneous_condition_event_P_I_sampled_past_reference')
        tensor = lambda key: torch.from_numpy(annotation[key].copy())
        return InstantaneousConditionEventSupervision(provenance,
            torch.tensor(request.query_windows, dtype=torch.float64), tensor('patterns'), tensor('segments'),
            tensor('ids'), tensor('before'), tensor('after'), tensor('intervals'), tensor('anchors'),
            tensor('changed'), query_mask, query_weight, effects, weights, annotation['physical_support_end'],
            tensor('stable_confirm_time'), tensor('stable_delay'))
