"""Approved P-v2 loss provider over immutable restored original predicate data."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .predicate_supervision import NativePredicateSupervision, realization_since_reference
from .condition_event_supervision import (PredicateConditionEventSupervisionV2,
    compile_predicate_condition_events_v2)
from .structured_supervision import PrivilegedObservationProvenance


class NativeConditionEventSupervision:
    def __init__(self, manifest_path, expected_sha256, *, approval_id):
        self.path = Path(manifest_path)
        raw = self.path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected_sha256:
            raise ValueError('P-v2 ontology manifest changed')
        manifest = json.loads(raw)
        if (manifest['schema'] != 'tsbpp-native-condition-event-P-2' or manifest['status'] != 'complete'
                or manifest['approval_id'] != approval_id
                or manifest['boundary_semantics'] != 'positive_event_anchors_only'
                or manifest['latent_stage_labels'] is not False):
            raise ValueError('Require the approved loss-only native condition/event P-v2 ontology')
        self.source = NativePredicateSupervision(manifest['source_predicate_manifest'],
            manifest['source_predicate_sha256'], approval_id=approval_id)
        self.sha256, self.approval = expected_sha256, approval_id
        self.annotations = {uid: compile_predicate_condition_events_v2(arrays['observation_time'],
            arrays['predicate_values'], arrays['predicate_known']) for uid, arrays in self.source.arrays.items()}

    def __call__(self, request):
        if request.role not in {'train', 'val'} or request.time_contract_sha256 != self.source.time_sha256:
            raise ValueError('P-v2 labels require the actual TRAIN/VAL source clock contract')
        records = self.source.records
        if request.prompt_uid not in records or any(uid not in records for uid in request.query_uids):
            return None
        source = records[request.prompt_uid]
        for uid in (request.prompt_uid, *request.query_uids):
            if (records[uid]['role'] != request.role or records[uid]['task_uid'] != source['task_uid']
                    or records[uid]['atoms'] != source['atoms']):
                raise ValueError('P-v2 condition/event facts differ in role or requirements')
        annotation = self.annotations[request.prompt_uid]
        if annotation['status'] != 'supported':
            return None
        patterns = annotation['patterns']
        count, events = len(request.query_uids), len(annotation['anchors'])
        query_mask = torch.zeros(count, len(patterns), dtype=torch.bool)
        query_weight = torch.zeros(count)
        effects, effect_weight = torch.zeros(count, events), torch.zeros(count, events)
        for row, (uid, index, reference) in enumerate(zip(request.query_uids,
                request.observation_indices, request.comparison_references)):
            arrays = self.source.arrays[uid]
            times, values, known = (arrays[key] for key in ('observation_time', 'predicate_values', 'predicate_known'))
            if not 0 <= index < len(times):
                continue
            if not np.isclose(times[index], request.query_windows[row][1], atol=1e-7, rtol=0):
                raise ValueError('P-v2 query index and actual scored clock disagree')
            if known[index].any():
                allowed = ((patterns == values[index]) | ~known[index]).all(-1)
                query_mask[row] = torch.from_numpy(allowed)
                query_weight[row] = float(allowed.any())
            if reference is None:
                continue
            anchor = reference.observation_index
            if not 0 <= anchor < index or not np.isclose(times[anchor], reference.observation_time, atol=1e-7, rtol=0):
                raise ValueError('P-v2 effect reference differs from the actual sampled past observation')
            for event, changed in enumerate(annotation['changed']):
                effects[row, event], effect_weight[row, event] = realization_since_reference(
                    values, known, anchor, index, np.flatnonzero(changed))
        provenance = PrivilegedObservationProvenance(request.prompt_uid, request.query_uids,
            source['source_sha256'], tuple(records[uid]['source_sha256'] for uid in request.query_uids),
            self.sha256, request.time_contract_sha256, self.approval,
            {'train': 'train', 'val': 'validation'}[request.role], 'obs_after_action',
            physical_reference_sha256=self.source.sha256, annotation_protocol_sha256=self.sha256,
            diagnostic_id='native_condition_event_Pv2_sampled_past_reference')
        tensor = lambda key: torch.from_numpy(annotation[key].copy())
        return PredicateConditionEventSupervisionV2(provenance,
            torch.tensor(request.query_windows, dtype=torch.float64), tensor('patterns'), tensor('segments'),
            tensor('ids'), tensor('before'), tensor('after'), tensor('intervals'), tensor('anchors'),
            tensor('changed'), query_mask, query_weight, effects, effect_weight, annotation['physical_support_end'])
