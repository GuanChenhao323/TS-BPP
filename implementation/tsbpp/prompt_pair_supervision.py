"""Reviewed prompt compatibility is loss-only, never a stage/actor input.

The producer must independently verify source/manifest bytes and semantic
compatibility before constructing these tensors. This module validates those
bindings against the current batch, not the scientific truth of an annotation.
Unknown role, process or current-condition compatibility has zero support.
"""
from dataclasses import dataclass, replace
import hashlib
import json
from pathlib import Path
import re

import torch
from torch import Tensor


@dataclass(frozen=True)
class PromptPairProvenance:
    prompt_uids: tuple[str, str]
    prompt_source_sha256: tuple[str, str]
    query_uids: tuple[str, ...]
    query_source_sha256: tuple[str, ...]
    manifest_sha256: str
    time_audit_sha256: str
    approval_id: str
    split: str
    label_source: str


@dataclass(frozen=True)
class TrustedPromptPair:
    provenance: PromptPairProvenance
    observation_indices: Tensor       # [U,B], exact query-source indices
    observation_times: Tensor         # [U,B], actual observed query clocks
    prompt_a_windows: Tensor          # [U,B,2], reviewed source process intervals
    prompt_b_windows: Tensor          # [U,B,2], reviewed target process intervals
    role_compatible: Tensor           # [U,B], false includes unknown
    process_compatible: Tensor        # [U,B], false includes unknown
    condition_compatible: Tensor      # [U,B], current physical condition reviewed
    confidence: Tensor                # [U,B], loss-only fixed confidence in [0,1]

    def rows(self, rows):
        p = self.provenance
        return replace(self, provenance=replace(p,
            query_uids=tuple(p.query_uids[i] for i in rows),
            query_source_sha256=tuple(p.query_source_sha256[i] for i in rows)),
            **{name: getattr(self, name)[:, rows] for name in (
                'observation_indices', 'observation_times', 'prompt_a_windows',
                'prompt_b_windows', 'role_compatible', 'process_compatible',
                'condition_compatible', 'confidence')})


@dataclass(frozen=True)
class PromptPairRequest:
    prompt_uid: str
    query_uids: tuple[str, ...]
    eligible_prompt_uids: tuple[str, ...]
    source_sha256: dict[str, str]
    observation_indices: tuple[tuple[int, ...], ...]
    observation_times: tuple[tuple[float, ...], ...]
    time_audit_sha256: str
    split: str
    label_source: str


class ReviewedPromptPairManifest:
    """Load a frozen M13.3 JSONL map; never infer compatibility from task ID.

    Each row binds two prompts, one actual query index/clock, source hashes,
    source/target process intervals, three explicit compatibility decisions,
    fixed confidence and an independently authorized review receipt. Missing
    rows remain zero-weight; no stage ID or model prediction is consulted.
    """
    def __init__(self, path, sha256, approval_id):
        self.path, self.sha256, self.approval_id = Path(path), sha256, approval_id
        if not approval_id or re.fullmatch('[0-9a-f]{64}', sha256) is None:
            raise ValueError('Pair manifest needs an approved SHA256 receipt')
        raw = self.path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha256:
            raise ValueError('Pair manifest digest mismatch')
        self.rows = [json.loads(line) for line in raw.decode('utf-8').splitlines() if line.strip()]
        required = {'schema', 'prompt_uids', 'prompt_source_sha256', 'query_uid',
            'query_source_sha256', 'observation_index', 'observation_time',
            'prompt_a_window', 'prompt_b_window', 'role_compatible', 'process_compatible',
            'condition_compatible', 'confidence', 'time_audit_sha256', 'split',
            'label_source', 'approval_id'}
        keys = set()
        for row in self.rows:
            if (set(row) != required or row['schema'] != 'tsbpp-prompt-pair-1'
                    or row['approval_id'] != approval_id
                    or len(row['prompt_uids']) != 2 or len(set(row['prompt_uids'])) != 2
                    or len(row['prompt_source_sha256']) != 2
                    or type(row['observation_index']) is not int or row['observation_index'] < 0
                    or type(row['observation_time']) not in (int, float)
                    or type(row['confidence']) not in (int, float)
                    or not 0 <= row['confidence'] <= 1
                    or row['split'] not in {'train', 'validation'}
                    or row['label_source'] not in {'weak_obs', 'privileged_offline'}):
                raise ValueError('Malformed explicit prompt-pair manifest row')
            if any(not isinstance(uid, str) or not uid for uid in (*row['prompt_uids'], row['query_uid'])):
                raise ValueError('Pair row needs explicit episode UID strings')
            for name in ('role_compatible', 'process_compatible', 'condition_compatible'):
                if type(row[name]) is not bool:
                    raise ValueError('Compatibility must be explicit bool, not task/stage IDs')
            for value in (*row['prompt_source_sha256'], row['query_source_sha256'], row['time_audit_sha256']):
                if not isinstance(value, str) or re.fullmatch('[0-9a-f]{64}', value) is None:
                    raise ValueError('Pair row source SHA256 missing')
            for name in ('prompt_a_window', 'prompt_b_window'):
                values = row[name]
                if (not isinstance(values, list) or len(values) != 2
                        or any(type(v) not in (int, float) for v in values)
                        or not torch.isfinite(torch.tensor(values, dtype=torch.float64)).all()
                        or values[1] < values[0]):
                    raise ValueError('Pair row process windows must be finite and ordered')
            if not torch.isfinite(torch.tensor(row['observation_time'], dtype=torch.float64)):
                raise ValueError('Pair row needs a finite actual query clock')
            key = (*row['prompt_uids'], row['query_uid'], row['observation_index'])
            if key in keys:
                raise ValueError('Duplicate or conflicting prompt/query pair row')
            keys.add(key)

    def __call__(self, request):
        if not isinstance(request, PromptPairRequest):
            raise TypeError('Pair provider receives only frozen source/query metadata')
        if hashlib.sha256(self.path.read_bytes()).hexdigest() != self.sha256:
            raise ValueError('Reviewed pair manifest changed')
        candidates = {}
        for row in self.rows:
            a, b = row['prompt_uids']
            if a != request.prompt_uid or b not in request.eligible_prompt_uids:
                continue
            uid = row['query_uid']
            if (row['split'] != request.split or row['label_source'] != request.label_source
                    or row['time_audit_sha256'] != request.time_audit_sha256
                    or tuple(row['prompt_source_sha256']) != (request.source_sha256[a], request.source_sha256[b])
                    or request.source_sha256.get(uid) != row['query_source_sha256']):
                raise ValueError('Manifest pair binding disagrees with current source/role/time receipt')
            candidates.setdefault(b, {})[(uid, row['observation_index'])] = row
        if not candidates:
            return None
        # Fixed deterministic selection; never choose according to model scores.
        def coverage(uid):
            rows = candidates[uid]
            return sum((q, index) in rows for step in request.observation_indices
                       for q, index in zip(request.query_uids, step))
        uid = min(candidates, key=lambda value: (-coverage(value), value))
        if not coverage(uid):
            return None
        shape = (len(request.observation_indices), len(request.query_uids))
        values = {name: torch.zeros(shape, dtype=torch.bool) for name in
                  ('role_compatible', 'process_compatible', 'condition_compatible')}
        values['confidence'] = torch.zeros(shape)
        values['prompt_a_windows'] = torch.zeros(*shape, 2, dtype=torch.float64)
        values['prompt_b_windows'] = torch.zeros(*shape, 2, dtype=torch.float64)
        for step, indices in enumerate(request.observation_indices):
            for column, (query_uid, index) in enumerate(zip(request.query_uids, indices)):
                row = candidates[uid].get((query_uid, index))
                if row is None:
                    continue
                if row['observation_time'] != request.observation_times[step][column]:
                    raise ValueError('Pair row query time differs from actual current clock')
                for name in ('role_compatible', 'process_compatible', 'condition_compatible', 'confidence'):
                    values[name][step, column] = row[name]
                values['prompt_a_windows'][step, column] = torch.tensor(row['prompt_a_window'], dtype=torch.float64)
                values['prompt_b_windows'][step, column] = torch.tensor(row['prompt_b_window'], dtype=torch.float64)
        provenance = PromptPairProvenance((request.prompt_uid, uid),
            (request.source_sha256[request.prompt_uid], request.source_sha256[uid]),
            request.query_uids, tuple(request.source_sha256[q] for q in request.query_uids),
            self.sha256, request.time_audit_sha256, self.approval_id, request.split, request.label_source)
        return TrustedPromptPair(provenance, torch.tensor(request.observation_indices, dtype=torch.long),
            torch.tensor(request.observation_times, dtype=torch.float64), **values)

    def candidate_prompt_uids(self, prompt_uid):
        """Sampling metadata only; the current batch still validates every row."""
        return tuple(sorted({row['prompt_uids'][1] for row in self.rows
                             if row['prompt_uids'][0] == prompt_uid}))

    def choose_prompt_uid(self, prompt_uid, query_indices, eligible_prompt_uids):
        """Choose by fixed reviewed coverage before batching validation queries."""
        candidates = {}
        requested = set(query_indices)
        for row in self.rows:
            a, b = row['prompt_uids']
            if a == prompt_uid and b in eligible_prompt_uids:
                candidates.setdefault(b, set()).add((row['query_uid'], row['observation_index']))
        counts = {uid: len(requested & rows) for uid, rows in candidates.items()}
        eligible = [uid for uid, count in counts.items() if count]
        return min(eligible, key=lambda uid: (-counts[uid], uid)) if eligible else None


def reviewed_pair_weights(pair, batch, encodings, *, approved_pairs, supervision_mode):
    """Return [U,B] weights only after checking the full current-source binding."""
    if not isinstance(pair, TrustedPromptPair):
        raise TypeError('Prompt compatibility requires TrustedPromptPair')
    p, steps, uids = pair.provenance, batch['steps'], tuple(batch['query_uids'])
    if not isinstance(p, PromptPairProvenance):
        raise TypeError('Prompt pair provenance must be explicit')
    if (len(p.prompt_uids) != 2 or len(set(p.prompt_uids)) != 2
            or any(uid in uids for uid in p.prompt_uids)
            or p.prompt_uids != (batch['prompt_uid'], batch['paired_prompt_uid'])
            or p.query_uids != uids or len(p.query_source_sha256) != len(uids)
            or len(p.prompt_source_sha256) != 2
            or any(not isinstance(uid, str) or not uid for uid in (*p.prompt_uids, *uids))):
        raise ValueError('Pair must bind two distinct prompts and these different-UID queries')
    hashes = (*p.prompt_source_sha256, *p.query_source_sha256,
              p.manifest_sha256, p.time_audit_sha256)
    if any(not isinstance(value, str) or re.fullmatch('[0-9a-f]{64}', value) is None for value in hashes):
        raise ValueError('Every prompt/query/pair/time source requires SHA256')
    if (not p.approval_id or approved_pairs.get(p.manifest_sha256) != p.approval_id
            or p.split not in {'train', 'validation'}
            or p.label_source != {'weak_obs': 'weak_obs',
                                  'privileged_diagnostic': 'privileged_offline'}[supervision_mode]):
        raise ValueError('Prompt pair is not approved for this W/P loss mode and role')
    source = batch['adapter_diagnostics']
    if (source['role'] not in {'train', 'val'}
            or p.split != {'train': 'train', 'val': 'validation'}[source['role']]
            or p.time_audit_sha256 != source['time_contract_sha256']
            or p.prompt_source_sha256 != (source['prompt_source_sha256'],
                                         source['paired_prompt_source_sha256'])
            or p.query_source_sha256 != tuple(source['query_source_sha256'])):
        raise ValueError('Pair source hashes, time contract or split differ from this batch')
    shape = (len(steps), len(uids))
    for name in ('role_compatible', 'process_compatible', 'condition_compatible'):
        value = getattr(pair, name)
        if not isinstance(value, Tensor) or value.dtype != torch.bool or value.shape != shape:
            raise ValueError(name + ' must be explicit bool [U,B]')
    if (not isinstance(pair.observation_indices, Tensor)
            or pair.observation_indices.dtype != torch.long or pair.observation_indices.shape != shape):
        raise ValueError('Pair query indices must be int64 [U,B]')
    for name in ('observation_times', 'confidence', 'prompt_a_windows', 'prompt_b_windows'):
        value = getattr(pair, name)
        expected = (*shape, 2) if name.endswith('windows') else shape
        if (not isinstance(value, Tensor) or not value.is_floating_point()
                or value.shape != expected or not torch.isfinite(value).all()):
            raise ValueError(name + ' must contain finite source-bound floating values')
    if ((pair.confidence < 0) | (pair.confidence > 1)).any():
        raise ValueError('Pair confidence must lie in [0,1]')
    valid = torch.stack([step.query_valid for step in steps])
    indices = torch.stack([step.observation_index for step in steps])
    times = torch.stack([step.observation_time for step in steps])
    if (not torch.equal(pair.observation_indices.to(indices.device), indices)
            or not torch.equal(pair.observation_times.to(times.device).double(), times.double())):
        raise ValueError('Pair supervision is bound to different actual query indices/clocks')
    eligible = (pair.role_compatible & pair.process_compatible & pair.condition_compatible).to(valid.device) & valid
    weights = pair.confidence.detach().to(valid.device) * eligible
    for windows, encoding in zip((pair.prompt_a_windows, pair.prompt_b_windows), encodings):
        boundaries = encoding.diagnostics['boundary_times'].detach().double()
        if boundaries.ndim != 1 or not len(boundaries) or not torch.isfinite(boundaries).all():
            raise ValueError('Each prompt needs its full real source-time extent')
        selected = windows.detach().to(weights.device).double()[weights > 0]
        if (len(selected) and ((selected[:, 1] < selected[:, 0]).any()
                or (selected[:, 0] < boundaries[0]).any()
                or (selected[:, 1] > boundaries[-1]).any())):
            raise ValueError('Reviewed pair process window escapes the complete prompt source')
    return weights
