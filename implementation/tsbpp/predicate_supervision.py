"""Loss-only P requirement supervision from restored native goal predicates.

This diagnostic ontology covers native task-goal conditions. It does not label
unobserved grasp requirements, visual observability, or complete path equivalence.
No predicate, state assignment or source identity enters actor conditioning.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .structured_supervision import PrivilegedObservationProvenance, TrustedWindowSupervision


def compile_predicate_states(times, values, known):
    """Unique monotone observed goal-condition states; ambiguous prompts mask out."""
    if (times.ndim != 1 or values.ndim != 2 or known.shape != values.shape
            or values.shape[0] != len(times) or values.dtype != np.bool_ or known.dtype != np.bool_
            or not np.isfinite(times).all() or (np.diff(times) <= 0).any()):
        raise ValueError('Require actual ordered predicate clocks and boolean condition masks')
    patterns, starts, ends = [], [], []
    for index in np.flatnonzero(known.all(-1)):
        pattern = tuple(values[index].tolist())
        if patterns and pattern == patterns[-1]:
            if index != ends[-1] + 1:
                return None
            ends[-1] = int(index)
            continue
        if pattern in patterns or (patterns and any(before and not after for before, after in zip(patterns[-1], pattern))):
            return None
        patterns.append(pattern)
        starts.append(int(index))
        ends.append(int(index))
    if len(patterns) < 2:
        return None
    windows = np.array([[times[first], times[last]] for first, last in zip(starts, ends)], dtype=np.float64)
    changed = [np.flatnonzero(np.asarray(after) & ~np.asarray(before))
               for before, after in zip(patterns[:-1], patterns[1:])]
    if any(not len(indices) for indices in changed):
        return None
    transition_windows = np.array([[windows[index, 1], windows[index + 1, 0]]
        for index in range(len(patterns) - 1)], dtype=np.float64)
    # A stable realization is first observable at the actual first-known-after
    # sample. A gap midpoint is not a physical event or a known positive region.
    positive = [(times[index], times[index]) for index in starts[1:]]
    negative = [(times[first + 1], times[last]) for first, last in zip(starts, ends)
                if last > first]
    boundaries = sorted([(left, right, 1.) for left, right in positive]
                        + [(left, right, 0.) for left, right in negative])
    return dict(patterns=patterns, windows=windows, changed=changed,
        transition_windows=transition_windows, boundary_windows=np.array([(a, b) for a, b, _ in boundaries]),
        boundary_targets=np.array([target for _, _, target in boundaries], dtype=np.float32))


def realization_since_reference(values, known, reference, current, changed):
    """A known unmet reference -> current stable support; existing support is unknown.

    Targets measure support now for a directed realization since the reference.
    They are never copied from historical 'completed once' flags. References at
    which a requirement already holds cannot certify a fresh event from two
    observed endpoints and are masked rather than assigned a fabricated negative.
    """
    if reference is None or not 0 <= reference < current < len(values):
        return 0., 0.
    if (not known[reference, changed].all() or not known[current, changed].all()
            or values[reference, changed].any()):
        return 0., 0.
    return float(values[current, changed].all()), 1.


class NativePredicateSupervision:
    def __init__(self, manifest_path, expected_sha256, *, approval_id):
        self.path = Path(manifest_path)
        raw = self.path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected_sha256:
            raise ValueError('P predicate manifest changed')
        manifest = json.loads(raw)
        if (manifest['schema'] != 'tsbpp-native-goal-predicate-P-1' or manifest['status'] != 'complete'
                or manifest['approval_id'] != approval_id or manifest['label_source'] != 'privileged_offline'
                or manifest['new_executed_actions'] != 0 or manifest['rgb_payloads_read'] is not False
                or manifest['test_sources_read'] is not False):
            raise ValueError('Require an approved complete offline TRAIN/VAL predicate source')
        rows = (self.path.parent / 'episodes.jsonl').read_bytes()
        if hashlib.sha256(rows).hexdigest() != manifest['episodes_sha256']:
            raise ValueError('P episode receipts changed')
        self.sha256, self.approval = expected_sha256, approval_id
        self.time_sha256 = manifest['time_contract_sha256']
        self.records, self.arrays, self.annotations = {}, {}, {}
        for line in rows.splitlines():
            row = json.loads(line)
            uid = row['episode_uid']
            if uid in self.records or row['role'] not in {'train', 'val'}:
                raise ValueError('Repeated P UID or disallowed source role')
            path = (self.path.parent / row['arrays_path']).resolve()
            if not path.is_relative_to(self.path.parent.resolve()):
                raise ValueError('P arrays must stay inside the source bundle')
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != row['arrays_sha256']:
                raise ValueError('P physical arrays changed')
            import io
            with np.load(io.BytesIO(data), allow_pickle=False) as stored:
                arrays = {key: stored[key].copy() for key in stored.files}
            if (set(arrays) != {'observation_index', 'observation_time', 'predicate_values', 'predicate_known'}
                    or not np.array_equal(arrays['observation_index'], np.arange(row['rows']))):
                raise ValueError('P arrays need exact original observation indices')
            annotation = compile_predicate_states(arrays['observation_time'],
                arrays['predicate_values'], arrays['predicate_known'])
            self.records[uid], self.arrays[uid], self.annotations[uid] = row, arrays, annotation
        if len(self.records) != manifest['episodes']:
            raise ValueError('P manifest episode coverage differs from actual receipts')

    def __call__(self, request):
        if request.role not in {'train', 'val'} or request.time_contract_sha256 != self.time_sha256:
            raise ValueError('P labels cannot use another clock contract or TEST queries')
        if request.prompt_uid not in self.records or any(uid not in self.records for uid in request.query_uids):
            return None
        source = self.records[request.prompt_uid]
        if any(self.records[uid]['role'] != request.role or self.records[uid]['task_uid'] != source['task_uid']
               or self.records[uid]['atoms'] != source['atoms'] for uid in (request.prompt_uid, *request.query_uids)):
            raise ValueError('P prompt/query role or native requirement bindings disagree')
        annotation = self.annotations[request.prompt_uid]
        if annotation is None:
            return None
        size, states, transitions = len(request.query_uids), len(annotation['patterns']), len(annotation['changed'])
        locator, locator_weight = torch.zeros(size, states), torch.zeros(size)
        effect, effect_weight = torch.zeros(size, transitions), torch.zeros(size, transitions)
        for row, (uid, index, reference) in enumerate(zip(request.query_uids,
                request.observation_indices, request.comparison_references)):
            arrays = self.arrays[uid]
            values, known, times = (arrays[key] for key in ('predicate_values', 'predicate_known', 'observation_time'))
            if not 0 <= index < len(times):
                continue
            if not np.isclose(times[index], request.query_windows[row][1], atol=1e-7, rtol=0):
                raise ValueError('P query index and actual scored observation clock disagree')
            pattern = tuple(values[index].tolist())
            if known[index].all() and pattern in annotation['patterns']:
                locator[row, annotation['patterns'].index(pattern)], locator_weight[row] = 1., 1.
            if reference is None:
                continue
            anchor = reference.observation_index
            if not 0 <= anchor < index or not np.isclose(times[anchor], reference.observation_time, atol=1e-7, rtol=0):
                raise ValueError('P effect label reference differs from actual sampled source observation')
            for transition, changed in enumerate(annotation['changed']):
                effect[row, transition], effect_weight[row, transition] = realization_since_reference(
                    values, known, anchor, index, changed)
        provenance = PrivilegedObservationProvenance(request.prompt_uid, request.query_uids,
            source['source_sha256'], tuple(self.records[uid]['source_sha256'] for uid in request.query_uids),
            self.sha256, request.time_contract_sha256, self.approval,
            {'train': 'train', 'val': 'validation'}[request.role], 'obs_after_action',
            physical_reference_sha256=self.sha256, annotation_protocol_sha256=self.sha256,
            diagnostic_id='native_goal_realization_since_sampled_reference')
        return TrustedWindowSupervision(provenance, torch.tensor(request.query_windows, dtype=torch.float64),
            torch.from_numpy(annotation['windows']), torch.ones(states),
            torch.from_numpy(annotation['transition_windows']), torch.ones(transitions),
            locator, locator_weight, effect, effect_weight,
            torch.from_numpy(annotation['boundary_windows']).double(),
            torch.from_numpy(annotation['boundary_targets']), torch.ones(len(annotation['boundary_targets'])),
            transition_state_pairs=torch.tensor([[index, index + 1] for index in range(transitions)]))
