"""P-I admission, oracle-time shortcut baselines and held-out diagnostics.

Episode end clocks are future information for a query. Time baselines use them
only as offline confounding controls, never as model or deployment inputs.
"""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_root), str(_root / "implementation")]

import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score

from tsbpp.training_reference import sample_past_reference
from tsbpp.instantaneous_condition_events import instantaneous_realization


def require_zero_acceptance(paths, ontology_sha):
    if len(paths) != 2:
        raise ValueError('P-I needs the two actual fixed-batch acceptance reports')
    accepted = []
    for path in paths:
        report = json.loads(Path(path).read_text())
        if (report['status'] != 'forward_backward_complete' or report['optimizer_steps'] != 0
                or report['condition_event_manifest_sha256'] != ontology_sha
                or report['parameter_count'] != 636010402):
            raise ValueError('P-I acceptance report does not describe the exact full zero-update model')
        training = report['training_report']
        first = training['steps'][0]['supervision']
        if (first['P_diagnostic'] != 'P-I' or first['state_anchor_physical_available'][-1]
                or first['per_condition_compatible_state_counts'][1] < 1
                or first['event_candidate_count_distribution'] != [1]
                or training['losses']['match'] <= 0):
            raise ValueError('P-I exact support, unknown endpoint or unique crossing acceptance failed')
        g = first['event_mapped_transition_indices'][0]
        if g < 0 or first['transition_action_support_counts'][g] < 1:
            raise ValueError('P-I mapped event has no actual action support')
        window, bracket = first['prediction_transition_windows'][g], first['raw_event_intervals'][0]
        if window[0] > bracket[0] + 1e-7 or window[1] < bracket[1] - 1e-7:
            raise ValueError('P-I mapped interaction does not contain the whole actual flip bracket')
        admitted = first['admitted_effect_predictions']
        if set(admitted['targets']) != {0., 1.} or sum(admitted['weights']) <= 0:
            raise ValueError('P-I zero batch must admit both actual positive and negative effects')
        for name in ('obs_encoder.verifier', 'obs_encoder.evidence_encoder'):
            group = report['gradient_groups'][name]
            if not group['finite'] or group['nonzero'] < 1:
                raise ValueError('P-I actual admitted supervision has no finite required gradient')
        accepted.append(dict(path=str(path), prompt_uid=report['prompt_uid'],
            match_loss=training['losses']['match'], mapped_g=g,
            verifier=report['gradient_groups']['obs_encoder.verifier']))
    if {row['prompt_uid'].rsplit('::', 1)[-1] for row in accepted} != {'demo_39', 'demo_48'}:
        raise ValueError('P-I acceptance must use both specified fixed real prompts')
    return accepted


def pair_facts(adapter, labels, uid, start):
    _, clock, _ = adapter._clock(uid)
    episode = adapter.replay.causal_contract.episodes[uid]
    current = int(episode.obs_source_index[start])
    source = labels.source.arrays[uid]
    reference = sample_past_reference(uid, current, clock['obs_time'], clock['manual_reset'])
    annotation = labels.annotations[uid]
    if annotation['status'] != 'supported' or len(annotation['anchors']) != 1:
        raise ValueError('The P-I drawer diagnostic requires one supported native event')
    before = annotation['patterns'][annotation['before'][0]]
    after = annotation['patterns'][annotation['after'][0]]
    target, weight = instantaneous_realization(source['predicate_values'], reference, current, before, after)
    if not weight:
        return None
    end = float(clock['obs_time'][-1])
    return dict(uid=uid, start=int(start), reference_index=int(reference), current_index=current,
        target=int(target), effect_features=[float(clock['obs_time'][current] / end),
                                           float(clock['obs_time'][reference] / end)],
        current_fraction=float(clock['obs_time'][current] / end))


def sampled_pairs(adapter, labels, uids):
    pools = [[], []]
    for uid in uids:
        source = labels.source.arrays[uid]
        episode = adapter.replay.causal_contract.episodes[uid]
        for start, raw_index in enumerate(episode.obs_source_index):
            if raw_index >= len(source['observation_time']):
                continue
            facts = pair_facts(adapter, labels, uid, start)
            if facts is not None:
                pools[facts['target']].append((uid, start))
    if any(not pool for pool in pools):
        raise ValueError('P-I real sampled references need both actual effect classes')
    return pools


def prompt_pool(labels, uids):
    return [uid for uid in uids if labels.annotations[uid]['status'] == 'supported'
            and len(labels.annotations[uid]['anchors']) == 1]


def fit_time_baselines(adapter, labels, uids, pools):
    features, targets = [], []
    for uid in uids:
        _, clock, _ = adapter._clock(uid)
        source = labels.source.arrays[uid]
        features.extend((source['observation_time'] / clock['obs_time'][-1])[:, None].tolist())
        targets.extend(source['predicate_values'].all(-1).astype(int).tolist())
    occupancy = LogisticRegression(class_weight='balanced', random_state=0).fit(features, targets)
    effect_rows = [pair_facts(adapter, labels, uid, start) for pool in pools for uid, start in pool]
    effect = LogisticRegression(class_weight='balanced', random_state=0).fit(
        [row['effect_features'] for row in effect_rows], [row['target'] for row in effect_rows])
    return occupancy, effect


def binary_metrics(targets, probabilities, weights=None):
    y, score = np.asarray(targets), np.asarray(probabilities, dtype=float)
    w = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=float)
    if y.shape != score.shape or y.shape != w.shape or not np.isfinite(score).all() or not np.isfinite(w).all():
        raise ValueError('Require finite shape-matched actual diagnostic predictions')
    if len(y) == 0 or len(np.unique(y)) != 2:
        return dict(status='undefined_without_both_classes', rows=len(y), AUROC=None, AUPRC=None)
    return dict(status='defined', rows=len(y), positive_rows=int((y == 1).sum()),
        negative_rows=int((y == 0).sum()), positive_weight=float(w[y == 1].sum()),
        negative_weight=float(w[y == 0].sum()), AUROC=float(roc_auc_score(y, score, sample_weight=w)),
        AUPRC=float(average_precision_score(y, score, sample_weight=w)))


def heldout_diagnostics(results, adapter, labels, baselines):
    occupancy, effect = baselines
    y, model_scores, time_scores, weights, masses, time_masses = [], [], [], [], [], []
    requested, admitted = len(results), 0
    for result in results:
        report = result['report']['steps'][0]
        sup = report['supervision']
        current = int(report['query_observation_indices'][0])
        reference = report['comparison_references'][0]
        uid = result['query_uid']
        _, clock, _ = adapter._clock(uid)
        end = float(clock['obs_time'][-1])
        fraction = float(report['query_observation_times'][0] / end)
        anchors = np.asarray(sup['prediction_state_anchor_times'])
        query_probability = occupancy.predict_proba([[fraction]])[0, 1]
        state_probability = occupancy.predict_proba((anchors / anchors[-1])[:, None])[:, 1]
        similarity = query_probability * state_probability + (1 - query_probability) * (1 - state_probability)
        similarity *= np.asarray(sup['prediction_state_valid'], dtype=bool)
        if similarity.sum() <= 0:
            raise ValueError('Actual valid prompt states have no time-baseline probability mass')
        condition = np.asarray(sup['query_condition_mask'][0], dtype=bool)
        allowed = (np.asarray(sup['state_compatible_conditions']) & condition[None]).any(-1)
        if report['supervision_weight_sums']['locator'] > 0:
            masses.append(float(sup['locator_compatible_probability_mass'][0]))
            time_masses.append(float(similarity[allowed].sum() / similarity.sum()))
        predictions = sup['admitted_effect_predictions']
        rows = [i for i, row in enumerate(predictions['query_rows']) if row == 0]
        if len(rows) > 1:
            raise ValueError('One native event should not give multiple admitted first-query predictions')
        if not rows:
            continue
        i = rows[0]
        if reference is None:
            raise ValueError('Admitted P-I effect requires an actual past reference')
        target = int(predictions['targets'][i])
        if target != result['target']:
            raise ValueError('First-query actual loss target differs from the sampled evaluation class')
        admitted += 1
        y.append(target); model_scores.append(predictions['probabilities'][i])
        time_scores.append(float(effect.predict_proba([[fraction, reference['observation_time'] / end]])[0, 1]))
        weights.append(result['population_weight'])
    return dict(effect_denominator=dict(requested_first_queries=requested, admitted_first_queries=admitted,
        admission_coverage=admitted / requested if requested else None),
        native_effect_realization_balanced=binary_metrics(y, model_scores),
        native_effect_realization_natural_class_reweighted_admitted=binary_metrics(y, model_scores, weights),
        time_only_effect_balanced=binary_metrics(y, time_scores),
        time_only_effect_natural_class_reweighted_admitted=binary_metrics(y, time_scores, weights),
        native_condition_compatible_mass=dict(rows=len(masses), mean=float(np.mean(masses)) if masses else None),
        time_only_locator_compatible_mass=dict(rows=len(time_masses), mean=float(np.mean(time_masses)) if time_masses else None),
        baseline_semantics='TRAIN-fitted oracle episode-time control; future query end is not a policy input',
        evaluation_scope='deterministic stratified subset; metrics conditional on first-query loss admission',
        class_reweighting='Nclass/nselected adjusts class prevalence only; not a probability sample or admission correction',
        wrong_requirement_discrimination='unverified_single_native_requirement')


def contrast_summary(reports):
    rows = []
    for item in reports:
        predictions = item['report']['steps'][0]['supervision']['admitted_effect_predictions']
        by_row = {row: (g, target, score) for row, g, target, score in zip(predictions['query_rows'],
            predictions['transition_indices'], predictions['targets'], predictions['probabilities'])}
        if 0 not in by_row or 1 not in by_row:
            rows.append(dict(query_uid=item['query_uid'], status='unadmitted'))
            continue
        before, after = by_row[0], by_row[1]
        if before[0] != after[0] or before[1] != 0 or after[1] != 1:
            raise ValueError('Same-g contrast must have the same predicted g and actual before/after targets')
        rows.append(dict(query_uid=item['query_uid'], prompt_uid=item['prompt_uid'], status='admitted',
            predicted_g=before[0], before_probability=before[2], after_probability=after[2],
            delta=after[2] - before[2], after_greater=after[2] > before[2]))
    valid = [row for row in rows if row['status'] == 'admitted']
    return dict(requested=len(rows), admitted=len(valid),
        after_greater_count=sum(row['after_greater'] for row in valid),
        mean_delta=float(np.mean([row['delta'] for row in valid])) if valid else None,
        history_reference_control='same query episode; independently sampled real causal references retained',
        rows=rows)
