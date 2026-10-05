"""VAL-only selection of existing runtime thresholds; unknown is never negative.

Calibration is conditional on actual admitted native condition/effect targets.
It does not certify micro-stage identification or unsupervised transitions.
Empty and one-class inputs remain explicitly undefined, with no invented fit.
"""
import numpy as np


PROBABILITY_GRID = (0., .1, .25, .5, .7, .85, .95, 1.)
ENTROPY_GRID = (0., .25, .5, .75, .9, 1.)


def _binary_rows(targets, weights):
    raw, weight = np.asarray(targets), np.asarray(weights, dtype=float)
    if not np.isin(raw, (0, 1)).all():
        raise ValueError('Only actual binary targets are admissible; unknown is not a class')
    y = raw.astype(bool)
    if y.ndim != 1 or weight.shape != y.shape or not np.isfinite(weight).all() or (weight < 0).any():
        raise ValueError('Require finite nonnegative actual calibration support')
    known = weight > 0
    return y[known], weight[known], known


def _operating_point(y, weight, accepted):
    positive, negative = float(weight[y].sum()), float(weight[~y].sum())
    true_positive = float(weight[y & accepted].sum())
    false_positive = float(weight[~y & accepted].sum())
    admitted = true_positive + false_positive
    return dict(youden=true_positive / positive - false_positive / negative,
        accepted_weight=admitted, precision=true_positive / admitted if admitted else None,
        positive_recall=true_positive / positive, false_positive_rate=false_positive / negative)


def fit_locator_thresholds(targets, confidence, entropy, weights):
    y, weight, known = _binary_rows(targets, weights)
    confidence, entropy = np.asarray(confidence, dtype=float), np.asarray(entropy, dtype=float)
    if confidence.shape != known.shape or entropy.shape != known.shape:
        raise ValueError('Locator scores and admitted targets differ')
    confidence, entropy = confidence[known], entropy[known]
    if (not np.isfinite(confidence).all() or not np.isfinite(entropy).all()
            or ((confidence < 0) | (confidence > 1)).any()
            or ((entropy < -1e-6) | (entropy > 1 + 1e-6)).any()):
        raise ValueError('Invalid model confidence/normalized entropy')
    result = dict(rows=len(y), compatible_rows=int(y.sum()), incompatible_rows=int((~y).sum()),
        semantics='known_native_condition_set_correctness_not_micro_stage_or_unknown_detection')
    if len(np.unique(y)) != 2:
        return dict(result, status='undefined_without_both_correctness_classes', settings=None)
    candidates = []
    for minimum in PROBABILITY_GRID:
        for maximum in ENTROPY_GRID:
            point = _operating_point(y, weight, (confidence >= minimum) & (entropy <= maximum))
            if point['accepted_weight'] > 0:
                candidates.append(dict(point, min_locator_probability=minimum, max_locator_entropy=maximum))
    if not candidates:
        return dict(result, status='undefined_without_supported_grid_point', settings=None)
    best = max(candidates, key=lambda row: (row['youden'], row['positive_recall'], row['precision']))
    return dict(result, status='defined', operating_point=best, settings={key: best[key]
        for key in ('min_locator_probability', 'max_locator_entropy')})


def fit_effect_threshold(targets, probabilities, weights):
    y, weight, known = _binary_rows(targets, weights)
    score = np.asarray(probabilities, dtype=float)
    if score.shape != known.shape:
        raise ValueError('Effect scores and admitted targets differ')
    score = score[known]
    if not np.isfinite(score).all() or ((score < 0) | (score > 1)).any():
        raise ValueError('Invalid model effect probabilities')
    result = dict(rows=len(y), positive_rows=int(y.sum()), negative_rows=int((~y).sum()))
    if len(np.unique(y)) != 2:
        return dict(result, status='undefined_without_both_effect_classes', settings=None)
    candidates = []
    for threshold in PROBABILITY_GRID:
        point = _operating_point(y, weight, score >= threshold)
        if point['accepted_weight'] > 0:
            candidates.append(dict(point, min_completion_support=threshold))
    best = max(candidates, key=lambda row: (row['youden'], row['positive_recall'], row['precision']))
    return dict(result, status='defined', operating_point=best,
                settings=dict(min_completion_support=best['min_completion_support']))


def fit_runtime_thresholds(reports):
    locator = dict(targets=[], confidence=[], entropy=[], weights=[])
    effect = dict(targets=[], probabilities=[], weights=[])
    requested = dict(query_rows=0, effect_source_pairs=0, effect_mapped_pairs=0)
    for report in reports:
        for step in report['steps']:
            requested['query_rows'] += step['valid_query_rows']
            data = step['supervision']
            requested['effect_source_pairs'] += data.get('effect_source_active_pairs', 0)
            requested['effect_mapped_pairs'] += data.get('effect_mapped_pairs', 0)
            if 'locator_calibration' in data:
                rows = data['locator_calibration']
                for destination, key in (('targets', 'condition_compatible'), ('confidence', 'max_probability'),
                                         ('entropy', 'normalized_entropy'), ('weights', 'weights')):
                    locator[destination].extend(rows[key])
            if 'admitted_effect_predictions' in data:
                for key in effect:
                    effect[key].extend(data['admitted_effect_predictions'][key])
    located = fit_locator_thresholds(**locator)
    realized = fit_effect_threshold(**effect)
    settings = {**(located['settings'] or {}), **(realized['settings'] or {})}
    return dict(status='complete' if located['settings'] and realized['settings'] else 'partially_undefined',
        locator=located, effect=realized, settings=settings, denominators=requested,
        criterion='weighted_Youden_with_nonzero_coverage; tie_by_positive_recall_then_precision',
        probability_grid=PROBABILITY_GRID, entropy_grid=ENTROPY_GRID,
        unknown_targets_are_negative=False, test_or_success_used=False,
        undefined_settings='unchanged_explicit_runtime_settings_not_a_fabricated_calibration')
