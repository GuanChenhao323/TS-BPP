"""VAL-only calibration candidates with explicit deployment admissibility.

Unknown targets are never converted to negatives. A threshold search result is
not automatically a deployable runtime contract: if the admitted validation
scores do not have positive discrimination, this module returns no runtime
settings rather than turning a degenerate operating point into a hard gate.

This calibration is still conditional on the currently admitted P/W samples. It
does not certify micro-stage identification, recovery competence, or
generalization outside that admitted support.
"""
import numpy as np


PROBABILITY_GRID = (0., .1, .25, .5, .7, .85, .95, 1.)
ENTROPY_GRID = (0., .25, .5, .75, .9, 1.)
_DISCRIMINATION_EPS = 1e-12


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
    if positive <= 0 or negative <= 0:
        raise ValueError('Operating points require positive support from both classes')
    true_positive = float(weight[y & accepted].sum())
    false_positive = float(weight[~y & accepted].sum())
    admitted = true_positive + false_positive
    return dict(youden=true_positive / positive - false_positive / negative,
        accepted_weight=admitted, precision=true_positive / admitted if admitted else None,
        positive_recall=true_positive / positive, false_positive_rate=false_positive / negative)


def _finalize(result, candidates, setting_keys, *, undefined_status):
    """Return the best diagnostic candidate, but only deploy a discriminative one.

    A non-positive Youden score means the selected decision rule is no better
    than an always-positive/always-negative endpoint on the admitted validation
    support. We retain the operating point for diagnosis and deliberately emit
    no runtime settings. This is a deployment-admissibility guard, not a new
    completion threshold.
    """
    if not candidates:
        return dict(result, status=undefined_status, operating_point=None, settings=None)
    best = max(candidates, key=lambda row: (row['youden'], row['positive_recall'],
                                            -row['false_positive_rate'],
                                            -float('inf') if row['precision'] is None else row['precision']))
    if best['youden'] <= _DISCRIMINATION_EPS:
        return dict(result, status='non_discriminative_on_admitted_validation',
                    operating_point=best, settings=None)
    return dict(result, status='defined_discriminative', operating_point=best,
                settings={key: best[key] for key in setting_keys})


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
        return dict(result, status='undefined_without_both_correctness_classes',
                    operating_point=None, settings=None)
    candidates = []
    minimums = sorted(set(PROBABILITY_GRID) | set(float(value) for value in confidence))
    # Input tolerance permits roundoff; deployed thresholds still belong to [0,1].
    # Filter candidates only: every admitted row retains its original score/weight.
    maximums = sorted(set(ENTROPY_GRID) | {
        float(value) for value in entropy if 0.0 <= float(value) <= 1.0
    })
    for minimum in minimums:
        for maximum in maximums:
            point = _operating_point(y, weight, (confidence >= minimum) & (entropy <= maximum))
            if point['accepted_weight'] > 0:
                candidates.append(dict(point, min_locator_probability=float(minimum),
                                       max_locator_entropy=float(maximum)))
    result['candidate_probability_count'] = len(minimums)
    result['candidate_entropy_count'] = len(maximums)
    return _finalize(result, candidates,
        ('min_locator_probability', 'max_locator_entropy'),
        undefined_status='undefined_without_supported_grid_point')


def fit_effect_threshold(targets, probabilities, weights):
    y, weight, known = _binary_rows(targets, weights)
    score = np.asarray(probabilities, dtype=float)
    if score.shape != known.shape:
        raise ValueError('Effect scores and admitted targets differ')
    score = score[known]
    if not np.isfinite(score).all() or ((score < 0) | (score > 1)).any():
        raise ValueError('Invalid model effect probabilities')
    result = dict(rows=len(y), positive_rows=int(y.sum()), negative_rows=int((~y).sum()),
                  score_min=float(score.min()) if len(score) else None,
                  score_max=float(score.max()) if len(score) else None,
                  unique_score_count=int(len(np.unique(score))))
    if len(np.unique(y)) != 2:
        return dict(result, status='undefined_without_both_effect_classes',
                    operating_point=None, settings=None)
    candidates = []
    # Include observed scores as candidate decision boundaries. The fixed grid
    # remains in the audit for backwards comparability, but a coarse grid can no
    # longer hide real rank separation between adjacent probabilities.
    thresholds = sorted(set(PROBABILITY_GRID) | set(float(value) for value in score))
    for threshold in thresholds:
        point = _operating_point(y, weight, score >= threshold)
        if point['accepted_weight'] > 0:
            candidates.append(dict(point, min_completion_support=float(threshold)))
    result['candidate_threshold_count'] = len(thresholds)
    return _finalize(result, candidates, ('min_completion_support',),
                     undefined_status='undefined_without_supported_threshold')


def collect_runtime_calibration_rows(reports):
    """Collect the exact admitted calibration rows before fitting thresholds.

    This output is diagnostic provenance only. It deliberately preserves the
    model scores, labels and weights used by the fitter so a later audit can
    distinguish score collapse, coarse-grid artifacts and support filtering.
    It never enters a model forward pass.
    """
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
                for destination, key in (('targets', 'condition_compatible'),
                                         ('confidence', 'max_probability'),
                                         ('entropy', 'normalized_entropy'),
                                         ('weights', 'weights')):
                    locator[destination].extend(rows[key])
            if 'admitted_effect_predictions' in data:
                for key in effect:
                    effect[key].extend(data['admitted_effect_predictions'][key])
    return dict(locator=locator, effect=effect, denominators=requested)


def fit_runtime_thresholds(reports):
    rows = collect_runtime_calibration_rows(reports)
    located = fit_locator_thresholds(**rows['locator'])
    realized = fit_effect_threshold(**rows['effect'])
    deployable = located['settings'] is not None and realized['settings'] is not None
    settings = ({**located['settings'], **realized['settings']} if deployable else None)
    return dict(status='deployable' if deployable else 'not_deployable',
        locator=located, effect=realized, settings=settings, denominators=rows['denominators'],
        criterion=('weighted_Youden candidate search; deployment requires strictly positive '
                   'discrimination for both locator admission and effect completion'),
        probability_grid=PROBABILITY_GRID, entropy_grid=ENTROPY_GRID,
        unknown_targets_are_negative=False, test_or_success_used=False,
        undefined_settings='no runtime thresholds emitted when calibration is undefined or non-discriminative')
