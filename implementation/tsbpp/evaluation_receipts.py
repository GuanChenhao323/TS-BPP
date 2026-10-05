"""Evaluation bookkeeping only; no model inputs, targets or control decisions.

An unevaluated policy has no empirical rollout score. Calibration receipts save
both the flattened arrays used by the fitter and original per-source reports.
None of these diagnostics certifies physical truth of a W pseudo-target.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def not_run_calibration_metrics(calibration_status: str) -> dict:
    if not isinstance(calibration_status, str) or not calibration_status:
        raise ValueError('Calibration status must be a nonempty string')
    if calibration_status == 'deployable':
        raise ValueError('A deployable calibration is not a skipped-calibration evaluation')
    return {
        'evaluation_status': 'not_run',
        'skip_reason': 'runtime_calibration_not_deployable',
        'calibration_status': calibration_status,
        'rollout_evaluated': False,
        'evaluated_trial_count': 0,
        'success_count': None,
        'seen_train_mean_score': None,
        'seen_test_mean_score': None,
        'unseen_test_mean_score': None,
        'runtime_calibration_deployable': 0.0,
    }


def write_calibration_receipts(directory, result: dict, raw_rows: dict,
                                source_reports: list[dict]) -> dict:
    """Write finite JSON receipts after fitting; do not modify supplied objects.

    Row identities/logits are recorded only when the producer supplied them.
    In particular this does not fabricate logits by inverting rounded sigmoid
    probabilities, or invent UIDs for historical reports that lack provenance.
    """
    directory = Path(directory)
    if not isinstance(result, dict) or not isinstance(raw_rows, dict):
        raise ValueError('Calibration result and raw rows must be dictionaries')
    if not isinstance(source_reports, list) or any(not isinstance(r, dict) for r in source_reports):
        raise ValueError('Calibration source reports must be a list of dictionaries')
    if any(key not in raw_rows for key in ('locator', 'effect', 'denominators')):
        raise ValueError('Raw calibration rows must include both branches and denominators')
    raw_receipt = {
        'schema': 'tsbpp-runtime-calibration-rows-1',
        'epoch': result.get('epoch'),
        'evaluated_weights_sha256': result.get('evaluated_weights_sha256'),
        'source_role': result.get('source_role'),
        'calibration_target_source': result.get('calibration_target_source'),
        'label_source_sha256': result.get('label_source_sha256'),
        'calibration_selection': result.get('calibration_selection'),
        'raw_rows': raw_rows,
        'source_reports': source_reports,
        'source_report_count': len(source_reports),
        'provenance_policy': 'producer_fields_only_missing_fields_not_inferred',
        'physical_label_certification': False,
    }
    # Serialize both before writing either. A NaN in a raw report must fail
    # visibly, not create a valid-looking aggregate with a missing raw receipt.
    raw_bytes = (json.dumps(raw_receipt, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8')
    raw_sha = hashlib.sha256(raw_bytes).hexdigest()
    aggregate = dict(result)
    aggregate['raw_rows_receipt'] = {
        'path': 'VAL_runtime_calibration_rows.json',
        'sha256': raw_sha,
    }
    aggregate_bytes = (json.dumps(aggregate, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8')
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'VAL_runtime_calibration_rows.json').write_bytes(raw_bytes)
    (directory / 'VAL_runtime_calibration.json').write_bytes(aggregate_bytes)
    return aggregate['raw_rows_receipt']
