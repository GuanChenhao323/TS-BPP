"""Create a distinct approved P-I ontology; never rewrite the stable source bundle."""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_root), str(_root / "implementation")]

import argparse
from datetime import datetime, timezone
import hashlib
import json

import numpy as np

from tsbpp.predicate_supervision import NativePredicateSupervision
from tsbpp.instantaneous_condition_events import compile_instantaneous_events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-manifest', required=True, type=Path)
    parser.add_argument('--source-sha256', required=True)
    parser.add_argument('--approval-evidence-sha256', required=True)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    source = NativePredicateSupervision(args.source_manifest, args.source_sha256,
        approval_id='A03-user-20261002-P-diagnostic')
    if len(args.approval_evidence_sha256) != 64 or any(c not in '0123456789abcdef' for c in args.approval_evidence_sha256):
        raise ValueError('Require the actual user approval evidence digest')
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for uid, arrays in source.arrays.items():
        annotation = compile_instantaneous_events(arrays['observation_time'],
            arrays['predicate_values'], arrays['predicate_known'])
        row = dict(episode_uid=uid, role=source.records[uid]['role'], status=annotation['status'],
            available_physical_rows=len(arrays['observation_time']),
            persistence_known_rows=int(arrays['predicate_known'].all(-1).sum()))
        if annotation['status'] == 'supported':
            row.update(raw_event_intervals=annotation['intervals'].tolist(),
                raw_first_true_times=annotation['anchors'].tolist(),
                stable_confirm_times=[float(t) if np.isfinite(t) else None for t in annotation['stable_confirm_time']],
                stable_delays=[float(t) if np.isfinite(t) else None for t in annotation['stable_delay']])
        rows.append(row)
    receipt = args.output / 'coverage.json'
    receipt.write_text(json.dumps(rows, indent=2, allow_nan=False) + '\n', encoding='ascii')
    manifest = dict(schema='tsbpp-native-instantaneous-condition-event-P-I-1', status='complete',
        P_diagnostic='P-I', approval_id='A04-user-20261003-P-I',
        approval_evidence_sha256=args.approval_evidence_sha256,
        source_predicate_manifest=str(args.source_manifest), source_predicate_sha256=args.source_sha256,
        source_approval_id=source.approval, source_bundle_modified=False,
        state_semantics='exact_anchor_native_occupancy',
        event_semantics='raw_native_flip_bracket_containment',
        effect_semantics='instantaneous_realization_since_reference',
        stability_semantics='separate_persistence_diagnostic_not_physical_availability',
        latent_stage_labels=False, new_actions=0, inference_predicate_inputs=False,
        coverage_sha256=hashlib.sha256(receipt.read_bytes()).hexdigest(),
        created_utc=datetime.now(timezone.utc).isoformat())
    path = args.output / 'manifest.json'
    path.write_text(json.dumps(manifest, indent=2) + '\n', encoding='ascii')
    print(json.dumps(dict(output=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                         source_unchanged=True, diagnostic='P-I')), flush=True)


if __name__ == '__main__':
    main()
