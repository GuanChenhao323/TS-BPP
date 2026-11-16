"""Plot actual selected source evidence from a zero-update P diagnostic."""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_root), str(_root / "implementation")]

import argparse
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from tools.checks.check_native_predicate_batch import sha
from tsbpp.native_condition_events import NativeConditionEventSupervision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reports', nargs='+', type=Path, required=True)
    parser.add_argument('--ontology', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    labels = NativeConditionEventSupervision(args.ontology, sha(args.ontology),
        approval_id='A03-user-20261002-P-diagnostic')
    fig, axes = plt.subplots(1, len(args.reports), figsize=(8 * len(args.reports), 7), squeeze=False)
    colors = ('#2778b7', '#199654')
    for axis, path in zip(axes[0], args.reports):
        report = json.loads(path.read_text())
        if (report['optimizer_steps'] != 0 or report['status'] != 'forward_backward_complete'
                or report['condition_event_manifest_sha256'] != labels.sha256
                or report['predicate_manifest_sha256'] != labels.source.sha256):
            raise ValueError('Zero-update evidence plot requires the exact approved condition/predicate source')
        row = report['training_report']['steps'][0]['supervision']
        annotation = labels.annotations[report['prompt_uid']]
        if len(annotation['patterns']) != 2:
            raise ValueError('This focused evidence plot requires exactly two supported conditions')
        transitions = row['prediction_transition_windows']
        anchors = [transitions[0][0]] + [pair[1] for pair in transitions]
        for state, frames in enumerate(row['state_evidence_reuse']['selected_source_frames']):
            times = sorted({time for _, time in frames})
            for time in times:
                condition = next((int(condition) for segment, condition in zip(
                    annotation['segments'], annotation['ids']) if segment[0] - 1e-7 <= time <= segment[1] + 1e-7), None)
                axis.scatter(time, state, color='#999999' if condition is None else colors[condition], s=45)
            axis.scatter(anchors[state], state, marker='|', color='black', s=100)
            if len(times) > 1:
                axis.plot([min(times), max(times)], [state, state], color='#cccccc', zorder=0)
        for anchor in annotation['anchors']:
            axis.axvline(anchor, color='#199654', linestyle='--', alpha=.6)
        axis.invert_yaxis()
        axis.set_xlabel('Actual source observation time (seconds)')
        axis.set_ylabel('Predicted state index')
        axis.set_title(report['prompt_uid'].split('::')[-1] + '\ncompatible conditions=' +
            str(row['per_condition_compatible_state_counts']) + '; crossing=' +
            str(row['event_candidate_count_distribution']))
        axis.grid(alpha=.15)
    axes[0, 0].legend(handles=[Line2D([], [], color=color, marker='o', linestyle='', label=label)
        for color, label in [('#2778b7', 'Known before'), ('#199654', 'Known after'), ('#999999', 'Unknown')]])
    fig.suptitle('Actual evidence readout; zero optimizer updates; no task-success claim')
    fig.tight_layout()
    fig.savefig(args.output, dpi=140)
    plt.close(fig)


if __name__ == '__main__':
    main()
