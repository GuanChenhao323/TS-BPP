"""Compare recorded action-route gradients, not robot accuracy or success."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

base = Path('/data/guanchenhao/ts_bpp')
out = base / 'audit/soft_stage_training_20261002_v1'
identities = ['ts_p_structure_localization_seed0_20261002_v4',
              'ts_p_soft_stage_prompt_action_seed0_20261002_v1']
expected = ['3a63c1f445df067e9a16a042bb8bf07c9a65b6f6589dccc30b8329c371a1145c',
            '2b835729dd473394e6b8c43b2dd60aa66288e26123c9bf7db2963576e9975c45']
rows, reports = [], []
for identity, digest in zip(identities, expected):
    root = base / 'runs' / identity
    path = root / 'losses.jsonl'
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError('Recorded gradient evidence changed')
    values = [json.loads(line) for line in path.read_text().splitlines()]
    report = json.loads((root / 'report.json').read_text())
    if (report['status'] != 'completed_diagnostic' or report['optimizer_steps'] != 100
            or [value['optimizer_step'] for value in values] != list(range(1, 101))):
        raise ValueError('Require two completed 100-update diagnostics')
    rows.append(values)
    reports.append(report)
for key in ('inputs', 'normalizer_sha256', 'seed', 'original_action_horizon',
            'query_stride', 'unroll_steps', 'model_parameter_count', 'supervision_mode'):
    if reports[0][key] != reports[1][key]:
        raise ValueError('Diagnostic source or budget differs: ' + key)
for old, new in zip(*rows):
    if any(old[key] != new[key] for key in ('prompt_uid', 'query_uid', 'query_start')):
        raise ValueError('Query sampling differs between diagnostics')
groups = ['obs_encoder.lookup', 'obs_encoder.query_position', 'obs_encoder.attention_sink_tokens']
counts = [[sum(row['gradient_groups'][group]['nonzero'] > 0 for row in values)
           for group in groups] for values in rows]
used = [[1. - row['action_fraction_without_lookup'] for row in values] for values in rows]
figure, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
labels = ['Shared hard admission', 'Predicted soft training']
colors = ['#829ab1', '#2a9d8f']
for values, label, color in zip(used, labels, colors):
    axes[0].plot(range(1, 101), values, label=label, color=color)
axes[0].set_ylim(-.05, 1.05)
axes[0].set_xlabel('Optimizer update')
axes[0].set_ylabel('Action targets with prompt lookup (fraction)')
axes[0].legend()
for offset, values, label, color in zip((-.18, .18), counts, labels, colors):
    axes[1].bar([index + offset for index in range(3)], values, width=.36,
                label=label, color=color)
axes[1].set_xticks(range(3), ['Lookup', 'Query position', 'Attention sinks'])
axes[1].set_ylim(0, 110)
axes[1].set_ylabel('Updates with nonzero parameter gradients / 100')
for axis in axes:
    axis.grid(axis='y', alpha=.2)
figure.suptitle('Recorded prompt/action learning route; no accuracy or task-success claim')
figure.savefig(out / 'prompt_action_route_comparison.png', dpi=160)
plt.close(figure)
receipt = dict(scope='Same-TRAIN gradient coverage, not loss-specific whole-model attribution or robot success',
               runs=identities, losses_sha256=expected, gradient_groups=groups,
               nonzero_gradient_updates=counts, lookup_fraction_ranges=[[min(v), max(v)] for v in used],
               matched_source_budget_and_query_starts=True,
               source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               plot_sha256=hashlib.sha256((out / 'prompt_action_route_comparison.png').read_bytes()).hexdigest())
(out / 'prompt_route_comparison.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt), flush=True)
