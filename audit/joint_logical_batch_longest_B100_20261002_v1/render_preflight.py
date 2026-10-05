"""Render verified engineering memory/time evidence; no benchmark claim."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root = Path('/data/guanchenhao/ts_bpp/audit/joint_logical_batch_longest_B100_20261002_v1')
report_path = root / 'results/report.json'
step_path = root / 'results/steps.jsonl'
report = json.loads(report_path.read_text())
rows = [json.loads(line) for line in step_path.read_text().splitlines()]
if (root.joinpath('exit_code.txt').read_text().strip() != '0'
        or report['status'] != 'passed_native_size_engineering'
        or report['optimizer_steps'] != 2 or report['ema_steps'] != 2
        or len(rows) != 2 or report['batch_size'] != 100):
    raise ValueError('Require the actual completed B100 two-step engineering run')
figure, axes = plt.subplots(1, 2, figsize=(10.5, 4.5))
x = np.arange(len(rows))
for offset, key, title in ((-.24, 'allocated_bytes', 'Allocator allocated peak'),
                           (0., 'reserved_bytes', 'Allocator reserved peak')):
    axes[0].bar(x + offset, [row[key] / 2**30 for row in rows], width=.23, label=title)
axes[0].bar(x + .24, [row['nvml_current']['memory_used_mib'] / 1024 for row in rows],
            width=.23, label='NVML current after step')
axes[0].axhline(80., color='black', linestyle='--', linewidth=1, label='Nominal A100 80 GiB reference')
axes[0].set_ylim(0, 90)
axes[0].set_ylabel('GiB')
axes[0].legend(fontsize=7, loc='upper left')
axes[0].set_title('Memory: complete model, Adam and EMA')
seconds = [row['seconds'] for row in rows]
axes[1].bar(x, seconds, color='#398c87', width=.55)
for index, value in enumerate(seconds):
    axes[1].text(index, value + .5, f'{value:.2f}s', ha='center')
axes[1].set_ylim(0, max(seconds) * 1.2)
axes[1].set_ylabel('Seconds per logical B100 update')
microbatch = report['microbatch_size']
microbatch_count = (report['batch_size'] + microbatch - 1) // microbatch
axes[1].set_title(f"{microbatch_count} microbatches of {microbatch} queries; U={report['batch']['unroll']}")
for axis in axes:
    axis.set_xticks(x, ['Update 1', 'Update 2'])
    axis.grid(axis='y', alpha=.2)
    axis.set_axisbelow(True)
figure.suptitle('TS-BPP real TRAIN history: single-GPU engineering check')
episode_count = len({report['batch']['prompt_uid']} | {
    item['episode_uid'] for item in report['batch']['query_starts']})
figure.text(.5, .01, f"{episode_count} reviewed episodes; prompt = {report['batch']['prompt_source_length']} rows. "
            f"{report['batch']['valid_action_targets']} valid action targets/update.\n"
            'Maximum TRAIN prompt of pinned Chain contract; no effect/locator/invariance labels or held-out success.',
            ha='center', fontsize=8)
figure.tight_layout(rect=(0, .10, 1, .95))
figure.savefig(root / 'memory_time.png', dpi=160)
plt.close(figure)
summary = dict(report_sha256=hashlib.sha256(report_path.read_bytes()).hexdigest(),
    renderer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    steps_sha256=hashlib.sha256(step_path.read_bytes()).hexdigest(),
    png_sha256=hashlib.sha256((root / 'memory_time.png').read_bytes()).hexdigest(),
    steps=rows, prompt_length=report['batch']['prompt_source_length'], formal_ready=False)
(root / 'result_summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n', encoding='ascii')
print(json.dumps({key: value for key, value in summary.items() if key != 'steps'}))
