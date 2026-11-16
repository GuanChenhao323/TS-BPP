"""Freeze and test the offline window-reference candidate, without formal training.

The user is reviewing the complete historical-input design. This engineering
receipt cannot select that design, admit real labels or certify learned recovery.
"""

import sys
from pathlib import Path

import argparse
import hashlib
import json
import os
import subprocess
import time


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--bpp-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    frozen = args.output / 'executed_sources'
    files = sorted((args.root / 'implementation').rglob('*.py'))
    files += sorted((args.root / 'tools').glob('*.py'))
    receipt = {}
    for source in files:
        relative = source.relative_to(args.root)
        data = source.read_bytes()
        if data.startswith(b'\xef\xbb\xbf') or b'\r\n' in data:
            raise ValueError('Require BOM-free LF source: ' + str(relative))
        destination = frozen / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
        receipt[str(relative)] = sha(destination)
    (args.output / 'source_receipt.json').write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + '\n', encoding='ascii')
    native_revision = subprocess.check_output(
        ['git', '-C', str(args.bpp_root), 'rev-parse', 'HEAD'], text=True).strip()
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='2',
        PYTHONPATH=os.pathsep.join(str(p) for p in (
            frozen / 'implementation', frozen / 'implementation/tests', frozen / 'tools', args.bpp_root)))
    modules = ('test_training_reference', 'test_structured_training', 'test_ts_structure_pilot',
               'test_canonical_joint_batch', 'test_joint_configuration', 'test_joint_workspace',
               'test_history_matched_bpp')
    started = time.monotonic()
    with (args.output / 'tests.log').open('x', encoding='ascii') as stream:
        completed = subprocess.run([sys.executable, '-m', 'unittest', *modules],
            env=env, stdout=stream, stderr=subprocess.STDOUT, check=False)
    changed = [relative for relative, digest in receipt.items()
               if sha(frozen / relative) != digest]
    report = dict(scope='frozen CPU engineering tests of window-reference candidate',
        native_revision=native_revision, tests=modules, exit_code=completed.returncode,
        elapsed_seconds=time.monotonic() - started, frozen_source_changes=changed,
        source_receipt_sha256=sha(args.output / 'source_receipt.json'),
        tests_log_sha256=sha(args.output / 'tests.log'), cuda_used=False,
        formal_training_started=False, real_effect_labels_admitted=False,
        benchmark_success_measured=False, final_history_design_selected=False)
    (args.output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='ascii')
    (args.output / 'exit_code.txt').write_text(str(completed.returncode) + '\n', encoding='ascii')
    print(json.dumps(report, allow_nan=False))
    if changed:
        raise ValueError('Executed sources changed during verification')
    raise SystemExit(completed.returncode)


if __name__ == '__main__':
    main()
