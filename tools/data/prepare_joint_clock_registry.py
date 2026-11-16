"""Publish only control-clock receipts for a complete pinned TRAIN-file contract."""

# Support direct execution from any working directory.
import sys
from pathlib import Path
if __package__ in (None, ""):
    _root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(_root), str(_root / "implementation")]

import argparse
import hashlib
import json

from tsbpp.causal_replay import CausalReplayContract
from tsbpp.canonical_clock_registry import build_clock_registry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sidecar', type=Path, required=True)
    parser.add_argument('--sidecar-sha256', required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise ValueError('Require a new clock registry output file')
    contract = CausalReplayContract(args.sidecar, expected_sha256=args.sidecar_sha256)
    registry = build_clock_registry(contract)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='ascii', newline='\n') as stream:
        stream.write(json.dumps(registry, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(path=str(args.out), sha256=hashlib.sha256(args.out.read_bytes()).hexdigest(),
        episode_count=registry['episode_count'], role_counts=registry['role_counts'],
        semantic_labels_generated=False, timing_scope=registry['timing_scope'])), flush=True)


if __name__ == '__main__':
    main()
