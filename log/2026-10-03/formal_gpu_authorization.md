# Formal BPP physical-GPU authorization

The user authorized background training on all idle server GPUs. The server
has eight physical GPUs. Two mutable formal BPP preparation/validation guards
still encoded an earlier maximum of six; they now accept an explicitly supplied
integer world size from 1 through 8.

## Changed route

- `implementation/tsbpp/formal_training_protocol.py::validate_formal_training_config`
  accepts integer world sizes 1..8 and rejects booleans, floats, strings, zero,
  and values above eight.
- `tools/train_bpp_formal.py::prepare` enforces the same typed range before
  reading the data selection or publishing a new run. The previous comparison
  accepted boolean `True` as one at this early guard; that behavior is removed.
  An existing output directory remains rejected without mutation.
- The preparation command's default world size remains six. It is a default
  selection, not the authorization ceiling. Actual GPU selection must use
  current idle-device evidence and an explicit requested world size.

The pinned original BPP revision remains
`ec29e62dde999ac3423df7d99a773c1dd28b480e`. Official configuration composition,
Chain's seven epochs, Combination's thirteen epochs, optimizer parameters,
native world-size learning-rate scaling, native batch sizes, data selection,
and success semantics were not changed. At explicit world size eight, the
protocol reports nominal global batch size 800 and native scaled learning-rate
argument 0.0004 from base learning rate 0.00005. These are configuration values;
they are not measured eight-GPU runtime behavior or equal-compute claims.

## Verification

Actual remote CPU-only execution used the existing environment:
`/data/guanchenhao/envs/bpp-cu128/bin/python -B -m unittest -v`
`test_formal_training_protocol test_train_bpp_formal`.
All 11 tests passed in 11.648 seconds, exit code zero. The tests load and verify
the pinned original Hydra configuration tree, test both official suites at
world sizes 1, 6, and 8, preserve exact nominal batch/LR scaling, reject typed
authorization errors, and verify preparation failures occur before data reads
or run publication. Accepted preparation sizes reach the data validation
boundary; these tests do not prepare a complete training run.

Permanent remote evidence:
`/data/guanchenhao/ts_bpp/audit/formal_gpu_authorization_20261003_v1/` contains
`tests.log`, `exit_code.txt`, and `source_receipt.json`. The four synchronized
source/test files match their SHA-256 receipts and are ASCII with LF newlines
and no UTF-8 BOM. The raw test-log SHA-256 is
`8a337b2b104528fb2f0ae5119a125a68c46e0250e11f3c028d63de4f412f7951`.

Local Hydra is unavailable; no dependencies were installed. An initial SSH
attempt incorrectly treated the structured credential file as a plain password
and was rejected. Work stopped on that route until the root agent supplied its
verified structured-file parser, which then authenticated successfully to
`A100-server`. No credentials were printed and no remote files changed in the
failed attempt.

## Scope and preservation

This authorization-bound correction starts no training, simulation, rollout,
or download. It does not verify full-model eight-GPU training, host-memory
behavior, TS-BPP joint-loss readiness, or physical task success. Existing frozen
plans, source snapshots, configurations, receipts, and historical logs are
preserved. Mandatory independent code review approved the scoped correction
with no blocking findings after inspecting both production guards, tests,
mirrored remote test log, and matching source receipts. Review confirmed that
no additional test run was needed. Approval covers configuration authorization
only, not actual eight-GPU synchronization, memory, idle-device selection, or
training readiness.
