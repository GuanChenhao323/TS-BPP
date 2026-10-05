# TS-BPP native training lifecycle integration

The authorized project storage ceiling is 400,000,000,000 decimal bytes.
Storage changes and their 33 passing regressions are documented separately in
`storage_budget_400gb.md`. No full benchmark training was launched by this work.

## Executed source and preserved native behavior

The baseline server workspace, SHA256
`a876d9074a218a37408f5d9812ab2abd53aad4d50747c2f763c2af7ee0ecddf9`,
already includes native epoch-resume hooks and differs from the pristine local
BPP checkout. Its relevant source is retained in
`audit/logical_batch_gradients_20261002_v1/native_workspace_used_by_baselines.py`.
The original BPP checkout was not edited.

`implementation/tsbpp/native_training_workspace.py` is an explicit native-derived
training loop with named hooks. `joint_workspace.py` supplies causal train/val
factories, logical-batch backward, whole-validation support reduction, task
frequency reporting, per-update reports and per-epoch checkpoint/validation
disclosure. Optimizer, learning-rate scaling/schedule, clipping, complete-model
EMA, native counters, top-k/latest checkpoints and epoch-state resume retain the
native lifecycle. No runtime symbol replacement is used.

Preparation must explicitly supply the full executed TS package hash manifest
in `training_state.protocol.executed_ts_package`. Construction verifies that
receipt, and epoch-resume configuration identity binds it. Native rollout and
action-MSE readers lack TS causal histories and are explicitly refused by this
workspace; their complete TS evaluation integration is still required.

## Validation and supervision accounting

Validation preserves every native query start exactly once. This does not mean
that later U=4 history/action windows are disjoint. Distributed validation uses
the installed official Accelerate loader with `even_batches=False` and an
unwrapped policy, avoiding repeated leading batches and unequal DDP forward
collectives. A rank must receive at least one validation batch.

Shared prompt selection/boundary support is counted once per logical batch,
with equal microbatch shares of that shared objective. Query-dependent action,
locator and effect objectives retain their actual support denominators. The
currently unsupported invariance-pair objective reports zero support; this
change does not implement invariance training or change its zero loss.

Raw validation selects native checkpoints whose model weights may be complete
EMA. Both choices are persisted in `joint_epoch_metrics.jsonl`, rather than
describing raw validation as an EMA validation score.

## Verification and failed attempts

Remote `tests_v1.log` failed before testing because LIBERO had no initialized
config at import. A helper import was moved to its dataset construction site,
and isolated native test configurations were used. No import exception masking
was introduced.

`tests_v2.log`: 47 tests, one failure and two errors. The validation test exposed
repeated shared support; the tiny lifecycle fixture omitted weight decay.
`tests_v3.log`: 47 tests, two errors. The fixture installed frozen normalizer
fields before native optimizer membership validation. Its normalization now
initializes at the native lifecycle point, preserving the optimizer check.
The first separate shard test also failed due to missing LIBERO configuration;
its spawned processes now use an isolated temporary native config.

`tests_v4.log`: 48 tests passed in 98.600 seconds, exit 0. Evidence covers actual
tiny TS full three epochs versus stop-after-one/resume-two with exact model,
optimizer and EMA state equality; default native-hook model/optimizer parity;
causal/HDF5 batching and deterministic validation pairs; sparse-support and
padding objective accounting; task-frequency/epoch disclosure; executed-source
drift refusal; and actual two-rank Gloo odd-count validation coverage.

`validation_shards_v2.log`: one test passed in 16.494 seconds, exit 0. Five
validation batches are divided 3/2 without duplicates. The production validation
aggregation method, using actual Gloo sum reductions, obtains global support
15 and numerator 55 on both ranks, with the raw/EMA distinction preserved.

Remote evidence: `/data/guanchenhao/ts_bpp/audit/joint_workspace_20261002_v1`.
Independent mandatory review found no blocking issue in these changes.

## Remaining acceptance gates

Native B100 GPU memory/throughput and native full-model multi-rank gradients
remain unverified. Installed Accelerate retains prepared training loaders in
its registry across epoch rebuilds; long-run host-memory retention must be
measured. No private registry mutation was added.

Trusted W window production, actual physical effect supervision, reviewed
invariance pairs, calibrated observation-only recovery conditions, the complete
LIBERO TS execution/evaluation runner and full-suite training configuration are
still outstanding. Lifecycle regressions do not establish those scientific
requirements, task success, or benchmark readiness.
