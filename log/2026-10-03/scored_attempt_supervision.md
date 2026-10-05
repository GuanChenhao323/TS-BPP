# Scored attempt identity and effect-training gate audit

## Completed change

The post-actor loss request now identifies the actual observed attempt reference
used by effect scoring. `canonical_joint_batch.py::ScoredAttemptReference` carries
source observation index, actual clock and model-owned attempt ID.
`SupervisionRequest.attempt_references` requires an explicit entry for every row;
None means no attempt reference existed at scoring. Dataset-time requests supply
None because the model has not run. No stage label or physical target is added.

`structured_training.py::_training_step_scores` snapshots the reference before
history append, scoring and runtime advancement. Its primary snapshot is sent
only to the dynamic P provider after actor forward. Alternate-prompt references
remain separate. Invalid query rows have no reference. Thus initialization or
completion cannot retroactively replace the reference for already computed
effect logits. The provider must not infer attempt identity from the oldest
history token; those clocks can differ.

Four files changed: the two production modules above and
`implementation/tests/test_structured_training.py` plus
`implementation/tests/test_ts_structure_pilot.py`. The existing P pilot retains
empty effect targets. No deployment gate, forward supervision, target rule,
collection controller or optimizer schedule was changed. The independent
review found no remaining HIGH/MEDIUM findings in this bounded interface.

## Actual tests and visualization

Remote audit root:
`/data/guanchenhao/ts_bpp/audit/scored_attempt_supervision_20261003_v1`.

`tests_v3.log` reports 66 tests passed in 110.384 seconds, terminal exit 0.
This includes native small-model training, paired whole/microbatch gradients,
original P pilot labels and canonical HDF5/task/validation batching. Regression
cases cover initial scoring with no reference before initialization, distinct
references for the same query/history in two runtimes, invalid rows, malformed
identities and unknown quality preserving soft BC but no attempt reference.

Earlier failed evidence remains explicit:

- `tests_v1.log`: 65 tests, two incorrect new test expectations confused action
  index 5 with observation index 4. Production returned the correct observation
  namespace. The expectations were corrected; production was not changed.
- `tests_v2.log`: 63 tests, 26 import/fixture errors because the frozen source
  omitted actual tool dependencies. The source package was completed in a new
  v3 directory, preserving v2. No implementation fallback was added.

`executed_sources_v3/` freezes 77 small files: all 74 TS/test Python dependencies
plus `train_ts_structure_pilot.py`, `check_native_policy.py` and
`causal_time_sidecar.py`. Source receipt SHA256:
`90b87ae23088422236c0221bf351c854112c00af7f0e88cbf377caf1641216de`.
Native BPP commit is `ec29e62dde999ac3423df7d99a773c1dd28b480e`.
All 77 frozen files were hash-checked after execution. The four changed live
remote and local files match the receipt. No source changed during v3 execution.
Native missing-path/Open3D warnings are retained; no native simulator/assets
acceptance is inferred from CPU fixtures.

`visual_v3/receipt.json` SHA256:
`bbb71766f6b5ad94f9501040867a0ace9d9ced5236e0ba9cc4dd866c0ae598e0`.
`visual_v3/scored_attempt_trace.png` SHA256:
`fa3d0bfdd6c6ec989da9d4e03ef4c1959f8f0af39cc368ffc6a40b55ab1b84ae`.
The actual small-model renderer ran from frozen sources, terminal exit 0, CPU
only, no labels, no backward or optimizer updates. With synthetic accepted
quality, reference-row counts were [0,2,2,2]; with unknown-quality sentinels they
were [0,0,0,0]. Both retained soft actor lookup. The plot was visually inspected.
This is engineering evidence, not visual observability or robot-success evidence.

Small receipts, the passing test log and plot are copied locally into
`log/2026-10-03/scored_attempt_evidence/`. No HDF5 data or model weights were
downloaded. The frozen dependency sources are reproducibility evidence, not
temporary training inputs.

## Verified current configuration concern

`configuration_gate_witness.json` reads the actual current pilot trainer AST
and the previous completed soft-stage pilot report. Its SHA256 is
`175aa3f41f49c2b048b695cacf967e0940d71322eb10df8db55e315dec3b3147`.
Trainer SHA256 is
`84fdff44e42a99a260aec92056a908d63bbf39c52c2bd0de04e1d6069b82cc6e`,
exactly equal to the previous run's recorded trainer bytes.

The current diagnostic explicitly supplies no quality provider and keeps unknown
quality. Its runtime requires min_quality=1, min_locator_probability=1,
max_locator_entropy=0 and min_completion_support=1. It was deliberately
conservative and reports effects_trained=false/runtime_calibrated=false.
`belief.py::BeliefUpdater.initialize` cannot commit a location when quality or
history is unknown. `structured_runtime.py::StructuredRuntime.step` establishes
its reference only after a committed state. The executable synthetic trace
isolates the quality/history gate with permissive locator thresholds; it is not
a complete replay of every actual pilot threshold.

Consequently, the current pipeline cannot qualify strict attempt-bound effect
supervision simply by adding physical labels: an effect scorer may have no
attempt reference at all. Approved soft-stage BC bypasses deployment confidence
for imitation conditioning, but does not bypass reference creation. The issue
is not proof that the original images are unobservable, nor that original BPP
cannot learn without P. It is a missing training contract for this explicit
effect module. No effect target is enabled as a workaround.

## Read-only physical-window availability

`physical_window_availability.json` SHA256:
`ca4419f7ce6adfe8e6458bc9ad3bdf90b74dc0dce603cb3ad2e797ca23bcab10`.
The pinned eight-original-episode bundle manifest, all eight reports and all
their output hashes were rechecked. With a hypothetical first-query comparison
anchor, U=4 and stride 12, each episode has 12 starts whose anchor is known
current-hold positive and known stable-goal negative, with a subsequent query
stable-goal positive. There are 96 overlapping candidates across eight distinct
TRAIN source episodes, all from one cream-cheese task. These are not 96
independent trials, admitted labels or recovery-success examples.

This audit does not select training batches, validate native sampler eligibility,
certify RGB observability, validate cross-prompt semantic compatibility or assign
the candidate anchor as the model's current attempt. It establishes that these
physical-condition windows exist before changing any training rule. No new
simulation actions or physical labels were generated.

## Direction requiring user alignment

The user requested discussion before serious method changes. Two concrete paths
remain:

1. Separate the offline effect comparison reference from deployment acceptance
   gates. Use an actually observed start of the sampled contiguous window,
   retain model-predicted stages and loss-only physical labels, and supervise
   only qualified directed before/after conditions. Deployment keeps confidence
   and quality acceptance. This extends the earlier soft-stage training decision;
   the exact reference/update/reset contract must be reviewed before enabling it.
2. Retain shared deployment gates for reference creation, and first complete
   observation-quality annotation/calibration plus a staged bootstrap protocol.
   This delays effect supervision; physical targets cannot stand in for visible
   quality or initialization confidence.

Neither change is approved or implemented in this report. This is a training
semantics decision, not a reason to reduce the full method or substitute another
baseline. The existing formal TS run remains unstarted. Complete real pair/effect
qualification, 8-16-episode all-loss fit, full-model paired bf16/DDP/memory checks,
calibration and native closed-loop evaluation remain open.

Live GPU observation at this turn found GPU 0-3 idle and GPU 4-7 occupied by
PIDs 3546609-3546612. Those GPU processes were not touched. All work in this
report used CPU. Storage authorization remains 400000000000 decimal bytes.

## Authorized local cache cleanup

Four local source bytecode directories were inspected before removal:
`implementation/tests/__pycache__`, `implementation/tsbpp/__pycache__`,
`implementation/tsbpp/vendor/vggt_layers/__pycache__` and `tools/__pycache__`.
They contained only 74 regenerable .pyc files, totaling 803387 bytes. Resolved
absolute paths were checked to remain under the named TS_BPP root, with no
directory reparse points or unexpected content. An initial recursive removal
command was rejected by automatic policy before execution. A narrower native
PowerShell command removed only individually verified bytecode files and then
their empty directories, and verified all four directories absent. No source,
receipt, data or weight file was removed.

The method-direction question has been sent to the user and remains pending.
An independent full-model paired GPU engineering acceptance job is assigned to
`/root/paired_full_gpu_acceptance`; assignment is not proof of launch or measured
acceptance. It owns new diagnostic tools only and cannot change the pending
effect-supervision rule. Current formal TS benchmark training remains unstarted.
