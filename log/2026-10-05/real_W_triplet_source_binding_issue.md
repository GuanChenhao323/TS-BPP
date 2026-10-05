# Real W-CRPA triplet source-binding failure

Status: paused for user approval of an implementation correction. No model
source correction has been applied for this issue. No optimizer update occurred.

## Actual execution evidence

Base commit: 451175016b217e818f50153977c03fcb274fe006, plus the approved
ENG-20261005-CONTRACT-03 and ENG-20261005-ENTROPY-04 source repairs.
The 115 actual source-module CPU regressions passed. They did not establish
that a complete source-bound real triplet can traverse the policy forward.

The production backward_joint_logical_batch path was invoked on one actual
TRAIN query using the frozen W-CRPA configuration, same-task independent
successful prompts and the production sparse visual encoding protocol.
The process failed before producing a loss or gradients:

`ValueError: Equivalent pair must bind two prompt sources and distinct query episodes`

Execution source:
`/home/guanchenhao/TS_BPP/run_sources/ts_bpp_W_CRPA_contract_zero_20261005/implementation/tsbpp/structured_training.py:741`

Validator source:
`/home/guanchenhao/TS_BPP/run_sources/ts_bpp_W_CRPA_contract_zero_20261005/implementation/tsbpp/prompt_pair_supervision.py:450`

Raw execution log:
`/data/guanchenhao/ts_bpp/audit/contract_fix_W_CRPA_20261005/real_W_zero_update.log`

## Cause supported by the actual call path

Let A be the primary prompt, B the second prompt, C the third prompt, and Q
the distinct query episode. CanonicalJointBatchAdapter.build_batch produces
separate (A,B) and (A,C) EquivalentPromptPair records and stores B and C with
their respective source hashes. The adapter rejects duplicate prompt/query
identities before model execution.

JointStructuredDiffusionPolicy.compute_loss calls reviewed_pair_weights for the third
record with the original batch. _equivalent_pair_weights nevertheless always
expects the alternate identity and source hash of B. The valid (A,C) record is
therefore compared to (A,B) and rejected. Changing only the identity comparison
would be incomplete: the subsequent source-SHA check also always names B.

This is an implementation source-binding defect, separate from the entropy
candidate domain. It does not establish why earlier P-I training failed, and
does not show that W targets have physical effect discrimination.

## Proposed correction, not yet applied

Make the alternate prompt role explicit at the validation interface. Validate
the primary pair against A/B and their actual source hashes, and the third pair
against A/C and their actual source hashes. Retain exact query UID, query clocks,
task, split, manifest authorization and independent-source checks for both.
Do not rewrite the third prompt's identity to B, omit the third branch, use
pair-only fallback, or relax the checks. Do not change cycle/alignment formulas,
supervision, loss coefficients, thresholds or epoch/checkpoint protocol.

Focused regressions should exercise the complete third-pair policy call,
reject substituted identities/hashes for either branch, and preserve primary
pair behavior. After approval and those checks, repeat this real TRAIN backward
and VAL raw-calibration check, then continue the already planned short validation.

## Separate verification-entry correction

The first diagnostic attempt called policy(batch) directly and omitted the
existing frame_pool preencoding; this was a helper error. The helper was changed
to the unchanged production backward/evaluate_joint_logical_batch entry points.
That correction was reviewed, did not modify the model, and exposed the source
binding failure described above. Both earlier startup/helper logs are retained.

The obsolete six-GPU P-I run was terminated on explicit user instruction.
Its two existing checkpoints, configuration and logs remain intact.

## ENG-20261005-TRIPLET-05: explicit alternate prompt source binding

The user approved this implementation correction. Equivalent-pair validation
now requires the caller to identify the second (`paired`) or third (`third`)
prompt role. Expected identities and source hashes are read from the actual
batch and adapter source records, never from the pair under validation. A/B
and A/C use their respective loaded encodings and source hashes. All existing
query, task, split, clock, manifest authorization and independent-source checks
remain in force; a third prompt equal to the second is explicitly rejected.
No batch identity rewriting, pair-only fallback, network, supervision, loss,
alignment/cycle, threshold, epoch or final-EMA protocol change is included.

Actual server regression: 133 tests passed using the complete source modules,
including seven new full small-policy triplet regressions and the existing
prompt-pair suite. The valid triplet traversed the native forward/backward and
cycle loss, with gradients on all three progress encodings. Tampered identities,
hashes and actual source records were rejected by the complete policy call.
These are CPU synthetic-source integration checks, not LIBERO success evidence.
The real TRAIN backward and VAL raw-receipt checks are running separately.

Regression receipt: `/home/guanchenhao/TSBPP_contract_fixes_20261005/server_application_receipts/triplet_fix_regression_report.json`.

### Real GPU result after the triplet binding correction

The deterministically selected real TRAIN triplet passed both source checks.
It then failed at `progress_alignment.py::progress_boundary_loss` because CUDA
BF16 autocast rejects probability-domain `binary_cross_entropy`. The full loss
and backward were not produced; optimizer updates remain zero. VAL raw-receipt
validation and short training are pending. The 133 CPU regressions remain valid
within their stated scope. A proposed FP32 numerical scope preserving the
existing probability formula, target, masks, weights and denominator is recorded
in `log/2026-10-05/real_W_boundary_autocast_issue.md`; it has not been applied.
