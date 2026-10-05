# Contract fix application and SSH verification

Change: ENG-20261005-CONTRACT-03.
Reviewed baseline: `451175016b217e818f50153977c03fcb274fe006`.

The user explicitly authorized replacing the existing local and server project
directories rather than using independent worktrees. Historical frozen run
sources and datasets remain outside the replacement scope.

The supplied application script initially rejected the Windows checkout because
Git returned forward slashes while pathlib represented backslashes. The user
approved comparing normalized absolute Paths. Only that root comparison changed;
the exact commit, blob, unique-anchor, clean-checkout and syntax checks remain.
The original ZIP SHA256 is
`f675eb021d0f672e22ed6e86086d235911f00f9e0448c28599519ba8417e1557`.
The approved application script SHA256 is
`3401b51be614f834710f9c58193fead452805f48bd2ee9e40d71f67fbaa9f3c6`.

Local application passed all preconditions and changed eleven reviewed files.
The six application-tool regressions passed after the approved Path change.
Local `git diff --check` passed. This is not a native model or GPU result.

The server inventory found 214 existing source/document files matching the old
published or reviewed baselines, 33 missing reviewed files, and no extra Python,
YAML or shell files in implementation/tools/configs. Two historical Markdown
files differ: root README.md and tools/libero_alignment_probe.md. Their originals
must be preserved with hashes before the authorized replacement.

An independent read-only code review found no critical/high blocker for the
approved W-CRPA route. Two boundaries remain explicit:

- Raw effect logits and calibration fitter inputs are persisted. Raw locator
  logits are not added by this package; locator probabilities, entropy, retained
  soft targets and admitted row indices are recorded instead.
- Nullable success scores must not enter legacy success-topk selection. Approved
  CRPA entry points require topk k=0 and training rollout_every=-1. This check
  does not authorize changing an old experiment's evaluation protocol.

Server application, actual module regressions, a real zero-update W batch and
checkpoint-bound VAL receipts are pending. No new optimizer update or full
training launch is claimed.

## Server baseline synchronization paused

The review baseline was imported into the existing server root, with its Git
metadata and the canonical implementation/tools/configs/main documents. The
strict clean-checkout check then found four tracked historical Markdown files
whose server contents differ from the reviewed commit:

- `log/2026-10-03/same_P_baseline_contract_audit.md`
- `research/data_plan_200gb_20260930.md`
- `research/eval_and_weak_progress_20261001.md`
- `research/source_contract_audit.md`

These originals have not been overwritten. The server patch application and
regressions have not started. The check was not bypassed. The exact head and
per-file hashes/sizes are recorded in the server delivery's
`server_baseline_receipts/pause_report.json`. The user requested pausing on new
problems, so synchronization of these four historical records requires alignment.

## Resumed after user authorization

The user authorized preserving and synchronizing the four historical documents,
and clarified that routine version/document/environment issues should be handled
autonomously. Scientific direction, method definitions and implementation logic
changes still require alignment.

The four originals were preserved under server_baseline_receipts/historical_documents.
The strict clean-checkout precondition then passed. The server application changed
the same eleven reviewed files and git diff --check passed. Historical frozen
training sources were not changed; no new optimizer update was performed.

Actual server regressions imported full source modules after removing extraction
flags. They used the original server dependency environment and CPU fixtures:

| Suite | Passed | Run | Status |
|---|---:|---:|---|
| New review contracts | 39 | 39 | passed |
| Progress alignment | 13 | 13 | passed after missing test import repair |
| Structured training | 29 | 29 | passed after test request-schema synchronization |
| Runtime calibration | 10 | 11 | failed: entropy candidate domain |
| LIBERO joint runner | - | 0 | not run after calibration failure |

Two baseline test harness defects were repaired without model/provider changes:
test_progress_alignment.py omitted the SoftAlignment import already used by its
fixture; test_structured_training.py expected a field set preceding three optional
SupervisionRequest provenance fields. The latter now checks their explicit
synthetic defaults as well. Actor order, causal-reference and gradient assertions
remain. Both changes received independent read-only code review.

Further model/GPU verification is paused for an actual calibration implementation
contract issue, documented in entropy_candidate_domain_issue.md. Runtime calibration
source and its test assertion have not been changed. A real W batch, native GPU/DDP,
checkpoint-bound VAL receipts and closed-loop results remain unverified.

## ENG-20261005-ENTROPY-04: locator calibration candidate domain

This is an approved numerical interface repair, not a method or supervision change.
`fit_locator_thresholds` retains the existing floating-point input tolerance and
all admitted raw entropy values, targets and weights. Only observed threshold
candidates outside the inclusive deployment domain [0, 1] are excluded. The
fixed grid, Youden objective, tie handling, effect fitting and deployment checks
are unchanged. A tolerated out-of-range sample remains in calibration statistics
and is evaluated by the original comparison against each legal threshold.

Actual server source-module regression: 115 tests passed, including nine new
boundary/producer-consumer regressions and complete pinned-baseline result
comparisons on legal inputs. This is CPU integration evidence; it is not GPU,
closed-loop, statistical-calibration or physical-effect validation. Real W batch
zero-update forward/backward and the previously planned short validation continue
separately. No new training prerequisite is introduced by this repair.

Receipt: `/home/guanchenhao/TSBPP_contract_fixes_20261005/server_application_receipts/real_module_regression_report.json`.


### Actual real-batch outcome after ENG-20261005-ENTROPY-04

The real W-CRPA TRAIN backward probe through the production logical-batch and
sparse visual entry failed before loss evaluation at third-prompt source binding.
`JointStructuredDiffusionPolicy.compute_loss` passes the (primary, third) pair to
`_equivalent_pair_weights`, which still checks the second-prompt UID and source
SHA. This is a separate uncorrected implementation defect. Optimizer updates: 0.
VAL raw-record verification and short training have not passed or started.
The 115 CPU regression result and entropy interface acceptance remain valid.
Execution and proposed correction scope are documented in
`log/2026-10-05/real_W_triplet_source_binding_issue.md`; model changes for this
new issue are paused pending the user's requested implementation approval.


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
