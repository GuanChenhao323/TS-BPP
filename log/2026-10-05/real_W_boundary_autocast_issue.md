# Real W CUDA BF16 boundary-loss execution failure

Status: implementation approval requested; the proposed numerical correction
has not been applied. Optimizer updates: zero. VAL receipt validation and short
training have not run. The approved triplet source-binding correction is applied.

## Verified outcomes

All 133 actual source-module CPU regressions passed, including seven complete
small-policy triplet regressions and the previous 115 tests. The actual source-
bound real TRAIN batch then passed both primary/second and primary/third source
checks and entered JointStructuredDiffusionPolicy._progress_triplet_objective.
It failed in the first pair objective's progress_boundary_loss, before the
combined loss and backward. No claim of physical effects or training success is
made from these checks.

Actual execution log:
`/data/guanchenhao/ts_bpp/audit/contract_fix_W_CRPA_20261005/triplet_fix_real_W_zero_update.log`

Actual batch identity/source receipt:
`/data/guanchenhao/ts_bpp/runs/ts_bpp_W_CRPA_contract_zero_20261005_tripletfix/train_batch_source_receipt.json`

Execution source:
`/home/guanchenhao/TS_BPP/run_sources/ts_bpp_W_CRPA_contract_zero_20261005_tripletfix/implementation/tsbpp/progress_alignment.py:595`

Error:
`RuntimeError: torch.nn.functional.binary_cross_entropy and torch.nn.BCELoss are unsafe to autocast.`

## Cause and method boundary

The production training path retains native BF16 CUDA autocast. The existing
boundary objective aggregates per-frame boundary logits into the probability
that at least one boundary occurs in an observed action interval, using the
existing log-space noisy-OR. It then calls probability-domain binary cross
entropy while CUDA autocast remains enabled. PyTorch refuses that API under
CUDA autocast; the failure is explicit, not inferred from loss curves.

The passed CPU tests do not certify CUDA autocast execution. This failure
does not refute three-demonstration learning or establish the cause of old
P-I closed-loop failures. It also does not justify changing weak targets,
labels, weights or completion criteria.

## Proposed numerical correction, not applied

Evaluate the existing boundary probability aggregation and probability BCE in
an explicit FP32 scope with outer autocast disabled. Preserve the exact noisy-OR
formula, detached soft target, existing eps/clamp, observable interval mask,
target weights, valid denominator and zero-support behavior. Keep the native
BF16 setting for the rest of training. Do not feed per-frame logits into a
logits-domain BCE as a substitute: the current target concerns an aggregate
interval probability, not an individual frame's logit.

Focused acceptance should exercise the actual function inside CUDA BF16,
compare loss and gradients to the same existing FP32 formula, and preserve
mask/denominator behavior. Then repeat the same deterministically selected
actual TRAIN query/triplet, VAL raw receipts and previously planned short check.
No method redesign or extra training gate is proposed.

## Other retained evidence

ENG-20261005-TRIPLET-05 checks expected identities and hashes from actual batch
source records and uses explicitly declared paired/third roles. No pair record
self-certifies its expected source. The new CPU regression enters all three
pair/cycle objectives and receives gradients on all three progress encodings.
The actual GPU error occurs after those source checks, not at their old failure.

An earlier diagnostic source-record serialization failure was corrected only
by copying the known quality_known tensor to a JSON list; actual model input
was unchanged. Its raw failure log is retained separately.
