# Current handoff status and next method decision

Updated: 2026-10-03. Scope: LIBERO only. This is the current status summary;
older readiness reports remain historical evidence, not current launch receipts.

## One authorized P recovery collection

The authorized fixed-condition replicate has already completed. It used TRAIN
demo_44 of the cream-cheese native On task, seed 7, the fixed offset and action
budget, native BPP controllers and at most one retry. Do not collect again under
this authorization.

Terminal supervisor receipt:
/data/guanchenhao/ts_bpp/audit/recovery_transport_drop_recheck_20261002_v1/launch_result.json
SHA256 d09b611106d3be07f76ec52155c542c4f1dc3f1d8a7fef8c674d370045ecbed9.
Collector manifest SHA256:
24a830b0aab820cc5f71b1dd6e9f7dd39489700635d53e0c5886c8b32a7cf422.

There were 453 controls and 454 observations. Transport loss was detected in
observations 241-250; the single native grasp retry failed. Final outcome:
retry_grasp_controller_failed. There was no native task success and no reset.
The same fixed initial realization is a replicate, not another independent
condition. All failures are retained. Its imitation admission remains false;
it cannot become a successful correction demonstration merely by relabeling.
The completed receipt supersedes the retained historical running.json.

See log/2026-10-02/recovery_transport_drop_recheck.md.

## Completed training engineering evidence

The complete 636,010,402-parameter model has completed the longest-prompt,
paired-lookup single-GPU stress check and a two-rank native Accelerator/NCCL
update. Two-rank trainable gradients, updated parameters and complete EMA
receipts agree. Per-rank peak allocation was 37,857,021,952 bytes (35.26 GiB).
This validates that engineering update route; it is not a formal epoch run,
all-loss semantic learning or held-out success.

See log/2026-10-03/paired_full_gpu_acceptance.md and
log/2026-10-03/joint_ddp_acceptance.md.

The actual two-rank U=4 batch contains 12,800 action-target positions but only
4,430 unique episode/action identities. A same-anchor U=1 counterfactual has
3,200 positions and 2,372 unique identities. That counterfactual was not trained.
Identical demonstration files do not equalize history information, target
exposure or supervision. Preserve TS temporal functionality and implement
declared matched controls rather than hiding these differences.

See log/2026-10-03/matched_supervision_budget.md.

## Combination readiness boundary

All 174 planned files and 4,600 selected episode identities passed the bounded
numeric/schema/source-clock audit: 3,280 TRAIN, 820 VAL and 500 TEST.
The pinned upstream publishes 164 TRAIN tasks, while native definitions contain
183. The additional 19 definitions have no published HDF5 in that revision.
This is complete published-source coverage, not all native-defined coverage.

The global LIBERO dataset root points to absent Combination directories.
The historical formal R1 evaluator explicitly bound the canonical data root;
its exact stored metrics are 303/500. This belongs to the BPP R1 baseline,
not TS-BPP. The current generic route cannot inherit that readiness.

See log/2026-10-03/combination_data_readiness.md.

## Required next method decision

Formal TS Chain seven-epoch and Combination thirteen-epoch runs are unstarted.
The active effect branch cannot establish a comparison reference while its
training runtime requires deployment-quality/locator acceptance and quality
remains unknown. Approved soft actor lookup does not create that reference.
Physical before/after evidence is available in the separate P diagnostic;
it does not certify RGB quality or supply model stages.

The concrete proposed direction, still pending user decision, is:
use the actual observed first query of a contiguous training window as its
offline effect comparison reference; preserve model-predicted stages, causal
history, explicit reset boundaries and qualified directed before/after loss
targets. Physical labels remain loss-only. Inference retains its confidence
and quality acceptance and actual attempt reference rules.

The alternative is to retain shared reference gates and first complete
observation-quality annotation/calibration plus bootstrap training. No reference
change, privileged inference input or false quality label has been enabled.

See log/2026-10-03/scored_attempt_supervision.md. The user required discussion
before serious method changes; elapsed time is not approval.

## Other remaining full-method acceptance work

Real compatible prompt pairs and observation-only quality/current-condition
supervision are not certified by synthetic engineering pairs or simulator
states. Complete actual all-loss fitting, effect/locator calibration, explicit
formal TS configs, native closed-loop checkpoint evaluation and matched
information/supervision controls remain necessary before scientific claims.

The separate thirteen-epoch small CPU lifecycle audit is complete. Its original
strict Adam-counter assertion failed; that failure remains preserved. Corrected
analysis confirms 39 global optimizer/EMA updates and proper scheduler/validation
lifecycle. Actual prepared TRAIN loaders were retained from one to thirteen during
the run and released after cleanup. This is measured within-run retention, not
proven corpus-scale exhaustion. Native final saving produced a checkpoint despite
save_last_ckpt=False, under its explicit final-epoch override. No lifecycle source
fix was made and no optimizer epochs were repeated. See joint_epoch_resource_lifecycle.md.

## Current access and scope

SSH was verified healthy on this turn. GPUs 0-3 were idle; GPUs 4-7 were occupied
and were not touched. Authorized TS storage ceiling is 400,000,000,000 decimal
bytes. Only compact evidence and source/log files were synchronized; no new
dataset or weight downloads, recovery interventions or benchmark rollouts were
performed by this handoff check.

## Verified subsequent engineering results and pending validation alignment

The source-bound complete TS configurations composed from fresh verified snapshots:
Chain311: 6,220 TRAIN, 1,555 VAL, seven epochs; Combination164: 3,280 TRAIN,
820 VAL, thirteen epochs. Native model recipe, optimizer, EMA and shapes are
inherited. Semantic quality/effect/pair providers are still absent. These are
reviewable configurations, not readiness or full-method training certificates.

The native cap64 candidate is refused by the existing joint workspace, which
requires max_val_steps=None. A separately marked unapproved full-VAL review draft
completed full CPU workspace/optimizer construction: 636,010,126 trainable/total
parameters before normalizer statistics were loaded, with complete unique native
optimizer membership. The earlier GPU total included 276 nontrainable parameters;
its trainable count is the same. The failed total-count assertion is preserved.
No workspace.run, data/validation execution, gradient update or formal training
was performed by that constructor. See joint_configuration.md and
joint_configuration_evidence/full_constructor_proposal.json.

A user question requests alignment of future R1 controls on complete VAL/common
checkpoint selection. The existing native-limit BPP scores remain historical.
The source-native max_val_steps64 branch selects up to 1,024 query rows at
val batch16 using seed0 before Accelerate; it is not a separate runtime cap of
64 batches on every rank. This validation change is unapproved. No production
source or formal configuration was silently altered.

The independent bpp_history_matched control's eleven actual native/timm/diffusion
CPU tests passed after a real optimizer-generator exhaustion error was fixed and
reviewed. V1 failed; V2 passed, and both immutable receipts remain available. Tests
use tiny random CPU models and U4/H8. Nine source/test files and the English log
were synchronized with matching hashes. This proves those engineering interfaces,
not full-size H16 epochs, GPU/DDP operation, native LIBERO success or all-effective
input fairness. See history_matched_bpp.md and history_matched_bpp_evidence.

TS append_runtime_history may include an older retained observed attempt frame
outside the control's canonical sampled history. That broader input-equivalence
claim remains explicitly unverified. No new baseline frame-retention semantics
or TS reference policy was invented. Constructor-only full-size control acceptance
has been assigned as the remaining independent engineering task; assignment is
not evidence that its process launched or completed.

The two outstanding method decisions remain the offline effect-comparison
reference and the common validation rule. Their questions have no human answer
as of this entry. Automatic continuation and elapsed time are not approval.
Formal TS-BPP Chain/Combination training is still unstarted; neither the goal nor
any scientific performance claim is marked achieved.

## Newly verified checkpoint-metric difference

Source: implementation/tsbpp/joint_workspace.py, aggregate_validation_losses,
lines170-189. TS val_loss is the weighted sum of separately support-normalized
action/match/boundary/locator/selection/invariance components. The new ordinary
history control's workspace.aggregate_validation_losses returns support-weighted
BC loss only. Both configuration composers currently name the checkpoint monitor
val_loss. A common field name and common VAL extent therefore do not establish
identical numerical selection criteria.

This is not evidence of TEST leakage or automatically invalid comparison:
choosing each model by its declared validation objective is a possible protocol.
It must be disclosed accurately. The current proposed full-VAL question alone
does not resolve whether selection should use each model's own objective or a
common prediction criterion.

Recommended review direction, UNAPPROVED: use the common action epsilon-denoising
MSE over the same admitted physical target positions for future matched R1
checkpoint ranking, while reporting all auxiliary validation components separately.
Keep every approved auxiliary training loss active; choosing a common checkpoint
metric does not remove those training objectives. Preserve the native raw-weight
validation and EMA checkpoint weight distinction unless separately changed.
The exact common query/prompt/validity/exposure and randomness contract must be
fixed across declared controls; previously retained native-limit checkpoints are
historical evidence and cannot be assumed retroactively selected by this rule.

No metric, validation range, EMA rule or production source was modified. Full-size
constructor-only control proof remains independent of this scientific decision.

## Completed full-size ordinary-history control construction

Actual history_control_full_constructor_20261003_v3 terminal process exit0:
both Chain311 and Combination164 configurations independently constructed their
full-size CPU control draft workspace/factory. Each measured 535,984,530 total
and trainable parameters before TRAIN normalizer statistics, including native
pair235,649,544, native decoder283,196,298 and history extras17,138,688.
Original optimizer groups/options were unchanged and every trainable parameter
was included exactly once; initial EMA copies were exactly equal and finite,
with zero updates. Native condition width15,360, H16, action10 and U4, and the
native decoder parameter shapes were checked. Sources and cached pretrain were
unchanged. Audit duration65.723s; launcher duration78.775s.

Native64 production construction was actually refused. Only the separately named
UNAPPROVED None validation drafts completed constructor checks; no actor forward,
dataset creation, workspace.run, validation, training update, GPU action or policy
checkpoint occurred. V1 failed before model construction by comparing file-byte
and semantic-JSON digest identities incorrectly. V2 failed evidence serialization
of native ListConfig optimizer betas after partial Chain checks. Both failures
remain immutable; corrections only changed the audit receipt comparisons/JSON
serialization, not optimizer behavior or scientific policy.

The measured ordinary-history control has 100,025,596 fewer trainable parameters
than the full TS factory636,010,126. It is an input/exposure control within its
stated sampled-history scope, not a demonstrated capacity-matched baseline.
The declared capacity/context ablations remain open; adding inactive parameters
would not establish equal effective capacity or isolate the mechanism.

See history_matched_bpp.md and its full-size constructor evidence. This completes
the bounded full-size constructor task only. The pending effect-reference,
validation extent/metric and additional retained-frame input-scope decisions are
unchanged. Formal TS training, learned recovery and necessity/path separation
remain unproven. The goal is active and incomplete.

## Blocked audit: pending human method decisions

Previous goal turn classification: progress. The full-size control constructor
completed and a genuine checkpoint-criterion difference was established. The
same unresolved effect-reference/common-validation decision has persisted through
at least three consecutive goal turns while independent engineering was completed.

Current authoritative revalidation: all assigned agents are completed; the v3
remote terminal receipt is exit0, report SHA
e4138f9d5ead7bac2f367acd37cdd2961d2721d34b7f5bd7ce6aff4522397530.
Its explicit flags are training_started=false, workspace_run_called=false,
validation_performed=false, actor_forward=false and formal_ready=false. The
bounded process-name check found none of the owned pilot/constructor/DDP/paired
inspection tools running. This is not a claim about unrelated user workloads.
SSH succeeded. Current local and remote joint_workspace.py SHA
4c2874a08bc936e4ee4415c41b3338a3b80ed2af1a66208b8f556ccb96a77dfc,
and structured_runtime.py SHA
2c9b7b2cee4eef3e2dde1a77e276ec935281d6389d48c4cce37c51c8e6ff86e0
match exactly. No new human decision on the pending questions is present.

There is no next necessary authorised training step without resolving the current
reference/supervision contract and the common validation/selection protocol.
Testing a differently scoped control again would not settle retained-reference
input fairness or qualify unknown semantic labels. No new P recovery collection
is authorised by the consumed one-replicate permission. Do not create more
engineering jobs merely to avoid the real method decision or label BC-only
training as the complete TS method.

Blocked audit threshold is satisfied. The goal remains incomplete; the next
control action is to mark it blocked waiting for human input, not complete or
paused. Requested decisions already have concrete source evidence and review
drafts: observed contiguous-window start as offline effect reference, deployment
gates retained; full common VAL and either shared action-error ranking or explicitly
declared own-objective ranking. No proposed rule was enabled by this audit.

## Latest correction and verified progress, 2026-10-03

The preceding blocked section is historical. The user resumed work and selected
maximum unseen_test_mean_score, with native training settings inherited without
repeated questions. Native validation limits also apply. This configuration
alignment does not constrain the new-module history/effect design.

The universal window-first-frame recommendation has been withdrawn as a formal
method rule. State readout and directed effect readout have different semantic
responsibilities; sampled boundaries cannot be assumed to be attempt starts.
No replacement history design or formal TS run has been activated.

See history_alignment_and_checkpoint_audit.md for 85 passing frozen CPU tests,
the synthetic best-score EMA selection witness, and the actual eight-episode
history audit/visual. All 96 complete candidate windows are native-eligible and
already holding at their starts; 104 additional masked-tail windows have the
same property. They remain overlapping candidates without admitted labels.

Scheduled real TS evaluation and source-bound unseen behavior prompts remain
unintegrated. Historical BPP val_loss runs must not be described as native
maximum-unseen-score selected runs. Complete all-loss supervision and final
method training/evaluation remain open. The goal is active and incomplete.
