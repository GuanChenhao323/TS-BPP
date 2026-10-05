# Joint model factory and workspace configuration - 2026-10-03

## Implemented and reviewed

Modified implementation/tsbpp/structured_factory.py: build_joint_policy is a
Hydra-callable constructor for the complete existing TS model. It instantiates
one native pair encoder, wraps it with the local tokenizer, ordered structure,
evidence encoder, locator, verifier and stage-aware lookup, preserves the native
scheduler/UNet recipe, and registers executed-history features through the
existing joint policy. Runtime thresholds and loss weights are explicit inputs.
No effect reference, stage inference, confidence gate or label rule changed.

Added implementation/tsbpp/joint_configuration.py:
compose_joint_training_config copies the pinned native recipe and supplies the
existing ResumableJointTrainPolicyWorkspace, canonical data adapter, causal
providers and logical-batch microbatch settings. The native optimization,
EMA, shapes, B100 and full seven/thirteen epoch schedules remain inherited.
Native noncausal rollout/sample hooks are explicitly disabled. Checkpoint
selection uses the existing support-weighted validation route; this is a TS
configuration change, not an unchanged official-policy reproduction.

The constructor checks disjoint 20/5 counts, suite agreement, explicit providers,
positive microbatch sizes, no unchecked resume/early-stop and R1 source time.
Full source selection must still come from selection_from_snapshot and verified
manifest roles; counting declared validation UIDs alone does not establish the
actual dataset VAL set. No formal-ready certificate or separate TS launcher is
provided by this module.

Mandatory code reviewer approved these changes for focused actual tests with
no remaining HIGH/MEDIUM blocker. Tests are in
implementation/tests/test_joint_configuration.py.

## Actual verification

Three remote CPU tests passed in 3.541 seconds, exit 0:
- Both pinned native Chain and Combination configurations retain their actual
  optimization/model recipes and seven/thirteen epoch schedules.
- Actual small Hydra construction creates the complete TS model from one native
  encoder; every trainable parameter is in the native optimizer exactly once.
- Overlapping splits, omitted provider declarations, unchecked resume and native
  noncausal source time are refused.

Small construction uses the existing explicitly random native/timm test fixture.
No downloaded weights, dataset instantiation, GPU step, simulation actions or
formal training occurred. This proves engineering construction and inheritance,
not all-loss learning, calibration, physical supervision or task success.
The test source originally used policy.horizon; this was corrected to the actual
native action_horizon before tests executed. No failed model test is hidden.

See joint_configuration_evidence/tests.log and source_receipt.json.

## Source-clock preparation

The existing prepare_joint_clock_registry.py was executed in the background,
PID 4183512, against the pinned source_protocol_snapshot_20261001_v1 manifest
SHA c6886e014c3be0492382089ac45d75aacff020835265cdf24d17381ff7ad12dd.
The source scope contains both suites; the directory name is not proof that
all entries belong to Combination.

Published registry:
/data/guanchenhao/ts_bpp/audit/canonical_combination_clock_registry_20261003_v1/clock_registry.json
SHA256 26efb48d861e05b39739c7148e97d97930d0b70e1ab8f4cd1458eabd43dcda1f.
It records 11,150 bound source episodes: 8,920 TRAIN and 2,230 VAL.
The full JSON was parsed remotely after publication and the PID was absent.
The CLI printed its completed receipt. The direct detached launch did not
retain the child's exit status, so no independent exit-code claim is made.

The registry checks saved 20 Hz control clocks and source receipts. It generates
no semantic/success labels, new actions or RGB timestamp evidence. No registry
payload, dataset or weight was downloaded. The initial invocation accidentally
omitted base64 decoding and failed Python parsing before any preparation; the
corrected invocation launched the single measured clock process.

## Full real-selection configuration check remains unfinished

The first actual full-selection check used the old generic acquisition plan for
the later Chain311 source snapshot. selection_from_snapshot refused it with
Acquisition plan changed before any model/data instantiation or composition.
The actual historical Chain run preparation points to
/data/guanchenhao/ts_bpp/audit/chain311_preparation_20261001/scope_plan.json.
Combination uses the original generic plan. This is a caller input mismatch,
not evidence that source datasets drifted.

A corrected request takes each exact plan path from its own recorded preparation
and verifies its hash through the source snapshot. It has no optimizer or
workspace.run call. Its SSH request failed and returned no execution evidence;
do not claim that the corrected check executed or passed.

The original incomplete remote directory is
/data/guanchenhao/ts_bpp/audit/joint_configuration_20261003_v1.
The intended corrected directory was joint_configuration_20261003_v2;
its existence/execution was not verified after the connection failure.
The attempt to write a terminal failed receipt remotely also failed.
The captured first error is retained locally.

## SSH interruption and synchronization boundary

The three modified/new code files were successfully synchronized and remotely
tested. One earlier source-copy failure was followed by a fresh successful SSH
hostname read, and the remaining two source copies then succeeded.

Later two SSH calls returned:
FATAL ERROR: Remote side unexpectedly closed network connection

No authentication rejection was observed. No cause is inferred. All additional
remote operations stopped in accordance with the user's access-failure rule.
This new English log and local evidence are NOT server-synchronized.
Formal TS-BPP benchmark training remains unstarted.

## Remaining method decisions and resource concern

The proposed observed-window-start effect comparison reference is still pending
user approval; no pending semantics were enabled by these changes.
Qualified real effect/pair/observation-quality supervision, actual all-loss fit,
calibration, full TS configuration publication and native checkpoint rollout
evaluation remain incomplete.

The independent resource audit measured within-run TRAIN loader retention across
13 epochs and a native final checkpoint saved despite save_last_ckpt=False.
No production lifecycle fix was made. See joint_epoch_resource_lifecycle.md
and joint_epoch_resource_evidence/epoch_resources.png. Full corpus memory
exhaustion was not demonstrated.

```mermaid
flowchart LR
    R[Pinned BPP recipe] --> F[Hydra joint model factory]
    F --> V[One shared native visual backbone]
    V --> S[Prompt structure and stage-aware lookup]
    V --> E[History evidence, locator and effect verifier]
    S --> A[Native diffusion action decoder]
    E --> A
    C[Explicit source clocks and loss-only labels] --> W[Resumable joint workspace]
    A --> W
    W --> N[Native optimizer, scheduler, EMA and checkpoints]
```

## Subsequent live verification and terminal access interruption

SSH was restored at the beginning of this continuation. The previously intended
v2 composition directory was checked absent before the corrected request ran.
The real Chain311 and Combination164 configurations then composed successfully,
using each historical preparation's exact acquisition plan. Verified source
package coverage is 46 files with zero local/remote package drift.

The composed contracts contain Chain: 311 tasks, 6,220 TRAIN, 1,555 VAL, seven
epochs; Combination: 164 tasks, 3,280 TRAIN, 820 VAL, thirteen epochs. Native
model recipe, optimizer, EMA, B100, H16 and ten-dimensional actions are inherited.
No dataset, optimizer step, validation or formal training was executed by that
composition check. Observation quality, semantic effect and compatible-pair
providers remain absent. These are reviewable configurations, not full-method
readiness certificates.

Remote composition directory:
/data/guanchenhao/ts_bpp/audit/joint_configuration_20261003_v2
report.json SHA256:
d7f0ac6e47fdc3607769f00f9509fdfaad67b86f7729a6ac2a31701a9b57799a
chain_candidate.yaml SHA256:
8456b3c55070858e71f6ece156add4739ee3c7403d1bcf74de1c3f876094482b
combination_candidate.yaml SHA256:
c61ce49e0a8ff8875902f0c3b9e6215ab9f275ad092a1745100f107ed9c6c87b
executed_package.json SHA256:
f2f7af1b33ed16e46c791a728fe3309eef3d1bf08e762347203298ad5c5388f7
Compact receipts and the two configurations were copied to
joint_configuration_evidence/source_bound_candidates. No datasets or weights
were downloaded.

### Actual full workspace construction: native validation conflict

The actual native configuration contains training.max_val_steps=64. Existing
implementation/tsbpp/joint_workspace.py requires max_val_steps=None. The complete
workspace constructor therefore refused the native-limit candidate with:
ValueError: Require full native task epochs, accumulation=1, no frozen encoder or repetition.
Other inspected guards were satisfied. The previous focused tests establish
model factory construction and inheritance, but do not establish executable
full workspace configuration. Do not describe these candidates as launch-ready.
Failure evidence is in joint_configuration_constructor_20261003_v1 remotely.

A separately marked, unapproved review draft changed only max_val_steps from 64
to None for both suites. It did not run training or validation, and changed no
production source or effect-reference semantics. Its constructor passed the
validation guard and optimizer-coverage checks, then failed the diagnostic
assertion that total parameters equal 636,010,402. Terminal process exit was 1:
AssertionError: Full model differs from accepted architecture.
The v2 status.json still says constructing because the assertion preceded the
terminal receipt write; that status file is not evidence of a live process.
The terminal output is authoritative.

A possible explanation is the 276 nontrainable normalizer parameters included in
the earlier GPU total, but not loaded at this constructor stage. The accepted
GPU trainable count was 636,010,126. This explanation is UNVERIFIED: no actual
module-count measurement completed. It does not justify changing architecture
or weakening a production acceptance rule.

### Final SSH failure and synchronization boundary

The proposed v3 module-count diagnostic directory was checked absent. The final
request returned:
FATAL ERROR: Remote side unexpectedly closed network connection
No v3 constructor result was obtained. Root and agents were instructed to stop
server operations rather than retry or infer an authentication/network cause.
No formal training was started. This updated local log has NOT been synchronized
to the server following the terminal interruption.

### Recovery permission and fair-input control status

The user's latest approval is for one P recovery replicate. The previously
executed replicate consumed that scope and ended retry_grasp_controller_failed;
no successful recovery BC target and no additional collection are claimed.
See ../2026-10-02/recovery_transport_drop_recheck.md.

An independent worker is implementing the declared BPP with causal history
control, without TS stage/effect/selection heads. Review identified that a TS
retained observed attempt-reference frame can extend effective history beyond
the canonical eight anchors. Identical canonical history alone cannot support
a blanket identical-effective-input claim when that extra frame is present.
No new retained-frame access rule was invented. Local implementation/review may
continue; remote tests and synchronization stopped after the SSH failure.

## Access restored; completed parameter-count diagnosis

A fresh goal continuation successfully read the server hostname A100-server.
The v3 constructor diagnostic then ran once to terminal exit 0 in 20.796 seconds.
It measured 636,010,126 total/trainable parameters and zero normalizer parameters
before TRAIN normalizer loading. Every trainable parameter was covered exactly
once by the native optimizer. Condition width is 15,360; H16, action dimension
10 and U4 are preserved. The earlier accepted GPU model had the same trainable
count and 276 additional nontrainable parameters. The previous total-count
assertion compared different construction/normalizer-loading stages; its failure
is preserved and is not evidence of a measured trainable-count difference.
This is a parameter-count/constructor check, not parameter-by-parameter tensor
layout equivalence, learned behavior, calibration or task-success evidence.

Remote directory:
/data/guanchenhao/ts_bpp/audit/joint_configuration_constructor_20261003_v3
Compact actual receipt copied locally:
joint_configuration_evidence/full_constructor_proposal.json

The completed workspace check still used the explicitly UNAPPROVED review draft
max_val_steps=None. It ran no training, validation, simulator actions or GPU work.
No production validation rule or effect reference changed. A user question now
requests alignment of all future R1 controls on complete VAL and common checkpoint
selection; the alternative source-native64 rule is not silently accepted.
Previously completed native-limit BPP scores remain historical evidence and
cannot establish fair full-VAL checkpoint selection.

The independent history-control worker currently reports nine ASCII/LF/no-BOM,
AST-parse checks. Native CPU acceptance is not yet executed as of this entry.
Review discovered inherited set_normalizer did not clear cached prompt; the
worker is fixing that owned control code and adding a direct cache-reset test.
No TS production source changes are made by this log update.
