# Full LIBERO TS-BPP training readiness audit

This is an evidence audit of the requested complete method, not a reduction of
its scope to the completed diagnostic. The full Chain/Combination experiment,
requirement/path controls, failure re-identification and successful recovery
remain incomplete. No new model training or rollout was performed in this audit.
Live SSH failed; the current server state and synchronization are unverified.

## What the completed diagnostic actually trained

All 100 consecutive optimizer-update records were parsed. Their SHA256 matches
the saved completion receipt. Every record reports action_fraction_without_lookup
as 1.0. The maximum and update-count statistics below describe logged nonzero
gradients; they do not prove whether AdamW decay changed a parameter.

| Module | Updates with a nonzero gradient | Trainable parameter tensors |
|---|---:|---:|
| obs_encoder.lookup | 0/100 | 108 |
| obs_encoder.verifier | 0/100 | 40 |
| obs_encoder.locator | 45/100 | 6 |
| obs_encoder.evidence_encoder | 45/100 | 44 |
| obs_encoder.history_features | 45/100 | 9 |
| obs_encoder.structure_encoder | 100/100 | 165 |
| obs_encoder.query_position | 0/100 | 1 |
| obs_encoder.attention_sink_tokens | 0/100 | 1 |
| model | 100/100 | 148 |

The shared backbone participates in both observation and prompt processing.
Nonzero gradients in shared/structural modules do not establish that the action
loss used the prompt. In this run the actor receives current tokens concatenated
with zero lookup tokens. Boundary/locator supervision can still train the
structure and evidence modules. This is valid diagnostic fitting evidence, but
not joint prompt-conditioned action learning or a requirement-separation result.

The causal source trace is concrete:

- tools/train_ts_structure_pilot.py:234-246 installs conservative uncalibrated
  thresholds and disables match/invariance losses; the quality provider is absent.
- implementation/tsbpp/canonical_joint_batch.py:97 accepts a quality provider,
  and its documented absent-provider contract is unknown quality.
- implementation/tsbpp/structured_training.py:317-388 obtains the action allow
  mask from the prediction-owned runtime and retains valid offline BC targets.
- implementation/tsbpp/structured_obs_encoder.py:291-315 gates lookup and forms
  the native current-then-lookup conditioning vector.
- implementation/tsbpp/stage_lookup.py:114-123 returns zero lookup tokens when
  there are no active rows; the decoder call at 131 is not reached for those rows.

```mermaid
flowchart LR
    A[Original TRAIN RGB and proprioception] --> B[Current encoder]
    B --> C[Native diffusion actor]
    D[Original TRAIN prompt] --> E[Learned prompt structure]
    E --> F[Boundary and locator losses]
    G[Unknown online quality] --> H[Runtime blocks prompt lookup]
    H --> I[Zero lookup tokens]
    I --> C
    E -. blocked action-gradient route .-> C
```

## Requirement-by-requirement launch status

| Required part | Current authoritative evidence | Status and next acceptance evidence |
|---|---|---|
| Native diffusion actor, scheduler, normalization and action horizon | JointStructuredDiffusionPolicy.diffusion_prediction, train_ts_structure_pilot.py:247-252, completed run receipt | Implemented and exercised in the diagnostic; full-benchmark configuration still needs an executable TS configuration |
| Shared visual backbone, local prompt tokens and learned ordered structure | structured_factory.build_structured_encoder; structure/tokenizer gradient logs | Implemented; fitting on two demos does not establish necessary-information separation |
| Causal history and contiguous U=4 | canonical_joint_batch.CanonicalJointBatchAdapter, structured_batching.collate_causal_unroll, real diagnostic | Implemented for explicit selections; complete task/epoch sampling must be connected to the workspace |
| Locator and observation evidence encoder | Nonzero gradients on 45/100 updates | Partially trained; held-out accuracy, unknown calibration and lost-prerequisite cases remain unverified |
| Attempt-bound effect verifier | structured_runtime stores the attempt reference; repaired routing probe exists; match weights and verifier gradients are zero in all 100 updates | Not trained in this pilot; directed-condition correspondence must be agreed and verified before semantic effect supervision |
| Stage-aware prompt lookup to the action decoder | StageAwarePromptLookup and native concatenation are implemented; all 100 diagnostic action updates lack lookup | Integration exists, but the required learned action route has not been exercised; need reviewed observation quality/calibration and nonzero loss-specific lookup/payload gradients without GT stages |
| Requirement/path invariance | structured_training.py:186-210 implements a shared-query/shared-noise primitive; compute_loss:451 fixes invariance to zero | Partial, optional primitive only; compatible pair sampling and its explicitly enabled joint-loss branch are absent. M11.5 makes it optional; a nonzero config weight alone does not enable it |
| Current prerequisite and rollback support | structured_inference.online_step requires causal quality/history and optional condition flags; tools have no actual condition/quality producer | Interface only; a real observation-only condition producer and independently evaluated support are missing |
| Full benchmark workspace and configuration | cross_episode_workspace.run is the R1 BPP baseline adapter; current TS tools instantiate the joint model only for diagnostic/probe execution; active TS YAML inventory is empty | Missing executable full TS workspace/configuration. Unvalidated draft request datasets under audit are not production implementations |
| EMA, scheduler, validation, resume and per-loss coverage in full TS training | Native TrainPolicyWorkspace provides these mechanisms; the P pilot explicitly reports no EMA/validation and saves model/optimizer diagnostic state | Native facilities exist, but full TS wiring, complete save/load/resume equivalence and auxiliary logging are unverified |
| LIBERO closed-loop evaluation | canonical_libero_runner.CanonicalLiberoRunner injects canonical sources into native runner.run; online_step has only test callers in current source | Missing an actual TS history/runtime/action-row execution loop; a native BPP runner hook is not evidence of TS rollout integration |
| Full success/recovery and selective invariance/sensitivity comparisons | Baseline audit exists; no full TS policy benchmark results | Missing; require matched train/eval contracts, parent-disjoint held-out cases, physical effects and final success within fixed budgets |

## Direct reuse boundary in official BPP

The official pinned TrainPolicyWorkspace calls the model for a scalar loss,
scales optimizer LR by accelerator.num_processes, advances the LR scheduler,
maintains EMA over the complete model parameters and performs validation/rollouts.
Those features should be preserved when implementing the complete TS entry point.
The batch contract, data selection, diagnostic logging and actual TS runner still
need explicit integration. Existing R1 baseline workspace wiring does not supply
that integration merely because the joint policy returns a scalar.

Primary source: [BPP pinned workspace](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/behavior_prompting/train_network/workspace/train_policy_workspace.py).
Local native source: D:/000/college/robot/idea/behavior_prompting/behavior_prompting/train_network/workspace/train_policy_workspace.py.

## What this changes about the next action

Simply extending the current two-demo run or assigning more GPUs would continue
training a blocked prompt-to-actor route. It would not address the principal
research mechanism. Preserve this checkpoint as a diagnostic; do not relabel it
as full TS training. Complete the existing intended end-to-end workspace and
observation-only runtime producers, prove active loss-specific gradient routes,
then use the matched full Chain seven-epoch and Combination thirteen-epoch
protocols. Do not initialize stages or activate lookup from simulator labels.

The effect-mapping concern is separately documented in
[effect_mapping_alignment_review.md](effect_mapping_alignment_review.md).
A concrete direction was presented to the user: establish credible directed
condition correspondence before using time overlap as a loss weight. No change
to the loss criterion, annotation semantics or inference inputs has been made.
The user's previous P authorization remains valid; it is not being re-requested.

Background training on all idle GPUs is authorized. Actual idle devices must be
verified after SSH access returns. Increasing world size changes native LR and
effective batch; record and preserve the intended comparison budget rather than
silently treating all GPU counts as equivalent. The disk budget is unchanged.

## Evidence and limitations

- [Computed evidence](../../audit/ts_p_structure_localization_seed0_20261002_v4/formal_readiness_evidence.json)
  pins losses, source hashes and every module's logged gradient count.
- [Completed diagnostic receipt](../../audit/ts_p_structure_localization_seed0_20261002_v4/completion_evidence.json).
- [Training visualization](../../audit/ts_p_structure_localization_seed0_20261002_v4/training_losses.png)
  remains a same-TRAIN fitting plot, not an accuracy plot.
- Requirements were checked against Method M11.5-M11.8 and Playbook E7.1-E7.5;
  LIBERO-only scope remains in force.
- Local Python lacks Torch and native model dependencies. No old passing test
  result is reported as a new test execution here. Local source hashes were
  compared to the saved training report; remote files were not re-observed.
- The attempted recursive bytecode-cache cleanup was rejected by automatic
  approval review with blocked by policy. No cleanup receipt or deletion is
  claimed. The four cache directories, 68 files and 732812 bytes remain present.
- This audit is English ASCII, LF and without BOM; it is not server-synchronized.
