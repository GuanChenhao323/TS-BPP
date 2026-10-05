# CVPR research charter: effect-grounded task progress for TS-BPP

Status: active method/code audit. This document fixes the research objective; it is not an experiment result and does not authorize silent method changes.

## 1. Research target

TS-BPP extends BPP for LIBERO with one unified question:

> A behavior prompt contains both task-defining requirements and one particular successful realization. Can a policy learn task progress from realized effects, so that it keeps requirements but can replace incidental path details and re-anchor correctly after execution failure?

The two required capabilities are therefore:

1. **Requirement--realization separation.** A change in a successful prompt's replaceable motion path must not change the task requirement presented to the query policy, while target identity, required effects, required process/order and other task-defining evidence must remain available.
2. **Effect-grounded re-anchoring and recovery.** Executing an action sequence is not evidence that the task advanced. After a failed attempt, the model must use allowed observations and executed history to identify which requirement is still unsatisfied, retrieve that requirement again, and produce a correction from the actual failure state.

Primary target: improve native LIBERO-Gen Chain/Combination success over BPP and strong same-data controls. No result may be claimed from auxiliary loss alone.

## 2. Fixed conceptual model

The prompt representation remains

    S_D = [s0, g0, s1, g1, ..., sJ]

where:

- s_i is prompt-local **task-progress state evidence**, not a human-named approach/grasp/pull phase and not merely a timestamp.
- g_i is an ordered **requirement / action-effect interaction** needed to move progress from s_i toward s_(i+1). It may contain multiple ordered tokens.
- no independent residual latent is required. Replaceable realization is what the policy is allowed to regenerate from the current scene after the retained requirements stop constraining it.
- an executed motion is not a progress event. Observed effect evidence is needed to commit task progress.

P-I/P-S simulator predicates are privileged diagnostic/training labels only. They are not the final W method, do not enter inference, and cannot define all micro-stages or path equivalence.

## 3. What is and is not the scientific contribution

The contribution is not "BPP plus a locator plus a verifier plus a finite-state machine." Chunk/global attention, completion BCE, hard-concrete selection and thresholding are implementation tools.

The intended scientific mechanism is:

1. learn a prompt representation whose **retained evidence is sufficient for control and effect verification across successful realizations**;
2. compare a requirement g_i with actual causal execution evidence e_(r:t) to estimate whether it was realized;
3. use that evidence to **re-ground task progress** and bias BPP prompt lookup, without forcing the query to replay the demonstrated trajectory.

Runtime bookkeeping should be as small as possible and must not become the paper's main algorithmic novelty.

## 4. Novelty boundary from directly relevant 2025--2026 work

The paper cannot claim task-progress awareness or failure recovery in general as new. Direct neighbors already cover important parts of that space:

- **TaKSIE (WACV 2025)** uses a learned visual task-progress representation to adaptively generate manipulation subgoals.
- **ProgressVLA (2026)** explicitly estimates task progress and uses it to guide diffusion-policy actions.
- **VLAC (ICML 2026)** learns pair-wise progress differences together with action generation.
- **See, Plan, Rewind / SPR (2026)** grounds language tasks into spatial milestones, monitors predicted progress and trains an explicit rewind behavior from automatically reversed successful trajectories; it reports LIBERO recovery gains.
- **RACER (ICRA 2025)** and **EgoRecovery (2026)** demonstrate that recovery behavior and recovery data/intent are themselves substantial research directions.

Therefore TS-BPP's defensible novelty must be narrower and tied to the behavior-prompt setting:

1. a **single behavior demonstration itself** is the task descriptor, so it conflates requirements with a particular realization;
2. TS-BPP aims to learn which prompt evidence is task-defining **across successful realizations**, rather than receiving language-defined subgoals or fixed spatial milestones;
3. the same prompt-derived requirement representation is used for both action conditioning and effect verification;
4. after a failure, the method should **re-anchor to an unsatisfied prompt requirement from observed effects**, rather than always rewind to an initial pose or invoke a separately specified recovery instruction.

The experiments must directly isolate these differences. Merely adding progress heads, a failure detector, subgoal prediction, a retry gate, or extra recovery demonstrations is not a sufficient CVPR contribution.

## 5. Current code audit: already established facts

At the current repository main snapshot:

- the full-scale P-I run does **not** train requirement/path separation through L_inv: tools/train_ts_joint_fullscale.py prepares approved_prompt_pairs={}. Any structure/residual claim from that run would be unsupported.
- selection.py provides an L0-like gate and coverage regularization. Sparsity alone does not identify task necessity; the actor/effect/cross-realization training signal must supply semantics.
- recovery collection/privileged diagnostic tools exist, but prepare_privileged_recovery_pilot.py explicitly writes training_registered=False and valid_imitation_actions=0. The current normal-demo full-scale run therefore does not train a recovery actor on failed-state -> correction trajectories.
- P-I condition supervision is coarse. Several predicted latent states can share one physical condition. Low condition-consistency loss does not certify exact prompt-stage localization.
- the previous runtime calibration accepted a degenerate effect operating point with Youden=0 and FPR=1. A review branch now contains a guard that refuses non-discriminative settings; this fixes an evaluation contract error, not effect learning.
- BeliefUpdater contains uncertainty budgets, but the current LIBERO runner ends a trial whenever online inference returns no action row. Thus "uncertain" is currently converted into immediate rollout termination before the budget can collect new evidence. Correct recovery semantics require a separate method decision and cannot be repaired by changing a threshold.

## 6. Required evidence for capability A: requirement--realization separation

A publishable claim needs same-task, different-successful-realization evidence.

For LIBERO, the first controlled study should use task identities whose benchmark semantics do not prescribe a path. Construct prompt pairs A/B from independently successful demonstrations of the same task and quantify real trajectory differences. Do not label approach/grasp/pull phases manually.

Required comparisons:

- BPP with prompt A vs prompt B on the same query state;
- TS-BPP with prompt A vs prompt B on the same query state;
- BPP + same auxiliary supervision / parameter-budget control;
- TS-BPP without selector / without cross-realization constraint.

Required measurements:

- native task success;
- action/prompt-condition sensitivity when swapping A/B;
- retained-evidence overlap at the requirement/effect level;
- preservation of task-defining target/effect/order evidence;
- path-replacement success under a query scene where the demonstrated path is inconvenient or perturbed.

A gate sparsity score alone is not evidence of necessity.

## 7. Required evidence for capability B: failure re-anchoring

Normal successful demonstrations do not by themselves teach the actor what to do from arbitrary failure states. The study therefore needs explicit failure->correction trajectories or another approved source of executable corrections.

Keep three metrics separate:

1. **re-localization:** after intervention/failure, does the model select the requirement that is actually still unsatisfied?
2. **correction competence:** conditioned on the correct requirement, can the actor generate an executable correction from the failure state?
3. **final recovery success:** does closed-loop execution finish the native task?

Required controls:

- BPP trained on the same normal + recovery data;
- BPP + ordinary completion/effect auxiliary head with the same labels/history;
- TS-BPP with effect grounding disabled;
- full TS-BPP.

This prevents "more recovery data" or "one extra classifier" from being mistaken for the structured-progress contribution.

## 8. Approved experimental protocol updates (2026-10-05)

### Fixed final EMA

CVPR R1 no longer selects epochs from `unseen_test_mean_score`, validation recovery, or any TEST success metric. Chain runs all 7 epochs and Combination all 13 epochs; the only publishable model for a seed is the final-epoch EMA `latest.ckpt`. Validation remains available for loss/coverage reporting and, for the already-fixed TS model, runtime score calibration. TEST is evaluated once after the checkpoint hash is fixed.

R0 may still reproduce the original BPP checkpoint-selection protocol, but R0 and R1 results must never be mixed.

### Recovery coverage over Chain primitives

Recovery-data collection targets the major native first-requirement families rather than only grasp:

- Grasp->Place: existing continuous missed-grasp / transport-drop retry collector.
- Open: continuous under-act -> source-action retry.
- TurnOn: continuous under-act -> source-action retry.
- Touch->Place (push): continuous under-act -> source-action retry.

The replay-based protocols are necessary because BPP's native `complete_stage` implements scripted current-state completion only for grasp/place.  Open/TurnOn/Touch recovery therefore must not be described as a generic expert.  A trial is admitted to BC only when the weakened attempt truly leaves the requirement unsatisfied, retry is executed without reset, the requirement is then realized, and the full native task reaches a stable success state.

Every registered recovery suffix is query-only; it cannot become a prompt. BPP and TS-BPP controls consume the identical augmented selection.

## 9. Runtime design boundary requiring user discussion

Do not silently modify the current runtime to make rollouts move.

Open question:

- when locator/effect evidence is uncertain or inconsistent, how can the system obtain a genuinely new observation without fabricating confidence, replaying stale evidence, or using privileged truth?

A valid resolution may use a reviewed observation/hold control that consumes the native action budget, or a different non-hard-gating progress update. It must be tested in the actual LIBERO controller. Reusing the same frame, setting an arbitrary threshold, or interpreting "uncertain" as "completed" is forbidden.

## 10. Immediate engineering work that does not require a method decision

1. reject non-discriminative calibration rather than emitting a runtime threshold;
2. save raw calibration logits/labels/weights and provenance, not only aggregate operating points;
3. add gradient/activation diagnostics for the effect path on genuinely supported positive/negative batches;
4. preserve pointwise BPP-style actor training and sparse causal effect evidence;
5. audit all same-task prompt-pair/recovery data plumbing without activating unapproved labels;
6. add tests proving labels change losses but never actor inputs or predicted structure directly.

## 11. Handoff criterion before remote experiments

The code/research audit is ready for the SSH execution agent only when:

- all clear implementation bugs found in the audit have patches plus tests;
- every remaining method-level ambiguity is listed explicitly for user approval;
- an exact experiment matrix and data-collection protocol exists for both requirement-realization and failure-recovery studies;
- the main training path remains within the agreed compute envelope;
- no P/W/oracle label enters inference;
- no claim depends solely on loss decrease, nonzero gradients, or a hand-picked threshold.

The SSH agent should then run the specified tests/experiments and return raw artifacts; it must not redesign the method in response to negative results.
