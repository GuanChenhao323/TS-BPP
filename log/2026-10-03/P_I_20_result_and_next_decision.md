# P-I independent diagnostic: completed bounded run

## Decision and scope

Approval A04-user-20261003-P-I is bound to the pasted approval attachment SHA256 cd144a4a5c1afe67f6918895015f5cc965ac3a95126eb28029198d2162f30e49.
The old stable P-v2 diagnostic is retained as P-S. P-I is separate, not an overwritten interpretation of its failed results.

State representations retain multiple frames. Native condition targets use exact restored physical anchor instants only. No nearest state, interpolation, carry-forward or terminal fill is admitted. Events use complete raw false-to-true brackets, model-predicted before/after anchor conditions, unique containment and actual action support. Effect targets use the full native before/after condition pattern at an independently sampled real causal reference and current observation. Missing truth and already-satisfied references have zero weight. Ten-frame persistence is separate diagnostic information.

No changes to model architecture, W, invariance rules, runtime controller, stage labels or simulation collection were made. Source arrays and saved native states remain immutable. Predicates enter loss supervision after actor forward, not model inputs or reference selection.

## Implementation

- implementation/tsbpp/instantaneous_condition_events.py: compile_instantaneous_events, anchor_condition_compatibility, containing_event_crossings, instantaneous_realization, map_instantaneous_events.
- implementation/tsbpp/native_instantaneous_conditions.py: NativeInstantaneousConditionSupervision, explicitly bound to the independent ontology and original source.
- implementation/tsbpp/condition_event_supervision.py: shared mapper factored without replacing stable P-S admission rules.
- implementation/tsbpp/structured_training.py: explicit P-I typed dispatch after forward and actor loss.
- tools/check_native_predicate_batch.py: separate P-I flag, source digest join, actual zero-update loss/backward checks.
- tools/prepare_native_instantaneous_conditions.py: independent ontology and coverage receipt.
- tools/pi_diagnostic_metrics.py: actual-admission metrics, TRAIN-fitted oracle-time controls, same-g contrast summaries.
- tools/train_native_instantaneous_conditions.py: approved full native debug model, 20 actual optimizer updates, TRAIN/VAL split, checkpoint, metrics and curves.
- implementation/tests/test_instantaneous_condition_events.py: focused semantic guards including no nearest/carry, terminal unknown, bracket containment and nonmonotone exclusion.

Regression checks passed: 63 shared tests, followed by 14 focused P-I/P-S tests after final guards. Read-only review found no execution blocker and subsequently reproduced the recorded validation metrics. This is engineering acceptance, not benchmark success.

## Exact frozen zero-update P-S / P-I comparison

Both use 636010402 native model parameters, the same prompts, queries, causal references and predicted boundaries. Action losses are exactly equal between the corresponding frozen checks.

| Metric | P-S demo39 | P-I demo39 | P-S demo48 | P-I demo48 |
|---|---:|---:|---:|---:|
| Compatible before / after states | 13 / 1 | 15 / 2 | 15 / 1 | 17 / 2 |
| Unique event crossings | 0 | 1 | 0 | 1 |
| Locator effective weight across U4 | 6 | 6 | 6 | 6 |
| Effect effective weight across U4 | 0 | 6 | 0 | 6 |
| Raw match loss | 0 | 0.7386412 | 0 | 0.7366408 |
| Finite nonzero verifier tensors | 0 / 40 | 40 / 40 | 0 / 40 | 40 / 40 |
| Finite nonzero evidence tensors in P-I | - | 44 / 44 | - | 44 / 44 |

P-I demo39 g14 [5.70,6.00] contains the raw [5.80,5.85] flip; demo48 g16 [6.70,7.00] contains [6.80,6.85]. Each has six actual action tokens. Last anchors remain physically unavailable. All25 source traces have11 raw positive physical rows but only2 stable-confirmed positive rows, with0.45s confirmation delay and the raw flip0.50s before physical support ends.

The matched zero-update P-S comparison isolates the changed supervision semantics. The historical failed P-S 20-update run predates the current A-prime/B-prime evidence readout; its curves are preserved but are not a controlled architecture-matched 20-update ablation. P-S validation metrics were never measured in that failed run and must not be invented.

## Actual background training

Python PID2606927 ran on idle GPU0 and exited after completing validation.
Output: /data/guanchenhao/ts_bpp/runs/ts_full_native_P_I_drawer_20updates_20261003_v1.
Stdout: /home/guanchenhao/TS_BPP/log/2026-10-03/P_I_20updates_v1.log.

Recorded optimizer_step values are exactly1 through20. All20 TRAIN prompts were used once. Every update had finite gradients, verifier40/40 and evidence encoder44/44 nonzero tensors. First effect-supervised update was1. Effective effect weight was5-8 per update. There were146 admitted effect rows in total:67 positive,79 negative. Twenty optimizer updates took69.61s after source/model initialization, excluding checkpoint writing and validation.

Checkpoint: checkpoint.pt, about7.2GiB, retained on server only. Its embedded report correctly says optimizer_updates_complete_validation_pending because saving precedes validation. Final external report says completed_P_I_diagnostic and validation_performed=true. No checkpoint or dataset was downloaded.

## Held-out diagnostics

The deterministic stratified subset has32 requested and32 admitted first queries,16 positive and16 negative, spanning all5 VAL query episodes. Both model and effect control use exactly these admitted pairs.

| Metric | P-I model,20 updates | TRAIN-fitted oracle-time control |
|---|---:|---:|
| Balanced AUROC | 0.81640625 | 0.99609375 |
| Balanced AUPRC | 0.76404766 | 0.99632353 |
| Natural-class-reweighted admitted AUPRC | 0.29301016 | 0.97356103 |
| Native-condition compatible mass | 0.39160843 | 0.56511650 |

The natural-class weights reflect52 positive /610 negative eligible sampled-reference pairs. Deterministic sampling plus those weights is not a probability sample or admission correction. These are conditional diagnostic metrics, not a complete population estimate.

IMPORTANT: episode-end normalized times use future query length in the offline control. This is an oracle confounding control, not an inference-legal baseline and not an input to the policy. Near-perfect control scores expose source timing confounding. They neither prove the model uses time nor make beating this privileged oracle a necessary criterion for grounded perception.

The first-query same-g before/after contrast admitted5/5 VAL episodes. Only3/5 have after_score greater than before_score; mean difference0.0030312. Near-flip scores are mostly around0.62-0.69 on both sides. Aggregate early-versus-late AUROC does not establish local flip sensitivity.

References were independently sampled from each query's genuine causal past. Their indices differ between before/after rows. Thus this is a same-g, same-query-episode contrast, not a controlled same-reference intervention; current-evidence causality cannot be uniquely attributed from it. Wrong-requirement discrimination remains unverified because this source has one requirement. A held-out step0 baseline was not saved, so the final AUROC alone is not proof of a validation improvement caused by20 updates.

## Independent source-clock and rendering evidence

P_I_full_source_clock_join.json checks all25 original physical source arrays against saved state clocks and the canonical registry. Index joins are contiguous, exact successor physical clocks agree and registry bytes match. Maximum canonical arithmetic discrepancy is1.60e-14s. This validates the physical clock join, not RGB exposure timestamps.

A separate zero-action, zero-update rendering audit compared six original observations each from demo39, demo48 and VAL demo35, preserving source hashes before/after. It changed no labels or physical availability. Current-state joint/gripper coordinates match source values; source EEF values are more consistent with a one-native-step cached geometry candidate. Native physics step is0.002s. Candidate EEF max errors are below8e-16 while current-geometry errors reach about3.84e-4m. Candidate RGB errors are smaller on average but still nonzero. This suggests cached geometry in the original observation path, not proof of a complete reconstructed earlier physical state or exact per-pixel clock. No target was shifted to compensate. The missing final successor remains missing.

Rendering report: /data/guanchenhao/ts_bpp/audit/original_observation_clock_20261003_v1/report.json.
Plots and small reports are synchronized locally; no dataset payload was copied.

## Scientific conclusion and open decision

PASS: independent P-I ontology, exact physical-anchor joins, real event admission, nonzero full-model training gradients, 20 completed updates and held-out measurement.

NOT ESTABLISHED: visual grounding, prompt-conditioned requirement discrimination, necessary structure versus path separation, invariance, recovery, deployment calibration or LIBERO success. Twenty updates do not demonstrate that the architecture or data is unlearnable. No further target retiming, longer run or controller change follows automatically from this result.

Formal TS Chain/Combination training has not started. The approved BPP comparison epoch counts and checkpoint metric remain Chain7, Combination13 and highest unseen_test_mean_score.

The next substantive decision is a broader diagnostic source and supervision protocol, not another batch-size question. A candidate is to retain P-I unchanged and qualify existing original TRAIN/VAL saved-state sources with multiple native requirements and target identities, seeking real before/after facts and compatible wrong-requirement contrasts. Different tasks alone do not remove end-of-recording confounding; timing overlap and cross-requirement validity must be shown first. No artificial stages, arbitrary negative labels or new recovery collection should be introduced. Only qualified native facts should supervise predicted states/events after forward. If suitable comparisons do not exist, report the support limitation before any further training design.

Official source references checked: https://github.com/real-stanford/behavior_prompting and https://github.com/Lifelong-Robot-Learning/LIBERO/blob/master/libero/libero/envs/predicates/base_predicates.py. Availability of predicates is not evidence that this diagnostic has registered or validated them.
