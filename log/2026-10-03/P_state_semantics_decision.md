# P state-condition semantics: evidence and decision proposal

Status: proposed, not approved or implemented. No production code, source labels, model forward inputs or optimizer states were modified by this audit. The existing A-prime/B-prime zero-update acceptance still fails. Formal Chain and Combination TS-BPP training has not started.

## The concrete decision

Approve or reject a separately versioned P diagnostic in which a predicted state is supervised as the native goal condition at its predicted anchor's exact, physically restored source instant. Its representation continues to read multiple actual pre/post observations through the existing gate and state attention. Physical availability and ten-frame persistence are recorded separately. The diagnostic target is instantaneous native goal occupancy and its realization since an actual observed past reference. Ten-frame persistence remains a separately named diagnostic. It no longer defines which physically available source facts count as known in this P experiment.

This is a substantive supervision-target change. It does not follow automatically from the approval of A-prime/B-prime. The existing source artifacts and the approved stable P-v2 experiment must remain available for explicit comparison; no compatibility fallback, alias or silent reinterpretation is proposed.

## Existing definitions and conflict

The method document M3.2 and M6.4 defines a state as a task-state evidence prototype with finite pre/post observations. Context can explain a state without every context frame being in the same physical condition.

implementation/tsbpp/condition_event_supervision.py:build_state_condition_compatibility instead takes any gate-positive selected source evidence from each stable condition. If both conditions occur, it excludes the entire state from both conditions. A-prime correctly restores access to the actual completed observation, but three consecutive nodes genuinely read both before and after. Rejecting those nodes leaves no adjacent before-to-after crossing.

tools/prepare_native_predicate_supervision.py:stable_predicates stores known=true only after ten equal consecutive predicate values. Its predicate_values are already native predicates evaluated on restored actual physical states. Thus predicate_known=false conflates an available-but-not-yet-stable physical condition with unknown supervision. An observation with no corresponding restored physical state is a separate, genuinely missing case.

implementation/tsbpp/native_condition_events.py:NativeConditionEventSupervision and predicate_supervision.py:realization_since_reference currently use these stability masks for prompt conditions, query conditions and effect endpoints. compile_predicate_condition_events_v2 sets its event anchor to the first stable-after sample. Prompt state/query occupancy, physical event timing and reference-to-current effect targets must use the same declared native-condition semantics. The immutable stable source artifacts may not silently be reinterpreted as a completed new experiment.

## Exact evidence

The immutable restored data are under:
/data/guanchenhao/ts_bpp/labels_privileged_diagnostic/native_goals_chain_task0000_20261003_v3

Actual full-model zero-update reports:
- /home/guanchenhao/TS_BPP/log/2026-10-03/Aprime_Bprime_demo_39_zero_v2.json
- /home/guanchenhao/TS_BPP/log/2026-10-03/Aprime_Bprime_demo_48_zero_v2.json

New frozen-report audit:
- P_state_semantics_counterfactual_v1.json, SHA256 5989505ea60545b65ada29605e21d22a2cc15d2be85063c1930a6e5f69565863
- P_raw_vs_stable_coverage_v1.json, SHA256 21dfc572e7642565f5ae986d127df9556ee2d649a3e0bd101f58b0f906114f77
- P_state_semantics_counterfactual_v1.png

Every original predicate array and both zero-update report hashes were checked. Reports were required to be complete forward/backward with optimizer_steps=0. Current all-context candidate counts and compatible counts were reproduced before comparing alternatives. No candidate variant was passed into a loss or training provider.

| Item | demo_39 | demo_48 |
|---|---:|---:|
| Native false-to-true bracket | [5.80,5.85] s | [6.80,6.85] s |
| First ten-frame stable true | 6.30 s | 7.30 s |
| Stable confirmation delay after first true | 0.45 s | 0.45 s |
| Last restored physical observation | 6.35 s | 7.35 s |
| Actual independent prompt endpoint | 6.40 s | 7.40 s |
| Current compatible before/after count | 13 / 1 | 15 / 1 |
| Mixed-context states | 3 | 3 |
| Current crossing candidates | 0 | 0 |
| Current verifier tensors with nonzero gradient | 0 / 40 | 0 / 40 |

The final independent endpoint has no restored physical truth. It remains unknown under every proposed rule. The counterfactual that uses raw exact-anchor facts supports some earlier nodes; it does not extrapolate an earlier label to the endpoint.

## Alternatives on the same frozen model structure

Counts below are structural correspondence candidates, not admitted loss weights, gradients, accuracy or policy success. The audit uses the existing broad stable event interval for candidate enumeration and separately checks containment of the exact raw flip bracket.

| Candidate rule | demo_39 | demo_48 | Interpretation |
|---|---:|---:|---|
| Current all known context must agree | 0 | 0 | Mixed contexts reject valid state evidence. |
| Exact anchor, retaining stable-only mask | 0 | 0 | Persistence confirmation still masks intermediate nodes. |
| Exact anchor, actual native instantaneous truth | 1 | 1 | g14 [5.70,6.00], g16 [6.70,7.00]; each contains the real flip bracket and six real action tokens. |
| Nearest selected global source clock, stable truth | 1 | 1 | Works geometrically on these two examples; source-clock substitution can shift a state's semantic time. |
| Nearest selected clock separately per source | 1 | 0 | One gated proprio post frame leaves conflicting source conditions in demo_48. |
| Past selected clock, stable truth | 1 | 1 | Both resulting candidate intervals MISS the native flip; uniqueness alone is insufficient. |
| Union of all context conditions | 3 | 3 | Both adjacent late/tail interactions become candidates although they miss the physical flip. |
| First selected post clock, stable truth | 0 | 0 | It can assign after-condition to an anchor before the actual flip. |

Across the actual existing 20 TRAIN and 5 VAL original drawer demonstrations, every raw trace has one monotone false-to-true native predicate flip. Raw positive observations at the original 20-step prompt stride occur in 10/20 TRAIN and 3/5 VAL episodes; stable-only positives occur in 2/20 and 1/5. These are observation-label coverage counts, not crossing or gradient coverage. This single task does not establish all LIBERO requirements or action-path equivalence.

## Recommended coherent P diagnostic

1. Preserve multiple actual pre/post input observations, source gates, exact clocks and predicted boundaries. P remains loss-only and cannot choose forward boundaries, references or evidence.
2. Treat a predicted anchor as the semantic instant to which its state-condition diagnostic refers. Join it only to an exact existing restored observation clock. No nearest physical state, interpolation or endpoint extrapolation. Unsupported or non-exact clocks remain unlabelled.
3. Distinguish physical availability from persistence. Use the actual native predicate at a physically available instant for instantaneous state/query occupancy and effect targets. Retain ten-frame persistence as separately reported quality information. Do not claim instantaneous occupancy certifies stable holding, valid grasp or safe recovery.
4. Use the observed adjacent raw false-to-true bracket as the physical event timing uncertainty. It is not a complete ground-truth interaction span. A predicted g must have supported before/after endpoint conditions and actual action/readout support, and contain that bracket. Assign transition-level supervision only if the crossing is unique. No manual choice or MIL loss is proposed.
5. Use instantaneous semantics consistently for the query condition and actual sampled reference-to-current effect label: a physically available unmet reference followed by a physically available satisfied current condition is positive; a physically available still-unmet current is negative. Missing physical reference/current remains unlabelled; an already-satisfied reference cannot certify a fresh realization. Stability-filtered and instantaneous targets must remain separate experiment definitions.
6. Shift positive P boundary evidence from stable confirmation to the first actual true observation clock of the monotone event. Record its subsequent stable confirmation separately. The event denotes entry into the native condition, not ten-frame confirmation. Offline annotation may examine the source trajectory, but no future observation or future confirmation enters a query's forward inputs or current effect target. No negative micro-boundary labels or new sparsity loss.
7. Record target definition, source hashes, support coverage, raw event timing and persistence confirmation separately. The existing stable P-v2 experiment remains a distinct failed diagnostic, not a retroactively corrected successful run.

If an episode is nonmonotone or its source support cannot establish the required event, it is outside this first diagnostic. Do not silently convert it to stable-only labels or another training route. Any broader repeated/lost-condition ontology needs its own method decision.

## What this changes

This changes state-condition correspondence from context consensus to anchor-time truth, the supervised outcome from ten-frame persistence to instantaneous native condition realization, event/boundary timing, and admission of prompt/query/reference observations. It changes which samples can receive losses and which predicted g receives the event label. It is not merely a confidence-mask implementation fix. It does not add manual latent stages, replace the state representation with one frame, change W or native actor configuration, insert P into deployment, or authorize additional collection.

## Risks and limits

- Native occupancy at one instant is weaker than sustained success. This proposed diagnostic does not certify sustained holding or safe recovery. All 25 traces here are monotone, which limits the conclusion.
- Physical joint/state mapping is verified, but the producer explicitly records per_uid_pixel_time_verified=false and visual_observability_validated=false. A zero-gradient repair cannot certify that every native condition is identifiable from allowed visual/proprio inputs. Clock and visual interpretation need a focused check if a learnability conclusion depends on them.
- The state representation is based on sparse observations. Exact native state supervision may request information not identifiable from that context; P learnability is a test, not an assumed property.
- A native goal condition remains coarse. Several latent states can share it, so P cannot certify micro-stage localization or necessary interaction identity.
- Every one of the 25 traces contains exactly 11 raw positive rows and 2 stable positive rows; the raw flip is about 0.50 seconds before the last restored physical observation. This is a concrete timing confound. Prompt endpoints are available to the model, so fitting state/event labels near the tail need not prove grounded necessary-condition reasoning. The query demonstration's future endpoint is not an authorized online input. Neither oracle timing agreement nor fitted loss validates the mechanism.
- Adjacent source-set duplication near 58 percent persists on the frozen initialization. New P admission cannot alone resolve oversegmentation.
- A geometric candidate does not prove admitted query/reference effect labels, nonzero verifier gradients, held-out discrimination, recovery or task success.
- Expanding P support does not fill missing W/equivalence/recovery supervision or by itself authorize a full benchmark claim.

## Bounded acceptance and next execution

If approved, implement and review this P diagnostic as one coherent change, preserving existing stable source artifacts. First repeat the two actual zero-update full-model batches and check:
- true source clocks and unknown endpoint remain exact;
- candidate g contains the native flip bracket and has actual action/readout support;
- admitted match labels use supported actual sampled reference/current facts and the declared instantaneous target; real loss weights and verifier gradients are nonzero;
- every forward recomputes correspondence from its current predicted boundaries; frozen g14/g16 indices are never hard-coded;
- no stable confirmation derived later in the source trajectory enters an earlier query's input or positive effect target;
- P is absent from forward inputs, history reference selection, evidence selection and evaluation inference;
- positive boundary timing matches the chosen native event definition;
- the existing full runtime disagreement path is explicitly checked and reported: an eligible high-quality new effect window plus confident next-state locator and below-threshold verifier leads to uncertain, action suppression and an immediately blocked trial in this runner. Consistent targets do not certify calibration or deployment agreement;
- J, duplicates, reuse, coarse compatible mass and tail payload remain reported;
- actual TRAIN/VAL episode coverage is reported without testing hidden benchmark sources.

Only after those checks pass, run the already requested background 20-update diagnostic on idle GPU resources. Report real updates, admitted positive/negative counts, query/reference status, verifier gradients, action loss and held-out coarse condition/effect metrics with actual denominator and coverage. AUROC requires both held-out classes; an undefined metric must remain undefined. Evidence from one drawer task is not a formal Chain/Combination experiment or the paper's full mechanism validation.

If zero-update acceptance fails, stop that optimizer launch and report the exact remaining semantic/data cause; do not make another unapproved target change. If it passes, do not ask again for routine launch/configuration permission. Native benchmark comparison settings remain Chain7, Combination13 and highest unseen_test_mean_score.

## Alternative: instantaneous locator with stable verifier

At the label level, current occupancy and stable realization can be distinct supervised questions. However, implementation/tsbpp/belief.py:BeliefUpdater.update compares locator and verifier results as completion agreement. When an eligible effect window has support below min_completion_support while the locator identifies the next state, it reports locator_verifier_conflict. A stable verifier is not supervised during the nine post-flip unstable rows under the current masks, so its output there is not guaranteed either way. There is a real interpretation/calibration risk, not evidence that every unstable window necessarily receives low support. BeliefUpdater._uncertain first marks the state uncertain; structured_runtime.py then suppresses actions, and LiberoJointRunner.run in implementation/tsbpp/libero_joint_runner.py:448-451 terminates that blocked trial. The registry's uncertainty patience does not mean this runner necessarily waits for another observation.

Keeping different completion clocks would require an explicit controller interpretation and acceptance decision. That broader controller change is outside the recommended consistent instantaneous P diagnostic and is not authorized. Conversely, consistent targets do not guarantee models will agree: the existing confidence/quality controller must still be tested in actual evaluation.

## Review status

Read-only review verified the frozen candidate arithmetic and identified the timing confound and mixed-timestamp observation limitation. It confirmed that the diagnostic changes supervision targets, timing and admission, rather than only a confidence mask. The final proposal review found no blocking logical contradiction within the separately versioned instantaneous diagnostic scope. It required explicit reporting of the full runtime disagreement path, now included above. No production change or optimizer launch is approved by the review.

## Primary literature boundary

[BPP](https://arxiv.org/html/2606.30457v1) trains action imitation using a prompt demonstration and query/action samples from other demonstrations of the same task, without explicit cross-demonstration temporal correspondence. Its sparse observations and denser action sequence motivate retaining real contextual evidence. It does not supply ground-truth s/g supervision or establish the validity of this P diagnostic.

[ORCA](https://arxiv.org/html/2502.05397v1) explicitly distinguishes current subgoal occupancy from historical ordered coverage. Its setting is video-based reward learning through RL, so it is not a directly validated TS-BPP loss replacement. The distinction supports keeping current condition, past realization and sustained success separately defined. This interpretation is our inference, not an ORCA validation of the proposed mapper.

