# P diagnostic reference preparation and research boundary

Recorded by Codex on 2026-10-02, after execution. This entry supplements the 13:58 implementation audit and 14:41 observation diagnostic; it does not replace either audit or the method documents.

## Authorization and scope

The user explicitly authorized separate P diagnostic training while preserving W. Receipt: `1524_A03_P_diagnostic_authorization.json`, approval ID `A03-user-20261002-P-diagnostic`. P may use simulator state, contacts and task predicates as offline supervision. Deployment inputs remain original BPP RGB, proprioception and executed causal history. BPP controls must receive the same qualified correction data. W and P results must remain separately identified.

This execution prepares diagnostic references and checks the existing runtime contract. No optimizer steps, model training, new simulator rollouts, benchmark scores or recovery-success results were produced. No W labels were generated.

Authoritative references, read again this turn:
- `docs/references/TS_BPP_Method_Theory_Implementation.md`: M0/A03, M2-M4, M7-M10, M13-M13.5 and M17.
- `docs/references/TS_BPP_Experiment_Execution_Playbook.md`: offline reference versus W/P training isolation, physical supervision, parent split, valid correction actions, R0/R1 comparisons and readiness gates.

## Files changed

Only four new tools files were added and synchronized to `/home/guanchenhao/TS_BPP/tools/`:

| File | Responsibility |
| --- | --- |
| `privileged_recovery_supervision.py` | `build_privileged_recovery_targets`: separately mask historical grasp, current hold and stable goal references from verified offline arrays |
| `test_privileged_recovery_supervision.py` | Causality, transient ambiguity, sustained positive/negative evidence, evidence-window binding and invalid protocol tests |
| `prepare_privileged_recovery_pilot.py` | `load_verified_trial` and `main`: verify provenance, train split, clocks, stage metadata, source hashes and validation binding before writing labels and a diagnostic plot |
| `test_prepare_privileged_recovery_pilot.py` | Tamper, wrong-parent, wrong-split, clock, validation and reference-index rejection tests |

The producer reuses `Protocol`, `classify_lift`, `classify_transport_drop`, `validate_stages` and `sha256` from `tools/collect_libero_recovery.py`. That existing collector was read in full and remains unchanged. No model inference, action decoder, training loss, native BPP source, canonical dataset or controller source was changed in this execution.

The producer lives in tools; production model modules do not import collector or privileged-audit code.

## Source trial and physical evidence

Existing trial, not a new experiment:
`/data/guanchenhao/ts_bpp/audit/recovery_transport_drop_trial_20261001T110620Z/trial_004/manifest.json`

Pinned manifest SHA256:
`9026b240da8811107e59c30c03f7c90f0e87f33970b187c348fe08a4e1fdf2df`

Independent validator:
`/data/guanchenhao/ts_bpp/audit/recovery_transport_drop_trial_20261001T110620Z/postflight_independent_20261001T112608Z/validation.json`

Pinned validator SHA256:
`8d8adcb76aedcd97013b650201d4fc5167ec4a09c71d9d94f1cc7363838a3aa8`

Actual trajectory:
`/data/guanchenhao/ts_bpp/data/recovery/recovery_transport_drop_trial_20261001T110620Z/trial_004/trajectory.hdf5`

The trace contains 453 executed actions and 454 pre-action observations at 20 Hz, with continuous no-reset execution. The parent is train demo_44 from `put_the_cream_cheese_on_top_of_the_cabinet_10_demo.hdf5`; the report records its full parent and child UID. Output hashes must agree with both the source manifest and independent validator.

The recorded first grasp passed bilateral-contact, lift and relative-drift checks. The recorded place attempt failed; the transport-drop diagnostic found sustained separation, no finger contact and an unmet placement predicate. The retry also failed: original outcome `retry_grasp_controller_failed`.

The retry review records 174 actions, indices 279 through 452, with every gripper command open (-1.0), no closed command, no finger contact and essentially zero object motion. EEF-to-object distance decreased from about 0.174 m to 0.063 m. These observations identify a failed correction attempt, not its exact internal controller cause. Existing top-level logs do not expose the controller branch needed to establish why it never closed. No controller gains, target offsets or paths were changed to force success.

The older `recovery_transport_retry_protocol_draft_20261001.md` describes a not-yet-executed draft. It is not the current execution status; the existing trial_004 and independent validator take precedence.

## Reference contract and observed counts

The post-offset, pre-closure reference is observation 111, from the unique attempt-0 `attempt_start` event. Observation 81 is the earlier pre-offset intervention reference and must not be used as the grasp baseline. Independent code review found this indexing issue before publishing these references. It was corrected and tested.

Reference fields have separate target, weight, evidence start and evidence end arrays. Unknown cases have zero weight. Every query uses evidence ending no later than that query.

- Historical grasp: once a sustained grasp is observed, the event remains recorded. Earlier unknown observations are not fabricated negative labels.
- Current hold: positive only with sustained lift/contact/drift evidence; negative only after a previously confirmed grasp with the fixed ten-frame drop check. Partial contact loss and unresolved intervals remain unknown.
- Stable goal: positive requires sustained task predicate, region, release and stability checks. Negative requires the predicate to be false throughout the evidence window. Mixed windows remain unknown.
- Every action has `valid_imitation_action=false`. Physical trace executability is not successful behavior-cloning supervision.
- Every query has `visual_observability_validated=false`; a privileged physical reference does not establish that RGB exposes that condition.

| Reference | Positive queries | Negative queries | Unknown queries |
| --- | ---: | ---: | ---: |
| Historical grasp event | 313 | 0 | 141 |
| Current hold condition | 61 | 225 | 168 |
| Stable placement goal | 0 | 445 | 9 |

Historical event positives start at query 141. Current-hold positives occupy indices 141-201. The original collector records its later explicit grasp-check endpoint at 147; this producer searches causal rolling windows with the same engineering rules, so the earliest qualifying rolling endpoint can precede that explicit checkpoint. These are different query definitions, not independent grasp observations.

These counts come from one episode with heavily overlapping windows. They are not independent sample counts, precision, recall or performance estimates. There are no negative historical-event examples, no positive final-goal examples and no qualified imitation actions. This bundle alone cannot support balanced diagnostic training or full policy training. The thresholds are collector engineering rules, not universal physical truth or calibrated model thresholds.

## Published artifacts and tests

Remote output:
`/data/guanchenhao/ts_bpp/labels_privileged_diagnostic/recovery_event_condition_pilot_20261002_v1/`

Local small-artifact mirror:
`D:\000\college\robot\idea\TS_BPP\audit\privileged_recovery_event_condition_20261002_v1\`

Artifacts:
- `references.npz`: masked references, causal source indices, per-head evidence windows and observation times.
- `report.json`: pinned input receipts, protocol, counts, source UID, approval, code hashes and explicit false training-readiness flags.
- `event_condition_reference.png`: historical event, current condition and goal timelines.
- `original_retry_review.png`: small existing retry diagnostic copied for inspection; no new rollout.
- `runtime_contract.json`: synthetic existing-runtime contract check, not model predictions or a rollout.

Final targeted tests: 13 passed in 0.229 s in the existing remote bpp-cu128 environment, after review fixes. Full output: `1538_P_diagnostic_tests.txt`. Tests cover source binding and physical-time contracts as well as causal masking. They do not establish a trained head or closed-loop method effectiveness. The earlier 269-test implementation result belongs to the 14:41 audit; it was not rerun or relabeled as a new result here.

Code review also identified an integer-validation issue for `stable_steps`; the final implementation rejects non-integer values before slicing and includes that case in the invalid-protocol test.

## Runtime gap demonstrated, not fixed

Existing `implementation/tsbpp/structured_inference.py::online_step` accepts an optional `condition_check_supports_rollback` and sends false when it is absent (lines 48 and 166-167 in the inspected source). There is not yet a trained producer of that signal from the permitted inference inputs.

Existing `implementation/tsbpp/belief.py::BeliefUpdater._update_located` requires both repeated earlier-state localization and independent condition support for rollback. The synthetic diagnostic uses explicit uncalibrated unit settings and controlled scores: the earlier-state locator alone stays uncertain; adding condition support allows rollback after two confirmations. The completion log retains the previous grasp event after accepted rollback.

This is an interface/logic result. It is not evidence that TS-BPP can infer condition failure or recover in LIBERO. The new offline reference tool does not supply privileged state to `online_step`.

## Literature check and candidate insight

BPP's original training uses action diffusion and cross-demonstration prompts within a task group, without requiring explicit temporal or spatial demonstration correspondence. That does not supply labels for a newly introduced explicit physical-effect verifier. Grouping may preserve grasp-strategy distinctions. Source: [BPP section 3.3](https://arxiv.org/html/2606.30457v1).

Generic failure detection, progress tracking and a recovery policy are already occupied research territory. [RoboRecover](https://arxiv.org/html/2609.28952v1), submitted September 24, evaluates failure correction on LIBERO and RoboTwin scenarios with offline stage/type annotations and perturbed starting states. Its protocol uses action-prefix replay and fresh policy history; its monitor supervision differs from our persistent-event versus current-condition distinction. Its [official repository](https://github.com/RUCKBReasoning/RoboRecover/tree/089b9420e8b7c303e2338a8212a8b6c27c26a79b) at commit `089b9420e8b7c303e2338a8212a8b6c27c26a79b` says full scenario-archive hosting is pending. Starting-point assets are not complete corrective demonstrations. No archive was downloaded and no benchmark was executed. These protocol differences require explicit separate comparisons; they are not permission to change TS-BPP's inference history.

[ProcVLM](https://arxiv.org/html/2605.08774v2) learns procedural progress with value and language modeling and substantial procedural pretraining. A generic progress head alone is therefore not a defensible novelty claim. We inspected its method and relevant experimental descriptions, not its full repository or a reproduced model.

The candidate insight is narrower: a necessary event can remain historically true while an execution condition it established becomes false. Recovery should re-establish the lost condition without erasing the goal, necessary constraints or actual history. Equivalent successful paths should preserve the requirement representation; changing a required object, relation or order should change it. The current references illustrate the event/condition distinction only. They do not prove learned necessity, representation separation, novelty or success improvement.

A defensible evaluation must test both directions: invariance across valid path changes and sensitivity to changed necessary requirements, then failed-condition relocalization and closed-loop recovery under matched inputs, demonstrations, training budget and correction-data access. Compare to original BPP, a capacity-matched structure model and an event-only completion latch. Multiple parent episodes and held-out task families are needed; overlapping windows from this trace cannot supply that evidence.

The Hugging Face paper-search connector returned a server tool-not-found error this turn. Primary papers and the official GitHub repository were used instead. No dataset or model availability was inferred from that connector failure.

## Remaining acceptance gates

1. Inspect existing successful-source state/predicate records for usable P references. Pair independent successful and failed parent episodes with verified physical clocks and task requirements. Do not convert final success flags into dense window-level effects.
2. Diagnose the failed retry controller branch and collect physically qualified corrective actions under the documented intervention protocol before assigning any positive correction imitation mask. Keep failed traces as diagnostic evidence.
3. Train an independent current-condition estimator using only permitted RGB/proprioception/history inputs, with separate P reporting and held-out calibration. Bind reference object and requirement identity; do not use globally named stage IDs as task semantics.
4. Integrate its condition evidence with the existing locator, verifier and belief transition contract. Demonstrate active state/effect/boundary/assignment losses and gradients, causal unroll and native action-decoder participation before formal training.
5. Keep W active as a separate unresolved route. Compare P diagnostic models and BPP with matched correction data; run the full specified LIBERO schedules only after readiness gates. Publish stage visualizations and real failure/success traces.

The 13:58 audit's incomplete prompt supervision, path/requirement separation, full trainer wiring, calibration and closed-loop evaluation hooks remain open until actual consumer and runtime evidence close them. Neither this pilot nor a passing engineering test closes those items.

## Synchronization and cleanup

Only four small source files and the small artifacts/logs were synchronized. Raw trajectories, simulator audit HDF5 files, datasets, checkpoints and archives stayed on the server. Final SHA256 reconciliation is in `1538_P_diagnostic_sync_receipt.json`.

The isolated matplotlib font cache (26,596 bytes) was hash-checked and removed after plotting; its empty directory was removed. Receipt: `1538_P_diagnostic_cleanup.json`. Failed trajectories and permanent diagnostic artifacts were preserved.

