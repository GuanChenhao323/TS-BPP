# One authorized fixed-condition P recovery replicate

Completed on 2026-10-02. The recording is valid; physical recovery failed.
No TS-BPP success rate or successful corrective demonstration is claimed.

## Authorization and scope correction

The user explicitly authorized one P recovery collection with a fixed TRAIN
task, initial state and action budget, transport-drop detection, the native BPP
grasp/place controllers, at most one retry, failure retention and equal data
access for BPP. Inference remains restricted to RGB, proprioception and executed
history. Privileged simulation predicates belong only to this separate P audit.

Inspection found that the same recovery branch had already executed in the
2026-10-01 trial_004 and failed. The earlier description of an unexecuted branch
was inaccurate and was corrected to the user before this run. This authorization
was used for exactly one fixed-condition replicate, not a new independent
realization. No additional seed, offset or controller search was performed.

## Fixed sources and execution

The source is TRAIN demo_44 of
`/data/guanchenhao/ts_bpp/data/canonical/libero_gen_goal_chain_hdf5/demonstration_data/libero_goal_chain_secondstep_view/put_the_cream_cheese_on_top_of_the_cabinet_10_demo.hdf5`.
Seed 7, requested XY offset (0.02, 0.0) metres, eight closure controls, 0.003 m
arrival tolerance, 0.02 m transport separation threshold and a 1,500-action
budget were retained. The ten-frame separation/contact rule remains an
engineering audit parameter, not an official task-success definition.

Approved execution plan SHA256:
`c9302f2a433561dd9cb7f6974162069a4ec684e47b81eff8559d1dfe1b8d3ff9`.
Frozen execution sources:
`/home/guanchenhao/TS_BPP/run_sources/recovery_transport_drop_recheck_20261002_v1`.
The existing collector was not modified:
`collect_libero_recovery.py` SHA256
`b5fe4e94cb8837b408d4f2da969882004365d395d7a6363cd19ab994038663dd`.
The supervisor SHA256 is
`52fd18b5540478e5dccf2321565cf2c912d4d23d277d3ebab0a3ed2d7ac332c8`.

Audit directory:
`/data/guanchenhao/ts_bpp/audit/recovery_transport_drop_recheck_20261002_v1`.
RGB/proprio/action trajectory:
`/data/guanchenhao/ts_bpp/data/recovery/recovery_transport_drop_recheck_20261002_v1/trial_001/trajectory.hdf5`.
Supervisor PID 3480580 and collector PID 3480583 are terminal. Collector exit
code is zero; collection took 48.428800 seconds and produced 18,856,252 verified
new bytes before the final launch receipt itself. Project occupancy at launch
was 188,010,261,540 bytes, below the 400,000,000,000-byte ceiling. GPU 2 was
verified idle before this run.

## Observed outcome

There are 453 actual controls and 454 actual observations, with continuous
20 Hz, pre-action T+1 recording. No episode reset occurred after the intervention.

| Phase | Action interval | Native return / observation |
| --- | --- | --- |
| Initial approach | 0 to 81 | True |
| Fixed offset | 81 to 111 | True; measured target error 0.002919 m |
| Initial lift | 119 to 137 | True |
| Stable-grasp audit | ends at 147 | 10/10 contact frames; object lift at least 0.0308006 m |
| Initial native place | 147 to 250 | False |
| Transport-drop audit | observations 241 to 250 | No finger/grasp contact, no goal/place predicates; separation at least 0.133777 m |
| Retry opening | 250 to 260 | Ten recorded open controls |
| Retry retract | 260 to 279 | True |
| Native retry grasp | 279 to 453 | False |

Final outcome is `retry_grasp_controller_failed`. Native rewards remain zero;
the terminal native goal and place predicates are false. There is no second
retry, no subsequent successful place and no stable-goal claim. The matched
initial transport prefix reproduces the previous fixed-condition failure;
this replicate does not enlarge the number of independent initial conditions.

The compared 250-action / 251-observation prefix has identical action, absolute
command, clock, proprioception and all fourteen privileged-audit arrays. RGB
pixels are not bitwise identical: agent-view first differs at row 45 and the
wrist camera at row 1. The report retains these differences. No explanation of
their rendering cause, RGB reproducibility or independent realization is
inferred from the physically matched prefix.

Collector manifest SHA256:
`24a830b0aab820cc5f71b1dd6e9f7dd39489700635d53e0c5886c8b32a7cf422`.

## Independent postflight and failure retention

`tools/validate_libero_recovery_trial.py` now requires an explicit approved
absolute collector source path. It checks both the manifest source-key digest
and the actual executed source bytes. This supports frozen execution sources
without guessing a live collector path. Historical receipts are not rewritten.
Six focused validator tests passed remotely (3.856 s); independent review
repeated the tests and approved the change. The unchanged collector's 28 tests
passed (7.028 s). Five supervisor tests passed (0.031 s), including injected
telemetry, deadline, file-stat and receipt-write failures with real child-process
termination. These timings refer to tool outputs, not archived raw test logs.

The separate postflight plan binds the unchanged execution-plan digest and
actual collector path. Postflight-plan SHA256:
`3156159d4f7be2c74f249e43f58c5182db8b8850639a2ea229ffd17d72e90f1b`.
The first validation command accidentally supplied a placeholder digest and
correctly refused execution. Its failed receipt remains in `postflight/`.
The corrected command used the exact digest and a fresh `postflight_v2/`
directory; it changed neither the trajectory nor the original execution plan.

All 26 checks passed with status `passed_recording_and_audit_contracts`.
This status validates recording and audit consistency, not physical success.
Validation report SHA256:
`a7c426cd072d01db604578e2ef8d118d12cad66a5add11649cbb9703166724d7`.
Checks include source identity, continuous clocks, absolute commands, recorded
native returns, T+1 alignment, immediate single retry, complete drop evidence,
failure retention and unchanged input hashes. The comparison inputs explicitly
point to the old trial_004; a legacy report field name does not rename that input.

The curve and wrist-camera review images were copied locally and visually
inspected. No HDF5 datasets or weights were downloaded.

![Physical audit curves](../../audit/recovery_transport_drop_recheck_20261002_v1/contact_goal_curves.png)

![Wrist-camera review](../../audit/recovery_transport_drop_recheck_20261002_v1/robot0_eye_in_hand_image_review.png)

## Scientific limits and next gate

The new trajectory contains a physically supported transport-drop window and a
failed regrasp attempt. The offline physical-reference projection below is
verified, but prompt-local stage/transition registration and attempt-bound
effect supervision remain unqualified. It has not been admitted to BC training
or registered as training data. It is not a successful recovery example and does not establish that RGB
and proprioception can identify the hidden-state audit events. Failed controller
actions must not automatically become BC targets. Any changed collection
controller, offset search or further intervention needs separate scientific
discussion; this one authorized replicate is exhausted. Both original and
replicate failures are retained for diagnosis and matched BPP comparison.

## Unchanged P diagnostic projection after collection

The existing, unchanged `prepare_privileged_recovery_pilot.py` and
`privileged_recovery_supervision.py` were applied after the successful independent
postflight. No further simulator actions were executed. Thirteen current
producer/reference tests passed in 0.229 s, including prefix causality,
event-versus-current-hold divergence, transient contact masking, source binding
and pre-closure reference selection. Both tool hashes match local and remote
sources. Inputs are pinned to the manifest and validation digests above.

Output directory:
`/data/guanchenhao/ts_bpp/labels_privileged_diagnostic/recovery_transport_drop_recheck_20261002_v1`.
The first stable-grasp evidence endpoint is observation 141. Counts across the
454 source observations are:

| Physical diagnostic reference | Positive | Negative | Unknown |
| --- | ---: | ---: | ---: |
| Historical grasp event | 313 | 0 | 141 |
| Current holding condition | 61 | 225 | 168 |
| Stable task goal | 0 | 445 | 9 |

These overlapping windows are not independent samples. The same parent/seed
replicate remains a replicate. Historical event positives persist after the
object is lost; current-hold negatives do not erase the achieved historical
event. The incomplete goal remains physically negative. Every imitation-action
and visual-observability mask remains false. No hidden predicate is an actor
input, no W label is replaced and no failed action is promoted to a BC target.

All seventeen saved arrays were reloaded and compared exactly to a fresh
unchanged-rule reconstruction from the hash-verified inputs; output digests
were rechecked. The separate verification receipt is
`audit/recovery_transport_drop_recheck_20261002_v1/physical_label_projection_verification.json`.
The projection report retains `training_registered=false` and
`formal_training_ready=false`.

Report SHA256:
`81de416b63a1817df9fd518db59bd450c088e5dc224393adbd359d8a11583430`.
References NPZ SHA256:
`1a8d0be7d7bdb6d4f1ac00ea1386c16ae20e1ea16508064e1be8af591d99b45a`.
Diagnostic plot SHA256:
`1e3874a4cccb5cd92bc2782d105c480b314effaa2510fd66678bab875e3c0971`.
Only the small report and 67 KB plot were copied locally; the plot was viewed.
Producer stdout/stderr are archived under the collection audit directory.

![Historical event and current condition diverge](../../audit/recovery_transport_drop_recheck_20261002_v1/event_condition_reference.png)
