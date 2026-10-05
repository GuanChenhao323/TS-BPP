# Original-demo physical fit diagnostic: eight TRAIN episodes

Date: 2026-10-02. Separate user-authorized P diagnostic, approval A03-user-20261002-P-diagnostic. Status: verified_fit_diagnostic.

**Delivered:** eight distinct original TRAIN episode receipts and 1,848 reconstructed physical-reference rows. Two prior verified receipts were copied without alteration; six additional episodes were processed with the unchanged producer. All eight were then independently revalidated against the original source clocks, actions, seed attributes and existing physical rules. No new controller action, perturbation, camera rendering, source-data edit, weight download or benchmark evaluation was performed.

Remote bundle:
- /data/guanchenhao/ts_bpp/labels_privileged_diagnostic/original_physical_fit8_20261002_v1
- Aggregate manifest: manifest.json
- Each episode: episodes/demo_N/report.json, physical_audit.npz, references.npz, physical_references.png
- New extraction logs: attempt_logs/demo_N.stdout.log and demo_N.stderr.log
- Final visual: physical_reference_overview.png
- Actual extraction orchestrator source: orchestrator_at_extraction.py

Extraction ran from 2026-10-02 15:12:28 to 15:13:47 UTC. This is a retrospective delivery record.

## Source and unchanged contract

Canonical original source:
 /data/guanchenhao/ts_bpp/data/canonical/libero_gen_goal_chain_hdf5/demonstration_data/libero_goal_chain_secondstep_view/put_the_cream_cheese_on_top_of_the_cabinet_10_demo.hdf5

Canonical SHA256: fc7fb76244fa57fd9a9f7a90254afccc3e30f31644bf125ae72bfa30e4a5ef94.

Published verified manifest is the same path plus .manifest.json; SHA256: 34002b684b55e4f7c1dd8e5f95a0cf2904726d3b9cb0e043e00db5090cc31142. Its explicit TRAIN list contains twenty unique source episodes. The bundler does not infer a role from a demo number.

Native task:
 /home/guanchenhao/BPP/behavior_prompting/train_network/env/libero/bddl_files/libero_goal_chain_secondstep_view/put_the_cream_cheese_on_top_of_the_cabinet_10.bddl

Exact binding: Grasp cream_cheese_1 -> Place cream_cheese_1 wooden_cabinet_1_top_side, with the native single On goal. This is one task, not eight tasks or multiple held-out families. Eight distinct UIDs and saved seeds are verified; within-episode overlapping reference windows are not independent samples.

Existing receipts remain unchanged at:
- /data/guanchenhao/ts_bpp/labels_privileged_diagnostic/original_success_cream_cheese_20261002_v1 (demo_44).
- /data/guanchenhao/ts_bpp/labels_privileged_diagnostic/original_success_cream_cheese_demo23_20261002_v1 (demo_23).

The six new episodes follow the source manifest's existing selection order after excluding these historical UIDs: demo_12, demo_19, demo_33, demo_18, demo_15, demo_7. No episode was selected by its target coverage or rejected for lacking a negative label.

No producer, classifier, native predicate, contact definition or Protocol threshold changed:
- prepare_original_physical_pilot.py: a678414d550ff4b74443149e5165c86bcf143a0c5c52191c7808e84bb3bcd227
- collect_libero_recovery.py: b5fe4e94cb8837b408d4f2da969882004365d395d7a6363cd19ab994038663dd
- libero_alignment_probe.py: f95e5837c785fc4fd430fce910dfc2778b2c0980fa63a5ccb87bced329911418
- privileged_recovery_supervision.py: bbda65c69802303e7104e843db9363e9f31b3a4b96a063a929026a1a7c8cbd77

Every child receipt binds the source manifest/canonical hashes, BDDL/task-metadata hashes, actual imported native wrapper/XML/task implementation hashes, producer/classifier/loader/label hashes, native protocol and package versions.

The rule still uses native grasp contact plus sustained object/EEF motion evidence for hold, a historical first qualified grasp for the grasp event, and sustained native goal/place predicates with release and low object motion for stable goal. Thresholds remain engineering rules, not independently measured annotation accuracy. The ten-frame stable window, 0.025 m minimum EEF lift, 0.015 m minimum object lift, 0.012 m relative drift limit and 0.003 m stable-goal motion limit are unchanged. Unqualified observations keep zero weight.

## Actual counts

Positive / negative / unknown are rule-qualified row counts, not unique independent trials or model scores.

| Reference | Positive | Negative | Unknown |
|---|---:|---:|---:|
| Historical grasp event | 1024 | 0 | 824 |
| Current hold | 840 | 0 | 1008 |
| Stable released goal | 96 | 1608 | 144 |

| Episode | Saved seed | Rows | Initial close action / baseline observation | Grasp P/N/U | Hold P/N/U | Goal P/N/U |
|---|---:|---:|---|---|---|---|
| demo_44 | 16 | 212 | 75 / 74 | 118/0/94 | 95/0/117 | 12/182/18 |
| demo_23 | 104 | 258 | 88 / 87 | 151/0/107 | 128/0/130 | 12/228/18 |
| demo_12 | 69 | 241 | 98 / 97 | 123/0/118 | 100/0/141 | 12/211/18 |
| demo_19 | 101 | 236 | 75 / 74 | 141/0/95 | 118/0/118 | 12/206/18 |
| demo_33 | 11 | 227 | 93 / 92 | 115/0/112 | 92/0/135 | 12/197/18 |
| demo_18 | 100 | 222 | 74 / 73 | 129/0/93 | 106/0/116 | 12/192/18 |
| demo_15 | 83 | 216 | 86 / 85 | 110/0/106 | 87/0/129 | 12/186/18 |
| demo_7 | 53 | 236 | 79 / 78 | 137/0/99 | 114/0/122 | 12/206/18 |

These successful demonstrations provide no accepted negative current-hold references. The release interval after a grasp can remain unknown under the unchanged rule; it was not converted into an artificial drop negative. The ninety-six stable-goal positives do not certify a learned predictor or recovery controller. This bundle can support the authorized bounded fit diagnostic but cannot establish discrimination of lost grasp, recovery success, or dataset-wide coverage.

## Clock and source verification

The producer reconstructs source observation i from saved simulator state i+1 and records next action target index i+1. Each complete episode contributes T-1 rows; its final stored observation lacks the next saved integration state and is excluded. Eight final observations are explicitly excluded.

Physical predicates/geometry use the current saved integration state. The stored EEF Cartesian observable uses the preceding Euler-derived geometry, delayed by one native 0.002-second physics step. These clocks are separately retained. RGB payloads were never read and pixel-time alignment is not claimed.

The validator binds every observation_time exactly to the selected original HDF5 states[1:,0], requires the original manifest length and full T-1 coverage, and requires consecutive 20 Hz timestamps. It derives baseline and close index directly from original actions with the unchanged preclosure_reference helper, and compares the original saved seed attribute. It validates source indices, clock delay, native Euler integrator and unchanged scratch-state evidence. It recomputes every P target, weight and evidence window from physical_audit.npz with the unchanged label builder.

After extraction all eight receipts, output hashes, exact target arrays and reported counts were checked again. Canonical source and source-manifest hashes were rechecked. Across the eight episodes:
- Restored joint and gripper maximum absolute errors: 0.
- Cached EEF maximum absolute error: 2.220446049250313e-16 m.
- Current-versus-cached EEF maximum difference: 0.0002651733534527745 m; this is the documented mixed-clock difference, not a relaxed reconstruction tolerance.
- Object quaternion norm maximum error: 9.992007221626409e-16.
- Every cached clock delay: 0.002 seconds.

Source arrays remained remote. Only the final 90,330-byte rendered overview was copied locally, with its hash verified.

## Attempts, tests, review and resources

All eight planned episode attempts are recorded as verified: two verified-history copies and six unchanged-producer executions. Every new producer exited zero. There were zero producer failures and zero failed episode-receipt verifications in this expansion. No alternative demo was needed. Each new producer's stdout/stderr logs and hashes are retained. Historical original-pilot clock investigation remains in the earlier receipts/log and was not erased.

New owned orchestration only:
- [prepare_original_physical_fit_bundle.py](D:\000\college\robot\idea\TS_BPP\tools\prepare_original_physical_fit_bundle.py:37): explicit TRAIN selection and safe canonical demo keys.
- [validate_receipt](D:\000\college\robot\idea\TS_BPP\tools\prepare_original_physical_fit_bundle.py:49): source/protocol/output binding, original state clocks/actions/seeds and unchanged-rule reconstruction.
- [make_visual](D:\000\college\robot\idea\TS_BPP\tools\prepare_original_physical_fit_bundle.py:148): diagnostic overview.
- [tests](D:\000\college\robot\idea\TS_BPP\tools\test_prepare_original_physical_fit_bundle.py:118): twelve contract tests.

The latest complete test suite passed remotely in 0.247 seconds using /data/guanchenhao/envs/bpp-cu128/bin/python. Tests include rehashed constant clock shifts, shortened episodes, altered source-close baselines, changed source seeds, fabricated hold negatives, changed protocol/producer hashes, native-source drift, source-index changes, traversal demo keys and attempted promotion of visual observability. Local bundled Python lacked h5py; reviewer local Python lacked MuJoCo after normal producer import. No dependency installation, compatibility path or import fallback was added.

Mandatory independent code review identified and resolved the clock/complete-length binding, safe demo-path and source-baseline/seed gaps before extraction. The reviewer approved the bounded extraction and the subsequent visual-only adjustment. Shared implementation/tsbpp, existing producers/controllers/protocols, frozen training runs and user documents were not edited.

CPU extraction used the existing scientific environment, existing HF/Torch/XDG cache roots, LIBERO_CONFIG_PATH=/data/guanchenhao/libero_config, empty CUDA_VISIBLE_DEVICES and disabled camera/offscreen rendering. No GPU context was requested by the producer. Bounded GPU compute snapshots showed only unrelated processes before extraction and no compute entries at the final check; this is not continuous GPU telemetry. No policy inference or controller action was executed and new_executed_actions remains zero.

## Visual debug and provenance

![Eight original TRAIN episodes: full source-clock extent; gaps remain unknown](D:\000\college\robot\idea\TS_BPP\log\2026-10-02\original_physical_fit_bundle_overview.png)

The overview was viewed locally. Its columns show the historical grasp event, current hold and stable goal for each source episode. The initial/trailing unknown spans are visible; they are not zero targets. The same source-clock range is used for all three columns within each row.

An initial autoscaled overview cropped some unknown leading/trailing spans. Only the owned visual renderer was adjusted to show each full source clock; targets, physical arrays and episode receipts were hash-checked unchanged. The actual executed orchestrator bytes were preserved before that visual edit. The aggregate manifest separately records the posthoc renderer source and old/new image hashes.

Final aggregate manifest SHA256: a1b02f3c281418f9b2518efc5866e75959e7ccaeef1d787ec52030015af0e402.

Actual extraction orchestrator/archive SHA256: f7b5e15f933f62391d2db29ee57cf42ec93c534e6d335a0ea9c1bb7c35c53300.

Final renderer/current orchestration SHA256: 9303111eefac9d984294a39336b893f248f8d01ab209b258ca5379bb24f3b550.

Final overview SHA256: 6e5080406f33d02508b821589c141011bc412d6b4652c4c8c9784a8824d41352.

## Remaining scope

This bundle is privileged offline supervision, not an actor input, W label replacement, prompt-local stage registration or formal training approval. Aggregate and child receipts retain training_registered=false, formal_training_ready=false, visual_observability_validated=false and no pixel-time-alignment claim. No imitation-action validity mask was assigned.

The eight source episodes support a bounded same-original-data physical-reference fit diagnostic. They do not establish held-out task generalization, label identifiability from RGB, negative current-hold coverage, effect invariance, recovery behavior, improved LIBERO success or a complete TS-BPP method.
