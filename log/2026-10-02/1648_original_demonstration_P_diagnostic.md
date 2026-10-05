# Same-original-demonstration physical diagnostic

Written at 16:48 Asia/Shanghai on 2026-10-02, after the bounded diagnostic. This is a retrospective run receipt, not a launch-time record. The full TS-BPP goal remains active.

## Result and scientific scope

An existing original TRAIN episode, demo_44 of cream-cheese placement on the cabinet, yielded physical reference arrays for all 212 reconstructable observations. The source has 213 post-action observations; the final observation lacks its next saved integration state and is explicitly excluded. No new controller actions were executed. No raw dataset, checkpoint or video was downloaded. Only about 94 KB of diagnostic outputs were copied locally. No formal training was started.

This establishes that original successful BPP demonstrations can provide some physical effect supervision without collecting new action demonstrations. It does not establish visual identifiability, dataset-wide label coverage, correct prompt-local semantic assignment, trained heads, invariance, recovery execution, or improved success rate. This is the user-approved separate P diagnostic; W is preserved. It is not registered with the trainer and does not replace W.

## Inputs and provenance

- Original canonical source: `/data/guanchenhao/ts_bpp/data/canonical/libero_gen_goal_chain_hdf5/demonstration_data/libero_goal_chain_secondstep_view/put_the_cream_cheese_on_top_of_the_cabinet_10_demo.hdf5`.
- Source SHA256: `fc7fb76244fa57fd9a9f7a90254afccc3e30f31644bf125ae72bfa30e4a5ef94`.
- Pinned manifest SHA256: `34002b684b55e4f7c1dd8e5f95a0cf2904726d3b9cb0e043e00db5090cc31142`.
- Native BDDL: `/home/guanchenhao/BPP/behavior_prompting/train_network/env/libero/bddl_files/libero_goal_chain_secondstep_view/put_the_cream_cheese_on_top_of_the_cabinet_10.bddl`.
- Exact task binding: `Grasp cream_cheese_1 -> Place cream_cheese_1 wooden_cabinet_1_top_side`, with exactly the native single `On` goal.
- Approval: `A03-user-20261002-P-diagnostic`; existing user authorization retained.
- Producer: `tools/prepare_original_physical_pilot.py`; tests: `tools/test_prepare_original_physical_pilot.py`.
- Reused code: `collect_libero_recovery.py::select_source/Protocol/classify_lift/classify_transport_drop`, `libero_alignment_probe.py::load_environment_dependencies/relocate_libero_assets`, `privileged_recovery_supervision.py::build_privileged_recovery_targets`.

The report binds actual imported BPP wrapper and XML helper sources using inspect.getfile, records classifier/loader/producer hashes, task metadata, native task implementation, package versions, arguments, protocol thresholds and source seed. Source data was opened read-only and checked against its published content hash and unchanged file identity.

## Initial failure and identified cause

The first diagnostic stopped at a strict Cartesian-proprioception check. The incorrect assumption was that current saved joint positions and stored Cartesian EEF poses represented one identical instant. Six read-only probes showed exact next-state joint/gripper agreement but current EEF discrepancies of approximately 0.0011-0.2103 mm.

The native model uses Euler integration with a 0.002-second physics step. Native robosuite updates observables after each sim.step, while MuJoCo's derived Cartesian fields precede the final integration update. Native inverse position integration by one physics step recovered every probed source EEF pose exactly. This agrees with the [official simulation pipeline](https://mujoco.readthedocs.io/en/latest/programming/simulation.html) and the [official engine implementation](https://github.com/google-deepmind/mujoco/blob/main/src/engine/engine_forward.c).

The corrected diagnostic validates current joint/gripper state and separately verifies the cached EEF pose in scratch MjData. It does not alter the current environment state or relax tolerances. Physical labels are evaluated at the saved integration state; cached source EEF time is saved-state time minus 0.002 seconds. Both times are explicit. Pixel-time alignment is not claimed because RGB payloads were not read.

All 212 cached EEF errors are exactly zero. Current joint/gripper errors are exactly zero. The maximum difference between current and source cached EEF coordinates is 0.231780107 mm. The tool checks unchanged current qpos/qvel/time across every scratch calculation. Non-Euler models are rejected. This evidence applies only to this original episode, not every LIBERO family.

The first failure and six-anchor probes remain in `audit/original_postaction_physical_pilot_20261002_v1/mixed_time_probe.json` and the execution receipt. No main training time contract or source dataset was changed.

## Reference counts and interpretation

| Reference | Positive | Negative | Unknown |
| --- | ---: | ---: | ---: |
| Historical successful grasp event | 118 | 0 | 94 |
| Currently held object | 95 | 0 | 117 |
| Stable released placement goal | 12 | 182 | 18 |

Stable hold references cover source observation indices 94-188. Stable released goal references cover 200-211. The first close command is original action 75, so the initial preclosure reference is source observation 74. This action command selects a baseline; it is not itself an effect label.

Native goal and place predicates agree on all snapshots, with 21 true frames. The stable-goal rule additionally requires sustained predicates, release and low object motion, yielding 12 positive references. Quaternion norm error is at most 9.99e-16. Unknowns retain zero reference weight; overlapping windows are not independent samples. A positive engineering-rule weight is not a visual-observability qualification or independent annotation accuracy.

The plot contains gaps wherever references are unknown. A gap is not a negative condition. This successful trajectory supplies no accepted negative current-hold reference; it cannot validate failure recovery by itself.

## Verification, review and delivery

Nineteen focused tests passed remotely in 0.237 seconds. They cover source mapping, task binding, finite proprioception, initial closure indexing, real native Euler cached-geometry recovery, unchanged current state, rejection of RK4, prefix causality and reused reference/source contracts. Code review approved the bounded diagnostic after provenance and physical-clock findings were addressed. The local default Python lacks MuJoCo; no fallback or installation was introduced. Tests ran in the existing remote scientific environment.

Remote outputs: `/data/guanchenhao/ts_bpp/labels_privileged_diagnostic/original_success_cream_cheese_20261002_v1/`.

Local outputs: `D:\000\college\robot\idea\TS_BPP\audit\original_postaction_physical_pilot_20261002_v1\`.

Four output hashes were verified after copying. New code is ASCII, LF and without BOM. The isolated 26,596-byte matplotlib font cache was hash-verified and removed after execution. No scientific outputs, source datasets or distinct checkpoints were deleted. Two earlier continuation log filenames were corrected from the guessed 1630 prefix to their actual 1604 creation time; file content hashes were unchanged on both machines.

## Remaining full-method work

The same-original-data comparison remains the primary experiment question. Before any complete 7/13-epoch TS run, establish trustworthy train/validation supervision and prompt-local assignments, ensure locator/effect/boundary and invariance receive actual gradients, implement an independent current-condition predictor using permitted observations, and validate the real actor/runner path. P remains a separate diagnostic contract. Neither this source audit nor a BC-only ablation is the complete method.

The existing failed recovery pilot offers some current-hold negatives but zero qualified correction actions. Its native retry never issued closure; the exact nested failed movement phase remains uninstrumented. Do not modify controller gains or manufacture successful recovery actions from that trace. The independent baseline audit and primary literature ledger remain separate completed workstreams.
