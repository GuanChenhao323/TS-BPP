# KSP data generation (`ksp.datagen`): EC recovery, B2 detours, feasibility labels

Implements KSP v4 §d: EC recovery demos (P1 grasp slip, P3 transport drop; query-only),
B2 detour demos (prompt-pool only), and the Tier-2 constrained-executor proxy
(per-step feasibility labels, an executor wrapper, and a ~30 % infeasible subset).
Everything below the "server" line has **never been run**: this sandbox has no
LIBERO, robosuite, mujoco, h5py or torch. Run the probe first.

## Files

| path | what | tested here |
|---|---|---|
| `constants.py` | OSC scales (0.05 m, 0.5 rad per action unit, 20 Hz), data kinds, demo-key offsets, flag names | yes |
| `schedules.py` | seeds, P1/P3 parameter sampling, detour plans, waypoint geometry, free-table sampling, probe task selection | yes |
| `predicates.py` | P1/P3 eligibility, next-unsatisfied stage (used for replanning and logging) | yes |
| `envelope.py` | per-step feasibility labels, `clamp_action` (shared with the wrapper), far-target score, 30 % subset selection | yes |
| `feasibility_sidecar.py` | sidecar writer/loader; logical alignment; `(B,16)` window and batch helpers | yes |
| `generated_time_contract.py` | R1 post-action sidecar for generated episodes; `GeneratedPostActionContract`, `MultiCausalReplayContract` | yes (needs `tsbpp` on the path) |
| `integration.py` | flags from manifests, meta arrays, prompt-only query filter, 50/50 prompt weights, quota counts | yes |
| `env_wrapper.py` | `ConstrainedExecutorWrapper` (clip or fault-freeze, violation counters) | yes (fake env) |
| `recorder.py` | recording proxy env in the `create_dataset.py` layout, gripper override, perturbation hooks | array layout yes (fake env) |
| `raw_io.py` | raw HDF5 writer (h5py); EC span planning | span yes, writer **no** |
| `publish.py` | raw to canonical HDF5 + manifest (verified copy, EC slice) | manifest builder yes, copy **no** |
| `planner.py` | subclass of upstream `TaskDemonstrationGenerator`: detours, P1/P3, replanning, canonical grasp references | **no** |
| `runner.py`, `cli_common.py` | scope, per-task worker, multi-GPU pool, probe report | scope and report yes, worker **no** |

CLIs: `tools/ksp/gen_ksp_detour_demos.py` (probe/full), `gen_ksp_ec_demos.py`, `gen_ksp_publish_canonical.py`,
`gen_ksp_feasibility_labels.py`, `gen_ksp_infeasible_subset.py`.
Tests: `implementation/ksp/tests/test_datagen_*.py`. 48 pure tests pass here.
`test_datagen_server.py` skips here; on the server it runs a sim-free raw → canonical → sidecar → `Hdf5ReplayView` R1 round trip.

## How generation works (read before running)

* **Planner reuse.** Upstream `generate_demonstrations.TaskDemonstrationGenerator` is subclassed, not copied. These upstream pieces run unchanged:
  * `move_to_pose` (the P controller)
  * `move_from_to` (intermediate poses, `intermediate_pose_overrides`, the pregrasp 5 cm approach, `target_pos_variation_range`)
  * grasp, place and set-down
  * BDDL predicate checks
  * the `generate_single_demo` success tail: settle until done, 20 padding steps, fall check

  On top of that, every goal predicate is re-checked at the end.
* **Recording.** `self.env` is replaced by `EpisodeRecorder(raw_env)`, which records online instead of using upstream's DataCollectionWrapper → gather → `create_dataset` replay. That replay asserts zero state error, which a P3 teleport breaks.
  * The layout is identical to `create_dataset.py`: drop the first 5 steps; `states[k]` is before `actions[k]`; `obs[k]` is returned by `step(actions[k])`; `abs_actions` come from the controller goal; rewards/dones are zeros with a final 1.
  * Actions are clipped per axis to [-1, 1] **before** stepping, so the stored action equals the executed one.
  * Camera obs are on during generation (upstream's `vis_grasp_poses=True` switch; its image dumping is disabled).
* **B2 detours.** Upstream calls `_add_variation_to_pose` once per intermediate pose. For the auto-computed (dynamic) intermediate pose, we:
  * sample 1–3 waypoints:
    * position fractions u ∈ [0.15, 0.85] along start→target (`target_xy = 2·mid_xy − start_xy`);
    * lateral offset U(−0.25, 0.25) m along the horizontal normal;
    * z = upstream transit z + U(0, 0.30) m, clipped to `max_height` / `max_intermediate_pose_height`;
  * apply an orientation offset with a random axis and |angle| ≤ 30° (also while holding; scale with `--holding-rot-scale`);
  * give each segment `max_pos_speed` U(0.2, 1.2) and `max_steps` 300;
  * with p = 0.3, dwell U(0.5, 2) s at the waypoint (zero motion, gripper held).

  Which call is the dynamic pose is parsed from upstream's own log lines (`Using intermediate pose override … num_poses=N`, `Appending auto-computed`). Precise override poses (stove-knob lift, wine-bottle lift) are kept. A B2 attempt with no detourable stage is rejected.
* **Speed units vs. OSC limits.** robosuite OSC_POSE (default `osc_pose.json`) clips each action component to [-1, 1] and maps it to 0.05 m (position) or 0.5 rad (rotation) of set-point offset per 50 ms step.
  * The upstream `max_pos_speed` caps the action norm, so with these defaults "speed s m/s" is exactly the action-norm cap s (`speed_to_action_cap` is the identity). Upstream's 0.5 means 2.5 cm/step nominal.
  * Speeds above 1.0 reach the per-axis clip on single-axis motion and are only attainable on diagonals.
  * Achieved EE speed lags the commanded set-point lead (impedance kp = 150).
  * The generator asserts the live controller matches these constants (`controller.output_max`, `control_freq`), records the per-segment commanded and achieved speeds, and counts axis-saturated steps.
* **EC P1 (grasp slip).** The recorder detects the first close on the chosen object (stage g or g+1). After `delay_steps` = round(U(0.2, 0.5) s × 20) it forces the gripper command to −1 while the planner keeps moving the arm. The window ends when the object has been released for 2 steps (minimum 4, maximum 15 steps). Then `PerturbationReplan` unwinds the upstream call stack and the controller resumes at the next unsatisfied stage (regrasp, then place).
  * Eligible grasps are any grasp, including a replayed-prefix grasp, whose following place of the same object is scripted.
  * The executed (open) command is stored as the action. With the default recovery span those steps are never supervised (see EC span below).
* **EC P3 (transport drop).** During the scripted place stage, while held, after U(0.3, 1.0) s (or at set-down at the latest), the object is teleported:
  * x, y: a free spot sampled in the reachable box (canonical TRAIN EE xy range ∩ object bbox ± 0.10 m), clear of other bodies' bounding discs plus 0.02 m, and ≥ 0.08 m from the gripper;
  * z: table top − object min z + 5 mm, with the initial upright orientation;
  * acceptance: rejected and resampled if the object contacts anything but the table;
  * afterwards: gripper open for 8 steps, then replan.
* **Initial states (always new).**
  * Seeded tasks: env seeds start at 10 M / 20 M / 30 M, disjoint from every canonical seed.
  * `actions_from` tasks (229/230 Chain `selected_inverse`, 67/183 Combination, 12/21 `firststep`): the replayed teleop prefix fixes the initial state.
    * With base LIBERO teleop files present (`get_libero_path('datasets')/<base split>/<task>_demo.hdf5`), we use base demo indices **not** used by the task's canonical train/val demos (`seed % n_base`).
    * Otherwise (`--prefix-source auto` falls back) we replay a canonical TRAIN demo prefix. Its initial state is reused, and the episode is flagged `ksp_initial_state_novel=False`.
  * Every successful episode logs `min_init_state_distance_to_canonical`.
* **Grasp references.** The default `--grasp-reference canonical` takes object-relative grasp poses from this task's canonical TRAIN demos (first state where the object is grasped). This generalises `tools/data/collect_libero_recovery.py`'s `CanonicalExpert` and needs no base teleop data. `native` uses upstream's teleop search and needs the base datasets.
* **Logs.** Per attempt (`*.attempts.jsonl`):
  * outcome and failure reason;
  * the perturbation parameters, `trigger`, `end` and `grasp_seen` as rollout steps and raw indices, and the teleport location;
  * events, including `replan` with the next-unsatisfied stage, the per-stage satisfaction vector and grasped flags;
  * for detours, per segment: waypoint target, nominal speed, start/end raw index and seconds, commanded/achieved mean/max speed, axis-saturated steps, dwell, z/xy clip, reached, and envelope-violation counts;
  * whole-episode envelope flags;
  * timing.

  Per-step analysis arrays go in each raw/canonical demo under `ksp/`: `next_unsatisfied_stage`, `perturbation_active`, `forced_gripper`, `stage_index`, `segment_id`, `waypoint_id`, `dwell`, `intended_gripper`, `native_done`, `sim_time`.

## Server commands (in order)

```bash
CODE=/home/guanchenhao/TS_BPP; BPP=/home/guanchenhao/BPP; PY=/data/guanchenhao/envs/bpp-cu128/bin/python
DATA=/data/guanchenhao/ts_bpp; PLAN=$CODE/audit/libero_formal_data_plan_200gb_20260930.json
export LIBERO_CONFIG_PATH=/data/guanchenhao/libero_config MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export PYTHONPATH=$CODE/implementation:$CODE/tools:$BPP:$BPP/deps/LIBERO:$BPP/deps/robomimic

# 0. tests (pure + server round trip + upstream hook check)
KSP_BPP_ROOT=$BPP $PY -m pytest -q $CODE/implementation/ksp/tests -k datagen
# optional: does the base teleop data exist? (otherwise actions_from tasks reuse canonical initial states)
$PY -c "from libero.libero import get_libero_path as g; import os; d=g('datasets'); print(d, os.path.isdir(d+'/libero_goal'), os.path.isdir(d+'/libero_spatial'))"

# 1. B2 PROBE (5 tasks x 20 demos; go = success >= 80 % and <= 120 s per demo per worker)
$PY $CODE/tools/ksp/gen_ksp_detour_demos.py --mode probe --bpp-root $BPP --plan $PLAN \
    --canonical-root $DATA/data/canonical --out-dir $DATA/ksp_gen/b2_probe_v1 --workers 5 --gpus 0 1 2 3 4
cat $DATA/ksp_gen/b2_probe_v1/probe_report.json   # exit code 3 = no-go -> drop B2 (design)

# 2. EC smoke (2 tasks), inspect logs, then full EC per suite
$PY $CODE/tools/ksp/gen_ksp_ec_demos.py --bpp-root $BPP --plan $PLAN --canonical-root $DATA/data/canonical \
    --out-dir $DATA/ksp_gen/ec_smoke --tasks <task_name_1> <task_name_2> --workers 2 --gpus 0 1
$PY $CODE/tools/ksp/gen_ksp_ec_demos.py --bpp-root $BPP --plan $PLAN --canonical-root $DATA/data/canonical \
    --out-dir $DATA/ksp_gen/ec_v1 --suites combination --workers 12 --gpus 0 1 2 3 4 5   # then --suites chain

# 3. B2 full (only if the probe said go)
$PY $CODE/tools/ksp/gen_ksp_detour_demos.py --mode full --bpp-root $BPP --plan $PLAN \
    --canonical-root $DATA/data/canonical --out-dir $DATA/ksp_gen/b2_v1 --workers 12 --gpus 0 1 2 3 4 5

# 4. publish (canonical HDF5 + manifests + R1 time sidecar; resumable)
$PY $CODE/tools/ksp/gen_ksp_publish_canonical.py --gen-dir $DATA/ksp_gen/ec_v1 --mode ec \
    --canonical-root $DATA/data/canonical --sidecar-out $DATA/ksp_gen/ec_v1/time_sidecar_v1 --delete-raw-after-publish
$PY $CODE/tools/ksp/gen_ksp_publish_canonical.py --gen-dir $DATA/ksp_gen/b2_v1 --mode b2 \
    --canonical-root $DATA/data/canonical --sidecar-out $DATA/ksp_gen/b2_v1/time_sidecar_v1 --delete-raw-after-publish

# 5. Tier 2 feasibility labels (Combination) + ~30 % infeasible subset (CPU only)
$PY $CODE/tools/ksp/gen_ksp_feasibility_labels.py --plan $PLAN --canonical-root $DATA/data/canonical \
    --suites combination --z-table-from-gen-logs $DATA/ksp_gen/b2_probe_v1 --out $DATA/ksp_gen/feasibility_comb_v1
#   (or --z-table <metres>; add --extra-manifests <generated manifests> to label EC/B2 episodes too)
$PY $CODE/tools/ksp/gen_ksp_infeasible_subset.py --sidecar $DATA/ksp_gen/feasibility_comb_v1/manifest.json \
    --sidecar-sha256 $(sha256sum $DATA/ksp_gen/feasibility_comb_v1/manifest.json | cut -d' ' -f1) \
    --keep-per-task 20 --out $DATA/ksp_gen/tier2_subset_comb_v1.json
```

Executor wrapper in Tier 2 evaluation (wrap each env before vectorisation):
`ConstrainedExecutorWrapper(env, Envelope(z_table=…, x_range=<sidecar manifest envelope.x_range>), mode="clip"|"fault_freeze")`.
Then read `wrapper.stats()`.

## Expected outputs and disk usage

* `<out>/raw/<ec|b2_detour>/<view>/<task>_demo.hdf5`: successful demos only, keys `demo_1000xx` (P1), `demo_1100xx` (P3), `demo_2000xx` (B2).
* `<out>/logs/…/<task>.attempts.jsonl` and `.summary.json` (resumable: complete tasks are skipped).
* `<out>/*.run.json`: provenance, i.e. SHA256 of every datagen file, upstream `generate_demonstrations.py`, `create_dataset.py` and `generate_spec.yaml`, the plan, and the git heads.
* `probe_report.json`: success rate, seconds per success per worker, median and p90 seconds per attempt, failure reasons, segment speed summary (achieved/nominal ratio, saturation, z-clip, unreached), raw bytes per demo, and `go`.
* Canonical: `$DATA/data/canonical/ksp_generated/<ec|b2_detour>/<natural relative_path>` + `.manifest.json`, plus `publication_<mode>.json` and the time sidecar (`manifest.json` SHA printed).

**Disk (estimate; the probe measures `raw_bytes_per_demo_mean`).** The basis is measured natural data:
* about 47 KB per frame compressed (131.3 GB for about 2.77 M frames);
* mean natural length 233 frames (Chain) and 182 (Combination).

| set | episodes | assumed frames | size |
|---|---|---|---|
| EC raw | 3,800 | +100 per episode | ≈ 39 GB (Chain) + 17 GB (Combination) |
| EC canonical (recovery span) | 3,800 | ≈ 60 % of full | ≈ 34 GB |
| B2 raw ≈ canonical | 4,750 | +150 per episode | ≈ 56 GB (Chain) + 26 GB (Combination) |

**Total ≈ 115 GB canonical, plus raw while unpublished.** This does **not** fit the current 200 GB project cap: the data category has about 19 GB left of 150 GB. A user decision is needed before full runs:
* a new storage allocation, or another disk for `--out-dir` and the canonical root;
* or a scale-down, e.g. EC on Combination only (about 11 GB), or B2 with 5 per task.

The probe itself needs about 100 × 0.3 × 47 KB × 2 ≈ 3 GB. Use `--delete-raw-after-publish`; peak usage is raw + canonical for unpublished tasks.

## Flags, and what consumers must do

Manifest episode fields (generated manifests only; natural manifests are unchanged):
* `is_task_error_correction` (EC): **never a prompt**. This is upstream sampler semantics; R1 already filters `replay.is_task_error_correction` once the meta array exists.
* `prompt_only` (B2): **never a query**. Remove these tasks' rows from `sampler.indices` (`integration.filter_prompt_only_queries`) before prompt indices are built. Keep them as prompt candidates.
  * For the design's 50/50 natural/detour prompt pool, draw prompts with `integration.prompt_choice_probabilities` instead of uniformly.
* `ksp_data_kind`, `ksp_span`, `ksp_raw_length`, and `ksp_{grasp_seen,trigger,end}_raw_index`: analysis only.

All generated episodes have role `train`. Val stays the natural 5 per task. The task UID equals the natural task's UID. Demo keys keep `episode_uid = task_uid::demo_key` disjoint from natural UIDs, so self-pairing exclusion by UID still works.

**EC span.** The default `recovery` slice starts at the observation after the last perturbation action (`start = end − 5 − 1`). Under R1 (obs[k−1] → action[k]) the first supervised action is therefore the first planner action after the perturbation, and forced-open or teleport actions are never supervised. Use `--ec-span full` to keep whole episodes; then the perturbation steps are supervised, which is generally undesirable.

**Batch key `action_feasible` (B, 16).** `feasibility_sidecar` stores `action_feasible[k]` aligned with canonical `actions[k]`. The dataset must:
1. Build one logical array in replay episode order:
   * R0: raw labels;
   * R1: `raw[record.act_source_index]`, i.e. raw 1..T−1, where `record = replay.get_causal_indices(uid)`.
   * `build_logical_feasibility(replay.episodes, sidecar, records)` does this; episodes absent from the sidecar get all-True.
2. For a query row `(within, episode, task)` from `sampler.indices`, compute `s = task_data_ends[task] − task_lengths[task] + within` and `e = task_data_ends[task]`.
3. Take `logical[s : min(e, s+15·down+1) : down]` and right-pad by repeating the last element. This is identical to the native action slice and padding (`feasibility_window` / `batch_feasibility`).
4. Put the result in the sample as `action_feasible` (16,), so the default collate gives (B, 16).
5. Use it as m_{b,k} in l_b (KSP v4 §c).

## Required changes outside `datagen` (owner: dataset/training)

> Update 2026-10-11: implemented (backward compatible) in `implementation/tsbpp/` — see
> `implementation/tsbpp/KSP_INTEGRATION.md` for the final config keys. `ksp/data/ksp_batching.py` uses
> `_choose_prompt` (weighted natural/detour prompt choice). The list below is kept as the original request.


1. **`tsbpp/hdf5_replay.py`**
   * `EpisodeRef`: add `is_error_correction: bool = False` and `prompt_only: bool = False`, and reject both being True.
   * `episode_refs_from_manifests`: read `item.get("is_task_error_correction", False)` and `item.get("prompt_only", False)`.
   * `Hdf5ReplayView.__init__`: when any chosen episode is EC, add `meta["is_task_error_correction"]` and `meta["is_episode_error_correction"]` (bool, episode order = task-segment order). Always add `meta["is_task_prompt_only"]`.
   * Natural-only views keep `is_task_error_correction is None`, so R0/R1 behaviour is unchanged. The upstream sampler and `CrossEpisodeBatchedByTaskDataset` then exclude EC prompts automatically.
2. **`tsbpp/canonical_libero_dataset.py`**
   * `select_experiment_episodes`:
     * allow one natural canonical file plus generated files per task UID (apply the one-file / one-language rule to natural episodes only);
     * count quotas over natural episodes only (`integration.quota_counts`);
     * require generated episodes to be role `train`;
     * allow `expected_train_demos=None` for Tier 2's variable per-task counts.
   * After `super().__init__()` and in `shuffle_data_ordering`: drop prompt-only query rows from `sampler.indices` (`filter_prompt_only_queries`, also filtering native `prompt_indices` row-for-row) **before** `_distinct_episode_prompt_indices`.
   * In `_distinct_episode_prompt_indices`: pass `p=prompt_choice_probabilities(...)` to `rng.choice` for 50/50.
   * Add optional `feasibility_sidecar_manifest`/`_sha256`, and the `action_feasible` key described above.
3. **`tsbpp/cross_episode_batching.py`**
   * Assert no query row is prompt-only.
   * Replace `torch.randint` prompt choice with `torch.multinomial` over `prompt_choice_probabilities` for the plan's `prompt_tasks`.
4. **R1 time contract**
   * `CanonicalLiberoDataset` builds one `CausalReplayContract` from one manifest. Accept lists of `(manifest, sha256)` instead.
   * Load generated bundles (`evidence_type == "ksp_generated_post_action_v1"`) with `ksp.datagen.generated_time_contract.GeneratedPostActionContract`.
   * Combine them with `MultiCausalReplayContract`; it subclasses `CausalReplayContract`, so `Hdf5ReplayView` accepts it and `.sha256` is a combined pin.
5. **Selection**
   * `train_bpp_formal.selection_from_snapshot` hard-codes 20/5 natural episodes per task.
   * The KSP run config must add generated manifests (from `publication_<mode>.json`) and their train UIDs separately.
   * All baselines must receive the same EC data (design).
6. **Normalizer**
   * Detour actions (|a| up to 1 per axis) widen action statistics if the train normalizer is fit on them.
   * Tier 1 reuses the author checkpoint normalizer; for Tier 2 decide explicitly, and keep it the same for all methods.

## Assumptions and decisions to review

* **P1 is implemented as a commanded open**; the recovery span keeps it unsupervised. A physical "slip" with a closed command is not simulated.
* **"Planner continues from the current sim state"** means the upstream call stack is aborted at the end of the perturbation window and execution restarts at the next unsatisfied stage. The rule is: a grasp is done only if the object is held or its place is satisfied; Touch-like stages are done iff a later stage is.
* **Detours replace upstream's ±0.10 m random intermediate pose** on the dynamic stage only. Stages whose only intermediate poses are precise overrides are not detoured.
* **Feasibility is measured on commanded set-point offsets by default** (`--motion-source commanded`), because the executor clamps commands. With upstream speed 0.5 (2.5 cm/step), many natural transport steps exceed 0.015 m/step. Read `calibration_report.json` (per-criterion violation fractions, motion quantiles) before Tier 2, and adjust thresholds or use `achieved` if the natural infeasible fraction is far from the intended range. The subset script needs both kinds per task and reports shortfalls.
* **The x range is computed from all natural train+val EE positions and commanded targets in scope**, with margin 0 by default.
* **z_table** is the max top of box geoms named "table" (fallback: lowest object bottom), recorded per episode. For the labels, pass `--z-table` or take the median from generation logs.
* **Ineligible tasks (from upstream task metadata, checked by `predicates.kind_ineligibility`; summary status `ineligible`, no attempts spent).** 5 of 475 training tasks, all Chain, get no EC/B2 data:
  * 4 are original LIBERO tasks whose scripted stage is Open/Touch/TurnOn, which upstream `complete_stage` cannot script: `open_the_middle_drawer_of_the_cabinet`, `push_the_plate_to_the_front_of_the_stove`, `turn_on_the_stove`, `open_the_top_drawer_and_put_the_bowl_inside`;
  * `open_the_top_drawer` is fully replayed.

  All other tasks are eligible for P1, P3 and B2, unless a grasp reference is missing at runtime (`missing_grasp_refs` in the summary).
* **`collect_libero_chain_primitive_recovery.py` does not exist** in this repository. I reused `collect_libero_recovery.py`'s sound parts: the recording-proxy idea, canonical grasp references, the GL-context handling when closing reference envs, and log isolation.

## Untested here — verify on the server

1. Everything in `planner.py`, `runner.run_task`/`run_pool`, `RawTaskWriter`, `publish_task`, and the CLIs except argument parsing. Run `test_datagen_server.py` first.
2. robosuite/LIBERO API assumptions:
   * `env.seed`, `get_robot_state_vector`, `obj.joints[-1]` being a free joint;
   * `sim.data.get/set_joint_qpos/qvel`, `geom_rbound`, `geom_id2name`, `body_id2name`, `contact[:ncon]`;
   * `controller.output_max/control_freq/use_delta`, `objects_dict`, `obj_body_id`, `parsed_problem['goal_state']`.
3. That replacing `self.env` with the recorder is transparent to every upstream method used, and that `_add_variation_to_pose` and the two log messages still exist in the server's BPP commit (the server test asserts this).
4. GL contexts: rendering after the canonical reference env is closed, and across hard resets (watch for black or corrupt frames in the first probe demos).
5. Canonical state width equals the live env state width, so canonical grasp references are usable (an error is raised otherwise).
6. P3: table-top estimate, reachable-box sampling success rate, and post-teleport settling (no tipping or penetration).
7. P1: the forced open actually releases (`perturbation_ineffective` rate) and the regrasp succeeds.
8. Detours: success rate, `unreached_waypoints`, z-clip frequency, achieved vs nominal speed, and whether speed > 1 causes drops while holding.
9. That generated observations match `create_dataset` replays visually (orientation and image convention are the same env path, but check one demo with `vis_hdf5.py`).
10. Throughput (≤ 2 min per demo per worker), EGL device assignment, and multi-process stability.
11. Actual bytes per demo against the estimates above, before any full run.
