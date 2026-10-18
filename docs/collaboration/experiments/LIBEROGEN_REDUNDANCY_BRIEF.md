# LIBERO-Gen redundancy generator — implementation brief (Fable, 2026-10-17 23:40 PDT)

Purpose (spec §16.4 / advisor request): generate REAL redundant demonstrations in the simulator — pauses, hesitation,
detours, non-uniform speed, (stretch) re-grasps — for the 10 held-out Chain tasks, to be used as **evaluation prompts**
(BPP's protocol: the prompt comes from a different object configuration than the rollout). They replace / extend the
time-warp prompt transforms (pause_long, speed_0.5, retry, mixed) with physically executed redundancy, including types
no augmentation anticipates (detours, re-grasps). Later (secondary) the same generator can produce redundant TRAINING
demos for the 311 training tasks; not now.

Implementer: Opus 5.5 on `cvpr27-v10`. Runs on the server (LIBERO + EGL); here only CPU tests. Executor runs the pilot.

## 0. Non-negotiables
- No edits to BPP code (`behavior_prompting/`), to `implementation/ksp9/`, or to the model code. New code lives in
  `tools/liberogen/` (+ a small, backward-compatible `--files` option in `tools/data256/render256.py plan`).
- The generator is used by SUBCLASSING `TaskDemonstrationGenerator`
  (`behavior_prompting/train_network/scripts/libero/generate_demonstrations.py`); its `finalize()` writes the standard
  LIBERO HDF5 (states / actions / 128 obs) — we do not write HDF5 ourselves.
- Every generated demo must pass the generator's own success checks (predicates, settle, fall check); failures are
  dropped as the generator does. Seeds: `start_demo_idx` ≥ 1000 so object configurations never coincide with the
  task's existing 50 demos (env.seed(demo_idx) sets the object placement).
- Determinism: one `np.random.default_rng(hash((task_uid, demo_idx, type)))` per demo for every redundancy draw.
- Every parameter you had to choose: `# FABLE-REVIEW` + the worklog (`docs/collaboration/worklog/2026-10-17_opus_ksp10.md`,
  new section "liberogen redundancy").

## 1. Redundancy types (one type per demo; `mixed` = several)
Hooks: override `move_to_pose`, `grasp_object`, `release_object` (small methods; `move_from_to` is NOT overridden) and
track, per demo, a `segment` counter / tags so the subclass knows which call it is in:
- the FIRST `move_to_pose` of a `move_from_to` (intermediate pose; `enable_early_termination=True`, called from line
  ~1667) → tag `intermediate`;
- the pregrasp move (`enable_early_termination=True`, no `check_stage`, called from ~1896) → tag `pregrasp`;
- the final target move (`check_stage` set or `pos_threshold` given, ~1920) → tag `target` (contact: never slowed by
  >1.0 nor hesitated);
- `set_down_object`'s move (~2042) → tag `setdown` (contact; untouched).
Detect the tag from the call signature inside the override (kwargs); if ambiguous, log and treat as `intermediate`.
`_hold(n, close_gripper)`: n steps of `env.step([0,0,0,0,0,0, ±1])` (gripper command unchanged). All offsets in metres.

| type | what, exactly | FABLE-REVIEW ranges |
|---|---|---|
| `pause` | 2–3 holds per demo at: after the pregrasp pose is reached; after `grasp_object` succeeds (before lifting); after the intermediate pose of the carry; after `release_object`. Pick 2–3 of these uniformly; hold n ∈ {20, 40, 60, 80} steps | same range as the training pause augmentation (1–4 chunks) |
| `hesitate` | on `pregrasp` (and `intermediate` when not holding an object): run `move_to_pose(target, enable_early_termination=True, early_termination_distance=d_h)` with d_h ∈ [0.05, 0.12]; then retreat: target' = current − u·b where u = unit(target − current), b ∈ [0.02, 0.05], at max_pos_speed × 0.5; optional `_hold(10–20)`; then the normal `move_to_pose(target, …)`. Repeat 1–2 times. Also (50 %): the last 8 cm of the pregrasp approach at speed factor 0.4 | — |
| `detour` | before the `intermediate` move (robot free or holding): waypoint = current_pos + horizontal offset r ∈ [0.08, 0.15] in a random direction + z ∈ [0.03, 0.08] up (the generator's own `max_height` clipping applies inside `move_to_pose`); orientation = current; `move_to_pose(waypoint, enable_early_termination=True)`; then the normal call. Holding an object: r ∈ [0.06, 0.10] (collision risk; failures are filtered) | — |
| `speed` | per `move_to_pose` call sample f ∈ {0.4, 0.6, 1.0, 1.5} and scale kp_pos, kp_rot, max_pos_speed, max_rot_speed by f; f ≤ 1.0 only on `target` / `setdown` | — |
| `regrasp` (stretch, last) | override `grasp_object`: after a successful grasp → `release_object` (open), `_hold(10)`, lift 3 cm (`move_to_pose(current + [0,0,0.03])`), move back to the grasp pose corrected by the object's displacement since the first grasp (`get_object_pose` before / after), grasp again. If the object fell over / moved > 3 cm, abort the demo (failure) | — |
| `mixed` | one `pause` + one `hesitate` + one `detour` + `speed` on every segment | — |

## 2. Deliverables
1. `tools/liberogen/redundant_demos.py` — CLI:
   `--bpp-root --bddl-path --suffix --config-path` (as the generator), `--tasks <chain held-out manifest glob or list of
   task names / bddl files>`, `--types pause,hesitate,detour,speed,regrasp,mixed`, `--n-per-type 10`,
   `--start-demo-idx 1000`, `--run-dir OUT`, `--resolution 128`, `--pilot` (= 1 task × 2 demos per type, prints the per-demo
   plan and step counts). Output: `OUT/<type>/datasets/<split>/<task>.hdf5` via `finalize()`, plus `OUT/<type>/plan.json`
   (per demo: seed, injected segments with their parameters, step counts) — this plan is the ground truth the audit uses.
2. `tools/data256/render256.py plan --files <list or glob>` (new, optional): plan jobs for explicit HDF5 files, output
   under `--out-root` with the same relative path from `--files-root`; everything else (worker, `--robot-invisible`, masks)
   unchanged. Existing behaviour without `--files` must be identical (test).
3. `tools/liberogen/make_manifests.py`: for each type, one converter-style manifest JSON per task mirroring the held-out
   task's record (`status: success, verified: true, canonical_published: true, task_uid, language, canonical_path →
   the 128 redundant file, episodes: [{demo_key, episode_uid, role: 'train', length, …}]`; read
   `tsbpp.hdf5_replay.episode_refs_from_manifests` and an existing CHAIN_TEST manifest for the exact fields). Check how
   `--image-root A=B` (`ksp9.imagesrc.map_path` / `swap_rgb_source`) maps the 128 path to the 256 file and lay the output
   roots out so `--image-root canonical_redundant=canonical_256_redundant` works.
4. `tools/liberogen/redundancy_audit.py`: per type and task: steps and chunks vs the task's clean demos (median ratio),
   robot-static chunk fraction (`ksp10.layout.robot_static_chunks` on the un-normalised actions), EE path length / straight
   path length (from `obs/ee_pos`), per-segment speed factors (from plan.json), success / attempt counts; Stage 0
   invariance (optional, needs a GPU + `$S0_CHAIN`): K of redundant vs clean demos of the same task (agreement rate) using
   `KSP9ObsEncoder.events` as `k10_eta_check` does. Writes `OUT/audit.md` + `audit.json`.
5. Tests (CPU, `tools/liberogen/tests/`): the redundancy plan sampler (ranges, determinism per seed, type composition),
   the waypoint / retreat geometry, the segment tagging from kwargs, manifest construction from a fake record,
   `render256.py plan --files` on temp files (no rendering). Run `pytest tools/liberogen/tests -q`.
6. Worklog section + a short `tools/liberogen/README.md` (commands for the executor: pilot → full → render → manifests →
   audit → eval).

## 3. Acceptance
- CPU tests pass; `render256.py` unchanged without `--files`.
- Executor pilot: 1 held-out task × 2 demos × 6 types generates, renders (256 + masks + world), audits, and one
  `eval_run.py --manifest <pause manifest> --n-inits 2` call runs with BPP R1@256 (prompt = the redundant demo).
- Full run: 10 held-out Chain tasks × 6 types × 10 demos (600 demos; regrasp may yield fewer).
