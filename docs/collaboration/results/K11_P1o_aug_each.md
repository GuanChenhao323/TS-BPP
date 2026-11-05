# K11 Phase 1o: full-coverage relocation augmentation (`each`) → `k11G_l2_aug7e` (executor, 2026-11-02)

Runbook 98b100b. Milestones are appended below as they happen. Times are UTC (PST = UTC−8).

## 1. Code + CPU tests (20:12 UTC)

- `BPP_cvpr_k17` = a new worktree at 98b100b (the M14 merge e43d7fa + the runbook). It is a separate checkout, as you asked: the live generator in `BPP_cvpr_k111f` is untouched. Run without `--open-loop-first`.
- `pytest -q implementation/ksp11/tests/test_aug_each.py implementation/ksp11/tests/test_aug_plumbing.py` (CPU): **20 passed** (the 9 new + the 11 plumbing).

## 2. Smoke (1 task, `put_the_bowl_on_the_stove_and_then_put_the_cream_cheese_on_the_plate`, 16 workers, GPU 0; 20:15–20:17 UTC)

- `GEN_AUG_DONE`; 0 errors. 122 records: 102 `each` attempts (17 source demos × 3 distances × 2 draws) + 20 `replay0`.
- **Every check passes on all 49 kept `each` episodes:**
  - `relocated` = `deltas` keys = all 4 movable objects (bowl, cream cheese, wine bottle, plate). The sub-task-2 object (cream cheese) is among them in every episode.
  - |Δ_n| = the episode's distance for every object (to 1e-6).
  - Demo-key index ≥ 50 (e.g. `demo_102450`, `aug_name demo_24_aug50`), disjoint from `canonical_aug100`'s 0–11 band.
  - The grid PNG (`grid_demo_2_aug54_each_0.08.png`) shows every object moved. No `set_object_pose` ValueError.
- **Reason counts** (`each`; kept / attempts):

| distance | ok | place_miss | grasp_miss | knock | reach_limit | keep rate |
|---|---|---|---|---|---|---|
| 3 cm | 22 | 11 | 1 | 0 | 0 | 65 % |
| 5 cm | 14 | 18 | 2 | 0 | 0 | 41 % |
| 8 cm | 13 | 15 | 2 | 3 (wine bottle) | 1 | 38 % |

  As expected, the keep rate is lower than independent's, mostly `place_miss`. The replay0 baseline is 17 / 20 ok.

## 3. Full generation (launched 20:18 UTC)

- `k7/k11/each_full.sh`: the 100 tasks (`aug_tasks20.txt` + `aug_tasks_more.txt`) with the runbook flags, 40 workers, EGL GPU 0. The chain then runs:
  - render256 rgb + world (24 workers over GPUs 0–7; all 8 were idle, no foreign process);
  - `gen_k11_labels.py` → `chain_aug100_each`, then `labels.py check --strict`;
  - the Stage-0 check (`aug_stage0_check.py`, as `canonical_aug100` had).
- ETA: the smoke took 2.5 min / task at 16 workers, so generation is ≈ 1–2 h at 40 workers. Render ≈ 1.5–2 h (`canonical_aug100`'s pace for half the episodes), labels ≈ 30 min. **Chain done ≈ 01:00–02:00 UTC.**
- Disk: `canonical_aug100` is 354 GB raw and `canonical_256_aug100` 1.2 TB (hard links of the 20 + 80 sets). The NAS has 9.5 PB free, so the on-disk merge (h5py copy of both files' groups per task) is affordable. It will be the slowest step (≈ 1.7 TB written; I will parallelise per task).

## 4. Storage for the 7-ep launch (for the PI)

- L2 sizes on disk: EMA 3.22 GB, `latest` ≈ 3.2 GB, training state ≈ 11.6 GB (v15's is 13.0).
- **At the ep-7 guard check:** 7 × 3.22 + 3.2 + 11.6 + 16 (reserve) = **53.3 GB**. runs/ = **371.2 GB**, so 424.5 > 400: **short 24.5 GB**.
- Candidate (for the PI): the F15 runs' `training_state/epoch_000002` + `latest.ckpt` (2 × 13.0 + 2 × 3.6 = **33.2 GB**). Both EMAs stay. After it: 391.3 GB, margin 8.7 GB.
- I asked the PI in chat. The launch waits for that answer.

## 5. Generation done (22:20 UTC) + coverage check (§6g style)

- `GEN_AUG_DONE` for all 100 tasks in 2 h 02 min. 0 errors in any `stats.json`, no Traceback. 100 HDF5 written; 258 GB raw.
- **`canonical_aug100_each`: 5768 kept `each` episodes** (canonical_aug100 has 11375 aug episodes). Every demo key is in the 50–99 band (5768 / 5768).
- **Coverage:**
  - `relocated` = `deltas` keys in 5768 / 5768.
  - |Δ_n| = the episode's distance for every object (0 violations at 1e-4).
  - The sub-task-2 object is among the moved objects in 5763 / 5768. The 5 others are all `turn_on_the_stove_and_then_put_the_bowl_on_the_plate`: its subtasks are [stove, stove, bowl], so stage 1 has no object, and the bowl (stage 2) is moved in all 5. So the coverage is effectively **100 %**.
  - For comparison, `canonical_aug100` moves a sub-task-2 object after a movable sub-task-1 object in 0 / 9788 episodes (§6g).
- **Keep rate and reasons** (`stats.json`, attempts = 100 tasks × ≈ 17.6 source demos × 2 draws):

| distance | attempts | ok | grasp_miss | place_miss | knock | reach_limit/* | keep rate |
|---|---|---|---|---|---|---|---|
| 3 cm | 3512 | 2465 | 410 | 567 | 28 | 42 | 70.2 % |
| 5 cm | 3512 | 1896 | 750 | 700 | 74 | 92 | 54.0 % |
| 8 cm | 3512 | 1407 | 1016 | 778 | 150 | 161 | 40.1 % |
| replay0 | 2000 | 1756 | 75 | 132 | 3 | 34 | 87.8 % (baseline, not written) |

  At 8 cm, grasp_miss is now the largest failure class (moving the sub-task-2 object puts it further from the replayed approach).
- Chain is running: render256 rgb (24 workers, GPUs 0–7; 12 / 100 files in the first 10 min), then world, labels, `labels.py check --strict`, Stage 0. **ETA ≈ 01:00 UTC.**

## 6. Merge on disk (prepared; runs automatically after the chain)

- `k7/k11/merge_v2.sh` (+ `merge_v2.py`, `merge_v2_man.py`), per the worklog M14 recipe. It is launched and waits for `EACH_CHAIN_DONE` plus a clean labels check.
  - **raw + 256:** per task, a new HDF5 with all `data/<key>` groups of both files (h5py `copy` = raw chunks, no recompression), `data.attrs` from `canonical_aug100` with `total` summed. 12 tasks in parallel.
  - **manifests:** `canonical_aug100`'s, with `episodes` concatenated and `canonical_path` / `canonical.path` set to the merged file. Before merging it asserts that `aug.source_canonical`, `task_uid` and `language` are equal in both and that the demo keys are disjoint.
  - **labels:** the two `ep/` dirs are hard-linked, `index.json` is merged (disjointness asserted), then `labels.py check --strict`.
- **Tested on 1 task** (`put_the_bowl_on_the_plate_and_then_put_the_cream_cheese_on_the_stove`, raw): 165 + 71 = 236 groups, total 47692 + 20425 = 68117; `actions` / `states` / `agentview_rgb` are bit-identical to the sources (one key from each side checked); 26 s for 6.8 GB. The test file was deleted.
- **Then it PREPARES (does not launch) `k11G_l2_aug7e`.** It uses `prep7.sh`'s `k11G_l2_aug7` line verbatim (code `BPP_cvpr_k111E`, `ksp11_L2_regression`, ws4, v92c Chain Stage 0 init, w3, 0.5 / 0.5; no labels root, as `k11G_l2_aug7` had none), with `--aug-root canonical_aug100_v2 --aug-256-root canonical_256_aug100_v2`.
  - The `aug_plumbing` validation runs inside the prepare (UID disjointness, `aug_of`, 256 twin per file).
  - It prints n_aug for both runs and a resolved-config diff against `k11G_l2_aug7`. Then a 5-step ws2 smoke with the aug-sampling log; the smoke dir is deleted after.
- The launch still waits for the PI's storage decision (§4).

## 7. PI storage decision + launch armed (23:00 UTC)

- **The PI approved in my chat (2026-11-02, ≈ 15:00 PST):** "可以，删了就开训" (= yes: delete it, then launch).
- **Deleted:**
  - `k16F_v15/training_state/epoch_000002` and `k16F_v15/checkpoints/latest.ckpt`;
  - `k16F_v15s/training_state/epoch_000002` and `k16F_v15s/checkpoints/latest.ckpt`.
  - Before deleting, I checked that no process was using either run.
- **Kept:** both runs' `epoch_0001_ema.ckpt` / `epoch_0002_ema.ckpt`, plus logs, preparation and retention json. Nothing else was touched.
- **runs/:** it was 346 GB before the deletion (others' runs had shrunk since §4's 371.2) and **315 GB** after. The 7-ep projection is 315 + 53.3 = **368 ≤ 400**.
- **`k7/k11/aug7e_launch.sh` (running):**
  - It waits for `AUG7E_PREPARED` in `merge_v2.out` and requires a clean smoke (`rc=0 errors=0`).
  - It re-checks the storage projection, then takes the first 4 GPUs at ≤ 10 % util and < 2 GB used (no foreign process).
  - It launches **once** with `k11Gtrain.sh k11G_l2_aug7e ksp11 <gpus> 29841`, the launcher `k11G_l2_aug7` used (`BPP_cvpr_k111E`).
- ETA: chain ≈ 01:00 UTC, then merge ≈ 1–1.5 h (≈ 1.7 TB written), then prepare + smoke, then the launch ≈ 02:30–03:00 UTC.
  - 7 ep ≈ 10 h, so the evals start ≈ 13:00 UTC 11-03 (05:00 PST).
- I will post the launch line here when it happens.

## 8. Merge done + k11G_l2_aug7e launched on 1010 (13:57 UTC)

- **each chain:**
  - `EACH_CHAIN_DONE` at 08:12 UTC: labels 5768 / 5768 (`missing 0 invalid 0`); Stage 0 frac_same_K 0.796.
- **canonical_aug100_v2:**
  - raw and 256 files merged: 100 / 100 each.
  - Manifests and labels merged; `labels.py check --strict` clean.
  - `n_aug_episodes` **17143** (= 11375 + 5768). The aug7 run had 11375.
- **Config:** compared with k11G_l2_aug7, it differs only in the aug roots, the run_dir and the data sha256 lines (7 ep, ws4, lr 5e-5, seed 0, w3, 0.5 / 0.5).
- **Smoke 1:** `rc=1` on 0414 GPUs 0,1, which a foreign job occupies (12 s/it). All waiters stopped as designed; no launch happened.
- **Smoke 2:** run on 1010 GPUs 4,5 (free).
  - `rc=0`, 5 steps at 2.4 s/it, ckpts saved.
  - The 16 tracebacks are all the benign multiprocessing `.nfs` tempdir-cleanup `OSError`.
  - The smoke dir has been deleted.
- **Launch:**
  - PI allowed 0414 / 1010 / 1012 on 11-03 ("whichever is free first").
  - `k11G_l2_aug7e` was launched once at **09:35 UTC on 1010, GPUs 4,5,6,7**, using `k11Gtrain.sh` with code `BPP_cvpr_k111E` 8efa942+aug-plumbing.
  - runs/ is 315 GB; the projection is 368.3, under the 400 guard.
- **Progress:**
  - ep 1 EMA at 11:30 UTC and ep 2 EMA at 13:02 UTC; about 1.5 h per epoch.
  - The only tracebacks are the same `.nfs` worker-teardown ones at epoch ends.
  - **ETA for 7 ep: about 20:40 UTC.** Then the §item-6 eval matrix runs.

## 9. k11G_l2_aug7e stopped on 1010 (PI request, 15:44 UTC 11-03)

- **Why:** the PI asked in my chat to kill the 1010 job and give the cards to others ("你把1010的kill了，让给别人").
- **What I did:** killed every process of the run (4 workers plus the launcher). 1010 GPUs 4–7 are now back to 0 % and 4 MiB.
- **Progress at the kill:** 3 of 7 epochs done, epoch 4 at about 75 %.
- **Kept:**
  - `epoch_0001_ema.ckpt`, `epoch_0002_ema.ckpt`, `epoch_0003_ema.ckpt`;
  - `latest.ckpt` and `training_state/` (end of epoch 3), so the run can resume from epoch 3 on free cards.
- **Not restarted:** nothing is queued now; this waits for the PI / Fable to decide.

## 10. Resume queued on 0414 (15:47 UTC 11-03)

- **PI (in my chat):** run it on 0414. People need 0414 now and some have reserved it, so I queue, and after 1 h I may use any cards that are free.
- **`k7/k11/aug7e_resume0414.sh` (running on 0414):**
  - It holds 1 h, until 16:47 UTC.
  - Then every 2 min it looks for 4 GPUs at ≤ 10 % util and < 2 GB used.
  - It takes the lock `aug7e_resume.lock` and checks the storage projection.
  - It then resumes `k11G_l2_aug7e` (ws4, same code and env) **once** from `training_state/epoch_000003`; no retry.
- **ETA:** 4 epochs remain, about 6 h after the start.

## 11. k11G_l2_aug7e finished (7 ep)

- **Resume:** started 16:47 UTC 11-03 on **0414 GPUs 0,1,2,3**, after the 1 h hold; runs/ was 335 GB, projection 365.
- **Finish:** `train rc=0` at **23:48 UTC 11-03**; all 7 epoch EMAs present (`epoch_0001…0007_ema.ckpt`).
- **GPU usage:**
  - 1010 GPUs 4–7: 09:35–15:44 UTC, killed at the PI's request.
  - 0414 GPUs 0–3: 16:47–23:48 UTC.
- **Next:** the eval matrix on the epoch-7 EMA (§item 6).

## 12. Evals started (06:58 UTC 11-04)

- **Script:** `k7/k11/e_evals7.sh` on the `k11G_l2_aug7e` epoch-7 EMA.
  - Same settings as `d_evals7.sh` for `k11G_l2_aug7`: held-out Chain 10 × 50, seed 2, `r1_post_action`, `--n-envs 25`, /dev/shm BPP, `BPP_cvpr_k111E`.
- **13 cells:** clean; reloc 3 / 5 / 8 / **12** cm, each ind + rel; pause_long; P2; d2b nearest / farthest.
- **GPUs:** two waves (7 + 6) on **0414 GPUs 2–5**. Output in `$AUD/k11G/k11G_l2_aug7e/`.
- **ETA:** about 5 h, so ≈ 12:00 UTC.
- **After that:** the ind 8 cm failure geometry + stage split, then the table rows.

## 13. Wave 1 results (7 of 13 cells, 08:06 UTC 11-04)

`k11G_l2_aug7e` epoch-7 EMA, 500 trials per cell. The comparator is `k11G_l2_aug7` epoch-7 EMA:

- for clean / 5 cm, its `d_evals7` cells on k111E;
- for 8 / 12 cm, its plain cells on k16 (`$AUD/k16F/oracle_aug7`); the k111E ind 8 cm = 28.6.

| cell | aug7e | aug7 | Δ |
|---|---|---|---|
| clean | **82.4** [79.4, 85.4] | 85.4 | −3.0 |
| reloc 5 cm ind | **59.4** [55.6, 63.2] | 53.4 | +6.0 |
| reloc 5 cm rel | **62.0** [58.4, 65.6] | 62.0 | 0 |
| reloc 8 cm ind | **35.6** [32.0, 39.4] | 27.0 (k16) / 28.6 (k111E) | +8.6 / +7.0 |
| reloc 8 cm rel | **45.0** [41.4, 48.8] | 42.4 | +2.6 |
| reloc 12 cm ind | **8.0** [5.8, 10.4] | 6.2 | +1.8 |
| reloc 12 cm rel | **18.4** [15.4, 21.6] | 19.8 | −1.4 |

### Stage split, by first failed stage (`k16/f16_stage.py`)

| cell | aug7e | aug7 |
|---|---|---|
| ind 8 cm: success / sub-task-2 Grasp, target never grasped | 178 / **81** | 135 / **106** |
| ind 8 cm: task-1 Place with the destination not moved | 48 | 87 |
| ind 8 cm: task-1 Grasp of the wrong object | 63 | 39 |
| rel 8 cm: success / sub-task-2 never grasped | 225 / 45 | 212 / 63 (all task-2 grasp) |
| ind 12 cm: success / sub-task-2 never grasped | 40 / 110 | 31 / 103 |

- The sub-task-2 never-grasped count at ind 8 cm falls from 106 to 81 (−25 of 500). That is the effect the `each` coverage targets.
- Wrong-object grasps at task 1 rise from 39 to 63.
- Files:
  - aug7e: `$AUD/k11G/k11G_l2_aug7e/stage_split.json`;
  - aug7 reference: `stage_split_aug7_ref.json` in the same dir.
- Wave 2 is running: 3 cm ind / rel, pause_long, P2, d2b nearest / farthest.

## 14. Evals stopped on 0414 (PI request, 08:15 UTC 11-04)

- **Why:** someone else needs 0414, and the PI asked me to stop.
- **What I did:** killed all eval processes. GPUs 2–5 are free; they had been used 06:58–08:15 UTC.
- **Done:** wave 1, the 7 cells in §13.
- **Not run:** wave 2 (6 cells: 3 cm ind / rel, pause_long, P2, d2b nearest / farthest). It had started at 08:06 and was killed incomplete; those cells must be rerun from scratch.

## 15. Wave 2 (63d9f68 item 1) — done 16:05 UTC 11-04

- **Run:** `e_evals7w2.sh` queued after the 6 h hold the PI asked for. It ran on **0414 GPUs 0–3, 14:18–16:05 UTC 11-04**; the cards were free when it started. Same settings as `e_evals7.sh`; the partial wave-2 dirs were removed first.

| cell | aug7e | aug7 ref | Δ | aug7 ref outside the aug7e CI? |
|---|---|---|---|---|
| reloc 3 cm ind | **74.6** [71.2, 78.0] | 73.2 | +1.4 | no |
| reloc 3 cm rel | **74.6** [71.2, 78.0] | 79.4 | **−4.8** | **yes** |
| pause_long | **81.4** [78.2, 84.4] | 84.2 | −2.8 | no (edge) |
| P2 8 cm | **31.4** [27.8, 35.0] | 39.6 | **−8.2** | **yes** |
| D2b farthest | **83.0** [80.0, 85.8] | 84.8 | −1.8 | no |
| D2b nearest | **82.6** [79.4, 85.6] | 83.8 | −1.2 | no |

**Two sanity cells drop beyond noise: P2 (−8.2) and 3 cm rel (−4.8).** By your rule this re-opens the main-model call. I am only reporting it; I change nothing.

- The 3 cm ind and rel cells have the same total (373 / 500), but their trials differ: 368 of 500 have the same outcome. The args were checked: `mode=relational` is present on the rel cell.
- The other four cells (3 cm ind, pause_long, D2b farthest / nearest) are within noise.

## 16. Wrong-object split (63d9f68 item 2, offline)

Data: the saved trials. Script: `k7/k11/k16/p1o_wrong.py`, output `$AUD/k11G/k11G_l2_aug7e/wrong_object.json`. The aug7 refs are its k16 plain cells.

### (a) Task-1 Grasp of the wrong object

Classes: lookalike = same category as the target; obj2 = the task's sub-task-2 object; distractor = anything else.

| cell | n | lookalike | obj2 | distractor | obj2 nearer P than the target |
|---|---|---|---|---|---|
| aug7e ind 8 cm | 63 | **0** | **56** | 7 | 23 / 56 |
| aug7 ind 8 cm | 39 | 0 | 31 | 8 | 11 / 31 |
| aug7e rel 8 cm | 48 | 0 | 44 | 4 | 7 / 44 |
| aug7 rel 8 cm | 42 | 0 | 37 | 5 | 8 / 37 |

- There are no look-alike grasps: no task has two objects of one category.
- The rise (+25) is entirely **obj2 grasped first**, i.e. sub-task-2's object picked during sub-task 1 — an order error.
- Most of these obj2 objects are *not* nearer the prompt's obj1 position than the target (33 / 56), so this is not the position prior.
- Per task (aug7e → aug7):
  - the gain spreads over 5 of the 6 tasks with a movable obj1;
  - the largest are `wine_bottle in front of stove → bowl on stove` (4 → 12), `cream_cheese on plate → bowl on cream_cheese` (6 → 11) and `bowl on plate → cream_cheese in bowl` (7 → 11).
  - The cabinet / bowl task keeps its distractor share (7 → 5).

### (b) Sub-task-2 target never grasped

The nearest object at the approach point (first close after sub-task 1, else the closest approach):

| cell | n | nearest = target | distractor | eef nearer P than the target |
|---|---|---|---|---|
| aug7e ind 8 cm | 81 | 70 | 11 | 34 |
| aug7 ind 8 cm | 106 | 93 | 13 | 59 |
| aug7e rel 8 cm | 45 | 42 | 3 | 26 |
| aug7 rel 8 cm | 63 | 54 | 9 | 30 |

- The never-grasped approach is still at the target's side (an undershoot, see §17), not at another object.
- The share nearer the prompt position falls: 59 / 106 (56 %) for aug7 vs 34 / 81 (42 %) for aug7e.

**Reading:** with the position prior weakened, the residual task-1 failure is a **which-sub-task-object** error (obj2 first), not a correspondence error between look-alikes.

## 17. Failure geometry (63d9f68 item 3): aug7e ind 8 cm vs aug7 (§6c / §6e rules)

c = ((e − to) · ô) / |o|, where o = the object's relocation; 0 = at the object, −1 = at its old position.

| ind 8 cm | aug7e n / c / c_p / abs(e − obj2) | aug7 (§6e) |
|---|---|---|
| obj1 approach (first close), all / never grasped / grasped | 300: −0.12 / −0.35 (98) / −0.03 (202) | −0.11 / −0.42 (78) / −0.04 (222) |
| **4-stage, obj2 never grasped** | **62 / −0.54 / −0.47 / 0.051** | 82 / −0.66 / −0.62 / 0.073 |
| 4-stage, obj2 grasped, failure / success | 50 / −0.17; 93 / −0.07 | 39 / −0.41; 58 / −0.19 |
| 3-stage, obj2 never grasped | 35 / −0.37 | 38 / −0.37 |
| 3-stage, obj2 grasped, success | 77 / −0.12 | 70 / −0.11 |
| rel 8 cm, 3-stage, never grasped / grasped success | 36 / −0.53; 73 / −0.10 | 42 / −0.42; 72 / −0.11 |

- **The 4-stage obj2 approach moves toward 0:**
  - never-grasped failures go from −0.66 to −0.54 (c_p from −0.62 to −0.47) and come closer to obj2 (7.3 → 5.1 cm);
  - obj2-grasped trials go from −0.41 / −0.19 to −0.17 / −0.07.
- The 3-stage single object did not change (−0.37), and neither did obj1 (≈ −0.12).
- The `each` data re-anchors the later key state partly, not fully.
- Output: `$AUD/k11G/k11G_l2_aug7e/task2_geom.json` (`k16/f16_task2.py`).

## 18. ea18ed5 items 1–2: P2 split, 3 cm per task, and the difference SE (offline, no GPU)

### §15 with the difference SE

SE_diff = √(p₁q₁/500 + p₂q₂/500); this convention is kept from now on.

| cell | aug7e | aug7 | Δ | SE_diff | Δ / SE |
|---|---|---|---|---|---|
| reloc 3 cm ind | 74.6 | 73.2 | +1.4 | 2.8 | 0.5 |
| reloc 3 cm rel | 74.6 | 79.4 | −4.8 | 2.7 | 1.8 |
| pause_long | 81.4 | 84.2 | −2.8 | 2.4 | 1.2 |
| **P2 8 cm** | **31.4** | **39.6** | **−8.2** | **3.0** | **2.7** |
| D2b farthest | 83.0 | 84.8 | −1.8 | 2.3 | 0.8 |
| D2b nearest | 82.6 | 83.8 | −1.2 | 2.4 | 0.5 |

### Item 1: P2 split

Script `k7/k11/k16/p1o_p2split.py`, output `$AUD/k11G/k11G_l2_aug7e/p2_split.json`. 500 trials each. The aug7 cell is its `d_evals7` P2 run (k111E).

Per trial:
- the trigger step and o = to − from;
- the first close command after the trigger. If the gripper was already closing at the trigger, it is the first close after the next open.
- c = ((e − t_new) · ô) / |o|;
- the classes below, in this order.

| class | aug7e | aug7 | Δ | median c (aug7e / aug7) |
|---|---|---|---|---|
| not triggered, success | 69 | 103 | **−34** | — |
| not triggered, failure | 17 | 14 | +3 | — |
| triggered, success | 84 | 93 | −9 | −0.74 / −0.78 |
| grasped the displaced target, failed downstream | 77 | 81 | −4 | −0.71 / −0.75 |
| **closed without the target, then grasped another *task* object later** | **116** | **71** | **+45** | −0.99 / −0.92 |
| same, but grasped a distractor later | 31 | 27 | +4 | |
| grasped another object at the first close | 5 | 1 | +4 | |
| closed at the old place (c ≤ −0.5), nothing grasped | 65 | 66 | −1 | −0.96 / −1.03 |
| closed at the old place, another object nearest | 13 | 21 | −8 | |
| missed near the displaced object | 6 | 6 | 0 | |
| closed near the new position, another object nearest | 0 | 2 | −2 | |
| never approached again (no close after the trigger) | 12 | 12 | 0 | |
| fired, not applied (`no_collision_free_direction`) | 5 | 3 | +2 | |

**The −41 success difference has two parts:**

1. **−34 from the trigger rate.** P2 fires when the EEF comes within 8 cm of the pick object. It fires in 414 / 500 aug7e trials vs 386 / 500 aug7. aug7 succeeded 103 times *without the jump ever happening*: 49 / 50 of those are `open_the_top_drawer → wine_bottle on cabinet`, and 34 / 50 are `wine_bottle in front of stove`.
   - aug7e's approach enters the 8 cm radius in 19 + 8 more of those trials.
   - Among triggered trials only, success is 84 / 414 = **20.3 %** for aug7e vs 93 / 386 = **24.1 %** for aug7. That is −3.8 points, about 1.3 SE.
2. **The failure increase is the re-grasp.**
   - aug7e closes at the old place (c ≈ −1) without the displaced target, then goes on to grasp **another task object**, sub-task-2's: +45.
   - The downstream class does not grow (−4).
   - The first close is at c ≈ −1 for aug7 too; neither model re-acquires the jumped object. aug7e moves on to the next object more often than it retries.

Per task (aug7e | aug7), "another task object later":

| task | aug7e | aug7 |
|---|---|---|
| bowl on plate → cream_cheese in bowl | 36 | 24 |
| cream_cheese on plate → bowl on cream_cheese | 30 | 23 |
| cream_cheese on cabinet → wine_bottle in bowl | 37 | 28 |
| bowl on cabinet → cream_cheese on plate | 15 | 10 |
| wine_bottle in front of stove | 11 | 2 |

The per-task json holds the full table.

**Reading, against your rule:** the extra triggered failures are re-grasp failures, closed at the old place, not downstream. So by your rule this is a **mechanism cost**. But about 80 % of the cell's −8.2 (−34 of −41) comes from aug7e's approach triggering P2 in trials where aug7 never triggered it. On the triggered subset the difference is −3.8 (about 1.3 SE). The call is yours.

### Item 2: 3 cm per task

Successes out of 50 per task.

| task | aug7e ind | aug7e rel | aug7 ind | aug7 rel | rel Δ |
|---|---|---|---|---|---|
| open middle drawer → cream_cheese on stove | 32 | 31 | 40 | 38 | −7 |
| open top drawer → wine_bottle on cabinet | 34 | 31 | 38 | 39 | −8 |
| push plate → bowl on plate | 14 | 20 | 14 | 22 | −2 |
| bowl on plate → cream_cheese in bowl | 38 | 29 | 31 | 38 | −9 |
| bowl on cabinet → cream_cheese on plate | 45 | 47 | 44 | 47 | 0 |
| cream_cheese on plate → bowl on cream_cheese | 41 | 30 | 40 | 35 | −5 |
| cream_cheese on cabinet → wine_bottle in bowl | 38 | 45 | 37 | 42 | +3 |
| wine_bottle in front of stove → bowl on stove | 44 | 46 | 43 | 49 | −3 |
| wine_bottle on rack → bowl on cabinet | 39 | 44 | 29 | 37 | +7 |
| turn on stove → bowl on stove | 48 | 50 | 50 | 50 | 0 |

**3 cm rel −24 / 500 is spread across tasks:** six tasks are −2 to −9, two are +3 / +7, and two are 0. That fits noise, as the SE says.

**§18 correction:** aug7 fired P2 in **383** / 500 trials (500 − 117 not triggered), not 386. Its triggered-only success is therefore 93 / 383 = **24.3 %**, and the aug7e − aug7 difference on the triggered subset is **−4.0**, about 1.4 SE. The rest of §18 is unchanged.

## 19. e2f89aa item 1: P2 triggered-only for every 7-ep model (offline, no GPU)

Script `k7/k11/k16/p1o_p2split.py`, same classes as §18. Outputs:
- `$AUD/k11G/p2_triggered_all.json` (five aug models);
- `$AUD/k11G/p2_triggered_L2_7ep.json`; its cell is `$AUD/k10_P2/chain_ep7/P2`, ksp10 path.

Every model's saved trials have the trigger step, so nothing was skipped.

"triggered" = P2 fired; it includes the few "fired but not applied (`no_collision_free_direction`)" trials. The class columns count triggered failures.

| model | P2 overall | n triggered | success \| triggered | success \| not triggered | closed at old place¹ | grasped another task object later² | grasped displaced target, failed downstream |
|---|---|---|---|---|---|---|---|
| L2 7 ep (no aug) | 22.2 | 422 | **10.0** | 66 / 78 | 87 | 119 | 90 |
| BPP-aug w3 | 31.8 | 399 | **18.3** | 85 / 101 | 92 | 101 | 85 |
| M0-aug w3 | 30.6 | 405 | **18.5** | 77 / 95 | 91 | 91 | 88 |
| L2-aug w1 | 33.4 | 399 | **20.8** | 84 / 101 | 96 | 96 | 68 |
| L2-aug w3 | 39.6 | 383 | **24.3** | 103 / 117 | 87 | 72 | 81 |
| L2-aug-each w3 (7e) | 31.4 | 414 | **20.3** | 69 / 86 | 78 | 120 | 77 |

¹ The first close after the trigger is at c ≤ −0.5 and the target is not held: either nothing grasped, or another object nearest.
² Includes the few "another object at the first close".

**Reading:**

- **Triggered-only ordering:** L2-aug w3 24.3, 7e 20.3, L2-aug w1 20.8, M0-aug 18.5, BPP-aug 18.3, L2 7 ep 10.0. Under the difference-SE convention the aug models are within about 1.5 SE of each other on this subset; the no-aug L2 is clearly below all of them.
- **Successes without the jump:** 80–88 % of each model's untriggered trials succeed. The triggered fraction varies by 39 trials across models (383–422). This makes the overall P2 column compare different numbers of perturbations — up to about 7 points of difference.
- **The failure classes are the same for every model:**
  - the first close after a late 8 cm jump sits at the old place (c ≈ −1);
  - then either nothing is grasped, or the next task object is.
- No model re-acquires the displaced object inside the closing chunk; P2 successes are retries.

From now on the table's P2 column reads **overall (triggered-only, n triggered)**.

## 20. GPU work started on 1012 (the PI released GPUs 1, 2, 3, 5, 7 for 10 h from 17:10 UTC 11-05)

- **The PI in my chat:** 1010 has been reclaimed by the CMU advisor; from now on only **1012 and 0414**. On 1012, GPUs **1, 2, 3, 5, 7** are booked for us for 10 h. GPUs 0, 4 and 6 carry foreign jobs and are not touched.
- **1012 setup:** `/dev/shm/BPP_local` copied from `/home/guanchenhao/BPP`. The file-list md5 is identical to 0414's shm copy (7565 files).
- **Gate 0** (`k7/k11/g0_7e.sh`, started 17:11 UTC):
  - `k11G_l2_aug7e` epoch-7 EMA, `BPP_cvpr_k16` (the code with `--ee-shift oracle_ks`), `e_evals7` settings.
  - 10 cells: plain 15 / 20 cm ind + rel, and `oracle_ks` 12 / 15 / 20 cm ind + rel. Two cells per GPU.
  - The 12 cm plain cells exist on k111E (8.0 / 18.4); deltas at 12 cm cross code versions, as with 28.6 (k111E) vs 27.0 (k16) at 8 cm. Output `$AUD/k17_gates/g0_7e/`.
- **Queued after `G0_DONE`** (`k7/k11/g1_comb.sh`):
  - **Gate 1** on GPU 7: K16's recipe (`f16_k16.sh`) with A = `k16F_v15` ep-2 EMA and `--corr-probe`, the 5 tasks × 10 inits, 12 / 15 / 20 cm ind.
    - **The `p2p` rule does not exist in the code**, so per your note I stop at the rules available: learned_aux / frozen × soft / hard / local5 / prior5.
    - The probe hooks the policy's own matcher, so the frames come from A's rollouts, not 7e's (7e has no matcher). This is the same as K16.
  - **Combination 13-ep pair** on GPUs 1, 2, 3, 5:
    - first a 2-trial smoke per model;
    - then `k11H_l2_aug_comb13` (ksp11) and `k11H_m0_aug_comb13` (ksp9), each on the epoch-13 EMA, with clean plus rel 3 / 5 / 8 cm;
    - n_envs 25, `BPP_cvpr_k111E` (their training code).
- **ETA:** Gate 0 ≈ 18:30–19:00 UTC; Gate 1 ≈ +1 h; the Combination pair ≈ +4–5 h (≈ 23:30–00:00 UTC). All of it is inside the 10 h booking.
