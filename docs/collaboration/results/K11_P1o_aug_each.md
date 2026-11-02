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
