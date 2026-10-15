# K9 Phase 0 + Phase 1 (Stage 0 → gate G-a)

SSH executor, 2026-10-15 (UTC). Code: worktree `/home/guanchenhao/BPP_cvpr_k9`, `cvpr27-dev` df7cebf + the engineering
fixes below (head 9e53fd8 + the gate_a fix in this commit). Machine 0414 (`di-20260414171222-n5wzl`), GPUs 0–5 for
training (world size 6), GPU 6 for checks / G-a. Data: canonical_256 (`results/data256_report.md`), R1 selection.

## Headline

**G-a FAILS: Stage 0 collapses to K = 2 on both suites** — every one of the 2 475 evaluated demos (Chain 1 555 train /
50 held-out, Combination 820 / 50) has K = 2, i.e. no event boundary inside the demo. Teacher-boundary recall = 0; the
Jaccard (1.0) and k* accuracy (0.89–0.94) / overshoot (0) numbers are what an empty boundary set gives, not evidence
for the method. The collapse happens within the first ~300–500 steps (K 5.7 → 2.0 Chain, 3.7 → 2.0 Combination) while
l_gate → 0 and l_rec RISES (0.46 → 2.4–3.3). Per runbook: STOP, no tuning. The spec's prescribed first adjustment for
"collapse to K = 2" is raising λ_rec — Fable + Opus + PI decide.

## G-a (`k9_gate_a.py`, Stage 0 latest.ckpt, 5 demos per task, `--demos-per-task 5`)

| metric | Chain train | Chain held-out | Comb. train | Comb. held-out | threshold | pass |
|---|---|---|---|---|---|---|
| K median (hist) | 2 (all 1 555 = 2) | 2 (all 50) | 2 (all 820) | 2 (all 50) | Chain > Comb. | **no** |
| boundary Jaccard pause / speed | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | ≥ 0.8 | yes (trivial: no boundaries) |
| teacher boundary recall (±1 chunk) | 0.000 | 0.000 | 0.000 | 0.000 | ≥ 0.8 | **no** |
| teacher boundary precision | n/a (0 predicted) | n/a | n/a | n/a | — | — |
| comparator k* acc on D′ | 0.917 | 0.939 | 0.894 | 0.902 | ≥ 0.8 | yes (trivial at K = 2) |
| overshoot | 0.000 | 0.000 | 0.000 | 0.000 | < 15 % | yes (trivial) |
| comparator rows | 18 725 | 823 | 7 746 | 512 | | |

`gate_a.json`: passed = false (K_chain_gt_combination false, teacher_recall false). Files: `K9_P1/gate_a.json`,
`ga_chain.json`, `ga_combination.json` (server: `/data/guanchenhao/ts_bpp/audit/k9_ga/`). No K histograms / example
prompts with boundaries are attached: there are no boundaries to show.

## Stage 0 training logs (rank 0, mean per decile of the logged rows)

Chain `runs/k9_s0_chain` (2 953 steps, 17:55 → 18:17 UTC, 22 min, step 0.24–0.26 s):

| decile | steps | loss | l_rec | l_gate | l_inv | l_loc | K | K_partner | inv_unmatched | loc_acc |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1–251 | 5.156 | 0.457 | 0.138 | 3.870 | 0.690 | 5.667 | 4.167 | 2.167 | 0.264 |
| 2 | 301–551 | 3.574 | 1.206 | 0.015 | 1.765 | 0.587 | 2.167 | 2.167 | 0.333 | 0.653 |
| 3 | 601–851 | 5.086 | 2.328 | 0.000 | 2.150 | 0.608 | 2.000 | 2.167 | 1.833 | 0.154 |
| 5 | 1201–1451 | 5.368 | 2.753 | 0.000 | 2.022 | 0.593 | 2.000 | 2.000 | 2.000 | 0.000 |
| 7 | 1801–2051 | 5.279 | 2.634 | 0.000 | 2.043 | 0.602 | 2.000 | 2.000 | 2.000 | 0.000 |
| 9 | 2401–2651 | 5.866 | 3.258 | 0.000 | 2.019 | 0.589 | 2.000 | 2.000 | 2.000 | 0.000 |
| 10 | 2701–2951 | 4.994 | 2.398 | 0.000 | 1.995 | 0.601 | 2.000 | 2.000 | 1.667 | 0.150 |

Combination `runs/k9_s0_comb` (2 852 steps, 18:23 → 18:40 UTC, 17 min, step ≈ 0.20 s):

| decile | steps | loss | l_rec | l_gate | l_inv | l_loc | K | K_partner | inv_unmatched | loc_acc |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1–251 | 3.631 | 0.602 | 0.073 | 2.292 | 0.665 | 3.667 | 3.500 | 0.833 | 0.443 |
| 2 | 301–551 | 4.743 | 2.270 | 0.000 | 1.891 | 0.581 | 2.000 | 2.000 | 0.667 | 0.588 |
| 5 | 1201–1451 | 5.380 | 2.769 | 0.000 | 2.013 | 0.598 | 2.000 | 2.000 | 2.000 | 0.000 |
| 10 | 2701–2951 | 5.304 | 2.804 | 0.000 | 1.899 | 0.600 | 2.000 | 2.000 | 1.667 | 0.146 |

(full decile tables: `K9_P1/stage0_deciles.md`.) Wall time ≪ 2 h per suite (runbook bound). GPU time ≈ 2.2 + 1.7 GPU·h.

Observations for the method owners (no action taken): the gate loss reaches 0 exactly when K hits 2 and stays there;
l_rec gets WORSE as K collapses (the reconstruction term does not hold the boundaries); l_inv settles at ≈ 2.0 and
inv_unmatched at ≈ 2 per pair; loc_overshoot is 0 throughout.

Chain status = `failed` only because of the epoch-end EMA-save bug (fix 6 below) AFTER the epoch finished; its
`checkpoints/latest.ckpt` (written at the epoch end) is the one G-a used. Combination ran with the fix: `complete`.

## Phase 0

| step | result |
|---|---|
| `pytest ksp9/tests` | 53 passed incl. `test_ksp9_server.py` (11 ran, CUDA); after the fixes 56 passed + 1 skipped (CUDA test, run on CPU) |
| `pytest ksp/tests ksp7/tests -k "not server"` | 241 passed |
| BPP R1 regression (`k9_regression.py`, R1 Chain latest.ckpt, 3 batches) | **PASS**: rel. loss diff **0.0** in fp32 and bf16 on all 3 batches; strict load, no missing / unexpected keys |
| data checks (`k9_p0_data_checks.py --render-check`, Stage 0 Chain run) | t pass; a pass (prompt mask fraction 0.09–0.12; rgb arrays (…, 256, 256, 3)); **m mask alignment pass after fix 4** (motion inside / outside the mask 0.150/0.0024, 0.154/0.0040, 0.110/0.0031); r pass (raw render vs stored mask, flip none, IoU 0.963 → eval `--ksp9-mask-flip vertical`); **query-frame convention inconclusive**: best_shift [0,−1,0,0,1,−1,0,0], [−1,−1,0,0,0,−1,0,−1], [0×8] — mixed, not a consistent ±1 (thumbnail-MSE check; Stage 0 does not read query rows; must be settled before Stage 1) |
| 200-step worker smoke vs R1-config run | not run yet |
| eval plumbing smoke (+ `KSP9_DUMP_MASK` online overlay) | not run yet |

### Engineering fixes (each its own commit, all on `cvpr27-dev`)
1. `6dde944` k9_regression: loss values under no_grad (OOM on 80 GB with two autograd graphs).
2. `d8fca15` ksp9/data: augmented prompts got no numpy batch dim (pytorch_util.add_batch_dim is a no-op on numpy) and
   skipped the prompt dataset's transforms → scrambled shapes, normalizer crash at the first augmented batch. Test
   `test_augmented_prompt.py`. (`ksp/data/ksp_batching.warped_pair_prompt` has the same call; old M0_tempo path, unused, unchanged.)
3. `ef790db` data check m: mask batch dim.
4. `5345348` **masks flipped to the BPP loader's image orientation** (loader flips images upright, masks were raw):
   MaskReader (prompt / partner / query masks), eval prompt masks, query-frame check. Test `test_mask_orientation.py`.
   Before this fix the world branch masked the mirror image of the arm.
5. `89cf1bb` training-state storage budget counts the runs dir (140 GB), not the whole project (datasets ≈ 1.2 TB on the NAS).
6. `9e53fd8` epoch EMA checkpoint copies non-tensor state_dict entries (crash at the Stage 0 epoch end). Test `test_workspace_state.py`.
7. (this commit) `k9_gate_a.py`: prompt RGB and masks from canonical_256 (`ksp9_data.image_root_map` of the run, as
   eval_run `--image-root`), masks flipped like training (it read the 128 file: KeyError `agentview_robot_mask`).

Runs before fixes 2/4 were deleted and re-prepared; the G-a numbers above are from runs with all fixes.

## Not done / open
* Baselines (M0_tempo, BPP R1 @256): not started — 0414 was used for v9; 1012 fully used by another user; A100 cannot
  read the NAS and its /data is 100 % full; 1010 GPUs free but not yet approved for use (needs two symlinks).
* Phase 0 items: 200-step regression worker smoke, eval plumbing smoke with the online mask overlay.
* Query-frame convention: inconclusive (above).
