# K11 Phase 1i — Screen D (relocation-augmented mix: ours-aug vs L2-aug, + ours-aug-Zoff)

Executor report, 2026-10-20 15:40 PDT. Protocol: runbook 8efa942 + the f8929f3 amendment (aug task weight ×10).

## Setup (identical for all three runs)

- **Data:** originals plus the 20-task relocation-augmented set (2 475 episodes, `K11_P1i_aug_pilot` part 2).
  - `aug_query_frac 0.5`, `aug_prompt_frac 0.5`.
  - **`aug_task_weight 10`:** the aug tasks are drawn 10× as often, at an unchanged epoch length.
- **Training:** 2 ep, ws4 × 100 per GPU. LR 5e-5 × 4 by the native per-GPU scaling. 6 531 steps per epoch.
- **Init and inputs:** v92c Chain Stage 0. Labels `chain_train` + `chain_aug`, camera `cam_agentview_chain.npz`.
- **Code:** worktree k111E = 8efa942 + aug plumbing v3 (85be886 + `aug_task_weight`; the patch is pushed in the commit of
  this report).
- **Runs:**
  - **L2-aug:** `ksp11_L2_regression` (slow off = the ksp10 L2 twin). 0414 GPU 4–7, 0.81 s/it.
  - **ours-aug:** `ksp11_chain_aux_v11D` (v112 with obs_dropout 0; Z on, readout_offset on, v11.1c, learned_aux).
    0414 GPU 0–3, 1.26–1.40 s/it.
  - **ours-aug-Zoff:** v11D + `z_source: off` (an override yaml outside the repo,
    `audit/k11D_cfg/ksp11_chain_aux_v11D_zoff.yaml`). 1010 GPU 0–3, the user's day window.

**Realised sampling** (logged per batch via `$TSBPP_AUG_SAMPLING_LOG`):

| run | `aug_task_frac_seen` | `aug_query_frac_seen` | `aug_prompt_frac_seen` |
|---|---|---|---|
| ours-aug | 0.403 | 0.498 | 0.476 |
| L2-aug | 0.403 | 0.499 | 0.500 |

R-needed samples ≈ 30 %.

**Superseded first attempt.** The first D pair started 05:58 PDT with weight ×1, where aug tasks were 6.3 % of batches.
- It was stopped at the f8929f3 amendment.
- The ×1 ours-aug had already died at its epoch-1 save on the runs/ storage guard (397.6 / 384 GB).
- No results from it are used.

## Held-out Chain (10 tasks × 50 inits, seed 2, r1_post_action, `--n-envs 25`)

Task-stratified bootstrap 95 % CI.

| cell | **L2-aug** | **ours-aug** | ours − L2 | ours-aug-Zoff |
|---|---|---|---|---|
| clean | **64.0** [60.6, 67.6] | **57.2** [53.8, 60.6] | **−6.8** | 53.2 [49.0, 57.2] |
| reloc 3 cm independent | 50.4 [46.6, 54.2] | 43.6 [39.8, 47.4] | −6.8 | 40.4 |
| reloc 3 cm relational | 52.2 [48.4, 55.8] | 47.6 [43.4, 51.8] | −4.6 | 45.0 |
| **reloc 5 cm independent** | **35.0** [31.0, 39.0] | **26.2** [22.8, 30.0] | **−8.8** | 27.8 |
| **reloc 5 cm relational** | **40.8** [36.6, 45.0] | **34.6** [31.0, 38.2] | **−6.2** | 33.8 |
| reloc 8 cm independent (never trained) | 13.6 [11.0, 16.2] | 11.0 [8.0, 13.8] | −2.6 | 10.0 |
| knockout R | — | 53.2 [49.4, 57.0] (−4.0 vs own clean) | | 54.0 (+0.8 vs own clean) |
| pause_long | 62.6 [59.0, 66.4] | 56.0 [52.0, 59.8] | −6.6 | 54.6 |

References without augmentation (different world size, so only indicative):

| cell | L2 (v10) 2 ep ws6 | A (v11.1c) 2 ep ws8 |
|---|---|---|
| clean | 61.2 | 55.0 |
| reloc 5 cm | — | 30.0 |

## Decision rule (fixed in 8efa942)

- **Launch 7 ep:** ours-aug ≥ L2-aug + 5 on reloc 5 cm (either mode) AND clean ≥ L2-aug − 2 → **NO**.
  - 5 cm: −8.8 / −6.2.
  - clean: −6.8.
- **"The gain is the data, not the architecture":** ours-aug ≈ L2-aug (±3 everywhere) → **not this case either.**
  - ours-aug is **below** L2-aug by 4.6–8.8 points on every cell except 8 cm (−2.6).
  - Several gaps exceed the CI half-widths: clean −6.8 with CIs ±3.4; 5 cm independent −8.8.

**Reading:**
1. The augmented mix helps the fast path.
   - L2-aug clean 64.0 vs L2 61.2 without aug.
   - Its 5 cm cells (35.0 / 40.8) are the best relocation numbers of any 2-ep Chain model so far.
2. The v11 slow pathway, on the same data and steps, costs about 6–9 points on clean and on relocation.
3. With the R-needed incentive, R is load-bearing in ours-aug (knockout R −4.0), but what it carries does not help.
4. Zoff ≈ ours-aug on relocation and is 4 points lower on clean; knockout R is +0.8 there.

### Paired renders (same task / init / relocation draw, L2-aug and ours-aug disagree)

Exact replays of the logged actions; EEF deviation ≤ 3.8 mm. Note: the eval is not deterministic run to run (part 2 of
K11_P1i_aug_pilot), so a pair shares the scene, not the noise.

**reloc 5 cm, wine bottle on the rack → bowl on top of the cabinet, init 4.**
- Both models grasp the relocated wine bottle, place it on the rack, and grasp the bowl.
- L2-aug places the bowl on the cabinet (391 steps).
- **ours-aug carries the bowl to the cabinet's front edge and stops there.** The bowl hangs on the corner until timeout:
  a final-placement offset, not a wrong object.

![](K11_P1i_screen_D/l2_aug_reloc_0.05_wine_bottle_on_rack-then-bowl_on_top_init004__succ.png)
![](K11_P1i_screen_D/ours_aug_reloc_0.05_wine_bottle_on_rack-then-bowl_on_top_init004__fail.png)

Other pairs, all in `K11_P1i_screen_D/`:
- reloc 5 cm, wine bottle in front of the stove → bowl on the stove, init 28: L2 ok, ours fail.
- reloc 5 cm, cream cheese on the plate → bowl on the cream cheese, init 9: ours ok, L2 fail.
- reloc 5 cm relational, cream cheese on the cabinet → wine bottle in the bowl, init 25: L2 ok, ours fail.
- reloc 5 cm relational, middle drawer → cream cheese on the stove, init 32: ours ok, L2 fail.
- ours-aug clean vs knockout R, cream cheese on the plate → bowl on the cream cheese, init 13: clean ok, knockout R fail.

## Operational notes

- **Storage:** the runs/ guard (used + 16 GB ≤ 400 GB) was the binding constraint.
  - With the user's approval, the `training_state` of A / B / C / F224 (51 GB) was deleted; their EMA checkpoints are
    kept.
  - Later, L2-aug's own `training_state` (9 GB) was deleted after it finished, to keep the ours-aug / Zoff final saves
    from failing. This is the same class of file, and their EMA checkpoints are kept.
  - runs/ is ≈ 383 GB now; the next run needs space again.
- **1010:** used within the user's window (GPU 0–5; GPU 4–7 released on request at 08:40 PDT). Empty of our jobs at
  15:20 PDT.
- **80 more tasks:** the augmented episodes are generated (1 600 sources, `data/canonical_aug_more`). Render, labels and
  Stage 0 are still to do on 0414.
- **Step-time profile:** the per-step breakdown is in part 2 of `K11_P1i_aug_pilot`; caches were not started (0414 was
  full with D).
