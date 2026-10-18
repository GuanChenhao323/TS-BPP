# K8 E1 — v8 smoke (S8 Chain, 2 ep): G-E1 FAILS on the loss criterion only; E2 not started

Executor, 2026-10-14.
- **Code:** `02d9386` (old compiler, as instructed by Fable §I: "E1 continues on the old compiler").
- **Run:** variant `S8`, Chain, R1 selection, seed 0, ws6 (Volcano 1012 g0–3,6,7), `--stop-after-epoch 2`, `--no-warp` (resolved `p_warp: 0.0`), `hard_negatives_chain.json`.
- **Run dir:** `runs/k7_p1f_S8_chain_e1`, 16:17 → 18:29 UTC, 8 708 gradient steps.
- **Checkpoint:** `checkpoints/latest.ckpt` (end of epoch 2) sha256 `587baf6ef691f8a1b811970dcdd3b91aecbc90f35a7f37b68c377ff0c9ef6145`. Kept for diagnosis.
- **Compute:** about 13.2 GPU-h.

## Verdict
| G-E1 criterion | threshold | measured (last 10 % of rank-0 log, 88 rows; all 6 ranks agree) | pass |
|---|---|---|---|
| `eff_valid` | ≥ 0.8 | **0.986** (min 0.77) | ✅ |
| `g_acc` | ≥ 0.9 | **0.986** (min 0.86) | ✅ |
| `j_mae` | ≤ 0.3 | **0.034** (max 0.14) | ✅ |
| no NaN | — | 0 non-finite values in 5 226 log rows | ✅ |
| loss ≤ 1.03 × BPP R1 Chain @2 ep | ≤ 0.0201 | `l_diff` **0.0209–0.0210** = **1.075–1.08 ×** BPP | ❌ |

**G-E1 fails on the loss criterion. All g / j criteria pass with a wide margin.** Per the rules, E2 is **not** started. Its run dirs are not prepared yet; when E2 is approved they will be prepared from `32968cb`.

## 1. Loss comparison (train log; no pmatch-style option)
- **Reference run:** BPP R1 Chain, `runs/bpp_r1_chain311_7epochs_seed0_20261001`.
  - Same ws6, same R1 selection and the same steps per epoch (4 354).
  - BPP kept only its final `latest.ckpt`, so a pmatch-style comparison of two epoch-2 checkpoints on the same batches is not possible. I used the train logs, as the runbook allows.
- **What is compared:** BPP `observed_loss` (all 6 ranks) against S8 `l_diff` (all 6 ranks). Both are the diffusion (noise-prediction) loss.
- **Why `l_diff` and not `loss`:** S8's total `loss` (0.037 in the last 10 %) also contains `L_g` and `L_eq`.

| window (global step) | S8 `l_diff` | BPP loss | ratio |
|---|---|---|---|
| last 10 % of S8 log (7 830–8 704) | 0.0209 (n 528) | 0.0194 (n 114) | **1.077** |
| epoch 2, last 10 % (8 269–8 704) | 0.0210 (n 264) | 0.0196 (n 59) | **1.075** |
| epoch 2, all (4 354–8 704) | 0.0225 (n 2 610) | 0.0205 (n 552) | 1.097 |

Trajectory in deciles of the 2 epochs:

| steps | S8 `l_diff` | BPP loss | ratio | eff_valid | g_acc | j_mae | L_g |
|---|---|---|---|---|---|---|---|
| 0–870 | 0.2124 | 0.1884 | 1.13 | 0.980 | 0.769 | 0.813 | 0.486 |
| 870–1741 | 0.0494 | 0.0387 | 1.28 | 0.989 | 0.963 | 0.238 | 0.108 |
| 1741–2612 | 0.0343 | 0.0285 | 1.20 | 0.988 | 0.975 | 0.085 | 0.064 |
| 2612–3483 | 0.0295 | 0.0251 | 1.18 | 0.983 | 0.980 | 0.071 | 0.048 |
| 3483–4354 | 0.0265 | 0.0230 | 1.15 | 0.976 | 0.982 | 0.055 | 0.043 |
| 4354–5224 | 0.0243 | 0.0220 | 1.10 | 0.985 | 0.984 | 0.051 | 0.038 |
| 5224–6095 | 0.0232 | 0.0213 | 1.09 | 0.984 | 0.985 | 0.044 | 0.037 |
| 6095–6966 | 0.0226 | 0.0198 | 1.14 | 0.985 | 0.985 | 0.041 | 0.036 |
| 6966–7836 | 0.0214 | 0.0199 | 1.08 | 0.989 | 0.987 | 0.037 | 0.032 |
| 7836–8704 | 0.0209 | 0.0194 | 1.08 | 0.989 | 0.988 | 0.033 | 0.028 |

Reading:
- **g and j are learned quickly.** g_acc is above 0.96 and j_mae below 0.25 from the second decile on.
- **The diffusion-loss gap to BPP is closing but is not closed at 2 ep.** It peaks at 1.28× early and falls to 1.08× in the last two deciles. These are statements about the train log only.
- **Context only, not a criterion:**
  - C0 Chain (v7.5, `k7_p1f_C0_chain`) logs `l_diff` 1.59–1.65 × BPP in the same windows. S8 is much closer to BPP than v7.5 was at the same point.
  - Per-batch noise is about ±40 % (rank-0 `l_diff` ranges 0.015–0.041 in the last 10 %). The mean over 528 rows has a standard error of about 1 %, so 1.08× is not noise.
- `g_acc` / `j_mae` are `None` in 18 of 5 226 rows, presumably batches with no labelled sample. `eff_valid` is never `None`.

## 2. Engineering note (no effect on results)
- **Symptom:** `stdout.log` has 94 tracebacks. All are `OSError: [Errno 16] Device or resource busy: '.nfs…'`, raised in `multiprocessing.util._remove_temp_dir` when dataloader workers exit.
- **Cause:** `TMPDIR` is on the NAS (NFS silly-rename files). It is harmless: no worker died and the step count is complete.
- **Proposed fix, not yet applied:** a node-local `TMPDIR` for training launches. If approved, it will be a separate engineering commit.

## 3. CPU part: effect stats (`tools/ksp7/checks/k8_effect_stats.py`)
Files:
- Old compiler (`02d9386`): `results/k8_e1/effect_stats_{chain,combination}.json`.
- New compiler (`32968cb`, Fable §I: no-motion rule dropped, set-down/regrasp merge): `results/k8_e1/effect_stats_{chain,combination}_32968cb.json`.

The label-valid fraction is reported only; it is not a gate.

| | tasks / demos | label-valid mean (old → new) | keys per demo (new) | rejected (old → new) |
|---|---|---|---|---|
| Chain | 311 / 6 220 | 0.984 → **0.985** | 2: 3 800, 4: 2 320, 1: 69, 6: 29, 3: 2 | no_motion 38 → 0; regrasp 9; short 5 |
| Combination | 164 / 3 280 | 0.969 → **0.971** | 2: 3 235, 4: 41, 3: 4 | no_motion 1 → 0; regrasp 11; short 10 |

**Key-kind sequences (new compiler).**
- Chain:
  - 190 tasks are dominated by `grasp-release` and 117 by `grasp-release-grasp-release`.
  - 3 tasks are `final` only: drawer opening and plate pushing, the accepted v1 limitation.
  - 1 task is dominated by `grasp`: turn_on_the_stove (below).
- Combination: all 164 tasks are dominated by `grasp-release`.
- Mixed sequences within a task: 34 Chain and 32 Combination tasks.

**What changed from the old to the new compiler** (per-demo diff of the two stat files):
- **Chain, 39 demos changed:**
  - 24 demos `grasp-release` → `grasp-release-grasp-release`. These are mostly the "turn_on_the_stove_and_then_…" tasks, where the knob turn is now kept. As intended, these 11 tasks rise to 0.90–1.00 (from 0.73–0.90).
  - 14 demos `grasp-release-grasp-release` → three `grasp-release` pairs. These are mostly cream-cheese tasks: a contact that was rejected as no_motion before is now an effect.
  - As a result, about 14 cream-cheese tasks fall from 1.00 / 0.90 to 0.90 / 0.81. **Please check whether these extra contacts are wanted.** They look like touches or nudges rather than effects.
- **Combination, 4 demos changed:**
  - 3 set-down/regrasp pairs were merged into one `grasp-release`.
  - 1 demo `grasp-release-final` → `grasp-release-grasp-release`.
  - **The merge rule fires only 3 times in the whole data.** `k8_effect_stats.py` does not report merges, so I counted them from the diff.

**Tasks below 0.8 (new compiler):**

| suite | task | old | new | why |
|---|---|---|---|---|
| Chain | firststep / turn_on_the_stove | 0.35 | **0.35** | No release is ever detected: in 9/20 demos the gripper stays closed until the end (`grasp` only), and 8/20 are `grasp-final`. The no-motion change does not touch this. |
| Chain | firststep / put_the_wine_bottle_on_the_rack | 0.72 | 0.72 | 3/20 demos end with an extra `final` key |
| Combination | inverse / black bowl next to the plate → plate | 0.64 | 0.72 | Second grasp is > 4 cm from the first release, so it is not merged |
| Combination | inverse / black bowl next to the ramekin → plate | 0.64 | 0.65 | same |
| Combination | inverse / black bowl on the ramekin → between plate and ramekin | 0.73 | 0.73 | same |
| Combination | inverse / black bowl on the ramekin → next to plate | 0.73 | 0.73 | same |
| Combination | inverse / black bowl on the ramekin → plate | 0.72 | 0.72 | same |

Tests: `pytest -q ksp7/tests/test_effects.py` on `32968cb` gave 6 passed. On `02d9386`, `ksp7/tests` + `ksp/tests/test_eval_prompt_transforms.py` gave 158 passed.

## 4. Open questions (method decisions; not mine to make)
1. **G-E1 loss criterion:** 1.075–1.08 × BPP at 2 ep, with the gap still closing (1.28 → 1.08). Options are to start E2 anyway, stop, or change the method/schedule. This needs a PI / Fable decision.
2. **turn_on_the_stove (0.35):** the release is never detected.
3. **Cream-cheese extra contacts** introduced by dropping the no-motion rule.
4. **Regrasp merge radius:** 4 cm catches only 3 cases. The 5 bowl tasks stay at 0.65–0.73.

## 5. GPUs
- 1012 g0–3,6,7 are free after E1, and g4,5 are free after E_comp_C_hw finished at 16:38 UTC.
- The E0 pool is fully claimed (26/26); the remaining jobs run on 0414.
