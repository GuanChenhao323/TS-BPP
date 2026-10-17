# K9 P2b: P2 diagnostics — neither β = 0 nor the Stage 0 HSMM restores success

SSH executor, 2026-10-17 01:56 → 03:04 UTC (18:56 → 20:04 PDT). Code `cvpr27-dev` e7bc722 (`--ksp9-eval-beta`,
`--ksp9-hsmm-from`). Checkpoint: the P2 smoke `k9_s1_chain_smoke/checkpoints/epoch_0002_ema.ckpt` (v9.4, sha a5956…).
Held-out Chain clean, `--seed 2 --n-inits 50` (500 episodes each), `--ksp9-mask-flip vertical --image-root
canonical=canonical_256`, g6 / g7, no retraining.

## Headline

**Neither switch brings success back: β = 0 → 11.6 % [9.0, 14.2]; Stage 0 HSMM → 13.4 % [10.8, 16.2]; as-is 12.0 %;
BPP@2ep 66.0 %.** The Stage 0 HSMM does repair the segmentation at eval (static fraction 0.79 → 0.53, ρ_t 0.10 →
0.21, final p_t 0.82 → 1.04), and β = 0 removes the bias entirely, yet first-subtask completion stays at 66–70 % (BPP
95 %). By the decision rule of §15.15 ("(b) back up → content branch intact, drift was the cause; (a) back to BPP → the
bias is the causal channel"), **both read negative: the eval-time bias and the drifted HSMM are not what keeps the P2
policy at 12 %; the P2 policy's content/action path itself is degraded.** Interpretation is left to Fable / Opus.

## Results

| condition (P2 checkpoint) | success | 95 % CI | stage 1 reached | β | rows static | ρ_t | final p_t |
|---|---|---|---|---|---|---|---|
| as is (P2 G-b) | 12.0 % (60/500) | [9.4, 14.6] | 66.4 % | 2.37 | 0.79 | 0.10 | 0.82 |
| **(a) `--ksp9-eval-beta 0`** | **11.6 %** (58/500) | [9.0, 14.2] | 66.2 % | 0 | 0.78 | 0.10 | 0.82 |
| **(b) `--ksp9-hsmm-from` v92c Stage 0** | **13.4 %** (67/500) | [10.8, 16.2] | 69.6 % | 2.37 | **0.53** | **0.21** | **1.04** |
| BPP@2ep (reference) | 66.0 % (330/500) | [62.2, 69.6] | 95.0 % | — | — | — | — |

Per task (success): BPP / as is / (a) / (b)

| task | BPP | as is | β = 0 | Stage 0 HSMM |
|---|---|---|---|---|
| open_the_middle_drawer… | 0.82 | 0.08 | 0.02 | 0.02 |
| open_the_top_drawer… | 0.60 | 0.26 | 0.26 | 0.36 |
| push_the_plate… | 0.16 | 0.02 | 0.00 | 0.00 |
| put_the_bowl_on_the_plate… | 0.52 | 0.02 | 0.00 | 0.00 |
| put_the_bowl_on_top_of_the_cabinet… | 0.80 | 0.02 | 0.04 | 0.08 |
| put_the_cream_cheese_on_the_plate… | 0.72 | 0.14 | 0.10 | 0.18 |
| put_the_cream_cheese_on_top_of_the_cabinet… | 0.70 | 0.16 | 0.16 | 0.16 |
| put_the_wine_bottle_in_front_of_the_stove… | 0.70 | 0.00 | 0.04 | 0.02 |
| put_the_wine_bottle_on_the_rack… | 0.58 | 0.08 | 0.06 | 0.08 |
| turn_on_the_stove… | 1.00 | 0.42 | 0.48 | 0.44 |

## Observations (for the method owners; no action taken)
* With β = 0 the attention bias is absent, so the remaining v9-specific inputs at eval are the content branch trained
  in Stage 1 alongside the bias (and the PE / prompt tokens the policy was trained with). The policy fails already on
  subtask 1 (66 % vs 95 %), across all ten tasks.
* β = 0 at eval is not the same as a policy trained without the bias: a policy trained under a strong (2.8) bias may
  depend on it, so (a) alone does not separate "the bias damaged training" from "something else in the P2 Stage 1
  path damaged training". (b) shows that a correct segmentation does not rescue that policy at eval either.
* The running v9.5 smoke (HSMM fixed, L_diff only) is a direct test: if its stage-1-reached returns to ≈ 90 % the P2
  degradation came from the event-loss / HSMM path during training; if not, the cause is elsewhere in the Stage 1
  policy path (candidates to check: the warm start from Stage 0, the prompt-side tokens / PE the policy reads, the
  frozen world copy, β's growth). v9.5 G-b ≈ 05:30 UTC.

## Files
`results/K9_P2b/`: `summary_{beta0,hsmm0}.json`, `diag_table.json`. Server: `runs/k9_eval_p2diag_beta0`,
`runs/k9_eval_p2diag_hsmm0`.
