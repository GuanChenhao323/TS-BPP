# K7 P1c — v7.3 real-schedule smoke (2 epochs ≈ 0.15 T) + BPP at the same point

Executor run, 2026-10-13. v7.3 code `11d6d4e` (frozen in each run's `run_sources/`; the v7.3.1 commit `f02e932` landed
after the runs started and was not used). Probes: `tools/ksp7/checks/k7_probes.py` at `277403e`/+`--grad-on`, with the
v7.3 checkpoints loaded through a copy of their frozen code plus the v7.3.1 P-b' hook (`K7_IMPL`, three lines; stage 1
gets the same hook for its progress token).

**Verdict (read-out amendments, critique §5).**
* **Fail on the relative criterion.** Δ_v7.3 S2 = **+0.68 %** against Δ_BPP = **+52.1 %** (ratio **0.013**; the criterion needs ≥ 0.5). Δ_v7.3 S1 = +0.03 %. The condition is same scene / other goal, late, low t. BPP already reads the goal strongly at 2 epochs, so the smoke *can* judge the reader, and per the amendments no extension to 4 epochs is called for.
* **The training-time reading signals are not confirmed by the probes.** `swap_ratio`, `use_s` and `nec_acc` look healthy in the logs, but an evaluation-time prompt swap barely changes the loss.
* **Most likely cause (§4): the CF swap prompt comes from a stale per-task bank**, so the training-time signals measure feature staleness, not goal reading. **Needs a method decision. No method code was changed.**

## 1. Runs (Combination, seed 0, R1 selection, world size 1, real schedule, `--stop-after-epoch 2`)
| run | GPU | steps | wall | step time (median) | peak alloc | final EMA `latest.ckpt` sha256 |
|---|---|---|---|---|---|---|
| v7.3 S2 | A100 #4 (alone) | 17 712 | 3 h 32 m | **0.707 s** (v7.2 S2: 0.682; BPP R1: 0.626) | 48.5 GB | `ee952a81882e121c7dbc2fdc0e6b63cbe6e7f1d7d7b4010408e09ede58bcf83a` |
| v7.3 S1 | A100 #0 (shared until about 10:00) | 17 712 | 4 h 13 m | 0.687 s | 47.5 GB | `f68eac57c294550a1357db3015afbc63abb3bccdfbd3dc983ebb28d3de3ee36a` |
| BPP (R1 recipe), diagnostic | A100 #3 (alone) | 17 712 | 2 h 44 m | about 0.55 s | 40.0 GB | `5a5cd9439515f6da612f764812e2ff85793fbc0d63ae3682fe686df9d655d6c0` |

* Hard negatives: `hard_negatives_combination.json` (k = 3, frozen CLIP first frames). **96.1 %** of the 492 pairs share the BDDL init layout (target ≥ 80 %); 87.4 % share the pick phrase.
* Tests before the runs: ksp7 59 passed (incl. CUDA bf16), eval 92, pure 196.
* Engineering fix found on the way:
  * **Symptom:** a `--stop-after-epoch` run ended as status `failed` ("Run returned before completing every epoch") although it had stopped as configured.
  * **Fix:** `5346eb8`, new `run_end_status`, plus a test.
  * The checkpoints are unaffected.

## 2. Train log, per decile of the 2 epochs (`K7_P1c/deciles_{S2,S1}.json`)
S2 (selected columns; camera order [agentview, wrist]):

| decile | l_diff | swap_ratio | use_s | unlock | nec_acc (hard/rand) | rank_phase_corr (q/p) | H_q / H_p | agree | kept | composer_τ | ego_fraction |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0.338 | 0.008 | 0.005 | −1 | 0.78 (0.78/0.78) | 0.67 / 0.61 | 2.26 / 1.55 | 0.13 | 1.00 | 1.00 | [0.09, 0.24] |
| 2 | 0.055 | 0.001 | 0.001 | −1 | 0.91 | 0.97 / 0.96 | 2.19 / 2.08 | 0.20 | 1.00 | 1.00 | [0.26, 0.71] |
| 5 | 0.029 | 0.011 | 0.011 | −1 | 0.96 | 0.985 / 0.982 | 2.09 / 2.12 | 0.30 | 1.00 | 1.00 | [0.59, 0.62] |
| 8 | 0.024 | 0.025 | 0.022 | −1 | 0.96 (0.95/0.97) | 0.987 / 0.985 | 2.02 / 2.06 | 0.35 | 1.00 | 0.94 | [0.34, 0.68] |
| 9 | 0.023 | **0.662** | 0.585 | **0.075** | 0.96 (0.95/**1.00**) | 0.989 / 0.987 | 2.00 / 2.03 | 0.37 | 1.00 | 0.91 | [0.36, 0.73] |

S1:

| decile | l_diff | swap_ratio | use_s | unlock | nec_acc | rank_phase_corr (q/p) | H_q / H_p | agree |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.355 | 0.23 | 0.17 | −0.52 | 0.83 | 0.73 / 0.83 | 2.20 / 1.72 | 0.13 |
| 1 | 0.090 | 0.86 | 0.84 | **0.10** | 0.91 | 0.96 / 0.94 | 2.13 / 1.91 | 0.15 |
| 2 | 0.055 | 1.02 | 1.10 | 0.10 | 0.89 | 0.96 / 0.96 | 2.11 / 2.05 | 0.20 |
| 5 | 0.030 | 0.55 | 0.66 | 0.10 | 0.92 | 0.985 / 0.984 | 2.08 / 2.13 | 0.37 |
| 9 | 0.025 | 0.37 | 0.36 | 0.10 | 0.87 | 0.989 / 0.989 | 1.99 / 2.03 | 0.51 |

Other: λ = 0, kept/n = 1.0 throughout (S2 0.9975 in decile 8). `scaffold_drop` 0. `hard_used` ≈ 0.69. `bank_mb` S2 ≈ 250 / S1 ≈ 90. β_cf ramps to 0.046 and β_kl to 0.015 by the end. Read-outs the spec asks for at ≈ 0.15 T:

| read-out | target | S2 | S1 |
|---|---|---|---|
| S > 0.05 or rising (train log) | ✓ | 0.585 (last decile; < 0.03 before) | 0.36–1.10 |
| nec_acc | > 0.6 | 0.96 | 0.87 |
| rank_phase_corr_p | > 0.5 | 0.987 | 0.989 |
| H_q | > 0.3 | 2.00 | 1.99 |
| posterior DONE mass before the last chunk | none | argmax DONE on 0.1 % of samples | 0.2 % |
| wrist static_map, bottom rows | > 0.7 | **0.11** | — |
| agentview static_map, mean | > 0.8 | **0.62** | — |

## 3. Probes at the stop (200 training batches; fixed noise and timesteps; Δ = mean(L)/mean(L_true) − 1; 95 % batch bootstrap)
### P-a: prompt conditions
| model | condition | all | early | late | **late, low t** | late, high t |
|---|---|---|---|---|---|---|
| **BPP @ 2 ep** | same task, other demo | +0.02 | +0.04 | +0.01 | +0.03 (−0.13, 0.19) | −0.01 |
| | same scene, other goal | +27.4 | +2.95 | +47.1 | **+52.1 (46.0, 59.1)** | +44.1 |
| | other scene | +41.6 | +22.3 | +57.2 | +60.8 | +55.1 |
| **v7.3 S2** | same task, other demo | +0.02 | +0.01 | +0.02 | −0.02 | +0.05 |
| | same scene, other goal | +0.42 | +0.07 | +0.69 | **+0.68 (0.48, 0.87)** | +0.70 |
| | other scene | +0.89 | +0.78 | +0.98 | +1.01 | +0.96 |
| **v7.3 S1** | same task / same scene / other scene | ≤ 0.03 | ≤ 0.01 | ≤ 0.05 | +0.03 / +0.03 / +0.07 | |

All values are in %. Mean true loss: BPP 0.0206, S2 0.0215, S1 0.0233. The "other demo" values meet the < 2 % rule everywhere. The ratio S2 / BPP is **0.013**.
* **Fast path ruled out.** The same P-a (50 batches) with autograd enabled (`--grad-on`, which turns off the PyTorch inference fast paths) gives the same numbers: S2 same scene, late +1.2 %; S1 ≤ 0.08 %.

### P-b / P-b': forced one-hot windows (spread = (max − min) / mean of L over the kept keys + DONE)
| | S2 P-b | S2 **P-b'** (progress / ego fixed) | S1 P-b | S1 P-b' |
|---|---|---|---|---|
| spread, all / early / late | 15.7 / 8.9 / 20.2 % | **9.9 / 6.4 / 12.2 %** | 2.9 / 2.8 / 3.1 % | 2.5 / 2.3 / 2.7 % |
| early: argmin = nearest-after key | 9.1 % | 10.3 % | 9.8 % | 7.8 % |
| early: argmin = DONE | 23 % | 8.5 % | 30 % | 33 % |
| posterior argmax = DONE (all samples) | 0.1 % | | 0.2 % | |

* With progress and ego fixed, S2's loss still depends on *which key* is read (spread 9.9 %).
* But P-a shows that the *goal* of the prompt does not matter. The model uses key content that is goal-agnostic: the same for any same-scene prompt, or decodable from the current frame.
* The best-key alignment is still at chance level: early queries pick the nearest key in about 10 % of cases, with K ≈ 9.

### P-c: IRLS / static_map (S2)
| | agentview | wrist |
|---|---|---|
| IRLS weight share, bottom-centre 3×3 (v7.2: 0.20 / **0.46**) | 0.26 | **0.24** |
| θ scale mean (p05–p95) (v7.2: 0.93 / 0.98) | **0.76** (0.67–0.84) | **0.35** (0.12–0.65) |
| `static_map` mean / bottom rows / bottom-centre 3×3 | 0.62 / 0.71 / 0.71 | **0.14 / 0.11 / 0.11** |

* **Better:** the wrist weights no longer sit on the gripper.
* **Worse:** the association contraction is much stronger than in v7.2 (wrist scale 0.35). This is what v7.3.1's local soft-argmax addresses.
* **The wrist `static_map` did not learn the attached gripper region** (0.11 against a target > 0.7).

## 4. The contradiction, and the most likely cause (needs a method decision)
**Training log vs probe.** The training log says the gap path is read:
* S1 `swap_ratio` 0.4–1.0 from 0.05 T;
* S2 `swap_ratio` 0.66 in the last decile;
* `nec_acc` 0.9–1.0 on hard negatives.

The probe says it is not: a freshly compiled same-scene prompt changes the loss by 0.7 % (S2) or 0.03 % (S1).

**The CF swap prompt is stale.** In the v7.3 policy (`policy.py` around lines 204 and 380), the swap prompt comes from `_cf_bank[task]`:
* The bank holds a *detached compiled prompt per task*, refreshed only when that task is the batch's own task.
* With 164 tasks and one task per batch, a swap prompt was compiled on average about 160 steps earlier, by older encoder weights (the ViTs and the tokenizer are trained). The same holds for the necessity head's negatives.
* So `swap_ratio`, `use_s`, the adaptive unlock and `nec_acc` can rise purely from **feature staleness** (an out-of-distribution token set). That would also explain `nec_acc_rand` = 1.00 at the end of S2.

**Evidence for the staleness explanation:**
1. The probes use the *current* weights for both prompts, and the effect vanishes.
2. v7.2 swapped with the previous step's prompt (one step stale) and its `l_swap` ≈ `l_diff`.
3. S1, which has no scaffold, shows the largest train-time ratio and a zero probe effect.

**Not tested:** recompiling the swap prompt fresh inside training. That is a method change.

**Consequence.** The adaptive curriculum unlocked compression (S1 from about 0.03 T; S2 at the end) on a signal that is probably not reading.

**Suggested checks for the plan side**, either can be run as a probe without changing training:
* (a) Swap with a prompt compiled by the current weights (fresh compile, bank stores raw prompts only) and compare `swap_ratio`.
* (b) Log the age, in steps, of the swapped bank entry next to `swap_ratio`.

## 5. Status / next
* v7.3.1 S2 2-epoch re-smoke: running on A100 #7, launched after the step-time A/B. The code is `83a4bb0` (v7.3.1 + host-sync reduction; A/B: 0.755 → 0.688 s/step, syncs 220 → 36). Its P-a / P-c' follow when it stops. **It uses the same bank mechanism as v7.3**, so the §4 issue applies to it too.
* Moving to the Volcano 8×A100 machines (0414, 1012; `docs/collaboration/VOLC_SERVER_ACCESS.md`) is in progress.
* Artifacts:
  * `K7_P1c/` (probe JSONs, decile tables);
  * server `/data/guanchenhao/ts_bpp/k7/p1c/`;
  * checkpoints in `runs/k7_v73_{S2,S1}_comb_ep2`, `runs/k7_v73_bppref_comb_ep2`.
