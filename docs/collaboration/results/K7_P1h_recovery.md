# K7 P1h — M1 recovery eval: P1–P4 on C0-full (both window sources) vs BPP R1

Runbook Phase 1h step 1 (`design/v7_6_decision_fable.md` §11).

**Setup**
* C0-full final EMA (`2b3fe49c…`, v7.5).
* Code `15ac7c0`: `eval_run.py --ksp7-legacy-v75 --window-source prior|filter`. A third column uses the original v7.5 code (`0e9a10f`, filter).
* BPP R1 Combination (`768fd270…`, r0_native).
* All runs: `--perturbation P1..P4`, seed 2, 50 inits × 10 held-out tasks = 500 trials each, the same inits.
* Volcano 0414 g6/g7 (C0) and A100 g7 (BPP).
* Analysis:
  * paired difference: `k7/k7_paired.py`, task-stratified bootstrap over trial ids;
  * `eval_analyze.py recovery` (RSR = recovered / perturbation applied; time to recovery).
* JSON: `K7_P1h/`.

## Success over all 500 trials, paired difference vs BPP (95 % CI)
| perturbation | BPP R1 | C0 prior window | Δ | C0 filter | Δ | C0 v7.5 code | Δ |
|---|---|---|---|---|---|---|---|
| P1 grasp slip | 37.6 % | 30.6 % | **−7.0** (−12.2, −1.8) | 33.0 % | −4.6 (−9.6, +0.6) | 35.6 % | −2.0 (−7.0, +3.0) |
| P2 target displaced | 53.0 % | 50.8 % | −2.2 (−7.4, +3.2) | 54.2 % | +1.2 (−4.0, +6.4) | 52.2 % | −0.8 (−6.0, +4.6) |
| P3 transport drop | 15.8 % | 11.6 % | **−4.2** (−7.6, −0.6) | 10.0 % | **−5.8** (−9.2, −2.4) | 11.4 % | **−4.4** (−7.8, −0.8) |
| P4 effect reversal | 65.6 % | 66.2 % | +0.6 (−4.4, +5.6) | 70.2 % | +4.6 (−0.4, +9.4) | 69.6 % | +4.0 (−0.8, +9.0) |

## Recovery given the perturbation fired (`eval_analyze recovery`)
| perturbation | metric | BPP R1 | C0 filter | C0 prior |
|---|---|---|---|---|
| P1 | applied / RSR | 429 / **43.6 %** | 477 / 34.4 % | 476 / 31.3 % |
| P1 | time to recovery (s, 95 % CI) | **3.87** (3.57–4.19) | 4.66 (4.25–5.10) | 4.90 (4.48–5.36) |
| P2 | applied / RSR | 334 / **66.2 %** | 393 / 50.9 % | 394 / 50.0 % |
| P2 | time to recovery (s) | **1.65** (1.43–1.93) | 2.13 (1.87–2.43) | 2.39 (2.06–2.75) |
| P3 | applied / RSR | 426 / **17.6 %** | 466 / 9.2 % | 462 / 10.0 % |
| P3 | time to recovery (s) | **6.05** (5.28–6.88) | 7.11 (6.25–8.03) | 8.08 (7.18–9.04) |
| P4 | applied | **0** | **0** | **0** |

## Reading (§11 rule)
* **"C0 ≥ BPP on P1 / P3 / P4 → Markov recovery works": not met.**
  * P3 is significantly worse under every window source.
  * P1 is worse, significantly so with the prior window.
* **"C0 < BPP only with the filter → the filter is the cause": not met.** The memoryless prior window is no better than the filter, and is worse on P1, P2 and P4 and in time to recovery.
* **Conditional recovery is clearly worse than BPP.**
  * C0-full recovers 9–15 pt less often once a perturbation fires, and more slowly.
  * The overall success numbers hide part of this: C0 reaches the trigger states more often (P1 applied 477 vs 429), so more of its trials are perturbed.
* **P4 never fires (0 / 500 for all models).**
  * The P4 rows are therefore clean-episode success and say nothing about recovery.
  * The P4 trigger (first persistent stage stable for 20 steps, `away_m` 0.10) needs a look before P4 can be used.
* **Engineering note:** the `--ksp7-legacy-v75` filter column (33.0 / 54.2 / 10.0 / 70.2 %) and the original v7.5 code (35.6 / 52.2 / 11.4 / 69.6 %) differ by ≤ 2.6 pt on the same checkpoint and inits. That is within the noise; the legacy path is not obviously different.
