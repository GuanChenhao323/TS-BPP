# K7 P1f — gate G-b (E_comp_A): FAILED — the key budget collapses every gate at ≈ 0.20 T

Executor, 2026-10-14. Code `0ae140d` (v7.6 round 3: budget optimiser η 1e-2, cap 10, top-k fallback variant available),
variant `E_comp_A` (smoke schedule: unlock floor 0.05, budget ramp on pc ∈ [0.1, 0.3] to ρ* = 0.4), Combination, R1
selection, seed 0, ws6 (Volcano 0414 g0–5), `--stop-after-epoch 6`, hard negatives. Started 06:02 UTC.

**Verdict.**
* **G-b fails:**
  * kept/n = **0.00** from 0.20 T on (target 0.4 ± 0.1 at 0.46 T);
  * kept_event_recall ≈ 0.1 (target ≥ 0.8).
* The run was stopped at 0.307 T (epoch 4 done, ≈ 07:37 UTC) because there is no restoring force left (below), so epochs 5–6 could not change the outcome. The run dir and `checkpoints/latest.ckpt` (end of epoch 4) are kept for diagnosis.
* **No method code was changed.** Per the rules I stop the G-b branch here:
  * v7.6 low-data Combination is **not** started;
  * E_comp_A_cap1 / E_comp_A_topk are **not** started (see §3).

## 1. What happened (train log, `ksp7_train_log.rank0.jsonl`)
| step | progress | ρ* (target) | budget_lambda | ρ̂ (expected kept frac) | kept / n | log_alpha_mean | kept_event_recall | H_q | l_diff |
|---|---|---|---|---|---|---|---|---|---|
| 1921 | 0.100 | 1.000 | 0.000 | 1.000 | 8/8 | +9.2 | 1.00 | 1.93 | 0.050 |
| 2401 | 0.125 | 0.948 | 0.087 | 1.000 | 10/10 | +10.6 | 1.00 | 2.12 | 0.052 |
| 2881 | 0.150 | 0.873 | 0.517 | 1.000 | 9/9 | +11.0 | 1.00 | 1.88 | 0.034 |
| 3121 | 0.163 | 0.835 | 0.867 | 1.000 | 12/12 | +11.0 | 1.00 | 2.10 | 0.029 |
| 3361 | 0.175 | 0.798 | 1.307 | 1.000 | 10/10 | +10.8 | 1.00 | 1.93 | 0.040 |
| 3601 | 0.188 | 0.760 | **1.837** | 0.9999 | 15/15 | +7.6 | 1.00 | 2.22 | 0.030 |
| 3841 | 0.200 | 0.723 | 1.016 | **0.000** | **1/25** | **−12.45** | 0.08 | **0.00** | 0.040 |
| 4081 | 0.213 | 0.685 | 0.000 | 0.000 | 1/9 | −12.56 | 0.20 | 0.00 | 0.049 |
| 4801 | 0.250 | 0.573 | 0.000 | 0.000 | 1/11 | −12.57 | 0.00 | 0.00 | 0.033 |
| 5901 | 0.307 | 0.401 | 0.000 | 0.000 | 1/7 | −12.54 | 0.33 | 0.00 | 0.035 |

Reading:
* While λ ramped (0.1 → 0.19 T), every gate stayed saturated open: log_alpha ≈ +11, ρ̂ = 1.0000. The expected-kept-fraction constraint therefore had no gradient until λ ≈ 1.8.
* Between 0.188 and 0.200 T **all gates flipped together**: log_alpha +7.6 → −12.5 in < 240 steps, and ρ̂ went 1 → 0, overshooting ρ* = 0.72 by the whole range.
* λ then went to 0 (projected at ≥ 0). With λ = 0 nothing pushes the gates back open, and the diffusion loss alone has not reopened a single gate in 2 000 steps.
* After the collapse:
  * H_q = 0 and H_p ≈ 0.001, i.e. one key, so the window is trivial;
  * agree 0.06–0.23;
  * l_diff did not degrade (0.025–0.05). The goal read must therefore be carried by the goal group (H′, always in view) and the γ/ego tokens, not by the kept keys.
* Encoder watch item (Fable): `log_scale_0` 2.80 → 2.82 and `proj_c_norm_0` 10.8 → 12.1 over the run, i.e. a slow drift and nothing within 500 steps.
  * The `l_diff` 500-step means stayed within 20 %, so the `E_comp_A_cap1` rule did not formally trigger.
  * The collapse is in the gate logits, which the watch list does not cover.

## 2. E_comp_B (A100 g4–5, hard window, same budget schedule, ws2): the same flip, earlier

E_comp_B was stopped at 08:06 UTC (runbook Phase 1g step 2). Its last log rows:

| step | progress | ρ* | budget_lambda | ρ̂ | kept / n | log_alpha_mean | kept_event_recall | H_q | l_diff |
|---|---|---|---|---|---|---|---|---|---|
| 7831 | 0.136 | 0.904 | 0.889 | 1.000 | 5/5 | +9.5 | 1.00 | 1.54 | 0.086 |
| 8701 | 0.151 | 0.858 | **1.923** | **0.129** | 1/8 | **−3.5** | 0.20 | 0.00 | 0.039 |
| 9571 | 0.166 | 0.813 | 0.000 | 0.0003 | 1/10 | −9.8 | 0.00 | 0.00 | 0.034 |
| 10471 | 0.182 | 0.766 | 0.000 | 0.0003 | 1/12 | −9.8 | 0.00 | 0.00 | 0.033 |

* With the hard window, the flip came at 0.15 T instead of 0.20 T, at the same λ ≈ 1.9.
* After the flip there was no recovery: λ = 0, one key kept, event recall 0. G-hw cannot be judged on this schedule.
* Full trajectory: `k7/p1f/E_comp_B_traj.txt` on the A100.

## 3. Options the runbook lists, and why I did not start one without a decision
| option | runbook trigger | fits this failure? |
|---|---|---|
| `E_comp_A_cap1` (λ cap 1.0) | λ > 1 and encoder metrics move > 20 % in 500 steps | Not triggered. λ reached 1.0 at 0.17 T, before the flip, and the gates were still saturated then. A cap of 1 may only delay the same simultaneous flip. |
| `E_comp_A_topk` (straight-through top-⌈ρ*n⌉) | λ at the cap with ρ̂ > ρ* + 0.1 at pc 0.35 (under-compression) | This is the opposite failure (over-compression), but top-k cannot select 0 keys by construction. It is the one variant that cannot collapse. |

Both need a planner/user decision: the budget formulation is a method choice.

## 4. GPUs
* E_comp_A used 6 × 1.6 h ≈ 9.6 GPU-h.
* 0414 g0–5 were reassigned to **C0 Chain** (`0e9a10f`, ws6, 7 ep, already approved; Chain data fix_mtimes + sha256 311/311 + hard_negatives_chain.json done), started 07:40 UTC.
