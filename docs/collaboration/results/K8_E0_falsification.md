# K8 E0 — falsification matrix: **GO** (both suites separate BPP on tempo; BPP recovery ≤ 22 %)

Executor, 2026-10-15.

**Setup**
- Runbook Phase 3 / E0, rule from `experiments/V8_PLAN.md`. Eval only; no training.
- Code `02d9386` (`ksp.eval.prompt_transforms` with `retry` / `mixed`). Same inits for every condition: `--seed 2 --n-inits 50`, i.e. 500 episodes per condition (10 held-out tasks × 50 init states). Same prompt episodes, default transform seed, so every comparison is paired.
- The job pool `k7/e0_jobs.txt` (26 jobs) ran on Volcano 0414 g2–7 and 1012 g4–5, about 20 GPU-h.
- **Checkpoints:**
  - BPP R1 Combination `bpp_r1_combination164_13epochs_seed0_20261001`.
  - BPP R1 Chain `bpp_r1_chain311_7epochs_seed0_20261001` (sha `3dbc17d0…`).
  - C0-full Combination `k7_v75_C0full` (`--ksp7-legacy-v75`).
  - C0 Chain `k7_p1f_C0_chain` (sha `70930358…`, `--ksp7-legacy-v75`).
- **Clean references:**
  - BPP Combination `k7_r1_comb_clean50_r0_native` (64.2 %).
  - BPP Chain `k7_eval_r1chain_r0_s2_n50` (81.4 %).
  - C0-full and C0 Chain: new `clean_legacy` runs in the pool. They agree with the earlier clean evals: 68.4 vs 68.6 %, and 1.6 vs 1.6 % (the latter on the C0 code `0e9a10f`).
- Read-outs in `k7/k8e0/an/` (`eval_analyze.py compare / taxonomy / recovery / relocalize / attention`) plus one executor script for attention on inserted chunks (§4).

## Verdict (V8_PLAN rule)
* **GO** — "BPP drops ≥ 10 pt on ≥ 2 of {pause_long, speed_0.5, retry, mixed} on either suite": **met on both suites, 3 of 4 each.** "BPP recovery ≤ 60 % on ≥ 2 of {P2-8cm, P3, P4}": **also met** (Chain RSR 10 / 16 / 22 %).
* Not PARTIAL: Combination separates as strongly as Chain on tempo (−31 / −32 pt).
* **`retry` does not separate BPP** (−3.6 pt Combination with CI touching 0; −0.4 pt Chain).
* **Warning for the thesis:** the previous key-based model (C0-full, v7.5) degrades about as much as BPP on tempo (−18 … −22 pt), and *more* than BPP on `retry` (−13 pt). Reading keys alone did not buy invariance; v8 has to show it in E3.
* **C0 Chain is not a usable reference:** clean 1.6 % (two independent evals). All its drops are floor effects. See §5.

## 1. Paired drop from each model's own clean (task-stratified bootstrap, 10 000 resamples)

**Combination**

| condition | BPP R1: rate | BPP R1: Δ [95 % CI] | C0-full (v7.5): rate | C0-full (v7.5): Δ [95 % CI] |
|---|---|---|---|---|
| clean | 64.2 | — | 68.4 | — |
| pause_long | 32.4 | **−31.8** [−36.4, −27.0] | 46.8 | −21.6 [−26.6, −16.6] |
| speed_0.5 | 33.2 | **−31.0** [−35.4, −26.8] | 50.6 | −17.8 [−22.6, −13.0] |
| mixed | 49.8 | **−14.4** [−19.0, −9.8] | 49.8 | −18.6 [−23.0, −14.0] |
| retry | 60.6 | −3.6 [−7.4, +0.2] | 55.4 | −13.0 [−17.6, −8.4] |
| P2 8 cm | 30.4 | −33.8 [−38.0, −29.4] | 29.8 | −38.6 [−42.4, −34.6] |

**Chain**

| condition | BPP R1: rate | BPP R1: Δ [95 % CI] | C0 Chain (v7.5): rate | C0 Chain (v7.5): Δ |
|---|---|---|---|---|
| clean | 81.4 | — | 1.6 | — |
| pause_long | 63.4 | **−18.0** [−22.4, −13.4] | 1.0 | −0.6 |
| speed_0.5 | 64.0 | **−17.4** [−21.8, −13.0] | 0.0 | −1.6 |
| mixed | 70.4 | **−11.0** [−15.2, −6.8] | 1.2 | −0.4 |
| retry | 81.0 | −0.4 [−4.0, +3.2] | 1.2 | −0.4 |
| P2 8 cm | 26.8 | −54.6 [−58.8, −50.4] | 0.2 | −1.4 |
| P3 | 17.6 | −63.8 [−68.0, −59.4] | 0.0 | −1.6 |
| P4 | 20.8 | −60.6 [−64.8, −56.4] | 1.0 | −0.6 |

P1 and P2-4 cm on Combination exist from Phase 1h (`K7_P1h_recovery.md`) and were not rerun.

## 2. Failure taxonomy (primary failure counts, 500 trials each)
- **BPP Combination: tempo turns BPP into a wrong-place policy.**
  - wrong_place: clean **4** → pause_long **115**, speed_0.5 **109**, mixed 40.
  - place_inaccuracy stays at 70–109 and wrong_object at 52–66.
  - This fits a policy that tracks prompt *time*: a stretched prompt pushes it toward the wrong phase or target.
- **BPP Chain: tempo breaks the hand-over between the two sub-goals.**
  - step_transition: clean 36 → pause_long 89, speed_0.5 110, mixed 85.
  - Under displacement it dominates: P2 275, P3 213 (+ wrong_place 123).
  - P4 is mostly grasp_failure 129 and stall_timeout 99.
- **C0-full Combination:** place_inaccuracy is the main mode everywhere (97 clean → 120–131). grasp_failure rises from 41 to 44–72. The tempo cost shows up as imprecision rather than wrong targets.
- **C0 Chain, clean:** wrong_object 241, wrong_place 110, step_transition 108. The policy acts, on the wrong objects: no stall, and only 10 stall_timeouts.

## 3. Recovery (P conditions; `eval_analyze recovery`)
| model | condition | triggered / applied | RSR [95 % CI] | time to recovery (s) | recovered-stage fraction |
|---|---|---|---|---|---|
| BPP Combination | P2 8 cm | 438 / 295 | 27.8 % [23.4, 32.5] | 4.0 | 0.54 |
| C0-full Combination | P2 8 cm | 494 / 341 | 14.7 % [11.1, 18.2] | 5.1 | 0.52 |
| BPP Chain | P2 8 cm | 399 / 395 | **10.1 %** [7.3, 13.2] | 5.2 | 0.28 |
| BPP Chain | P3 | 470 / 470 | **15.7 %** [12.8, 18.9] | 4.3 | 0.26 |
| BPP Chain | P4 | 464 / 464 | **22.4 %** [19.4, 25.4] | 6.7 | 0.28 |
| C0 Chain | P2 / P3 / P4 | 299 / 328 / 157 applied | 0.0 / 0.0 / 2.5 % | — | — |

- **BPP rarely recovers on Chain.** This is the strongest headline room for v8: a policy that re-localises on the pending effect key.
- **P4 now fires on Chain** (464/500 triggered). In Phase 1h on Combination it never fired (0/500).
- **`relocalize` returned `n_trials 0` for every run.**
  - BPP logs no key traces, so that is expected.
  - The C0 legacy evals (`--ksp7-legacy-v75`) also logged none. The re-localisation-accuracy read-out therefore has to come from the v8 evals (E3), which log effect / progress traces.

## 4. BPP attention on the inserted chunks (`--log-attention`)
**Method**
- Executor read-out script (not repo code): `k7/e0att.py` on 0414. Every trial stores `attn_chunks` per logged step and the transform's `source_chunks`.
- A chunk counts as *inserted* if its source chunk does not advance past every earlier chunk: the retry back-step, or a repeated paused frame.
- **Mass** = attention on inserted chunks / non-sink attention, averaged over steps.
- **Baseline** = the fraction of chunks that are inserted, i.e. uniform attention.

| suite | transform | inserted mass | uniform baseline | ratio | mass in successes / failures |
|---|---|---|---|---|---|
| Combination | retry | 0.272 | 0.231 | **1.18** | 0.251 / 0.304 |
| Combination | pause_long | 0.429 | 0.582 | 0.74 | 0.461 / 0.414 |
| Chain | retry | 0.165 | 0.158 | **1.04** | 0.164 / 0.170 |
| Chain | pause_long | 0.378 | 0.464 | 0.82 | 0.373 / 0.387 |

Reading:
- **BPP does not ignore redundant chunks.**
  - On `retry` it attends to the inserted back-step at or above its share (1.04–1.18×). On Combination, failures put more mass there than successes (0.30 vs 0.25).
  - On `pause_long` it discounts paused frames only mildly (0.74–0.82×). About 40 % of its prompt attention still sits on frames that carry no new information.
- **Other attention statistics** (`eval_analyze attention`):
  - The argmax-over-time correlation is weak under both transforms: Spearman with time −0.15…+0.12.
  - The sink mass is 0.38–0.66.

## 5. C0 Chain (v7.5): clean 1.6 %, a reference problem, not an eval problem
- The same 1.6 % comes from two evals: the C0 code `0e9a10f` (`k7_eval_c0chain_s2_n50`) and current code with `--ksp7-legacy-v75` (`k8_e0_c0chain_clean_legacy`).
- **Failure shape:** 98 % of the episodes run to the 550-step limit. The failures are wrong_object / wrong_place / step_transition, not stalls.
- **Training:** C0 Chain's train-log `l_diff` was 1.6 × BPP's at matched epochs (K8_E1 report §1).
- **Implication for v8:** S8 Chain uses the same training and eval stack (different method code). Its E2 clean eval (auto-armed at E2 Chain completion) is the first check that KSP-family models work on Chain at all.
- **Early signal:** a clean eval of the E1 2-epoch S8 checkpoint is running on 0414 g0/g1 (`k8_e1_S8chain_clean_s{2,3}_n50`). It is diagnostic only: 2 of 7 epochs on the old compiler.

## 6. Open questions for the planner
1. `retry` does not separate BPP on either suite. Keep it as a no-regression row, or drop it from the headline?
2. C0-full is hurt by tempo almost as much as BPP. The paper's redundancy claim therefore rests entirely on v8 in E3, not on "key models" in general.
3. The re-localisation read-out needs key traces. E3 should use the v8 eval logging; the legacy C0 evals cannot provide it.

## 7. Engineering notes from this phase (server scripts, not repo code)
- `k7/evalq_start.sh` now accepts an absolute job-file path. Before this, the armed post-E2 eval would have failed the same way the first E1-checkpoint eval launch did.
- `TMPDIR` for jobs is now node-local (`/tmp/gch_tmp`) in `k7/env.sh` and `k7/p1f_run.sh`. These files are executor launch scripts on the NAS, not in the repo, so there is no repo commit for this fix. The E2 runs crossed epoch boundaries with 0 Tracebacks (E1 had 94).
