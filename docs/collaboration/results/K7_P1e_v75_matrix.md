# K7 P1e — v7.5 matrix (nine 2-epoch smokes) + C0-full (ws6, 13 epochs)

Executor run, 2026-10-13/14. Code: `cvpr27-dev` @ `df38918` (v7.5 = `81eddd1` + the C-nec fix `df38918`). Probe tool:
`1c6ac28` adds `k7_probes.py pa --window posterior|prior` (P-a''; diagnostics only). Decision doc
`design/v7_5_decision_fable.md` §4 + §6; runbook Phase 1e.

**Verdict (§4.4).**
* **PRIMARY passes in every run, by a wide margin.** P-a'' with the posterior window and scaffold null, at τ(0.154):
  * C0: Δ_ss(late, low-t) = **+76.5 %** (CI 67.1–86.4). C0s1: **+77.6 %** (68.7–87.3).
  * |Δ(same task, other demo)| ≤ 0.32 % in every group.
  * Cell loss = **1.000 ×** BPP@2ep (C0s1: 0.982 ×).
  * **The prior-window read equals the posterior read** in every run (C0: +76.1 %), and the leak L_p/L_q − 1 is ≤ 0.6 % everywhere. The goal is now read through the deployable path, not through hindsight.
* **Geometry fails in every S2 run, so no row of the §4.4 table applies.** Every row assumes "passes PRIMARY + geometry" or a PRIMARY failure. I stop here for Fable/Opus and the user.
  * **Agentview collapse is seed- and variant-dependent.**
    * Collapsed: C0 (seed 0), C-veldrop, C-nec and C0-full. In these, agentview conf falls to 0.02–0.04 and static_map to 0.03–0.12 after ≈ 0.3 of the run; θ_av is constant or ≈ 0.1 in C0-full.
    * Healthy agentview: C0s1, C-B, C-I′, C-H′, C-vel (conf 0.23–0.29, static_map 0.71–0.81, θ_av 0.93–0.96).
  * **Wrist bottom-centre 3 cells < 0.6 in every healthy-agentview run** (0.33–0.52). Only C0 (0.61) and C-nec (0.63) clear 0.6, and both have a collapsed agentview.
* **C0-full (ws6, 13 epochs):** the read keeps growing.
  * Posterior-window Δ_ss = +152 % (ep 4) → +236 % (ep 6) → +361 % (ep 8) → **+712 %** (final).
  * Prior window: **+714 %** at 1.0 T. That is **0.56 × BPP R1 final's cell** (+1265 %), so the §3 prior-window criterion at 1.0 T (≥ 0.5 ×) holds.
  * The other §3 targets miss:
    * key compression never starts (λ ≤ 3·10⁻⁴, kept/n = 1.00 to the end, criterion 0.2–0.6);
    * H_q = 2.19 (criterion ≤ 1.5);
    * P-b′ early nearest-after = 15 % (criterion ≥ 25 %);
    * agentview conf 0.02 and static_map 0.02 from 0.3 T on;
    * wrist conf 0.06.
  * Holding: agree 0.86 ∈ [0.5, 0.95]; transition p(+1) = 0.28 > 0.05; leak ≤ 0.6 %.
* **C0-full first rollout eval** (Combination clean, 50 inits × 10 held-out tasks, same runner/seed as BPP R1): **343/500 = 68.6 %** (95 % CI 64.8–72.4) vs BPP R1 64.2 % (`r0_native`; paired Δ **+4.4 pt**, 95 % CI −0.6 to +9.4) and 63.2 % (`r1_post_action`; paired Δ +5.4 pt, CI +0.4 to +10.4). This clears the Phase 2 Combination GO number (≥ 67.2 %), and the last-10 % agree is 0.86 ≥ 0.70. The paired CI against the 64.2 % baseline still includes 0. Action jitter mean |a_t − a_{t−1}| over the 6 arm dimensions = 0.01072 vs 0.00914 = **1.17 ×** BPP R1's (`r1_post_action` eval, the same prompt time domain; translation 1.19 ×, rotation 1.09 ×, gripper 1.14 ×) (criterion ≤ 1.2 ×). Every failure is a timeout, as for BPP: 157 timeouts vs BPP's 184, so the stop/timeout class is not inflated. An earlier read on the first 120 trials looked like 2 ×; that was the task mix of the first tasks, not the policy.
* **Arms vs C0** (for the planner):
  * C-H′ reads most: +101 %, with a healthy agentview.
  * C-B / C-I′ +82 / +84 %.
  * C-vel reads less (+49 %) at a lower loss (0.835 ×). The "C-vel ≥ C0 by > 10 %" row does not apply.
  * C-veldrop +59 %.
  * C-nec +65 %, with a loss 1 % worse than C0, so the nec-safe arm is not adopted (needed ≥ 5 % better).
  * C-S1 +88 % (S1 has no geometry block).
  * **No method code was changed.**

## 1. Runs
All runs: Combination, R1 selection, hard negatives (`hard_negatives_combination.json`), real schedule, seed 0 unless noted. Tests first: `pytest -q ksp7/tests` → **104 passed** (incl. CUDA bf16 and the v7.5 tests; Volcano 0414 GPU 0).

| id | variant | world size / GPUs | steps | status | step time (last decile) | peak alloc | final EMA sha256 (first 12) |
|---|---|---|---|---|---|---|---|
| C0 | `S2` | 1 / 0414 g0 | 17 712 | stopped_after_epoch | 0.753 s | 48 GB | `6e4305362e70` |
| C0s1 | `S2 --seed 1` | 1 / 0414 g1 | 17 712 | stopped_after_epoch | 0.758 s | 48 GB | `d76c139d1ac5` |
| C-B | `C_B` | 1 / 0414 g2 | 17 712 | stopped_after_epoch | 0.760 s | 48 GB | `2fcb28e1869f` |
| C-I′ | `C_I` | 1 / 0414 g3 | 17 712 | stopped_after_epoch | 0.760 s | 48 GB | `0b133c792b64` |
| C-H′ | `C_H` | 1 / 0414 g4 | 17 712 | stopped_after_epoch | 0.759 s | 48 GB | `2e25be8a6973` |
| C-vel | `C_vel` | 1 / 0414 g5 | 17 712 | stopped_after_epoch | 0.759 s | 48 GB | `a4fd86a4b1a5` |
| C-veldrop | `C_veldrop` | 1 / 0414 g6 | 17 712 | stopped_after_epoch | 0.762 s | 48 GB | `58b7c7d680a8` |
| C-nec | `C_nec` | 1 / 0414 g7 | 17 712 | stopped_after_epoch | 0.756 s | 49 GB | `9af976e72e15` |
| C-S1 | `S1` | 1 / 1012 g7 | 17 712 | stopped_after_epoch | 0.726 s | 48 GB | `42799d187dc6` |
| **C0-full** | `S2` | **6** / 1012 g0–5 | 19 188 (13 ep) | **complete** | 0.82 s (0.90 s in the last 20 %) | 50 GB | `2b3fe49c21f5` |

* Start-up checks: bank = 164 from step 1; hard_used 0.70; bank_mb 590–625; no non-finite values in any log.
* Copies of C0-full's `latest.ckpt` were taken after epochs 4, 6 and 8 (`checkpoints/ep{4,6,8}.ckpt`, engineering only).
* Wall time:
  * smokes 23:09 → ≈ 03:00 UTC;
  * C0-full 23:09 → 04:05 UTC.
  * Including the ≈ 6 min dataset initialisation with 10 runs reading the NAS at once.

## 2. Read-outs at 2 epochs (200 batches, fixed noise, the same batches as BPP@2ep)

### 2.1 Probe conditions
* **P-a'' q:** `pa --progress 0.154 --window posterior` (scaffold null = v7.5 default; C-B / C-I′ also run with the scaffold off in the probe).
* **P-a'' p:** `--window prior`, i.e. `read(..., actions=None)`.
* **Leak:** L_true(prior) / L_true(posterior) − 1 on late ∧ low-t, paired by batch.
* **Loss/BPP:** cell loss with the posterior window ÷ `pa_bppref.npz`.

### 2.2 Results

| id | P-a'' q Δ_ss late∧low-t (CI) | max \|Δ_st\| | P-a'' p Δ_ss | leak | loss_q/BPP@2ep | P-b′ early nearest-after | PRIMARY |
|---|---|---|---|---|---|---|---|
| **C0** | **+76.5 %** (67.1, 86.4) | 0.22 % | +76.1 % | +0.1 % | 1.000 | 20.7 % | **PASS** |
| **C0s1** | **+77.6 %** (68.7, 87.3) | 0.32 % | +77.6 % | +0.2 % | 0.982 | 20.9 % | **PASS** |
| C-B | +81.8 % (72.0, 92.0) | 0.29 % | +81.4 % | +0.2 % | 1.010 | 18.7 % | PASS |
| C-I′ | +83.6 % (73.7, 94.1) | 0.20 % | +83.5 % | +0.2 % | 0.993 | 18.9 % | PASS |
| C-H′ | **+101.3 %** (88.5, 114.9) | 0.27 % | +101.1 % | +0.1 % | 0.991 | 21.1 % | PASS |
| C-vel | +49.1 % (42.0, 56.7) | 0.18 % | +48.9 % | +0.1 % | 0.835 | 18.7 % | PASS |
| C-veldrop | +58.8 % (50.8, 67.2) | 0.24 % | +58.7 % | +0.1 % | 0.877 | 18.4 % | PASS |
| C-nec | +65.1 % (56.9, 73.5) | 0.12 % | +64.7 % | +0.2 % | 1.010 | 22.0 % | PASS |
| C-S1 | +88.2 % (77.2, 99.4) | 0.29 % | +87.8 % | +0.1 % | 0.961 | 12.8 % | PASS |

**Flags:**
* None of the runs has prior Δ < 0.5 × q Δ.
* None has a leak > 10 %.

### 2.3 Geometry (must hold) and meter
Geometry targets:
* **Agentview:** conf ≥ 0.2 and static_map mean ≥ 0.7 (last decile, log); θ_av ∈ [0.93, 1.03] and not constant (P-c′).
* **Wrist:** conf ≥ 0.15 and bottom-centre 3 cells ≥ 0.6 (log).

Meter: S_hard ≥ 0.15 and rising.

| id | agentview conf d0 → d9 | agentview static_map d0 → d9 | θ_av (P-c′) | wrist conf d9 | wrist bottom-centre 3 d9 | θ_wrist | S_hard d0 → d9 | nec_acc_hard (meter) d9 | geometry |
|---|---|---|---|---|---|---|---|---|---|
| C0 | 0.23 → **0.03** | 0.84 → **0.12** | **0.72** | 0.23 | 0.61 | 0.82 | 0.006 → 0.78 | 0.67 | **fail** (agentview) |
| C0s1 | 0.28 → 0.29 | 0.82 → 0.71 | **0.93** (edge) | 0.17 | **0.36** | 0.64 | 0.006 → 0.73 | 0.66 | **fail** (θ_av 0.929, wrist bc3) |
| C-B | 0.25 → 0.24 | 0.82 → 0.78 | 0.96 | 0.22 | **0.42** | 0.76 | 0.005 → 0.75 | 0.68 | **fail** (wrist bc3) |
| C-I′ | 0.25 → 0.28 | 0.83 → 0.76 | 0.93 | 0.22 | **0.52** | 0.80 | 0.008 → 0.84 | 0.66 | **fail** (wrist bc3) |
| C-H′ | 0.21 → 0.23 | 0.84 → 0.78 | 0.94 | 0.23 | **0.44** | 0.86 | 0.007 → 1.03 | 0.66 | **fail** (wrist bc3) |
| C-vel | 0.23 → 0.26 | 0.83 → 0.81 | 0.96 | 0.18 | **0.33** | 0.81 | 0.007 → 0.50 | 0.67 | **fail** (wrist bc3) |
| C-veldrop | 0.21 → **0.04** | 0.84 → **0.10** | **0.80** | 0.24 | **0.50** | 0.78 | 0.006 → 0.66 | 0.66 | **fail** |
| C-nec | 0.22 → **0.02** | 0.84 → **0.03** | **0.80** | 0.22 | 0.63 | 0.86 | 0.006 → 0.66 | 0.69 | **fail** (agentview) |
| C-S1 | — | — | — | — | — | — | 0.007 → 0.94 | 0.67 | (no IRLS reader) |

Observations:
* S_hard is ≥ 0.15 and rising in every smoke.
* The 7 × 7 maps are in `K7_P1e/<id>.json` (`pc_prime.*.map`).
* In the collapsed runs the agentview conf falls between deciles 0 and 3. This is with the necessity head detached (meter only) and the CF hinge still at 0 (it starts after the unlock at ≈ 0.1 of the smoke).

### 2.4 C0-full checkpoints (ws6)
| ckpt | progress | P-a'' q Δ_ss (CI) | P-a'' p Δ_ss | leak | max \|Δ_st\| | P-b′ near | θ_av / θ_wrist | agentview conf / static | wrist conf / bc3 |
|---|---|---|---|---|---|---|---|---|---|
| ep 4 | 0.308 | +152 % (137, 170) | +155 % | +0.6 % | 0.17 % | 24.0 % | 0.093 (const) / 0.44 | 0.028 / 0.02 | 0.055 / 0.04 |
| ep 6 | 0.462 | +236 % (207, 268) | +233 % | +0.2 % | 0.53 % | 20.2 % | 0.097 (const) / 0.46 | 0.021 / 0.02 | 0.074 / 0.06 |
| ep 8 | 0.615 | +361 % (313, 415) | +360 % | +0.1 % | 0.17 % | 15.5 % | 0.099 (const) / 0.49 | 0.020 / 0.02 | 0.059 / 0.10 |
| final | 1.0 | **+712 %** (608, 822) | **+714 %** | +0.2 % | 0.27 % | 15.2 % | 0.118 / 0.49 | 0.020 / 0.02 | 0.061 / 0.10 |

C0-full train log per decile (`K7_P1e/C0full_log.json`):

| decile (progress) | l_diff | H_q / H_p | agree | kept/n | λ | β_cf | τ | transition | S_hard | nec_hard |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 (0.10) | 0.167 | 2.14 / 1.78 | 0.22 | 1.00 | 0 | 0 | 1.00 | .60/.30/.10 | 0.10 | 0.60 |
| 2 (0.30) | 0.038 | 1.79 / 1.82 | 0.53 | 1.00 | 0 | 0.15 | 0.63 | .60/.30/.10 | 1.18 | 0.69 |
| 3 (0.40) | 0.030 | **1.33** / 1.40 | 0.71 | 1.00 | 1e-4 | 0.20 | 0.38 | .60/.30/.10 | 1.88 | 0.68 |
| 5 (0.60) | 0.028 | 2.12 / 2.13 | 0.75 | 1.00 | 3e-4 | 0.20 | 0.25 | .60/.30/.10 | 3.63 | 0.68 |
| 9 (1.00) | 0.022 | **2.19** / 2.20 | 0.86 | **1.00** | 3e-4 | 0.20 | 0.25 | .65/.28/.07 | 8.51 | 0.68 |

* H_q dips to 1.33 at 0.4 T, then returns to ≈ 2.2.
* The kept fraction never leaves 1.00 (expected_keys ≈ 10).
* S_hard is a ratio with no upper bound; it keeps rising.

## 3. §4.4 decision table — reading
| row | condition | met? |
|---|---|---|
| 1 | C0 passes PRIMARY + geometry | PRIMARY yes (both seeds); **geometry no** (seed 0: agentview collapse; seed 1: wrist bottom-centre 0.36, θ_av 0.929) |
| 2 | C0 fails, C-H′ passes | C0 does not fail PRIMARY. C-H′: PRIMARY yes, geometry no (wrist bc3 0.44) |
| 3 | C0 & C-H′ fail, C-B passes and C-I′ keeps ≥ 70 % | C-B: PRIMARY yes, geometry no (wrist bc3). C-I′ keeps more than C-B (83.6 vs 81.8 %) |
| 4 | C0 & C-H′ fail, C-S1 passes | — |
| 5 | everything ≤ 15 % | no (all ≥ 49 %) |
| 6 | C-vel ≥ C0 by > 10 % Δ with better loss | no (Δ 49 % < 76.5 %; loss better 0.835) |

**Not covered by the table.**
* The read is solved in every arm (including the prior window, with no leak). The remaining blockers are:
  * (a) the geometry block, i.e. the agentview IRLS collapse (seed / variant dependent, and total in C0-full) and wrist bottom-centre < 0.6 everywhere;
  * (b) in C0-full: no key compression (kept/n = 1.00), H_q ≈ 2.2 and P-b′ 15 %;
  * (c) rollout jitter / success (§4).
* The rollout eval of C0-full already meets the Phase 2 Combination GO number: 68.6 % ≥ 67.2 %, agree 0.86 ≥ 0.70, jitter 1.17 × ≤ 1.2 ×. Its paired gain over the 64.2 % baseline is +4.4 pt, with a CI that includes 0.
* Per the rules this goes back to Fable/Opus + the user. The question for them is whether C0-full counts as Phase 2 despite the geometry block and kept/n = 1.00, or whether the geometry has to be fixed first.

## 4. C0-full rollout evaluation (first eval; `tools/ksp/eval_run.py --policy-kind ksp7`)
`eval_run.py --policy-kind ksp7`, C0-full final EMA `2b3fe49c…`.
* Protocol: Combination, 50 inits × 10 held-out tasks, seed 2, default prompt time domain `r1_post_action`, single GPU (1012 g4), 04:11–05:10 UTC.
* Runner and seeding are identical to the BPP R1 baseline runs (`runs/k7_r1_comb_clean50_{r0_native,r1_post_action}`), so trials are paired by task / init.
* Outputs: `runs/k7_v75_C0full_comb_clean50`, `K7_P1e/eval_*.json`.

| | success | 95 % CI | paired Δ vs C0-full (bootstrap, task-stratified) | timeouts | jitter arm-6 (CI) |
|---|---|---|---|---|---|
| **C0-full (v7.5, ws6, 13 ep)** | **343/500 = 68.6 %** | 64.8–72.4 | — | 157 | 0.01072 (0.01011–0.01138) |
| BPP R1 `r0_native` (baseline) | 321/500 = 64.2 % | 60.8–67.6 | **+4.4 pt** (−0.6, +9.4); only-C0 128, only-BPP 106 | 179 | 0.00917 |
| BPP R1 `r1_post_action` | 316/500 = 63.2 % | 59.8–66.6 | +5.4 pt (+0.4, +10.4) | 184 | 0.00914 |

Per task, successes out of 50 (C0-full / BPP R1 r0_native):

| task (short) | C0-full | BPP R1 |
|---|---|---|
| table centre → cookie box | 29 | 38 |
| top drawer of wooden cabinet → … | 21 | 27 |
| next to cookie box → black bowl | 36 | 37 |
| next to plate → stove | 39 | 45 |
| on cookie box → black bowl | **16** | **41** |
| on cookie box → wooden cabinet | **50** | **4** |
| on plate → black bowl | **34** | **11** |
| on plate → table centre | 37 | 29 |
| on stove → ramekin | 40 | 49 |
| on wooden cabinet → between … | 41 | 40 |

Notes:
* The gains and losses are concentrated in three tasks: +46, +23 and −25. That is a large per-task swing for one seed.
* The PACE-matched 10 × 10 protocol and the Chain suite are not run yet; they are Phase 2 items once the configuration is decided.

## 5. GPU hours
* Smokes: 9 × ≈ 3.8 h ≈ **34 GPU-h**.
* C0-full: 6 × 4.9 h ≈ **30 GPU-h**, plus its probe GPU ≈ 5 h.
* Smoke probes: 9 × ≈ 1 h ≈ **9 GPU-h**.
* C0-full final probes in parallel: 4 × 0.3 h.
* Eval: 1 GPU-h.
* **Total ≈ 80 GPU-h** (A100-80GB, Volcano).

## 6. Deviations and incidents (engineering)
* **Queue scripts (executor-side, not repository code).**
  * The first probe queues treated the trainer's `initializing` status as terminal. CS1's probe queue and the C0-full copier exited at start-up.
  * Fixed (terminal = `stopped_after_epoch | complete | failed`) and relaunched 4 min after the runs started, before any checkpoint existed, so nothing was lost.
  * The C0-full fan-out script, which parallelises the last checkpoint's probes after training, matched its own name when stopping the serial queue. It stopped itself together with that queue; I relaunched it with an exact pattern. The final-checkpoint probes ran once, complete, at 04:09–04:26.
* **GPU 6 of Volcano 1012 was taken by another user's job** (chenhaoyu, openwam) after C0-full finished. Not touched.
* P-a'' for C-B / C-I′ runs with the scaffold null (the v7.5 deployment condition), as the doc specifies.
* P-c′ for C0-full ep 4/6/8 is on the epoch copies. τ is pinned to the checkpoint's progress (`--progress N/13`).
* The `K7_P1d` V2/V9/V10 checkpoints are kept; the other ten v7.4 smokes' checkpoints and every training_state were deleted (≈ 137 GB), as the planner asked.

## 7. Reproduce
```
# Volcano NAS (k7 dir): prepare + launch + read-out queues, then the summary
p1e_matrix.sh prepare; p1e_matrix.sh launch 0414; p1e_matrix.sh launch 1012
p1e_probe_launch.sh                               # 0414 smokes: p1e_probeq.sh GPU ID RUN S1|S2 0.154 CKPT
p1e_c0full.sh 6; p1e_c0full_fanout.sh             # C0-full copies (ep 4/6/8) + read-outs
c0full_eval.sh 4; k7_jitter.py <eval dirs>        # rollout eval + jitter
$PY p1e_summary.py k7/p1e/summary                 # = K7_P1e/p1e_summary.py
```
* The per-run JSON (probes, per-decile log, 7 × 7 maps) is in `K7_P1e/<id>.json`; the table in `K7_P1e/all.json`.
* The scripts are in `K7_P1e/scripts/`.
