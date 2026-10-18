# v8 (EKP) — the lean experiment plan (2026-10-14; PI: only experiments that move the main line)

Design: `design/v8_insight_fable.md` (§0–§C, rounds §G, §H). Single training seed 0, paired evals, low-data protocol
(20 + 5 demos/task) unless stated. PACE = concurrent work: cited, not reproduced.

## Stop now (not on the main line)
* `E_comp_C` (v7.7 compression) — cancel; `full-data C0` — cancel; `S2_nc --window-source prior` eval — skip.
* `E_comp_C_hw` — let it finish if < 2 h left, no evals. S2_nc default (filter) eval and the C0 Chain paired eval:
  finish (clean references for the paper's "pose-reading" row).

## The experiments (in order; nothing else)
| id | what | why it is necessary | cost |
|---|---|---|---|
| **E0** | **Falsification matrix** on existing checkpoints (BPP R1 Comb + Chain, C0-full Comb, C0 Chain): clean, `pause_long`, `speed_0.5`, `retry`, `mixed`; `P2` at 8 cm, `P3`, `P4` (Chain) | decides whether the thesis protocols separate BPP at all → main suite and headline rows | ≈ 20 GPU-h, today |
| **E1** | v8 smoke, Chain, 2 epochs | g / j learn (held-out g accuracy, key recall vs oracle stages), loss parity with BPP@2ep | 2 h × 6 GPU |
| **E2** | v8 main low-data runs: Chain (7 ep) and Combination (13 ep) | the method rows | 6.5 h + 5 h × 6 GPU |
| **E3** | eval matrix for v8 = E0's conditions + clean 1000 paired + re-localisation accuracy / latency | the headline table: clean ≥ BPP, redundancy drop ≪ BPP, recovery ≫ BPP | ≈ 15 GPU-h |
| **E4** | 3 ablations, Chain only: (a) keys = all chunks (no compiler), (b) no progress (window off), (c) history-trusting progress (running max of j = the PACE-like mechanism) | one per claim: keys, progress, state-not-history | 3 × 6.5 h × 6 GPU |
| **E5** | full-data (50 demos/task) v8, both suites | SOTA table vs BPP author checkpoints (86.8 / 78.4) and PACE (cited) | 2 runs |
| (if time) | BPP + redundancy augmentation; UMI pilot | fair-baseline objection; real-robot story | — |

## E0 decision rule (report `results/K8_E0_falsification.md`)
Paired drop from clean per model (task-stratified bootstrap) and, for P2/P3/P4, recovery success + wrong-stage rate.
* GO (thesis carried by LIBERO-Gen): BPP drops ≥ 10 pt on ≥ 2 of {pause_long, speed_0.5, retry, mixed} on either suite,
  or BPP recovery ≤ 60 % on ≥ 2 of {P2-8cm, P3, P4}.
* PARTIAL: only Chain separates → Chain is the main suite, Combination = no-regression.
* NO-GO (BPP within 5 pt everywhere): the paper rests on the re-localisation quantity + Chain P4 + UMI; report to
  the planner before E2.
