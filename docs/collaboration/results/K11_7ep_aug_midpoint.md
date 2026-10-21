# 7-ep aug baselines — mid-eval note (BPP-aug), 2026-10-21 09:05 PDT

Executor, early-trend report (eval about half way). Final numbers in K11_7ep_aug (later today).

**Status:**
- **k11G_bpp_aug7**: trained 06:27 → 15:30 UTC (7 ep, ws4, 100-task aug mix, aug_task_weight 3); evals of the epoch-7 EMA
  running (`/dev/shm` BPP, n-envs 25).
- **k11G_l2_aug7**: epoch 6 of 7, ≈ 12:00 PDT.
- **k11G_m0_aug7**: queued to launch automatically after L2-aug (≈ 12:00 PDT) with the same aug settings.

**BPP-aug 7 ep vs BPP R1@256 7 ep without aug, same held-out tasks** (first 4–5 of 10, 50 inits each):

| cell | BPP-aug | BPP (no aug) | Δ |
|---|---|---|---|
| clean | 70.0 | 80.0 | **−10.0** |
| reloc 3 cm | 56.8 | 64.8 | −8.0 |
| reloc 5 cm | 40.4 | 38.0 | +2.4 |
| reloc 8 cm (4 tasks) | 13.5 | 8.0 | +5.5 |

- Clean and 3 cm drop by 8–10 points; 5 / 8 cm gain 2–5.
- This differs from Screen D at 2 ep, where L2-aug clean was +2.8 over L2.
- A possible cause (not tested): with weight 3 over 100 / 311 tasks, about 59 % of batches come from aug tasks (Screen D:
  41 %). The originals are diluted further, over 3.5× more steps.
- **Decision needed before ≈ 12:00 PDT:** M0_tempo-aug will launch with the same weight. If the PI / Fable want a milder
  weight (e.g. 1) or a different mix for M0, say so before then; the launch is a single queued script and can be held.

## Update 09:50 PDT — the full 10-task wave-1 cells reverse the midpoint reading

BPP-aug (w3) 7 ep, epoch-7 EMA, all 10 held-out tasks × 50 (task-stratified bootstrap 95 % CI), vs BPP R1@256 7 ep without aug
(K10_P1d / d2c):

| cell | BPP-aug w3 | BPP (no aug) | Δ |
|---|---|---|---|
| clean | 78.4 [75.2, 81.6] | 81.8 | −3.4 |
| reloc 3 cm | 65.6 [61.8, 69.4] | 69.0 | −3.4 |
| **reloc 5 cm** | **53.4** [49.6, 57.2] | 44.0 | **+9.4** |
| reloc 5 cm relational | 58.2 [54.6, 61.8] | — | |
| **reloc 8 cm** | **22.8** [19.4, 26.2] | 11.2 | **+11.6** |

- The first 5 tasks were the worst ones for aug. Over all 10, w3 costs about 3 on clean and 3 cm and **gains 9–12 at 5 / 8 cm**.
- M0-aug is still queued at **w1** per e6f0f07; it launches automatically when L2-aug w3 finishes (≈ 12:00 PDT). If w3 is
  wanted for M0 instead, say so before then; otherwise the L2 w1 vs w3 pair answers the weight question.
- L2-aug w1 launches on GPUs 4–7 after BPP-aug's wave 2.
