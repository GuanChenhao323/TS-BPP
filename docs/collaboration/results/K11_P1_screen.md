# K11 Phase 1 — full-module 2-ep screen (tanh gates; superseded by the zero-weight fix, K11_P1_fix_zero_weight.md): clean 55.2 (neutral band), the slow pathway has NOT switched on (|γ| ≤ 0.004, candidate gate frozen at sigmoid(−2))

SSH executor, 2026-10-19 (UTC). Runbook Phase 1e Phase 1. Gate row: `tools/ksp11/k11_gate_b.py run --name V11`
(`$AUD/k11_P1/gate/k11_gate_b_V11.{json,md}`).

## What was evaluated (deviations from the runbook launch, both recorded)
- **Checkpoint = the epoch-2 EMA of the Phase 2 main run** `k11_chain` (`checkpoints/epoch_0002_ema.ckpt`, 2026-10-19 07:38 UTC),
  not a separate 2-ep run. The screen config is identical (`ksp11_dinov2`, seed 0, the official 7-ep cosine schedule, init v92c
  Chain Stage 0; the screen only adds `--stop-after-epoch 2`), so the epoch-2 EMA of the main run is the same model up to
  run-to-run nondeterminism. The separate run `k11_chain_ep2` failed twice on 1010 (a DataLoader-worker SIGSEGV at step 333,
  then CUDA OOM when another user's job took g0–3; `results/K11_P0_phase0.md`); it can be re-run as the second sample when a
  free 8-GPU set exists.
- **World size 8 × batch 100** (user decision, `K11_P0_phase0.md`): global batch 800, LR = base × 8; 2 epochs = 6 532 optimizer
  steps vs 8 708 for the ws6 × 100 references below (same number of samples).
- Backbone DINOv2 ViT-B/14 @ 196 (`K11_P0_weights.md`).
Evals: held-out Chain, `--seed 2 --n-inits 50` (500 episodes per cell), 1010 g4–7, `--log-attention`.

## Result
| row | clean [95 % CI] | P2 (8 cm) | pause_long | D2b farthest | D2b nearest | first sub-task | success \| first |
|---|---|---|---|---|---|---|---|
| **V11** (2 ep, ws8) | **55.2** [51.2, 59.2] | 17.2 [14.2, 20.2] | 55.6 [51.4, 59.6] | 56.0 [52.2, 60.0] | 59.6 [55.6, 63.4] | 92.2 | 0.59 |
| L2 (2 ep, ws6) | 61.2 | 20.6 | 61.0 | | | | |
| M0_tempo (2 ep) | 60.0 | 18.6 | | | | | |
| BPP R1@256 (2 ep) | 57.6 | 17.6 | | | | | |
P2 recovery: RSR 8.0 [5.5, 10.8] (triggered / applied 412 / 400). pause_long inserted-chunk attention mass (fast path) 0.131.
Full-schedule bars: Chain 7 ep BPP@256 81.8 / M0_tempo 79.4 / L2 81.6.

**Runbook reading**: helps (clean ≥ 59.2 and P2 ≥ 23): no · **neutral [55.2, 59.2): yes** (at the lower edge) · below 55.2:
no · gates on (both |γ| > 0.2): **no** · Phase 2 stop rule (clean < 55.2 AND both gates > 0.2): **no → the main run continues.**

## Slow pathway statistics
Eval traces (mean over the 500 trial jsons' `ksp11_summary`, clean; P2 / pause_long / D2b identical to 3 decimals):
- **γ1 = tanh a_1 = −0.0002, γ2 = tanh a_2 = 0.0013** → the slow (Z) and explicit (R) slots enter the cond with ≈ 0 weight.
- **Candidate gate g = 0.1192 for every kind** (grasp, release, transit_start, transit_end, first, last, random) and every
  trial = sigmoid(−2.0) = the initial `cand_gate_bias0` to 4 decimals: g has not moved.
- C 10.6 candidates (n_transit 1.90, n_events 3.74), budget fraction 0.96; κ event / random 0.040 / 0.041; readout attention mass
  event / random 0.704 / 0.189. pause_long: C 12.0, n_transit 2.49, 2.70 inserted candidates / trial with the same g.
Train log (rank 0, 258 logged rows, steps 1 → 10 951 = epochs 1–3 of the main run):
| step | 1 | 1 101 | 3 301 | 5 451 | 7 651 | 9 851 | 10 951 |
|---|---|---|---|---|---|---|---|
| a_1 | 0.0000 | −0.0001 | −0.0004 | −0.0006 | 0.0009 | −0.0012 | −0.0005 |
| a_2 | 0.0000 | 0.0002 | 0.0005 | −0.0003 | 0.0019 | 0.0018 | 0.0039 |
| g event / random | 0.119 / 0.119 | (const.) | | | | | 0.119 / 0.119 |
Step time 1.03–1.07 s (ws8, 0414 A100-80GB).

## For Fable (FABLE-REVIEW; no change made — it would change the numbers)
The gates have not opened after 2 epochs (and 1 more): |a_1|, |a_2| ≤ 0.004 and drifting, and the candidate gate is exactly at
its initialisation. With `gate_init: zero`, every slow-pathway parameter receives its gradient through tanh(a) ≈ 0, so the
matcher / readout / candidate gate are effectively not trained while a stays ≈ 0, and a itself moves by ~1e-4 per 1 000 steps
at the diffusion LR. At 2 ep the screen therefore measures the L2 fast path (ws8) plus a near-zero slow contribution; the
55.2 vs L2 61.2 gap is then not attributable to the slow pathway (candidates: the ws8 step count / LR scaling, and
nondeterminism — the separate ws6 L2 2-ep run is the reference). Questions: is a faster gate opening intended (e.g. a separate
LR or a non-zero init for a_1 / a_2, or b_g), and should the 7-ep main run continue as is (it will, under the runbook stop rule)?

## Files
`$AUD/k11_P1/V11/{clean,P2,pause_long,d2b_farthest,d2b_nearest}` (+ `.log`), `$AUD/k11_P1/gate/k11_gate_b_V11.{json,md}`;
launcher `k7/k11/k11p1_from_main.sh`.
