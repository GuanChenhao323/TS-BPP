# K11 Phase 1 screen, second sample with the zero-weight fix: clean 52.6 (below 55.2); the slow pathway opens, then the candidate gate closes itself (g → ~0)

SSH executor, 2026-10-19 (UTC). Checkpoint: the epoch-2 EMA of the fixed main run `k11_chain` (code 7e7d53c, `gate_init: zero_weight`,
`ksp11_dinov2`, ws8 × 100, started 09:58 UTC; 2 DataLoader-worker SIGSEGV crashes resumed from complete epoch states). Evals:
held-out Chain, seed 2, 500 episodes per cell, 1010 g4–7 (`k7/k11/k11p1_zw.sh`). Gate row: `k11_gate_b.py run --name V11zw`
(`$AUD/k11_P1/gate/k11_gate_b_V11zw.{json,md}`).

## Result (epoch-2 EMA)
| row | clean [95 % CI] | P2 (8 cm) | pause_long | D2b farthest | D2b nearest | first sub-task | success \| first |
|---|---|---|---|---|---|---|---|
| **V11zw** (zero-weight fix, ws8) | **52.6** [48.6, 56.6] | 18.8 [15.6, 22.0] | 50.8 [46.8, 54.8] | 54.6 [50.6, 58.6] | (running) | 90.0 | 0.57 |
| V11 (tanh gates = slow path off, ws8) | 55.2 | 17.2 | 55.6 | 56.0 | 59.6 | 92.2 | 0.59 |
| L2 (2 ep, ws6) | 61.2 | 20.6 | 61.0 | | | | |
P2 recovery RSR 9.7 [6.8, 12.6] (V11: 8.0).

Paired on (task, init), V11zw − V11 (the same ws8 protocol; V11 ≈ the fast path alone): clean **−2.6 [−7.2, +2.0]**, P2 +1.6
[−2.0, +5.2], pause_long **−4.8 [−9.4, +0.0]**, D2b farthest −1.4 [−6.0, +3.2].

**Runbook reading** (k11_gate_b): below 55.2: yes · gates on (both |γ| > 0.2): yes (γ = 1 by construction under zero_weight) →
**Phase 2 stop rule: yes** (formally). See "For Fable": the rule was written for the tanh gates.

## Slow pathway: opens, then the candidate gate shuts every candidate
Eval traces (mean over the clean trials' `ksp11_summary`): γ1 = γ2 = 1; **candidate gate g ≈ 0 for every kind**
(grasp 0.0001, release 0.0012, transit_start 0.0001, transit_end 0.0006, first 0.0000, last 0.0005, random 0.0001); κ 0.020;
readout attention mass event / random 0.84 / 0.10 (transit_end 0.41, release 0.27). Same in P2 / pause_long / D2b.
Train log (rank 0; rows of the resumed segments included), g event / random: step 1 0.119 / 0.119 → 1 101 **0.226 / 0.136** →
2 251 0.004 / 0.003 → 3 351 0.001 / 0.000 → … → 11 201 0.003 / 0.000 (one transient back to 0.066 / 0.006 at ~7 450).
So the fix works mechanically (W_new and the slow pathway receive gradients; g left sigmoid(−2), κ and the attention
pattern change), but within ~2 k steps the model drives the candidate gate to ~0: the key-frame candidates are switched
off by the network itself; the U-Net then sees slow slots built from (almost) nothing.

## For Fable (decision needed; the run continues meanwhile)
1. Stop rule: formally triggered (clean 52.6 < 55.2 with the path on). But (a) the 55.2 threshold is L2 − 6 for the ws6 L2 2-ep
   run, while this run is ws8 (75 % of the optimizer steps in 2 epochs; the ws8 tanh-gate run, i.e. the fast path alone, scored
   55.2); against that same-protocol reference the zero-weight run is −2.6 [−7.2, +2.0] on clean and −4.8 [−9.4, +0.0] on
   pause_long; (b) "gates > 0.2" is always true under zero_weight. Stop now, or let the 7-ep run finish (≈ 4 more epochs,
   ≈ 4–5 h of 8 GPUs)?
2. The learned shutdown of the candidate gate (g → ~0 for every kind, events and random controls alike) looks like the
   network finding the slow features unhelpful at this stage — a method question (candidate-gate design, its bias / LR,
   whether the explicit / Perceiver slots should bypass g, …). No change made.

## Files
`$AUD/k11_P1/V11zw/{clean,P2,pause_long,d2b_farthest,d2b_nearest}`, `$AUD/k11_P1/gate/k11_gate_b_V11zw.{json,md}`.
