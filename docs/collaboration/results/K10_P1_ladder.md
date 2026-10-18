# K10 Phase 1 — ablation ladder L1–L4 + v10.1 E_pooled (Chain, 2 epochs, ws6 × 100): MAIN = L2 (rule b); E_pooled fails vs L2

SSH executor, 2026-10-18 09:30 UTC. All runs: Chain low-data R1, init v92c Chain Stage 0, `--stop-after-epoch 2` of the
official 7-epoch schedule, **world_size 6 × batch_size 100** (setting 1, no matched reference needed), epoch-2 EMA,
held-out Chain, seed 2, 50 inits × 10 tasks = 500 episodes per condition. Gate rows: `tools/ksp10/k10_gate_b.py run`
(`audit/k10_P1/gate/k10_gate_b_<row>.json`), table and decision: `k10_gate_b.py ladder` (`k10_ladder.json`).

## Table
| row | config | world_size | batch | clean [95 % CI] | pause_long | speed_0.5 | first sub-task | success \| first | P2 | step ratio |
|---|---|---|---|---|---|---|---|---|---|---|
| L1 | `ksp10_L1_A_abspe` (A on, absolute slots) | 6 | 100 | 34.8 [31.0, 38.6] | 35.8 | 28.4 | 85.0 | 0.40 | — | – |
| **L2** | `ksp10_L2_B_pooled` (B only) | 6 | 100 | **61.2** [57.2, 65.0] | 61.0 | 59.8 | 92.0 | 0.66 | 20.6 | – |
| L3 | `ksp10_L3_full` (A + B) | 6 | 100 | 52.0 [48.2, 55.8] | 51.8 | 53.2 | 92.0 | 0.56 | 18.0 | – |
| L4 | `ksp10_L4_full_selfenc` (+ self-encoder) | 6 | 100 | 0.6 [0.0, 1.4] | 0.6 | 0.6 | 32.0 | 0.02 | — | – |
| E_pooled | `ksp10_E_pooled` (v10.1: L2 + ego η, pooled metric) | 6 | 100 | 57.4 [53.4, 61.2] | 55.4 | 57.2 | 91.4 | 0.61 | 19.8 | – |
| ref | v9.6 smoke (ep2) | 6 | 100 | 50.0 | 52.2 | 50.4 | 91.2 | 0.55 | — | 1.05 (K9 P2e) |
| ref | BPP R1@256 ep2 | 6 | 100 | 57.6 | 46.0 | 48.2 | 92.6 | 0.62 | 17.6 | 1 |
| ref | M0_tempo ep2 | 6 | 100 | 60.0 | 58.6 | 59.4 | 91.4 | 0.66 | 18.6 | — |

Step ratio: not measured — the rule asks for an IDLE GPU with BPP R1@256 on the same card; no card was idle at any
point today (all shared or training). Pending; it is cheap once a card frees.

## Decision (`k10_ladder.json`)
`rule b, main L2, start_phase2 true, tempo_ok true — "only L2 ≥ 58.0 (61.2); A becomes an ablation"`. Phase 2 Chain
7 ep with the L2 switches started 2026-10-18 03:40 UTC on 0414 (`k10_chain`, `ksp10_chain.yaml` = L2 switches, be0fc2e).

## E_pooled (v10.1) judged against L2 (runbook Phase 1c item 4)
| criterion | E_pooled | threshold | pass |
|---|---|---|---|
| clean ≥ L2 − 2 | 57.4 | ≥ 59.2 | **no** (−3.8 vs L2; level with BPP R1@256 57.6) |
| pause_long within 3 of clean | 55.4 (−2.0) | ≥ −3 | yes |
| speed_0.5 within 3 of clean | 57.2 (−0.2) | ≥ −3 | yes |
| P2 ≥ L2's P2 − 2 | 19.8 | ≥ 18.6 | yes |
| P4 (reported, not judged) | not run (E's eval set was clean / pause / speed / P2) | — | — |
→ **fail** → L2 stays the main line everywhere (Chain main run, Combination); E goes to the real-robot line only.
η simplification (Phase 1c item 7) is adopted only if E's pause / speed drop > 3 vs its clean: they drop 2.0 / 0.2 →
the sweep is recorded, not adopted.

## Attention mass by entry type (50 clean trials, inits 0–4; ksp10 `attn_mass_mean`, ksp9 `attention_summary.sink_mass`)
| model | sink | chunk | event |
|---|---|---|---|
| BPP R1@256 ep2 | 0.39 | 0.61 | — |
| M0_tempo ep2 | 0.47 | 0.53 | — |
| **L2** | 0.78 | 0.22 | 0 |
| L3 | 0.75 | 0.12 | 0.13 |
| L4 | 0.999 | 0.001 | 0 |
Inserted-chunk mass under pause_long (gate tool): L1 0.097, L2 0.172, L3 0.130, L4 0.114, E_pooled 0.149.

## Notes
- Machines: L1–L4 trained on 0414 g0,1,3,5,6,7 (three cards shared with other users' small idle jobs, user OK); E_pooled
  on 1010 g0,1,3,4,6,7 (other users' eval jobs shared some cards at times). Evals: L1–L4 on 0414 g2 / g4; E_pooled on the
  A100 (same BPP commit, same checkpoints / data by hash and size; per-trial outcomes are not run-to-run reproducible,
  rates are).
- L1's epoch-2 state save died on the 400 GB storage budget; its `latest.ckpt` (written at the end of epoch 2) was
  evaluated — for L3 `latest.ckpt` and `epoch_0002_ema.ckpt` are identical tensor by tensor (1164 / 1164), so `latest` is
  the epoch-2 EMA.
- E_pooled was relaunched once (the first launch was stopped by its smoke, which crashed because of a concurrent
  cleanup of `$RUNS`; storage-walk fix cherry-picked to cvpr27-v10 as 6d18755).
- Running: L2b (`ksp10_L2b_bias` = L2 + bias) on 1010, its clean / P2 / P4 follow in `K10_P1b_recovery.md`.
