# K7 P1d — v7.4 diagnostics (D1–D4) + 13-run smoke matrix at 2 epochs (≈ 0.154 T)

Executor run, 2026-10-13. Code: `cvpr27-dev` @ `274a7b8` (v7.4 = `261cd6e` + `8d12f38`; afterwards only engineering /
probe-tool commits `2a23e2f`, `2c751b7`, `274a7b8`). Decision doc `design/v7_4_decision_fable.md` §3; runbook Phase 1d.

**Verdict (§3.4).**
* **PRIMARY passes for the candidate V2, on both seeds.**
  * V2: P-a′ Δ_ss(late, low-t) = **+65.7 %** (95 % CI 56.6–75.5). V2b (seed 1): **+74.7 %** (64.5–85.7).
  * The criterion needs ≥ 26 % with a lower bound ≥ 15 %. For reference, BPP@2ep gives +52.1 %.
  * |Δ(same task, other demo)| ≤ 0.12 % in every group (criterion: < 2 %).
  * True loss on late ∧ low-t = **0.834 ×** BPP@2ep (V2b: 0.825 ×), paired over the same 200 batches and noise (criterion: ≤ 1.05 ×).
  * This is the first KSP7 reader that reads the goal at least as strongly as BPP. For comparison, v7.3 gave +0.68 % and v7.3.1 +5.2 %.
* **The health block does NOT hold, so this is not a GO by the doc's definition ("PRIMARY + health").** For V2 (last decile / P-c′):
  * S_hard = 0.010 (target ≥ 0.20, essentially flat).
  * nec_acc_hard = 0.689 (target ≥ 0.7).
  * H_q = 1.97 (target ≤ 1.8; it does not drop).
  * Agentview θ scale = 0.50 (target 1 ± 0.03); wrist θ scale = 0.79.
  * Agentview static_map mean = 0.02 (target > 0.8); wrist bottom rows = 0.39 (target > 0.7).
  * P-b′ early "nearest-after" = 13 % (target > 25 %).
* **The reading appears only under the P-a′ protocol.** Under the deployment protocol (P-a: progress 1.0, scaffold null, τ terminal), V2 gives Δ_ss = **+2.0 %** and a late ∧ low-t loss of **1.10 ×** BPP@2ep. The split (§4.3) shows that **the live scaffold, not τ, carries the read**. This is the most important open issue for the 1.0 T P-a criterion of the full run.
* **Decision-table row "V2 passes":** the config would be **V2 + velocity dropout**, single seed.
  * Velocity dropout qualifies: V3 Δ = 71.4 % ≥ V2's 65.7 %, and its loss is 0.864 vs 0.834 (+3.6 %, under the 5 % limit). Caveat: V3's agentview IRLS collapsed, with θ scale constant at 0.085.
  * Gap dropout does not qualify: V4 Δ = 28.7 % < V2.
  * V2 and V2b agree on PASS, so one seed is enough.
  * V10 (+16.1 %) is not ≈ V2, so the paper keeps V2's placement.
* **Because health fails, I stop here.** The choice of the full-run config needs Fable/Opus and the user. **No method code was changed.**

## 1. Smoke runs
Common setup:
* Combination, R1 selection, real schedule, `--stop-after-epoch 2` (17 712 steps).
* `--hard-negatives $K7/hard_negatives_combination.json`; world size 1 (one A100-80GB per run, alone on the card); seed 0 unless noted.
* Volcano 0414 GPUs 0–7 ran V1–V8. Volcano 1012 GPUs 0–4 ran V9, V10, V2b, V1s1, V6s1.
* All 13 ended with status `stopped_after_epoch`.
* No non-finite values in any train log.
* Start-up checks: bank = 164 after step 1 (V9: 1 → 164); hard_used 0.67–0.69 in decile 0; bank_mb 550–630; peak 45.6–50.7 GB.

| id | variant | seed | train wall (UTC) | step time (median, last decile) | final EMA `latest.ckpt` sha256 (first 12) |
|---|---|---|---|---|---|
| V1 | S2_fresh | 0 | 16:25–20:15 | 0.741 s | `d40ac01dcc71` |
| **V2** | **S2** | 0 | 16:25–20:18 | 0.748 s | `ac662af6266e` |
| V2b | S2 | 1 | 16:25–20:19 | 0.768 s | `420054ef37ee` |
| V3 | S2_veldrop | 0 | 16:25–20:19 | 0.749 s | `e8c22449f039` |
| V4 | S2_gapdrop | 0 | 16:25–20:16 | 0.748 s | `4d654eeab3a9` |
| V5 | S1_fresh | 0 | 16:25–20:03 | 0.711 s | `e28d01162a0e` |
| V6 | S1 | 0 | 16:25–20:03 | 0.711 s | `ab3fc737e441` |
| V7 | S1_abspose (control) | 0 | 16:25–20:05 | 0.707 s | `c942ffb71b15` |
| V8 | S2 `--no-warp` | 0 | 16:25–20:18 | 0.748 s | `0e04086d8f69` |
| V9 | S2_noaux | 0 | 16:25–20:02 | 0.701 s | `25f8a825aed7` |
| V10 | S2_gapmin | 0 | 16:25–20:20 | 0.763 s | `580509435b2d` |
| V1s1 | S2_fresh | 1 | 16:41–20:34 | 0.755 s | `4f634809701f` |
| V6s1 | S1 | 1 | 16:41–20:19 | 0.718 s | `138575714674` |

Every run satisfies the step-time criterion (≤ 1.25 × BPP 0.69 s = 0.86 s). Full hashes are in `K7_P1d/<id>.json` and next to each checkpoint in `k7/p1d/ckpt_<id>.sha256`.

## 2. Read-outs at the 2-epoch checkpoint (all 200 batches, 20 000 samples, the same batches and fixed noise as BPP@2ep)

### 2.1 Probe conditions
* **P-a′:** `pa --progress 0.154` (τ pinned to the training schedule), plus `--live-scaffold` for S2-class runs.
* **P-a:** deployment protocol (progress 1.0, scaffold null, terminal τ).
* **Δ_ss:** relative loss increase when the prompt is swapped for a same-scene / other-goal one, in the late ∧ low-t cell (n = 2390). The 95 % CI is a bootstrap over batches.
* **Loss / BPP:** true loss on late ∧ low-t divided by `pa_bppref.npz` (BPP@2ep), paired by batch. The method is `p1c/d3.py` (late = phase ≥ 0.4, low-t = t < 10).

### 2.2 Results

| id | P-a′ Δ_ss late∧low-t (CI) | max \|Δ_st\| over groups | P-a Δ_ss (CI) | loss/BPP late∧low P-a′ (CI) | loss/BPP late∧low P-a | P-b′ early nearest-after | PRIMARY |
|---|---|---|---|---|---|---|---|
| V1 S2_fresh | +1.7 % (1.2, 2.2) | 0.03 % | +0.0 % | 0.855 (0.838–0.872) | 0.894 | 19.8 % | fail |
| **V2 S2** | **+65.7 % (56.6, 75.5)** | 0.08 % | +2.0 % (1.5, 2.5) | **0.834** (0.815–0.852) | 1.102 | 13.1 % | **PASS** |
| **V2b S2 s1** | **+74.7 % (64.5, 85.7)** | 0.12 % | +2.0 % (1.5, 2.5) | 0.825 (0.805–0.844) | 1.145 | 8.1 % | **PASS** |
| V3 S2_veldrop | +71.4 % (62.1, 81.6) | 0.18 % | +1.9 % (1.4, 2.4) | 0.864 (0.847–0.880) | 1.198 | 21.6 % | PASS |
| V4 S2_gapdrop | +28.7 % (24.6, 33.2) | 0.26 % | +2.3 % (1.8, 3.0) | 0.841 (0.823–0.860) | 0.931 | 22.0 % | PASS (barely) |
| V5 S1_fresh | −0.0 % | 0.02 % | +0.0 % | 0.854 (0.838–0.869) | 0.854 | 12.2 % | fail |
| V6 S1 | +9.2 % (7.5, 11.2) | 0.18 % | +9.2 % (7.5, 11.2) | 0.891 (0.876–0.906) | 0.891 | 11.1 % | fail |
| V7 S1_abspose (control) | +0.0 % | 0.03 % | +0.0 % | 1.044 (1.034–1.055) | 1.044 | 12.0 % | fail |
| V8 S2 no-warp | +78.6 % (68.5, 89.6) | 0.15 % | +2.4 % (1.9, 3.0) | 0.818 (0.797–0.837) | 1.146 | 22.8 % | PASS |
| V9 S2_noaux | +67.9 % (59.1, 77.3) | 0.09 % | +2.7 % (2.2, 3.2) | 0.917 (0.900–0.934) | 1.228 | 10.0 % | PASS |
| V10 S2_gapmin | +16.1 % (13.2, 19.0) | 0.10 % | +13.4 % (11.1, 15.9) | 0.856 (0.838–0.873) | 0.882 | 8.0 % | fail |
| V1s1 S2_fresh s1 | +1.8 % (1.2, 2.5) | 0.03 % | +0.1 % | 0.867 (0.851–0.883) | 0.920 | 36.3 % | fail |
| V6s1 S1 s1 | +8.7 % (7.0, 10.4) | 0.15 % | +8.7 % (7.1, 10.5) | 0.890 (0.873–0.905) | 0.890 | 11.7 % | fail |

* For S1-class runs P-a′ equals P-a, because S1 has no scaffold and the τ pin has no effect at this progress.
* Every run's all-sample loss is 0.90–0.96 × BPP@2ep under P-a′, except V7 at 1.07 ×.

### 2.3 Health (last decile of the train log unless noted; full per-decile tables in `K7_P1d/<id>.json`)
| id | S_hard (d0 → d9) | nec_acc_hard d9 | rank_phase_corr_p d9 | H_q d9 | agree d9 | kept/n | hard_used d0 | θ scale av / wrist (P-c′) | static_map av mean / wrist bottom-2 (P-c′) | P-b′ early argmin = DONE |
|---|---|---|---|---|---|---|---|---|---|---|
| target | ≥ 0.20, rising | ≥ 0.7 | > 0.5 | 0.3–1.8 | | | ≈ 0.7 | 1 ± 0.03 | > 0.8 / > 0.7 | |
| V1 | 0.000 → 0.001 | 0.61 | 0.984 | 2.02 | 0.40 | 1.00 | 0.67 | 0.22 / 0.61 | 0.021 / 0.124 | 6.8 % |
| **V2** | 0.007 → 0.010 | 0.689 | 0.986 | 1.97 | 0.40 | 1.00 | 0.67 | 0.50 / 0.79 | 0.021 / 0.393 | 3.6 % |
| V2b | → 0.013 | 0.699 | 0.987 | 2.05 | | 1.00 | 0.69 | 0.73 / 0.72 | 0.039 / 0.416 | 9.4 % |
| V3 | → 0.012 | 0.692 | 0.986 | 1.97 | | 1.00 | 0.67 | **0.085 (constant)** / 0.74 | 0.020 / 0.353 | 7.9 % |
| V4 | → 0.016 | 0.667 | 0.985 | 1.97 | | 1.00 | 0.67 | 0.93 / 0.68 | 0.084 / 0.158 | 16.4 % |
| V5 | → −0.000 | 0.495 | 0.991 | 2.00 | | 1.00 | 0.67 | — | — | 16.5 % |
| V6 | 0.005 → 0.103 | 0.600 | 0.990 | 1.98 | 0.51 | 1.00 | 0.67 | — | — | 15.3 % |
| V7 | → 0.000 | 0.487 | 0.989 | 1.99 | | 1.00 | 0.67 | — | — | 18.1 % |
| V8 | → 0.016 | 0.690 | 0.987 | 1.96 | | 1.00 | 0.67 | **0.086 (constant)** / 0.70 | 0.020 / 0.254 | 17.7 % |
| V9 | (CF off) | — | 0.988 | 2.02 | 0.37 | 1.00 | 0 (CF off) | **0.955 / 0.81** | **0.774** / 0.455 | 16.1 % |
| V10 | → 0.162 | 0.672 | 0.987 | 1.95 | | 1.00 | 0.67 | 0.65 / 0.63 | 0.133 / 0.326 | 27.2 % |
| V1s1 | → 0.000 | 0.556 | 0.978 | 2.00 | | 1.00 | 0.68 | 0.21 / 0.68 | 0.020 / 0.244 | 3.1 % |
| V6s1 | → 0.128 | 0.698 | 0.991 | 2.01 | | 1.00 | 0.68 | — | — | 12.7 % |

Notes:
* λ = 0, and kept/n = 1.00 in every run. At 0.154 T the key price has not started on this schedule (β_cf ramps from decile 6 and reaches 0.046 at the stop; τ = 0.88; composer_τ = 0.91). The key-selection criteria therefore cannot be judged yet.
* "argmax DONE before the last chunk" (posterior) is not output by the probe tool. The column shows P-b′'s early argmin = DONE instead.
* **Agentview static_map collapses after ≈ 0.3 of the 2 epochs in every run with the auxiliary losses on.**
  * V2 log: 0.83 / 0.78 in deciles 0–1, then 0.13 at decile 2 and 0.06 at decile 3. This is long before β_cf > 0 (decile 6).
  * V9 (CF + necessity + adaptive off) keeps 0.78 to the end, with agentview θ = 0.955.
  * Wrist bottom rows decline in all runs: 0.68 → 0.39 in V2, 0.67 → 0.46 in V9.
  * V3 and V8 end with a constant agentview θ (p05 = p95 = 0.085), i.e. a degenerate IRLS fit on that camera.
* Logged `S_hard`/`swap_ratio` (≈ 0.01) disagrees with the probe in the opposite direction from P1c: the probe shows a large Δ while the log is flat. The logged statistic averages over all phases and t, not the late ∧ low-t cell, and its absolute size is not comparable to Δ_ss.

## 3. What the matrix says about the hypotheses (facts only)
* **H-B (BPP reads the goal from proprio; we lacked that channel): supported.**
  * Removing the proprio gap from S2 (V1 / V1s1) gives +1.7 / +1.8 %; adding it (V2 / V2b) gives +66 / +75 %.
  * On S1 the gap gives +9 % (V6 / V6s1) versus 0 % without it (V5).
  * BPP-style absolute pose tokens on our S1 reader (V7) give 0 %, and V7 is the only run with loss > BPP (1.04 ×).
* **H-A (stale CF bank):**
  * The fresh-swap-only variants (V1, V5) do not read the goal.
  * D4 (below) also found no bank-staleness inflation.
* **H-C:**
  * Turning off time-warp (V8, +78.6 %) does not hurt reading.
  * Turning off the auxiliary losses (V9, +67.9 %) reads about as well as V2 and is the only run with a healthy agentview IRLS / static_map. However, its late ∧ low-t loss is 0.917 × vs V2's 0.834 ×.
* **Gap placement:**
  * The minimal placement (V10, entries 2 + 4) reads much less under P-a′ (+16 %), but is the only S2 variant that keeps most of it under the deployment protocol (P-a +13.4 %).
  * Gap dropout (V4) halves Δ.

## 4. Diagnostics D1–D4 (run on A100 earlier today, before the smokes finished)

### 4.1 D1 P-e (BPP; late ∧ low-t; vs a same-scene / other-goal prompt; `pe_R1final.json`, `pe_BPP2ep.json`)
| condition | BPP R1 final | share of full | BPP@2ep | share of full |
|---|---|---|---|---|
| full swap | +1265 % | 100 % | +52.1 % | 100 % |
| swap only proprio | +667 % | 53 % | +19.8 % | 38 % |
| swap only images | +74 % | 6 % | +2.7 % | 5 % |
| swap only actions | +82 % | 6 % | +8.5 % | 16 % |
| keep only proprio (others swapped) | +349 % | retains 72 % | +14.6 % | retains 72 % |
| keep only images | +999 % | retains 21 % | +43.2 % | retains 17 % |
| keep only actions | +906 % | retains 28 % | — | — |
| current-pose shuffle (batch) | +698 % | | +19.1 % | |

Every prediction of the decision doc for H-B holds:
* keep-only-proprio retains ≥ 50 %;
* swap-only-proprio ≥ 20 % (BPP@2ep: 38 % of full);
* keep-only-images retains < 20 % at 2 epochs (21 % at R1 final);
* the pose shuffle effect is ≥ 20 %.

The mixed prompts align lengths by resampling chunk indices uniformly; this is a deviation, see §6.

### 4.2 D2 P-a′ on the P1c checkpoints (late ∧ low-t, same scene / other goal)
| ckpt | P-a (P1c) | P-a′ (CI) | same task / other demo |
|---|---|---|---|
| v7.3 S2 | 0.68 % | 6.73 % (5.56–8.06) | −0.05 % |
| v7.3 S1 | 0.03 % | 0.05 % | |
| v7.3.1 S2 re-smoke | 5.18 % | 5.15 % | |

S1 stays < 10 %, so window-bias eval sharpening was not the reason S1 did not read.

### 4.3 P-a′ vs P-a split on V2 (added, diagnostic only; `paTau_V2.json`, `paScaf_V2.json`)
| protocol | Δ_ss late∧low-t (CI) |
|---|---|
| P-a (progress 1.0, scaffold null) | +2.0 % (1.5, 2.5) |
| training τ only (`--progress 0.154`) | +2.7 % (2.1, 3.3); same task other demo −0.02 % |
| live scaffold only (`--live-scaffold`) | **+65.4 % (56.5, 75.2)**; same task other demo −0.01 % |
| both (P-a′) | +65.7 % (56.6, 75.5) |

The live scaffold alone reproduces the whole P-a′ effect; the training τ alone adds almost nothing. At deployment (scaffold null) the model does not use the prompt goal through the composer/window path at this checkpoint.

### 4.4 D3 (CPU; P1c npz; mean true loss on late ∧ low-t vs BPP@2ep, paired bootstrap)
* v7.3 S2 = **1.008 ×** (0.992–1.023). This is ≤ 1.05, which confirms the velocity shortcut: it fits without the goal.
* v7.3 S1 = 1.25 × (1.23–1.27).
* `K7_P1d/d3_cell_losses.json`.

### 4.5 D4 (bank vs fresh compile; P1c S2 ckpt resumed 300 steps; `d4_S2v73.json`)
* 60 measurements: swap_ratio with the bank entry = **−0.03 %**, with a fresh compile of the same task = **+0.34 %**.
* Median bank-entry age is 45 steps; the correlation of (bank − fresh) with age is −0.03.
* **This is the opposite of the expected "bank ≫ fresh".** A stale bank did not inflate the training-time metric at this point.
* Caveats: the resume had no EMA and the prompt warp was off.

### 4.6 v7.3.1 re-smoke P-c′ (`pc_v731_S2.json`): not fixed
* Agentview θ scale = **0.816**, wrist = **0.459** (expected 1 ± 0.02).
* static_map: agentview mean = **0.076**, wrist bottom rows = **0.011** (expected > 0.8 / > 0.7).
* The v7.4 static-from-prompt change keeps the agentview map high only when the auxiliary losses are off (V9).

## 5. GPU hours
* Smokes: 13 runs × 3.6–3.9 h ≈ **48 GPU-h** (A100-80GB, Volcano).
* Read-out probes: ≈ 0.75–1.0 h per run, ≈ **17 GPU-h**, including the unexplained re-run of the five 1012 queues (§7).
* P-a split: 0.5 GPU-h.
* D1–D4 (A100, earlier executor session): ≈ 3 GPU-h.

## 6. Deviations
* World size 1 for all smokes (one run per card). The schedule is relative, so 2 epochs = 17 712 steps.
* D4: no EMA during the 300-step resume; prompt warp off.
* P-e mixed prompts: proprio, images and actions come from prompts of different lengths and are aligned by uniform resampling of chunk indices.
* P-c′ is S2-only (V5, V6, V7, V6s1 have no IRLS reader). For S1, P-a′ = P-a.
* "Posterior argmax DONE before the last chunk" is not measured; P-b′ early argmin = DONE is shown instead.

## 7. Open issues
1. **Health block fails for every PRIMARY-passing variant.**
   * S_hard ≈ 0.01; nec_acc_hard ≈ 0.69; H_q ≈ 2.0.
   * Agentview IRLS / static_map collapse with the auxiliary losses on; it starts at ≈ 0.3 of the run, well before CF ramps.
   * This is a method-level decision (Fable/Opus + user): run V2 (+ veldrop) as is, or revise first.
2. **The goal read lives in the live scaffold.**
   * V2 under the deployment protocol: Δ +2.0 %, loss 1.10 × BPP.
   * The full-run GO criterion asks for P-a at 1.0 T (scaffold null, τ = 0.25) ≥ 0.5 × BPP R1 final. As things stand, that read is not there at 0.154 T.
   * V10 is the exception (P-a +13.4 %).
3. **The five probe queues on Volcano 1012 were re-launched at 21:17 UTC by someone else.**
   * The first-pass logs were overwritten; 0414 was not touched. The source is unknown: the container did not restart, and nothing in the executor's commands did it.
   * The probes are deterministic (seed 0, fixed batches and noise), so the reported numbers are the second pass.
4. Chain data transfer is still running (18/21 pack jobs done). After it lands, `fix_mtimes.py $CHAIN_SIDE` and a sha256 check are still due.

## 8. Reproduce
```
# on Volcano (NAS): per-run read-out queue, then the summary
k7/p1d_probe_launch.sh 0414|1012            # starts k7/p1d_probeq.sh GPU ID RUN S1|S2 per run
$PY k7/p1d_summary.py k7/p1d/summary         # = K7_P1d/p1d_summary.py
```
The probes are `tools/ksp7/checks/k7_probes.py` at `274a7b8`, with these subcommands and flags:
* `pa --kind ksp7 --clip k7/p1b/clip_neighbours.json [--progress 0.154 [--live-scaffold]]`
* `pb --mix-true --progress 0.154`
* `pc`

The per-run JSON (probes + per-decile train log) is in `K7_P1d/<id>.json`, the table in `K7_P1d/all.json`, and the D1–D4 inputs in `K7_P1d/diag/`.
