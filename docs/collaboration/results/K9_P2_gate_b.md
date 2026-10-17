# K9 P2: Stage 1 Chain 2-epoch smoke (v9.4, online) → gate G-b — FAILS

SSH executor, 2026-10-16/17 (UTC). Run `k9_s1_chain_smoke`: code e6dce85 (v9.4 §15.13: frozen world-ViT copy, fixed
projection, event losses train only the HSMM, L_diff detached from the HSMM), init v92c Chain Stage 0, ws6 on 0414
g0–5, real 7-epoch schedule stopped after epoch 2 (20:47 → 23:17 UTC, step 8 701, progress 0.285). Resolved config
checked: `world_vit: frozen_copy`, `world_proj: fixed`, `world_augment: 'off'`, `localizer: geometric`,
`localizer_metric: task_weighted`, `localizer_phase: static_only`, `extractor: plateau`, `distance: continuous`
(`patch_space` absent = `full`, as the runbook says for this run). Warm start: `world_vit_source` = v92c content ViT
copied at load, `world_vit_hash 42a9f5aa…`, no missing / unexpected keys.

## Headline

**G-b fails: clean success 12.0 % vs BPP@2ep 66.0 % (needs ≥ 64.0); attention mass on inserted chunks 0.216 (< 0.10);
step-time ratio 1.35 (≤ 1.25). β = 2.80 (> 0.1) and overshoot 0.147 (< 0.20) pass. Per runbook: STOP, no tuning.**

The training log points at a second instance of the degenerate optimum of §15.13: **with the world features frozen,
the HSMM's own parameters drift toward "everything static"** during Stage 1 — σ_s 1.10 → 7.09, σ_c 4.7 → 17.6,
p_tp 0.31 → 0.74, mean plateau posterior 0.54 → 0.88, query static fraction 0.39 → 0.92, ρ_t 0.34 → 0.05 — while β
grows to 2.8. G-a on the smoke checkpoint confirms the extractor degraded (edge recall 0.93 → 0.672, speed Jaccard
0.686 < 0.8, localisation 0.877 → 0.752). The policy is already worse on the FIRST subtask (stage 1 reached 66 % vs
BPP 95 %). Whether the bias is the cause of the success drop is not verified (see "Suggested diagnostic").

## G-b (`k9_gate_b.py`, `audit/k9_gb/`)

| metric | value | threshold | pass |
|---|---|---|---|
| clean success, held-out Chain (500 episodes, `--seed 2 --n-inits 50`) | **12.0 %** [9.4, 14.6] | ≥ BPP@2ep − 2 = 64.0 % | **no** |
| BPP@2ep clean (reference, `k9_bpp2ep_chain`) | 66.0 % [62.2, 69.6] | | |
| β (end of epoch 2) | 2.80 | > 0.1 | yes |
| attention mass on inserted chunks (pause_long, `--log-attention`) | **0.216** | < 0.10 | **no** |
| overshoot (G-a on the smoke ckpt, continuous dp, held-out) | 0.147 | < 0.20 | yes |
| step-time ratio (script: median TRAINING step_seconds / BPP ref run) | **1.35** | ≤ 1.25 | **no** (see note) |

pause_long success: 15.0 % [12.0, 18.0] (BPP pause_long not run).

Note on the step-time check: the runbook gates the INFERENCE step time (≤ 1.25×) and reports the training step time
only; `k9_gate_b.py` computes the TRAINING ratio, against the BPP 2-epoch reference that ran on 2 GPUs (g6 / g7, shared
with G-a for part of the time). Against the 6-GPU Chain BPP R1@256 baseline the training ratio is 0.913 / 0.636 ≈ 1.44.
No inference step time was measured.

## Where the policy fails (trial traces)

| | stage 1 reached | final p_t (mean) | episodes with p_t < 1 at the end | rows called static |
|---|---|---|---|---|
| BPP@2ep clean | **95 %** | — | — | — |
| v9 smoke clean | **66 %** | 0.82 | 43 % | 79 % |
| v9 smoke pause_long | 68 % | 0.98 | 43 % | 74 % |

Per task (clean, success): BPP / v9 — 0.82 / 0.08, 0.60 / 0.26, 0.16 / 0.02, 0.52 / 0.02, 0.80 / 0.02, 0.72 / 0.14,
0.70 / 0.16, 0.70 / 0.00, 0.58 / 0.08, 1.00 / 0.42 (`turn_on_the_stove…`). Every task drops.

## Training log (mean per decile, 871 logged rows)

| decile | steps | progress | l_diff | l_seq | l_static | l_inv | K | β | geo_dp_within | geo_overshoot | query_static_frac | k*_mean | ρ_t_mean | step_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1-871 | 0.029 | 0.227 | 6.833 | 0.310 | 8.617 | 2.44 | 0.000 | 0.820 | 0.086 | 0.386 | 0.308 | 0.335 | 0.933 |
| 2 | 881-1741 | 0.057 | 0.053 | 4.981 | 0.184 | 8.103 | 2.44 | 0.000 | 0.853 | 0.044 | 0.441 | 0.293 | 0.305 | 0.916 |
| 3 | 1751-2611 | 0.086 | 0.039 | 3.621 | 0.203 | 8.184 | 2.46 | 0.000 | 0.791 | 0.115 | 0.517 | 0.334 | 0.267 | 0.915 |
| 4 | 2621-3481 | 0.114 | 0.032 | 2.489 | 0.324 | 7.680 | 2.40 | 0.046 | 0.781 | 0.131 | 0.571 | 0.363 | 0.241 | 0.917 |
| 5 | 3491-4351 | 0.143 | 0.029 | 2.462 | 0.288 | 7.472 | 2.31 | 0.259 | 0.804 | 0.111 | 0.624 | 0.338 | 0.213 | 0.910 |
| 6 | 4361-5221 | 0.171 | 0.026 | 2.398 | 0.208 | 7.994 | 2.36 | 0.634 | 0.733 | 0.137 | 0.578 | 0.361 | 0.240 | 1.135 |
| 7 | 5231-6091 | 0.200 | 0.025 | 2.268 | 0.028 | 7.187 | 2.26 | 1.093 | 0.769 | 0.159 | 0.702 | 0.393 | 0.175 | 0.912 |
| 8 | 6101-6961 | 0.228 | 0.024 | 2.236 | 0.011 | 6.407 | 2.18 | 1.565 | 0.704 | 0.209 | 0.798 | 0.458 | 0.120 | 0.917 |
| 9 | 6971-7831 | 0.257 | 0.024 | 2.331 | 0.013 | 6.600 | 2.21 | 2.153 | 0.698 | 0.210 | 0.798 | 0.486 | 0.109 | 0.904 |
| 10 | 7841-8701 | 0.285 | 0.023 | 2.277 | 0.011 | 6.095 | 2.07 | 2.642 | 0.718 | 0.213 | 0.921 | 0.505 | 0.046 | 0.894 |

l_loc = 0 throughout (geometric localiser, as required). K_partner 2.41 → 2.10, n_pause_plateaus 0.02–0.13.
G-a′ (steps 1–500): 0.840, passed (this run: per-100-step means 0.74–0.90 over steps 1–700, no trend). The drift is slow: it shows after
≈ 2 000 steps, beyond the G-a′ window.

HSMM parameters (decile means): σ_s 1.10, 1.28, 1.65, 2.11, 2.67, 3.31, 4.05, 4.92, 5.88, **7.09**; σ_c 4.69 → 17.60;
p_pt 0.21 → 0.37 → 0.30; p_tp 0.31 → **0.74**; qP_mean 0.54 → 0.88; σ₀ 0.027–0.042 (prompt-side, unchanged).
In Stage 0 (3 000 steps, Stage 0 LR) σ_s moved only 1.00 → 1.08 (K9_P1d addendum); here the full Stage 1 LR and
8 700 steps let it run.

## G-a on the smoke checkpoint (`epoch_0002_ema.ckpt`, `audit/k9_gb_ga/`)

| | Stage 0 v92c (P1h) | smoke epoch 2 |
|---|---|---|
| train K median | 2 | 2 (hist {2: 1150, 3: 399, 4: 6}) |
| edge recall (train) | 0.936 | **0.672** |
| Jaccard pause / speed (train) | 0.918 / 0.890 | 0.886 / **0.686** |
| frac(\|p* − p_obj\| ≤ 0.25), online (train) | 0.877 | **0.752** |

## Suggested diagnostic (needs a decision; not run)
Re-evaluate the same checkpoint with the bias off (β = 0 at eval) and / or with the Stage 0 HSMM parameters swapped in
(the world branch is unchanged, so only σ_s, σ_c, the switch logits and the emission MLP differ). If success returns
towards BPP, the drifted segmentation through a large β is the cause; if not, the content branch trained with the bias
is. Neither changes training; both need a small eval-time switch.

## Deviations / notes
* BPP@2ep reference ran on 2 GPUs (g6 / g7): global batch 1/3, 3× steps per epoch; shared g6 / g7 with G-a for part
  of the run (its step times are not comparable).
* The smoke ran the online world branch (`patch_space: full`, pre-cache); the cache / proj line (Phase 2b) is separate:
  Stage 0 proj Combination complete, Chain and both G-a running (K9_P1i).
* Engineering fixes of this phase: 2850475 + e6c7c38 (step-time profiler registered an alias parameter → EMA
  misalignment in the first cached Stage 0 runs; handle now removed at run end; policy-level regression test).
