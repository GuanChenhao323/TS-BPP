# K9 P2a: Stage 1 Chain smoke #4 (v9.3) — gate G-a′ at step 500 FAILS, smoke stopped

SSH executor, 2026-10-16 19:17 → 19:37 UTC (12:17 → 12:37 PDT). Code `cvpr27-dev` ca28519 + 30319a2 (test fix, below).
Run `k9_s1_chain_smoke` (init v92c Chain Stage 0, ws6, real 7-epoch schedule, stop after epoch 2). Resolved config
checked before launch: `world_augment: 'off'`, `localizer_metric: task_weighted`, `localizer_phase: static_only`,
`localizer: geometric`, `distance: continuous`. Started in parallel with the P1h G-a (runbook Phase 2).

## Headline

**G-a′ = 0.689 < 0.75 (mean geo_dp_within, training batches, steps 1–500, 50 logged rows). Per runbook the smoke was
stopped at step 581 (progress 0.019).** But the log shows the deterministic world branch DID close the original gap:
**steps 1–100 give 0.838**, the same as the offline G-a (0.84). Accuracy then falls as Stage 1 trains, together with a
jump of the online "static" fraction of the query rows from 0.33 to 0.97–0.99 after ≈ step 200.

`k9_gate_b.py --ga-prime-only` output (`audit/k9_ga_prime/`):
`{"passed": false, "geo_dp_within": 0.6885, "n_rows": 50, "geo_dp_within_obj": null, "steps": 500, "threshold": 0.75}`
(geo_dp_within_obj is null: the optional object sidecar was not set in the smoke config.)

## Training log, first 581 steps (log_every 10; mean per 100 steps)

| steps | geo_dp_within | geo_overshoot | query_static_frac | k_star_mean | rho_t_mean | K / K_partner | l_diff | l_seq | l_inv | β |
|---|---|---|---|---|---|---|---|---|---|---|
| 1–100 | **0.838** | 0.122 | 0.325 | 0.315 | 0.346 | 2.50 / 2.30 | 0.979 | 9.482 | 7.942 | 0 |
| 101–200 | 0.702 | 0.271 | 0.403 | 0.264 | 0.267 | 2.20 / 2.00 | 0.469 | 1.804 | 5.837 | 0 |
| 201–300 | 0.653 | 0.163 | **0.989** | 0.439 | 0.004 | 2.00 / 2.00 | 0.201 | 1.088 | 6.736 | 0 |
| 301–400 | 0.570 | 0.155 | **0.970** | 0.450 | 0.010 | 2.00 / 2.00 | 0.101 | 0.944 | 7.156 | 0 |
| 401–500 | 0.679 | 0.283 | **0.971** | 0.637 | 0.016 | 2.00 / 2.00 | 0.079 | 0.741 | 8.567 | 0 |
| 501–581 | 0.607 | 0.348 | 0.860 | 0.556 | 0.044 | 2.00 / 2.00 | 0.069 | 0.965 | 7.605 | 0 |

First 500 steps: geo_dp_within mean 0.689, median 0.750, per-row min 0 / max 1 (each logged row is one batch); by the
batch's K: K = 2 0.703 (44 rows), K = 3 0.617 (5), K = 4 0.389 (1). Step time 0.94–1.05 s.

## Observations (for the method owners; no action taken)
* The training-time vs offline gap of P1g (0.41–0.52 vs 0.84) is gone at the start: with the Stage 0 features the
  training batches localise at 0.838. The fall afterwards coincides with Stage 1 training the world branch
  (`world_proj: trainable`, ViT unfrozen; w_diff ramp 0.1 → 1 over the first 20 %).
* From ≈ step 200 the online phase calls 97–99 % of the query rows static and ρ_t collapses to ≈ 0 — the query's
  1-chunk world change has become small relative to the prompt's σ₀ / emission scale. With `static_only`, static rows
  snap to plateau vertices, which fits the accuracy drop on rows that are actually in transit. A possible reading
  (NOT verified): the trainable world head shrinks frame-to-frame changes (l_seq falls 9.5 → 0.74 in 500 steps), or the
  prompt-side and query-side world vectors drift apart in scale. Comparing the |Δw| scale of query vs prompt rows at
  step 0 and at step ≈ 300 would separate the two; the smoke saved no checkpoint (stopped before the epoch end), so this
  needs a short re-run that saves around step 300.
* β stayed frozen at 0 (progress < 0.10), so the attention bias did not act yet.

## Test fix in this step (engineering, 30319a2)
`test_v93_world_branch_is_deterministic_in_train_mode` failed on its first server (torch) run: the ablation half
(`world_augment: on` must differ between two calls) can never pass because the test encoders are built with Identity
train / eval transforms, and the default half was vacuous for the same reason. The test now installs a random train
transform on both encoders; 111 passed, and forcing the world branch to augment makes the default assertion fail (so the
test now detects that regression). No method code changed.

## State
* g0–5 free since 19:37 UTC. The P1h G-a (v92c checkpoints, task-weighted metric) keeps running on g6 / g7; its report
  `K9_P1h_v93_localiser.md` follows when it finishes (≈ 21:00 UTC).
* BPP 2-epoch reference (ws2, g6 / g7): see the next report.
