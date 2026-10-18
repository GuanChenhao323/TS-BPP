# KSP v7.6 — spec delta over v7.5 = C0 (Opus implementation of `v7_6_decision_fable.md`, 2026-10-14)

Why (Phase 1e, `results/K7_P1e_v75_matrix.md`): C0-full 68.6 % vs BPP R1 64.2 % (paired +4.4 pt, CI −0.6..+9.4, one seed);
goal read solved through the deployable path (prior = posterior window, no leak); NOT solved: the relational geometry
(agentview correspondence collapses to constant logits in some seeds and in C0-full — the visual gap gets no useful
gradient once γ carries the goal), key compression (kept/n = 1.00: a fixed price on log α moves ≈ lr per step and starts
too late), localisation (H_q back to 2.2 after 0.4T: a diffuse window costs nothing).

1. **Association equivariance L_eq** (`eq_enable`, stage 2, true prompt only, training): per camera one random similarity
   T (±15°, scale 0.85–1.15, translation ±0.15); the n post frames and their warped copies are encoded with the
   deterministic transform; L_corr = CE of P^{k→c} to the bilinear target T(x_b) (valid cells), L_fit = |θ̂ − θ_T|₁ from
   `relational_maps` (r_att off), fine-level L_corr on the wrist. Weights 0.1 / 0.1 / 0.05 (`eq_weight_*`).
2. **Budgeted keys**: loss λ_d (ρ̂ − ρ*(pc)), ρ̂ = Σπ/n, ρ*(pc) 1.0 → `keep_budget` (0.4) over pc ∈ `budget_ramp` (0.2–0.5)
   after the unlock; dual ascent λ_d ← clip(λ_d + η(EMA_100 ρ̂ − ρ*), 0, 0.1), η = 1e-3 (buffers `budget_lambda`,
   `budget_rho_ema`). `keep_budget=None` restores the v7.5 fixed price λ* (ablation B24).
3. **H′ adopted** (`goal_unbiased=True`): the goal (DONE / last-key) group is always in view; the window gates the
   intermediate keys. B23 (goal only, window off) is mandatory on Chain.
4. **Arm hard window** (`hard_window`): straight-through Gumbel key k ~ q, window 0.6 / 0.2 / 0.2 on k, k ± 1.
Variants: `S2` / `S1` = v7.6; `S2_v75` = C0 exactly; `E_geo` (C0 + H′ + L_eq); `E_geo_noH` (C0 + L_eq); `E_comp_A`
(v7.6 with the smoke schedule: unlock floor 0.05, budget ramp pc 0.1–0.3; run to 6 epochs ws6); `E_comp_B` (+ hard
window); `S2_budget03/05`; `B24_fixed_price`. Assumption to check once: the ViT eval transform does not crop (otherwise
the warp target needs the crop map) — L_fit on held-out transforms < 0.05 confirms it.

## Round 3 deltas (`v7_6_decision_fable.md` §7; single seed)
5. **Key-pose noise** (`gap_noise_p`, default 0 = arm; `E_geo_noise`/`S2_noise` use 0.5): per prompt, frame offset
   N(0, 2 cm)/N(0, 3°) about the key centroid + per-key jitter N(0, 1 cm) on the γ key poses; one draw per step shared by
   the t and t−1 gaps and the swap read; training only. Purpose: proprio gap = coarse pointer, visual gap = residual
   (recovery, UMI registration).
6. **Budget optimiser**: η 1e-2, λ_max 10 (0.1 saturated before log α could move); `budget_lambda` logged. Fallback
   `budget_mode='topk'` + encoder `gate_topk` (straight-through top-⌈ρ* n⌉; eval keeps ⌈`gate_topk_rho` n⌉) = `E_comp_A_topk`.
7. **L_eq every 2nd step** (`eq_every=2`, odd steps; CF swap on even steps).
8. **Hard window = the re-localisation candidate** (gate G-hw), fallback entropy price `q_entropy_beta` (`E_comp_ent`).
9. Logs: `kept_event_recall` / `kept_event_share` (gripper-event chunks among kept keys), `log_scale_*`, `proj_c_norm_*`.
   Eval: `paired_comparison` adds `per_task`, `tasks_improved`, `tasks_worse`.

## v7.7 compression (Fable round 4, `v7_6_decision_fable.md` §8) — replaces the budget of items 2 and 6
Why: G-b (`results/K7_P1f_Gb.md`): the gates ran to log α ≈ +11 before the budget (the hard-concrete noise is pure cost
to L_diff), the dual wound up, the scorer head moved every gate together (global DOF) to −12.5 (kept 1/n) and nothing
could reopen them; and on Combination the query's action loss is indifferent to intermediate keys (no "which" signal).
10. **Gate** (`gate_mode='softtopk'`, default): log α = 6·tanh((ŝ − mean ŝ)/6); per prompt τ_p (bisection, detached)
    with Σ expected_l0(log α − τ_p) = ρ*(pc)·n; z, π, keep from log α − τ_p; keep = top-⌈ρ* n⌉ always (training soft
    phase: stochastic hard-concrete z; hard phase: straight-through; eval: ρ = `gate_topk_rho` = `keep_budget`).
    Before the unlock (ρ* = 1) every chunk is kept with z = 1 (no gate noise). No dual, no price
    (`budget_mode='softtopk'`; 'dual' = ablation B25, fixed price = B24).
11. **"Which" signal: prompt self-reconstruction L_rec** (`rec_enable`, `rec_weight=0.5`): `first_hit_weights(z)` give
    each chunk's next kept key (leftover → last chunk) and previous kept key (leftover → zero gap); 23-d input = the two
    soft gaps (11-d each, as γ) + gripper width; `KeyReconstructor` MLP(23→256→256→200) regenerates the chunk's
    normalised actions; feasibility-masked if the prompt carries `action_feasible`. Gradient into z (ranking) and the
    MLP. Logs `l_rec`, `l_rec_all` (z = 1), `rec_fidelity`. (The MLP also trains before the unlock, with z = 1.)
12. **Config versioning**: new runs write `cfg_version='v7.7'`; runs without it are rebuilt with the pre-v7.7 gate
    (`LEGACY_PRE_V77`: gate_mode 'hc', no reconstructor; policy budget_mode 'dual', rec_weight 0). v7.5 (C0) checkpoints
    still need the v7.5 encoder defaults: probes `--legacy-v75`, evals from checkout `0e9a10f`.
Variants: `S2_nc` (v7.6 without budget, the SOTA line), `S2_nc_noise`, `E_comp_C` (v7.7, smoke schedule), `E_comp_C_hw`,
`E_comp_C_ent`, `B25_dual_budget`, `B26_rec_off`; `S2`/`S1`/`S2_noise`/`S2_hw`/`S2_budget03/05` are now v7.7.
Probes: `k7_probes.py pdrop` (T1 per-key / event / non-event drop + goal-only; with `--clip` the goal-read share, T2),
`k7_probes.py survivor` (T4), `rec_oracle.py` (T5, CPU).

## Round 5 (`v7_6_decision_fable.md` §9, after T1/T2/T4)
T1: single intermediate key ≈ 0, all intermediate keys +33 %, non-events > events; T2: goal-only keeps ≈ 68 % of the
goal read; T4: E_comp_A's survivor = tie-break. Reading: keys are individually substitutable but jointly used (waypoint
regime); v7.7 unchanged (L_rec + L_diff rank through the bounded gates). Event recall is no longer a gate.
13. Logs: `l_rec_kept` (deterministic kept set), `rec_fidelity` = l_rec_kept / l_rec_all, `l_rec_random` / `rec_vs_random`
    (equal-count random subsets, 5 draws), `kept_bend_recall` (`prompt_plan.bend_mask`: direction change > 30° or
    speed < 0.1 × median).
14. Probes: `pmatch` (T7: two checkpoints, same batches/noise, per-checkpoint `--test/--ref-legacy-v75`), `psubset` (T6:
    fixed equal-count subsets incl. greedy action-loss and L_rec-greedy); `rec_oracle.py` greedy key set + `greedy_sets`.
15. G-b′ revised (runbook Phase 1g): kept/n, matched action loss, Δ_ss, `rec_fidelity` ≤ 1.3 and `rec_vs_random` ≤ 0.8;
    event/bend recall reported. Variant `E_comp_C_rec02` (rec_weight 0.2) if the matched loss misses with (4) holding.

## Round 7 (`v7_6_decision_fable.md` §11, method review)
16. **M1** encoder `eval_window` ('prior' in v7.7, 'filter' for pre-v7.7 runs via LEGACY_PRE_V77): the prior window is
    memoryless (the stage is observable from the current frames on LIBERO-Gen; a monotone filter can block recovery).
    `eval_run.py --window-source`, `--ksp7-legacy-v75` (libero_rollout.load_policy fills the post-v7.5 budget buffers).
17. **M2** `beta_cf = 0`, `cf_every = 8` (v7.7 defaults; legacy runs keep 0.2 / 2): the hinge had no gradient.
18. **M3/M4** claims: proprio gap = the LIBERO gain; relational path = object-anchored residual, evidenced on P2/P3/UMI;
    compression = goal-(1) thesis row; SOTA row = better of S2_nc / v7.7 within 1 pt.
