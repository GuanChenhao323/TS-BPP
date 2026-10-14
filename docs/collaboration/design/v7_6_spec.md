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
