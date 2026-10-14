# v7.6 decision — Phase 1e read (C0-full 68.6 %), critique of G1–G4, and the next 24 h (Fable, 2026-10-14)

Inputs: `results/K7_P1e_v75_matrix.md` @ 0e9a10f, `K7_P1e/{C0,C0s1,Cnec,Cveldrop,CH,Cvel}.json` (per-decile `conf`,
`static_*`, 7×7 maps), `K7_P1e/C0full_log.json`, `C0full_ep{4,6,8,13}.json`, eval JSONs; code @ df38918.
Rule: deepen, never fall back.

## 0. Verdict in seven lines
1. **Reading is solved and deployable**: C0/C0s1 +76/+78 % at 2 epochs with the prior window equal to the posterior and
   leak ≤ 0.6 %; C0-full +714 % with the prior window at 1.0T = 0.56 × BPP R1 final. The proprioceptive gap did it.
2. **C0-full 68.6 % vs 64.2 % (+4.4, CI −0.6..+9.4) is a real but single-seed, goal-read result.** Nothing in it comes
   from key selection (kept/n = 1.00), localisation (H_q 2.2, P-b′ 15 %) or the relational visual gap (agentview conf
   0.02 from 0.1T, wrist conf 0.06). G4 is right; the honest claim is in §4.
3. **G1's end state is right, its mechanism is not.** Weight decay is 1e-6 at lr 3e-4: 3·10⁻¹⁰ per step, 6·10⁻⁶ over the
   run — it cannot drive W → 0. The gradient did: once γ carries the goal, the visual gap features are noise to every
   objective that touches them (L_diff through the gap tokens, flat start / KL / mono through g̃ → H → gmap), and the
   cheapest way to remove noise is to make them constant. The static-map tie signature in C0-full (cell 0 = 1.00, all
   others 0.00: argmax ties → identical logits for every cell) says the agentview correlation is literally constant. Whether
   the pathway is proj_c's weights or `log_scale` → 0 in bf16 is a one-minute checkpoint dump (§2.1) and does not change
   the fix. It is a race, hence seed-dependent: if the relational path becomes useful before it is silenced (C0s1 conf
   0.34, C-vel 0.32) it is defended; otherwise not. Bias-free projections or excluding them from decay fix nothing;
   frozen CLIP features would cap the association (wrist conf 0.17–0.24 even when healthy) and are not the method.
   **Fix = a label-free association objective that does not depend on L_diff: equivariance under known image
   similarity transforms (§2.1)** — it also trains the wrist association (the bottom-centre static target failed in
   every healthy run) and pins the temperature. Cycle-consistency alone has the positional-identity solution and is
   not enough.
4. **G2: the price is not too small in loss units; it is too slow in Adam units, and it starts too late.** λΣπ ≈ 3e-3
   is 14 % of L_diff, but what moves log α is sign-consistency: ∂π/∂log α ≈ 0.04 at log α ≈ 2, so Adam moves a redundant
   key by ≈ lr per step and needs ≈ 7k consistent steps to cross 0 — exactly the 0.6T–1.0T window it had, while every
   key's γ_i feeds the prior/posterior/ego mixture and gives L_diff a reason to keep it. **Fix = budgeted keys by
   Lagrangian dual ascent on the expected kept fraction (§2.2)**: "how many" is a budget, "which" is learned; the success
   vs budget curve is the redundancy analysis the paper needs.
5. **G3: the diffuse window is not only Combination's indifference — it is an attractor of the bias design.** At τ =
   0.25 the bias is 4·log w̃; a uniform q makes it flat, i.e. gives the composer unrestricted access, and L_diff's gradient
   flows into q THROUGH the bias (w̃ is not detached in `build_bias`). The only costs of diffuseness are the KL to a prior
   that follows q and a flat start that is gone by 0.4T — so H_q returns from 1.33 to 2.2 after the flat start ends.
   On Combination the goal group (always selected) suffices, so nothing pushes back. Whether the window is decorative is
   decided by three cheap read-outs (§3) and by Chain, not by Combination's late cell.
6. **Decisions:** C0-full counts as "v7.5 main result #1 (single seed)"; seeds and Chain start now with C0 (D1 agreed);
   v7.6 = C0 + H′ + association equivariance + Lagrangian key budget (+ hard-window arm), developed in parallel on 3–4
   GPUs with a smoke design that can see compression (ws6 to 6 epochs, §3.2); full-data starts with C0 as insurance in
   ≈ 9 h and switches to v7.6 only if v7.6 beats C0 on low-data Combination (§5).
7. Adopt H′ (goal group always in view) into the base: C-H′ read most (+101 %) with healthy geometry, and it states the
   method honestly — the program's terminal configuration is always visible, the window gates the intermediate keys.

## 1. What the logs add to the report
* Collapse timing (agentview conf, deciles 0→9): C0 0.23, 0.23, 0.15, 0.04, 0.03 …; C-nec 0.22, 0.14, 0.04 …; C-veldrop
  0.21, 0.24, 0.15, 0.11, 0.07, 0.09, 0.05 … (slow fall); C0-full 0.09 at 0.1T, 0.02 from 0.3T. Healthy runs sit at
  0.23–0.35 all run. Everything acting from step 0 is the same across these runs except the seed and (C-nec) the safe
  nec pass — so the pathway is the race in 0.3, not a specific loss.
* C0-full final agentview `static_map` = [1.00, 0.00 × 48]: exact argmax ties. Wrist static map ≈ 0.03–0.35 with no
  finger structure; wrist conf 0.06: the relational path is dead on both cameras in the model that produced 68.6 %.
* C0-full H_q: 2.14 → 1.79 → 1.33 (0.4T, flat start ends) → 1.63 → 2.12 → 2.19; agree rises to 0.86 because p follows q
  into the same near-uniform state; transition p(+1) 0.28 is from argmax jitter of a diffuse posterior, not progress.
* λ: 0 until 0.35T, 1e-4 at 0.4T, 3e-4 from 0.6T; expected_keys 9.5–11.0 of n ≈ 10.4 throughout: no key ever left.

## 2. v7.6 specification (delta over v7.5 = C0)
### 2.1 Association equivariance L_eq (geometry; both cameras; from step 0)
Per compiled prompt (training only), camera c: draw ONE random similarity T (rotation ±15°, scale [0.85, 1.15],
translation ±0.15 of the image width, in the undistorted cell frame), warp the n post frames (`grid_sample`, zero
padding), encode them with the same ViT → F'_c (n, 49, dc). Known target: cell centre x_b of the original lands at T(x_b)
in the warped image. Losses on the correlation of (key = original F, current = warped F'):
    L_corr = mean over (i, b) with T(x_b) inside the image of CE(P^{k→c}[b, ·], soft target = bilinear weights of T(x_b)
             over its 4 nearest cells)
    L_fit  = mean_i | θ̂_i − θ_T |₁   (θ̂ from `relational_maps` on the pair, with r_att = 0: a global transform is pure ego)
L_eq = 0.1 L_corr + 0.1 L_fit, every step (cost: one extra ViT pass on ≈ 26 images per camera ≈ +6 % step time; every 2nd
step if the step time exceeds 1.25 × BPP). Fine level (wrist 14×14): same L_corr with the fine projection, weight 0.05.
Why this and not cycle-consistency: the transform is known and never the identity, so position-only features (the
degenerate solution of cycle-consistency on near-static frames) are penalised; it trains proj_c/proj_f, log_scale and
the ViT towards content matching, exercises exactly the ego-motion channel (camera motion = image similarity) and
calibrates the IRLS. Label-free, data-internal, no simulator state. Read-outs: conf_av ≥ 0.25 and conf_wrist ≥ 0.25 at 2
epochs on BOTH seeds; static_map agentview mean ≥ 0.7 with no tie signature; wrist bottom-centre 3 cells ≥ 0.6; θ_av ∈
[0.95, 1.03]; L_fit on held-out transforms < 0.05.
Diagnostic to run once (1 min, informs the write-up only): dump `log_scale`, ‖proj_c.weight‖_F and the per-cell feature
variance from the C0 and C0s1 checkpoints — scale → 0 vs W → 0.
### 2.2 Budgeted keys (compression): Lagrangian on the expected kept fraction
ρ̂ = Σ_i π_i / n per prompt (EMA_100 for the dual step). Budget ρ*(pc) ramps 1.0 → ρ* over pc ∈ [0.2, 0.5] (compression
clock, as λ did), ρ* = 0.4 default (arms 0.3 / 0.5). Loss term λ_d (ρ̂ − ρ*(pc)); dual ascent λ_d ← clip(λ_d + η (ρ̂_EMA −
ρ*(pc)), 0, 0.1), η = 1e-3 per step, λ_d logged. Hard-concrete β anneal and hard phase unchanged (compression clock).
Replaces λ* (keep `lambda_star` as the B-ablation "fixed price"). Guarantees kept/n → ρ* by 0.5T with the gate still
deciding WHICH keys stay; the paper reports success vs ρ* ∈ {0.3, 0.4, 0.5, 1.0} as the redundancy curve (and on UMI the
dropped fraction vs the known infeasible fraction). If the hard phase then shows wrong keys dropped (success falls > 2
pt at ρ* 0.5), the gate's input (s_i, cp_i) is the next lever, not the budget.
### 2.3 Goal group always in view (H′) — adopted
`goal_unbiased=True`. Window bias on the intermediate keys unchanged. B23 (goal only, window off) becomes a mandatory
ablation on Chain.
### 2.4 Window bottleneck — ARM only (hard window)
`hard_window=True`: per sample draw one key k ~ q (straight-through Gumbel) and set the window to the triangular kernel
on k (w̃ one-hot smoothed over k ± 1); top-M = {k − 1, k, k + 1, last}; τ as now. The composer then only reaches the
intermediate keys q selects, so a diffuse q costs L_diff. The spec's own lever ("key-swap fails → hard top-1 window").
Judged by H_q (target ≤ 1.5 by 0.5T), P-b′ nearest-after ≥ 25 %, early-cell Δ_ss, and cell loss not worse than C0 by 3 %.
### 2.5 Unchanged
Everything else of v7.5 (gap history ego_prev, scaffold off, necessity meter, CF on the compression clock, fresh bank,
static_from_prompt, flat start / mono / F3, S_hard unlock).

## 3. Answers to G3/G4 and the three read-outs that decide "decorative"
* **G3.** On Combination the ordinal program has two load-bearing moments: the pick (which of two identical bowls → the
  grasp key's gap, windowed) and the stop. The goal group covers the place. So Combination CAN show localisation, but
  only in the early phase — and even BPP R1 final reads the pick target only at +26 % (early cell) vs +1265 % (late).
  Read-outs to request now from the existing C0-full probe npz (no GPU): (R1) early ∧ low-t Δ_ss at 1.0T (BPP R1 final:
  +26 %; if C0-full ≈ 0 the pick target is not read); (R2) P-b′ spread with progress/ego fixed (v7.3: 9.9 % — if ≈ 0 now,
  the intermediate keys carry nothing); (R3) failure taxonomy of the three swing tasks (wrong-object vs wrong-place vs
  timeout; "on cookie box → black bowl" 16 vs 41 is the one to look at). If R1 ≈ 0 and R2 ≈ 0, the window is decorative on
  Combination at this training length and the program claim rests on Chain + recovery + UMI; then the hard-window arm
  (§2.4) is promoted from arm to base for Chain.
* **G4.** What the result honestly supports today: (a) BPP's behaviour prompting reads the goal through absolute proprio
  (D1, a clean analysis finding); (b) a prompt reader that exposes the gap between the prompt's key configurations and
  the current configuration — no absolute pose anywhere — matches or beats BPP from scratch in low data (+4.4 pt,
  one seed, CI incl. 0); (c) prior-window = posterior-window reading, no hindsight leak. NOT supported yet: learned key
  selection (kept/n = 1), progress localisation (H_q 2.2), the relational visual gap (dead path), recovery, tempo, UMI.
  Phase 2 must add: ≥ 2 seeds and Chain for (b); v7.6 geometry alive with the B1/B2 ablation ≥ 2 pt (or the visual gap
  is reported as not helping on LIBERO and kept for UMI/wrist-only); compression to ρ* with no success loss; the P1–P4
  injection evals where the prior/filter must act; tempo; PACE 10×10.

## 4. Decisions
* **D1 — yes:** C0-full = "v7.5 Combination, seed 0" (main result #1). Start now with C0 (not v7.6: the main number needs
  seeds of the same config): Combination seed 1 (ws6), Chain seed 0 (ws6, 7 epochs) + BPP R1 Chain paired eval. v7.6 runs
  later replace them only if it wins on low-data Combination.
* **D2:** v7.6 = §2.1 + §2.2 + §2.3 (+ §2.4 arm). Smoke design: geometry at 2 epochs ws1 (both seeds, because the collapse
  is a seed race); compression at ws6 to 6 epochs (0.46T, ≈ 2.3 h) with a smoke-only schedule — unlock floor 0.05, budget
  ramp on pc ∈ [0.1, 0.3] — so pruning is complete by 0.46T; compared against C0-full's ep-6 checkpoint (exists).
* **D3:** full-data (50 demos) Combination starts in ≈ 9 h with C0 as insurance (6 GPUs, ≈ 11 h); if v7.6 beats C0 on
  low-data Combination by ≥ −1 pt with geometry and compression alive, full-data v7.6 starts on the other machine and the
  C0 full-data run becomes the "v7.5" row. Author-ckpt target 78.4 %; below 76.4 % the paper is low-data + robot (spec).

## 5. GPU schedule, next 24 h (16 A100: machine A g0–7, machine B g0–7; hours from launch)
| h | machine A | machine B |
|---|---|---|
| 0–5 | g0–5: **C0 Combination seed 1, ws6, 13 ep** (≈ 5 h) · g6: BPP R1 Chain paired eval (500 ep, ≈ 2 h) then C0-full read-outs R1–R3 (CPU/1 GPU) · g7: E-geo-s0 = C0 + H′ + L_eq, 2 ep ws1 | g0–5: **C0 Chain seed 0, ws6, 7 ep** (≈ 6.5 h) · g6: E-geo-s1 (seed 1) · g7: E-geo-noH′ (L_eq only, seed 0; isolates H′) |
| 5–9 | g0–5: **E-comp-A** = v7.6 (H′ + L_eq + budget ρ* 0.4), ws6, 6 ep, smoke schedule (≈ 2.3 h) → probes · g6: eval C0 seed 1 (1 h) · g7: E-geo probes | g0–5: Chain continues → eval (1 h) · g6–7: **E-comp-B** = E-comp-A + hard window, ws2, 6 ep (≈ 7 h, lands at h 12) |
| 9–15 | g0–5: **full-data C0 Combination** (ws6, ≈ 11 h, insurance) · g6–7: v7.6 low-data Combination? no: see B | g0–5: **v7.6 low-data Combination, ws6, 13 ep** (if gate G-a and G-b pass; else v7.6′ with the failing part fixed) · g6–7: E-comp-B continues |
| 15–24 | full-data C0 continues (→ h 20) → eval | g0–5: eval v7.6 (h 15–16) → **full-data v7.6 Combination** if gate G-c passes (→ h 27) · g6–7: v7.6 Chain prep / B22 (proprio gap only) 2-ep smoke for the ablation row |
Gates: **G-a (h ≈ 5)**: E-geo both seeds conf_av ≥ 0.25, static_map ≥ 0.7, no tie signature, wrist bc3 ≥ 0.6, read ≥ 0.9 ×
C0's Δ, cell loss ≤ 1.03 × C0 → L_eq adopted. **G-b (h ≈ 9)**: E-comp-A kept/n ∈ ρ* ± 0.1 at 0.46T, cell loss ≤ 1.03 ×
C0-full@ep6, Δ_ss ≥ 0.9 × C0-full@ep6 (+236 %) → budget adopted. **G-c (h ≈ 16)**: v7.6 low-data Combination ≥ C0 seed-0
result − 1 pt (68.6 → ≥ 67.6) with geometry alive at 1.0T and kept/n ∈ [0.3, 0.5] → full-data v7.6. If G-a fails on one
seed only, raise L_eq weights to 0.3 and rerun that seed (2 ep, 4 h) before G-c. If E-comp-B (hard window) gives H_q ≤ 1.5
and P-b′ ≥ 25 % at ≤ 3 % loss cost, it goes into the Chain v7.6 config.

## 6. Risks
* L_eq could make the ViT favour matching over the CLS semantics the policy uses (weight 0.1; watch the cell loss).
* The budget could drop the grasp key on some prompts (hard phase): watch wrong-object failures in the v7.6 eval; the
  gate input is the lever, not the budget.
* Three parallel full runs plus smokes saturate both machines; the Chain data transfer and `fix_mtimes` must be complete
  before h 0 (report §7.4).
