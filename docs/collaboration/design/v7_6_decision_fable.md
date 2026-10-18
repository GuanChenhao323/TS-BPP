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

## 7. Round 3 (single seed, plan + method re-check) — Fable, 2026-10-14
User decisions in force: single seed (seed 0) everywhere; prove the full method and beat SOTA first; no fallback.

### 7.1 What single seed changes (concrete)
Not more training seeds — more EVAL evidence per checkpoint, and the honest reading of a 4.4-pt gap:
* **Paired 1000-episode evals** for every headline number: 100 inits × 10 held-out tasks, ours and BPP on the SAME inits
  (BPP `r0_native` has 500; add the 500 new inits), task-stratified paired bootstrap, per-task paired table. Half-width
  drops from ±5 to ≈ ±3.5 pt; the claim is "paired Δ with CI" plus per-task consistency (how many of 10 tasks improve),
  not a point estimate. Two EVAL init-sets (seed 2, seed 3) are legitimate under a single training seed; report both.
* **PACE 10 × 10** reported as protocol-matched, never relied on (100 episodes).
* **Final EMA checkpoint only, chosen before evaluation** (no selection on eval); the ep-4/6/8 copies are diagnostics.
* **Per-task swings get a failure taxonomy** (wrong-object / wrong-place / grasp-fail / timeout per task; the eval
  runner logs events): a single seed cannot distinguish variance from a mechanism, a taxonomy can.
* The same protocol on Chain (paired with BPP R1 Chain on identical inits).

### 7.2 Plan sanity (A)
* **E_geo_noH → replaced by E_geo_noise** (same GPU, same 2 epochs): an H′ ablation has no value while the priority is
  the full method; the GPU goes to the new augmentation of §7.3 (key-pose noise), which must be judged before the v7.6
  low-data launch at h ≈ 9.
* **Full-data C0 insurance: keep.** A g0–5 are idle from h ≈ 5 to h ≈ 16 otherwise; if v7.6 passes G-c, the C0 full-data
  run is the "v7.5" row (no visual path, no compression) the paper needs anyway; if v7.6 fails a gate, it is the SOTA
  attempt. Full-data v7.6 starts at h ≈ 16 on B.
* **C0 Chain on C0 code: keep.** It debugs the Chain pipeline (data, prompt plans, eval) 7 h earlier than v7.6 could, and
  it gives the "goal read only" Chain number that v7.6's program must beat; the paper's Chain row comes from v7.6 Chain
  (starts on B after the full-data v7.6 launch, or on A after full-data C0; W3 at the latest).
* **Missing from the plan — add now, cheap, decisive for goal (2):** the recovery eval already exists
  (`eval_run.py --perturbation P1..P4`, `ksp/eval/perturbations.py`). Run P1–P4 on **C0-full and BPP R1** on A g6 right
  after the BPP Chain eval (≈ 3 GPU-h): success under perturbation, re-localisation accuracy, time-to-relocalise. This
  tells us TODAY whether a diffuse prior can recover at all, and calibrates the hard-window decision (§7.3.3).
* **Budget code must be corrected before E_comp launches** (§7.4 item 1): with λ_max = 0.1 the dual variable saturates
  long before it can move log α against Adam-normalised noise (the same slowness as λ*), and G-b would fail for a reason
  that is not the method.
* L_eq re-encodes 2n images per camera (original non-augmented + warped): +12 %, not +6 %. Run it on odd steps (CF swap on
  even steps) → +6 %; the equivariance signal does not need every step.

### 7.3 Method re-check (B): honest answers
**7.3.1 Geometry — L_eq is necessary but not sufficient.** It keeps the association alive (content matching under known
non-identity transforms) and calibrates the IRLS; it does not make the visual gap NEEDED. On clean LIBERO demos the
visual gap adds little over the proprio gap (objects are where the prompt's key poses say, up to cm placement noise), so
even a healthy visual path will be lightly used — and on LIBERO that is the truth, not a flaw. Where it is needed is
exactly the two project goals: (i) **recovery** — after a knocked object or a failed grasp the prompt's grasp pose is
WRONG and only the relation "where the bowl is now vs in the key frame" is right; (ii) **UMI** — SLAM-to-robot
registration errors and human-demo placement noise make every proprio gap biased by cm. Clean demos never train this.
**Add key-pose noise (zero compute):** during training, with p = 0.5 per prompt, perturb the prompt's key poses used in
γ (both t and t−1, same offsets) by a common frame offset δt ~ N(0, 2 cm)³, δR ~ N(0, 3°) (misregistration) plus a
per-key jitter N(0, 1 cm)³ (placement noise); clean at test. The proprio gap becomes a coarse pointer and the visual gap
the residual — the division of labour the spec promised — and B1/B2 become measurable. Flags `gap_noise_p=0.5,
gap_noise_frame_m=0.02, gap_noise_frame_deg=3, gap_noise_key_m=0.01`. Arm E_geo_noise now; adopted into the v7.6
low-data launch if its clean-probe read ≥ 0.9 × E_geo and clean cell loss ≤ 1.03 × E_geo.
**7.3.2 Compression — the budget is an operating point, not a discovery; say so.** ρ* = 0.4 is arbitrary as a constant;
it is honest as a knob, and success vs ρ* ∈ {0.3, 0.4, 0.5, 1.0} is the redundancy analysis (W3). The redundancy
SIGNAL is already the right one and does not need a new module: a key is redundant when the action loss is indifferent
to it — the gate's log α only receives "keep" pressure from keys the decoder/prior use; under the budget the indifferent
ones go first. Transfer to UMI infeasible segments comes through the feasibility mask (their chunks never explain executed
actions, so nothing defends them). A "predictability"/surprise-based key score would be a second mechanism and a second
paper; not now. What must change is the optimiser side (§7.4 item 1) and the read-out: report WHICH keys are kept against
the event frames (grasp/release recall) — that is the claim "learns key states", not kept/n.
**7.3.3 Re-localisation — the mechanism exists, the sharpness does not.** The prior p has no clock input (only gaps,
E[r], m), the filter has back-jump ε and κ = 1, prior-window sampling trains the decoder on p's window; so p CAN move back
after a perturbation — if p is sharp. H_p = 2.2 at 1.0T means it is not, and a diffuse belief cannot relocalise. Root
cause §0.5: a diffuse window is free because L_diff rewards it through the bias. Therefore the **hard window is not an
ablation arm but the candidate mechanism for goal (2)**; E_comp_B decides it at h ≈ 12 (criteria: H_q ≤ 1.5 and H_p ≤
1.5 by 0.46T, P-b′ nearest-after ≥ 25 %, cell loss ≤ 1.03 × E_comp_A). If it passes it goes into the full-data v7.6 run
(h ≈ 16) and the v7.6 Chain run; the h-9 low-data Combination run is repeated with it in W3 (5 h) so that one config
carries every table. If it fails on loss, the replacement is an entropy price on q, β_H·H(q) ramped 0 → 0.05 on the
compression clock (one line), judged the same way. No training-time state perturbation is added: LIBERO demos cannot be
re-rendered, and the recovery EVAL (P1–P4, now scheduled) is the deliverable; key-pose noise (7.3.1) is the training-time
proxy that does exist.
**7.3.4 Does v7.6 stand?** Yes, with the three amendments: key-pose noise (arm → adopt), budget optimiser fix, hard window
as the goal-(2) candidate with its gate. The honest paper if the window never sharpens on LIBERO: configuration-gap
prompting + budgeted keys + recovery on UMI; the ordinal program is then a Chain/UMI claim, decided by those runs.

### 7.4 Code changes for Opus (in order)
1. **Budget optimiser (before E_comp launches):** `budget_lambda_max` 0.1 → 10, `budget_eta` 1e-3 → 1e-2; log `budget_lambda`,
   `rho_hat`, `rho_target` per decile; G-b fallback rule: if λ_d saturates at the cap with ρ̂ > ρ* + 0.1 at pc 0.35, switch
   to straight-through top-⌈ρ* n⌉ gating on log α (`budget_mode='topk'`) and rerun E_comp_A.
2. **Key-pose noise** in `_prop_gap`: flags above; one frame offset + per-key jitter per prompt, shared by the t and t−1
   gaps and by the swap read of the same step; training only. Variant `E_geo_noise` = `E_geo` + noise.
3. **L_eq every 2nd step** (`eq_every=2`, odd steps; CF on even steps) — step time back to ≈ +6 %.
4. **Recovery eval now:** `eval_run.py --policy-kind ksp7 --perturbation P1..P4` on C0-full and BPP R1 (A g6, after the
   BPP Chain eval); report success, re-localisation accuracy (belief argmax vs the perturbed stage), time-to-relocalise.
5. **1000-episode paired eval tooling:** 100 inits × 10 tasks with a second init seed; BPP re-eval on the same inits;
   per-task paired table + taxonomy in the summary script.
6. **Kept-key read-out:** log per prompt which chunks are kept vs the event frames (grasp/release recall) once pruning
   starts; include in the E_comp_A probe.
7. Diagnostics: per-decile `log_scale` (both cams, fine) and ‖proj_c.weight‖_F to settle the collapse pathway for the
   write-up.
8. Hard-window gate wiring: `E_comp_B` criteria of §7.3.3 in the probe queue; entropy-price flag `q_entropy_beta` as the
   fallback (default 0).

### 7.5 Revised schedule (16 A100; A g0–7, B g0–7; h from launch) and gates
| h | A | B |
|---|---|---|
| 0–5 | g0–5 **E_comp_A** (ws6, 6 ep, smoke schedule; budget fix in) · g6 BPP R1 Chain paired eval (≈ 2 h) → **P1–P4 recovery eval C0-full + BPP** (≈ 3 h) · g7 **E_geo** (2 ep ws1) | g0–5 **C0 Chain seed 0** (C0 code, ws6, 7 ep) · g6 **E_geo_noise** (2 ep ws1) · g7 **E_comp_B** (ws1 → 6 ep is too slow: run at ws2 on g6–7 once E_geo_noise ends, h 4 → lands h ≈ 12) |
| 5–9 | g0–5 E_comp_A → probes (G-b, h ≈ 7); then **full-data C0 Combination** (ws6, ≈ 11 h) · g6 recovery eval cont. · g7 E_geo/E_geo_noise probes (G-a, h ≈ 5) | g0–5 Chain → eval 1000 paired (h ≈ 7–9) · g6–7 E_comp_B |
| 9–16 | full-data C0 cont. · g6–7: C0-full 1000-episode paired eval (second init set) + BPP on the new inits | g0–5 **v7.6 low-data Combination** (H′ + L_eq + budget [+ noise if G-a′]) ws6 13 ep (h 9–14) → eval 1000 paired (h 14–16) · g6–7 E_comp_B → gate **G-hw** (h ≈ 12) |
| 16–27 | full-data C0 → eval (h 20–22) · g6–7 **v7.6 Chain** prep; start v7.6 Chain here when free (h ≈ 22, 6.5 h) | g0–5 **full-data v7.6 Combination** (+ hard window if G-hw) if **G-c** (≥ 67.6 %, geometry alive, kept/n ∈ [0.3, 0.5]); else v7.6′ fix · g6–7 P1–P4 on v7.6 low-data |
Gates: **G-a** (h 5) as before, on E_geo AND E_geo_noise (noise adopted if read ≥ 0.9 × E_geo, clean cell loss ≤ 1.03 ×).
**G-b** (h 7): kept/n ∈ 0.4 ± 0.1 at 0.46T with λ_d < cap, grasp/release-key recall ≥ 0.8 among kept keys, cell loss ≤
1.03 × C0-full@ep6, Δ_ss ≥ 0.9 × +236 %. **G-hw** (h 12): §7.3.3. **G-c** (h 16): as before, plus P1–P4 recovery success ≥
BPP's on at least 3 of 4 perturbations (otherwise the recovery claim is deferred to the hard-window rerun, not the
SOTA run). Reports `results/K7_P1f_<gate>.md`; STOP only on a failed gate.

## 8. Round 4 (G-b collapse) — Fable, 2026-10-14
Input: `results/K7_P1f_Gb.md` @ 10791f7 (E_comp_A: log α ≈ +11 and ρ̂ = 1.0000 while λ_d wound up to 1.84; all gates
flipped to log α ≈ −12.5 within 240 steps at 0.19–0.20T; ρ̂ = 0, kept = 1/n by the argmax fallback, λ_d projected to 0,
nothing reopened in 2 000 steps; l_diff unchanged with one key; kept_event_recall ≈ 0.1; H_q = 0).

### 8.1 Diagnosis — Opus's two points are right; two additions
* **Mechanics (confirmed, with the pre-history).** The gates did not start at +2; they had already run to +11 BEFORE the
  budget. Reason: the stochastic hard-concrete sample z_i (β = 2/3) is noise that costs L_diff (it scales the window gate,
  the ranks and the posterior's log z) and nothing prices it until the budget, so Adam drifts every log α up at lr speed —
  a one-way "remove the noise" ratchet. At |log α| ≈ 11, ∂π/∂log α ≈ 2·10⁻⁵: the dual winds up (integral windup) until
  the gradient sign is consistent, and then it is not log α that moves at lr speed but the scorer HEAD: 256 weights × lr
  3e-4 × 240 steps in one direction shifts the output by ≈ 20 units — the cheapest direction for Σπ is the common shift
  of all gates (a global DOF), so they flip together and overshoot into the other saturated side. There λ_d ≥ 0 cannot
  push back and L_diff has nothing to say (see next point). Any one-sided, un-centred, unbounded gate parametrisation
  with a global budget does this; cap 1.0 only delays it, hard top-k only prevents the count from collapsing.
* **No "which" signal on Combination (confirmed, and it is structural, not a training-length artefact).** l_diff did not
  move with one key because in LIBERO-Gen Combination the pick is fixed by the scene (same-scene tasks share the pick
  phrase in 87 % of hard pairs) and only the place is prompt-dependent — which the goal group (H′) + γ delivers. The
  action loss on clean demos is indifferent to every intermediate key of this suite by construction. Keys are needed
  where the paper claims them: order in Chain, landmarks for re-localisation, infeasible segments in UMI. A selection
  signal that must come from the query's L_diff will therefore select by noise here, whatever the budget mechanism.
* **Addition 1:** the needed signal does not have to come from the query at all. The classical, label-free criterion for
  keyframes is reconstruction: a key set is sufficient if the demonstration's own actions can be regenerated from it
  (AWE-style waypoint selection by reconstruction error; MDL view of keyframes). It lives entirely on the prompt side,
  is independent of what the query happens to need on a given suite, and transfers to UMI (infeasible chunks are masked
  out of the reconstruction, so nothing defends them; their configurations survive only as landmarks the feasible
  neighbours need).
* **Addition 2:** "how many" and "which" must be separated structurally. A per-prompt threshold that makes Σπ = ρ*·n
  exactly (soft top-k) cannot collapse, has no dual variable, and removes the global DOF; the gate's only remaining
  freedom is the ranking. The price/Lagrangian formulation is retired (kept behind a flag as ablation B24).

### 8.2 Cheap tests on existing checkpoints (1 GPU-h + CPU; run before E_comp_C starts)
| id | what | tells |
|---|---|---|
| T1 | C0-full final, 100 batches: drop each kept key i ≠ last in turn (`keep_i = False`, compact), Δ cell loss and Δ all-sample loss; also "drop all event keys" / "drop all non-event keys" | does ANY intermediate key carry action-relevant information beyond the goal group on Combination (expected: ≤ 1 %) |
| T2 | C0-full final, P-a″ with only the goal group (window off, M = 1 = last key) vs full | share of the goal read carried by the goal group (expected ≈ 100 %) |
| T4 | E_comp_A ckpt (0.307T): identity of the single surviving key per prompt (event? last? first?) and its log α margin | whether the collapsed ranking is noise (expected: noise) |
| T5 (CPU, 15 min) | prompt self-reconstruction oracle on the 164 training prompts: fit the §8.3 reconstruction MLP offline with key sets = {all chunks, event frames only, uniform 40 %, random 40 % × 5} and compare reconstruction MSE | validates the "which" signal before it goes into the model (expected: events ≪ random at equal count) |
T1/T2 settle Opus's point 2 numerically for the paper; T5 decides §8.3 goes in as specified.

### 8.3 v7.7 compression (replaces v7.6 §2.2 entirely)
**(a) Gate parametrisation — bounded, centred, exact budget.** ŝ = scorer(s, cp) (n,); log α_i = 6·tanh((ŝ_i − mean_j ŝ_j)/6)
(global DOF removed, |log α| ≤ 6, ∂π never saturates). Per prompt, threshold τ_p = the solution of Σ_i σ((log α_i − τ)/T_g)
= ρ*(pc)·n (20 bisection steps, detached; T_g = 1; τ_p = −∞ while ρ* = 1). Everything downstream uses
log α_eff = log α − τ_p: π = expected_l0(log α_eff), z = hard_concrete(log α_eff) (stochastic in the soft phase), keep =
deterministic > 0.5; hard phase and eval = top-⌈ρ* n⌉ of log α (the existing `gate_topk` path), so train and eval agree.
Last kept key always included (unchanged). ρ*(pc) 1.0 → ρ* over pc ∈ [0.2, 0.5] (smoke: [0.1, 0.3]); ρ* = 0.4 default.
No λ, no dual, no price. `budget_mode='softtopk'` default; `'dual'` and `'fixed_price'` kept as ablations.
**(b) The "which" signal — prompt self-reconstruction L_rec (from the unlock on).** For every prompt chunk j define the
first kept key at or after j and the last kept key before j through the soft gates: w^next_{ij} = z_i Π_{j≤l<i}(1 − z_l)
for i ≥ j (first-hit; mass left over goes to DONE = the last chunk), w^prev symmetric. Soft target configurations
c^next_j = Σ_i w^next_{ij} [t_i^post, rot6d_i^post, w_i^post], c^prev_j likewise. Input x_j = [gap(first_j → c^next_j) in
the action frame (11-d as γ), gap(first_j → c^prev_j) (11-d), w_j^first] (23-d); `KeyReconstructor` = MLP(23 → 256 → 200)
predicts the chunk's 20 × 10 normalised actions; L_rec = feasibility-masked MSE, mean over chunks; weight `rec_weight =
0.5`. Gradient flows into z → log α → scorer (ranking) and into the MLP; not into the poses. Reference `l_rec_all` (z = 1)
is logged: L_rec(kept)/L_rec(all) is the compression fidelity. Which keys win: gripper events (the width target changes
there), direction changes, dwells — the configurations without which the demo cannot be regenerated. kept_event_recall
stays the read-out (expect ≥ 0.8 at ρ* 0.4: events are ≈ 35 % of chunks).
**(c) Ties to the goals.** Goal (1): "the model learns which states are key" = the kept set is the minimal set that
regenerates the demo (data-internal criterion), judged by event recall, L_rec fidelity vs ρ*, success unchanged at ρ*
0.4, and on UMI by the dropped-infeasible fraction. Goal (2): the kept keys are the landmarks the belief localises on;
with the goal always in view and a sharp window over landmarks (hard window, G-hw), re-localisation is a belief move to
the last satisfied landmark — the P1–P4 eval. On Combination compression is NOT justified by the action loss, and the
paper says so: the selection claim rests on the reconstruction criterion (all suites), on Chain order (B23 goal-only vs
full), and on UMI infeasible demos.

### 8.4 What runs now (decisions)
* **The SOTA line does not wait for compression.** Start `S2_nc` = v7.6 without budget (H′ + L_eq, `keep_budget=None`,
  noise off until G-a′) as the v7.6 low-data Combination run NOW on the free 6 GPUs (B g0–5); G-a (E_geo, h ≈ 5) can
  only kill it early. Full-data v7.6-nc starts when it passes G-c; full-data v7.7 (with compression) follows when G-b′
  passes; the paper config is v7.7 if its success ≥ v7.6-nc − 1 pt, else v7.6-nc with compression reported at ρ* where
  it is free.
* **Stop E_comp_B now** (it will flip the same way; nothing left to learn); its 2 GPUs run T1/T2/T4 and then the
  1000-episode paired eval queue.
* **E_comp_C** (soft top-k + L_rec, smoke schedule, ws6, 6 ep) on A g0–5 when C0 Chain finishes (≈ 14:10 UTC); E_comp_C_hw
  (+ hard window) on B g6–7 at ws2 (lands ≈ 7 h later) — G-hw is judged on it.
* **Gate G-b′** (E_comp_C at 0.46T): kept/n = ρ* ± 0.05 (structural, must hold); kept_event_recall ≥ 0.8; L_rec(kept) ≤
  1.3 × L_rec(all); cell loss ≤ 1.03 × C0-full@ep6; Δ_ss ≥ 0.9 × +236 %; no log α outside ±6 (by construction); H_q, H_p
  reported. A miss on recall with everything else holding → T5 decides whether the reconstructor is under-specified
  (add the chunk's own cp_j and the next key's gripper command as inputs) — not a return to the price.

### 8.5 Code changes for Opus
1. `encoder.py` gate: centred-tanh log α; `_budget_threshold(log_alpha, rho, T=1.0)` bisection (no grad); `log_alpha_eff`
   into `expected_l0` / `hard_concrete` / keep; hard phase + eval = top-⌈ρ* n⌉ (reuse `gate_topk`); `_topk_rho` wiring as
   now; `budget_mode='softtopk'` default; drop the dual update from the loss path (keep behind `'dual'`).
2. `modules.py` `KeyReconstructor` + first-hit weights (`cumprod` over 1 − z, O(n²), n ≤ 50); `policy.py` `rec_weight`,
   feasibility mask on L_rec, logs `l_rec`, `l_rec_all`, `rec_fidelity`.
3. Probe tool: `pdrop` (T1), goal-only P-a″ (T2), surviving-key identity (T4); CPU script `rec_oracle.py` (T5).
4. Variants: `S2_nc` (SOTA line now), `E_comp_C`, `E_comp_C_hw`; retire `E_comp_A_cap1` / `E_comp_A_topk`.
5. Tests: Σπ = ρ* n within 1 % after the threshold; no collapse under a constant downward gradient (simulate 1 000 Adam
   steps on the scorer head with a budget loss: kept/n stays at ρ*); first-hit weights sum to 1 and reduce to the
   one-hot next chunk when z = 1; L_rec with z = 1 equals the trivial reconstruction baseline.

## 9. Round 5 (T1/T2/T4) — Fable, 2026-10-14
Relayed numbers (C0-full, `--legacy-v75`, 100 batches, posterior window): any single intermediate key dropped → ≈ 0;
all intermediate keys dropped (goal-only) → loss +33 %; dropping all non-event keys hurts more than dropping all event
keys; T2: goal-only retains ≈ 68 % of the goal read; T4: E_comp_A's survivor is the tie-break index.

### 9.1 Reading (A)
* **Opus's point 1 is right and §8.1 was too strong.** The action loss is not indifferent to the intermediate keys; it is
  indifferent to the IDENTITY of a key among its phase neighbours. Every key has a substitute at the full set, so the
  marginal gradient on each gate is ≈ 0 there (gates drift open, no ranking signal), while the set as a whole is used
  (+33 %, 32 % of the goal read). That is the waypoint regime (AWE): a covering subset suffices, none does not. The
  ranking signal from L_diff only appears once the set is sparse enough that removing a key opens a coverage hole —
  which is exactly when the bounded/centred gates of v7.7 can carry it (point 4 agreed).
* **The OOD caveat (point 2) is the decisive open question, and the answer is probably "mostly OOD".** E_comp_A's
  training l_diff with one key at 0.2–0.3T (0.030–0.049) overlaps C0-full's at the same progress (0.030–0.038); a model
  TRAINED goal-only adapts (the next-key gap is replaced by image cues: on Combination the grasp location is visible and
  scene-fixed). A matched test settles it in 20 min (T7 below): if E_comp_A@0.307T ≈ C0-full@ep4 on the same batches,
  the +33 % is habit, not necessity, and the compression justification on clean Combination stays with the
  reconstruction criterion, Chain and recovery (§8.3c unchanged). If E_comp_A is clearly worse (> 5 %), the keys are
  necessary and L_diff joins L_rec as a legitimate "which" signal (it already does in v7.7; nothing to change).
* **Non-event > event (point 3) is not a threat to L_rec; it is a threat to the event-recall criterion.** L_rec is not
  event-biased: regenerating a chunk from the gap to the next kept key fails wherever the path BENDS (direction changes,
  pauses, waypoints) and wherever the gripper command jumps — bends + events = AWE's waypoints. Transport waypoints are
  exactly what L_rec keeps. What was wrong is my read-out: `kept_event_recall ≥ 0.8` assumed events are the keys; the
  class-drop result says the action loss cares about coverage of the transport too. Event recall becomes a reported
  statistic, not a gate (expect ≥ 0.6: gripper jumps are bends in the gripper dimension).
* **T4 confirms §8.1's mechanics** (no ranking at the collapse); nothing to add.
* **For goal (2) (C):** 32 % of the goal read and +33 % loss through the intermediate keys say the policy, when given
  landmarks, uses them along the trajectory — the belief has something to localise on. Re-localisation needs the kept set
  to COVER the trajectory (so "back at the grasp stage" is expressible), not to be event-pure: coverage where the motion
  changes is what L_rec selects, and ρ* = 0.4 (≈ events 35 % + a few bends) is the right order. Whether the landmarks are
  "necessary" for clean actions is irrelevant for recovery; what matters is that the prior reads them (H_p), i.e. G-hw.

### 9.2 Changes to §8.3 / gates (B)
* §8.3(a)/(b) unchanged (ranking = L_rec + L_diff through z; `rec_weight` 0.5; ρ* = 0.4; sweep {0.3, 0.5} in W3).
* **G-b′ rewritten** (E_comp_C at 0.46T, ws6 smoke schedule): (1) kept/n = ρ* ± 0.05 (structural); (2) MATCHED action
  loss: all-sample and late∧low-t cell loss ≤ 1.03 × C0-full@ep6 on the same batches (the budgeted model is evaluated with
  its own kept set, so this is OOD-free); (3) Δ_ss ≥ 0.9 × +236 %; (4) reconstruction: L_rec(kept)/L_rec(all) ≤ 1.3 AND
  L_rec(kept) ≤ 0.8 × L_rec(random, equal count, 5 draws) — the learned subset must beat chance on the data-internal
  criterion; (5) reported, not gated: kept_event_recall, kept-bend recall (chunks whose action direction changes by
  > 30° or speed < 0.1 median), H_q/H_p. A miss on (4) with (2)–(3) holding → the reconstructor's inputs are too weak
  (add cp_j and the next key's gripper command), not the budget. A miss on (2) with (4) holding → the subset L_rec likes
  is not the one the policy needs: lower `rec_weight` to 0.2 and let L_diff rank (one more 2.3 h smoke).
* **Launch rule for E_comp_C**: min(events, greedy-L_rec-optimal) vs random ≤ 0.8 on T5/T6 — informational; if T5 is not
  finished when C0 Chain frees A g0–5, launch anyway (G-b′ (4) is the real test).
* **Run order unchanged**: S2_nc continues; full-data v7.6-nc on G-c; E_comp_C after C0 Chain; E_comp_C_hw at ws2.

### 9.3 Tests (D)
| id | what | cost | decides |
|---|---|---|---|
| **T7 (first)** | E_comp_A@0.307T (1 key, trained so) vs C0-full@ep4 (0.308T, all keys) on the same 100 batches/noise: all-sample loss, cell loss, P-a″ Δ_ss (both windows) | 20 min | necessity vs habit (the OOD caveat); whether 1 key already carries the goal read |
| T6 | `pdrop --subsets`: on C0-full and E_geo@2ep, fixed subsets at ⌈0.4n⌉ (+ last): random ×5, uniform, events-first (fill uniform), non-events-first, L_rec-greedy (from the T5 MLP), greedy action-loss-optimal on 10 batches (upper bound); loss and Δ_ss per subset | 1 GPU-h | whether coverage matters at test, and whether L_rec's choice agrees with the action loss |
| T5 | as running; add `greedy` (forward selection under the oracle MLP) next to events/uniform/random | CPU | launch rule |
Code: `pdrop --subsets` + greedy selectors; matched-pair probe (`pa --ckpt A --ref B` sharing batches/noise); training logs
`l_rec_random` (equal-count random subset, log steps) and `kept_bend_recall`; G-b′ summary fields; T5 `greedy` key set.

## 10. Round 6 (T7/T6) — Fable, 2026-10-14
Inputs: `results/K7_P1g_T{1,4,6,7}.md` @ 16a0d46.

### 10.1 One confound first: T7's "one-key model" had no goal
E_comp_A's survivor is the FIRST chunk in 100 % of prompts (T4), and the goal/DONE group = the LAST KEPT key = that
first chunk. So E_comp_A at 0.307T was a model WITHOUT the goal configuration anywhere in view — it is not "goal group +
one intermediate key". Its numbers therefore measure the value of the goal itself, not of the intermediate keys: without
the goal the average action loss is only +3.1 % (posterior) / +1.4 % (prior), late +7.1 %, and the goal read drops to
0.17×. That is the cleanest statement so far of why goal reading was so hard to train (§Round-2 "pressure"): the goal is
worth 3–7 % of the loss and all of the test-time gain. It does NOT show that intermediate keys carry the goal read; the
v7.7 rule "the last chunk is always kept" (encoder.py `sel[:, -1] = inf`) removes this failure mode by construction.
T1/T2's "32 % of the goal read through intermediate keys" on C0-full is habit: the transport keys' gaps duplicate the
goal direction for a model trained with all keys, and removing them is OOD for it.

### 10.2 Reading of T6 (A)
* Count matters most (40 % of the keys recover 86 % of the goal-only gap); any covering rule costs +4–5 % OOD on C0-full,
  and a model trained at 40 % will adapt most of that away (E_comp_A adapted to +3 % with ONE key and no goal). A
  near-lossless 40 % subset exists (greedy +0.4 %, in-sample upper bound); rules do not find it. "Which" is worth the last
  ≈ 4 % on the trained model and, for the paper, the difference between "a budget" and "learned key states".
* **The counterfactual credit Opus asks for (iii) already exists in v7.7:** in the soft phase z is a stochastic
  hard-concrete sample on log α − τ_p, so every step randomly drops/keeps the keys near the threshold and L_diff's gradient
  on z_i is an unbiased low-variance estimate of the leave-one-out Δ — exactly what the greedy procedure measures, learned
  online. An explicit drop-k / score-function term would double count and cost a second U-Net pass. Decision: **(i) keep
  v7.7's ranking (L_rec + L_diff through bounded gates)**; `rec_weight` is decided at the E_comp_C launch by the pending
  L_rec rows: if T6's L_rec-greedy subset on C0-full costs ≤ uniform (≤ +4.5 %) and T5 greedy-vs-random ≤ 0.8 → 0.5;
  if the L_rec-greedy subset costs > events-first (> +8 % in the late cell) → 0.2 (`E_comp_C_rec02`). E_comp_C does not
  wait for T5 beyond that: S2_nc takes the first free 6 GPUs (SOTA line), E_comp_C the next (after C0 Chain), by which
  time T5/T6-L_rec are in.

### 10.3 G-b′ amendments (B)
(2) matched loss: all-sample ≤ 1.03 × C0-full@ep6 stays (a 40 %-trained model adapts; T7 adapted to +3 % with far less);
late ∧ low-t ≤ 1.05 × (noisier, where the cost sits). **New (2b):** on E_comp_C's OWN checkpoint, `psubset` learned-kept vs
random-40 % (5 draws) vs greedy-action (10 batches): learned ≤ random − 2 % all-sample AND learned within 2 % of greedy
(biased in the model's favour, so it is a floor: a learned set no better than random carries no ranking). (3) Δ_ss ≥ 0.9 ×
C0-full@ep6 (+236 %) stays as the goal-read requirement — safe now that the goal is forced. (4) reconstruction criteria
as §9.2. Report Jaccard(learned kept, greedy) and event/bend recall.

### 10.4 Claims and goal (2) (C)
Goal (1) claim after a G-b′ pass: "a near-lossless 40 % key subset exists (T6 greedy) and rule-based selection does not
find it (+4–5 %); the learned gate does (E_comp_C ≤ 1.03 ×, beats random on its own checkpoint, satisfies the
reconstruction criterion)" — learned key states, honestly stated, with the ρ* sweep as the operating-point analysis.
Goal (2): T7 does not change the plan (its goal-read loss was the missing goal, not missing landmarks); recovery still
hinges on a sharp prior over covering landmarks → G-hw on E_comp_C_hw as scheduled; the forced goal + a 40 % covering set
is the belief's state space.

### 10.5 Code (D)
1. `psubset --own-kept` on a v7.7 checkpoint (learned kept set from the compile, random ×5 at the same count, greedy
   10 batches, Jaccard with greedy) → G-b′ (2b); include in the E_comp_C probe queue.
2. `pmatch` note in the report: E_comp_A reference = "no goal in view" (survivor = first chunk); add the survivor identity
   to `pmatch` output so this cannot be misread again.
3. E_comp_C launch rule as §10.2 (rec_weight 0.5 vs `E_comp_C_rec02`), evaluated from T5 `greedy` and T6 `--greedy-sets`
   when C0 Chain frees the GPUs; otherwise launch at 0.5.

## 11. Round 7 (method review) — Fable, 2026-10-14
Frame: LIBERO(-Gen) init regions are 2 × 2 cm boxes, prompts are other demos of the same task, so the prompt's key poses
are a ±1 cm oracle for every configuration the test episode must reach; BPP reads the goal 72 % through absolute proprio
(D1). The P1–P4 reports are not in the repo yet; §11.3 says what they decide.

### 11.1 Which components earn their place on the reported benchmark (Q1)
| component | on LIBERO clean (fixed layout) | where it matters | verdict |
|---|---|---|---|
| proprio configuration gap γ (+ gap history ego_prev, no velocity) | the whole gain (+4.4; T7: the goal is 3–7 % of loss and all of the test gain) | everywhere a shared frame exists | keep; the LIBERO claim IS this |
| H′ goal group always in view | +101 % vs +76 % read at 2 ep, healthy geometry, zero cost | all | keep |
| visual relational gap + L_eq (+ M_c layers) | ≈ 0 expected on clean (objects are where the prompt says); cost +6–15 % step time, collapse risk until G-a | P2 (target displaced 4 cm), P3 (re-grasp from a new spot), UMI (placements differ, registration error) | keep in the model, SCOPE the claim: on LIBERO-clean report B1/B2 honestly (expected ≈ 0); its evidence is P2/P3 and UMI |
| key-pose noise | ≈ 0 or slightly negative on clean (G-a′ bound 1.03) | P2/P3, UMI | adopt only if G-a′ clean cost ≤ 3 %; mandatory for the UMI model (σ 5 cm) |
| soft top-k budget + L_rec | cannot raise success (count matters; ≤ 3 % loss after adaptation); risk ≤ 1 pt | goal (1) thesis, UMI infeasible segments, analysis (T5/T6: a near-lossless 40 % subset exists; rules miss it) | keep as the "full method" row; the SOTA row may be S2_nc if the budget costs > 1 pt |
| belief/window (posterior, prior, filter, window bias) + hard window | decorative on clean (H 2.2, success unaffected) | goal (2) and Chain order; only where the stage is NOT observable from the current frames (recurring states) | keep the prior as the stage classifier; make the temporal FILTER optional (§11.3); hard window decided by G-hw |
| CF hinge + hard-negative swap pass every 2nd step | S_hard = 8.5 ≫ margin → zero gradient; costs a second U-Net pass (≈ 15–20 % wall) | the unlock meter only | hinge OFF, swap pass every 8th step as the meter (§11.4) |
The relational path stays in the paper, but as the correction channel whose evidence is displacement (P2/P3) and UMI, not
as a LIBERO-clean contribution. Removing it would not change the LIBERO number (C0 had it dead at 68.6 %).

### 11.2 Is it one story? (Q2)
Yes, once stated with the roles T6/T7 revealed: *a behaviour prompt is a program of key configurations.* (A) **Count
keys**: a budgeted gate keeps the covering landmark set that regenerates the demonstration (L_rec) and the actions
(L_diff through the gates). (B) **Act on the gap**: the policy reads the configuration gap to the goal and to the current
landmark's successor — proprioceptive where a frame is shared (coarse, exact on LIBERO), relational-visual as the
object-anchored residual where it is not. (C) **Re-localise**: the current landmark is the prior's nearest landmark in
gap space (memoryless), optionally filtered over time. Cut already: scaffold, necessity loss, velocity token. Cut now: the
CF hinge; the temporal filter as default. Nothing to merge. **No v8.**
On γ as a liability on UMI: yes if used as the oracle it is on LIBERO. The UMI model (W4) must be trained where γ is
wrong by construction — UMI demos vary placements, so the relational path receives real gradient there without any
trick; plus key-pose noise σ 5 cm, the EE-frame gap and the table-tag registration. Making the relational path PRIMARY
now would restart the convergence story (it only became alive with L_eq this week) and cannot beat a ±1 cm oracle on
LIBERO; the cost is weeks, the benefit on the reported benchmark is nil. Primary-relational is the UMI configuration,
not the LIBERO one, and the paper says so.

### 11.3 Goal (2): mechanism (Q3)
Recovery from P1 (slip), P3 (drop) and P4 (reversal) needs the stage to be re-read from the current observation; on
LIBERO-Gen the stage IS observable (object on the table, gripper open, A already in B). A Markov policy with the goal in
view recovers for free; the one thing that can prevent it is a temporal belief that insists it is past the grasp
(monotone transition, back-jump ε = 0.05). So the belief machinery is a risk, not an asset, for P1/P3/P4; it is an asset
only for recurring/ambiguous states (Chain drawer-open twice; UMI). Decision: **test-time window source = prior
(memoryless) by default**, the filter an arm (`window_source=filter`), both evaluated on C0-full under P1–P4 now
(2 GPU-h); the paper keeps the filter if it wins on recurring states, otherwise reports it as an ablation. Simpler
mechanisms (stage classifier supervised by the hindsight posterior; nearest-key retrieval) are what the prior already is
once (i) the keys are a distinct covering set (compression) and (ii) it is sharp (hard window, G-hw) — the existing
components, correctly combined; no new module. Recovery-specific training data (resets to earlier keys) is impossible on
recorded LIBERO demos and unnecessary if the policy is Markov; key-pose noise is the proxy for P2. What P1–P4 decide: C0
≥ BPP on P1/P3/P4 → Markov recovery works, goal (2)'s claim rests on P2 (relational) + recurring states (filter); C0 < BPP
→ the filter is the cause (check `window_source=prior`), confirming the default above.

### 11.4 Recipe waste for the main runs (Q4)
* CF hinge: β_cf = 0 (S_hard ≫ margin, zero gradient); swap pass `cf_every=8` as the meter; fresh-compile cost falls
  from +7 % to +2 %. Applies to E_comp_C and the full-data runs (S2_nc is mid-run: leave it).
* Keep: flat start / mono / rate (0.1, gone by 0.4T, cheap), necessity meter (cheap), L_eq on odd steps, static_from_prompt,
  prior-window sampling (test-time match), τ schedules (harmless once q is sharp or flat).
* Watch, do not change now: `composer_tau_end` 0.25 with a diffuse q is a flat bias; if G-hw adopts the hard window, τ_end
  can stay.

### 11.5 Decision and risk (Q5)
**Keep v7.7; four modifications, no redesign:** M1 test-time window = prior by default, filter as an arm, decided by
P1–P4 on C0-full (eval flag; all runs); M2 CF hinge off + `cf_every=8` (E_comp_C, full-data); M3 relational path kept,
claim scoped to P2/P3 + UMI, B1/B2 reported honestly; key-pose noise by G-a′; M4 the paper's SOTA row = the better of S2_nc
and v7.7 at ρ 0.4 (within 1 pt → v7.7 is the headline, else both rows with v7.7 as "full method"). UMI (W4): gap frame
'ee', table-tag registration, noise σ 5 cm, the relational path trained by the data's own placement variation.
Risk to CVPR: direction is coherent; the risk is schedule. The LIBERO number exists (68.6, single seed, CI incl. 0 — the
paired 1000-episode eval must tighten it). The thesis rows depend on E_comp_C (G-b′, ≈ 1 day), E_comp_C_hw (G-hw, ≈ 2
days), P1–P4 (today) and Chain (today). Full-data runs must start by 10/16; UMI data collection must start in W3, not W4.
If E_comp_C fails G-b′ twice, the paper is "configuration-gap prompting + budgeted keys as analysis" — publishable,
weaker on goal (1); goal (2) then rests on P2 + Chain. Tell the user this plainly.
Code: eval flag `--window-source prior|filter` (+ P1–P4 on C0-full both ways); `beta_cf=0`, `cf_every=8` in the E_comp_C
and full-data configs; nothing else.
