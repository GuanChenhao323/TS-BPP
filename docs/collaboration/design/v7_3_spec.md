# KSP v7.3 — spec delta over v7.2 (Opus, 2026-10-12; user-approved direction)

Why: K7 P1 smoke (`results/K7_P1_smoke.md`) — the read was ignored from the first measured decile (l_swap = l_diff
while the window was still uniform), then prior/posterior collapsed to an episode-constant DONE, the gate pruned keys
the decoder did not use, and the wrist ego/object split was degenerate. Diagnosis: `v7_3_critique_fable.md`.
Rule (user): deepen the method, never fall back. Everything not listed here is v7.2 (`v7_2_FINAL_spec.md`).

## 1. Reader: make the read usable before asking it to be selective
(i) **Window as attention bias** (stage 2, `reader_bias`). Composer queries (= cond, 24 tokens, width unchanged 18432):
10 current, 4 act-read slots, 4 next-read slots, progress, ego, 4 scaffold. Composer memory: the top-M = 6 selected keys,
each a group [4 gap tokens, a_tok, p_tok] + ordinal embedding E[r_i] + slot embedding, plus one DONE group. Additive
attention bias with weights renormalised over selected keys + DONE: act slots → log w̃_i/τ_w, next slots → log w̃next_i/τ_w
(slots see only key groups and themselves), current/progress/ego/scaffold rows → log((w̃_i + w̃next_i)/2)/τ_w, memory
rows unbiased. τ_w: 1 on [0, 0.1T), linear to 0.25 at 0.5T. The last kept key is always selected (goal configuration).
Ablation B14 = v7.2 convex mixture.
(ii) **DONE read = last kept key + learned offset** (gap tokens and a/p tokens of the last kept key + offsets, ordinal
embedding K+1); stage 1: the last key's [s, a, p] columns + offsets. Ablation B20 (with F3 off).
(iii) **Prompt-necessity head**: D = MLP(mean of the key-memory rows after composer layer 1) (stage 1: mean read token);
L_nec = ½[BCE(D(true), 1) + BCE(D(swap), 0)], weight 0.1 from step 0 on every CF step. Ablation B18.
(iv) **Scaffold** (stage 2): 4 latents + mean current token cross-attend (1 layer) to ALL kept summaries s_i + E[r_i];
per-sample dropout to learned null tokens p_drop 0 → 1 over [0.2T, 0.6T]; inference = null tokens. Ablation B15.
(v) **Adaptive curriculum**: S = EMA_200[(l_swap − l_diff)/l_diff] (all-reduced; CF on every 2nd step, deterministic).
Unlock u = first progress with S > 0.05 (floor 0.1T; deadline 0.4T, then forced and logged). Compression ramps
(reverse KL, λ, prior-window) run on progress − (u − 0.1T) and are 0 before u. The forward KL KL(sg q‖p) (prior
learning) keeps its v7.2 ramp [0.1T, 0.4T] (Opus deviation from the critique: the prior should learn early; only what
pressures q/z is delayed). Ablation B19.

## 2. Progress variable: identifiable without labels
F1 **flat start** (HTK-style initialisation; query episode's own clock only, no cross-demo alignment): π_t(k) ∝
exp(−(k − ρ_t)²/2σ²) over kept ordinal indices + DONE, ρ_t = 1 + (t/T)(K − 1), σ = max(1, 0.3K)(1 − progress/0.4) + 0.5;
loss β_flat[KL(q‖π_t) + 0.5 KL(p‖π_t)], β_flat 0.5 → 0 linear on [0, 0.4T]. **Monotone + rate cap** on same-episode
query pairs (≈5 per episode per batch): L_mono = mean relu(E[r](t_i) − E[r](t_j)), L_rate = mean relu(E[r](t_j) −
E[r](t_i) − ((t_j − t_i)/20 + 1)), for q and p, weights 0.1. Clean demos only (EC data later excluded). Ablation B16.
F3 **DONE admissible only in the query episode's last chunk** (t ≥ T − 20; posterior mask; the prior learns it via KL).
Data: `ksp7_query` now carries T (logical episode length).

## 3. Counterfactual with real negatives
F2: per-task cache of the last compiled prompt (detached; GPU; ≈4–10 MB/task). Swap prompt: with prob 0.7 a cached
**same-scene / other-goal** neighbour (`tools/ksp7/hard_negatives.py`: frozen-CLIP CLS of the agentview first frame,
mean over 5 demos, 3 cosine nearest tasks; names only for verification), else a random other cached task. Per-sample
hinge L_cf = Σ_b ω_b relu(ℓ_b + 0.1 sg ℓ_b − ℓ_b^swap)/Σ ω_b, ω_b = 2 for t/T < 0.5; β_cf 0 → 0.2 on [0.1T, 0.3T].
Ablation B21 = random negatives only.

## 4. Three-layer motion model (F4)
Per camera a static-cell map M_c (buffer, EMA 0.99 of 1[|Δ| < 0.08], init 0.5; not gradient-learned). r_att = M_c·σ((0.08 −
|Δ|)/0.03); association weights normalised to mean 1 BEFORE removing attached cells (P1 finding: raw weights of total
mass ~1 let the Tikhonov term pin θ to identity), w0 = w·(1 − r_att), IRLS with λ_rel = 2 (cells); r_ego = (1 − r_att)·ρ
(ρ = robust weight), r_ind = 1 − r_att − r_ego; fine level uses the coarse θ with its own Cauchy weights and the
nearest-upsampled M_c. Gap map +3 channels (warped r_att, r_ego, r_ind) = 526; energies e_att, e_ego, e_obj
(confidence-weighted). Expected: wrist M_c → gripper/held-object mask, agentview M_c → ≈1 (θ ≈ I). Ablation B17.

## 5. Smoke protocol and kill criteria
No more compressed-schedule smokes for judging signals: `--stop-after-epoch 2` on the REAL schedule (Combination ws6 ≈
2950 steps ≈ 0.15T), paired with BPP R1 config stopped at the same epoch (probe P-a/P-b on both). Read-out at 0.15T:
S > 0.05 or rising; nec_acc > 0.6; rank_phase_corr > 0.5; H_q > 0.3; no DONE mass before the last chunk.
Full-run criteria at 0.5T (Fable): S > 0.05; kept/n ∈ [0.2, 0.6]; H_q > 0.3 nats; agree ∈ [0.5, 0.95]; transition
p(+1) > 0.05; VOC_prior > 0.5 on training episodes. A miss → diagnose and revise (no fallback).

## 6. Variants
S1, S2 (both with all v7.3 parts that apply); B1–B13 as v7.2; new B14 mixture read, B15 scaffold off, B16 flat-start off,
B17 two-layer split, B18 necessity off, B19 adaptive off, B20 constant DONE (+F3 off), B21 random negatives.

## 7. Paper framing
Contributions stay: latent key programs (what to keep, where am I) learned from the action loss; relational gap reading
with an explicit three-layer motion model (attached / ego / independent — the eye-in-hand answer to "the held object moves
with the gripper"). The flat start, scaffold and adaptive curriculum are training devices (reported in the method's
training section and ablated), not claims. Novelty vs PACE unchanged: no cross-demo alignment, no boundary heuristics.

## 8. Code-review deltas (`review_v7_3_code_fable.md`, all applied 2026-10-12)
* H1: the composer disables the native MHA fast path locally (eval + no-grad cast the float bias to bool). Test:
  eval == train output at a spread window.
* H2: the swap read reuses the true read's scaffold tokens (detached) and key-memory rows cannot attend to the
  scaffold rows, so S, the hinge and the necessity head measure the gap path only.
* M1: the true and swap reads share the step's random window draws (prior-window sampling, ±1 jitter).
* M2: logs `l_diff_pw` / `l_diff_qw` (hindsight-leak meter, kill if (pw − qw)/qw ≥ 0.1 at 0.5T), `rank_phase_corr_p`.
  Spare lever if the leak appears: a_tok dropout 0.5 inside key groups (not implemented yet).
* M3: the M_c statistic uses the hard (argmax) correspondence; fine-level δ scaled by grid/grid_fine.
* M4: the per-task bank keeps only swap-relevant fields, coarse/fine/s1sp in bf16; `bank_mb` logged.
* M5: gate β anneal and hard phase run on the compression clock (progress − shift); hard phase at the latest 0.85T.
* L1: per-rank seeded RNG for negatives; L2/L3: `nec_acc_hard` / `nec_acc_rand`, `hard_used` logged, preparation
  fails without `--hard-negatives` (except B21 / `--allow-random-negatives`). L5 kept as is (DDP needs every rank to
  take the CF branch on the same steps; the same-task fallback only occurs on the first steps).

## 9. v7.3.1 (2026-10-13, after P1b; critique §5) — behind flags, applied from the next run
* **Local soft-argmax** (`local_argmax=True`): association position = soft-argmax in the 3×3 neighbourhood of the argmax
  (renormalised). Removes the contraction bias of the global soft-argmax (P1b: agentview θ scale 0.925, converging wrist
  field). Local mass m_loc multiplies the ego-fit weights and is a gap channel (527 channels).
* **CF weighting where the goal is readable** (P1b: BPP's prompt effect early +26 % vs late +504 %, low-t +45 % vs high-t
  +13.5 %; 163/164 same-scene neighbours share the pick and differ only in the place target). Same-scene negatives:
  ω = 1 + 1[t/T ≥ 0.4] + 1[diffusion t < 0.2 T_diff] (max 3), margin 0.1·sg ℓ only for t/T ≥ 0.4 (early: margin 0, the
  hinge only forbids the swap from being better). Random negatives: ω = 1, margin everywhere. On CF steps half of the
  samples draw a low diffusion timestep (both passes share them).
* **Unlock on S_low**: the adaptive curriculum uses the swap gap on low-noise samples (`swap_ratio_low`); `swap_ratio`
  (all samples) is still logged.
* Diagnostics: `probe_mix_window` holds the progress / ego mixture fixed for P-b'. Invariance read-out: same task / other
  demo |Δ| < 2 % (BPP R1: 0.03 %).
