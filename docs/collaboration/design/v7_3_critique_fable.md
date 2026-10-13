# K7 P1 collapse: critique of the diagnosis and of the v7.3 proposal (Fable, 2026-10-12)

Inputs: `results/K7_P1_smoke.md`, `K7_P1/logsum_{S2,S1}.json`, `evalsmoke_*.jsonl`, code @ e9d710f. Rule: deepen, no retreat.

## 1. What the logs say (beyond the report)
* `l_swap ≈ l_diff` from the first decile in which it is measured (S2 decile 2: 0.3223 vs 0.3218, H_q = 2.4, window
  entropy 2.38, i.e. the window was still nearly uniform over ~11 keys). The read was already irrelevant to the decoder
  BEFORE any compression pressure (beta_KL 0.05, lambda 0, prior-window 0 at that point). Collapse of q/p (deciles 5–6)
  is downstream of that.
* The hinge is "active" all run (`l_cf ≈ 0.1 l_diff` = exactly the margin) but its gradient is identically zero at the
  ignoring fixed point: if the decoder output does not depend on the read, ∂l_diff/∂θ = ∂l_swap/∂θ for every parameter,
  so ∇(l_diff − l_swap) = 0. The counterfactual term can amplify an existing sensitivity; it cannot create one.
* With the read ignored, q gets no gradient from L_diff; its only gradient is 0.05·KL(q‖sg p), so q follows p and p
  follows q (KL(sg q‖p)): a free two-body drift. DONE is the attractor because (i) it is one state with no ordinal
  competition, (ii) the cumulative link reaches it with all d_j ≪ 0 (one direction for the SetNet head), (iii) its read
  is a learned constant, so mass on DONE costs nothing. S2 kept keys at eval are chunks {0, 1} (log α 4.2, 2.1): the
  scorer keeps what the changepoint feature marks as salient (first chunk = max score by construction) and prunes the
  rest, because L_diff is indifferent to z and Adam turns the tiny λ-gradient into lr-speed drift. `kept/n` is a
  usefulness meter: 0.19 means "keys are useless to the decoder". S1 at 1.0 is the same drift arriving later
  (log α mean 2.4 → 0.48, threshold 0): a compression artefact, not a stage-1 property.
* Schedule compression is a co-cause, not the cause: β_KL started at step 260 and the hard phase at 1820, but the
  read was ignored before step 520. Whether BPP at 2600 steps also ignores its prompt is unknown (probe P-d below).
* Wrist `conf` 0.29 vs uniform 0.02: correspondences are weak but real; `m_mean` frozen because the prior collapsed
  (m feeds only the prior). `ego_fraction` wrist 0.02: D3 is right; `gate_logit` G_c never learned because its only
  gradient path is through the ignored read.

## 2. Verdict on D1–D3
* D1 (collapse to a null read): correct as the mechanism of the second phase; incomplete as a root cause. Root cause =
  the read is ignored from the start. Three reasons specific to our reader: (a) the read is a convex MIXTURE over keys
  weighted by a window that is noise early, so the decoder sees a blurred average of gaps to different configurations
  (BPP's decoder sees every chunk token sharply and selects by attention); (b) the path prompt → correlation → conv → pool
  → mixture → composer is deep and random at init, while the 10 current tokens are informative immediately; (c) the
  DONE read is a constant. (a) is the one I would fix structurally (window as an attention bias over the top-M key token
  sets, §3.2), not just by anchoring z.
* D2 (prompt redundant): half right. In Combination the goal (which of two identical bowls, which of 9 places) is NOT
  in the current frame at the start of the episode, so the prompt is necessary for the goal bits; but these bits affect
  L_diff only at low noise levels and early in the episode, i.e. late in training and on a minority of samples. The
  smoke never reached that regime. The negative (previous batch = other scene) is too easy only once the decoder reads;
  at the ignoring point no negative helps (zero gradient). P-a decides whether BPP itself reads the goal (§5).
* D3 (wrist split): correct. The identity transform is a member of the similarity family, so with the gripper (and
  held object) as a large zero-residual inlier set the robust fit converges to I. A learned per-cell logit cannot fix it
  when its gradient comes through an ignored read; the attached layer must be estimated from data (§3.4).
* Not a cause here, but the next attractor after F1: the hindsight leak (q selects the key whose action token matches
  the future actions; the decoder reads I_act = that action). Watch `agree` and the prior/posterior L_diff gap; the 30%
  prior-window sampling and KL are the mitigation. Prior-window sampling itself is not a cause (it started at 0.3T when
  the read was already ignored).

## 3. v7.3: what to keep, change, add
### 3.1 F1 flat start + monotone consistency — ACCEPT, with these forms
Let K = kept keys of the prompt, T = query episode length (hindsight), t = query time, k ∈ {1..K} the ordinal index,
K+1 = DONE. Flat-start target π_t(k) ∝ exp(−(k − ρ_t)² / 2σ²), ρ_t = 1 + (t/T)(K − 1), σ(progress) = max(1,
0.3K)·(1 − progress/0.4) + 0.5 for progress < 0.4, else none. Loss β_flat(progress)·KL(q ‖ π_t) + 0.5β_flat·KL(p ‖ π_t),
β_flat = 0.5 → 0 linear over [0, 0.4T]. Boundaries (F1a) follow from ρ_0 = 1 and the DONE rule below; no separate term.
Monotone consistency (F1b), same-episode pairs i<j in the batch (≈5 queries/episode exist): L_mono = mean relu(E_q[r](t_i)
− E_q[r](t_j)) + same for E_p; rate cap L_rate = mean relu(E_q[r](t_j) − E_q[r](t_i) − ((t_j − t_i)/20 + 1)); weights
0.1 each, constant, on clean demos only (EC/recovery data later excluded). DONE admissibility (F3): q(done) := 0 unless
t ≥ T − 20 (mask before softmax); p learns it through the KL. Novelty vs PACE: PACE aligns prompt and query demos with
DTW and supervises progress from that alignment; F1 uses only the query's own clock, is annealed to zero, and the key
boundaries remain decided by L_diff. Present it as a flat-start initialisation (HTK), not as a contribution.

### 3.2 Fix the ignoring, not only the collapse (new; this is the part F1–F3 miss)
(i) Window as attention bias, not as a blur. Keep the top-M = 6 key token sets (4 gap tokens + a_tok + p_tok each = 36
tokens) as separate composer inputs with an additive bias b_i = log w̃_i / τ_w on all tokens of key i (τ_w 1.0 → 0.25 on
[0.1T, 0.5T]); T_next likewise biased by w̃_next. The convex mixture stays only for the progress and ego tokens. Early
the composer sees the top-M gaps sharply and can select the useful one; late the window dominates. Still RGR.
(ii) DONE read = GapTok_K (last kept key) + a learned offset, not a constant; the "maintain the final configuration"
semantics is also right for the policy.
(iii) Prompt-necessity head: D(R) = MLP(mean of the key tokens after the composer's first layer) → BCE(true = 1,
swapped = 0); weight 0.1 from step 0, 50% of batches (the same batches as the CF pass). Its gradient reaches the reader
even when the decoder ignores the read; it makes R carry the goal bits so the decoder has something to discover.
(iv) Scaffold (recommended for stage 2): 4 "generic read" tokens from a 1-layer cross-attention of the 10 current tokens
over ALL key summaries s_i + E[r_i] (no window), appended to the composer input with token dropout p_drop 0 → 1 over
[0.2T, 0.6T] and absent at inference. Gives the decoder the goal bits through a wide path while the gap path matures.
(v) Adaptive curriculum: the compression ramps (β_KL, λ, prior-window) start at max(0.1T, t_use), t_use = first step
with EMA_200[(l_swap − l_diff)/l_diff] > 0.05 (hard negatives); if t_use has not occurred by 0.4T start anyway and flag
the run. Never judge a compressed-schedule smoke again: smoke = first 3000 steps of the REAL schedule, compared with a
BPP run at the same step.

### 3.3 F2 hard negatives — ACCEPT, with a data-driven grouping and a per-task cache
Grouping: mean agentview first-frame CLIP CLS per training task (frozen CLIP, offline); negatives of task τ = the 3
nearest tasks (cosine) = "same scene, different goal" (Combination: same layout, other target; Chain: same scene, other
order). Verify once against the task names/BDDL (expect ≥ 80% share the init layout). Mixture: 70% hard, 30% random
other scene (keeps the easy contrast alive). Cache: per task the last compiled prompt (detached: coarse/fine features,
tokens, z, ranks; ≈ 10 MB per task, 164 tasks ≈ 1.6 GB on GPU or CPU), refreshed whenever the task is the batch prompt;
the swap read uses the cached hard-negative prompt and the swapped prompt's own posterior (as now).
CF hinge: per-sample, L_cf = mean_b ω_b relu(ℓ_b(true) + 0.1 sg ℓ_b(true) − ℓ_b(swap)), ω_b = 2 if t_b/T_b < 0.5 else 1,
β_cf = 0.2 (ramp [0.1T, 0.3T]). It stays a regulariser; (iii) is what bootstraps.

### 3.4 F4 three-layer motion model — ACCEPT, with the attached layer estimated from data
Per camera c, static-cell map M_c(b): EMA buffer (momentum 0.99) of the batch/key mean of 1[|Δ(b)| < δ], δ = 0.08
(≈ 0.3 cell), initialised at 0.5; not gradient-learned. r_att(b) = M_c(b)·σ((δ − |Δ(b)|)/0.03); ego fit weights
w0 = conf·mutual·(1 − r_att); IRLS as now; r_ego = (1 − r_att)·w_IRLS/w0 (clamped), r_ind = 1 − r_att − r_ego. Channels
added: r_att, r_ego, r_ind (gap map 526 ch); energies e_att = Σ r_att|Δ|², e_ego = Σ r_ego|Δ_ego|², e_obj = Σ r_ind|Δ −
Δ_ego|². Drop the learned G_c (or keep as a residual logit on M_c). Expected: wrist M_c → gripper mask (bottom-centre
cells), agentview M_c → ~1 everywhere so θ ≈ I by Tikhonov. Unit test: synthetic wrist scene (bottom rows static,
background translating one cell) → θ recovers the translation, r_att high on the bottom rows, e_ego ≫ e_att.
Secondary for the collapse; include in v7.3 because P-c will confirm D3 and the paper story needs the wrist split.

### 3.5 Stage 1 (Q4)
Nothing structural. kept = 1.0 is the compression artefact above (log α mean 0.48, threshold 0). Apply F1, (ii), (iii),
(v) and the hard negatives to S1 as well (its reader already is the wide path). Kill criteria for both stages at 0.5T
of the REAL schedule: S = EMA[(l_swap − l_diff)/l_diff] > 0.05; kept/n ∈ [0.2, 0.6]; H_q > 0.3 nats; agree ∈ [0.5, 0.95];
transition p(+1 per cycle) > 0.05; VOC_prior > 0.5 on training episodes (from the logged q/p argmax vs t).

## 4. Probes (Q5): what confirms or refutes
* P-a (BPP R1 final, 200 train batches, four prompt conditions, split early t/T < 0.4 vs late): prompt NECESSARY if
  Δ(other scene) ≥ 20% and Δ(same scene, other goal) ≥ 5% on early queries, with Δ(same task, other demo) ≤ 2%
  (BPP reads the goal, not the demo). If Δ(same scene, other goal) < 2% for BPP too, the goal is inferable from the
  current frames (e.g. task-specific init states) and D2 holds in the strong sense: then no reader will be read on
  Combination clean, and the claims must rest on tempo / recovery / UMI where reading is forced; decide before P2.
* P-b (S2 and S1 smoke ckpt, forced one-hot window over each kept key + DONE, 200 batches): max−min of L_diff across
  forced windows / mean < 1% confirms the ignoring mechanism (expected). Rerun after v7.3 at 3000 real-schedule steps:
  expect > 3% spread and the true-key window at the minimum for early queries.
* P-c (wrist IRLS weight maps averaged over 200 batches): mass concentrated on the bottom-centre cells confirms D3.
* P-d (new, 1 GPU-h): BPP trained 2600 steps with the same compression, then P-a's conditions. If Δ(other scene) < 2%
  there too, compression is confirmed as a co-cause and 3.2(v) is mandatory; if BPP already reads at 2600 steps, our
  reader path is the problem and 3.2(i)–(iv) are mandatory. Either way run both.
* P-e (cheap, from the existing logs): correlate kept/n with l_swap − l_diff over deciles in the next run; the gate
  must stop pruning once S > 0.

## 5. After P1b (Fable, 2026-10-13): soft-argmax contraction, CF weighting, Phase 1c read-outs
Source: `results/K7_P1b_probes.md` @ 19b0b56.

(1) Contraction diagnosis: agreed. μ(b) = Σ_a p_kc[b,a] x_a with p = peak mass m at the true cell + diffuse rest gives
μ ≈ m·x_true + (1−m)·x̄ (x̄ ≈ 0): on a static camera Δ(b) = (m−1)·x_b, i.e. a spurious similarity with scale ≈ m < 1
(agentview 0.925) and a field that "converges" to the centre everywhere (the wrist overlays). It is a bias of the
estimator, independent of Tikhonov, and it also feeds r_att/|Δ| (not the hard-argmax `still`, which is unaffected).
Fix: LOCAL soft-argmax — μ(b) = Σ_{a ∈ N3(a*)} p[b,a] x_a / Σ_{a ∈ N3(a*)} p[b,a], a* = argmax_a p[b,a], N3 = 3×3
neighbourhood clipped at the grid border; gradient through p inside the window; same window on the fine grid. Prefer
this over temperature sharpening alone (sharpening reduces the bias only asymptotically and starves the gradient) and
over hard argmax + parabolic refinement (no gradient to p outside the refinement). Keep conf = max p and mutual as
they are, and ADD the local mass m_loc(b) = Σ_{N3} p[b,a] as a gap-map channel and as a factor of the ego-fit weight
(w_pre = conf·mutual·m_loc·σ(G)): a bimodal map (two identical bowls) then gives a committed location with low m_loc
rather than a mid-point blur. Config `local_argmax=True`; v7.2 path = ablation. Test as proposed (diffuse p with the
peak on the identity correspondence: |θ − I|∞ < 0.02, mean |Δ| < 0.05; the old estimator gives scale ≈ m). Re-run P-c
afterwards (P-c'): expect agentview scale 1 ± 0.02 and a non-converging wrist field; if the wrist field is still large,
THAT is poor association and the temperature/feature projection is the next lever.

(2) What P1b changes beyond the fix:
* CF weighting points the wrong way for same-scene negatives. 163/164 neighbour pairs share the pick location and differ
  in the place target, so the expert actions are identical in the approach phase: the hinge on early queries demands
  ℓ_swap ≥ ℓ_true + 10% where the correct prediction is the same under both prompts — a (small, β_cf·m) but systematic
  pressure to act worse when the prompt differs in a way that does not matter yet. BPP's own sensitivity: early +26%,
  late +504%, low-t +45% vs high-t +13.5%. Proposal: ω_b = 1 + 1[t/T ≥ 0.4] + 1[diffusion t < 10 of 50] (max 3) for
  same-scene negatives, ω_b = 1 for other-scene negatives; margin m_b = 0.1·sg ℓ_b for t/T ≥ 0.4, m_b = 0 for early
  same-scene samples (the hinge then only forbids the swapped prompt from being BETTER, which is always legitimate).
  On CF steps draw the diffusion timesteps for half the batch from t < 10 (same timesteps in both passes); the true
  L_diff keeps its usual estimator on non-CF steps, so the importance shift is mild and symmetric.
* S for the unlock should be measured where the goal is readable: S_low = EMA of (ℓ_swap − ℓ_true)/ℓ_true over
  low-t samples (all phases; BPP reference at convergence +45% early, +720% late), threshold 0.05 unchanged; log S_all
  as before. Both are gap-path-only after H2.
* P-a "same task, other demo" ≈ 0 for BPP is the invariance a key reader must keep: add it to the eval and to the
  smoke read-out (|Δ| < 2%), and keep the different-task key swap as the sensitivity metric.
* P-b: agreed that the spread measured the ordinal/progress/ego channel. P-b' as proposed (probe_mix_window holds
  prog and ego at their true-window values; the forced window drives only the bias/DONE group) measures content +
  intent reading; the primary criterion remains P-a style Δ on the checkpoint, P-b' is secondary.
* Nothing else in v7.3 changes: F1/F3 (DONE = 100% of posteriors in v7.2) and F4 (46% wrist weight on the gripper)
  are confirmed as targets; the scheduler/warm-up finding is a protocol fact (next bullet).

(3) Phase 1c read-outs after P-d. All 2600-step smokes sat inside LR warm-up (≤ 45% of peak); the ws6 2-epoch smoke
(≈ 2950 steps, warm-up ≈ 960) is past it, and the unlock floor 0.1T ≈ 1900 steps is too. But BPP at matched steps is
the only calibration we have, so: (a) run the paired BPP 2-epoch smoke (runbook `bpp_smoke --stop-after-epoch 2`) and
P-a on both checkpoints; the v7.3 criterion is RELATIVE: Δ_v7.3(same scene, late, low-t) ≥ 0.5 × Δ_BPP(same scene,
late, low-t), and |Δ(same task, other demo)| < 2%; (b) if Δ_BPP(same scene, late, low-t) < 2% at 2950 steps, the smoke
cannot judge the reader — extend both to 4 epochs before any decision (cost ≈ 2 × 1.1 h at ws6); (c) keep from the
spec: nec_acc_hard > 0.6 (running mean), rank_phase_corr_p > 0.5, H_q > 0.3, p(DONE) < 0.1 for t < T − 20; (d) add:
`static_map` wrist rows 5–6 > 0.7 and agentview mean > 0.8; agentview θ scale within 1 ± 0.02 once local_argmax is in
(0.93 before); ego_fraction wrist > agentview; `hard_used` ≈ 0.7; S_low rising; (e) do not read S_all < 0.05 at
0.15T as a failure if (a) shows BPP itself is weak there.
