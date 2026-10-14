# Design v5 FINAL (Fable, 2026-10-12): Key-Belief Prompting — action-sufficient keys + rate-free progress in key space

Status: FINAL after PACE (arXiv 2610.07917, ZJU, 2026-10-06) and the independent AC re-review of v4. Supersedes v4 where
they differ; everything not mentioned here is unchanged from v4 (`v4_FINAL_key_state_prompting.md`) and the v4 code review
fixes S1/S2/S4/S9 still apply. Opus implements this verbatim; nothing has been trained yet.

## 0. Decisions on the AC recommendations

| AC recommendation | decision | note |
|---|---|---|
| cut detail tokens + symmetric reader | ACCEPT (R = 0 default) | code stays as an optional ablation flag; not in any reported run unless time remains |
| cut B2 detours, Tier 2 | ACCEPT | "approach path is redundant" is claimed only on real UMI data (natural path variation) |
| cut feasibility claim from LIBERO | ACCEPT | mask stays in code and in the real-robot protocol (UMI data hygiene); not a LIBERO result |
| pose dropout not a contribution | ACCEPT | keep on (implementation detail) |
| key-belief bias + synthetic beliefs + forward filter | ACCEPT with modifications (§2) | belief defined over chunks through soft ranks; label-free alignment = gripper anchors + arc length; corruption as an INPUT, never a target |
| new matched-K controls (arc-length-K, changepoint-K, Perceiver-K) | ACCEPT | arc-length-K and changepoint-K are keep methods (cheap); Perceiver-K only if time (W3) |
| crossover figure, aliasing set, >= 500 paired episodes, 3 seeds, fair tempo baseline | ACCEPT | aliasing set = natural stove subgroup + injected P4 + optional round-trip variant (stretch) |
| start UMI collection now | ACCEPT (user) | real robot needs an aliasing task and injected regressions (§6) |

Is this still a major A/B redesign? Yes in function, light in parameters by design. (a) changes WHAT the prompt is: a dense
time-indexed snapshot sequence becomes a sparse sequence of action-sufficient keys in ordinal time (which tokens exist and
what their time coordinate means). (b) changes HOW it is read: BPP's stateless flat lookup becomes a stateful key-belief
reader (prior-free likelihood pass + forward filter over keys + belief-biased reading), i.e. the reader carries progress
as a discrete rate-free variable. Being exactly BPP at step 0 is what makes 5 weeks and clean ablations possible. If the
user wants representational mass, `detail_tokens > 0` is available as an ablation, not as a claim.

## 1. Insight, title, headline

Insight (one sentence): A behavior prompt should be compiled into its action-sufficient key states so that progress
becomes a rate-free position among keys — advanced by history and corrected by state — which frees the policy from the
demonstrator's path and rhythm and lets it re-localize after failure.

Title: "Count Keys, Not Seconds: Action-Sufficient Keys and Key-Space Progress for Behavior Prompting"
(alt. "Progress Is a Key, Not a Time").

Headline claim: compiling a behavior prompt into action-sufficient keys makes progress a discrete, rate-free variable;
a key belief advanced by history and corrected by state resolves both aliasing (where state-only readers fail) and
regression after failure (where history-trusting readers fail), with <= 30% of the prompt tokens and tempo invariance.

Positioning vs PACE (ZJU): PACE supervises attention with heuristic action-change boundaries + DTW and resolves aliasing
with a fast-weight memory over 1 Hz chunks; it never tests tempo, token efficiency, prompt surgery, infeasible prompts
or failure-injected regression. We learn what to keep from the action loss, measure time in keys, and make the
history/state trade-off explicit and testable (crossover). PACE's own limitations ask for end-to-end boundary discovery
and adaptive temporal resolution. Cite as concurrent; report their numbers in a grey "reported, different protocol" block
(their BPP 88.9/79.1 vs our R0 86.8/78.4; 10 rollouts/task); compare relative gains over own BPP. Also cite Ni et al.
(NeurIPS'26 "PACE", progress-gap failure detection): they detect failure from a committed-vs-realized progress gap; we do
not detect, we re-localize by letting state evidence override history inside the compiled prompt.

Figures: Fig. 1 crossover: rows {clean, regression P1–P4 at controlled progress, aliasing set} x cols {BPP/M1, KSP state-only
(w=0), history-trusting (no corruption, eps=0), KSP+belief}; success, wrong-stage rate (PACE taxonomy), re-localization
accuracy, time-to-relocalize. Fig. 2 tempo sweep 0.25x–4x + long pauses + human rhythm; key-space vs chunk-space belief;
fair BPP (prompt resampled to <= 50 chunks). Fig. 3 R-D: learned gate vs uniform / random / gripper / arc-length /
changepoint / BPP-attention top-K (/ Perceiver-K). Fig. 4 method.

## 2. Method (final component list)

KEEP (from v4): 1 Hz chunk tokens with BPP pooling; PE-free scorer; hard-concrete gate with per-key price lambda * sum pi;
soft ordinal rank PE (integer in the hard phase); float memory bias log z; sinks; BPP 6-layer decoder; unchanged (c);
B1 time-warp (for all variants); self-pairing exclusion; pose dropout; warm start; schedules (lambda ramp 0.1T–0.4T,
beta 2/3 -> 1/3 on 0.4T–0.7T, hard gates with log-sigmoid surrogate on 0.7T–T; v4-review fix S4).
CUT: detail tokens, symmetric reader (R = 0), B2, Tier 2 claim, feasibility claim on LIBERO.
NEW: key belief (training input + inference filter) — §2.1–2.4.

### 2.1 Belief as a rank-space kernel (defined over chunks, works with soft and hard gates)
Ranks r_i = sum_{j<=i} z_j (soft in training, integer at inference) already exist. A belief centre is a rank value rho*.
Kernel over chunks: g_i = exp(-(r_i - rho*)^2 / (2 sigma^2)), sigma = 0.75 (in keys); log g_i in (-inf, 0].
Injected bias per decoder layer l (added to the existing float memory_key_padding_mask, chunk columns only, sinks 0):
    bias_l(i) = log(clamp(z_i, eps)) + w_l * clamp(log g_i, min = -3, max = 0)
w_l: one learnable scalar per decoder layer (6), init 0 -> step 0 == KSP == BPP. Because the kernel is unnormalised, the
centre always has bias 0 and far keys at most -3 w_l: the belief is a soft prior, never a mask. Dropped chunks keep -13.8.
Implementation: the decoder already receives one (B, L_mem) float mask; to make it per layer, pass a list of 6 masks or
expand `TransformerDecoderWithAttn.forward` to accept `memory_key_padding_mask` as (layers, B, L_mem). Chunk->column map
is `chunk_index` (R = 0 => one column per chunk).

### 2.2 Label-free alignment for synthetic training beliefs (no simulator predicates, no model outputs)
Precompute per episode D (offline, once; for warped prompts recompute from the warped actions and `frames`):
    anchors a_1 < ... < a_m : steps where the raw gripper command changes sign; a_0 = 0, a_{m+1} = T
    arc length s(t) = sum_{tau < t} || dpos_tau || (raw position deltas; pauses add 0, warps preserve it)
For a query at step t of episode B (segment j: a_j <= t < a_{j+1}, in-segment fraction f = (s_B(t) - s_B(a_j)) /
max(s_B(a_{j+1}) - s_B(a_j), eps)) and prompt A:
    if m_A == m_B: t* = step of A in segment j with in-segment arc-length fraction f
    else:          t* = step of A with global arc-length fraction s_B(t)/s_B(T)
    c* = chunk of A containing t* (warped prompt: the chunk whose source frame covers t*);  rho* = r_{c*}
EC episodes: anchors are counted on the realised history (a forced open and a regrasp add anchors, so m_B != m_A and the
global fallback puts rho* ahead of the true state) — the history-vs-state conflict arises label-free. Do not use
`next_unsatisfied_stage` or any predicate for training beliefs; they are analysis only.
Corruption mix (per sample, fixed throughout training): 40% clean rho*; 30% flat (g = 1 for all chunks, i.e. no belief);
15% stale rho* - d; 15% ahead rho* + d, d ~ U{1, 2} (rank units). Belief is an INPUT; the loss is unchanged
(diffusion + lambda sum pi). The model learns to use an informative belief and to let the current observation override a
wrong one.

### 2.3 Inference: forward filter over kept keys, prior-free likelihood
Kept keys k = 1..K in prompt order (columns of kept chunks; ranks 1..K). State b_t in Delta^K, b_0 = e_1.
Each control cycle (every 12 env steps):
 1. q0_t = K-way readout (v4 §b.4: last-layer cross-attention, mean over heads and the 10 query rows, sinks excluded)
    from a PRIOR-FREE decoder pass (all w_l forced to 0); floor 1e-3 and renormalise. ViT features are reused; cost =
    one extra 6-layer decoder pass over <= 4 + K tokens (negligible).
 2. predict: b_bar = A^T b_{t-1}; A(k -> k) = p_s, A(k -> k+1) = p_1, A(k -> k+2) = p_2, A(k -> k' < k) = eps/(k-1)
    spread uniformly over earlier keys; rows renormalised at the boundary.
 3. update: b_t propto b_bar * q0_t^kappa.
 4. inject: bias_l(i) = log z_i + w_l * clamp(log(b_t(k(i)) / max_k b_t), -3, 0) for kept columns; run the real decoder
    pass; diffuse; execute 12.
Defaults: p_s = 0.6, p_1 = 0.3, p_2 = 0.05, eps = 0.05, kappa = 1, sigma = 0.75. Tune (eps, kappa) in {0, 0.05, 0.2} x
{0.5, 1, 2} on training-task rollouts only. Log b_t, q0_t, argmax per step. No FSM, no thresholds, no stop.
Free inference-time ablations: w = 0 (state-only KSP); kappa = 0 (history only, drifts); eps = 0 (monotone, no regression
allowed); belief over 1 Hz chunks on the dense model M1 (chunk-space A advances per control cycle, hence tempo-dependent).

### 2.4 Training-time cost and schedule
Belief injection starts at step 0 (w init 0). Synthetic rho* needs s(t) and anchors of the query episode and of the
prompt: precomputed arrays, O(1) per sample (ksp_batching adds `belief_rho` per query; for warped prompts compute c*
through `frames`). No recursion in training (BPP samples single timesteps). The history-trusting ablation variant is
trained with 100% clean beliefs (no corruption) and run with eps = 0.

## 3. Unit tests (step-0 equivalence and belief semantics)
1. Gates open, w_l = 0, R = 0, eval mode: global_cond == native BPP (< 1e-4); with the real warm start (log alpha = +4)
   also < 1e-4 (z_det = 1 exactly).
2. w_l = 0: output independent of the belief (any rho*, any corruption) (< 1e-6).
3. Kernel: rho* = r_{c*} gives bias 0 at c*; chunk at rank distance 3 gives clamp(-8, -3) = -3; flat corruption gives
   all-zero kernel bias.
4. Alignment: identity prompt (A == B, test only) gives c* = current chunk for every t; speed-2x warped A gives the same
   c* source frame (+-1 chunk); anchor-count mismatch falls back to the global arc-length rule; EC episode with a forced
   open yields rho* >= the clean alignment of the same time.
5. Filter: kappa = 0 -> b_t = (A^T)^t b_0; eps = 0 -> b_t monotone in expectation; uniform q0 -> b_t = A^T b_{t-1};
   one-hot q0 on key 1 while b_{t-1} = e_3 and eps > 0 -> b_t mass moves back (regression allowed).
6. Prior-free pass with w = 0 equals the KSP forward (cache consistency test extended).
7. Belief bias never changes columns of dropped chunks (-13.8 stays).

## 4. Experiments, gates, fallbacks (training <= ~95 wall hours on 6 GPUs)
W1 (no training, author ckpt R0): E0.1 taxonomy; pruning curves (uniform, random, gripper, arc-length-K, changepoint-K,
BPP-attention top-K; K in {10..100}%); q0 re-localization accuracy vs predicates on clean rollouts and after P1/P3
injections (GO for belief training: >= 60% clean; drop after injection measurable); out-of-range tempo with the fair
baseline (resample > 50 chunks); unit tests; UMI pilot infeasibility statistics (user).
W2: M0, M1, A1 x 3 lambda (both suites). Kill (A1): kept <= 35% at some lambda with clean >= M1 - 1; event recall >= 0.8
(+-1 s); MI(keep,event) >> MI(keep,index); learned gate >= best matched-K heuristic + 3. Training-free belief filter on A1
(w not trained, filter only): GO for K1 if filter re-localization after P1/P3 >= q0 + 10 pts.
W3: K1 = A1 + belief (both suites; Combination with EC P1/P3 on training tasks + Chain stove subgroup); history-trusting
variant (clean beliefs, eps = 0); M1 + chunk-space belief; controls at matched K (uniform, random, gripper, arc-length,
changepoint; Perceiver-K if time); A1-absPE, A1-ratio. GO (K1): regression rows RSR >= A1 + 10 or re-localization >= +20,
clean not below A1 - 1.
W4: crossover figure (>= 500 paired episodes per suite, 3 seeds for M1/A1/K1, Wilson CIs); tempo sweep; prompt surgery;
real robot (user): 2–3 UMI tasks incl. one aliasing task (e.g. cup A -> home -> cup B) and human-injected regressions,
>= 20 trials per condition, infeasible human prompts.
W5: writing.
Fallbacks: belief NO-GO at W2 or W3 -> submit the A1 story (learned keys, ordinal time, R-D, tempo invariance, recovery
readout) with PACE positioned as complementary; A1 NO-GO -> v2/M1 data story (not highlight-level).

## 5. Odds and main risk (plain)
P(accept) ~ 30–40% with real-robot results and a working belief; ~20–25% if the belief shows no crossover (A1 story);
P(highlight) ~ 5%. Main risk: LIBERO-Gen is nearly Markov, so the aliasing row may have no teeth and the belief may give
no measurable gain in simulation; mitigations are the stove subgroup, injected P4 regressions at controlled progress, the
real-robot aliasing task, and (stretch) a round-trip LIBERO-Gen variant generated with the datagen planner. Second risk:
q0 readout quality (BPP attention can be diffuse); gated at W1. Third: time — belief code (~300 lines + tests) must land
in W2 while A1 trains.
