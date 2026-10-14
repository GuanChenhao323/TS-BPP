# v7.1-B proposal (Fable, 2026-10-12): the Relational Gap Reader — association, distinction, satisfaction

Status: PROPOSAL for discussion (not final; no code edits). Replaces v7 §2.3 (the generic cross-attention decoder). A (v7
§2.1–2.2: event frames, spatial token sets, gate, ordinal rank, hindsight posterior) is kept; the posterior and the prior
are now computed FROM the relational reader. (c) diffusion U-Net kept; cond width changes (§2.6).

## 0. What the user asked for, in one line
The reader must explicitly compute, for each key, (1) ASSOCIATION — where each element of the key configuration is in
the current view, (2) DISTINCTION — what still differs between now and the key, and (3) from that, how far each key is
from being satisfied; the action head then acts on the gap to the next key. No generic "attend to the prompt".

Revised one-sentence insight (whole method): Count keys, not seconds; act on the gap to the next key — a behavior
prompt is compiled into key configurations, the robot reads a key by finding where its content is in its own view
(association) and what must still change (distinction), decides progress as the first key not yet satisfied, and the
diffusion head generates the actions that close that gap.

## 1. Reader B = Relational Gap Reader (RGR)

Notation: B = 100 queries, one prompt with n <= 50 candidate chunks (gates z_i), cameras c in {1, 2} (LIBERO: agentview,
wrist; UMI: main, ultrawide), grid 7x7 = 49 cells, correlation width d_c = 256, token width d = 768.

### 1.1 Spatial feature maps (shared ViT, penultimate block)
Current frame (latest): F^cur_c = Lin_{768->256}(LN(AvgPool_{14x14->7x7}(patch tokens))) in R^{49 x 256}, L2-normalised
per cell. Keys: for candidate i the POST-configuration frame = the event frame if the chunk has one, else the first frame
of chunk i+1 (chunk end; free, already encoded); the PRE-configuration frame = the first frame of chunk i (used only for
intent tokens, §1.5). F^post_{i,c} in R^{49 x 256}, same projection. Cell positions pos(a) in [-1, 1]^2.

### 1.2 Association: correlation volumes and soft correspondence
For every candidate i and camera c:
    C_{i,c}[a, b] = <F^cur_c(a), F^post_{i,c}(b)> / T_c          (49 x 49; a = current cell, b = key cell)
    P^{k->c}_{i,c}[b, a] = softmax_a C[a, b]       (where key cell b is in my view)
    mu_{i,c}(b) = sum_a P^{k->c}[b, a] pos(a),  conf_{i,c}(b) = max_a P^{k->c}[b, a],  Delta_{i,c}(b) = mu(b) - pos(b)
    P^{c->k}_{i,c}[a, b] = softmax_b C[a, b]       (what the key says should be at my cell a)
    F~_{i,c}(a) = sum_b P^{c->k}[a, b] F^post_{i,c}(b),   Delta^_{i,c}(a) = sum_b P^{c->k}[a, b] Delta_{i,c}(b)
T_c learnable temperature (init sqrt(d_c)). Same-camera matching only (wrist<->wrist, agent<->agent); cross-camera
volumes are an ablation. This is Transporter / RAFT-style cross-correlation used as a READ operation on the prompt.

### 1.3 Distinction: gap maps, gap encoder, gap tokens
Per candidate i, camera c, current cell a:
    G_{i,c}(a) = [F^cur_c(a) - F~_{i,c}(a);  F^cur_c(a) * F~_{i,c}(a);  max_b C[a,b];  Delta^_{i,c}(a);  |Delta^_{i,c}(a)|]
                 (256 + 256 + 1 + 2 + 1 = 516)
    H_{i,c} = GELU(Conv3x3_{128->128}(GELU(Conv3x3_{516->128}(G_{i,c} on the 7x7 grid))))      (49 x 128)
Gap encoder = a RAFT-motion-encoder-sized conv stack over the gap map (what must still change, and where).
Proprio gap g^p_i = [w_now - w^post_i; w_now - w^pre_i] (gripper widths; 2 dims; no absolute pose anywhere).
Gap tokens: GapTok_i = AttnPool_{M=4}([Lin_{128->768}(H_{i,1}) + PE2D + e_cam1 ; Lin(H_{i,2}) + PE2D + e_cam2]) in
R^{4 x 768}. Gap summary g~_i = [mean_a H_{i,1}(a); mean_a H_{i,2}(a); g^p_i] in R^{258}.

### 1.4 Satisfaction and the structured progress prior
    s_i = sigmoid(MLP_s(g~_i))  in (0, 1)       "the current view matches key i's post-configuration"
    p(z = i | o_t, P) ∝ z_i (1 - s_i) prod_{j < i} [(1 - z_j) + z_j s_j]       (first unsatisfied kept key)
(soft gates enter as mixture weights; floor 1e-3; normalised over i). s_i never sees rank or time — only content — so it
cannot memorise order. This is the user's original TS-BPP verifier intuition made sound: no labels, no threshold, no
hard decision; s is learned only through the KL to the hindsight posterior (§1.6) and acts as a soft prior.

### 1.5 Hindsight posterior and window
    u_i = MLP_q([g~_i ; psi(a_{t:t+15})]),   q(z = i | o_t, a, P) ∝ z_i exp(u_i)      "whose gap does my next action close"
Window weights w = kappa-smoothed q (train) / b_t (test), as v7 §2.2 (triangular kernel, width 1 key, tau annealed).
Active-key relational tokens:   T_act  = sum_i w~_i GapTok_i            (4 tokens)
Next-key relational tokens:     T_next = sum_i w~_{i-1} GapTok_i        (4 tokens; look-ahead after the active key)
Intent tokens (how the expert approached / left the key): I_act = sum_i w~_i [a_i ; p_i], I_next analogously (2 + 2),
with a_i the action token and p_i the pre->post relative proprio token of candidate i (from A).
Progress token: E[ sum_i w~_i r_i ] (ordinal table lookup at the expected rank) — 1 token.

### 1.6 Composer and interface to the U-Net
Composer = 2-layer transformer ENCODER (d = 768, 8 heads) over [10 current tokens ; T_act (4) ; T_next (4) ; I_act (2) ;
I_next (2) ; progress (1)] = 23 tokens. It fuses already-relational tokens; it never attends to the prompt. cond =
flatten(23 x 768) = 17664 (BPP 15360): the ConditionalUnet1D is unchanged except for the cond_encoder input width.
Losses (as v7): L = L_diff(cond) + beta_KL [KL(sg[q] || p) + 0.05 KL(q || sg[p])] + lambda sum_i pi_i. No correspondence,
flow or satisfaction supervision. The correlation / gap machinery is trained by L_diff (the head must use gap tokens to
predict actions) and by the KL (s must produce the first-unsatisfied structure that matches hindsight).

### 1.7 Test time
Compile the prompt once (post/pre features, intent tokens, ranks). Per control cycle: ViT on the current frames ->
correlations and gaps against the KEPT keys only (K ~ 8) -> s, p -> filter b_t = (A^T b_{t-1}) * p^kappa (A from training
posteriors, eps back-jump) -> window -> T_act, T_next, I_*, progress -> composer -> U-Net. Readouts: s (per key), p, b_t,
Delta (association map) — all loggable, all interpretable.

## 2. What is new vs the closest prior work
* Transporter Networks (Zeng 2020) and Coarse-to-Fine 3D Keyframe Transporter (2502.01773): cross-correlation of a
  picked crop with the scene to score place poses, single-step, supervised by place labels. Ours: correlation as a
  READ of a demonstration key, multi-key, closed-loop, no pose supervision; the output is a gap map, not a pose heatmap.
* TAX-Pose and relative-placement correspondence methods: cross-object point correspondences for a target relative
  pose, trained with pose supervision; ours RGB-only, action-trained, in-context across 160–310 tasks.
* Flow-as-interface (ATM, Im2Flow2Act / "Flow as the Cross-Domain Manipulation Interface" 2407.15208, General Flow):
  predict object flow from video, supervised by tracked points, then act on flow. Ours: no flow supervision and no
  tracker; the displacement field Delta emerges from the action loss as part of the gap.
* MatchingPolicy (2608.16715): an external VFM matcher provides dense correspondences to a single-task policy. Ours:
  the correspondence is computed inside the policy against learned key features, and is only one of three relational
  quantities (association, distinction, satisfaction).
* Image-based visual servoing (classical) and DINOBot alignment: act on the feature error to one goal image. Ours is a
  learned, multi-key servoing inside a diffusion policy whose goal (the active key) is inferred in hindsight and
  filtered, with a learned satisfaction per key.
* Subgoal-image policies (SADP 2605.16871 "Subgoal-Aware Diffusion Policy", WACV'25 progress-aware subgoal generation,
  goal-image GCBC): condition on a subgoal image or its embedding; no explicit correspondence / gap, progress supervised
  or heuristic. (SADP read from the search listing only.)
* PACE: CLS chunks, heuristic edge supervision, fast weights; no relational reading. HOST: DTW progress, dense window.
* TS-BPP (ours, failed): hard verifier with weak pseudo-labels and runtime gating. v7.1: soft satisfaction learned only
  through the structured prior's KL to the hindsight posterior; no threshold, no termination.
Precisely new: (i) reading a demonstration key as association + distinction (correlation volume -> gap map -> gap tokens)
in a multi-task in-context diffusion policy, trained by the action loss only; (ii) a satisfaction-structured progress
prior ("first unsatisfied key") whose per-key satisfaction is learned without labels by matching the hindsight
posterior; (iii) the whole reader is relational: the head is conditioned on the gap to the active key and the next
key, never on the raw prompt.

## 3. Why it should help, with falsifiable predictions
Combination (wrong place / wrong bowl): the release key's gap literally encodes "the bowl must move from its current
cell to the target cell" (Delta^ on the bowl cells, F - F~ at the target cells); the grasp key's correspondence resolves
which bowl by context (7x7 cells see the plate / stove next to the bowl in both views). Prediction: wrong-place and
wrong-bowl failures drop by >= 40% relative to R1 at equal grasp-failure rate; the Delta^ map at the release key points
from the bowl to the correct target in >= 80% of held-out rollouts (analysis against simulator poses).
Chain (stage confusion): progress is the first unsatisfied key: once the drawer-open post-configuration is matched,
s_1 -> 1 and p moves to the grasp key by STATE; aliased views (stove knob) give flat s and the filter's history carries.
Prediction: prior-posterior agreement >= 85% on clean validation demos; wrong-stage failures (PACE taxonomy) <= half of
R1's.
Recovery: after a drop, s_grasp falls, the first-unsatisfied prior returns to the grasp key, the filter follows with
eps back-jump, and the gap tokens point to the bowl's NEW location. Prediction: re-localization within <= 3 control
cycles after P1/P3 in >= 70% of trials; RSR >= R1 + 15.
Low data: the relational read turns "which bowl / where" into a linear function of the gap instead of a correlation to
be discovered from 380 pairs per task; prediction P1 of v7 (low-data gain > full-data gain) still holds and is largest
on Combination.

## 4. Risks and the shortcut analysis
* Gap encoder ignores the key (uses F^cur only): then cond carries no task identity (Combination: which bowl / where is
  not inferable from the current view), L_diff stays high; and s becomes constant, KL stays high. Key-swap test: swap
  the active key with a key of another task in the same scene -> first action chunk must change (direction change >=
  30 deg or gripper command flips in >= 50% of samples); s for the swapped key must be lower on average.
* Identical bowls: CLIP penultimate cells of two bowls match; context cells (plate, stove) in the 7x7 neighbourhood and
  the agentview break the tie; if not, 14x14 for the wrist camera is affordable (4x cost of a negligible term).
* Post-configuration not visible (knob): s uncertain -> p flat -> history carries; "undo by design" tasks (return home)
  are confounded with regression for any state-based prior — stated limitation; the transition statistics estimated
  from training posteriors mitigate when such tasks are in training.
* Train/test mismatch of the window weights (q vs filtered b_t): window jitter (p = 0.15) and the KL keep q
  predictable; monitor agreement.
* Cond width change (17664) is a U-Net interface change — allowed by the user, but say it in the paper.
* Compute: correlations for all 50 candidates x 2 cams x 49 x 49 x 256 x 100 queries ~ 6 GFLOP; gap encoder ~0.36
  TFLOP fwd per step (~1.5% of a BPP step); memory: correlations 48 MB, gap maps 125 MB (bf16); test time K ~ 8 keys.
  Wall time: as v7 (+15% over BPP at most).

## 5. Ablations that isolate the three relations (Combination first, ~4.3 h each)
B1 association off: replace C-based F~ by the key's mean feature (no correspondence)      -> isolates association.
B2 distinction off: feed F~ (aligned key features) instead of G (no difference / displacement) -> isolates the gap.
B3 satisfaction-structured prior off: unstructured MLP prior over keys                       -> isolates "first unsatisfied".
B4 window off (tau = inf): all keys' gap tokens averaged                                     -> isolates the latent z.
B5 hindsight off (q without psi(a))                                                            -> isolates hindsight.
B6 post = chunk end only (no event frame); B7 grid 4x4 / 7x7 / 14x14; B8 next-key tokens off; B9 generic cross-attention
reader (v7 §2.3) at equal parameter count                                                      -> is the relational reader better than attending?
Kill: B1 and B2 together show < 2 pt effect on Combination -> the relational reading is not the lever; fall back to
v7 §2.3 (generic reader) or v5. Key-swap test fails -> shortcut; fix by hard top-1 window (ST) before anything else.

## 6. Implementation size (Opus)
On top of v7-A: feature projections + correlation + soft correspondence (vectorised einsum, ~150 lines); gap encoder +
gap tokens + satisfaction head + structured prior (~250 lines); composer + cond width (~100 lines); readouts and
key-swap / Delta analysis in eval (~200 lines); tests (shapes, permutation-equivariance of the correlation, structured
prior sums to 1, swap test): ~2.5 days beyond the v7 estimate (v7 ~8 days -> ~10–11 days total before the first run).

## Revision 1 (Fable, 2026-10-12, after Opus critique)

R1.1 (High) The "first unsatisfied key" product prior (§1.4) is WRONG for transient post-configurations: after the
release key, the grasp key's post-config (cup between closed fingers) no longer matches, s_grasp -> 0, and the product
puts mass back on the grasp key. "Passed key i" is not a function of key i's gap alone. Fix = (b), a cumulative-link
(ordinal-regression) prior whose logits are a SET function of all keys' gap summaries:
    e_i = g~_i + E[r_i]  (gap summary + ordinal PE, no absolute time);   d = SetNet({e_i}) -> d_i in R (2-layer
    transformer encoder over the kept keys, d = 256, outputs one scalar per key)
    p(z > i | o_t, P) = sigmoid( c - sum_{j <= i} softplus(d_j) )        (non-increasing in i by construction)
    p(z = i) = p(z > i-1) - p(z > i),  with p(z > 0) = 1 and p(z > K) = 0; soft gates: kept-only sums, floor 1e-3.
Semantics: "progress has passed key i" can be inferred from ANY later key being matched or from the current pattern
of gaps (e.g. cup on plate ⇒ grasp passed), learned without labels through the KL to the hindsight posterior. The
match scores m_i = sigmoid(MLP(g~_i)) ("which post-configuration is matched now") are kept as interpretable readouts
and as inputs to SetNet, not as the prior. (a) was rejected as ad hoc (which later keys, which aggregation); (c)
(likelihood only, order from the transition) loses look-ahead during transit, where no post-configuration matches and
the hindsight posterior says "next key". Unit test: synthetic 4-key sequence with scripted gap summaries (key 2 =
transient grasp; after key 4 is matched, g~_2 re-opens); fit the prior to a hindsight trace by the KL; assert prior
mass on keys <= 2 < 0.05 after key 4 is matched, and p(z > i) non-increasing for random inputs. Model-level check on
validation demos: prior mass on the grasp key after the release step < 10%.

R1.2 (Medium) Staged build, confirmed: Stage 1 = v7-A tokenizer (event frames, spatial sets, gate, ranks) + the generic
cross-attention reader (B9) + hindsight posterior + cumulative-link prior (SetNet over summary tokens, no gaps yet) +
window bias + KL + filter; runnable ~10/18 and itself the B9 ablation. Stage 2 = RGR swapped in (correlation, gap
encoder, residual tokens, SetNet over gap summaries), first run ~10/25. Kill gates and ablations unchanged.

R1.3 (Low) Task identity when the active key's gap ~ 0: T_next (next key's residual) and I_next carry "where to go /
how" (Combination: after the grasp key is matched, the release key's residual points to the target), the window kernel
already blends the neighbour, and the cumulative-link prior advances z as soon as key i is matched. After the last key,
T_next = a learned "done" token so the head can reproduce the demos' retreat/idle. Confirmed sufficient; no prompt
attention needed.
