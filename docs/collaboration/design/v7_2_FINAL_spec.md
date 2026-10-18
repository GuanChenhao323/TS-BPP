# v7.2 FINAL specification — Latent Key Programs with a Relational Gap Reader (Fable, 2026-10-12)

Self-contained; Opus codes from this document. Supersedes v7 §2.3 and v7_1 (incl. Revision 1), which it absorbs.
Protocol: from scratch (CLIP-init ViT as BPP), low-data R1 subset (20 train + 5 val demos per task; Combination 164/10,
Chain 311/10), official epochs (13 / 7), R1 time contract; BPP R1 = 76.0 (Chain) / 60.6 (Combination). No warm start,
no step-0 equivalence. (c) ConditionalUnet1D kept; its global-cond width changes (§3.9). LIBERO-Gen data only
(augmentations allowed); UMI later.

## 0. Decisions

| item | decision | reason |
|---|---|---|
| A as in v7 (1 Hz chunks, event frames, spatial sets, gate, ordinal rank) | ACCEPT (user) | §2 |
| B = Relational Gap Reader with the cumulative-link prior (v7_1 + Rev. 1) | ACCEPT (user) | §3 |
| two-stage build (stage 1 generic reader B9, stage 2 RGR) | ACCEPT (user) | §7 |
| slot / OT upgrade | REJECT for now | user; D2 remains future work |
| 1. ego/object split of the displacement field, learned-weight closed-form fit, unrolled IRLS, static per-cell weight map, Tikhonov-to-identity, homography only as ablation | ACCEPT | §3.4; wrist cameras (and UMI wrist-only) make it the natural decomposition; held object = zero image motion is a direct "holding" cue |
| 2. counterfactual sensitivity (MemCorr-DP-style key swap, hinge on the diffusion loss) | ACCEPT as a regulariser (weight 0.1, 50% of batches, from 0.2T) | action-grounded (compares expert-action losses under true vs swapped conditioning), no model-generated target; it directly attacks the "ignore the key" shortcut; also the eval key-swap metric |
| 3. gate init / anneal from action-changepoint score | ACCEPT as an INPUT feature of the scorer (not supervision, not annealed); controls: changepoint-only keys, Perceiver-K at matched tokens | label-free, external; keeps keys learned; the controls are required anyway |
| 4. multi-scale correlation 7x7 (both cams, all candidates) + 14x14 (wrist, window keys only); ViT layer facets | ACCEPT the two scales; layer facets (e.g. layer-9 keys) only as an ablation | fine scale for the final approach at negligible cost when restricted to the window |
| 5. evaluation: PACE-matched 10x10 AND >= 500 episodes multi-seed; report author ckpt 86.8/78.4 and PACE's BPP 88.9/79.1; recurring-state stress test; Combination overlap (BPP issue #3) with/without | ACCEPT (stress test = stretch W4; overlap: executor verifies) | §8 |
| 6. VOC (GVL value-order correlation) for prior / belief | ACCEPT as a metric | §8 |
| 7. UMI: infeasible segments masked in L_diff, used for representation / alignment; SLAM poses offline for masks only; UMI-on-Air guidance optional | ACCEPT | §6, §9 |
| 8. SADP-style continue/switch head baseline; PROGRESSOR push-back; R2VLM, CORAL citations | switch-head baseline ACCEPT if time (W3); push-back REJECT as a module (the cumulative-link prior + filter back-jump already covers it; cite) ; citations ACCEPT | §8, §9 |
| 30% prior-window training (scheduled sampling of the window from the prior) | ACCEPT, ramped 0 -> 0.3 over [0.3T, 0.6T] | train/test window mismatch control; standard |
| hindsight leak control (KL with free-bits-style reverse term) | ACCEPT (as v7) | §4 |

## 1. Insight, title, contributions
Insight: a behavior prompt is a latent program of key configurations; the expert's own next actions reveal, in
hindsight, which key it pursues; a policy that reads a key by relation (where its content is in my view) and difference
(what must still change, split into the motion of my camera and the motion of the object) and acts on that residual
learns keys, progress and control from the action loss alone — count keys, not seconds; act on the gap to the next key.
Title: "Count Keys, Act on the Gap: Latent Key Programs for Behavior Prompting".
Contributions: (1) Latent key programs: key set and progress as latent variables of one generative model of expert
actions, trained by action sufficiency with a hindsight posterior, a cumulative-link (ordinal) prior and a test-time
filter whose transition model is estimated from the training posteriors — no boundary heuristics, no attention
supervision, no fast weights. (2) The Relational Gap Reader: the prompt is never attended; a key is read as a
correlation volume, a soft correspondence, an ego/object decomposition of the displacement field and a residual map,
whose tokens condition the diffusion head and whose magnitude is the progress evidence. (3) In the low-data regime it
beats BPP from scratch with interpretable keys, gaps and progress; it is tempo-invariant, recovers after injected
failures, and transfers to wrist-only UMI prompts including infeasible human demonstrations.

## 2. A — tokenizer (per batch: 1 prompt, n <= 50 chunks, 2 cameras, 224x224, ViT-B/16, d = 768; B = 100 queries)
2.1 Chunks: 1 Hz, 20 actions per chunk (BPP). Frames per chunk i: f^first_i = first frame; f^event_i = step of the
gripper command sign change inside the chunk if any (|g| > 0.5 sign change), else the minimum-speed step if
speed < 0.1 x episode-median speed occurs (dwell), else none. Post frame f^post_i = f^event_i if present, else
f^first_{i+1} (last chunk: last frame). Pre frame = f^first_i. (2026-10-12, P0: gripper events are shifted +4 steps
and may land in chunk i+1; a dwell is never re-selected inside an earlier gripper event's span [change, event + 4]
or the pause contiguous with it — it is the same physical key — and an event step equal to an existing frame reuses
it, so frames are unique.) Images encoded: first frames of all chunks + event
frames (~30–40%): ~1.35 n images per camera.
2.2 ViT: vit_base_patch16_clip_224 (CLIP init, unfrozen, one per camera, shared with the current observation); outputs
CLS (768) and penultimate-block patch tokens Z (196 x 768) via the existing capture path; LN_pen (init from vit.norm).
2.3 Per chunk tokens: action token a_i = MLP(20 x 10 relative deltas -> 768); relative proprio token p_i = MLP([pose(post)
⊖ pose(first) as 3 + 6 (rot6d of the relative rotation); width(first), width(post)] -> 768) — no absolute pose anywhere;
summary s_i = AttnPool(CLS tokens of first and post frames (2 cams x 2), p_i, a_i) (BPP-style latent pool, trained from
scratch); spatial grids used by B (§3.1) are not tokens of A.
2.4 Scorer / gate: input [s_i ; s_i - s_{i-1} ; s_{i+1} - s_i ; cp_i] where cp_i is the standardised action-changepoint
score of chunk i (ksp.heuristics.changepoint_scores, label-free); Conv1d(k=5, groups 8) + 2-layer PE-free encoder
(d 256) -> log alpha_i; hard-concrete z_i (gamma -0.1, zeta 1.1, beta 2/3 -> 1/3), price lambda sum_i pi_i;
init bias +2 (open). Soft ordinal rank r_i = sum_{j<=i} z_j; table E (51 x 768, learned).
2.5 Chunk candidate record exported to B: {s_i, a_i, p_i, Z^post_{i,c}, Z^first_{i,c}, z_i, r_i, widths}.
Parameters (new in A beyond the two ViTs): pools / MLPs / scorer / table ~ 10M.

## 3. B — Relational Gap Reader
3.1 Feature maps. Current (latest frame), per camera c: coarse F^cur_c = l2norm(Lin_{768->256}(AvgPool_{2x2}(LN_pen Z)))
in R^{49 x 256}; fine (wrist camera only) F^cur,f = l2norm(Lin'_{768->256}(LN_pen Z)) in R^{196 x 256}. Keys: F^post_{i,c}
(coarse, all candidates) and F^post,f_i (fine, wrist, window keys only). Cell coordinates x_b in [-1, 1]^2 are UNDISTORTED
per camera (LIBERO pinhole: identity grid; UMI fisheye: precomputed undistorted centre coordinates per cell).
3.2 Correlation and soft correspondence, per candidate i, camera c (coarse; the fine level identical on 196 cells):
    C[a, b] = <F^cur_c(a), F^post_{i,c}(b)> / T_c                      (T_c learnable, init 16)
    P^{k->c}[b, a] = softmax_a C[a, b];  mu(b) = sum_a P^{k->c}[b, a] x_a;  conf(b) = max_a P^{k->c}[b, a]
    P^{c->k}[a, b] = softmax_b C[a, b];  F~(a) = sum_b P^{c->k}[a, b] F^post(b);  mutual(b) = sum_a P^{k->c}[b,a] P^{c->k}[a,b]
    Delta(b) = mu(b) - x_b                                              (where key cell b sits now, minus where it was)
3.3 Window keys for the fine level: in training the top-3 candidates by the (stop-grad) hindsight posterior q plus one
key ahead; at test the top-3 of b_{t-1} plus one ahead. Non-window keys get fine features = 0 and a flag channel.
3.4 Ego/object decomposition (per candidate, per camera; coarse grid; the fine grid reuses the coarse fit):
    model: mu(b) ≈ T_Theta(x_b) = [a -e; e a] x_b + t      (similarity, Theta = (a, e, t_x, t_y), identity = (1, 0, 0, 0))
    weights: w^0_b = conf(b) * mutual(b) * sigmoid(G_c[b])       (G_c: learnable static per-cell logit map per camera,
             init 0; on wrist cameras it learns to down-weight the always-static gripper cells — EgoAERO hand-mask analogue)
    weighted LS with Tikhonov-to-identity: Theta = argmin sum_b w_b ||T_Theta(x_b) - mu(b)||^2 + lam ||Theta - Theta_I||^2,
             lam = 0.5; linear in Theta -> closed form: Theta = (X^T W X + lam I)^{-1} (X^T W m + lam Theta_I)
             with X in R^{2·49 x 4} the stacked [x, -y, 1, 0; y, x, 0, 1] rows, m the stacked mu(b)
    IRLS, 3 unrolled steps: r_b = ||T_Theta(x_b) - mu(b)||;  w_b <- w^0_b / (1 + (r_b / sigma_c)^2)  (Cauchy; sigma_c
             learnable per camera, init 0.15); differentiable through the 4x4 solves (batched torch.linalg.solve)
    outputs: Theta_{i,c}; Delta^ego(b) = T_Theta(x_b) - x_b; Delta^obj(b) = Delta(b) - Delta^ego(b);
             energies E^ego = sum_b w_b ||Delta^ego||^2, E^obj = sum_b w_b ||Delta^obj||^2 (logged: the split)
    a held object shows zero image motion in the wrist view while the background moves: Delta^obj ≈ -Delta^ego on its
    cells — a direct "holding" cue. Failure modes to log: all weights ~0 (textureless) -> identity by Tikhonov; all
    motion pushed into Delta^obj (E^ego/E^total < 0.2 on moving-camera frames) -> raise lam or freeze G_c.
    Homography (8 DOF) and affine (6 DOF) only as ablations; agentview (static camera) runs the same code (Theta ≈ I).
3.5 Gap map (per candidate i, camera c, current cell a; warp key-side fields with P^{c->k}):
    G(a) = [F^cur(a) - F~(a) (256); F^cur(a) * F~(a) (256); max_b C[a,b] (1); mutual^(a) (1); Delta^(a) (2);
            Delta^ego^(a) (2); Delta^obj^(a) (2); |Delta^obj^(a)| (1); coord x_a (2)] = 523 channels on the 7x7 grid
    gap encoder (coarse): Conv3x3(523->128) -> GELU -> Conv3x3(128->128) -> GELU -> H_{i,c} in R^{49 x 128}
    gap encoder (fine, wrist, window keys): same 523-channel recipe on the 14x14 grid (fine correlation volume 196x196),
    separate weights, output avg-pooled to 7x7 (128) and fused: H_{i,wrist} = Lin_{256->128}([H_coarse; H_fine]);
    non-window keys use H_fine = 0 plus the flag channel of §3.3.
3.6 Per-key vector v_i = [Theta_{i,1}, Theta_{i,2} (8); E^ego, E^obj per camera (4); width residuals width_now -
width^post_i, width_now - width^first_i (2); mean conf per camera (2)] (16). Gap summary g~_i = [mean_a H_{i,1};
mean_a H_{i,2}; v_i] in R^{272}. Match readout m_i = sigmoid(MLP_{272->128->1}(g~_i)) (interpretable only).
Gap tokens: GapTok_i = AttnPool_{M=4}([Lin_{128->768}(H_{i,1}) + PE2D + e_cam1 ; Lin(H_{i,2}) + PE2D + e_cam2]) in R^{4 x 768}.
3.7 Cumulative-link prior (SetNet): e_i = Lin_{272->256}(g~_i) + E'[r_i] (256-d ordinal table) + Lin(m_i);
SetNet = 2-layer transformer encoder (d 256, 4 heads, FFN 512) over the kept candidates (key padding mask = 1 - keep);
d_i = Lin_{256->1}; p(z > i) = sigmoid(gamma_p (c - sum_{j <= i} softplus(d_j))) (kept-only cumulative sum, c learnable,
gain gamma_p = 4 fixed — added 2026-10-12: without it p(z = 0) >= 1 - sigmoid(c) = 12 % at c = 2 and a scalar c moves
only ~lr per Adam step; semantics: p(z > i) = key i passed, softplus(d_j) = evidence that key j is NOT yet passed);
p(z = i) = p(z > i-1) - p(z > i), p(z > 0) = 1, p(z > K) = 0; floor 1e-3, renormalise. Monotone by construction; "passed
key i" is inferred from the whole gap pattern (e.g. cup on plate ⇒ grasp passed), never from key i's gap alone.
3.8 Hindsight posterior: psi(a) = MLP(16 x 10 normalised future actions -> 256); u_i = MLP_{528->256->1}([g~_i; psi(a)]);
q(z = i) = softmax over kept i of (u_i + log z_i). Window weights: w = q (train; see §4 for prior-window sampling) or
b_t (test); w~_i = normalise( sum_j w_j kappa(r_i - r_j) ), kappa(d) = max(0, 1 - |d| / 2); temperature tau on the
window bias as v7 §2.2 when a dense reader is used (stage 1); in stage 2 the window is a soft MIXTURE over keys:
    T_act = sum_i w~_i GapTok_i (4 tokens);  T_next = sum_i w~_{i-1} GapTok_i (4; a learned "done" token when none);
    I_act = sum_i w~_i [a_i ; p_i] (2);  I_next analogous (2);  progress token = E[sum_i w~_i r_i] (1);
    ego token = Lin_{8->768}(sum_i w~_i [Theta_{i,1}, Theta_{i,2}]) (1)   (the servo command summary)
3.9 Composer and cond: 2-layer transformer encoder (d 768, 8 heads, FFN 3072) over [10 current tokens (2 frames x
{agent CLS, wrist CLS, relative pose (velocity), width} + pos emb); T_act 4; T_next 4; I_act 2; I_next 2; progress 1;
ego 1] = 24 tokens; cond = flatten(24 x 768) = 18432 -> ConditionalUnet1D (cond_encoder width 18432; everything else
unchanged). Stage 1 cond = [10 current; 10 read tokens of the generic reader; progress 1] = 16128.
3.10 Parameter counts (stage 2, new beyond the ViTs and the U-Net body): projections 0.4M; gap encoders 2 x 0.75M;
Lin 128->768 + AttnPool 4.8M; SetNet 1.1M; psi, MLP_q, MLP_m 0.6M; composer 14.2M; tables/embeddings 0.1M; U-Net
cond_encoder widening (+3072 inputs) ~44M. Total ~ 68M. Compute per training step: correlations (coarse, 50 x 2 x
49 x 49 x 256 x 100) 6 GFLOP; fine (4 keys x 196 x 196 x 256 x 100) 4 GFLOP; IRLS negligible; gap encoders ~0.4
TFLOP fwd; composer 24 tokens negligible; ViT 50 x 1.35 + 400 ≈ 470 passes (BPP 450). Memory: correlations 48 MB +
30 MB, gap maps 125 MB (bf16). Wall time ≈ BPP + 15%: Combination ≈ 4.3 h, Chain ≈ 6.5 h; full data x2.5.

## 4. Losses and schedules (T = total optimizer steps per run)
    L = L_diff + beta_KL(t) [ KL(sg[q] || p) + 0.05 KL(q || sg[p]) ] + lambda(t) sum_i pi_i + beta_cf(t) L_cf
* L_diff: BPP epsilon-prediction DDIM loss (unchanged); per-step feasibility mask hook (UMI); self-pairing excluded.
* beta_KL: 0 on [0, 0.1T), linear to 0.1 at 0.4T, constant. The reverse term limits what q encodes that p cannot know.
* lambda: 0 on [0, 0.2T), linear to lambda* at 0.5T; lambda* = 3e-4 default (sweep {1e-4, 3e-4, 1e-3} on Combination).
* hard-concrete beta 2/3 on [0, 0.4T), linear to 1/3 at 0.7T; deterministic hard gates with the log-sigmoid surrogate
  on [0.7T, T].
* window source: q on [0, 0.3T); from 0.3T the window is taken from the prior p (stop-grad) with probability ramping
  0 -> 0.3 at 0.6T, then constant (scheduled sampling); window jitter +-1 key with p = 0.15 always.
* tau (stage 1 dense-reader bias temperature): 1.0 on [0, 0.1T), linear to 0.25 at 0.4T.
* counterfactual term (stage 1 and 2): on 50% of batches from 0.2T, recompute the window tokens against the cached key
  set of the PREVIOUS batch's prompt (a different task with probability ~1; correlations/gaps recomputed against the
  current frames; gate, ranks and intent tokens of that prompt), run the U-Net again,
  L_cf = max(0, L_diff(true) + m - L_diff(swap)), m = 0.1 * sg[L_diff(true)]; beta_cf 0 -> 0.1 over [0.2T, 0.4T].
  Cost: one extra U-Net forward/backward on half the batches (~+5%). Eval key-swap metric uses the same construction.
* augmentation: online prompt time-warp p = 0.5 (B1); no pose dropout (no absolute pose).
* optimiser: AdamW lr 5e-5 x world size (BPP R1 setting), betas (0.95, 0.999), wd 1e-6, cosine, 5% warm-up, EMA as BPP,
  grad clip 0.3 (verify against R1 config), bf16. Epochs: official (13 / 7).
* transition statistics: every sample logs (episode, t, argmax q); per epoch, estimate P(ordinal advance per 12-step
  control cycle) in {0, +1, +2} from consecutive samples of the same episode (nearest pairs); stored in the checkpoint.

## 5. Inference loop (per rollout)
Compile once: ViT on first + event frames -> s, a, p tokens; scorer -> keep (deterministic gates), ranks; coarse post
features for kept keys; fine post features (wrist) for all kept keys (cached); changepoint features; A (transition
matrix, K x K: stay/+1/+2 from the statistics, back-jump eps = 0.05 spread over earlier keys), b_0 = e_1.
Per control cycle (12 env steps): ViT on the current frames -> F^cur (coarse both cams; fine wrist) -> correlations
against the K kept keys (coarse) and the top-3 (+1 ahead) keys of b_{t-1} (fine) -> IRLS ego fits -> gap maps ->
g~, m, GapTok -> SetNet prior p -> b_t ∝ (A^T b_{t-1}) * p^kappa (kappa = 1; floor 1e-3) -> w~ from b_t -> T_act,
T_next, I_*, progress, ego tokens -> composer -> cond -> DDIM 16 steps -> execute 12. Readouts logged: p, b_t, m,
Theta, E^ego/E^obj, max-corr maps (window keys, downsampled), argmax key, kept set.

## 6. Interfaces
Config keys (hydra, under model.ksp7): stage in {1, 2}; cams; grid_coarse 7; grid_fine 14; fine_cam 'wrist';
window_fine_k 3; lam_tikhonov 0.5; irls_steps 3; sigma_init 0.15; gap_dim 128; gap_tokens 4; setnet_dim 256;
belief_sigma n/a (kernel kappa width 1); lambda_star; beta_kl; beta_cf; cf_fraction 0.5; prior_window_max 0.3;
jitter 0.15; eps_backjump 0.05; kappa 1.0; schedules as §4; event rule thresholds (gripper 0.5, dwell 0.1).
Classes (implementation/ksp7/): KeyTokenizer (A), KeyGate (scorer + hard-concrete, from v4), RelationalGapReader
(Correlator, EgoObjectFit, GapEncoder, GapTokenPool, SetNetPrior, HindsightPosterior, WindowMixer, Composer),
GenericReader (stage 1; v7 §2.3), KeyBeliefFilter (from v5 key_belief.py with A from statistics), KSP7Policy
(DiffusionUnetPolicy subclass: losses, schedules, counterfactual, step counter, logging).
Data pipeline per sample (ksp_batching): prompt: chunk starts; event-frame index per chunk or -1; post-frame index;
images at first/event frames (2 cams); raw actions (n, 20, 10); relative proprio per chunk; changepoint scores; mask;
undistorted coordinate maps per camera (static). Query: 2 frames x 2 cams; relative proprio (pose_t ⊖ pose_{t-1},
widths); future action chunk (16 x 10) = the target; episode id and t (for transition statistics); feasibility mask
(UMI). Previous-batch key cache for the counterfactual term (compiled key set, detached).
Checkpoint / EMA: all new modules are nn.Parameters; transition statistics and G_c maps are buffers; EMA over
parameters as BPP; no __dict__ side channels (the normalizer is passed explicitly).
Eval readouts: per control cycle the §5 quantities; per trial success, failure class (wrong-stage / wrong-object /
wrong-place / grasp-fail / timeout), re-localization accuracy vs predicates, time-to-relocalize, VOC, key-swap action
change, kept fraction, event recall.

## 7. Stages, unit tests, diagnostics
Stage 1 (first run ~10/18): A + GenericReader (6-layer cross-attention decoder over the key token sets [s, a, p (+ coarse
spatial tokens of first/post frames with PE2D)] with the window bias log w~ / tau) + hindsight posterior on summary
features (u_i = MLP([s_i + E[r_i]; phi(o_t); psi(a)])) + SetNet prior on [s_i + E[r_i]; phi(o_t)] + KL + L0 + window
sampling + counterfactual + filter; cond 16128. This IS ablation B9.
Stage 2 (first run ~10/25): RGR replaces the GenericReader; posterior/prior now read g~; cond 18432.
Unit tests: (1) correlation permutation-equivariance (permute key cells -> P permutes); (2) IRLS recovers a known
similarity transform on synthetic displacement fields with 30% outliers (error < 2% of the grid) and returns identity
when all weights are ~0; (3) ego/object split: synthetic "held object" cells get Delta^obj ≈ -Delta^ego; (4) cumulative-
link prior: p(z > i) non-increasing for random inputs; sums to 1; equals "first unsatisfied" when fitted to binary
hindsight traces; transient-key test (key 2 re-opens after key 4 is matched -> mass on keys <= 2 < 0.05); (5) window
mixture: w one-hot on key k gives T_act = GapTok_k and T_next = GapTok_{k+1}; (6) filter: kappa = 0 pure prediction,
eps = 0 monotone, back-jump when the prior moves back; (7) counterfactual: swapping with the same prompt gives L_cf = m;
(8) event-frame rule on synthetic actions; (9) shapes end-to-end for n in {1, 25, 50}, B = 100, bf16 on CUDA.
Diagnostics (JSONL every 50 steps): L_diff, KL, L_cf, kept fraction, H(q), H(p), prior-posterior agreement (argmax),
E^ego/E^obj split per camera, mean conf, m_k statistics, w~ entropy, counterfactual loss gap, grad norms per module.

## 8. Experiment plan (6 GPUs; Combination run 4.3 h, Chain 6.5 h; low-data protocol unless stated)
Baselines: BPP R1 (76.0 / 60.6; exists); author ckpt (86.8 / 78.4) and PACE's BPP (88.9 / 79.1) reported as different
protocols; (v5 warm-start run removed: no-fallback policy, 2026-10-12).
Main: Stage 1 Combination x2 seeds, Chain x1 (15 h) in W2; Stage 2 Combination x2, Chain x2 (22 h) in W3.
Ablations on Combination (4.3 h each, W3): B1 relation off (F~ = key mean); B2 difference off (feed F~ not G);
B3 ordinal prior -> MLP prior; B4 window off; B5 hindsight off; B6 ego/object split off; B7 counterfactual off;
B8 event frame off; B10 Perceiver-K (ContextFlow-style latents at matched tokens); B11 changepoint-only keys;
B12 fine scale off; (B9 = stage 1). ~47 h. Optional: SADP-style switch head baseline; affine/homography fits.
Full data (W4): Stage 2 Combination + Chain (50 demos/task) 1 seed each (~27 h), +1 seed if time; PACE-matched
10 x 10 rollouts AND >= 500 episodes per suite; Combination with/without the overlapping task (issue #3).
Evaluations: clean; out-of-range tempo (0.25x–4x, long pauses) with the fair BPP baseline; P1–P4 injections (RSR,
re-localization accuracy, time-to-relocalize); PACE failure taxonomy; VOC of p and b_t on clean rollouts; key-swap
sensitivity; Delta accuracy vs simulator poses (release key points to the target in >= 80%); recurring-state stress
test (stretch); prior-posterior agreement; event recall; kept fraction.
GO / diagnose (revised 2026-10-12, user rule: never fall back to an earlier/simpler method): Stage 1 Combination >= 60.6 + 3
and agreement >= 70% -> GO stage 2; otherwise STOP, diagnose from the logged signals (H_q, H_p, agree, l_cf vs l_swap,
kept, ego_fraction, failure taxonomy) and REVISE the method (Fable + Opus, user sign-off). Stage 2 >= stage 1 + 3 on
Combination or wrong-place/wrong-object -30% -> GO full data; otherwise diagnose why the reader does not help and revise B. Key-swap fails (< 30% change) -> hard top-1 window first. Full data below the
author ckpt by > 2 pt -> low-data + robot paper.
Timeline: W1 10/12–10/18 stage-1 code + tests + W1 probes; W2 10/19–10/25 stage-1 runs, kill check, stage-2 code;
W3 10/26–11/01 stage-2 runs + ablations; W4 11/02–11/08 full data + evals + robot (user); W5 11/09–11/14 writing.
GPU-hours ≈ 110 training + ~40 eval.

## 9. Risks, fallbacks, citations
Risks: (1) posterior collapse / curriculum sensitivity in a from-scratch latent model (diagnostics: H(q), agreement,
L_cf); (2) IRLS degeneracy on textureless or fisheye frames (Tikhonov; log the split); (3) fine-scale memory at B = 100
(restricted to the window; fall back to 7x7 only); (4) seeds / weak baseline variance (2 seeds minimum on Combination);
(5) time: stage 1 must land by 10/18. Policy (user, 2026-10-12): no fallback to v5 or to a simpler method; a shortfall
triggers diagnosis and a method revision, not a retreat. (v5 code stays in the repo only as reference.)
UMI: wrist-only cameras (main, ultrawide), relative proprio and actions as designed; infeasible segments: L_diff masked,
all representation / posterior paths unmasked; SLAM poses used offline only to compute masks; UMI-on-Air denoising
guidance optional. Must cite: PACE (2610.07917), BPP (attention tracks milestones — our motivation), MatchingPolicy
(2608.16715), MemCorr-DP (2609.06615), HOST (2607.20033), SADP (2605.16871), ContextFlow (2609.06852), Im2Flow2Act /
ATM, Ranftl & Koltun (ECCV'18, learned IRLS), UMI / UMI-on-Air, RV-ICL (2610.06843), Annotation-Free One-Shot IL
(2509.24972), Keyframe-Focused IL (Wen ICML'21), CORAL (ordinal regression), GVL (VOC), PROGRESSOR, R2VLM. Verify before
citing: TAX-Pose, Transporter Networks, RAFT, Play-LMP, CompILE, hard-concrete token pruning in video.
