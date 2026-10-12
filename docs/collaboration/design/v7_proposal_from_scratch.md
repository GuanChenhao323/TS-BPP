# v7 proposal (Fable, 2026-10-12): Key-Program Prompting — a from-scratch formulation of behavior prompting as latent key inference

Status: PROPOSAL for discussion (not final). Protocol per user: BPP (R1, from scratch, CLIP-init ViT, 20+5 demos/task,
official epochs, R1 time contract: Chain 76.0 / Combination 60.6) vs ours trained identically from scratch; no warm start,
no step-0 equivalence; (c) diffusion U-Net kept, its global-cond size MAY change (we change it, see §2.5); in-chunk
keyframes YES; LIBERO-Gen data only (augmentations allowed); UMI later; nothing copied from PACE.

## 1. Core insight and reformulation

One sentence: A behavior prompt is a latent program of key configurations, and imitation is inference — in hindsight,
the expert's own next actions reveal which key it is pursuing; a policy that explains expert actions through a sparse,
spatially described key window learns, from the action loss alone, both what the keys are and where it is among them,
and at test time only needs to filter that progress.

Paragraph. BPP treats the demonstration as a dense sequence of time-indexed snapshots and lets attention correlate the
current frame with all of them; alignment, key discovery and spatial grounding are all learned implicitly as
correlations, which is what makes BPP data-hungry (task diversity is its only lever) and brittle to rhythm, path and
aliasing. We instead write the generative model of expert actions explicitly: p(a_{t:t+H} | o_t, P) =
sum_z p(z | o_t, P) p(a_{t:t+H} | o_t, Win(P, z)), where P is the prompt compiled into a sparse set of keys (each a
gripper-relative scene configuration with spatial tokens at its event frame), z is the index of the key being pursued,
and Win(P, z) is the window {z-1, z, z+1} in KEY space. Training maximises an ELBO in which the posterior over z is
inferred in HINDSIGHT from the expert's future action chunk (the actions explain which key was being pursued), the prior
network predicts z from the current observation only, and a per-key price makes the key set minimal. Keys are therefore
"what makes the expert's actions predictable", progress is "which key explains my next actions", and reading is
"ground that key's content in my view". At test time the prior is filtered over the robot's own history. Rhythm, path
shape and absolute poses never enter the actor (the window hides them); re-localization after failure is the filter's
state evidence pulling z back.

Why deeper than BPP + modules: every v4–v6 element (gate, ordinal time, belief, spatial tokens, event frames) becomes a
consequence of one model: the gate is the support of z, ordinal time is the index of z, the belief is the filtered prior,
spatial tokens are the content of a key, the event frame is the moment a key is defined. There is one objective
(ELBO + price) and one latent.

Prior art (web-checked 2025–Oct 2026) and what is new:
* PACE (2610.07917): dense 1 Hz CLS chunks; training-only attention supervision from a hand-designed action-change
  detector + DTW; episode fast-weight memory. Ours: no supervision, no heuristics, no fast weights; progress is a latent
  inferred from the expert's actions inside the policy objective; keys are sparse and spatial.
* HOST (2607.20033): separately trained DTW/TCC progress embedding, dense time window, targets coupled to the video.
  Ours: alignment is inference under the action likelihood; window in key space; single model.
* Play-LMP / latent plans (Lynch 2019; Rosete-Beas 2023) and Latent Diffusion Planning (2504.16925): continuous plan
  latent from a trajectory with a prior from (o, goal); not demonstration-indexed, no key discovery. Ours: a DISCRETE
  latent whose support is the demonstration's own key set, with the set discovered by an L0 price.
* CompILE / DDO / option discovery: segment one trajectory into reusable skills by EM. Ours aligns a query trajectory to
  ANOTHER demo's keys (cross-demonstration inference), and keys are scene configurations, not skills.
* MatchingPolicy (2608.16715): dense VFM correspondences + two-stage matching, few-shot single-task. Ours: no
  correspondence module; grounding is soft attention from current spatial tokens to the active key's spatial tokens.
* ContextFlow (2609.06852), SimpleICL: Perceiver-style fixed latents over the whole demo; no progress, no keys.
* RV-ICL (2610.06843), Instant-Fold, Big Picture Policies, KEMO: heuristic / VLM keyframes.
* PALM (CVPR'26, 2601.07060): scalar progress supervised from annotated keyframes, language-conditioned, not prompted.
* Keyframe-Focused IL (Wen ICML'21): keyframes = action changes used to reweight history BC.
New, precisely: (i) progress and key set as latent variables of ONE generative model of expert actions trained by action
sufficiency; (ii) hindsight posterior from the expert's future action chunk as the label-free alignment signal, distilled
into a state-only prior and filtered at test time with a transition model ESTIMATED from the training posteriors;
(iii) keys as gripper-relative scene configurations (event-frame spatial token sets) read inside a key window.
(The revised BPP title "What Enables In-Context Behavior Prompting for Manipulation?" exists in search listings; its
HTML still serves v1, so its new analyses could not be checked.)

## 2. Architecture (from scratch; sizes for LIBERO: 2 cameras, 224x224, ViT-B/16, d = 768; one prompt per batch, B = 100)

### 2.1 Tokenizer A (prompt -> candidate key sets)
Chunks: 1 Hz, 20 actions each (as BPP). For chunk i:
* frames: f_i^0 = first frame (as BPP) and f_i^e = EVENT frame = the step of the gripper command sign change inside the
  chunk if any, else the minimum-speed step if the chunk contains a dwell (speed < 0.1 x episode median), else none.
  Label-free, computed from the chunk's own actions; ~30–40% of chunks get an event frame.
* per frame, per camera: ViT-B/16 (CLIP init, unfrozen, one per camera, shared with the current observation); CLS token
  c, and spatial tokens V = AdaptiveAvgPool(14x14 -> 4x4) of the PENULTIMATE block (LN init from vit.norm) -> 16 tokens,
  + PE2D[cell] + e_cam + e_frame (first/event). Both cameras: 32 spatial tokens per frame.
* relative proprio token p_i = MLP([pose(f_i^e or chunk end) relative to pose(f_i^0) (3+6), gripper width at f_i^0 and
  f_i^e (2)]) — no absolute pose anywhere (UMI-compatible).
* action token a_i = MLP(20 x 10 relative deltas) (BPP's action_proj shape).
* summary token s_i = AttnPool({c^{cam,frame}, p_i, a_i}) (BPP-style pooling, trained from scratch).
* key set T_i = {s_i, a_i, p_i} U {V_i^{0,cam}} U {V_i^{e,cam}} : 3 + 32 (+32) tokens; every token gets type embedding
  and the ordinal PE E[r_i] (§2.2). n <= 50 chunks -> at most ~3.3k candidate tokens in training (soft window), ~300
  at test (K ~ 8 keys).
Scorer / gate (which chunks are keys): v4's PE-free scorer on {s_i} -> hard-concrete z_i, price lambda * sum_i pi_i,
soft ordinal rank r_i = sum_{j<=i} z_j. z_i multiplies the support of the latent (§2.2) and gates the whole set.

### 2.2 Latent progress: hindsight posterior, state prior, key window
Inputs for a query (o_t, a_{t:t+15}) from another demo of the same task (self-pairing excluded):
* phi(o_t): the 10 current tokens (2 frames x {agent CLS, wrist CLS, relative pose (velocity), gripper}) pooled to 768.
* psi(a): MLP over the normalised 16 x 10 future action chunk -> 768 (training only).
* key features k_i = s_i + E[r_i].
Posterior (hindsight): u_i = MLP_q([k_i; phi(o_t); psi(a)]),  q(z = i) = softmax_i(u_i + log z_i).
Prior (test-time localizer): u'_i = MLP_p([k_i; phi(o_t)]),  p(z = i) = softmax_i(u'_i + log z_i).
Window bias on every memory column c belonging to candidate i:
    beta_c = (1/tau) * log( sum_j w_j * kappa(r_i - r_j) ),   kappa(d) = max(0, 1 - |d|/2)  (triangular, width 1 key)
with w = q in training, w = filtered belief b_t at test; tau annealed 1.0 -> 0.25 (§2.6); dropped candidates also carry
log z_i (-13.8). Columns outside the window are thus invisible at low tau; rhythm, transit and timing never reach the
actor. Window jitter in training: with p = 0.15 the window centre is shifted by +-1 key (robustness to filter error).

### 2.3 Reader B (grounding inside the window)
tgt = [10 current tokens (+pos emb); 32 current spatial tokens (latest frame, same pooling, PE2D + e_q)] = 42 tokens.
Decoder: 6-layer pre-LN transformer decoder, d = 768, 8 heads, 4 sinks (BPP architecture, trained from scratch):
self-attention over the 42 tokens, cross-attention to [sinks; U_i T_i] with the column bias beta_c (+ -1e4 padding).
Because both sides carry PE2D and the window restricts the keys, the spatial queries implement "where is this key's
content in my view" as attention (no correspondence module). Outputs: the 10 current rows (read tokens) and a 4-latent
AttnPool over the 32 spatial rows (grounded tokens).

### 2.4 Transition model and test-time filter
Training logs (episode, t, argmax q) for every sample at no cost; per epoch we estimate the empirical distribution of
the ordinal advance per control cycle (12 steps): P(delta = 0), P(+1), P(+2) -> A_stay, A_1, A_2 (label-free, from the
hindsight posteriors). Back-jump mass eps = 0.05 spread over earlier keys (regression allowance; the only hand-set
transition parameter). Test: b_t ∝ (A^T b_{t-1}) * p(z | o_t, P)^kappa, b_0 = e_1, kappa = 1; window bias from b_t with
tau = tau_final. Readouts b_t and p(z | o_t) are logged for re-localization metrics.

### 2.5 Interface to the diffusion head
global_cond = flatten([10 current tokens; 10 read tokens; 4 grounded tokens]) = 24 x 768 = 18432 (BPP: 15360). The
ConditionalUnet1D is unchanged except for the cond_encoder input width (+3072; ~44M extra linear parameters). If the
user prefers the 15360 interface: drop the grounded block and let the 10 read tokens absorb spatial information via the
self-attention (ablation).

### 2.6 Losses, schedules, procedure
L = L_diff(actions | cond) + beta_KL * [ KL(sg[q] || p) + 0.05 * KL(q || sg[p]) ] + lambda * sum_i pi_i.
* L_diff: BPP's epsilon-prediction DDIM loss (unchanged; feasibility mask hook kept for UMI).
* KL: the state-only prior is distilled from the hindsight posterior (first term); the small reverse term keeps q from
  encoding what the prior can never know (free-bits style leak control). beta_KL ramps 0 -> 0.1 over [0.1T, 0.4T].
* price lambda: 0 on [0, 0.2T), ramp to lambda* on [0.2T, 0.5T); lambda* in {1e-4, 3e-4, 1e-3}.
* tau: 1.0 on [0, 0.1T) (near-dense reading, lets the tokenizer/decoder learn basic control), linear to 0.25 at 0.4T.
* hard-concrete beta 2/3 -> 1/3 on [0.4T, 0.7T); hard gates with log-sigmoid surrogate on [0.7T, T].
* augmentation: online prompt time-warp (B1) p = 0.5; self-pairing excluded; no pose dropout needed (no absolute pose).
Collapse analysis: q can only become uninformative if the actor can predict actions without the window; at tau = 0.25
the actor sees ~1–3 keys, so a wrong window costs loss — q is pushed to the explanatory key and p is pulled to q. The
L0 price can only remove candidates q never selects. Diagnostics logged every 50 steps: H(q), H(p), agreement
argmax q == argmax p (val), kept fraction, mean |window centre - gripper-event chunk| (analysis only).
Inference: compile prompt once (keys, ranks, token sets) -> per control cycle: ViT on the current frames -> prior p ->
filter -> window bias -> decoder -> cond -> DDIM 16 steps -> execute 12. Cost: one decoder pass (no prior-free second pass
needed: the prior is a separate small head).

### 2.7 Compute per step vs BPP (bf16, batch 100 / GPU)
ViT passes: BPP 50 (prompt) + 400 (queries) = 450; ours 50 x ~1.35 (event frames) + 400 = ~470 (+4%).
Decoder: tgt 42 vs 10; memory up to ~3.3k candidate tokens in training vs 29 -> cross-attention 6 x 100 x 42 x 3.3k x
768 x 2 x 3 ~ 0.4 TFLOP/step (+~2% of a BPP step, which is ViT-dominated: 450 x 17.6 GFLOP x 3 ~ 24 TFLOP); attention
matrices 100 x 8 x 42 x 3.3k x 2 B ~ 220 MB per layer (fine on 80 GB). Prior/posterior MLPs negligible.
U-Net: +44M cond params, same FLOPs otherwise. Expected wall time per from-scratch run: Combination ~4.3 h, Chain ~6.5 h
(BPP: 3.7 / 5.6). Full-data runs (50 demos/task): x2.5 -> ~11 h / ~16 h.

## 3. Why it should win in the low-data regime, and later reach SOTA
Sample-efficiency argument (specific to 20 demos/task):
1. Alignment by inference, not by correlation. BPP must learn "which chunk matches my state" from (prompt, query) pairs:
   with 20 demos there are 380 pairs per task. Our posterior explains each query's own future actions — a per-sample
   signal that exists regardless of demo count — and the prior is distilled from it.
2. Smaller hypothesis space. The actor reads <= 3 keys, not 25 chunks: timing, transit shape and absolute poses (the
   four leakage channels) are invisible, so there is nothing spurious to overfit when data is scarce.
3. Readable spatial relations. 4x4 grid tokens with PE2D on both sides make "which bowl / which place / object vs
   gripper" linear in the input instead of entangled in CLS; relative proprio removes the absolute-pose shortcut that
   breaks on held-out combinations.
4. Keys defined at the event frame show the configuration that matters (object between fingers, object at target), not
   a pre-event view.
Falsifiable predictions: (P1) low-data gain over R1 is larger than full-data gain over the author checkpoint (structure
helps most when data is scarce); (P2) gains concentrate in Combination wrong-place / wrong-bowl and Chain stage
confusion (E0.1 taxonomy); (P3) prior-posterior agreement >= 85% on clean validation demos, lower on the stove subgroup
and recovered by the filter; (P4) discovered keys hit gripper events / predicate changes with recall >= 0.8 (+-1 s)
without supervision; (P5) removing the window (tau = inf) or the hindsight term (psi(a) off) removes most of the
low-data gain; (P6) tempo invariance: out-of-range time-warps change our success by <= 3 pt, BPP's by >= 10.
Targets: low data Combination >= 60.6 + 8, Chain >= 76.0 + 5; full data: above the author checkpoint (78.4 / 86.8) with
3 seeds; PACE's 83.3 / 94.0 are reported under a different protocol (10 rollouts/task) — we report relative gains.

## 4. UMI transfer
No absolute poses: proprio is relative (event-vs-first pose, velocity), actions relative — matches UMI's relative
representation; two wrist cameras take the roles of the two LIBERO cameras. Infeasible human demos (~30%): as prompts
they contribute keys (scene configurations), which is all the actor reads; as queries, infeasible action steps are
masked in L_diff (hook exists) but STILL feed psi(a) in the posterior — alignment uses the human's actions whether or
not the robot can execute them. Speed-only violations can be retimed. Keys defined by gripper events / dwells exist in
human demos exactly as in robot demos.

## 5. Ablations, kill criteria, plan, implementation size
Minimal ablation set (Combination first, each ~4.3 h):
A1 window off (tau = inf, dense reading)            -> isolates the progress latent / window.
A2 hindsight off (q without psi(a) = prior only)    -> isolates hindsight inference.
A3 price off (all chunks are keys)                  -> isolates key discovery.
A4 spatial tokens off (sets = {s, a, p})            -> isolates scene configuration.
A5 event frame off (first frame only)               -> isolates in-chunk keyframes.
A6 test-time: filter off (prior only) / eps = 0     -> isolates history and regression allowance.
A7 absolute proprio instead of relative             -> isolates the shortcut.
Kill criteria: W2 Combination < R1 + 3 with H(q) ~ log K (posterior collapse) or prior agreement < 60% -> fix curriculum
(tau faster, beta_KL lower) once; if still failing, fall back to v5 (implemented, warm-start path). W3: A1 and A2 show no
effect -> the insight does not carry; paper = keys + spatial sets story (v6-S1 class). Full-data run below the author
checkpoint by > 2 pt -> report low-data only + robot.
Plan: W1 code (Opus) + W1 probes on R0/R1 (grid probe, grid-offset, taxonomy, pose zeroing) + transition-statistics
tooling; W2 first low-data runs (Combination then Chain, 2 seeds) + kill check; W3 ablations A1–A7 + tempo / recovery
evals; W4 full-data runs (2 suites, ~27 h) + robot (user); W5 writing. GPU: 4 + 7 + 2 runs + seeds ~ 75 wall hours
training + eval.
Implementation (Opus): tokenizer (event-frame selection in the sampler from actions; extra prompt frames through the
existing capture path; grid tokens + PE2D; relative proprio) ~3 days; posterior / prior / window bias / KL / curricula
~2 days; transition statistics + filter (reuse v5 filter) ~1 day; cond interface + U-Net width ~0.5 day; tests + eval
hooks ~1.5 days: ~8 days. Reuses v4/v5 code for the gate, soft rank, time-warp, filter, eval tooling.

## 6. Odds and risks (plain)
P(beat R1 by >= 5 on Combination in low data) ~ 55%; P(above the author checkpoint on full data) ~ 30%; P(accept) ~
35–45% with a clean low-data story + ablations + robot; P(highlight) ~ 8–10% if P1–P6 all hold. Main risks: (1) training
a new latent-variable model from scratch in 5 weeks (posterior collapse, curriculum sensitivity); (2) from-scratch
variance (seeds) on a weak baseline; (3) hindsight leak -> train/test mismatch if beta_KL is too small, or an
uninformative posterior if too large; (4) engineering time (8 days before the first run). Fallback: v5 KSP (warm start,
implemented) runs in parallel on 2 GPUs as insurance; its story ("keys + key-space belief") remains a paper.
