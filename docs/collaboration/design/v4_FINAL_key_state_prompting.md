# Design v4 FINAL (Fable, 2026-10-11): Key-State Prompting = adaptive rate allocation of the behavior prompt

Status: FINAL spec for implementation (after independent AC review of v3 and the user's requirement of a major A/B
redesign). Implemented on branch cvpr27-dev under `implementation/ksp/`. Chinese original preserved.

## 0. Verdicts
All 9 AC technical flaws accepted. v3's Ground, memory, 2 Hz, temporal encoder, transition, approach/tconv, FiLM widening,
retime are deleted (retime only as a real-robot data option). Opus' synthesis (rate allocation + detail tokens + symmetric
reader) accepted as the main line with four corrections:
1. Detail tokens and the symmetric reader are two axes of ONE idea iff (i) they enter memory through the SAME gate z_i;
   (ii) prompt and query share the SAME pooling module; (iii) both -6 biases are RAMPED to 0 on a schedule.
2. The load-bearing claims are gate + ordinal time + counterfactual data + R-D curve + recovery lookup + infeasible-data
   use; detail/symmetric reading are staged (A2, B) with go/no-go. Main risk of detail tokens: overfitting the prompt
   scene's spatial layout.
3. Soft rank equals absolute index only with deterministic gates (unit tests in eval mode).
4. lambda is not length-normalized and needs no dual ascent / all-reduce; fixed-lambda sweep gives the R-D curve.
Optional ablation only: nested gates z_{i,r} = z_i * z'_{i,r} priced by lambda_d (two-level R-D).

## a. Insight, formalization, title, figures
Insight: tokens of a behavior prompt should be spent on key states, not on seconds — which moments deserve a token and how
much spatial detail each deserves are decided by the action loss under per-key pricing; prompt time is counted in key
ordinal, so the demonstrator's rhythm, path and embodiment are structurally invisible and re-localization after failure
reduces to a K-way lookup.
Formal: L(theta; S) optimal action loss seeing candidate subset S under the counterfactual prompt distribution C (same task,
same key content; path/rhythm/executability randomized). S is action-sufficient if min L(S) = min L([n]); i ~ j
(redundancy-equivalent) if swapping them in any action-sufficient set leaves L unchanged. Proposition: under C transit content
is conditionally independent of query actions, so for small lambda > 0, argmin_S min_theta L(theta;S) + lambda|S| is the
minimal action-sufficient subset (unique up to redundancy equivalence); increasing lambda moves along the R-D curve. Ratio
budgets depend on n hence on rhythm (violating invariance); per-key pricing lambda * sum pi_i does not. Event recall
evaluated with ±1 s tolerance.
Framing: control-driven keyframe discovery (action sufficiency, not visual saliency).
Title: "Count Keys, Not Seconds: Action-Sufficient Key States for Behavior Prompting" (alt. "Which Frames Teach a Robot?").
Fig. 1: R-D curve — x = kept-token fraction (10/20/30/50/100%), y = held-out success; curves: learned gate (lambda sweep),
uniform, random, gripper events, BPP-attention top-K (training-free); inset: three same-task prompts with different
rhythm/path compressed to the same keys.
Fig. 2: (a) Key-State Compiler: 1 Hz candidates -> reused ViT + AttentionPool -> base token p_i; penultimate-layer patches of
the same frame -> shared DetailPool -> R detail tokens; PE-free scorer -> hard-concrete z_i -> base and detail share the
log z_i bias; soft rank r_i = sum_{j<=i} z_j -> interpolated PE. (b) Key-State Reader: queries = 10 BPP current tokens + R
current detail tokens (same DetailPool) -> reused 6-layer decoder over [sinks; key groups] -> 10 output tokens into FiLM
unchanged; side panel: K-way progress readout q_t. (c) unchanged diffusion decoder.

## b. Architecture (prompt batch 1 in training and inference, query batch B = 100, d = 768, n <= 50 candidates, R = 4)
b.1 Reused unchanged: two ViT-B/16 (vit_base_patch16_clip_224.openai, one per camera, global_pool=''), RGB
key_projection_map (Identity), low-dim projections, AttentionPoolLatent (base pooling), prompt_pos_emb (-> init of table E),
prompt_current_obs_pos_emb, 4 sinks, 6-layer prompt_with_obs_decoder, the whole UNet; global_cond stays 15360.
b.2 New parts:
| name | shape / params | init | insertion |
| penultimate hook | none | — | TransformerObsEncoder: forward hook on each key_model_map[key].blocks[-2], output (B*T,197,768) BEFORE vit.norm; forward also returns patch_tokens[key] = hook_out[:,1:] reshaped (B,T,196,768) |
| LN_pen | 768x2 | copied from vit.norm weight/bias | LayerNorm on hook output |
| camera type embedding e_cam | 2x768 | 0 | added to that camera's patch tokens |
| DetailPool | timm AttentionPoolLatent(in_features=768, latent_len=R=4, num_heads=8, mlp_ratio=2, pool_type='') ~4.7M | timm default | input LN_pen(patch)+e_cam concatenated over cameras (.,392,768) -> (.,R,768); SHARED by prompt and current obs |
| Scorer | Conv1d(768->768,k=5,groups=8) + Linear(2304->256)+GELU + 2 x TransformerEncoderLayer(d=256,4 heads,FFN 512, no PE) + Linear(256->1) ~1.3M | last bias +4 | input base tokens p_i WITHOUT PE plus differences p_i - p_{i-1}, p_{i+1} - p_i; output log alpha (1,n) |
| table E | 51x768 | E[k] = prompt_pos_emb[k-1] for k=1..50; E[0] = prompt_pos_emb[0] | replaces prompt_tokens + prompt_pos_emb[:, :T] |
| e_base, e_detail, e_qdetail | 1x768 each | 0 | type embeddings |
| e_slot | Rx768 | N(0, 0.02) | detail slot embedding (shared by prompt and query side) |
| b_det, b_q | scalars | 0 | learnable offsets added to scheduled beta_det(t), beta_q(t) |
| pose-missing embeddings | 2x768 | 0 | replace ee_pos/ee_ori input tokens under modality dropout |
~6M new params; new hyperparameters: lambda, R, ramp fraction, new-part LRs.

b.3 Compiler (new A) in PairPromptTransformerTokenizer.forward (prompt branch):
1. 1 Hz candidates, prompt_chunk_n_actions = 20, pad_end_prompt_actions = zeros (unchanged).
2. Base token: original AttentionPool over {agent CLS, wrist CLS, ee_pos, ee_ori, gripper, Mlp(20x10 actions)} -> p (1,n,768).
   Absolute-pose modality dropout: in training with p = 0.3 replace the ee_pos/ee_ori input tokens by learnable missing embeddings.
3. Detail tokens: per candidate frame, both cameras' patches (1*n, 392, 768) -> DetailPool -> d (1,n,R,768).
4. Scorer -> log alpha (1,n).
5. Gate: u~U(0,1), s_i = sigmoid((log u - log(1-u) + log alpha_i)/beta), z_i = clamp(s_i(zeta-gamma)+gamma, 0, 1),
   gamma = -0.1, zeta = 1.1; pi_i = sigmoid(log alpha_i - beta log(-gamma/zeta)). Eval: z_hat_i = clamp(sigmoid(log alpha_i)
   (zeta-gamma)+gamma, 0, 1), keep_i = 1[z_hat_i > 0.5].
6. Soft rank: r_i = sum_{j<=i} z_j (stochastic z in training, keep in eval); PE_i = (1-f_i) E[floor r_i] + f_i E[ceil r_i],
   f_i = r_i - floor r_i, ceil r_i <= 50. Gradient flows through r_i back to z (no stop-grad).
7. Memory (PairPromptObsEncoder.forward): M = [sinks(4); for i = 1..n: p_i + PE_i + e_base, d_{i,1..R} + PE_i + e_detail +
   e_slot[r]] -> (1, 4 + n(1+R), 768), expanded to B in training.
8. Float memory_key_padding_mask (B, 4 + n(1+R)): sinks 0; base columns log(z_i + 1e-6); detail columns log(z_i + 1e-6) +
   beta_det(t) + b_det; padding -1e4. Eval: drop all columns with keep_i = 0 (shorter cache).
9. UMI: cameras main/ultrawide, no ee_pos/ee_ori tokens; otherwise identical.
b.4 Reader (new B), query branch of the same forward:
1. 10 BPP current tokens (2 frames x 5 modalities) + prompt_current_obs_pos_emb (unchanged).
2. Current detail tokens: latest frame, both cameras' patches (B, 392, 768) -> SAME DetailPool -> (B, R, 768) + e_qdetail + e_slot.
3. tgt = [10 BPP tokens; R detail queries] (B, 10+R, 768). Float tgt_mask ((10+R)x(10+R)): block [0:10, 10:10+R] = beta_q(t) +
   b_q, else 0 (BPP tokens reading detail queries is gated; detail queries read BPP tokens and each other freely).
4. Reused 6-layer decoder: self-attention with tgt_mask, cross-attention to M with the float key-padding bias.
5. Output: only the first 10 tokens, concatenated with the 10 receding tokens and flattened -> 15360 -> UNet ((c) unchanged).
   Detail-query outputs discarded.
6. Readout q_t (analysis only, stop-grad): last-layer cross-attention averaged over 8 heads and the first 10 rows = a_t;
   q_t(k) = sum_{c in cols(k)} a_t(c) / sum_{k'} sum_{c in cols(k')} a_t(c), cols(k) = base + detail columns of kept key k,
   excluding sinks and dropped columns.
b.5 Bias schedule: beta_det(t) = beta_q(t) = -6 + 6 min(1, t/(0.2 T)); offsets b_det, b_q init 0. Unit tests: eval mode,
log alpha = +4 (z_hat = 1), beta = -inf => global_cond equals BPP elementwise (< 1e-4, fp32); beta = -6 => max diff < 1e-2.

## c. Losses, hyperparameters, optimization
l_b = sum_{k=0}^{15} m_{b,k} ||eps_hat - eps||^2 / max(sum_k m_{b,k}, 1) (m = per-step feasibility mask; all ones on clean data);
self-pairing weight s_b = 0 if query b's episode == prompt's episode (incl. warped versions), else 1;
L_act = sum_b s_b l_b / max(sum_b s_b, 1); L_gate = lambda(t) sum_{i=1}^{n} pi_i (NOT divided by n); L = L_act + L_gate.
lambda* sweep {1e-4, 3e-4, 1e-3, 3e-3} (Chain first; add 1e-2 if 3e-3 still keeps all). lambda(t): 0 on [0, 0.1T), linear to
lambda* on [0.1T, 0.4T), then constant. beta: 2/3 before 0.4T, linear to 1/3 on [0.4T, 0.7T); on [0.7T, T] deterministic hard
gates keep_i forward with sigmoid straight-through backward, integer ranks. DDP: each GPU has its own prompt and L_gate; normal
gradient averaging; no all-reduce needed.
Optimizer groups: pretrained params lr 3e-5; new parts (scorer, DetailPool, LN_pen, embeddings, b_det, b_q) lr 2e-4; table E
lr 5e-5; wd 1e-6; betas (0.95, 0.999); clip_grad_norm 0.3 unchanged; EMA over the whole model; bf16. T: Chain 3 epochs
(~8k steps @ global 600), Combination 6 epochs.

## d. Data
B1 time-warp (online, prompt only, raw SE(3) action space): (1) split into 2–5 segments with speed s ~ LogUniform(0.5, 2.5);
(2) speed-up s > 1: warped step j covers original steps [round(js), round((j+1)s)); position deltas summed, rotation deltas
composed in time order (rot6d -> matrices -> product -> rot6d), gripper = last; (3) slow-down s < 1: each original step split
into m = ceil(1/s) sub-steps, position delta / m, rotation = m-th root (axis-angle / m), gripper repeated; (4) with p = 0.5
insert 1–3 pauses of U(0.5, 3) s (repeat frame, zero deltas, hold gripper); (5) grid offset phi ~ U{0..19}: drop the first phi
warped steps before chunking by 20; (6) obs/proprio at the original frame corresponding to each chunk start (cumulative
index rounded). Unit test: s = 1, no pauses, phi = 0 reproduces the original chunks. Applied to each prompt with p = 0.5.
Out-of-range test values: 0.25x, 4x, pauses 5–8 s, 6–8 segments, real human rhythm.
B2 detours (conditional): 3-day probe on 5 tasks x 20 demos (1–3 waypoints, lateral ±0.25 m, lift 0–0.3 m, speed
0.2–1.2 m/s, grasp/place and pregrasp segments unchanged, new initial states); if predicate success >= 80% and <= 2 min/demo
per worker -> 10 per training task, prompt pool 50% natural / 50% detour; otherwise drop B2.
EC (query-only, is_task_error_correction = True, training tasks only): P1 grasp slip (force open U(0.2, 0.5) s after close;
planner continues from the current state); P3 drop during transport (teleport to a random reachable table spot and open;
continue). 4 per task per type; record t_p. P2 (target displaced 3–8 cm) and P4 (effect reversal) only for testing,
including on held-out tasks. All baselines receive the same data.
Feasibility labels (constrained-executor proxy, Tier 2): envelope |dpos| <= 0.015 m/step, |drot| <= 0.05 rad/step, workspace
box (z <= z_table + 0.35, |y| <= 0.30, x range containing all natural demos); out-of-envelope frames m = 0; any violation =
infeasible demo; execution wrapper clips+clamps and counts violations.
Self-pairing: compare metadata.episode_indices; s_b = 0 (no resampling).

## e. Inference and readout
prompt -> 1 Hz chunks -> ViT (penultimate hook) -> base/detail -> scorer -> keep -> drop non-kept columns, integer ranks,
cache M (<= 4 + K(1+R)). Each control cycle: 2 frames -> 10 tokens + R detail queries from the latest frame -> decoder ->
10 tokens -> FiLM -> DDIM 16 steps -> execute 12. No decision logic after failures; q_t logged each step; offline,
simulator predicates convert it to re-localization accuracy and wrong-subgoal rate. Report stochastic vs deterministic gate
rollout gap.

## f. Staged validation and matrix (<= 100 wall hours of training on 6 GPUs)
W1 (no training): E0.1 failure taxonomy; E0.2 out-of-range rhythm/path perturbations; E0.3 baseline recovery; training-free
pruning curves on the author ckpt (BPP-attention top-K = per-chunk attention mass averaged over all query frames of other
same-task demos; uniform; random; gripper events; K in {10, 20, 30, 50, 100}%); unit tests; B2 probe.
Each group = fine-tune on both benchmarks ~5 h wall:
R0 author ckpt (reference); M0 original pipeline fine-tuned for the same steps; M1 = M0 + self-pairing mask + pose dropout +
B1 (+B2), go if clean >= R0 - 2; A1 x 3 lambda = M1 + scorer/gate/soft ordinal PE, go if some lambda keeps <= 35% with
clean >= M1 - 1, <= 30% tokens retain >= 98% of full success, event recall >= 0.8 (±1 s), MI(keep,event) >> MI(keep,index),
out-of-range rhythm drop <= 3; A2 = A1 + detail tokens (memory side only), go if Combination >= A1 + 2 or wrong-object /
wrong-place failures -30%, else drop; B (Full) = A2 + symmetric detail queries, go if >= A2 + 1 or faster convergence, else
revert to A2. Controls: uniform-K, random-K, gripper-K, BPP-attention-K (same K, same ordinal PE); A1-absPE; A1-ratio budget;
no-detail = A1; no-symmetric = A2; learned gate must beat the strongest heuristic by >= 5. Recovery: M1+EC, Full+EC (train
P1/P3; test P2/P4 + held-out), go if RSR >= +15 or re-localization >= +20. Seeds: M1 and Full +2 each. ~19 groups ~95 h.
Tier 2 constrained executor (from scratch, Combination only: BPP(all) / BPP(filtered) / Ours ~11 h) is a stretch.
Prompt-surgery causal tests (swap transit keep keys / swap keys) on Full, no training.

## g. Novelty and contributions
vs BPP: from one CLS token per second + absolute seconds + flat lookup to action-sufficiency-allocated key-state token groups
+ ordinal time + symmetric multi-granularity matching; must beat training-free BPP-attention top-K (Fig. 1).
vs MatchingPolicy (2608.16715): frozen VFM dense correspondence + CoTracker keypoint graph; we do no explicit correspondence.
vs Keyframe-Focused IL (Wen 2021): action-defined keyframes for weighting history BC; we L0-select on the prompt by action
sufficiency and count time in key ordinal. vs HOST: external DTW/TCC progress alignment with dense windows. vs SimpleICL: fixed
latent queries over the whole video. vs GMP / Big Picture Policies: no memory module; re-localization is a K-way content lookup.
Contributions: (1) behavior-prompt representation as rate allocation; per-key-priced L0 optimum under counterfactual prompts is
the minimal action-sufficient subset (up to redundancy equivalence); four leakage channels of BPP. (2) Key-State
Compiler/Reader: gated multi-granularity key token groups with ordinal time and symmetric reading, trained only by the action
loss, starting identical to BPP. (3) Counterfactual prompt protocol (time-warp, detours, EC) + per-step feasibility masks so
infeasible demonstrations' keys remain usable. (4) R-D curve, out-of-range invariance, prompt-surgery causality, recovery
lookup, constrained executor and real-robot results.

## h. Risks and kill signals
Gate never closes / closes randomly at all lambda: check sign distribution of dL_act/dz_i, event recall, MI; fallback: 1-epoch
regression of the scorer onto gripper events. Detail overfits prompt layout: if A2 < A1 - 2 on both benchmarks drop it; monitor
detail-column attention mass. Soft-rank jitter: monitor rank variance of the same prompt across steps (zero in the hard phase).
M1 insensitive to out-of-range perturbations: structural-invariance claim loses its contrast; re-center on R-D/compression/
recovery/infeasible data. Prompt-sensitivity gap < 0.5 x M1: actor ignores prompt — stop and investigate. Engineering overrun:
A1 alone is a paper (v2 story); A2/B are increments.
