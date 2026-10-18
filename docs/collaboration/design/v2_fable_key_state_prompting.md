# Design v2 (Fable, 2026-10-11): Key-State Prompting (KSP) — complete method spec

Status: method lead's v2 spec after Opus engineering review. User approved C1 direction (2026-10-11 03:54, auto mode).
Opus corrections/open engineering checks are listed at the end and in CORE.md. Code references: upstream
behavior_prompting @96294c3, paths relative to behavior_prompting/train_network/.
Fable additionally verified: transformer_decoder_with_attention.py (cross-attn uses nn.MultiheadAttention, need_weights
always on, so a float memory_key_padding_mask can act as an additive logit bias), utils/prompt_util.py (stride-20 chunking
from t=0, last partial chunk zero-padded), common/sampler.py (prompt read by slice; ndarray index path exists, so
time-warp is implementable), policy/diffusion_unet_policy.py::compute_loss (asserts 'valid_mask' not in batch; per-step
masking must be added).

## 0. Verdicts on Opus' nine review points
1. Ordinal (key-rank) PE replaces absolute PE — ACCEPTED as default; rank from stop-gradient hard decisions; absolute PE as ablation.
2. Scorer must not see absolute position — ACCEPTED: difference features + k=5 conv + 2-layer PE-free transformer (d=256, 4 heads).
3. Precise information argument; forbid self-pairing — ACCEPTED (four leakage channels, §3.1); self-pairing forbidden for ALL variants, including warped/detoured versions of the query episode.
4. Stronger goal-2 story — (a)+(c): recovery data (object-state perturbations + "detour-return") as EC queries for all methods; falsifiable claim: re-localization becomes a K-way key lookup => better generalization to held-out tasks and unseen perturbation types.
5. Hard-concrete may be weak — recipe: hard-concrete + budget Lagrangian (retention <= rho(t)) + temperature annealing + late straight-through hard gates + separate scorer LR + additive log-bias on attention logits (not value scaling); sinks not gated.
6. Candidate density — keep 1 Hz by default; 2 Hz candidates + halved rho as ablation M6.
7. Feasibility masking — per-step mask ACCEPTED; NEW "retime-to-feasible" for speed-type infeasibility.
8. Training protocol — two tiers: Tier 1 fine-tune from author checkpoint (main results/ablations); Tier 2 from scratch (constrained-executor data-use experiment + one clean from-scratch check).
9. Clean-accuracy mechanism — three explicit mechanisms with E0 predictions (§3.3).

## 1. Problem, gap, insight
Notation: demo D = {(o_t, q_t, a_t)} at 20 Hz; o = {agentview, wrist}, q = (ee_pos 3, ee_rot6d 6, gripper 2), a in R^10.
Chunk c_i = (o_20i, q_20i, a_20i:20i+19), n = ceil(T/20) <= 50; token p_i = AttnPool(c_i) in R^768 (no inter-chunk
context). Policy pi(a_t:t+15 | o_t-1:t, q_t-1:t, P): 10 current tokens cross-attend (6 layers) to [4 sinks; P + PE];
output concat + flatten -> FiLM global cond of ConditionalUnet1D (DDIM eps-prediction).
Key set K(D): chunks necessary for the task specification (grasp, release, drawer fully open, knob turned, and their
immediate pre/post states). Transit = the rest. Counterfactual family C(D): same task, same key states, different path,
speed, pauses, executability.

Gap: BPP uses the whole demo as a lookup table (uniform 1 Hz chunks + learned absolute PE + dense cross-attention), so
the prompt carries both what must happen (keys) and how/at what rhythm one demonstrator did it (transit). BPP's own
laundry case shows prompt duration/spatial variation causes spurious cues; its Fig. 5 shows milestone-like attention.
Scripted LIBERO-Gen demos have constant speed (max_pos_speed=0.5) and +-5 cm intermediate variation, making "index/duration
-> milestone" a learnable shortcut; human UMI prompts differ in rhythm and path. HOST quantifies the cost of irrelevant
demo states (0.21 -> 0.45 -> 0.62) but localizes rather than filters and needs an 8B embedder. SimpleICL frames
what-to-follow vs ignore via data protocol + 128 latent queries, without explicit per-chunk keyness, recovery or
feasibility. Existing keyframe methods (Instant-Fold, KEMO, StellaVLA, Big Picture Policies, Keypose Exploration) use rules
or external models. No work lets the policy learn from its action loss which prompt chunks are keys, and uses that
structure for (a) path/rhythm/embodiment invariance, (b) use of infeasible human demos, (c) re-localization after failure.

Insight: **a prompt chunk is a key iff the prompt cannot change there without changing the required action; simulation can
generate same-task prompts that differ everywhere except at keys, so keys need no labels — they are the optimum of the
action loss under an L0 budget — and prompt "time" should be measured in key ordinal, not seconds.**
Formalization: kappa_i = min L(S* \ {i}) - min L(S*), S* the optimal rho*n subset. Under C,
I(a; {p_j}_transit | {p_j}_K, o, q) = 0 => kappa_j = 0 for transit, kappa_i > 0 for keys; any budget-L0-optimal selector
outputs {i: kappa_i > 0}. On BPP's natural distribution this independence fails via four leakage channels (§3.1).

## 2. Method
### 2.1 Overview (Fig. 2)
(a) prompt chunk sequence with learned keyness bar; keys highlighted; three counterfactual prompts aligned at keys,
diverging in transit. (b) BPP chunk pooling (unchanged) -> Key-State Scorer (content + differences + relative context ->
log alpha_i) -> hard-concrete gate z_i -> (1) additive bias log z_i into cross-attention logits, (2) hard-decision cumsum
-> key rank r_i -> ordinal PE replacing absolute PE -> BPP's 6-layer decoder over [sinks; kept keys] -> FiLM diffusion
decoder (unchanged). (c) training signal: same (o, a) target with four counterfactual prompts; per-step feasibility mask
and EC recovery segments on the query side. (d) inference: human/infeasible prompt -> K keys cached -> mid-episode bowl drop
-> K-way attention jumps from release back to grasp; inference cost n -> K.

### 2.2 Key-State Scorer (~1.3M params)
Location: PairPromptObsEncoder.forward, inside prepare_prompt_tokens(), after drop_tokens and BEFORE adding PE.
Input P (B_p x n x 768), padding mask. Layers: (1) x_i = GELU(LN(Linear_2304->256([p_i; p_i - p_i-1; p_i+1 - p_i])))
(zero differences at the ends); (2) Conv1d(256,256,k=5,pad=2,groups=4) + residual + LN; (3) 2 x TransformerEncoderLayer
(d=256, nhead=4, ffn=512, GELU, pre-LN, dropout 0.1), NO positional encoding, src_key_padding_mask; (4) Linear_256->1 ->
log alpha_i, bias init +4.0 (gates almost open). Content-based by construction; query-independent; computed once per prompt.

### 2.3 Hard-concrete gate and additive attention bias
Train: u~U(0,1), s_i = sigmoid((log u - log(1-u) + log alpha_i)/beta), z_i = clamp(s_i(zeta-gamma)+gamma, 0, 1),
gamma=-0.1, zeta=1.1, beta annealed 2/3 -> 1/3. pi_i = P(z_i != 0) = sigmoid(log alpha_i - beta log(-gamma/zeta)).
Inference: z_hat_i = clamp(sigmoid(log alpha_i)(zeta-gamma)+gamma, 0, 1), keep_i = 1[z_hat_i > 0.5].
Application: b_i = log(z_i + 1e-6); float memory_key_padding_mask (B x (4+n)): sinks 0, chunks b_i, padding -1e4, passed to
prompt_with_obs_decoder. At inference drop keep_i = 0 chunks from memory (shorter cache).
Why additive bias, not value scaling: value scaling keeps softmax normalization (the model can compensate by sharpening)
and gradients flow only through values; the additive bias renormalizes mass onto other chunks/sinks, gives rich gradients
through 6 layers x 8 heads x 10 queries, and is consistent between soft and hard. Sinks are not gated (they absorb excess mass).

### 2.4 Ordinal (key-rank) PE
k_i = 1[z_i > 0.5] (stop-gradient); r_i = sum_{j<=i} k_j - 0.5(1 - k_i). Table E (51 x 768), E[k] = prompt_pos_emb[k-1]
for k >= 1, E[0] = 0; PE_i = lerp(E[floor r_i], E[ceil r_i], frac r_i); replaces prompt_tokens + prompt_pos_emb[:, :T].
prompt_current_obs_pos_emb unchanged. With all gates open r_i = i+1 => identical to pretrained PE => step 0 == BPP.
Sparse gates => prompt time counted in key ordinal; path length, speed, pauses are structurally invisible. Repeated similar
keys distinguished by rank and content. Rank depends on other gates — intended inductive bias: the gate must keep a
consistent key count across same-task demos for the actor to use rank, so cross-demo consistency emerges without a loss.
Optional (ablation only): coarse bucket of dt since previous kept key. Normalized time t_i/T forbidden (it is a shortcut).

### 2.5 Loss, Lagrangian, optimization
Per-sample action loss with feasibility mask: l = sum_k m_k ||eps_hat_k - eps_k||^2 / max(sum_k m_k, 1), k = 0..15;
remove `assert 'valid_mask' not in batch` in compute_loss and add batch['action_mask'] (B, 16).
Budget: C = (1/n) sum_i pi_i - rho(t); L = mean(l) + lambda * C; dual ascent lambda <- clip(lambda + 0.02 C, 0, 10) per step
(lambda in training state, not EMA; all-reduce C under DDP). Report rho* in {0.25, 0.35, 0.5, 1.0}.
Optimizer: backbone lr 5e-5 (3e-5 for fine-tuning allowed), scorer and E table lr 2e-4, wd 1e-6, betas (0.95, 0.999),
clip_grad_norm 0.3 (log pre-clip norms; M3 vs M0 should be comparable), EMA includes scorer.

### 2.6 Data generation and augmentation
B1 time-warp (online, prompt only): monotone index map with 2–5 segments, speed factor ~LogUniform(0.5, 2.5); with p=0.5
insert 1–3 pauses of U(0.5, 3) s (repeated frames, zero/hold actions); random chunk-grid offset phi in {0..19}. Implement in
sample_sequence_with_pair_prompting via the ndarray index path; obs at nearest original frame every 20 warped steps; actions
aggregated from raw deltas (sum positions, compose rotations, last gripper). Speed-ups exceed the executor limit =
"over-speed infeasible transit". Identical on real UMI data.
B2 detour demos (offline regeneration with generate_demonstrations.py): per move_from_to stage, 1–3 waypoints with lateral
offset U(-0.25, 0.25) m, lift U(0, 0.30) m, orientation +-30 deg; segment max_pos_speed ~ U(0.2, 1.2) m/s (check OSC
output_max); p=0.3 dwell U(0.5, 2) s at a waypoint; keep the pregrasp entry (last 5 cm along approach), grasp/place poses and
target_pos_variation_range=0.03; predicate-verified; 10 per training task from NEW initial states; log waypoint times,
speeds, envelope violations. Chain ~3.1k, Combination ~1.6k demos.
B4 recovery data (offline, query-only, is_task_error_correction=True, training tasks only): P1 grasp slip (force open
0.2–0.5 s after close); P2 target displaced 3–8 cm during approach; P3 drop during transport (teleport to random table spot,
open gripper); P4 recoverable first-step effect reversal (e.g. plate pushed back). Scripted continuation from sim state;
4–6 per task; log t_p and next-unsatisfied-predicate sequence (analysis only). Detour-return: B2 demos as queries with the
outbound half of each detour segment masked (m_k = 0) so only "return from an arbitrary waypoint to the next key" is supervised.
All methods receive the same EC data.
B3 sampling: prompt pool per task = natural non-EC demos ∪ detour demos, B1 applied online with p=0.5; 50% natural / 50%
detour prompts. Self-pairing forbidden (prompt source episode != query source episode, incl. warped versions) for all
variants — declared deviation from upstream. Query pool = natural + EC (+ detour-return); EC never used as prompts.

### 2.7 Feasibility (C)
Labels: sim proxy = executor envelope; real = RML63 IK solvability, joint limits, joint-speed limits, self-collision (per frame).
(1) per-step mask (main); (2) retime-to-feasible (main): stretch speed-only-infeasible segments until |delta| <= v_max so they
become valid queries; (3) high-noise-only use (X-Diffusion-style, ablation).
Value of infeasible demos: full use as prompts; near-key frames are almost always feasible and most valuable; demo-level
filtering can delete whole tasks while masking preserves task coverage (BPP's main driver); retime recovers speed-type frames.

### 2.8 Inference
prompt -> pooling -> scorer -> keep -> drop non-kept, integer ranks and PE -> cache [sinks; kept]. Each step: BPP's normal
cross-attention. Re-localization readout: last-layer attention averaged over heads and the 10 query tokens, K-way
distribution, argmax = current key. No FSM, threshold, stop or monotone prior.

### 2.9 Schedule (Tier 1 fine-tune; Chain 3 epochs ~ 8k steps @ global batch 600; Combination 6 epochs)
0–10%: rho = 1.0, beta = 2/3 (pure BPP adaptation to augmented prompts, no self-pairing, ordinal PE == absolute PE).
10–50%: rho linear to rho* (default 0.35). 50–100%: rho fixed; beta 2/3 -> 1/3; from 70%, 50% of batches use deterministic
hard gates with straight-through. Periodic rollouts use deterministic gates.

## 3. Why it learns, why it does not collapse
3.1 Four leakage channels of transit on BPP's natural distribution: (i) generator-induced path–goal correlation (arc points
to the target); (ii) timing/stage index (constant speed + absolute PE); (iii) shared executor dynamics (prompt speed predicts
query speed; human speed != robot speed); (iv) self-pairing copy. B2 randomizes (i); B1 + ordinal PE remove (ii); B1 speed
changes with a fixed-speed query executor remove (iii) (= embodiment invariance); banning self-pairing removes (iv).
3.2 Gradients: dL/dz_i sums over layers/heads/queries of dL/dlogit_i / (z_i + eps). Useful chunks are defended by the
action loss; the budget pushes all down equally => equilibrium keeps the most useful rho*n. Under C transit utility is zero
=> pruned first; without augmentation transit has small utility => the gate may keep transit and prune weak keys. Augmentation
defines what is useless; the gate removes it (M1 vs M2 vs M3). No "ignore the prompt" collapse: tasks are not inferable from
the initial observation; there is no auxiliary invariance loss. No starvation: one scalar constraint.
3.3 Why held-out success should rise: (1) temporal shortcut removed (held-out two-step compositions put the second step at
new times) — test E0.2 time-warp >= 10 pt drop; (2) decorrelated readout -> compositional generalization (target read from
the release key, not the arc) — test E0.2 detours; (3) less inference-time distraction (after deviation the current
observation resembles a transit chunk) — test E0.4. Honest expectation: clean +3–8 pt; ~0 if H0 dominates; stress axes carry the paper.
3.4 Diagnostics to log: retention vs rho(t), lambda trajectory; MI(keep, index) vs MI(keep, event proximity), chunk-permutation
test; prompt-sensitivity gap = l(wrong-task prompt) - l(correct prompt), M3 >= 0.8 x M0; cross-demo key-count variance and
kept-set Jaccard across epochs; stochastic vs deterministic gate rollout gap; pre-clip gradient norms vs M0; event recall of
kept chunks (analysis-only predicates/gripper events, target >= 0.8).

## 4. Goal 2 mechanism
BPP failures after perturbation come from (i) actor competence in OOD failure states, (ii) pre/post-state ambiguity,
(iii) distraction by similar transit chunks. (iii) solved structurally by the gate (K-way lookup over grasp/release/effect
keys); predicted: re-localization accuracy M3 >> M0 and lower wrong-subgoal rate. (ii) partly solved by kept effect states;
tiny visual effects (knob) remain a stated limitation. (i) solved by data equally for all methods (B4 + detour-return EC).
Falsifiable claim: with recovery data generated only on training tasks and only some perturbation types (P1/P3), KSP
generalizes recovery better to the 10 held-out tasks and unseen types (P2/P4). Not done: hard gating/FSM/thresholds/
monotone priors; self-referential consistency losses. Optional only if re-localization is the bottleneck: sim-predicate
"next key" auxiliary classification (external signal; not in the main method because real data has no predicates).
Metrics: RSR, recovery time, re-localization accuracy, wrong-subgoal rate, failure categories (i)/(ii)/(iii).

## 5. Relation to closest work; contributions
BPP: same data/backbone/decoder; adds a 1.3M scorer, a 51x768 rank table and a budget; reduces exactly to BPP at rho = 1.
HOST: localization with an 8B embedder vs our in-policy sparse selection. SimpleICL: implicit 128-query bottleneck via data
protocol vs our explicit sparse interpretable cacheable per-chunk bottleneck with an identifiability argument.
Instant-Fold/KEMO/Big Picture/StellaVLA/Keypose Exploration: rule/VLM keyframes vs learned from action loss, incl. tasks
without gripper events. ATK: spatial keypoint mask via policy loss, no counterfactual signal. X-Diffusion/UMI filtering/
FeasibleCap: demo-level filtering or high-noise use vs per-step mask + retime + full prompt use. Wen 2020/2021, de Haan
2019, PTP [memory]: history shortcuts vs our prompt shortcuts.
Contributions: (1) behavior-prompted policies entangle specification with path/timing via four leakage channels;
structure-vs-redundancy as budgeted selection, identifiable under counterfactual prompts. (2) Key-State Prompting: a
query-independent gate trained only through the action loss under a retention budget, with prompt time measured by key
rank; discovers keys without labels, compresses prompts ~3x, reduces exactly to BPP. (3) Counterfactual demonstration
protocol (time-warps, detours, infeasible transit, recovery continuations) + feasibility-masked and retimed imitation.
(4) LIBERO-Gen gains over BPP on held-out tasks and large gains under perturbed prompts, a constrained executor with ~30%
infeasible demos, and mid-episode failures, with a new re-localization metric [+ real UMI/RML63].

## 6. Experiments
6.1 E0 (week 1, author checkpoints, no training): E0.1 failure taxonomy; E0.2 prompt perturbation sensitivity (global
0.5x/2x, segment speeds, pauses, delete transit vs delete event chunks (oracle, diagnostic), another natural demo, detours
if B2 ready) — pass if any temporal/path perturbation drops >= 10 pt; E0.3 baseline recovery P1/P2/P3 (RSR <= 60% => room
for goal 2); E0.4 attention statistics; E0.5 wrong-task prompt sensitivity; E0.6 engineering probes (B2 throughput, float
key_padding_mask unit test, 2 Hz memory/time cost). If none passes -> re-center on constrained-executor data use and
compression, or fall back to C3.
6.2 Tier 1 fine-tune (weeks 3–4): ~5 h wall per variant for both benchmarks. M0 BPP fine-tune (no self-pairing); M1 +B1/B2
dense absolute PE; M2 gate + ordinal PE without augmentation; M3 full; M4 uniform/random subsample to M3's token count +
ordinal PE (critical control); M5 gripper-event heuristic keys + ordinal PE; M3-absPE; M3-rho {0.25, 0.5}; M0+EC / M3+EC;
M6 2 Hz (if time). M0/M3 3 seeds. ~75 wall hours. Kill signal after the first M3 run: event recall < 0.6 at rho 0.35, or
MI(keep,index) >> MI(keep,event), or prompt-sensitivity gap < 0.5 x M0, or clean < M0 - 3 pt with absPE also failing ->
fallback: M1 story + scorer initialized by 1-epoch regression on gripper events / offline consensus, then released.
6.3 Tier 2 from scratch (weeks 4–5): constrained executor v_max = 0.3 m/s (|dpos| <= 0.015 m/step), workspace box
z <= table + 0.35 m, |y| <= 0.30 m, x such that natural demos ~100% inside and detour arcs violate; clip-and-clamp wrapper
(fault-freeze 10 steps as stress ablation); demonstrator = natural + detours up to 1.2 m/s; ~30% infeasible demos,
task-correlated. Groups: BPP(all) / BPP(filtered) / BPP(masked) / Ours(mask+gate) / Ours(mask+retime+gate) ~47 wall h; clean
from-scratch M0 and M3 ~10 h. Predicted BPP(all) < BPP(filtered) < BPP(masked) < Ours.
6.4 Recovery protocol: B4 (P1/P3 + detour-return) on training tasks; test (a) train tasks seen types, (b) held-out tasks seen
types, (c) held-out tasks unseen types (P2/P4). Controls M0, M0+EC, M2, M3+EC.
Total ~130 wall hours training + 30–60 h evaluation.

## 7. Risks and decisions
Risks: ordinal PE instability early (run M3-absPE in week 3); slow hard-concrete learning (budget guarantees sparsity but may
prune wrongly; fallback heuristic init); B2 regeneration time unknown (fallback B1 + constrained executor); small clean gains
(H0); real UMI critical path. Decisions: approve ordinal PE default and self-pairing ban; approve two-tier protocol;
availability of author's full 50 demos/task; RML63 reach/joint-speed limits and typical UMI hand speed; pilot UMI per-frame
infeasibility stats; compute priority (drop M6, fault mode, retime variant first). BPP revised title still unverified.

## Opus engineering review of v2 (2026-10-11) — corrections to apply during implementation
1. In BPP training each query sample carries its own prompt (prompt batch = receding batch = 100), not B_p = 1; the scorer
   runs on (B, n) — negligible cost, but tensor shapes in the code must follow this.
2. B1 slow-down (s < 1) needs action SPLITTING (repeat frames, divide position deltas, slerp rotations), not only summation;
   aggregate in raw (un-normalized) action space before the normalizer; gripper channel takes the last value.
3. B2/B4 regenerated demos must match the existing dataset format (image resolution: generator default 128 vs policy 224
   input; camera names; HDF5 layout/canonical conversion) — verify in E0.6 before generating thousands of demos.
4. float key_padding_mask: could not be unit-tested in Opus' sandbox (no torch); must be tested on the server in E0.6
   (weights ~0 for z = 0, gradient w.r.t. z non-zero, works through TransformerDecoderWithAttn with need_weights=True,
   bf16 autocast).
5. Evaluation budget: every condition (clean, 3 prompt perturbations, 3 recovery perturbations, wrong-task) x 2 benchmarks x
   ~11 variants is large; measure the wall time of one 500-trial evaluation in E0 and prune the matrix accordingly.
6. Our earlier R1 tools (tools/evaluate_author_bpp.py, evaluate_formal_bpp.py) are reusable for E0 with author checkpoints.
