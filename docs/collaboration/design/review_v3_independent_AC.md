# Independent AC review of v3 (2026-10-11, fresh Opus reviewer agent, CVPR-highlight bar)

Verdict: v3 regresses in insight-per-module; borderline/weak reject as written ("pile of modules; gains from data").
Scores (v3 / slimmed v4): novelty 5/6.5, insight 5/7, soundness 4/6.5, 5-week feasibility 2/6, expected convincingness 4/6.

Strongest single insight (from v2): a demo frame is key iff removing it raises the action loss; an action-loss-only
rate-distortion (L0) bottleneck on counterfactual prompts discovers keys without labels; prompt time counted in key
ordinal makes rhythm/path/embodiment structurally invisible; re-localization becomes a K-way lookup.
Framing: "control-driven demonstration keyframe discovery" (action sufficiency, not visual saliency). Fig. 1 = a
rate-distortion curve (tokens kept vs success) with learned / uniform / random / gripper heuristic / BPP-attention pruning.
Titles: "Which Frames Teach a Robot? Action-Sufficient Keyframes for Behavior Prompting"; "Count Keys, Not Seconds".

Technical flaws found:
1. Ratio budget (1/n) sum pi <= rho conflicts with invariance: time-warp/detours increase n and hence the allowed key count;
   identifiability only holds if budget == true key count; adjacent redundant frames => identifiable only up to
   equivalence classes. Fix: price per key (L = loss + lambda * E[#keys], no length normalization), sweep lambda for an R-D
   curve; theorem = minimal sufficient subset up to redundancy equivalence; event recall with ±1 s tolerance.
2. "Step 0 == BPP" broken by 2 Hz/overlap + PE rows 51–100 copied, approach/tconv tokens entering AttentionPool softmax,
   pose dropout. Fix: stay 1 Hz; unit test global_cond equality (<1e-4) with gates open; reproduce ~86.8%.
3. Ground: last-layer CLIP patch tokens receive no gradient in BPP (only CLS used) and localize poorly; 7x7 bank on
   128->224 upsampled images ~18 px cells vs 10–20 px objects; bank size inconsistent (K≈17–35 at rho 0.35; ~9.8k soft at
   2 Hz); double zero-init (g2 out-proj and g4 FiLM columns) is a gradient saddle; appearance correspondence is ambiguous
   for two identical bowls. Fix: remove from main method; reconsider only if E0.1 shows >=30% spatial mislocalization,
   with frozen DINOv2/RADIO penultimate features and a zero-training PCK probe first.
4. Memory: copycat (memory says "grasped" after a drop -> continue to place = anti-recovery); stale EMA cache + EMA/online
   mismatch; LIBERO-Gen is essentially Markov; pre-empted by GMP (2604.18933) and Big Picture Policies (2602.15010). Remove.
5. q (head/token-averaged last-layer attention, dominated by sinks) used as Ground bias = self-referential coupling. Make q
   analysis-only, stop-grad.
6. Hard stop-grad rank shifts all later PEs when one gate flips (loss spikes, no gradient); half-integer rank aliases with
   transition PE. Fix: soft rank r_i = sum_{j<=i} z_j with interpolated PE (== i when gates open); last 30% deterministic
   hard gates; report stochastic vs deterministic rollout gap.
7. Code facts: ONE prompt per batch shared by 100 queries (BatchedByTaskDataset) — Opus' earlier correction was wrong;
   lambda dual ascent must all-reduce over 6 GPUs; self-pairing ban = mask queries from the prompt's episode;
   key_projection_map for RGB is Identity (CLIP 768 = n_emb).
8. Test perturbations equal the B1 augmentation distribution; must test OUTSIDE the augmentation range (0.25x/4x, longer
   pauses, unseen detour shapes, real human rhythm) to separate structural from learned invariance.
9. Compute fine; engineering cost is the problem (memory cache, B2/B4 generators, Ground memory).

Keep/cut: keep 1 Hz, pose dropout, AttentionPool, scorer (v2 version), gate with per-key price, soft ordinal PE, B1, B3,
EC (P1/P3 only; P2/P4 as unseen tests), feasibility mask; conditional B2 (if generator probe passes in 3 days);
cut 2 Hz, patch bank, approach/tconv, 14M temporal encoder, transition tokens, memory, Ground, FiLM widening, retime.

Novelty threats (verified links): BPP itself (attention tracks discrete milestones — partial pre-emption; must beat
training-free BPP-attention top-K pruning); MatchingPolicy 2608.16715 (frozen VFM dense correspondence + CoTracker +
keypoint graph into diffusion policy; pre-empts Ground); GMP 2604.18933 + Big Picture Policies 2602.15010 (pre-empt
memory); HOST 2607.20033 (progress manifold); Keyframe-Focused IL (Wen ICML'21, 2106.06452: action-defined key history
frames — must cite); SimpleICL 2609.38173; MT3 2511.10110; Instant Policy 2411.12633; ICRT; KAT; RHyME 2409.06615;
RoboRecover 2609.28952 (Sep 2026 recovery benchmark, 1000 LIBERO scenarios). No work found that learns prompt keys with
action loss + L0 budget and counts time in key ordinal.

Minimal highlight-level experiments: week-1 training-free pruning curves on the author ckpt (BPP attention top-K, uniform,
random, gripper heuristic at K in {10,20,30,50,100}%); clean held-out vs M0'/M1 (Chain >= +3, Combination >= +5); R-D
curve (<=30% tokens keep >=98% of full success; uniform/random -10 at same K); out-of-range tempo/path extrapolation
(0.25x–4x; BPP/M1 drop >=15, ours <=3); prompt surgery causal tests (swap transit keep keys: behaviour change <=10% vs
BPP >=30%; swap keys: follow new keys >=80%); key quality (event recall >=0.8 at ±1 s, cross-demo key-count std <=1,
MI(keep,event) >> MI(keep,index)); recovery (train P1/P3, test P2/P4 + held-out tasks; RSR >= +15, re-localization
>= +20); constrained executor with ~30% infeasible (ours >= BPP(filtered) + 5; fraction of infeasible frames in transit);
real robot 3 tasks x >=20 trials x conditions, >= +20 pt to be convincing; UMI pilot infeasibility statistics.
