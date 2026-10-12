# Independent AC review of KSP v4 after PACE (2026-10-11, fresh Opus reviewer, web-checked)

Read: PACE PDF, v4 spec, CORE, v3 AC review, v4 code review, Opus PACE analysis, key_state_encoder.py. No repo edits.

## 0. Web findings
- PACE (2610.07917): no code/project link found (arXiv abs page rate-limited). Treat as no code; email rxiong@zju.edu.cn.
- Name collision: PACE (Ni et al., NeurIPS 2026, https://openreview.net/forum?id=o9KoW4HKv5) — VLA predicting a terminal
  "foresight anchor", past/present/future progress; committed-vs-realized progress gap as failure signal; 98.7% LIBERO.
  Partly pre-empts "history-vs-state progress conflict as a signal".
- RV-ICL (2610.06843, 2026-10-05): training-free hierarchy of one demo video on sub-events (grasp/release keyframes ->
  phases -> clips), loads the clip for the current sub-goal; LIBERO-PRO 92.6->96.5. Heuristic-event keyframes.
- ContextFlow (2609.06852): in-context flow matching, Perceiver latents compress demo to fixed 32 tokens/modality ->
  needs a token-matched learned-compression control.
- In-Context Robot Learning with VLM Agents (2609.19138): title only.
- Must cite: SCAN (AAAI'22), Rewind-IL (2604.16683), EgoRecovery (2607.19745), Deep Demonstration Tracing (ICML'24),
  RoboTTT (2607.15275).

## 1. Novelty after PACE
Pre-empted: progress-localization / stage-confusion narrative on LIBERO-Gen+BPP (Chain 88.9->94.0, Comb 79.1->83.3);
state-only lookup sufficiency (PACE Fig. 6: structure supervision without history 3.3/10.0 vs BPP 16.7; FWM 73.3);
tempo mismatch as a named problem; keyframes-from-demos (RV-ICL, Wen'21); fixed-length compression (ContextFlow, SimpleICL).
Survives: learning what to keep from action loss under a per-key price; key-ordinal time; R-D characterisation;
failure-injection recovery (PACE never evaluates); using infeasible human demos. Do NOT over-claim "adaptive temporal
resolution": KSP removes 1 Hz candidates, cannot resolve sub-second events.
CVPR: a preprint ~5 weeks before the deadline is concurrent; cite and differentiate; not required to beat.

Weaknesses box for v4 as is: (1) memoryless, cannot resolve aliasing; re-localization is only a readout; (2) gains may
come from counterfactual data; no arc-length/changepoint/Perceiver controls at matched K; (3) token efficiency irrelevant
at <=50 cached tokens — why is R-D the headline; (4) theory tautological; transit paths not randomized on LIBERO without
B2, so "approach is redundant" unsupported; (5) too many modules; (6) out-of-range tempo wins partly from BPP's 50-entry
absolute table (unfair baseline); (7) 30% infeasible UMI motivation not evaluated on LIBERO; feasibility mask is a hand
label contradicting "learned"; (8) small real-robot evidence.

## 2. Insight test
One idea: **progress in a behavior prompt is a position among action-sufficient keys, not a time.** Falsifiable by
(a) learned keys beat every matched-K heuristic and learned-compression control; (b) a key-space progress belief is
tempo invariant while a 1 Hz-chunk-space one is not.

| component | verdict | reason |
|---|---|---|
| gate + per-key pricing | KEEP core | goal 1; add MI(keep, speed) next to MI(keep, event) |
| soft ordinal time | KEEP core | makes key-space belief rate-free, couples goal 1 and 2 |
| detail tokens | CUT | serves neither goal; layout overfit; (1+R) memory; hook; no time |
| symmetric reader | CUT | only pairs with detail |
| pose dropout | implementation detail | UMI has no ee-pose tokens anyway |
| B1 time-warp | KEEP as protocol | for all baselines; test outside range |
| EC data | KEEP only with key belief | supplies history-vs-state conflicts; otherwise test-only |
| feasibility mask | CUT from LIBERO claims | UMI data hygiene only |
| B2 detours, Tier 2 | CUT | time + storage; drop "approach path redundant" claim on LIBERO (UMI only) |

## 3. Key pointer
Insight real (aliasing needs history, regression needs state; PACE never tests "history done, state not done"). Partly new
(copycat known; Ni et al. use progress gap). New part: key-space transitions are "advance one key", no rate parameter;
the compilation is necessary for the pointer. Rating 6/10.
Simplest sound design ("key-belief bias"):
- Memory bias log z_i + w_l * max(log b_t(k(i)), -3); w_l learnable per layer, init 0 (== KSP); clip mandatory.
- Training without recursion: synthetic beliefs centred by label-free monotone alignment of query time to prompt keys
  (gripper-event segment or cumulative EE arc-length fraction), Gaussian over ordinals (sigma ~0.75 key); >=50%
  corruption (30% flat, 15% stale -1/-2, 15% ahead +1/+2); EC queries always get forward-shifted belief.
- Inference: forward filter over kept keys b_t ∝ (q0_t)^kappa ⊙ (A b_{t-1}); q0 = prior-free readout (second decoder
  pass reusing ViT features); A = stay/+1/+2 + back-jump eps; tune kappa, eps on validation only.
- Free ablations: w=0 (state-only), eps=0 no override training (history-trusting, PACE analogue), belief over 1 Hz
  chunks vs keys (rate dependence).
Risks: readout quality (BPP attention diffuse/stationary per PACE Fig. 7) — measure q0 re-localization vs predicates on
R0 (W1) and A1 (W2); < ~60% => drop belief. Copycat — belief-swap test, override rate on P1/P3/P4. Train/test mismatch —
log test belief entropy/error vs training corruption family; fallback: offline filter beliefs from frozen A1. LIBERO-Gen
nearly Markov — need an aliasing set (LIBERO return-home routing via datagen planner).
Training-free go/no-go in W2: filter with w=1 on A1. Do NOT reimplement PACE FWM.

## 4. Headline
Claim: compiling a behavior prompt into action-sufficient keys makes progress a rate-free discrete variable; a key belief
advanced by history and corrected by state resolves both aliasing (state-only BPP fails) and regression
(history-trusting fails), with <=30% tokens, tempo invariant.
Fig. 1 crossover: rows {aliasing, regression P1-P4 at controlled progress, clean} x cols {BPP, KSP w=0, history-trusting
eps=0, KSP+belief}; success, wrong-stage rate (PACE taxonomy), re-localization accuracy, time-to-relocalize.
Fig. 2 tempo sweep 0.25x-4x, long pauses, human rhythm; key-space vs chunk-space belief; BPP with prompt resampled to <=50.
Fig. 3 R-D: gate vs uniform, random, gripper, arc-length-K, changepoint-K, Perceiver-K, BPP-attention top-K; gate must
beat the best by >=3-5.
PACE comparison: grey block "reported, different protocol"; gains over own BPP (PACE +5.1/+4.2; PACE 10 rollouts/task
-> SE ~3 per entry, ~4.2 on diff, +5.1 ~ 1.2 sigma). Ours: >=500 paired episodes/suite, 3 seeds for main rows, Wilson CIs.

## 5. Scores
| | novelty | insight | soundness | feasibility(5w) | convincing | P(accept) | P(highlight) |
|---|---|---|---|---|---|---|---|
| v4 as is | 5 | 5 | 5.5 | 3 | 4 | ~20% | ~2% |
| recommended | 6.5 | 7 | 6.5 | 5 | 6.5 | ~35-40% (needs real robot) | ~5-8% |

## 6. Recommended final method
1. BPP 1 Hz chunk tokens unchanged pooling; PE-free scorer -> hard-concrete gate, per-key price; drop non-kept at inference.
2. Ordinal key time (soft rank train, integer hard phase).
3. Reader = BPP decoder unchanged; memory bias log z + w_l clip(log b_t, -3); no detail, no extra queries.
4. Key belief: inference forward filter over kept keys (q0 likelihood, stay/+1/+2 + eps back-jump).
5. Belief training: synthetic, label-free monotone alignment, >=50% corruption, EC gets ahead-beliefs.
6. Loss: diffusion + lambda * sum pi only.
7. Data: B1 for all; EC P1/P3 train on Combination + aliasing set; P2/P4 + held-out test only.
8. Warm start; gates open & w=0 == BPP (extend unit test).
9. Cut detail, symmetric reader, B2, Tier 2, feasibility claim, pose dropout as contribution.
10. Eval: crossover, tempo sweep (fair BPP), R-D with arc-length/changepoint/Perceiver, belief-swap/override, >=500 paired.
11. Real robot: UMI human prompts incl. infeasible, 2-3 tasks, >=20 trials each, clean + human-injected regressions.
12. Positioning: learned what-to-keep + rate-free progress; complementary to PACE.

Ranked changes: (1) start UMI collection now; (2) W1 training-free probes on R0 incl. arc-length-K, changepoint-K, q0
re-localization accuracy; (3) R=0 default; (4) Perceiver-K control; (5) key-belief bias code (~280 lines + tests);
(6) eval sets: injections at controlled progress, LIBERO return-home aliasing variant, PACE taxonomy; (7) fair tempo
baseline; (8) >=500 paired episodes, 3 seeds; (9) drop B2, Tier 2, Chain EC; (10) related work + PACE block.
Schedule: W1 probes/smoke/eval sets/UMI; W2 M0/M1/A1 + kill + belief pilot; W3 belief training, controls, seeds;
W4 crossover + tempo + real robot; W5 writing.
