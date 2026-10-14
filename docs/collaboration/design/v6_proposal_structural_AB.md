# v6 proposal (Fable, 2026-10-12): structural redesign of BPP's prompt representation (A) and reader (B)

Status: PROPOSAL for discussion with the user. Not a decision. Scope per user: BPP LIBERO-Gen data only; beat R0
(Chain 86.8 / Combination 78.4) and the matched fine-tuned M0; (c) and its 15360-d global-cond interface unchanged;
online time-warp and synthetic beliefs allowed; P1–P4 injections evaluation-only; warm start from the author checkpoint
is the only realistic route in 5 weeks (our from-scratch retrain: 76.0 / 60.6). Nothing copied from PACE.

## 1. Diagnosis: what is coarse in BPP's A and B, what it breaks, how to confirm it training-free (W1)

| id | coarseness (verified in code) | failure mode it predicts | where it bites | W1 diagnostic on the author ckpt (no training) |
|---|---|---|---|---|
| A2 | image enters the chunk token as ONE CLIP CLS per camera (`feature_aggregation='cls'`), then AttentionPool squeezes [2 CLS, ee_pos, ee_ori, gripper, MLP(20x10)] into one 768-d vector | the prompt cannot say WHERE: which of two identical bowls, which of 9 places, object-vs-gripper offset at grasp. The policy falls back to scene-level priors or absolute proprio | Combination (pure spatial relations); Chain object choice among 3–4 objects | (i) linear probes on frozen R0 features of grasp/release chunks: 9-way place and pick-location labels from the summary token vs from penultimate-block 4x4 grid tokens (avg-pooled); prediction: grid >> CLS >> chance. (ii) E0.1 taxonomy: wrong-place + wrong-object >= 40% of Combination failures. (iii) `swap_keys` surgery restricted to the place chunks: R0 follows the new place < 60% of the time |
| A1 | one image per second = the FIRST frame of each 20-step chunk; contact / closure / release happen between samples; only the action token knows the event time | key states are described by an image up to 1 s before the event (pre-contact view), so "what the gripper holds / where the object sits at release" is inferred, not seen | both; grasp/placement precision | grid-offset sensitivity: evaluate R0 with the chunk grid shifted by phi in {0, 5, 10, 15} steps (same demo, different sampled frames). Prediction: success varies by >= 3 pt and is best when sampled frames land near gripper events |
| A3 | proprio is ABSOLUTE world-frame EE pose (`ee_pos`, `ee_ori`); actions are a flat MLP over 20x10 deltas | scene-specific shortcut (prompt pose ~ target location in Combination's fixed layout); no gripper-relative geometry; nothing transfers to UMI, whose prompts carry no absolute pose | Combination (shortcut helps in-distribution, hurts under layout change); UMI | zero the prompt's ee tokens at test (pose dropout at inference) on R0: a large Combination drop (>= 5 pt) shows the shortcut; Chain should barely move |
| A4 | no inter-chunk context; absolute index PE | timing shortcuts (v4 H1); already addressed by the gate + ordinal time | both | v4 E0.2 tempo tests (fair baseline) |
| B1 | queries are 10 CLS-level tokens (2 frames x 5 modalities); matching = global-descriptor similarity | the reader cannot ask "where in MY view is the thing that was at the key"; attention is diffuse on aliased views (PACE Fig. 7a shows the same on their task) | Combination placement; recovery after displacement | attention statistics (E0.4): entropy and chunk-mass of R0 attention during placement vs grasp; prediction: placement attention is flatter |
| B2 | stateless flat lookup (2 frames of memory) | progress ambiguity, no override after regression | both; recovery | E0.3 injections (already in tooling) |
| B3 | output = flatten(10 receding + 10 encoded) -> FiLM: spatial content reaches the U-Net only through 10 global tokens | even a spatially-aware reader must compress its answer into 10 tokens — acceptable (a displacement is low-dimensional) but the reader must COMPUTE the relation before squeezing; today nothing computes it | — | not testable without training; by construction |

Falsifiable headline: on Combination, >= 40% of R0 failures are spatial (wrong place / wrong bowl) and a frozen 4x4
grid probe recovers place identity far better than the CLS summary; on Chain, failures are dominated by stage /
object choice and grasp precision. If (i)–(iii) fail, the spatial redesign is not the lever and we stay with v5.

## 2. Three structural designs

Common frame (shared by S1–S3, from v4/v5): 1 Hz chunks; key gate z_i with per-key price; ordinal key time r_i; key
belief (per-layer bias, forward filter); reused ViT-B/16 (one per camera, shared prompt/current), reused 6-layer decoder,
sinks, U-Net. Spatial tokens come from the PENULTIMATE ViT block (it already receives gradient in BPP through the last
block's CLS attention; last-layer CLIP patch tokens are poorly localised), via the existing capture hook, a fresh LN
initialised from `vit.norm`, then pooling + a learned 2-D position embedding (one vector per grid cell) + a camera
embedding. Camera set: both cameras on LIBERO (agentview + wrist), both wrist cameras on UMI (main + ultrawide).

### S1 — Key token sets with a coarse-to-fine reader (superset rebuild; warm-startable; RECOMMENDED)
A (per chunk i, gated as a group by z_i):
* slot 0: the BPP summary token s_i (unchanged pooling) — keeps step 0 == BPP;
* spatial tokens v_i: per camera, penultimate 14x14 patches -> adaptive average pool to a G x G grid (G = 4 default,
  7 ablation) -> Linear(768->768, identity init) -> + PE2D[cell] + e_cam -> 2 x 16 = 32 tokens; frames: the chunk's
  first frame (as BPP) plus, when the chunk contains an action-defined event, one EVENT frame (§3) with e_frame;
* action token a_i = Mlp(20x10) (reuse `action_proj` weights) + e_act; proprio token q_i = [ee_pos; ee_ori; gripper]
  projections (reuse low-dim projections) + e_prop, with pose dropout 0.3;
* every token of the set gets PE(r_i) (ordinal time) and a type embedding; all new type / PE2D embeddings init 0.
Memory = [4 sinks; U_i T_i]; |T_i| = 1 + 32 (+32 with an event frame) + 2. Training (soft gates, n ~ 25): ~900 tokens;
inference (K ~ 8 kept keys): ~300 tokens, compiled once per prompt.
Column biases: summary column log z_i + belief_l(i); all other columns of the set log z_i + belief_l(i) + beta_set(t)
with beta_set ramped -6 -> 0 over [0, 0.2T] plus a learnable offset (same device as v4 detail tokens). The gate and
the belief are per KEY (shared by the set): the coarse level decides which key, the fine level reads inside it.
B (two levels inside the SAME 6-layer decoder, no extra module):
* coarse: the 10 BPP query tokens read summary / action / proprio columns under the gate + belief bias (= v5);
* fine: 32 current-frame spatial query tokens (latest frame of each camera, same pooling, PE2D + e_q) are appended to
  tgt (42 tokens); they cross-attend to the spatial columns of the keys (the key-level bias concentrates them on the
  believed key) and self-attend with the BPP tokens; the BPP tokens read them through a ramped tgt_mask bias
  (-6 -> 0); only the first 10 outputs go to FiLM (interface unchanged). Because both sides carry PE2D, the attended
  key cell's position and the query cell's position are both available to the output features: the reader can compute
  "the target was at cell (x,y) in the key frame; it is at cell (x',y') in my frame" without any explicit correspondence
  module.
* readout q over keys sums all columns of a key; the belief filter is unchanged.
Step 0: new columns and new query rows at -6 (or -inf in the unit test) => exactly BPP; warm start as v4/v5.
Compute (bf16, batch 100 per GPU): ViT passes per step 450 (BPP) -> ~465 (event frames on ~30% of prompt chunks);
pooling negligible; decoder cross-attention 6 x 100 x 42 x ~900 x 768 ~ +1 TFLOP fwd+bwd (+4%); attention matrices
~60 MB per layer. Fine-tune Chain 3 h -> ~3.3 h. Prompt compile at inference: one pass, cached.
New vs prior art: MatchingPolicy (2608.16715) uses frozen VFM dense correspondence + a point tracker to build a
keypoint graph for a single-task policy; we have no correspondence module and no tracker — spatial tokens are allocated
PER KEY by a learned gate and read by soft attention under a key belief, in a multi-task in-context policy. ContextFlow /
SimpleICL compress the whole demo into fixed latent queries (no geometry, no keys). VIMA tokenises detected objects; we
use grid cells (no detector) and gate them by action sufficiency. RV-ICL builds a heuristic sub-event hierarchy
training-free. PACE keeps CLS chunks and adds fast weights. Nothing we know gives keys a spatial token set gated as a
group and read coarse-to-fine by a belief.
Expected effect: Combination +3–6 pt over A1/K1 (spatial relations become readable); Chain +1–3 (object choice; grasp
view); belief likelihood q0 sharper (wrist grid shows object-between-fingers); recovery after displacement improves
(fine level re-targets). Risk: layout overfitting of spatial tokens to the prompt scene (100 queries from other scenes
in every batch penalise it; the gate+ramp let the model ignore them).

### S2 — Slot keys with explicit position readout (warm-startable hybrid; the upgrade if S1's spatial lever works)
A: as S1 but the spatial tokens are M = 8 learned slot queries per camera (DetailPool-style attention over the
penultimate patches) that ALSO emit a soft 2-D position = attention-weighted expected cell coordinate; each slot token
= content + PE2D(expected position). Slots are content-addressed (the same object tends to land in the same slot across
frames), which makes key-to-current matching easier than with fixed grid cells.
B: the fine level adds a relative-position bias to the spatial attention: logit += f(pos_q - pos_k) with f a small
learned radial bucket table (init 0). Everything else as S1.
Step 0: identical device (ramped biases) => BPP at step 0; slot pooling warm-started from v4 `DetailPool` if trained.
Compute: as S1 (slots 16 vs 32 grid tokens per frame).
New vs prior art: slot-based key sets with position readout inside an in-context reader; risk of "object-centric
prior art" (Slot Attention, VIMA, object-centric ICL) — defensible because slots are not supervised and are gated by
action sufficiency, but the AC will probe it. Expected effect: S1 + 1–2 pt on Combination placement precision; higher
variance. Implementation +3 days over S1.

### S3 — Full rebuild without the BPP token (not recommended in 5 weeks)
A: no summary token; each key = {event-frame spatial slots (S2), gripper-relative approach trajectory token (20 steps
relative to the key's end pose), gripper token}; no absolute proprio at all. B: 10 output tokens produced by 10 learned
pool queries over the full reader output (replacing the 10 "encoded" tokens). Step 0 != BPP: only ViT / decoder /
U-Net weights warm-start, the tokenisation is new, so the decoder must re-learn to read; expect to need from-scratch-
length training (our retrain: -10 / -18 pt vs R0) — it will very likely NOT beat R0 by the deadline. Keep as the
"clean" version for a journal / follow-up; S1->S2 reach the same representation incrementally while staying above R0.

## 3. Recommendation and the keyframe decision
Recommendation: S1 now (it is the superset that keeps every v5 claim and adds the spatial lever), S2 only if S1 passes
its Combination gate, S3 not now. Order of landing: S1 spatial memory columns first (no symmetric queries), then the
symmetric spatial queries — each with a go/no-go.

In-chunk keyframe selection: YES, but NOT learned and NOT exhaustive. Reasoning: a learned in-chunk selector needs the
ViT on all 20 frames of every chunk (prompt ViT passes 50 -> 1000 per batch, ~3.5x total ViT compute, ~8 h per
fine-tune) for a question the action trace already answers at 20 Hz: WHEN the event happens is in a_i; what is missing
is the IMAGE at that moment. So: per chunk, add at most one EVENT frame chosen by a label-free rule on the chunk's own
actions — the step of the gripper command sign change if present, else the step of minimum speed within the chunk if
the chunk contains a dwell (speed < 0.1 x median), else none. Cost: +~30% prompt ViT passes (+3% total); kept keys get
two views (pre-event and at-event) which is exactly the information a key state needs. This is a representational
choice at the level of BPP's "first frame", not a keyness rule: WHICH second matters is still learned by the gate.
Ablation: first-only / first+event / first+mid-chunk. If the W1 grid-offset test shows < 2 pt sensitivity, drop the
event frame (saves complexity). A learned selector over 3–5 candidate frames per chunk (ViT on 3x frames) is the
only version worth a follow-up, not a 5-week item.

## 4. The one-sentence insight (why this is one idea, not a pile)
A key state is a scene configuration — what must be where, relative to the gripper, at the moment that matters — so
a behavior prompt should spend its budget on a few keys described SPATIALLY (token sets with geometry, gated as a
group) instead of many seconds described GLOBALLY (one CLS per second), and the reader should first decide WHICH key
(a rate-free belief over keys) and then WHERE its content lies in the current view (fine spatial matching inside the
same decoder): count keys, not seconds; read keys by place, not by gist.

## 5. Ablations, kill criteria, runbook impact, implementation size
Ablations (Combination first, then Chain): spatial columns off (= K1) / on; grid G = 4 vs 7 vs learned slots (S2) vs
v4 DetailPool R = 4; symmetric spatial queries off / on; PE2D off (tests whether geometry is used); event frame
first-only / first+event / first+mid; separate action / proprio tokens off / on; prompt pose dropout at test; belief
off / on inside S1 (does spatial evidence sharpen q0: re-localization accuracy).
Kill criteria: W1 probes negative (grid probe <= CLS probe + 10 pt, or spatial failures < 25% of Combination
failures) -> do not build S1, stay with v5. S1 trained: Combination < K1 + 3 and no reduction of wrong-place failures
-> drop spatial columns (fallback = K1). Symmetric queries < spatial-memory-only + 1 -> drop them. Spatial attention
mass concentrated on the prompt's own layout cells with no dependence on the current frame (swap-current-frame test:
output changes < 10%) -> layout overfitting, drop.
Runbook: W1 add the three probes (probes, grid-offset, pose-zeroing; ~1 day on R0); W2 unchanged (M0 / M1 / A1 and the
belief pilot); W3 add S1 on Combination (one run with event frames, one without) in parallel with K1 (+2 groups,
~+12 wall hours); W4 S1 on Chain if Combination passes, crossover / tempo / real robot; W5 writing. Total training
stays <= ~105 wall hours.
Implementation (Opus): S1 ~4–5 days on top of v4/v5 code (replace `DetailPool` by grid pooling + PE2D + e_cam; event
frame selection in the sampler (actions only) + extra prompt frames through the existing capture path; separate action
/ proprio memory tokens with ramped bias; 32 spatial query tokens through the existing symmetric-reader path; readout
sums; unit tests: step-0 equality, PE2D permutation test, event-frame index test); S2 +3 days; S3 ~2 weeks.
