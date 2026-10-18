# v7b: the reader B as explicit relation + difference (Fable, 2026-10-12) — proposal, not final, no code edits

Companion to `v7_1_reader_relational_gap.md` (which gives the full equations of Design 1). This note presents the three
candidate readers, recommends one, and specifies ablations, kill criteria, implementation size and the figure.

## 1. One sentence for B, and how it fits the v7 latent-key story
B reads a key the way a servo controller reads a goal: it finds where the key's content is in the current view
(RELATION), computes what still differs (DIFFERENCE = residual), and acts to cancel the residual; the residual magnitude
per key is the state evidence that tells the latent progress model which key is satisfied and which is next.
One model, three roles of the same quantity: the residual conditions the diffusion head (control), its magnitude gives
the satisfaction s_k that structures the progress prior (localisation), and the hindsight posterior asks whose residual
the expert's next actions reduce (training signal). Nothing in B attends to the raw prompt; the prompt is read only
through residuals to keys. Slogan: count keys, not seconds; act on the residual to the next key.

Literature position (web-checked 2024–Oct 2026): classical IBVS and learned servoing (Siame-se(3), RTVS, Imagine2Servo
2410.12432 = diffusion-generated goal image + flow-based servoing) regress a motion from a current/goal pair with pose or
flow supervision for ONE goal; Transporter Networks / Coarse-to-Fine Keyframe Transporter (2502.01773) cross-correlate a
crop with the scene to score pick/place poses with pose labels; flow-as-interface (ATM, Im2Flow2Act 2407.15208, General
Flow) predict tracked-point flow then act; MatchingPolicy (2608.16715) feeds external VFM dense correspondences to a
single-task diffusion policy; slot-attention manipulation (SAVi-style, MESH/OT slot attention) binds objects but not
demonstration keys; OT-based demo alignment (OTR, PWIL) aligns trajectories for reward, not for reading. None reads a
demonstration key as relation + difference inside a multi-task in-context policy trained by the action loss alone, with
the residual magnitude doubling as the progress likelihood. That combination is the claim.

## 2. Three concrete designs (B = 100 queries, one prompt, n <= 50 candidate keys, cameras c = 1, 2)

### D1 — Key-Residual Reader on a feature grid (dense correlation; RECOMMENDED; full equations in v7_1 §1)
Relation: C_{i,c} = F^cur_c (F^post_{i,c})^T / T_c on 7x7 x 7x7 cells (d_c = 256) from penultimate ViT features; soft
correspondence both ways; expected position and confidence per key cell; displacement Delta.
Difference: residual map G_{i,c}(a) = [F^cur - F~ ; F^cur * F~ ; max corr ; Delta^ ; |Delta^|] (516-d per cell) ->
2-conv gap encoder -> H (49 x 128) -> 4 residual tokens per key (AttnPool) + residual summary g~_i (258-d incl. gripper
width residuals). Unmatched content = low max-correlation cells (kept in G).
Progress: s_i = sigmoid(MLP(g~_i)); prior p(z=i) ∝ z_i (1 - s_i) prod_{j<i} [(1 - z_j) + z_j s_j] ("first unsatisfied");
posterior q(z=i) ∝ z_i exp(MLP([g~_i ; psi(a)])) ("whose residual my next actions reduce"). Filter as v7.
Head interface: composer (2-layer encoder, no prompt attention) over [10 current; 4 residual (active key); 4 residual
(next key); 2 + 2 intent; 1 progress] = 23 tokens -> cond 17664 (U-Net cond width changes).
Residual to which frame: the POST-configuration (event frame, else next chunk's first frame): "satisfied" = post-config
holds; the PRE-configuration enters only through the intent tokens (how the expert approached: grasp orientation).
Ablation: residual to pre as well (8 tokens).
Invariance: viewpoint is fixed per camera on LIBERO; on UMI both views are wrist-mounted, and the correlation is
content-based (L2-normalised features, learnable temperature); distractors give low correlation and land in the
"unmatched" channel; the gap encoder learns which cells matter through the action loss.
Occlusion of the key object: correlation confidence drops, residual tokens carry "unmatched" mass, s falls — the prior
becomes uncertain and the filter's history carries; no hard decision anywhere.
Compute per training step: correlations 50 keys x 2 cams x 49 x 49 x 256 x 100 queries ~ 6 GFLOP; gap encoder ~0.36
TFLOP fwd (~1.5% of a BPP step); memory 48 MB + 125 MB (bf16). Test: K ~ 8 keys, negligible.
Training signal: L_diff through the residual tokens + the existing KL (structured prior <- hindsight posterior) + the
per-key price. No correspondence / flow / satisfaction supervision.

### D2 — Slot-Binding Reader (object-centric; optimal-transport matching; the upgrade if D1 ties identical objects)
Tokens: slot attention (M = 6 slots per camera, 3 iterations, shared weights) over the same 7x7 penultimate features
for the current frame and for every key's post frame; each slot = feature f (256) + expected position pos (2, from its
attention mask) + mass m.
Relation: entropic optimal transport between key slots and current slots per camera: cost C_{ij} = 1 - cos(f_i^key,
f_j^cur) + alpha ||pos_i - pos_j||, Sinkhorn (10 iterations, epsilon 0.05) with a dustbin row/column (unmatched slots).
Difference: slot-wise residuals r_i = [f_i^key - sum_j T_ij f_j^cur / sum_j T_ij ; pos_i - pos^match ; T_{i,dustbin}]
(256 + 2 + 1) -> Lin -> M residual tokens per key per camera (12 per key); g~_i = mean residual (+ gripper width
residuals); s, p, q, window, composer as D1 (cond [10 current; 12 active; 12 next; 4 intent; 1] = 39 tokens -> 29952).
Why: binding is explicit at the object level (which bowl = which slot), the residual says per object what must move;
"missing object" = dustbin mass. Compute: slot attention over 98 cells x (50 keys + 1) x 100 queries — small; Sinkhorn
on 6x6 matrices — negligible.
Risks: slot attention trained only through the action loss can collapse (all slots alike) or split objects; OT adds
alpha / epsilon; slots are less stable on the moving wrist camera. Prior art closer (SAVi / SlotFormer / MESH for slots;
OT alignment in OTR / PWIL) — the novelty would then be "demo-key-to-current slot binding with residuals inside an
in-context policy". Implementation +3 days over D1; kill if slot masks are not object-like after 1 epoch (IoU with
simulator object masks < 0.3, analysis only).

### D3 — Equivariant relative-pose reader (learned servoing with an explicit transform; discussion only)
Relation = a predicted relative SE(2) (agentview) / SE(3) (wrist) transform between the current frame and the key post
frame from steerable (rotation-equivariant) features of the matched region; difference = that transform + feature
residual; the head is conditioned on the transform (the motion needed). Principled for the wrist camera on UMI (the
transform IS the servo command), but: needs pose-like supervision or an equivariant backbone trained from scratch,
is pre-empted by learned servoing (Siame-se(3), RTVS, Imagine2Servo), and does not express non-rigid differences
(gripper empty vs holding). Not for the 5-week window; mention as future work.

## 3. Recommendation
D1. It is the most principled fit to the latent-key model (residual = control signal = progress evidence = hindsight
feature), trains from the action loss alone, costs ~2% compute, has no new unstable module (no slot attention, no OT),
is interpretable (correlation maps, displacement fields, per-key satisfaction bars) and clearly novel as a reader.
Use D2's slot binding only on the wrist camera if the W3 analysis shows the identical-bowl tie persists in D1 (key-swap
and Delta accuracy analyses). D3 is related work / future.

## 4. Ablations, predictions, kill criteria
Ablations (Combination first, ~4.3 h each): B1 relation off (F~ = key mean feature); B2 difference off (feed F~ instead
of the residual G); B3 structured prior off (MLP prior); B4 window off; B5 hindsight off; B6 post = chunk end only;
B7 grid 4/7/14; B8 next-key tokens off; B9 generic cross-attention reader (v7 §2.3) at equal parameters; B10 D2 on the
wrist camera. Controls: BPP R1; v5 KSP warm start (insurance run).
Predictions: Combination wrong-place + wrong-bowl failures >= 40% lower than R1 at equal grasp failures; the release
key's displacement field points from the bowl to the correct target in >= 80% of held-out rollouts (analysis vs
simulator poses); Chain wrong-stage failures <= half of R1's; prior-posterior agreement >= 85% on clean validation
demos; after P1/P3 injections s_grasp drops and the belief returns within <= 3 control cycles in >= 70% of trials,
RSR >= R1 + 15; key-swap changes the first action chunk in >= 50% of samples (shortcut check); low-data gain larger
than full-data gain (v7 P1).
Kill: B1 + B2 together < 2 pt on Combination -> relational reading is not the lever -> v7 generic reader or v5. Key-swap
test fails -> shortcut -> hard top-1 window (straight-through) before anything else. Prior-posterior agreement < 60%
after one curriculum fix -> drop the structured prior (keep MLP prior) and report.

## 5. Implementation size (Opus)
D1 on top of v7-A: projections + correlation + soft correspondence (vectorised einsum) ~150 lines; gap encoder, residual
tokens, satisfaction head, structured prior ~250 lines; composer + cond width ~100 lines; eval readouts (Delta maps, s
bars, key-swap, Delta-accuracy vs simulator poses) ~200 lines; tests (shapes; permutation equivariance of the
correlation; structured prior sums to 1 and equals "first unsatisfied" for binary s; swap test) ~ +2.5 days beyond v7
(~10–11 days before the first run). D2: +3 days. D3: not planned.

## 6. How to draw B in the overview figure
Panel B (replace the decoder box): left, the current frame's 7x7 grid (two cameras stacked); centre, the active key's
post-configuration grid; between them a correlation cube with a few arrows "where is it now" (relation); below the
cube a residual map (cells coloured by |residual|, arrows = displacement, hatched = unmatched) labelled "what must still
change" (difference); right, a column of K satisfaction bars s_1..s_K with the first unsatisfied key highlighted and the
belief b_t drawn as a small distribution over the bars (progress); from the residual map, 4 residual tokens of the
active key (solid) and 4 of the next key (faded) flow with the 10 current tokens into the composer and then into the
unchanged diffusion head; the hindsight arrow (training only, dashed) runs from the future action chunk to the
posterior over keys. Caption: "read a key by relation and difference; act on the residual to the next key".
