# v8 — Effects, not poses: a principled redesign for CVPR 2027 (Fable, 2026-10-14)

Status: proposal for the PI. Written from scratch after reading BPP's code (`prompt_obs_encoder.py`, `sampler.py`,
`libero_image_runner.py`, LIBERO-Gen BDDL/generator), our repo (`CORE.md`, `v7_6_decision_fable.md` §1–§11,
`v7_6_spec.md`, `results/K7_P1b/P1e/P1f/P1g*`, `ksp7/encoder.py`, `ksp/eval/{perturbations,prompt_transforms}.py`,
`ksp/datagen/*`, `tools/ksp/gen_ksp_*`). Deadline mid-November 2026; main results must exist ≈ 2026-11-08.

Working name of the method: **EKP — Effect-Keyed Prompting**. Baseline: BPP. Benchmark: LIBERO-Gen (Spatial
Combination, Goal Chain), low-data protocol (20 + 5 demos/task, from scratch, seed 0, paired evals).

---

## 0. The proposal in one paragraph

A behaviour prompt is not a trajectory to be followed in time; it is **evidence of a sequence of persistent effects**
the demonstrator produced in the environment (grasped X, opened Y, placed X on Z). Everything in the prompt that
produced no persistent effect — approach paths, pauses, detours, failed attempts, operator hesitation, tempo — is path,
not program, and is replaceable. BPP reads the prompt the other way round: one token per second of demonstration, each
carrying the robot's *absolute pose*, attended uniformly by the current observation; it therefore reads the demo by
*time and pose*, which is exactly what redundancy corrupts and what a failure invalidates. EKP compiles the prompt into
its **effect keys** (label-free, from the prompt's own contact/gripper channel plus the final state), reads **which
effects currently hold** from the scene (a learned achievement reader, self-supervised by the demos' own effect
timelines), and acts on the **gap to the next pending effect** with the goal always in view. Redundancy invariance
then holds largely *by construction* (pauses, detours, tempo changes produce no effects), retries are removed by a
persistence rule, and re-localisation after a failure is not a separate mechanism: an undone effect lowers the
achievement index and the next pending key moves back. The thesis becomes a falsifiable claim with a protocol in
which BPP must break and we must not.

---

## A. Diagnosis

### A.1 What BPP actually does (from the code)

| mechanism | code | consequence for the thesis |
|---|---|---|
| Prompt = one token per 20-step chunk (1 Hz): `AttentionPoolLatent` over [agentview CLS, wrist CLS, **absolute** `ee_pos`(3), `ee_ori`(rot6d), `gripper_states`(2), MLP(20×10 delta actions)] | `PairPromptTransformerTokenizer`, `merge_prompt_tokens: obs_and_action`; `libero_defaults.yaml` `prompt_type: proprioception` for `ee_pos/ee_ori` | every chunk is a memory slot of equal status; a pause chunk, a detour chunk and the grasp chunk are the same kind of object; the goal is readable as an absolute pose (our D1: 72 % of the goal read is proprio) |
| Learned **absolute** index embedding `prompt_pos_emb (1, 50, 768)`; demos are 9–12 chunks, so slots ≳ 15 are essentially untrained | `PairPromptObsEncoder.__init__` / `prepare_prompt_tokens` | "where in the prompt" = chunk index. Slower prompts, pauses and detours shift every later chunk to under-trained slots and change the index of the goal; nothing in the model knows that index ≠ progress |
| **No intra-prompt interaction** (`prompt_encoder_enabled: False`) | `prompt_diffusion_unet.yaml` | a chunk cannot be described relative to the rest of the demo (e.g. "this is the state after the last persistent change"); key-ness is not representable |
| Reader = 6-layer transformer decoder; queries = 10 current tokens (2 frames × {2 CLS, 3 absolute proprio}); memory = all prompt chunks + 4 attention sinks; output concatenated with the current tokens and flattened into the U-Net global condition | `PairPromptObsEncoder.forward`, `use_attention_sink: true` | **Markov state matching**: the current (pose, image) is matched against chunk content, and the matched chunks' content (incl. their action tokens) conditions the action. No notion of achieved vs pending, no progress variable, no memory beyond 2 frames |
| Training pairs: query step from demo B, prompt = random other demo A of the same task; prompts never redundant, never failed (`p_drop_prompt_tokens: 0`; upstream already excludes EC demos from prompts) | `setup_indices_with_pair_prompting` | the model has never seen a prompt whose chunks disagree with each other, nor a query state that lies off every chunk |
| Evaluation: first 50 init states of LIBERO's pre-generated file per task; prompts = other demos of the same held-out task; BDDL init regions are 2 cm × 2 cm boxes | `libero_image_runner.py` l. 201–313; `*.bddl :ranges` | the prompt's key poses are a ± 1 cm oracle for every configuration the test episode must reach |

### A.2 What LIBERO-Gen shows and what it hides

* **Combination is goal-conditioned.** The pick is scene-fixed (87 % of hard pairs share the pick phrase, §8.1 of the
  decision log); only the place target varies; the layout is identical between prompt and test. The task is specified
  by the last chunk's absolute pose. That is why: T1 (dropping any one intermediate key ≈ 0), T6 (any 40 % subset
  costs 4–5 %, greedy 0.4 %), T7 (without the goal the loss rises only 3–7 % but the read dies), and why BPP's P-a says
  "same task, other demo ≈ 0". **On Combination both of the PI's goals are vacuous by construction**: there is no
  redundancy to separate from keys, and a failure state is observable from the image. Every v7.x module that tried to
  learn "which" or "where" on this suite was optimising a quantity the action loss does not depend on — the diffuse
  belief (H ≈ 2.2), the gates that never closed (kept/n = 1.0) and the collapse of the visual path are all the same
  fact seen three times.
* **Chain is a two-effect program** (open drawer / turn on stove → place). Order and an intermediate effect matter;
  this is where PACE found "stage confusion" (BPP 88.9 → 94.0). It is the only suite where keys can matter, and it
  received almost no attention so far (one C0 Chain run, no analysis).
* **What the benchmark hides**: layout generalisation (2 cm), redundancy of real demos, infeasible segments, embodiment
  gap, and — crucially — whether a learned key selection does anything, because success is insensitive to it.
* **Single-seed per-task swings** (C0-full vs BPP: 50/4, 16/41, 34/11 on identical layouts) mean a 4-pt aggregate gap on
  Combination is not evidence of a mechanism. The only robust statistic available is the **paired within-model,
  within-task drop from clean to a perturbed condition**, which cancels the clean-success variance.

### A.3 Why the current line cannot produce the insight

1. The gain (+4.4) is the proprio configuration gap γ. It is BPP's own absolute-pose read, re-parametrised relative to
   the current pose. On a fixed layout it is an oracle; on UMI it is wrong by construction. It is a good input, not a
   contribution.
2. **The key criterion drifted to the wrong notion.** v7.7's "which" signal is prompt self-reconstruction (AWE/MDL):
   keep the chunks from which the demo's own actions can be regenerated. That is a *path* criterion — it keeps every
   bend. A detour waypoint, a retreat-and-retry turning point and a pause boundary are bends, so **L_rec keeps exactly
   the redundancy the thesis wants removed**. The same holds for AWE, arclength and changepoint heuristics
   (`KEEP_METHODS`). Reconstruction can justify token efficiency on clean demos; it cannot justify goal (1).
3. Localisation was built as a latent variable with no self-supervised target (prior/posterior/filter/window bias),
   so it collapsed (to DONE), then went diffuse, then was pinned by a hard window — three fixes for one missing
   quantity: *a state-based definition of progress with a label-free training signal*.
4. The visual relational path (IRLS similarity fit, 523-channel gap maps) was never necessary on the reported benchmark,
   so it was silenced by the objective; the patches (L_eq, key-pose noise) keep it alive without making it needed.
5. The method is ~3 000 lines a reviewer cannot hold in their head, and its story changed every round. CVPR wants one
   mechanism, one protocol in which the baseline visibly breaks, and a clean ablation.

### A.4 Where BPP genuinely fails, by mechanism (predictions to be checked in ≤ 1 day, §E.2)

| condition | BPP mechanism that breaks | expected |
|---|---|---|
| pauses in the prompt (zero-action chunks, repeated frames) | a current state near the pause pose matches the pause chunk; its action token says "do nothing"; later chunks shift to under-trained index slots | stalls → timeouts (all BPP failures are already timeouts: 184/500) |
| slower prompt (×0.5: 20 chunks) | goal chunk lands at index ≈ 19 (untrained slot); 2× as many near-duplicate chunks dilute attention | degraded goal read, more timeouts |
| retry surgery (approach → retreat → approach, image-consistent reversal of a transit segment) | the same state matches two chunks with opposite actions | oscillation / stall |
| detours (B2-generated prompts) | matched chunk's action points away from the goal; index shift | slower, more timeouts |
| P2/P3 (object displaced before grasp / dropped elsewhere) | absolute-pose goal/grasp read is wrong; no chunk resembles the new state | goes to the old location, grasps air — needs object-relative reading |
| P4 (effect reversed, Chain) | Markov, so probably re-opens the drawer; failure only if the aliased image is matched to a later chunk | uncertain; this is where a history-trusting model (PACE-like) would fail, not BPP |
| P1 (slip) | Markov: open gripper + object on table matches the pre-grasp chunk | probably recovers (Fable §11.3); recovery here is not a differentiator |

Honest statement for the PI: on LIBERO, BPP's Markov read is *already* a reasonable re-localiser for observable
state regressions (P1, P4). Our goal-(2) evidence on LIBERO must therefore come from (i) re-localisation *accuracy and
latency* as an explicit, measurable quantity (BPP has no such quantity; its attention argmax is the analogue), (ii)
P2/P3 where the prompt's pose is wrong, and (iii) Chain under redundancy + P4 together. On UMI it comes for free.

---

## B. The research insight

### B.1 Statement

**Effects, not poses.** A behaviour prompt is a program of *persistent effects*; its key states are the environment
states right after each effect, not the robot's poses along the way. Progress in that program is a function of the
*current scene* (which effects hold now), not of elapsed time, chunk index, or execution history. Consequently:

* redundancy = prompt segments without persistent effect (pauses, tempo, detours, failed-and-reversed attempts,
  operator noise) — separable without labels because "no effect" is a property of the prompt's own channels;
* re-localisation after failure = re-reading which effects hold — the same computation as normal progress reading,
  so recovery needs no extra mechanism, data or memory;
* the policy's conditioning should be *the gap to the next pending effect* (plus the goal), not the content of the
  time-nearest chunk.

### B.2 Hypothesis (falsifiable)

> H: A prompted policy whose prompt conditioning is restricted to (i) the prompt's effect keys and (ii) a
> state-inferred achievement index is **invariant** to prompt redundancy (pauses, tempo ×0.5/×2, detours, retries;
> success drop from clean ≤ 3 pt) and **re-localises** after execution failures (P1–P4; re-localisation accuracy ≥
> 0.8, latency ≤ 20 steps; recovery success ≥ BPP + 10 pt on P2/P3), with **no regression** on clean prompts
> (≥ BPP − 1 pt paired), **without ever training on a redundant prompt or a failure**. BPP (time/pose read of all
> chunks) is not invariant (drop ≥ 10 pt on at least two redundancy conditions) and has no re-localisation quantity.

H is falsified if BPP's success under redundancy is within 5 pt of clean on every condition (then the benchmark cannot
carry goal 1 and the paper moves to Chain + recovery + UMI, §E), or if EKP degrades as much as BPP.

### B.3 Related work and why this is new

* **In-context / behaviour prompting**: ICRT (Fu et al. 2024), BPP (Patel et al. 2026), Vid2Robot, Dasari & Gupta
  (one-shot visual imitation transformers), MOSAIC, BC-Z, DITTO. All condition on the demonstration as a sequence
  (time-indexed tokens or a pooled embedding) and read it by attention from the current state. None defines what
  in the demonstration is binding; none handles failures beyond Markov matching. **New**: a prompt is compiled to
  effects; conditioning is restricted to effect keys and a scene-read progress.
* **PACE** (Chen et al. 2026, arXiv 2610.07917): progress-aligned attention supervision via a hand-designed action
  boundary detector + DTW across demos, and a fast-weight episodic memory. Their boundaries are *action-pattern*
  events (speed, jerk, gripper) with a monotone-correspondence assumption; their memory trusts realised history.
  Their own limitations list "optional, repeated, or reordered subgoals", fixed chunk resolution, and "learn boundary
  discovery end to end". **New vs PACE**: keys are effects (environment changes), not action changes — a retreat or a
  pause produces action boundaries but no effect; progress is read from state and *can go backwards* (P4), where a
  history memory cannot; no boundary supervision, no DTW, no test-time state. We include a "history-trusting
  progress" ablation that reproduces PACE's failure mode on reversals.
* **Keyframe / waypoint extraction**: AWE (Shi et al. 2023), arclength/changepoint heuristics, MDL keyframes, our
  v7.7 L_rec. Path criteria: they keep bends. **New**: an effect criterion; we show AWE-style keys keep detours and
  retries while effect keys do not (ablation "keys = reconstruction").
* **Subgoal-conditioned policies / visual subgoal decomposition**: UVD (goal-distance drops in frozen embeddings),
  SGPT (learned subgoal transitions), hierarchical skill methods. They decompose *known* tasks offline with thresholds
  on frozen features. **New**: unseen task, one prompt, keys from the prompt's own contact channel, achievement read
  learned with cross-demo self-supervision.
* **Progress / reward estimators**: ProcVLM, SARM (annotated stages), RARM (accumulated max progress, history), GVL.
  They need annotations or trust monotone history. **New**: labels come for free from effect timelines of demos of the
  same task; progress is revocable.
* **Temporal alignment**: TCC/TCN, DTW-based imitation, time-contrastive. Alignment presumes the prompt is a valid
  trajectory to align to. **New**: we align *effects*, not time; redundant time is discarded before alignment.
* **Recovery**: RoboRecover, RaC, RACER, EC demos in BPP/iPhUMI. Recovery via data or an external supervisor. **New**:
  recovery is a consequence of reading progress from state; no recovery data needed (EC data, if used, goes to all
  methods equally).
* **Retrieval / nearest-neighbour imitation** (VINN, behaviour retrieval): what BPP's cross-attention is, in effect.
  **New**: we show the failure of state matching under redundancy and replace it with effect matching.

### B.4 Why this is the right forward-looking claim

It is embodiment-agnostic (effects are in the environment), it is what UMI needs (handheld demos are 30 % path noise and
the robot's poses are not the human's), it subsumes PACE's stage problem and adds the reversal case PACE cannot
handle, and it makes "learned key states" an honest claim: the model learns to *recognise* when an effect holds for an
unseen task and to act toward the next one; what counts as an effect is a principle, not a gate.

---

## C. The method (EKP)

Everything below reuses BPP's backbone (ViT-B/16 CLIP per camera, attention pool, 6-layer decoder, U-Net head, pair
prompting, EMA, schedule) and ksp7's existing pieces (`_encode_images`, `sum_pool`, `_prop_gap` γ, H′ goal-in-view,
`BiasedComposer`, prompt plans, eval runner). It **removes**: scorer/gate/budget/L_rec, SetNet prior, hindsight
posterior, filter, hard window, scaffold, CF hinge, necessity head, IRLS/gap-map geometry (kept only as a later arm).

### C.1 Effect-key compiler (prompt side; label-free; numpy; also used on query demos for labels)

Input: a demo at 20 Hz: gripper state g_t (measured finger positions; UMI: width), EE pose p_t, frames x_t, actions.

1. **Contact events**: crossings of the gripper state through a closed/open threshold with hysteresis (LIBERO: finger
   gap; UMI: width), after a 5-step median filter. Each closing c_i is paired with the next opening o_i.
2. **Persistence rule** (what makes a contact pair an *effect*): the pair (c_i, o_i) is an effect iff
   (a) the gripper stayed closed ≥ T_min = 0.5 s, and
   (b) the EE translated ≥ d_min = 3 cm between c_i and o_i (it carried / pulled something), and
   (c) no later closing occurs within r = 4 cm of p_{c_i} before the demo's next effect (a re-grasp at the same spot
   means the earlier pair achieved nothing).
   Effect keys are **E = {post-closing state of each effect pair (grasp/handle-contact), post-opening state of each
   effect pair (release / drawer open / placed)} ∪ {final state (goal)}**, in time order. Each key stores: the two
   camera frames at that time (plus the frame 10 steps later for the "post" state), the gripper state after, the EE
   pose (for γ only), the ordinal k/m, and an inbound-path summary (displacement and duration from the previous key).
3. **What is dropped by construction**: pauses (no contact event), tempo changes (events are time-free), detours
   (robot pose changes, no effect), retreat-and-retry (no contact event), failed grasp-and-release (rule b/c),
   operator hesitation. On LIBERO-Gen clean prompts this yields 2 keys on Combination (grasp; release = goal) and 4 on
   Chain (handle contact; drawer-open release; grasp; place = goal); the goal key is the final state, which coincides
   with the last release. Key recall against BDDL stage changes (`oracle_events`) is a reported statistic (expect
   ≥ 0.95).
4. Why a rule and not a gate: on clean demos a learned gate has no signal (T1/T6/G-b), on redundant demos it has
   never seen the redundancy; a principle that is correct on both and transfers to UMI is worth more than a gate
   that cannot be validated. A learned *effect detector* (vision-based: did the object/articulation move between
   c_i and o_i) is the Tier-2 refinement once EC/B2 data exists (§D.5); its labels are the rule's output on natural
   demos plus EC negatives.

### C.2 Key tokens (prompt encoding)

For key k: `sum_pool` over [CLS_av(k), CLS_wrist(k), CLS_av(k+10 steps), CLS_wrist(k+10 steps), MLP(gripper after),
MLP(ordinal k/m, m), MLP(inbound summary)] → s_k ∈ ℝ^768. **No absolute pose anywhere** (as in ksp7). Per control
step, the gap token γ_k = `_prop_gap`(key pose ⊖ current pose, action frame, 11-d incl. gripper gap) is added:
key token = s_k + MLP(γ_k). Goal key = last key, always unmasked (H′). Memory size m + 1 ≤ 8 (vs 10–20 chunks in BPP).

### C.3 Achievement reader (progress from state)

For each key k, a logit a_k = R(current, key k): a 2-layer cross-attention block (queries = key token s_k ⊕ MLP(γ_k);
memory = the 10 current tokens of BPP's tokenizer *without* absolute proprio + the 7×7 coarse patch tokens of the
current agentview and wrist frames (`_coarse`, 98 tokens) + 2 current gripper-state tokens) → σ(a_k) ∈ [0, 1] =
"effect k currently holds". Monotone chain: A_k = Π_{i≤k} σ(a_i); achievement index **j = Σ_k A_k** (expected number of
achieved keys); next pending key = j + 1. Window weights over keys w_k ∝ exp(−|k − (j + 1)| / τ), τ = 0.5, applied as an
additive log-bias on the decoder's cross-attention (`BiasedComposer`), goal key unbiased (H′). The top-1 pending key's
γ and its two frames also enter as query tokens (as v7.5's gap tokens).

**Self-supervision (exists in the data, no labels):** training query = step t of demo B, prompt = demo A of the same
task. Compile both with C.1. Demos of the same LIBERO-Gen task have the same effect count m (scripted stages; pairs
with m_A ≠ m_B are skipped and counted). Label y_k(t) = 1 iff the k-th effect of B has occurred by t and still holds
at t (for a grasp key: the k-th closing has happened and the gripper has not opened since; for a release/goal key: the
k-th opening has happened; EC query demos, if used, get their reversals from the same rule). L_ach = BCE(a_k, y_k)
averaged over keys, weight 0.5. This is the missing quantity of v7.2–7.7: a state-based progress target that is
consistent with the key definition and needs no simulator state.

**No time input, no history**: R sees only the current 2-frame observation and the key; j is recomputed every step
(memoryless, Fable §11.3 M1). An optional temporal filter is an ablation ("history-trusting"), expected to *hurt* on
P4 — that row is the PACE-mode comparison.

### C.4 Action head conditioning

Unchanged U-Net; global condition = [10 current tokens (no absolute proprio), 2 × γ-gap tokens (next pending key,
goal), the decoder's read of the key memory under the window bias, j as a scalar token]. L_diff as BPP.

### C.5 Objectives and training recipe

L = L_diff + 0.5 L_ach (+ 0.1 L_eq on the patch projection if the relational arm is on). No KL, no gate penalty, no
hinge, no budget, no reconstruction. Prompt redundancy augmentation is **off** in the main model (the claim is
invariance by construction); it is an *ablation* for us and a *baseline* for BPP. Key-pose noise (σ 2 cm frame
offset, p = 0.5) stays on, so γ is a pointer and not an oracle, and the reader must look at the image. Schedule,
EMA, lr, batch as BPP R1 (low data: ws6, 13 epochs ≈ 5 h Combination, 7 epochs ≈ 6.5 h Chain).

### C.6 Test time

Compile the prompt once (C.1, C.2; ≈ 1 ms + m ViT passes). Per step: encode current obs, compute γ_k, a_k, j, window,
decode, diffuse. Log j, argmax pending key, a_k per step → re-localisation metrics for free. Cost < BPP (memory 8
tokens vs 10–20).

### C.7 What replaces / keeps the proprio gap

γ stays as an input to the key tokens and the reader; it is no longer the contribution and no longer the only read:
(i) the achievement reader cannot be solved by γ (holding a grasp or having opened a drawer are not pose facts once
the arm moves on — the labels force vision + gripper), (ii) key-pose noise makes γ coarse, (iii) the ablation "γ
only" vs "γ + vision" is reported. The object-relative visual read (where the bowl is *now* relative to the key frame)
is the **relational arm** (week 2): a single soft-correspondence of the key frame's gripper-neighbourhood patches to
the current agentview patches → displacement token; trained with key-pose noise + L_eq + (if available) EC P3 queries.
It is what P2/P3 and UMI need; on LIBERO-clean it is expected ≈ 0 and reported so.

### C.8 Why each piece is necessary

| piece | removes which failure | ablation that proves it |
|---|---|---|
| effect-key compiler | redundancy invariance (pauses/tempo/detours/retries) | keys = all chunks (BPP memory); keys = AWE/L_rec |
| achievement reader + L_ach | progress without time/index; re-localisation after failure | reader off (window by elapsed fraction = time read); reader with temporal filter (history read) |
| window on pending key + goal in view | acting on the next effect, not the matched chunk | window off (uniform over keys) |
| γ to pending key | precise target on a shared frame | γ off (vision only) / vision off (γ only) |
| key-pose noise | γ not an oracle; vision used | noise off |
| relational arm | object-relative targets (P2/P3/UMI) | arm off |

Implementation estimate (engineer, reusing ksp7 + BPP pipeline): compiler + dataset labels 2 days; key tokens +
reader + window 3 days; eval logging (j, a_k) + reloc metrics 1 day; retry-surgery transform + condition matrix
scripts 1 day; tests/smokes 2 days → **9 working days**. Relational arm: +3 days (week 2).

---

## D. Experimental design — the thesis decides success

All runs: low-data protocol, seed 0, EMA final checkpoint chosen before eval, paired designs (same inits, same prompt
episodes, same transform seeds across models and conditions; `transform_seed`), 500 episodes per condition (50 inits
× 10 held-out tasks), 1 000 for the headline clean rows (two init sets), task-stratified paired bootstrap, per-task
tables, failure taxonomy (`eval_analyze taxonomy`). PACE 10 × 10 reported as protocol-matched only.

### D.1 Protocol R — redundant prompts (eval only; pure numpy; `eval_run.py --prompt-transform`)

| id | condition | tool | tests |
|---|---|---|---|
| R0 | clean | identity | no regression |
| R1 | pauses: 2 × 1.5 s (`pause_short`), 2 × 3 s (`pause_long`) at transit times | exists | stalls, index shift |
| R2 | tempo: `speed_0.5`, `speed_2`, `piecewise_in` | exists | index/slot shift, dilution |
| R3 | **retry surgery** (new, ≤ 0.5 day): reverse-replay a 1–2 s transit segment before the first grasp (frames reversed, delta actions inverted, gripper held) then continue — approach → retreat → approach | new in `prompt_transforms.py` | contradictory chunks |
| R4 | detour prompts (B2 generator: waypoints, dwell, speed; prompt-only demos) | `gen_ksp_detour_demos.py` — **never run; 1-day probe first** | detours |
| R5 | mixed "UMI-like": R1 + R2 + R3 on the same prompt | composition | the real target |
| R6 | delete-event vs delete-transit (`delete_event`, `delete_transit`, 30 %) | exists | which chunks carry the task (BPP) / key recall (ours) |

Metrics: success; **paired drop from R0** (the headline); timeouts; for EKP: keys compiled (count, recall vs oracle
events, precision = no pause/retry chunk kept); for BPP: attention mass on redundant chunks (`eval_analyze attention`,
`--log-attention`).

### D.2 Protocol P — failures during execution (`eval_run.py --perturbation P1..P4`)

P1 slip, P2 target displaced (4 cm; and 8 cm), P3 drop, P4 effect reversal (Chain). Metrics: recovery success rate,
**re-localisation accuracy** (EKP: pending key vs oracle next-unsatisfied stage from `oracle_events`/
`next_unsatisfied_sequence`, per step after the trigger; BPP: attention-argmax chunk vs oracle stage,
`eval_analyze reloc`), **time-to-relocalise** (steps until the predicted pending key equals the oracle's), per-kind
rows. Prediction: EKP ≥ BPP on P2/P3 (object-relative) and P4 (reversal), ≈ BPP on P1.

### D.3 Protocol C — clean (no-regression + SOTA context)

Combination and Chain clean, 1 000 paired episodes vs BPP R1; full-data (50 demos) rows for both as insurance vs the
author checkpoints (78.4 / 86.8) and PACE (83.3 / 94.0, cited with the protocol caveat).

### D.4 Baselines and ablations

Baselines (all on identical data and schedule):
1. **BPP R1** (exists; Chain paired eval pending).
2. **BPP + redundancy augmentation** (train with R1–R3 transforms on the prompt; 2 runs). The strongest fair
   baseline for goal (1); if it matches EKP on R, the claim narrows to recovery + 4× fewer tokens + explicit keys.
3. **BPP + test-time keyframe prompts** (`--keep-method gripper_event | arclength | changepoint`, keep 40 %, delete):
   "simple fix" baselines; AWE-like.
4. **BPP goal-only** (`only_use_last_step_of_prompt: true`, 1 run per suite): shows what the benchmark hides — if
   goal-only ≈ full on Combination, the suite is goal-conditioned (we say so in the paper).
5. **C0-full** (ours v7.5; γ goal read only): the "pose read" version of us.
6. PACE: numbers cited; "history-trusting progress" ablation of EKP (C.3 filter) as the in-house analogue.

EKP ablations (Chain first, Combination second): keys = all chunks; keys = reconstruction/AWE; reader off (time
window); reader with history filter; window off; γ off; vision off; key-pose noise off; relational arm on/off; prompt
augmentation on (shows it is not needed).

### D.5 Data generation (risk-managed)

B2 detours and EC (P1/P3 replanned) generation exist but have never run on the server. Day-1 probe (5 tasks × 20
demos, 5 GPUs, ≤ 2 h). B2 prompts are eval-only (R4). EC demos are **not** in the main model's training (the claim is
no failure training); they serve (i) the Tier-2 learned effect detector negatives and (ii) a "+EC data" row for *both*
BPP and EKP in week 3 if time permits (RaC-style fairness).

### D.6 Schedule (16 A100; A g0–7, B g0–7)

| dates | what | GPUs |
|---|---|---|
| Oct 14–15 | **Falsification day** (§E.2): BPP R1 + C0-full × {R0, R1a/b, R2a/b/c, R3} × {Comb, Chain} (500 ep each ≈ 1 GPU-h) + P1–P4 both models (already scheduled) → 40 GPU-h, done in ≈ 4 h on 12 GPUs; B2/EC probe on 4 GPUs; BPP goal-only training (2 × 5 h) | 16 |
| Oct 16–24 | implement EKP (9 days); from Oct 20: 2-epoch smokes (reader val BCE/accuracy ≥ 0.9, key recall ≥ 0.95, cell loss ≤ 1.03 × BPP@2ep); BPP + aug training (2 × 6 h); keyframe baselines eval | 4–8 |
| Oct 24–27 | EKP low-data Combination (ws6, 5 h) and Chain (ws6, 6.5 h); full R/P/C matrices (≈ 25 GPU-h per model-suite) | 12–16 |
| Oct 27–Nov 2 | ablations (10 runs × 30 GPU-h = 300 GPU-h ≈ 1 day on 16 GPUs) + their R/P evals; relational arm smoke → Combination/Chain rerun with arm if P2/P3 improve ≥ 5 pt | 16 |
| Nov 2–7 | full-data EKP + BPP (insurance; 2 × 11 h on 6 GPUs); R4 detour evals if B2 ran; UMI pilot (user) | 12 |
| **Nov 8** | **results frozen**; Nov 8–15 writing, figures (key timelines, j traces under P-conditions, attention vs keys) | 2 |

UMI must start in week 2 (collection), not week 4.

### D.7 UMI experiments that complete the story (W3–W4, RealMan RML63III-6FB)

5 tasks (pick-place variants, drawer/lid), 20 handheld demos/task with natural hesitation and re-grasps (the 30 %),
feasibility labels post hoc (`gen_ksp_feasibility_labels.py`). Keys = width events + goal (C.1 with width thresholds);
γ in the table-tag frame with σ 5 cm noise; relational arm on. Rows: (i) clean vs messy prompt (same task) —
invariance on real redundancy; (ii) objects displaced 5–15 cm vs the prompt — object-relative read; (iii) a knock /
forced release during execution — re-localisation; (iv) BPP trained on the same UMI data for every row; (v) key
timelines vs human-labelled effects. 20 trials per row is enough for ≥ 20-pt gaps.

---

## E. Honest risk assessment

### E.1 What could fail
1. **BPP does not break on LIBERO redundancy** (goal read makes the path irrelevant on Combination; Chain unknown).
   Likelihood: real on Combination, moderate on Chain. Consequence: goal (1) has no LIBERO row; the paper's goal-(1)
   evidence is Chain (if it breaks there), key-recall/precision analysis, token efficiency, and UMI.
2. **BPP recovers from P1/P4 as well as we do** (Markov state matching on observable states). Likelihood: high for P1,
   medium for P4. Consequence: goal-(2) LIBERO evidence = P2/P3 + the explicit re-localisation quantity; P2/P3 need the
   relational arm, which has collapsed before (now: key-pose noise + L_eq + patch-level reader; still a risk).
3. **Reader shortcut**: a_k solved from gripper state + ordinal without vision (works on clean, fails on Chain P4 /
   UMI). Detect by the "vision off" ablation and by reader accuracy on P4 states; fix by masking the gripper token
   with p = 0.3 in L_ach.
4. **Effect counts differ between demos of a task** (teleop-prefix tasks, stove tasks without gripper events): pairs
   skipped; stove/turn-on tasks have no contact pair → goal-only program (reported; it is honest and still works).
5. **Datagen never ran** (B2/EC): R4 and the Tier-2 detector may not exist by Nov 8; R1–R3/R5 do not depend on it.
6. **Single seed**: per-task swings dominate aggregates; mitigated by paired drops-from-clean and 1 000-episode
   headline rows; stated plainly.
7. **PACE**: if Chain clean ends below their relative gain, position on the axes they never tested (redundancy,
   reversal, no boundary supervision) and include the history ablation.

### E.2 The 1-day falsification test (run first; ≈ 4 h wall on 12 GPUs, tooling exists except R3)
BPP R1 (Combination ckpt `768fd270…`, Chain R1 ckpt) and C0-full, paired on the same 50 inits × 10 tasks, conditions
R0, R1a (pause_short), R1b (pause_long), R2a (speed_0.5), R2b (speed_2), R2c (piecewise_in), R3 (retry surgery —
implement first, 2 h), R6 (delete_event / delete_transit), plus P1–P4. Read-out:
* **Go**: BPP drops ≥ 10 pt (paired, CI excl. 0) on ≥ 2 of {R1, R2a, R3, R5} on either suite, or ≥ 15 pt on P2/P3.
  → build EKP as specified; the paper's main table is Protocol R + P.
* **Partial**: BPP drops only on Chain → Chain is the main suite; Combination is the no-regression row.
* **No-go**: BPP within 5 pt of clean everywhere and recovers P1–P4 → LIBERO cannot carry the thesis. Fallback (E.3).

### E.3 Fallback that still respects the thesis
Keep EKP (it is simpler than v7.7 and no worse on clean), make the paper's evidence (i) the explicit re-localisation
quantity and its accuracy/latency under P2/P3 with the relational arm, (ii) Chain order under R + P4 with the
history-trusting ablation, (iii) UMI redundancy/displacement rows, and (iv) a 3-step LIBERO-Gen chain suite (generator
supports chaining; 10 tasks, 20 demos each ≈ 1 day of generation) *only* if the B2/EC probe shows the generator works
on the server in week 1. Never return to the gate/budget line: its "which" signal is the wrong notion (A.3.2).

---

## F. Decisions requested from the PI
1. Approve the reorientation: Chain + Protocol R/P are the main results; Combination is a no-regression row.
2. Approve removing the gate/budget/belief/IRLS machinery from the main model (kept in the repo as ablations).
3. Approve running the falsification matrix today, before any new code beyond the retry-surgery transform.
4. Start UMI collection in week 2 with deliberately messy demos (hesitation, re-grasps, detours).

---

## G. Round 2 (PI critique, learned effect detector, literature, G-a/G-a′) — Fable, 2026-10-14

### G.1 Verdict on "what actually changed vs BPP?"
The PI is right about the architecture: ViT, cross-attention decoder and U-Net are BPP's. That is deliberate (one
backbone, one clean ablation ladder), but it is not enough: a reviewer who sees "fewer memory tokens + a progress
head + a window bias" with *thresholded gripper keys* will call it incremental and heuristic, and gripper-transition
keyframes are standard (AWE's velocity+gripper baseline, PerAct, Instant-Fold, OGPO). The Round-1 compiler is also
factually weak on Chain: 3 of the 10 test tasks have a non-gripper first effect (push plate, turn on stove, open
drawer by hooking) which rules (a)–(c) miss; "4 keys on Chain" was optimistic.
**The contribution must therefore be a learned quantity BPP does not have — an *effect function* — plus the protocol
in which its absence breaks BPP/PACE.** In the strongest form the method has exactly ONE new module and one new
training signal:
* **Effect function g(s, κ) ∈ [0, 1]** = "the effect recorded by key κ holds in scene s". κ = (frame pair before/after
  the effect, both cameras, gripper state after); s = the current observation (2 frames, 2 cameras, 7×7 patch tokens
  from the healthy correspondence path of G-a, gripper state). Architecture: the G-a soft-correspondence block
  (key-frame patches ↔ current patches, L_eq-trained) feeding a 2-layer cross-attention reader; ~1 M new parameters.
* g is used **twice**: (i) at compile time, along the prompt itself — a candidate boundary b is an effect key iff
  g(x_t, κ_b) is a *persistent step*: ≈ 0 for t < b, ≈ 1 for all t ≥ b until the end (a failed grasp steps up and
  back down → rejected; a pause or a detour has no step → rejected; a knob turn / plate push steps and stays →
  accepted even without a gripper event); (ii) at execution — progress j = Σ_k Π_{i≤k} g(s_t, κ_i), revocable, no
  history, no time. The compiler and the achievement reader are the same function; the method is "one module".
* **Candidates** at compile time: gripper crossings ∪ velocity minima/pauses ∪ direction changes (PACE's action-cue
  set). PACE's weakness ("a pause is a boundary cue, so pauses create spurious stages") becomes our illustration: the
  cues are only candidates; effects are what survive g's persistence test.
* Diagram in words: prompt → candidates → g-persistence filter → m effect keys (frames, gripper, ordinal, inbound
  summary, γ) → key tokens; current obs → tokens (no absolute pose) → g per key → j → window bias on key j+1 (+ goal
  unbiased) → BPP decoder → U-Net. Losses: L_diff + 0.5 L_g (+ 0.1 L_eq). Nothing else.

### G.2 Decision on the learned effect detector — **adopt as main, merged with the reader**
Label sources (in order of cleanliness; all training-time only, test uses the prompt alone):
1. Gripper-rule effects on natural demos (label-free; covers all Combination tasks and 7/10 Chain test-task types);
2. **Offline goal-predicate traces of training demos** — already implemented (`tools/prepare_native_predicate_supervision.py`,
   `oracle_events.stage_completion_steps`): persistent predicate changes give the non-gripper effects (plate pushed,
   stove on, drawer open). Privileged (simulator state), training tasks only, stated as such; on UMI replaced by the
   gripper rule + ≈ 100 human-marked effects (1 h of labelling);
3. Negatives: every non-effect candidate along a demo (pauses, velocity minima, direction changes) with the target
   "no step"; synthetic reversals (R3 surgery) and, when the datagen runs, EC failed attempts.
   The persistence target for g along a demo is derived from 1–2: y(t, κ_b) = 1 iff t ≥ b and the effect still holds.
   Cross-demo positives use effect order within a task (same count; mismatches skipped and counted).
Failure modes and mitigations: **wrist-camera motion** (everything changes) → the wrist branch of g sees object-in-
gripper cues only, the agentview branch carries scene differencing; on UMI (moving camera) g relies on the wrist branch
and gripper width, so UMI effect recall is reported separately. **Occlusion at the effect moment** → κ uses the frame
10 steps after the candidate (arm has retreated) and the frame before the approach. **Identical bowls** → the key
frame fixes *which* location changed; with a fixed layout g compares the same region; under displacement (UMI) the
ambiguity is real and is reported as a limitation. **Shortcut via gripper state + ordinal** → gripper token masked
with p = 0.3 in L_g; the "vision off" ablation must lose on Chain P4 and stove/plate tasks. **Persistence threshold**
→ step detection on g's trace is parameter-light (mean after − mean before ≥ 0.5, min after ≥ 0.5); reported.
Cost: labels = one offline pass over 475 training tasks (predicate traces exist for the formal plan; otherwise ≈ 2 h
CPU); g adds < 5 % step time. Readiness: +3 engineer-days over Round 1 (12 total, Oct 16–28) because the reader
exists in both uses — Tier 1 (rule keys + g at execution) lands Oct 24 as the safety net, the g-based compiler Oct 28.

### G.3 Novelty and positioning (revised)
* **Framing adopted**: *prompt progress is a function of the world, not of the past; the prompt's keys are effects,
  not motions.* Headline figure: undo a completed effect mid-task (P4 drawer closed again / P1–P3 grasp undone) —
  history-based progress (PACE's fast-weight memory; our "history-trusting" ablation = running-max filter on j) keeps
  advancing, BPP's attention jumps back only when the state is observable and never tells you *where*, EKP's j goes
  back and its pending key is measurable (accuracy, latency).
* **vs PACE**: their boundaries are action change-points (pauses included) aligned by monotone DP and used only as a
  training-time attention target; their gain comes from history (fast weights). Ours: effects filtered by a learned
  persistence test (pauses/retries rejected), revocable state-based progress, no DP, no stateful memory, and the two
  protocols they did not run (messy prompts, perturbations). Reproducing PACE (dual-edge supervision + TTT memory) is
  ≈ 1 week — not affordable; check for public code on day 1; if absent, cite their numbers with the protocol caveat
  and run PACE-lite = BPP + history-trusting progress window as the in-house analogue of the mechanism.
* **vs BPP-revised**: they show pause/slowdown/jitter sensitivity and attention jump-back on *drawing*; so pause/tempo
  rows are confirmatory, not the headline. Our new rows are contradictory content (retry, detour), manipulation
  failures with object-relative recovery (P2/P3; now feasible with the G-a geometry), and the re-localisation
  quantity. Their jump-back result also supports my prediction that BPP recovers observable regressions (P1/P4) —
  state it, and make P2/P3 + latency the differentiators.
* **vs OGPO**: gripper-segment key states as VLA post-training goals; not prompt-conditioned, gripper-only, no
  persistence/retry semantics. **vs AWE/keyframe heuristics**: path criteria (keep bends); ours is an effect criterion.
* **Main suite = Chain** (effects, order, non-gripper effects, P4). Combination = no-regression + P1–P3. LIBERO-Gen
  overlap (issue #3) was checked in P0: no overlap with our selection (`K7_P0_tests.md` §d).

### G.4 G-a / G-a′ consequences
G-a PASS: the correspondence path (L_eq + H′) is healthy → it becomes the visual front-end of g and of the P2/P3
object-relative read; no new geometry work. G-a′ FAIL (key-pose noise → 0.82× read): **noise OFF on LIBERO** (γ is a
clean input; on a fixed layout noise only deletes information). Noise ON only in the UMI model (σ 5 cm, table-tag
frame) and in an optional P2/P3 arm with noise on *non-goal* keys only (goal γ clean). The ablation "γ only / vision
only" quantifies γ's share honestly.

### G.5 Falsification matrix (start today on existing checkpoints) and schedule
Models: BPP R1 Combination (`768fd270…`), BPP R1 Chain, BPP author checkpoints (both suites; shows the failure is not
low-data), C0-full. Paired, 50 inits × 10 tasks, `--log-attention` on BPP.
Conditions: R0 identity; R1 `pause_short`, `pause_long`; R2 `speed_0.5`, `speed_2`, `piecewise_in`; R3 retry surgery
(implement first, ≈ 2 h: reverse-replay 1–2 s of the first transit, inverted deltas, gripper held); R6 `delete_event`,
`delete_transit` (30 %); P1, P2 (4 cm and 8 cm), P3, P4 (Chain). Read-outs: paired drop from R0 per condition and
suite; attention mass on inserted chunks; attention-argmax jump-back after each P trigger (the BPP-revised metric) and
its latency; failure taxonomy. Go/partial/no-go as §E.2, with the undo test (P1/P3/P4) added to the Go criterion:
Go also if BPP's post-trigger attention argmax is wrong-stage ≥ 30 % of steps or recovery ≤ 60 % on ≥ 2 of P2/P3/P4.
Schedule: Oct 14–15 matrix + datagen probe + PACE code check + BPP goal-only/aug training; Oct 16–24 Tier 1 (rule keys
+ g reader, smokes from Oct 21); Oct 25–28 g-based compiler + candidates; Oct 28–Nov 3 main low-data runs (Chain
first) + R/P/C matrices; Nov 3–7 ablations (9 runs), full-data insurance, UMI pilot; **Nov 8 freeze**.

---

## H. Round 3 (P1–P4 result, E_comp_C_hw, merging g with the Relational Gap Reader) — Fable, 2026-10-14

### H.1 Does v8 change after P1–P4? In emphasis, yes; in structure, no.
C0-full ≈ BPP under P1–P4 (better only P4, behind P1/P3 by 2–6, P2 tied; prior vs filter irrelevant) confirms §A.4 and
§11.3: BPP's Markov read recovers observable regressions, and the v7 belief machinery adds nothing — it is dropped
from v8 without regret. The informative part is **C0 < BPP on P3** (object teleported): a policy that reads the
prompt's *pose* (γ to the grasp pose) is worse than one that reads the image when the pose is invalidated. That is the
paper's motivation for B stated by our own data. Goal-(2) evidence is therefore: (1) P2 at 8 cm and P3, where the
prompt's poses are wrong — expected ordering C0 (pose) < BPP (image match) < v8 (object-relative residual to the
pending key); (2) the re-localisation quantity (pending key vs oracle stage: accuracy, latency) — BPP has none; (3)
Chain P4 and the undo test against the history-trusting ablation; (4) UMI displaced objects. Both at 65–70 % leaves
headroom; whichever method reads the object's current location wins it.
C needs nothing beyond j in the main model: training queries already cover every "before effect k" state (y_k = 0),
which is what a slip or drop looks like, and the claim stays "no failure training". Displaced-object states are never
rendered in natural data; the main model relies on B's correspondence (L_eq-trained) for them, and a "+EC data" row
(both BPP and v8, W3, only if the datagen runs) quantifies what failure data adds. No rewinding of demos is needed.

### H.2 Merge g with the Relational Gap Reader — **adopt, with one modification (the effect footprint)**
"Effect k holds ⇔ small residual between the current frame and key k's post frame" is not sufficient: before the
effect most of the scene also matches the post frame, and the arm is a large residual wherever it stands. Define g
**contrastively inside the effect's own footprint**: from the prompt alone, correspond key k's *pre* frame (b − 10) to
its *post* frame (b + 10); the region where they disagree (after the similarity fit removes camera motion) is the
footprint F_k — the bowl that moved, the drawer front, the knob. Then r_k^post / r_k^pre = residual of the current frame
to the post / pre frame pooled over F_k, and g_k = σ(MLP(r_k^post, r_k^pre, confidence, gripper gap, γ_k)): effect holds
iff the footprint looks like *after*, not *before*. This fixes the arm problem (the arm is rarely in F_k except at
grasp, where the wrist branch and gripper carry the signal), the occlusion problem (pre/post frames are 10 steps
away from the contact) and gives g a scale-free target. B keeps its original role: the residual map to the *pending*
key (what still has to change) feeds the action tokens; so one correspondence computation serves A (persistence
filter along the prompt), C (progress) and the head (conditioning). L_g finally gives B a gradient that *needs* the
object-relative read on clean LIBERO (the labels cannot be solved by γ once the arm has moved on), which is what
every previous attempt to keep B alive lacked.
v7.7 gate as candidate scorer: **no** (ablation/figure only). Its "which" signal (L_rec + L_diff) is a path criterion
that keeps bends; as a candidate proposer it adds a budget knob and training noise for no recall gain — the rule
candidates (gripper crossings ∪ velocity minima/pauses ∪ direction changes > 30° ∪ final state) already have recall
≈ 1 and cost nothing, and g does the filtering. Use E_comp_C_hw's kept set in the paper as "learned path keys": on
retry/detour prompts it keeps the turning points, g rejects them — one figure, no code.

### H.3 Final module list for the figure
* **A — Effect-key compiler** (no parameters of its own). In: prompt at 20 Hz (2 cameras, gripper state, EE pose,
  actions). Candidates: gripper crossings, velocity minima/pauses, direction changes > 30°, final state. For each
  candidate b: pre frame x_{b−10}, post frame x_{b+10}, footprint F_b from B(pre ↔ post), g trace g(x_t, κ_b) along the
  prompt (B + C) → persistent-step test (mean after − mean before ≥ 0.5, min after ≥ 0.5). Out: keys E_1..E_m (+ goal
  = final state): pre/post frames, F_k, gripper after, EE pose after (for γ only), ordinal, inbound summary. Labels:
  none. Reported: recall vs oracle stage completions; precision on R-prompts (no pause/retry/detour key kept).
* **B — Relational Gap Reader** (v7.6, validated at G-a). In: key k pre/post frames (7×7 coarse, wrist 14×14 fine),
  current frames. Out per key: correspondence P, similarity θ (camera motion), residual map G_k (object motion),
  confidence c_k, footprint-pooled residuals r_k^pre, r_k^post, residual tokens for the pending key and the goal.
  Loss: 0.1 L_eq (known random similarities; label-free).
* **C — Effect function and progress** (new). In: (r_k^pre, r_k^post, c_k, gripper gap, γ_k) per key. Out: g_k;
  j = Σ_k Π_{i≤k} g_i; pending key j + 1; window bias on it (goal unbiased); scalar token j. Loss: 0.5 L_g = BCE(g_k,
  y_k(t)) with y_k(t) from the query demo's own effect timeline (gripper-rule effects, label-free; offline
  goal-predicate traces of training demos for non-gripper effects, privileged and stated); cross-demo pairing by
  effect order. Gripper token masked p = 0.3. No time, no history.
* **D — BPP head** (unchanged): decoder cross-attending to the key tokens under the window bias, current tokens
  without absolute pose, γ and residual tokens of the pending key and goal → U-Net; L_diff.
Total new parameters ≈ 1 M (C) ; B and D exist. Total loss L_diff + 0.5 L_g + 0.1 L_eq.

### H.4 rec_weight
§10.2 meant the *relative* clause: "L_rec-greedy subset worse than events-first (+10.2 % late cell)" → 0.5; not an
absolute +8 %. E_comp_C_hw ran at 0.5 with recall 1.0 and no collapse: keep 0.5 for E_comp_C.

---

## I. Round 4 (effect stats before E2) — Fable, 2026-10-14
Inputs: `k8_effect_stats` on all training demos (stove 0.35 label-valid; black-bowl set-down-and-regrasp 0.64–0.73;
3 non-gripper tasks with only FINAL; 'no_motion' the top rejection).
1. **Rule (b) — drop (accepted).** A sustained contact that is not followed by a nearby re-grasp is an effect even
   without EE travel (knob turn, press); failed grasps are caught by (a) short and the re-grasp rules. Keep
   `min_closed = 10`. Kinds stay GRASP/RELEASE; the knob's RELEASE post frame (stove on) is the persistent effect.
2. **Set-down-and-regrasp — MERGE, not drop.** If c_{i+1} lies within 4 cm of p(o_i), treat pairs i and i+1 as ONE
   effect: GRASP key at c_i (first grasp, key frame shows the object at its pick location — what must be re-pursued
   after a drop), RELEASE key at o_{i+1}; reason 'merged'. Dropping pair i would label the demonstrator's first hold
   as "not yet grasped" and put the grasp key frame at the set-down spot. With holding labels (§review item 2),
   holding = closed within either pair. Kinds sequence stays G R, so alignment recovers.
3. **Non-gripper first effects — (a) accept for Tier 1, report it.** (b) rejected: dwell/turn candidates are the
   redundancy we claim to ignore; without a learned persistence filter they are the wrong key. (c) rejected for now:
   a train/test compiler mismatch is a reviewer's first question; it becomes legitimate only as Tier 2, where the
   same learned g filters motion candidates at train AND test (predicate traces then serve as g's labels, not as
   keys). Affected Chain test tasks after (1): push-plate and the two hooked-drawer tasks = up to 3/10; they are
   goal-conditioned on the first step (keys = second-step G R + FINAL), so first-step P4 re-localisation is not
   expected on them in Tier 1 — stated in the paper.
4. **Label-valid threshold 0.8 — a report, not a gate.** Rows without valid labels already train without L_g; never
   exclude tasks (it would change the training data vs BPP). After (1)+(2) expect ≥ 0.85 mean; log per task.

---

## J. Round 5 (E1 smoke) — Fable, 2026-10-14
E1: labels/g/j all pass (eff_valid 0.986, g_acc 0.986, j_mae 0.034); l_diff 1.08× BPP at 2 ep, ratio falling
(1.28× → 1.08×), vs v7.5 C0 Chain 1.6× in the same window.
**(A) E2: GO NOW, no method change, in parallel with E0.** The 1.03× gate was written for a model with every chunk in
memory; S8 keeps 2–4 keys and no transit path, so an 8 % loss gap at 0.15T with a falling ratio is expected, not a
defect, and loss is not success (C0 Chain at 1.6× still ran). Do NOT add all-chunk tokens as unwindowed memory: it
puts the redundant chunks back and voids the invariance claim. The only addition consistent with the thesis is the
inbound-path summary per key (§C.2: net displacement, rotation, duration from the previous key — path *statistics*,
not chunks); it is data-level (`to_prompt_plan`), ≈ 2 h. Run it as a 2-ep smoke on the idle 1012 GPUs while E2 Chain
trains; adopt for E2 Combination only if it closes the gap to ≤ 1.03× with g_acc unchanged. E2 does not wait for E0:
E0 decides the paper's framing (which rows are headline), not whether S8 must exist.
**(B)** (i) accept: a terminal GRASP without release always gets FINAL (kinds G F). (ii) accept the weak rule: reject
a contact only if travel < 1 cm AND rotation < 10° AND it is not the demo's last contact; log 'touch'. (iii) accept
10 cm merge radius (rim grasps), with two guards: log every merge with its distances, and report the per-task kinds
histogram; if a Chain task's valid rate drops after the change, a genuine effect was merged — revert to 4 cm for
that suite. **(C)** parallel.

---

## K. Round 6 (E0 falsification: GO) — Fable, 2026-10-15
Read: `results/K8_E0_falsification.md` @ 208cd4c. Tempo separates BPP on both suites (Comb −32/−31, Chain −18/−17;
BPP becomes a wrong-place / step-transition policy); Chain RSR 10–22 %; BPP attends to inserted chunks at ≈ their
share; retry does not separate; C0-full degrades like BPP; C0 Chain clean 1.6 %.
1. **retry → no-regression row (accept).** Its mechanism is real (attention 1.04–1.18× on the back-step, more in
   failures) but on a fixed layout the goal read survives it; do not manufacture a harder retry. **Natural-mess
   prompts: yes, one row per suite, not headline** — prompt demos that k8_effect_stats already flags (rejected
   contacts, merged pairs, long dwells); ≈ 1 GPU-h per suite plus a small eval flag. It is the only row whose
   redundancy is real rather than synthetic and it pre-empts the UMI question; keep it if the flag is ≤ 2 h, else drop.
2. **C0-full → baseline row "key selection without effect semantics" (accept).** It keeps every chunk (kept/n = 1)
   and localises with a time-structured belief, so tempo enters through the belief; the row shows that keys per se
   do not buy invariance — effects and state-read progress do. Say exactly that in the paper.
3. **Chain gate on the E1 2-ep S8 clean eval:** ≥ 20 % → proceed as planned; 5–20 % → E2 continues, diagnostics in
   parallel; < 5 % → stop E2 Combination planning, diagnose Chain first. Diagnostics (in this order, all exist):
   (i) taxonomy — wrong_object dominant means the pending key's object is not read; (ii) `k7_probes pa`-style
   prompt-sensitivity on the S8 checkpoint (same scene / other goal, other scene): Δ ≈ 0 means S8 reads nothing from
   the prompt — the v7.2 failure — and the fix is on the key tokens / window path, not the compiler; (iii) eval with
   an oracle progress window (j from the simulator's achieved stages) to separate "progress wrong" from "read wrong";
   (iv) l_diff ratio trajectory of the 7-ep run (must keep falling below 1.08×).
4. **Tempo leak in key chunks — v8.1 arc-length anchoring: implement behind a flag now (CPU tests), restart only on
   measurement.** The key's 20-step action chunk from pre = event − 10 steps *is* a tempo channel (half the motion at
   speed 0.5, static poses next to a pause) and the pre/post frames shift with tempo; v8.1 (pre/post = last/first step
   with pose change ≥ d cm or θ° from the event pose; chunk resampled uniformly in arc length) makes keys invariant by
   construction and is the honest form of "world, not time". Decide the E2 restart on S8's own pause_long / speed_0.5
   drop measured on the E2 checkpoint (or the E1 2-ep one now): ≤ 5 pt → no restart, v8.1 goes into the full-data /
   final runs only; > 5 pt → restart E2 with v8.1 (Chain ≈ 10 h, affordable once).
5. **E3 rows (accept, two additions).** Headline: clean; pause_long, speed_0.5, mixed (both suites); P2-8 cm, P3, P4
   (Chain), P2 on Combination; retry and natural-mess as no-regression rows; attention figure as motivation.
   Add (a) re-localisation accuracy / latency from v8 traces on every P row (BPP: n/a, stated), (b) the
   `--v8-history` ablation on P4 and P3 only (eval-only; the "world, not past" comparison), and (c) ONE training
   baseline: **BPP + tempo augmentation** on Combination (pause/speed warps on the prompt, 13 ep ≈ 5 h) — the first
   thing a reviewer will propose against the headline; v8 beating it without augmentation is the claim, v8 matching
   it narrows the claim to "by construction + recovery". No other new runs.

---

## L. Round 7 (user pushback on v8.1; deep re-check of v8) — Fable, 2026-10-15

### L.1 Q1 — v8.1 is withdrawn as a plan item; the user is right about the frames
The pre/post FRAMES at event ∓ 10 steps are fine: under a pause or 0.5× tempo the frame moves a few cm and the
image is nearly the same; what they show (object on table / in gripper / placed) is what the key means. The only
tempo channel in a key is its 20-step ACTION chunk (half the motion at 0.5×, static rows next to a pause). Keys are
states, not motions, so the minimal and principled fix is **no action chunk in the key token** (pre/post frames,
gripper state after, ordinal, γ remain) — not arc-length anchoring. Since this changes training inputs it is folded
into the v8.2 retrain below rather than done alone; S8's own tempo drop is still measured in E3 (it is an E3 row).

### L.2 Q2 — audit
(a) **Confirmed.** Seven task-tuned thresholds patched after seven failure cases is "gripper keyframes + heuristics";
gripper keyframes are not novel (OGPO, PerAct, AWE baseline). As the *test-time compiler* the rules are the paper's
weak point; as a *bootstrap for labels* they are unobjectionable. (b) **Half confirmed.** g → j = Σ Π g → window →
head is one differentiable path with one new loss (L_g; L_eq belongs to B's features) — not a stack. The modularity
problem is concentrated in the compiler. (c) **Recommended — it is a unification, not a rename (§L.3).** (d) **The
insight survives, with evidence already in hand:** C0-full had the same γ and lost −18/−22 on tempo, so the
invariance gain is memory content (effect keys), not proprio; on displacement (P2-8 cm) proprio *hurts* (C0-full
14.7 % RSR < BPP 27.8 %), so the recovery rows can only be won by the visual residual to the pending key. Rows that
answer "is it proprio again": P2-8 cm / P3 (primary), plus γ removed from g (done) and, if time, one S8-γ-off Chain
run. (e) **Today: solid poster. With §L.3 and the E0 numbers (BPP −31 pt, RSR 10–22 %): strong paper; highlight if
the undo figure and the natural-mess row land.** Sentence: *"A behaviour prompt is a checklist of persistent
effects, not a trajectory in time: one learned persistence test strips the prompt of whatever left no lasting change
and tells the robot, from the scene alone, which effect is still missing — so the policy ignores pauses, tempo and
retries it never trained on, and resumes after failures that undo its progress."* Figure: (top) a messy prompt
timeline, the effects that survive the test vs BPP's attention spread over paused/retry chunks; (bottom) a P4/P3
episode, j dropping when the effect is undone and recovering, BPP and the history-trusting ablation flat; inset the
−31 / −18 pt bars. Riskiest assumption: g, trained on gripper-labelled effects, transfers to unseen tasks' footprints
(and non-gripper effects) at 7×7 cells — measured by key precision/recall on held-out prompts before E3.

### L.3 v8.2 — one learned persistence test for both jobs (minimal design)
**Principle.** A key is a change that is still true at the end of the demonstration; a grasp is a key iff its release
is. Everything else (pause, tempo, detour, touch, failed grasp, set-down-and-regrasp) fails this test with no rule.
**What g sees (unchanged from §H):** key κ_b = (pre frame b − 10, post frame b + 10, both cameras, gripper after);
footprint F_b = cells where pre and post disagree; r^pre, r^post = footprint-pooled similarity of the current frame to
pre / post; g(s, κ_b) = σ(MLP(r^post, r^pre, r^post − r^pre, conf, gripper gap)) — no γ, no time.
**Compile (motivation 1):** candidates = every 1 Hz chunk boundary ∪ gripper crossings (no thresholds). For each b:
(1) change: footprint mass concentrated, max_cells(1 − cos(pre, post)) ≥ δ (δ = 0.3, generic; a pause/transit boundary
has none); (2) persistence: g(x_T, κ_b) ≥ 0.5 — the final frame still shows the change (set-down release, failed-grasp
release, intermediate push positions fail; drawer open, plate pushed, placed object pass); (3) grasp rule as a
consequence of (2): a candidate with gripper closing is kept iff the next candidate overlapping its footprint passes
(2); (4) footprint NMS: among passing candidates with footprint IoU > 0.5 keep the earliest whose post state matches
the end (one key per effect, tempo-independent). Keys = survivors + FINAL. Two generic constants (δ, IoU) replace
seven task-tuned ones; non-gripper effects (push plate, hooked drawer, knob) are covered by construction.
**Progress (motivation 2):** unchanged — j = Σ_k Π_{i≤k} g̃_i on the live scene, g̃_grasp = max(g_grasp,
g_release_of_same_pair); pending key = first missing effect; revocable.
**Labels for L_g (training only):** positives/negatives along the query demo from (i) the Tier-1 rule keys (bootstrap)
with holding semantics for grasps, (ii) offline goal-predicate traces of training demos for non-gripper effects — now
legitimate, because the test-time compiler is g itself, not a different rule, (iii) "no change" targets at pause /
transit boundaries (self-defined by pre ≈ post), (iv) end-frame targets: for every candidate b of a training demo,
y(x_T, κ_b) = 1 iff b is a labelled release/articulation key, 0 for failed/set-down releases and transit boundaries —
this is the label the compile test needs and it exists in the data.
**What it removes:** effects.py rules (min_closed, regrasp radius, touch, merge radius, final_gap, terminal-grasp) as
test-time logic; the key action chunk. **What stays:** B (features), g, j, window, BPP head. The method reads as
"BPP + one learned effect function used three times (compile, progress, conditioning)".
**Failure modes:** effects undone by a later effect of the task (place A, then move A again): (2) rejects the first
placement — correct, it was not persistent; prompts cut before persistence can be checked: the final frame is the
prompt's last frame by definition (a demo is complete); 7×7 resolution vs small displacements (push by 3 cm): g may
pass intermediate push positions — NMS keeps one key, the earliest matching the end; identical bowls: footprint fixes
the location. Transfer of g to held-out footprints is the risk; the read-out is key precision/recall vs oracle stage
completions on held-out prompts (clean and messy), reported before E3.
**Cost and slotting:** 3–4 engineer-days (candidates at chunk boundaries, change term, end-frame test + labels, NMS,
holding labels, no key actions; CPU tests) during E2 (Oct 15–18); 2-ep smoke Oct 18–19 (gate: g_acc ≥ 0.95, key
precision/recall ≥ 0.9 on held-out prompts, l_diff ≤ 1.08× BPP@2ep); main v8.2 runs Oct 19–21 (Chain 10 h, Comb 5 h);
E3 on v8.2. **Do not stop E2 S8**: it is the first Chain check for the family and the "rule-compiled keys" row
(Tier-1 ablation) the paper needs anyway. If the smoke fails the gate, E3 runs on S8 and the paper states the rule
compiler honestly — poster-level, but true.

---

## M. v8.2 spec — one learned effect function (Fable, 2026-10-15; approved by the PI: no modularity, CVPR-strength)

Principle, repeated once: **a key is a change of the world that persists; progress is which persistent changes the
live scene shows.** Everything below is one function E (an *effect detector*) used three times: on the prompt's own
frames to decide which candidate changes are keys (compile), on the live scene to decide which keys hold (progress),
and as the memory the head reads (conditioning). Key ACTION chunks stay (PI/coordinator decision); tempo leak of the
chunk is measured in E3 and, if large, handled by arc-length resampling of the chunk only.

### M.1 Candidates and frame layout
* Candidates C = {grid b_i = 20 i, i = 1 … ⌊(T − 11)/20⌋} ∪ {gripper command crossings} (no thresholds on them).
  Each candidate b has pre = b − 10, post = b + 10 (clipped), so grid candidates share frames (pre_{i+1} = post_i).
* Frames encoded per prompt: grid frames {10 + 20 i} ∪ {c ∓ 10 for each crossing c} ∪ {T − 1 (final)}: ≈ 12–16 for
  natural demos, ≈ 25–30 at 0.5× tempo. Cap: MAX_CAND = 32 candidates (subsample the grid uniformly; never drop
  crossings or the final frame). Cost ≈ today's 2n prompt frames.
* Key record for a kept candidate: pre/post frames (both cameras), gripper state at post, EE pose at post (γ only),
  ordinal, action chunk = the 20 raw steps b − 10 … b + 9 (centred on the event, contains the close/open timing).

### M.2 The ego / robot-body confound — decision: (iv) learned footprint + (iii) world-state labels
The hand footprint softmax((1 − cos(pre, post))/0.1) is replaced by a **learned cell attention** inside E, and E is
supervised by **world-state labels** from an offline object-pose sidecar; arm/finger cells then receive "no change"
targets wherever only the robot moved and the attention learns to discount them. No ego-compensation module, no
agentview-only rule; the wrist branch has its own attention and the labels decide its weight.
E's trunk, per camera c ∈ {agentview, wrist}, per cell x (49 coarse cells; features unit-norm):
  dis_x = 1 − cos(pre_x, post_x); s^post_x = max_y cos(post_x, cur_y); s^pre_x = max_y cos(pre_x, cur_y);
  u_x = MLP_in([dis_x, s^post_x, s^pre_x, s^post_x − s^pre_x]) + pos_emb[x] + cam_emb[c]            (d_e = 64)
  a_x = softmax_x(w_aᵀ u_x)  (the learned footprint; logged for the figure);  v_c = Σ_x a_x u_x
  z = [v_av, v_wrist, conf_av, conf_wrist, gripper gap (masked p 0.3 in training)]
  two heads on z:  h_change = σ(MLP_c(z_without_s-terms))  "the world changed pre → post";
                   g = σ(MLP_g(z))  "the current scene shows post rather than pre".
  (h_change uses only [dis_x, pos, cam]; g uses everything.) No γ, no time, no absolute pose. ≈ 0.1 M params.
`conf` from `relational_maps` stays as today (it is already computed for the current frame).

### M.3 Labels (training only; test uses the prompt alone)
**Sidecar** (executor, offline, once; mujoco states already in the hdf5): per step, pose of every movable object,
articulation qpos (drawer joints, knob), EE position, gripper command. ε_pos = 1 cm, ε_rot = 10°, ε_joint = 5 % of
range; ε_f = 2 cm / 10° / 10 %. holding_o(t) = gripper closed ∧ ‖p_o(t) − p_EE(t)‖ ≤ 4 cm.
Per candidate b of a demo:
  change_b = ∃ o: d(o_pre, o_post) > ε  (or holding flips for some o);
  kind_b = GRASP if ∃ o: holding_o(post) ∧ ¬holding_o(pre); PLACE if change_b ∧ ¬GRASP (placements, drawer, knob,
           push); NONE otherwise. persist_b (PLACE only) = ∀ changed o: d(o_T, o_post) ≤ ε_f.
  partner(b) for GRASP = the first later candidate b′ where holding_o(b′ post) = 0 for that o (its release).
**Teacher keys** of a demo = {b : kind = GRASP ∧ partner(b) is a PLACE with persist} ∪ {b : PLACE ∧ persist} ∪ {FINAL}
(dedupe PLACE keys of the same object within 20 steps → earliest). This replaces every rule in `effects.py`;
gripper-rule keys remain only as the UMI fallback.
**Rows of L_g** — every row is (scene frame s, candidate κ_b, target):
  (a) query rows: s = query frame at t, κ = teacher key k of the PROMPT demo, aligned to the query demo's own teacher
      key of the same ordinal (sequence of kinds must match, else the row is masked); target y_k(t) = GRASP: holding
      the k-th grasped object at t; PLACE: d(o(t), o_post of the query's k-th placement) ≤ ε_f; FINAL: t ≥ T_q − 10.
      Revocable by definition (a dropped object → 0).
  (b) self rows: s = a prompt grid frame or the final frame, κ = any candidate of the same prompt (all ≤ 32 × ≈ 15
      pairs); target = same formulas evaluated in the prompt demo (final-frame rows are the persistence targets).
  (c) change rows: h_change(κ_b) vs change_b for every candidate.
Label progress for the training window: j* = Σ_k Π_{i≤k} ỹ_i with ỹ_GRASP = max(y_GRASP, y_partner PLACE).

### M.4 Training-time key set (teacher forcing → compiled)
p_teacher = 1.0 until 0.2T, linear to 0.5 at 0.5T, then 0.5. With p_teacher the prompt's memory = teacher keys; else =
E-compiled keys (M.5, no grad, E in eval mode for the compile). Compiled keys are aligned to teacher keys by (same
kind, |b − b*| ≤ 20 steps); matched keys take the teacher's query labels, unmatched compiled keys carry no L_g (they
stay in memory for L_diff); teacher keys missed by the compile simply have no row. So L_diff sees compiled keys half
of the time from 0.5T on (no train/test mismatch at the end); no gradient through the selection (discrete). The
window uses j* with p 0.5 (existing teacher window), else the detached prediction.

### M.5 Compile rule (test time and the compiled half of training), in order
1. Encode the prompt frames once; for every candidate b compute h_change(κ_b), and g(s, κ_b) for every encoded prompt
   frame s (grid + final): a (|C| × |frames|) table.
2. Changed = {b : h_change ≥ 0.5}.
3. PLACE-type keys = {b ∈ Changed, not a closing crossing : g(x_{T−1}, κ_b) ≥ 0.5}.
4. GRASP-type keys = {b ∈ Changed, b is a closing crossing : g(s, κ_b) ≥ 0.5 for all grid frames s ∈ (post_b, pre_r)
   where r = the next opening crossing after b, and r ∈ PLACE-type keys} (holding lasts until the release, and the
   release persists). partner(b) = r.
5. Merge: PLACE keys within 20 steps whose attention footprints overlap (Σ_x min(a_b,x, a_b′,x) ≥ 0.5 on agentview)
   → keep the earliest. Terminal grasp (holding at the final frame, no opening after it) → kept iff g(x_{T−1}, κ_b)
   ≥ 0.5; then FINAL is added.
6. FINAL at b = T − 11 (pre T − 21, post T − 1) unless the last kept PLACE key is within 40 steps of the end (then it
   is the goal). Order by b; MAX_KEYS = 8 (keep the 7 highest min(h_change, persistence) + FINAL).
No other constants. Thresholds are 0.5 on calibrated probabilities; 20 steps = one chunk; 40 steps = BPP's padding.

### M.6 Efficiency
One compile per prompt per step: ViT on ≈ 15–30 frames × 2 cameras (≈ today's 2n), E on ≤ 32 × ≈ 16 (self) + B × ≤ 8
(query) pairs — negligible. Run on all candidates every step; no sampling. Eval: compile once per prompt.

### M.7 Losses and schedule
L = L_diff + 0.5 · (L_query + L_self + L_change)/3 + 0.1 · L_eq. BCE everywhere; query rows weighted by validity.
Teacher-forcing ramp as M.4; window teacher p 0.5 unchanged; gripper-gap mask 0.3; L_eq on odd steps as now.

### M.8 Smoke gates (S82, Chain, 2 ep, ws6) and variants
* g_acc ≥ 0.95 (query rows), self_acc ≥ 0.95, change_acc ≥ 0.95 (balanced), j_mae ≤ 0.1.
* **Key precision / recall ≥ 0.9** of E-compiled keys vs teacher keys (same kind, |Δb| ≤ 20) on (i) the 5 val demos
  of 20 training tasks (sidecar exists) and (ii) the 10 held-out test tasks' prompt demos (sidecar replayed for them,
  eval-only use). Report per kind (GRASP / PLACE / FINAL) and per task; the non-gripper tasks must now have keys.
* **Invariance of the compile**: on pause_long / speed_0.5 / retry / mixed transforms of the same demos the compiled
  key set equals the clean one (event steps mapped through the transform; set Jaccard ≥ 0.95).
* l_diff ≤ 1.08 × BPP@2ep (same window), falling.
Variants: `S82` (main), `S82_rule` (= current S8: rule-compiled teacher keys, no E compile — the Tier-1 row),
`S82_nopersist` (compile by h_change only: keeps failed grasps / set-downs — the persistence ablation), `S2_nc`
(all chunks). `S82_arc` only if the E3 tempo drop of the chunk is > 5 pt.

### M.9 Insight check
Every piece traces to the principle: candidates = where a change could be; h_change = did the world change; g = does a
scene show the changed state; persistence = does the end of the demo (or the hold until release) show it; progress =
which changed states the live scene shows; act toward the first missing one. Deleted for the no-modularity
requirement: the hand footprint softmax (now attention inside E), every `effects.py` rule at test time, γ inside E,
prior/posterior/filter/gates (already gone). Not learned and deliberately so: the 1 Hz candidate grid, 0.5 on
probabilities, one-chunk/one-padding distances. Claim and figure: §L.2(e).

### M.10 Three-day order
Day 1: sidecar replay + label code (change / kind / persist / holding / partner / teacher keys / query & self & change
rows) + tests on 3 tasks incl. stove, push-plate, drawer. Day 2: E (cell attention, two heads) replacing
`_effect_logits`; self/change rows in `policy`; compile function + alignment + teacher/compiled mixing; CPU tests
(compile invariance under transforms, failed-grasp / set-down rejection on synthetic sidecars). Day 3: eval path
(compile at eval, traces, key P/R tool against sidecars of test prompts), smoke launch. E2 S8 continues as `S82_rule`.

### M.11 Path-length chunk window (decision, 2026-10-15)
E1 leak: pause_long −3.2, speed_0.5 −14.8 (S8, 2 ep) — the step-timed action chunk, as diagnosed. Decisions:
1. **L = a frozen, data-derived constant per suite**, not 3 cm by guess: L = median over all gripper crossings of the
   training demos of the path length s(b + 9) − s(b − 10) (same s as below, incl. the gripper term), computed once
   and stored in the plan config; clamp to [2, 6] cm; expect 2–4 cm. The native chunk content is thereby preserved
   on clean prompts and the constant is tempo-invariant at test. Same L for grid and crossing candidates.
   Rotation weight 0.05 m/rad (30° ≈ 2.6 cm) is fine.
2. **Gripper pseudo-path: yes** — s also accumulates |Δ gripper command| × 0.01 m on the debounced sign (full close
   = 2 units = 2 cm), so a close/open occupies ≈ 2 cm / 2L × 20 ≈ 5–7 samples of the chunk and its timing is
   represented; a pause adds nothing (Δgrip = 0), tempo re-times it. Include the term in the derivation of L.
3. **Symmetric ±L.** The event sits at the chunk centre; the old b − 10 … b + 9 asymmetry was one step and meaningless.
4. **Correction to the implementation (must change):** "nearest earlier step per sample" leaks tempo through the
   MAGNITUDE of each delta action (at 0.5× every step's delta is half). Each of the 20 samples must be the
   **aggregate over its path interval** [s_i, s_{i+1}): translation = sum of the per-step position deltas of the steps
   in the interval, rotation = composition of their rot6d deltas, gripper = last command — exactly what
   `ksp.data.timewarp` does for speed warps. Then the chunk is invariant in content AND magnitude. Add a test:
   Σ|Δpos| and the composed rotation of the chunk equal (± 1e-3) between the 1× and 0.5× versions of the same demo,
   and the gripper flip lands on the same sample index.
5. Gates added to the S82 smoke: speed_0.5 drop ≤ 5 pt and pause_long ≤ 3 pt (S8: −14.8 / −3.2) on the 2-ep
   checkpoint; compile Jaccard ≥ 0.95 unchanged. Frames stay step-timed (b ∓ 10): their leak is the −3.2 and is
   measured again in E3.

---

## N. E2 Chain diagnosis plan (S8 15.4 % vs BPP 81.4 %; worse with training) — Fable, 2026-10-15
Reading of the taxonomy: 7 ep places sub-goal 1 more precisely, then stalls (stall 7 → 55, step_transition 227 →
284). A stall right after an achieved effect is what a LAGGING j produces: the window stays on an achieved key, the
policy is "at the key" and outputs ≈ 0. Getting worse with training is the signature of a shortcut that fits the
training tasks and not their held-out compositions — the first suspect is γ inside g (S8 was built before the
review fix); check the flag on the S8 checkpoint before anything else.
**Add to D1–D3:** D5 oracle-progress eval (j from the simulator's achieved stages at every step) — the single most
discriminating test: success recovers → g is the problem, head is fine; no recovery → read/head. D6 window-shift eval
(force j + 1 and j − 1): identical success → the head ignores the window (then key-token content is the issue, not
gating). D7 g with γ zeroed vs intact on training rows (shortcut test) and per-key g traces vs sidecar truth on the
test tasks (which key fails: place-1 or grasp-2). D8 j_mae on VAL demos of training tasks (cheap generalisation
check inside the training distribution).
**Pre-thought fixes (minimal, within "effects, not time; one effect function"):**
(i) j lags on test only → g generalisation: v8.2 as specified already removes the causes (no γ in E, world-state
labels, learned footprint instead of arm-dominated hand footprint); add held-out VAL-scene validation of g to the
smoke gates and a softer progress (τ 1.0) so a 0.6 on one key does not freeze the window. No new module.
(ii) j fine, no transition → the head does not act on the pending key: condition the head DIRECTLY on the pending
key's γ and residual tokens as query tokens (argmax j at eval, teacher at train) instead of only a bias on the memory;
this is §C.4 as written and is one wiring change in the composer. Same for v8.2.
(iii) uniform window recovers → gating is the bottleneck: replace the hand window by progress-as-a-feature — each
key token receives its own (detached) g_k and ordinal, every key stays visible, and attention learns what to read;
removes the window module (less modularity, same principle). Keep a mild bias (τ 2) only if (iii) alone regresses.
**S82 smoke:** keep running unchanged; add to its queue the 2-ep Chain test eval with traces + D1 + D5 and a τ ∈
{0.5, 2, 1e6} sweep (eval flags only), compared with S8 2 ep. Decide (i)/(ii)/(iii) from the numbers.

### N.1 v8.2 step-2 fixes confirmed (2026-10-15)
Fix 1 (units): path length in COMMANDED set-point metres (0.05·|dpos| + 0.05·0.5·angle + 0.01·|Δsign|), W = plain
median (≈ 0.16 m), clamp removed — correct; warps preserve commanded sums, achieved EE path is undefined under
frame-repeating warps. Fix 2 (holding |= carried: offset to EE within 2 cm from c + 10, carried ≥ 2 cm, until drift,
inside a closed span) — correct for rim grasps; side effect: a closed-gripper push becomes a GRASP–PLACE pair (holding =
"in contact and moving it"), acceptable and consistent. Log drift-ended holds; if many end mid-transport, widen to 3 cm.
