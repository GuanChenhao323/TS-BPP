# Design v1 (Fable, 2026-10-11, effort xhigh): Key-State Bottleneck + Counterfactual Prompt Augmentation

Status: proposal from the method lead. Superseded parts are tracked in CORE.md; Opus review is in the worklog.
Verbatim record of the Fable hand-back (Chinese), lightly formatted.

Uncertainty declared by Fable: revised BPP title ("What Enables In-Context Behavior Prompting...") not verified (only v1 2606.30457v1 read). Classical works marked [memory] were not re-read: de Haan 2019, Wen 2020/2021, Louizos 2018, Min 2022, Calinon TP-GMM, DART, Instant Policy.

## 0. Conclusion
Replace v0's offline-consensus key extraction with a **query-independent sparse gate before BPP's prompt cross-attention (Key-State Bottleneck)**, trained only by the action loss + L0 penalty. The non-self-referential signal that "transit is redundant" comes from **simulator-generated counterfactual prompts** (same keys, different path/speed/executability) and per-frame feasibility masks — not from any auxiliary loss. One new module; exactly BPP at lambda=0.

## 1. Diagnosis of BPP
1. BPP Appendix A (laundry): BPP 76/100/60 vs Language 96/100/100; authors: prompt spatial/temporal variation "might make BPP sensitive to overfitting to spurious task cues". => prompt redundancy -> spurious cues.
2. Attention is milestone-like in LIBERO-Gen ("in a more discrete fashion to identify the next key event"). Transit chunks are rarely used but remain in memory: mismatch candidates after deviation, shortcut source in training.
3. Demos are scripted (Appendix E.2, generate_demonstrations.py): P-controller max_pos_speed=0.5 m/s, intermediate pose variation 0.05 m / ±10°, target variation 0.03 m. Segment durations nearly constant => possible **positional shortcut** via learned absolute prompt_pos_emb (index-based rather than content-based milestone lookup). Human UMI prompts have different timing. Testable in 2 days (E0.2 time-warp).
4. LIBERO-Gen demos have small natural path variation, all robot-feasible by construction; path-invariance evidence must come from constructed perturbations.
5. HOST ablation (real robot, 50 new tasks): full video 0.21 -> timestamp window 0.29 -> progress window 0.45 -> progress-coupled targets 0.62. Irrelevant prompt states lower success; localization/selection roughly doubles it. BPP localizes implicitly but does not filter.
6. BPP limitations: no new primitives; weak task conditioning with low task diversity; task diversity is the main driver -> mechanisms that turn more demos/tasks into usable training data act on BPP's bottleneck.

Failure hypotheses: H1 temporal/positional shortcut; H2 compositional readout entangled by dense context (Combination: pick from early chunk + place from late chunk); H3 mis-localization after deviation (current obs resembles a transit chunk); H0 low-level control errors dominate (then prompt-side changes give little clean gain) — must be measured in week 1.

Expected clean gain: +3–8 pt (could be 0 if H0 dominates). Large gains expected on three stress axes: perturbed prompts (time-warp/detour/human rhythm), 30% infeasible demos, mid-episode failure recovery.

## 2. Candidates
### C1 (recommended): Key-State Bottleneck + Counterfactual Prompt Augmentation
Gap vs: BPP (uniform dense); HOST (2607.20033: localization not selection, 8B embedder, 190k trajectories); SimpleICL (2609.38173: ambiguity via data protocol + 128 fixed Perceiver queries, no per-chunk keyness, no counterfactual path augmentation, no recovery/feasibility); StellaVLA (VLM-structured); Big Picture Policies (2602.15010: VLM keyframes on history); Instant-Fold, KEMO (2606.23589), Keypose Exploration: rule/VLM keyframes; ATK (2506.13867): Gumbel mask + L1 over spatial keypoints trained via policy loss — closest mechanism precedent but spatial, no counterfactual signal; Keyframe-focused IL (Wen 2021) different concept.

Insight: *a prompt chunk is key iff the prompt cannot vary there without changing the required action; simulation can generate same-task prompts that differ everywhere except at keys, so keyness needs no labels — it is the optimum of the action loss under L0 pressure.* Formally, under the counterfactual prompt distribution I(a_t; transit | keys, o_t) = 0.

Module A — Key-State Gate (<=2M params): input BPP chunk embeddings P=[p_1..p_n] (768-d attention-pooled); scorer = 2-layer narrow (256) self-attention or 1D conv (k=5) + MLP -> logit s_i; hard-concrete gate (train stochastic, test deterministic); applied after prepare_prompt_tokens and before prompt_with_obs_decoder: z_i=0 chunks join memory_key_padding_mask (hard) or log z_i added to attention logits (soft); attention sinks not gated; original position indices kept (rank re-indexing as ablation); gate computed once per prompt and cached.
Loss: L = L_diffusion + lambda * E||z||_0; lambda warm-up over first 20% of steps; gates initialized open (s_i=+3) => step 0 == BPP. Sweep lambda in {1e-3, 3e-3, 1e-2}; report retention vs success.
Module B — counterfactual augmentation (data only): B1 online monotone time-warp of prompts (0.5x–2.5x segments, pauses, jitter); B2 re-simulated detour demos via generate_demonstrations.py (intermediate_pose_overrides, larger variation 0.15–0.30 m, segment speeds 0.2–1.2 m/s), success-checked by BDDL predicates, ~10/task, flagged is_prompt_only; B3 50% of batches use augmented prompts, no detours on the query side; B4 optional recovery data by mid-demo perturbation + scripted continuation, query-only, given to BPP controls too.
Module C — feasibility-masked imitation: per-frame f_t; diffusion loss zeroed on infeasible target frames (X-Diffusion high-noise variant as ablation). Keys learned from all demos; transit only from feasible frames.
Inference/recovery: no FSM; re-localization = cross-attention over kept keys; optional inference-only soft temporal prior (off by default).
Why not TS-BPP again: only action-loss supervision; one scalar penalty; gate open init + warm start; tasks require the prompt so ignoring it raises loss; no verifier/threshold/stop; lambda=0 == BPP.
Predictions: clean +3–8; perturbed prompts BPP -10..-30 vs ours <=5; constrained executor with 30% infeasible demos: BPP(all) -10..-20, BPP(filtered) -5..-10, ours ~clean; recovery RSR +10–20; retention ~25–40%; event recall >=80% including push plate / turn on stove (no gripper event).
Kill signal: after first M3 fine-tune (~3 h), retention still >60% when success starts dropping, or event recall <60% with retention decisions explained by chunk index rather than content. Fallback: M1 story + initialize gate from gripper-event / offline consensus (external signal).

### C2: Progress-Coordinate Prompting (HOST-like progress coordinates via Smooth-DTW+TCC in BPP) — ranked 2nd: same class of self-supervised alignment that failed in TS-BPP; localization not selection; overlaps HOST.
### C3: data-centric only (counterfactual augmentation + feasibility mask on dense BPP) = M1 ablation / fallback paper.
v0 achieved-set flags withdrawn (become an analysis metric).

## 3. Recommendation: C1
Claim: *A behavior prompt mixes what must happen with how one demonstrator made it happen; a sparse, learned key-state bottleneck trained only through the action loss on counterfactual prompts makes in-context policies read the former and ignore the latter — so human demonstrations the robot cannot execute still teach it, and recovery becomes a lookup over a few key states.*
Titles: "Prompt the What, Not the How: Learning Key States in Behavior Prompts"; "Key-State Prompting: Learning What a Demonstration Specifies"; "Less Is Key: Sparse Behavior Prompts for Path-Invariant In-Context Manipulation".

## 4. Experiments
E0 (2–3 days, author checkpoints, no training): E0.1 failure taxonomy on held-out tasks; E0.2 prompt perturbation sensitivity (global/segment speed change, pauses, delete transit vs delete event chunks, detours, another natural demo) — >10 pt drop confirms H1; E0.3 baseline recovery (teleport object back, push drawer closed, displace target) with RSR and re-localization accuracy; E0.4 attention statistics on transit chunks in success vs failure rollouts. Continue C1 if E0.2 drop >=10 pt or E0.3 RSR <=60% or E0.4 shows more transit attention in failures.
E1 training (fine-tune from author checkpoint): M0 BPP continued; M1 +augmentation dense; M2 +gate no aug; M3 full; M4 uniform/random subsample token-matched (critical control); M5 gripper-event heuristic keys; M6 2 Hz chunks + gate token-matched. 3 seeds for M0/M3. ~85 wall-hours total.
Constrained-executor proxy: unconstrained scripted demonstrator with wide detours and speeds up to 1.2 m/s; executor envelope (speed cap ~0.3 m/s, workspace box); per-frame labels; infeasibility correlated with far pick/place locations (~30% overall); BPP(all) / BPP(feasible only) / Ours(all + mask + gate).
Recovery protocol L1–L3 (forced gripper open; target displacement; teleport object back / push drawer closed), RSR, recovery time, re-localization accuracy.
Keyness metrics: retention; event recall; positional dependence (MI with index vs content); cross-demo consistency; linear probes.

## 5. Risks / needs
Clean gains may be small; B2 regeneration cost unknown; gate may learn positional pattern; real UMI is the critical path; 76.0 vs 86.8 gap unexplained. Needs from user: approve C1; approve fine-tune-from-author-checkpoint protocol; RML63 workspace/joint speed limits; author demo counts per task; generator runtime on server; BPP v2 PDF if available.
