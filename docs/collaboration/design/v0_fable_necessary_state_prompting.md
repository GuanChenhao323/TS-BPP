# Design v0 (Fable, 2026-10-11): Necessary-State Prompting — DRAFT, under discussion

Status: proposal from the method lead (Fable). Not approved by the user. Engineering review notes from Opus are at the end.

## Thesis
A demonstration = task specification + one demonstrator's path. In-context policies should be prompted by the
specification, not the trajectory. Necessary states = states every successful demonstration passes through
(intersection across demos); everything else is the executor's own path. Consequences:
- human-infeasible UMI paths stop mattering (the robot takes its own path);
- prompt ambiguity (what to imitate vs ignore) is answered explicitly;
- progress = set of necessary states already achieved, independent of the path on which failure occurred.
Embodiment gap and failure recovery become the same problem: execution deviates from the demo path, and the
only valid shared reference is the set of necessary states.

One-line claim: *Behavior prompts should carry the states every successful demonstration must pass through, not
one demonstrator's path; prompting and indexing on these necessary states makes in-context policies invariant to
how the demonstrator moved — so human-infeasible UMI data becomes usable and failure recovery becomes re-indexing.*

Title candidates: "What Must Happen, Not How: Necessary-State Prompting for In-Context Manipulation";
"Specification, Not Trajectory: Path-Invariant Behavior Prompts from Human Demonstrations".

## Definition of "key" (necessary state)
Cross-demo consensus on frozen features: f_t = [DINOv2(wrist), DINOv2(agentview), gripper width, normalized speed].
keyness kappa_A(t) = mean over B != A of max_s sim(f_A(t), f_B(s)) with a monotone alignment constraint.
Local peaks + NMS, anchored/validated against gripper events (report agreement rate). Typically 3–8 keys per demo.
Graceful degeneration: when all demos share the whole path (e.g. drawing), keyness is high everywhere -> BPP.
Key-to-key relative SE(3) deltas are embodiment-invariant and may be added as features.

## Component A — Necessary-State Prompting (NSP)
- Prompt chunks centered at key times t_k instead of a uniform 1 Hz grid; keep ±0.5 s of 20 Hz actions per key chunk.
- BPP attention pooling, prompt encoder and FiLM diffusion decoder unchanged.
- Test time has one demo: either a small keyness scorer (frozen features -> kappa, trained on consensus targets,
  outside the actor loss) or training-free event/dwell extraction; report both.

## Component B — Achieved-set re-indexing (recovery)
- Non-parametric tracker: visited_k from similarity of current features to key k over history, monotone
  (achieved_k implies achieved_{k-1}); undo the last grasp key if the gripper opens unexpectedly.
- Actor gets a learned achieved / not / unknown embedding per key token; training labels come from the query
  demo's offline key times (not model predictions), with 30% flag dropout and delay/flip noise.
- No commit / block / stop decisions.

## Component C — feasibility-aware training on UMI
Per-frame IK / joint-limit / speed / collision labels on UMI data; infeasible frames masked out of the action
loss (or used only at high diffusion noise levels, X-Diffusion style); their key states remain usable as prompts.

## Experiment priority
- E0 (2–3 days, no retraining, existing checkpoint): key extraction stats; prompts Full / Uniform-n / Random-n /
  AWE-n / Keys-n; path-perturbed Full prompt (time-warped transit, scripted detours). Pass: Keys-n >= Uniform-n + 5 pt
  AND Full degrades under path perturbation. Kill: Keys-n ~ Uniform-n AND BPP insensitive to prompt path -> fall back to C.
- E1: retrain Full / Uniform-n / AWE-n / Keys-n / Keys-n+flags on Chain and Combination.
- E2: sim recovery with perturbation levels L1–L4; baselines BPP, HOST-like continuous re-centering, Keys without flags.
- E3: real UMI: per-frame feasibility histogram split by key vs transit (Fig. 1); BPP(feasible only) vs
  BPP(all) vs NSP(all + mask); feasible vs infeasible human prompts; human-disturbance recovery.
- E4: analysis (attention/attribution vs consensus keys).

## Open questions for the user
Robot model and control interface; how the ~30% infeasibility was measured (per demo or per frame; IK, speed or
collision; transit or key); UMI dataset size, tasks, cameras; whether BPP already runs on the real robot and its
latency; real-robot trial budget; LIBERO mid-episode state perturbation tooling; cause of the 76.0% vs 86.8% gap.

## Opus engineering review (2026-10-11)
See the discussion in the session; summary of concerns to resolve before approval:
1. LIBERO-Gen demos are scripted, so path redundancy across demos may be small; sim evidence for path invariance
   must come from constructed path perturbations, not natural variation.
2. A sparse prompt fed to a checkpoint trained on dense 1 Hz prompts is a large distribution shift; E0's
   sparse-prompt comparison may be uninformative. The path-perturbed Full-prompt test and a baseline recovery
   measurement are the more reliable cheap signals.
3. For UMI, infeasibility mainly hurts as *training action targets*; component C is likely the core of the real-robot
   story, not an add-on.
4. Achieved flags learned only from normal demos never see "flag says not achieved while scene is past it";
   recovery behaviour may still need perturbation/recovery data. Measure BPP's baseline recovery first.
5. Critical path is the real-robot pipeline (BPP running on the user's arm with UMI data); start in week 1.
