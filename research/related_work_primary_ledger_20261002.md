# Primary-source ledger: behavior prompting, requirements, and recovery

Checked on 2026-10-02. Scope: a LIBERO-only scientific proposal for requirement/path separation and effect-driven localization and recovery. This is a bounded evidence review, not an exhaustive systematic review, a reproduction, or a claim of state-of-the-art performance.

Design context: [method document](../docs/references/TS_BPP_Method_Theory_Implementation.md), especially M0-M3, M13, and M17; [experiment playbook](../docs/references/TS_BPP_Experiment_Execution_Playbook.md), especially the supervision and evaluation separation in E5. Those documents define the proposal; the sources below establish what prior work actually supports. Nothing here certifies the current TS-BPP implementation or any controller outcome.

Each entry separates source facts from our assessment. "Unverified" means unsupported by the inspected evidence or not tested here. Papers and official author repositories are the only external sources used. Preprints remain preprints unless a proceedings source establishes publication.

## 1. BPP: the direct architectural and evaluation baseline

Version: arXiv:2606.30457v1, 2026-06-29. Read: Sections 3.1-3.3, 4, 5, and relevant appendix setup passages.

- **Training supervision:** Action imitation through diffusion. A prompt demonstration and query demonstrations are sampled from the same task; explicit frame correspondences or physical-effect labels are not required.
- **Inference and adaptation:** Prompt RGB, proprioception, and actions condition current observations through prompt encoding and lookup. A demonstration specifies a task without test-time parameter updates; cached prompt features support repeated inference.
- **Protocol and evidence:** LIBERO-Gen tests held-out object/target combinations and compositions within the benchmark environment. Figure 5 shows implicit milestone lookup and tracking under perturbation. These results establish more than framewise trajectory copying, but do not establish explicit grasp-state verification or generalization to arbitrary unseen primitives.
- **Overlap and boundary:** Prompt lookup and adapting execution to the current scene already belong to BPP. Its discussion also allows fine-grained task groupings that preserve grasp strategy. Declaring every trajectory detail redundant would misrepresent the baseline.
- **Unverified:** The paper does not establish our proposed requirement representation, its identifiability, or gains under a matched failure-recovery protocol. [BPP paper](https://arxiv.org/html/2606.30457v1)

Release reference: the inspected official README exposes code, data, and checkpoints. The pinned documentation snapshot is commit `ec29e62dde999ac3423df7d99a773c1dd28b480e`; this ledger does not audit its implementation or reproduce it. [Official BPP README](https://github.com/real-stanford/behavior_prompting/blob/ec29e62dde999ac3423df7d99a773c1dd28b480e/README.md)

## 2. ICRT: sensorimotor prompting without test-time training

Version: arXiv:2408.15980v2, 2024-09-27. Read: model/training sections, experiment prompt protocol, ablations, and limitations.

- **Training supervision:** Causal next-action prediction on concatenated demonstrations. Prompt losses are masked; query actions supervise training. No language or reward function is needed.
- **Inference and adaptation:** Context comprises image, robot-state, and action tuples from demonstrations plus online sensorimotor history. Policy parameters remain fixed.
- **Protocol and evidence:** The main Franka experiment tests 12 new pick-and-place/poking tasks, with three prompts per task and scene configurations differing from the prompts. This supports prompt-based disambiguation and scene adaptation, rather than an explicit LIBERO recovery claim.
- **Overlap and boundary:** Extracting task information from sensorimotor demonstrations is established prior work. More informative prompt tokens alone are an architectural extension, not evidence of learning necessary requirements.
- **Unverified:** Transfer to genuinely new manipulation primitives, other morphologies, and our one-prompt failure protocol is not demonstrated by this experiment. [ICRT paper](https://arxiv.org/html/2408.15980v2)

## 3. RoboRecover: recovery is a distinct evaluation distribution

Version: arXiv:2609.28952v1, 2026-09-24. Read: scenario construction, evaluation protocol, benchmark composition, intervention studies, and monitor appendix passages.

- **Training supervision:** The benchmark supplies failure scenarios and starting states; these are not automatically full corrective-action demonstrations. Proposed correction interventions train a separate corrective policy using successful recovery trajectories.
- **Inference and adaptation:** Candidate policies begin at a reconstructed failure state with fresh policy history, visual/proprioceptive observations, and the original language goal. The replayed prefix is outside the recovery action budget.
- **Protocol and evidence:** Natural, action-perturbed, and human-constructed failures span LIBERO and RoboTwin. The benchmark contains 2,000 scenarios, with 800 training and 200 testing scenarios per domain. Task identities overlap across splits, so this is not automatically held-out task generalization. Clean-start rankings and recovery rankings differ.
- **Overlap and boundary:** Evaluating recovery after actual execution deviations is established. A history-dependent TS-BPP experiment cannot be described as the identical official protocol without documenting its changed contract.
- **Unverified:** Results do not establish performance for BPP with a sensorimotor prompt, or for our proposed monitor. [RoboRecover paper](https://arxiv.org/html/2609.28952v1)

Release evidence: the inspected README at commit `089b9420e8b7c303e2338a8212a8b6c27c26a79b` states that full scenario archives are pending, while lightweight examples are available. Starting-point data should not be called a complete corrective training corpus. No archive, checkpoint, or model was downloaded or run for this ledger. [Official RoboRecover README](https://github.com/RUCKBReasoning/RoboRecover/blob/089b9420e8b7c303e2338a8212a8b6c27c26a79b/README.md)

## 4. ProcVLM: procedure-grounded progress and remaining-action reasoning

Version: arXiv:2605.08774v2, 2026-09-26. Read: supervision construction, model objective, reward benchmarks, one-shot adaptation, RL experiments, and relevant appendices.

- **Training supervision:** Synthesized frame-level subtask annotations assign procedural progress budgets, distributed using within-subtask visual change. Qwen3-VL-2B is trained with language objectives and scalar progress regression, including segmentation and future planning tasks. This supervision is not direct physical-effect ground truth.
- **Inference and adaptation:** Ordered images and a task instruction support remaining-action reasoning and progress prediction. The one-shot experiments use LoRA tuning on a successful demonstration; some settings add failure examples. One-shot tuning differs from frozen demonstration prompting.
- **Protocol and evidence:** Reward-model evaluations include success detection, fault localization, and progress ordering. Downstream reward-guided RL is demonstrated on selected RoboTwin tasks; it does not establish unseen LIBERO-Gen recovery with one frozen sensorimotor prompt.
- **Overlap and boundary:** Procedure-conditioned progress and reasoning about unfinished actions are already explicit contributions. A new progress head or remaining-stage label is insufficient novelty by itself.
- **Unverified:** Contact-state correctness, held-out requirement/path interventions, and the advantage of joint action conditioning in our setting remain open. [ProcVLM v2 paper](https://arxiv.org/html/2605.08774v2)

## 5. UVD: visual subgoals and heuristic transition selection

Version inspected: arXiv:2310.08581 PDF; initial submission 2023-10-12, author project identifies ICRA 2024. Read: decomposition, deployment transitions, experiment settings, and appendix thresholds.

- **Training supervision:** Frozen pretrained visual embeddings support unsupervised backward decomposition of demonstration videos into subgoals. Downstream goal-conditioned behavior cloning still uses demonstrated actions.
- **Inference and adaptation:** A policy uses visual observations and proprioception, pursuing ordered visual subgoals. Visual embedding distances and thresholds determine transitions; decomposition does not require a newly trained segmentation network.
- **Protocol and evidence:** Simulation and real-world experiments cover long-horizon execution and recomposed subgoal sequences, alongside reward construction for RL.
- **Overlap and boundary:** Compressing a demonstration into milestones and selecting the current milestone are established. The open scientific issue is whether selection follows task requirements and actual effects when appearances or valid routes change.
- **Unverified:** A distance threshold does not, by itself, prove current grasp validity, hidden contact, or necessity of a historical action. [UVD paper](https://arxiv.org/pdf/2310.08581), [author project](https://zcczhang.github.io/UVD/)

## 6. SGPT: learned subgoal transitions are prior work

Publication: CoRL 2025, PMLR 305:2219-2238. Read: official proceedings abstract, author project, and repository README. Full PDF retrieval failed in this review; exact training loss and all input channels remain unverified.

- **Training supervision:** The work uses imitation and subgoals; the official README identifies VIP visual embeddings and UVD decomposition. The complete loss contract was not independently established here.
- **Inference and adaptation:** The proceedings describe autoregressive next-subgoal transition prediction and a transformer with cross-attention that models smooth implicit transitions. Whether every deployment setting updates parameters or uses the same prompt contract requires the full paper.
- **Protocol and evidence:** Evaluation covers 25 Franka Kitchen tasks, six real tabletop tasks, and 18 Franka-LHT tasks, reporting improved long-horizon and distribution-shift performance.
- **Overlap and boundary:** Learning when to transition and using attention over subgoals cannot be claimed as new in isolation.
- **Unverified:** Exact transition labels, loss, inference modalities, and a matched LIBERO failure comparison. [Proceedings](https://proceedings.mlr.press/v305/jain25b.html), [author project](https://shivam89jain.github.io/lhi/), [official repository](https://github.com/shivam89jain/SGPT-long-horizon-imitation)

## 7. RARM: one reference, confidence gating, and accumulated progress

Version: arXiv:2606.22027v4, 2026-08-25. Read: Sections 3-4, Equation 3, limitations, and relevant appendices. Earlier v2 findings were refreshed against v4.

- **Training supervision:** A contrastive temporal objective uses unlabeled videos, with same-region positives and temporally disjoint, reversed, or cross-video negatives. The comparator requires no task-specific progress or failure labels.
- **Inference and adaptation:** RGB clips match one successful reference. Reward-model parameters stay fixed, but the actor is trained through task-specific RL. Equation 3 retains maximum attained progress: uncertain or lower-progress matches keep the previous estimate.
- **Protocol and evidence:** Nine LIBERO/MetaWorld tasks use DrQ-v2; four real tasks use DSRL. Simulation uses five seeds; real checkpoints are evaluated over 30 rollouts. These are reward-guided policy-learning results, not frozen BPP prompting results.
- **Overlap and boundary:** Reference localization with confidence gating is a close overlap. Monotone accumulated progress is not a revocable current-state condition such as "still holding the object."
- **Unverified:** The authors identify RGB contact/grasp ambiguity, repeated stages, and viewpoint/embodiment shifts as limitations. Our proposed state/effect distinction requires direct evidence beyond this overlap. [RARM v4 paper](https://arxiv.org/html/2606.22027v4)

## 8. SARM: explicit stage-conditioned progress and policy-data weighting

Version: arXiv:2509.25358v4, 2026-04-27. Read: annotation protocol, architecture, RA-BC equations, evaluation protocol, and policy results.

- **Training supervision:** Annotators segment prescribed subtasks. Dataset-level subtask time proportions define progress budgets; within-subtask labels interpolate frame indices. Incomplete or seriously mistaken annotation trajectories are excluded from reward-model training.
- **Inference and adaptation:** A temporal model consumes images and joint states. A stage estimator conditions a within-stage progress estimator; task-specific stage structure is supervised rather than inferred solely from an unseen demonstration.
- **Protocol and evidence:** Reward models are tested on T-shirt folding and dish unloading. Reward-Aligned Behavior Cloning filters/reweights action imitation using predicted progress changes; real folding policy results support that data-quality intervention.
- **Overlap and boundary:** Explicit stage prediction, stage-conditioned continuous progress, and improved action learning from progress estimates are prior contributions. Our claim must concern prompt-local requirements and recovery, beyond adding these heads.
- **Unverified:** The paper does not demonstrate the proposed unseen LIBERO one-prompt contract. Segment interpolation is not independent truth for a lost physical prerequisite. [SARM v4 paper](https://arxiv.org/html/2509.25358v4)

## 9. RaC: recovery gains can come from data composition alone

Version: arXiv:2509.07953v1, 2025-09-09. Read: intervention rules, policy objective, task protocols, and comparative studies.

- **Training supervision:** After imitation pretraining, human interventions return the robot to a familiar state and then correct the current subtask. Episodes terminate after intervention. Training retains a conditional flow-matching imitation objective.
- **Inference and adaptation:** The actor observes three RGB views and robot state; learned retry behavior executes autonomously. The method requires additional intervention collection and training rather than a single new-task prompt.
- **Protocol and evidence:** Three real bimanual tasks and a simulated assembly task compare structured recovery/correction data with full demonstrations and HG-DAgger-style collection. Results support data composition as a source of robustness and efficiency.
- **Overlap and boundary:** Retry learning from corrections is established without an explicit requirement encoder. A TS-BPP improvement using extra corrective data must give BPP the same data before attributing gains to the new mechanism.
- **Unverified:** The reported domains do not establish LIBERO prompt generalization or whether our verifier adds value after controlling data and execution budgets. [RaC paper](https://arxiv.org/html/2509.07953v1)

## 10. RACER: rich feedback for failure recovery uses a different input contract

Version inspected: arXiv:2409.14674v1, 2024-09-23. Read: data generation, language annotations, supervisor/actor inputs, and evaluation protocols.

- **Training supervision:** Perturbed RLBench demonstrations generate recovery data. GPT-4-turbo annotations use task descriptions, ground-truth object locations, failure types, and heuristic state-change descriptions. The supervisor and actor train on rich instructions.
- **Inference and adaptation:** A VLM sees front RGB, the task goal, previous instruction, and robot-state changes; it generates the next instruction. The actor uses multi-view RGB-D, proprioception, and goal/instruction text. This is extra online supervision relative to BPP's prompt contract.
- **Protocol and evidence:** Experiments include 18 RLBench tasks, changed goals, unseen tasks, and Panda sim-to-real adaptation. Human-assisted results are reported separately from autonomous results.
- **Overlap and boundary:** Failure explanation, expected outcomes, and corrective instructions already guide actions in prior work. A prompt-only method must distinguish its available inputs and inference cost.
- **Unverified:** No matched one-prompt LIBERO comparison or proof that the language instructions identify task necessity. [RACER paper](https://arxiv.org/html/2409.14674v1)

## 11. GIFT: intent-conditioned equivalence across changed objects

Version: arXiv:2603.22574v1, 2026-03-23. Title: Generalizing Intent for Flexible Test-time Rewards. Read: intent discovery, state alignment, and experiment/evaluation sections.

- **Training supervision:** Preferred and nonpreferred trajectories establish a learned reward. A language model uses those contrasts to infer intent.
- **Inference and adaptation:** Structured state descriptions support mapping unfamiliar objects/states to intent-equivalent familiar states. The reward is reused without retraining; this is not a raw sensorimotor prompt-only actor.
- **Protocol and evidence:** Simulation and real-robot studies evaluate reward generalization under changed objects/configurations. State alignment and preference consistency are central evidence; they should not be restated as BPP recovery success.
- **Overlap and boundary:** Relevance and equivalence depend on the intended requirement, rather than visual identity alone. Intent abstraction is established prior work, although its input and action-learning contract differ.
- **Unverified:** Whether a latent prompt representation can learn the proposed equivalence from success-only LIBERO demonstrations, or preserve required action order, is not established here. [GIFT paper](https://arxiv.org/html/2603.22574v1)

## 12. SGFD: invariance must preserve task-relevant changes

Publication: NeurIPS 2023. Read: problem formulation, saliency/feature decorrelation method, and DMControl/CausalWorld evaluations.

- **Training supervision:** Visual RL rewards train actor/critic models. Saliency guides feature decorrelation and sample weighting to reduce irrelevant visual dependence.
- **Inference and adaptation:** The policy consumes visual observations. The design distinguishes nuisance shifts from task-relevant dynamics changes to which behavior should adapt.
- **Protocol and evidence:** Visual and physical generalization studies in DMControl and CausalWorld support selective invariance; these are not demonstration-prompt or LIBERO failure benchmarks.
- **Overlap and boundary:** Being invariant to irrelevant variation while sensitive to relevant changes is already a general principle. A requirement/path contribution needs task-conditioned interventions and behavioral evidence, beyond a decorrelation penalty.
- **Unverified:** Feature saliency does not establish the necessity of a manipulation event, causal disentanglement, or recovery planning from our prompt data. [SGFD proceedings paper](https://proceedings.neurips.cc/paper_files/paper/2023/file/7bd4a7d0e6773072c2e3c77b11d93065-Paper-Conference.pdf)

## 13. FPL: some path properties are requirements rather than nuisances

Version: arXiv:2606.32027v1, 2026-06-30. Title: Freeform Preference Learning for Robotic Manipulation. Read: reward and policy objectives, conditioning, and experiment sections.

- **Training supervision:** Humans define natural-language preference axes and pairwise trajectory preferences. A language-conditioned reward model learns preference scores; an imitation policy learns demonstrated actions conditioned on axes and trajectory score vectors.
- **Inference and adaptation:** An observation-conditioned actor receives task language, preference axes, and target scores. Raising selected target scores steers desired behavior; the reward model is not queried by the actor on each control step.
- **Protocol and evidence:** Four real and two simulated tasks evaluate preference learning and behavior steering, with comparisons against binary/sparse feedback. This is not a task-local failure verifier driven by one demonstration.
- **Overlap and boundary:** Style, safety, and execution preferences can be explicit requirements. Path variation is redundant only relative to the actual task contract, not universally.
- **Unverified:** No direct evidence for the proposed LIBERO requirement encoder, recovery monitor, or causal separation. [FPL paper](https://arxiv.org/html/2606.32027v1)

## Research assessment and falsifiable claim boundary

The following is our assessment of the design documents, not a result reported by any paper.

A plausible contribution is a learned, prompt-conditioned distinction between required effects and replaceable ways of obtaining them, used to determine the next valid action after deviation. Its scientific content must be behavioral. A token split, a stage head, an attention visualization, or lower supervised loss is not enough.

One fixed example clarifies the proposed distinction. Suppose the demonstrated task places the designated object into a drawer and closes it. A different approach direction may remain valid. Substituting the object or closing the drawer before completing the required placement may invalidate the requirement. If the object was grasped earlier but has since fallen, the historical event and the current physical prerequisite disagree. A useful model must preserve the first kind of permissible variation, respond to the second kind of requirement change, and recognize the third kind of failed condition. Whether these are observable in the available RGB/proprioceptive history must be established per case.

The smallest convincing evidence package would test four linked hypotheses:

1. **Requirement preservation:** With the same query state and task, exchange prompts that differ only in independently verified valid paths. Measure resulting task behavior and required-effect predictions, not latent cosine similarity alone.
2. **Requirement sensitivity:** Change the required object, target, or genuinely prescribed order while controlling nuisance variation. The model should change the relevant decisions. Equivalence classes must be specified before inspecting test outcomes.
3. **Condition validity after failure:** Independently annotate current physical conditions and achieved historical effects. Test lost-grasp, wrong-object, incomplete-placement, and failed-close cases without treating time, gripper command, or predicted stage as truth.
4. **Action consequence:** Measure successful recovery and final task success within a fixed action budget. Compare against equally trained BPP, an auxiliary-head control, and localization/progress controls; require gains across held-out parent trajectories and task compositions.

This supports a functional representation claim if successful. It would not prove unique causal factors or semantic purity of latent vectors. Failure of the paired controls would refute the requirement-separation claim even if ordinary success improves.

## Comparison contracts that must remain explicit

- Keep the sensorimotor prompt, policy observations, demonstration/action budget, training data, and rollout budget matched for the principal BPP comparison. Report any additional foundation-model pretraining or language input separately.
- Distinguish zero-gradient prompting from per-task reward-model tuning, actor fine-tuning, and online RL. Similar phrases such as "one demonstration" do not make these protocols equivalent.
- Keep observation-derived weak supervision (W), offline privileged physical-state supervision (P), and online oracle access (O) separate. P can test whether a proposed mechanism works with informative labels; it does not demonstrate that W supplies those labels reliably. No unsupported W result should be inferred from P.
- Match corrective trajectories across policies. Record natural failures, controlled perturbations, and expert-generated failures as separate data sources; ensure recoverability is measured rather than assumed.
- Separate history-preserving recovery and fresh-history recovery. Record which information is available to a monitor and to an actor, including failed actions, intervention history, and previous instructions.
- Publish label coverage, confidence calibration, false-completion rates, stage/state/effect errors, and final rollout success. Inspect synchronized visual traces with independent physical evidence; do not substitute command completion or attention peaks for achieved effects.
- Split related prompt/query/recovery variants by parent trajectory and scenario identity. Calibrate thresholds on training/validation data only. Predefine requirement labels and order semantics so selection masks cannot silently reveal test answers.

## Evidence limitations and next literature checks

This review checked current versions of BPP, ProcVLM, ICRT, RARM, and SARM through their arXiv version records, and pinned the inspected BPP/RoboRecover READMEs. Other entries identify the particular version inspected; they do not certify that it is the latest revision. The search followed the named works and primary-source citations for prompt conditioning, subgoal transitions, progress rewards, intent abstraction, selective invariance, and correction data. It does not establish that no closer work exists.

The SGPT full-text PDF could not be retrieved from the proceedings/OpenReview links during this review. Its exact loss and complete input contract remain explicitly open, rather than reconstructed from an abstract. Preference-conditioned language-guided abstraction and additional recent recovery/search-policy papers were encountered as candidates, but were not promoted to verified method entries without sufficient primary-text reading.

No models, datasets, scenario archives, or repository dependency trees were downloaded. No simulator, training, evaluation, controller changes, or production-code audit was performed. This document is a research evidence artifact; the next implementation or experimental decision requires the corresponding source and runtime evidence.
