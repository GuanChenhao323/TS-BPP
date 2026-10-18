"""KSP v11 - key-state dual-anchor behaviour prompting (spec docs/collaboration/design/v11_spec.md §0-§6, brief
docs/collaboration/experiments/KSP11_IMPLEMENTATION_BRIEF.md).

Fast path = L2 (ksp10_L2_B_pooled: BPP pooled chunk tokens, world-coordinate RoPE, dup-norm, c_t / psi_t), IMPORTED
unchanged from implementation/ksp10 (and Stage 0 / world branch / localiser from implementation/ksp9). v11 adds the slow
path: event-candidate key frames -> frozen DINOv3 (fallback DINOv2) patch tokens -> LoFTR-style matcher with
world-coordinate RoPE -> dual-softmax explicit correspondence + Perceiver readout -> zero-initialised tanh gates into
the U-Net global cond (step 0 = L2, P7).

Pure modules (numpy only, CPU tests):
    config     DEFAULT_KSP11 = DEFAULT_KSP10 + L2 block (fixed) + v11 switches; the ksp10 view; validation
    keyframes  gripper events, candidate list (+ dedup, augmentation map), footprints, patch budget, kind table,
               the explicit-slot selection rule (numpy twin), the fixed-size event block of the data / eval side
    warmstart  Stage 0 -> v11 key policy (no torch)
    trace      slow-path trace summaries (summarize_trace11 / trace_summary11), imported by eval
    eval       (agent B) attach_keyframes (eval-side ksp11_kf block) and the rollout-engine wrapper
Server only (torch, timm, behavior_prompting): spatial (FrozenSpatialBackbone, prepare, grid_pool), matcher
(KeyFrameTokenizer, CandidateGate, MatcherBlock, Matcher, DualSoftmaxReadout, PerceiverReadout, SlowPathway), policy
(KSP11ObsEncoder, KSP11Policy), data (agent B: KSP11Dataset), workspace (warm start + the ksp11 dataset scope).
Every value Opus chose is marked FABLE-REVIEW (list: docs/collaboration/worklog/2026-10-18_opus_ksp11.md).
"""
