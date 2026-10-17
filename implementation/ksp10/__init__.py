"""KSP v10 — World-Indexed Behavior Memory (WIBM).

Spec: docs/collaboration/design/v10_spec.md (A / B / training / eval, authoritative); Stage 0, the world branch and
the localiser are v9 (docs/collaboration/design/v9_spec.md §15.6-§15.16) and are IMPORTED from implementation/ksp9
(frozen; never edited). Brief: docs/collaboration/experiments/KSP10_IMPLEMENTATION_BRIEF.md.

Pure modules (numpy only, CPU tests):
    config  defaults + switches (DEFAULT_KSP10 = DEFAULT_KSP9 + the v10 switches), the ksp9 view of a v10 config
    layout  segment-local ordinal u_i, duplicate counts n_dup, robot-static chunks, event / entry layout, RoPE and
            Fourier frequency tables (+ numpy twins of the rotation / features), attention mass per entry type
    gates   the Phase 1 ladder decision rule and the per-run gate row
    eval    trace summaries for eval_run (server pieces import LIBERO / BPP lazily)
Server only (torch, timm, behavior_prompting): memory (StateMotionTokenizer, entry builder), attention
(TaskCoordRoPE, PairedCrossAttention, KSP10DecoderLayer, KSP10Decoder, PromptSelfEncoder), policy (KSP10ObsEncoder,
KSP10Policy), workspace (Stage 0 -> Stage 1 warm start).
"""
