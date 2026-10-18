"""KSP evaluation and diagnostic tooling (E0 diagnostics and final evaluations). See README.md.

Pure-numpy modules (importable without torch / LIBERO):
    prompt_transforms, oracle_events (except replay_demo_oracle), stats, attention, analysis,
    perturbations (trigger logic; SimOps is server-side), libero_state (duck-typed state access)
Server-only module (needs torch, robosuite, LIBERO, the BPP checkout):
    libero_rollout
"""
