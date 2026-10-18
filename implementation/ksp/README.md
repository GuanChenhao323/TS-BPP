# KSP — Key-State Prompting (v4)

Method spec: `docs/collaboration/design/v4_FINAL_key_state_prompting.md`. Runbook: `docs/collaboration/experiments/SSH_RUNBOOK_KSP_v4.md`.

| path | content |
|---|---|
| `model/key_state_encoder.py` | new (a) Key-State Compiler + new (b) Key-State Reader (drop-in for BPP's PairPromptObsEncoder) |
| `model/policy.py` | BPP diffusion policy + per-key gate pricing, feasibility mask, schedules, diagnostics |
| `model/warmstart.py` | warm start from a BPP checkpoint (strict except KSP-only keys) |
| `data/timewarp.py` | counterfactual prompt time-warp (shared by training and evaluation) |
| `data/ksp_batching.py` | R1 shared-prompt batching + online time-warp |
| `train_workspace.py` | KSP workspace (warm start, schedule length, batching scope) |
| `eval/` | evaluation and diagnostics (see eval/README.md) |
| `datagen/` | EC recovery, detours, feasibility labels (see datagen/README.md) |
| `tests/` | pure tests (run anywhere) and `*_server.py` tests (torch/LIBERO) |

Launcher: `tools/ksp/train_ksp.py`; evaluation CLIs: `tools/ksp/eval_*.py`; data generation: `tools/ksp/gen_*.py`.
