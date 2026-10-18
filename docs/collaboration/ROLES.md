# CVPR 2027 project: roles and workflow

Established 2026-10-11. Deadline: mid-November 2026 (CVPR main deadline; confirm exact date).
Scope: LIBERO-Gen simulation **and** real-robot UMI results (both required). Compute: 6 GPUs.

## Roles

| Role | Who | Owns | Does not do |
|---|---|---|---|
| Decision maker | User (Chen) | Final say on direction, scope, claims; runs experiments on the GPU server and the real robot; collects UMI data | — |
| Method / innovation lead | **Fable** (Claude Fable 5.1, persistent design agent) | Gap, motivation, core insight, method design, experiment logic (which controls/ablations prove the claim), paper story | Writing production code |
| Engineering lead | **Opus 5.5 (this session)** | Turning approved designs into code on branch `cvpr27-dev`; writing self-contained experiment prompts for Code-mode agents; reading results back; independent technical critique (feasibility, bugs, whether evidence supports a claim) | Silently changing the method; claiming results not measured |
| Executors | Other Opus 5.5 sessions in Code mode (launched by the user) | Running the exact experiment prompt on the server/robot; returning raw artifacts (numbers, logs, videos) | Redesigning the method in response to results |

## Workflow

1. Method changes start with Fable and are approved by the user. Opus may disagree and must say so with evidence.
2. Opus implements on `cvpr27-dev` (never on `main`), with small focused commits and tests.
3. Each experiment gets a prompt file under `docs/collaboration/experiments/EXX_<name>.md`:
   goal, exact commands, inputs (checkpoint / data hashes), expected outputs, pass/kill criteria.
4. The user runs it via a Code-mode session and returns results; Opus summarizes into
   `docs/collaboration/results/EXX_<name>.md`; Fable revises the design if needed.

## Rules carried over from the failed TS-BPP attempt

- Keep the BPP actor working; every new component must degrade gracefully to BPP.
- No self-referential training targets; structure discovery is offline and inspectable.
- No hard gating that can terminate an episode on a learned score.
- Every claim needs a token-matched / data-matched control; loss curves are not evidence.
- Bias toward fast iteration: a cheap falsification experiment before any multi-day run.
- Credentials never go into the repository or experiment prompts.
