# Physical prompt-pair qualification audit

The bounded read-only audit completed on the existing eight original TRAIN P
diagnostic receipts. No simulation action, stage/effect target, pair manifest,
training admission or actor input was added. All 28 unordered candidate pairs
retain pair weight zero. The result establishes local physical evidence and
measured paths; it does not establish path redundancy or full necessary-process
and current-condition equivalence.

## Executed source and inputs

- Tool: `tools/audit_physical_prompt_pairs.py`.
- Executed tool SHA256: `f4f51766d5c4a258ce19e555450f600abd41d0b00dd91b3f0f99f7459a97c075`.
- Remote output: `/data/guanchenhao/ts_bpp/audit/physical_prompt_pair_qualification_20261003_v1`.
- Existing bundle: `/data/guanchenhao/ts_bpp/labels_privileged_diagnostic/original_physical_fit8_20261002_v1/manifest.json`.
- Bundle SHA256: `a1b02f3c281418f9b2518efc5866e75959e7ccaeef1d787ec52030015af0e402`.
- Original canonical HDF5 SHA256: `fc7fb76244fa57fd9a9f7a90254afccc3e30f31644bf125ae72bfa30e4a5ef94`.
- Original source manifest SHA256: `34002b684b55e4f7c1dd8e5f95a0cf2904726d3b9cb0e043e00db5090cc31142`.
- Reviewed clock registry SHA256: `cc223433a252c70daa4fa83e244bb627448887100cc1f52d26fc315b37d44337`.

The tool invokes the unchanged
`prepare_original_physical_fit_bundle.py::validate_receipt` for each episode.
This rechecks actual original source identity, native producer files, P rules,
physical-output hashes, first close/baseline, seed and saved-state clock. Bundle
demo keys and seeds must additionally equal the verified source/report fields;
HDF5 clock reads and emitted identities derive from those verified fields.
Clock bytes must equal the existing reviewed registry. Producer/source hashes
are checked again before output publication.

Local AST, ASCII, LF and remote native import/CLI checks passed. Mandatory code
review identified two MEDIUM issues before execution: an unbound bundle demo/seed
alias and ambiguous time-resampling language. Both were corrected and rechecked;
no HIGH/MEDIUM issue remained. The actual audit exited 0 in approximately 4.7 s.
The native robosuite private-macro warning was retained; it is not simulation or
robotics acceptance evidence. No new environment rollout was performed.

## Native task binding: current task versus parent chain

Actual native parser:
`/home/guanchenhao/BPP/deps/LIBERO/libero/libero/envs/bddl_utils.py::robosuite_parse_problem`.
Parser SHA256: `f8148a5054e7818cee1ceddda300ff9f15272f8e6600389abd38f102e477cd8c`.

Actual task file:
`/home/guanchenhao/BPP/behavior_prompting/train_network/env/libero/bddl_files/libero_goal_chain_secondstep_view/put_the_cream_cheese_on_top_of_the_cabinet_10.bddl`.
BDDL SHA256: `d9dad58e1cc31f30a43535764fda74e46fe0ada36602907ea0e770180ba0a837`.

The parser returns initial predicate `open wooden_cabinet_1_top_region` and the
single goal `on cream_cheese_1 wooden_cabinet_1_top_side`. The native metadata's
current execution steps are `Grasp cream_cheese_1`, then
`Place cream_cheese_1 wooden_cabinet_1_top_side`, validated against the parsed
goal with `prepare_original_physical_pilot.py::validate_task_binding`.

The metadata also records the parent task
`open_the_top_drawer_and_then_put_the_cream_cheese_on_top_of_the_cabinet`, with
parent types Open/On. These eight current native single-On demonstrations do not
demonstrate learning the parent's full Open-to-On sequence. The initial open
predicate is a task-definition fact, not a new per-frame physical fixture audit.
This distinction does not itself establish a data-generation error or explain a
measured failure.

## Measured local support

Indices below are raw post-action observation indices, not action indices or
ground-truth stage inputs. Endpoints are the first known current-holding positive
and first known stable-goal positive under unchanged P engineering rules.

| Demo | Holding index | Stable goal index | Holding and goal-negative rows | Duration, s | EEF path, m | Object path, m |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| demo_44 | 94 | 200 | 95 | 5.30 | 0.4874 | 0.5204 |
| demo_23 | 107 | 246 | 128 | 6.95 | 0.5819 | 0.6099 |
| demo_12 | 118 | 229 | 100 | 5.55 | 0.5062 | 0.5376 |
| demo_19 | 95 | 224 | 118 | 6.45 | 0.5477 | 0.5833 |
| demo_33 | 112 | 215 | 92 | 5.15 | 0.4636 | 0.4957 |
| demo_18 | 93 | 210 | 106 | 5.85 | 0.5327 | 0.5669 |
| demo_15 | 106 | 204 | 87 | 4.90 | 0.4290 | 0.4603 |
| demo_7 | 99 | 224 | 114 | 6.25 | 0.5791 | 0.6124 |

There are 840 overlapping physical query rows across eight distinct source
episodes, not 840 independent trials or eligible native training batches. No
full history/H16 sampler eligibility or attempt-reference binding is asserted.
The maximum difference between registered R1 observation time and saved physical
reference time is 1.5987211554602254e-14 seconds. This is numeric agreement under
the existing saved-source timing convention; it does not certify pixel timing or
RGB observability. The original known 2 ms EEF cache distinction is preserved.

The 28 candidate pair comparisons resample xyz positions at 64 normalized
elapsed-time fractions over each observed transport. Absolute EEF RMS distances
range from 0.03379 to 0.10593 m; start-relative EEF RMS distances range from
0.02071 to 0.10427 m. Object distances are recorded in the ledger. Relative-speed
profiles, initial states and scene conditions can contribute to these values.
Removing start translation does not isolate redundant path information.

The visualization shows actual x-z projections of the measured transport paths
and physical query-row counts. It is not a full 3D feasibility, collision,
observability or success-rate visualization.

![Measured physical transport paths](physical_prompt_pair_evidence/physical_pair_audit.png)

## Scientific boundary and next use

Actual local native role and ordered grasp/holding/goal evidence agree. The
current records alone do not independently certify all necessary process and
current scene conditions relevant to full-prompt equivalence. The audit therefore
does not produce a reviewed `tsbpp-prompt-pair-1` manifest and does not turn shared
task identity or differing trajectories into a nonzero invariance label. W
remains separate; no privileged predicate becomes an actor input. Positive
original demonstrations still do not supply current-hold failure negatives.

The earlier question about separating an offline effect-comparison reference
from deployment acceptance gates remains pending. No change to that training
reference rule, confidence gates, quality assumptions or reset semantics was
made here. Formal TS Chain/Combination training remains unstarted. Native
two-rank full-model DDP acceptance is being handled by a separate independent
job and must be reported from its actual terminal results.

## Artifact verification and sync

- Candidate ledger SHA256: `ba3a806bd2af920a0a969c0d428f31b82074a049f7e60dbd834159f68dfcf37f`.
- Debug plot SHA256: `ae95ccd467f228e3499e7f4c41efe391a8dd5f6dd7082d1107aaabd469cef9dc`.
- Artifact receipt SHA256: `8ed36652333f0ebe887a0a4a04e74224e8d45da118aed58ac67174bac7682f35`.

All remote output hashes were rechecked; the local tool, 55 KiB ledger and
approximately 191 KiB plot match the executed receipt. The plot was opened and
visually inspected. Only those compact artifacts and receipt were copied
locally. No RGB payloads, dataset, checkpoint or raw trajectory was downloaded.
The executed audit source is preserved beside the remote output. Code is synced
under the remote TS tools directory. This English log is synced to both
`/home/guanchenhao/TS_BPP/log/2026-10-03/physical_prompt_pair_qualification.md`
and `/home/guanchenhao/log/2026-10-03/physical_prompt_pair_qualification.md`.
