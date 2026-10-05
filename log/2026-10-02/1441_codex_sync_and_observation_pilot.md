# Codex takeover: source reconciliation and observation feasibility

Date: 2026-10-02, Asia/Shanghai. Scope: LIBERO-Gen only.

## Outcome

The user supplied the former suat_wxb TS_BPP directory at `D:/000/college/robot/idea/TS_BPP`. Core implementation files match the earlier GPU-server snapshot. Four missing implementation test files were restored on the server. Implementation discovery now passes 269 tests; the new observation diagnostic passes 10 additional tests and runs on the existing three-demo stove features. This is engineering verification and consolidation of earlier diagnostics, not a new held-out experiment or a trained TS-BPP result.

The existing observation packages still contain zero qualified windows. No semantic supervision, physical-success labels, policy optimizer steps, or formal TS training were produced by this stage.

## Source reconciliation

- Local original BPP: `D:/000/college/robot/idea/behavior_prompting`, HEAD `ec29e62dde999ac3423df7d99a773c1dd28b480e`, clean working tree. It was not overwritten with the server's modified BPP workspace.
- Active server TS code: `/home/guanchenhao/TS_BPP`.
- Initial code-only mirror: 231 files, 2,428,562 bytes, excluding datasets, models, caches and historical run snapshots. Evidence: `1412_code_sync_manifest.json` and `1412_local_sync_receipt.json`.
- Restored tests: `implementation/tests/test_structured_obs_encoder.py`, `test_cross_episode_batching.py`, `test_epoch_resume.py`, and `test_formal_training_protocol.py`.
- New authored files: `tools/audit_observation_feasibility.py` and `tools/test_audit_observation_feasibility.py`.
- Six changed/restored code files and three diagnostic outputs have identical local/server SHA-256 hashes. Code is ASCII, has no UTF-8 BOM, and uses LF line endings.
- The suat overlay contains ten differing inherited acquisition/document files and additional historical research/tool files. Exact paths and hashes are recorded in `1441_codex_reconciliation_receipt.json`. These are preserved without blindly overwriting either copy. The workstation acquisition variants and continuation supervisor are not used or started by this stage. Thus the whole historical directory is not claimed to be byte-identical.
- Authoritative server design documents were preserved locally under `docs/references/`; existing root documents were not overwritten.

## Diagnostic contract and review

`audit_observation_feasibility.py` consolidates the existing CLS and 4x4 patch-grid feature protocols. It checks feature hashes/contracts, descriptor dimensions, source RGB array receipts, timing/source bindings, and equal observation grids and encoder checkpoint identity between protocols. It keeps visibility and success unknown when the input has no qualified evidence.

`load_reference` binds every reviewed image to its original review report and episode receipt. `change_diagnostic` selects the window whose half-window cut is nearest the first visible red-indicator frame, breaking ties toward the earlier window. Selection does not inspect feature-change scores. `run_protocol` evaluates existing correspondence gates and plots visual/proprioceptive change curves. Evaluation references are rejected as training-qualified inputs.

The new reference is `/home/guanchenhao/log/2026-10-02/1438_stove_visual_eval_reference.json`. SHA-256: `de00ad32b0eccfb63ae1b7ffd49ed37103c8647d55f292ee1217a51019b3e46e`. It records Codex image review of the visible agent-camera heating-coil indicator. It is not human ground truth or a simulator physical-success predicate. The images were examined before current numerical ranks; the episodes had already been studied previously, so this is not an independent blind validation set.

Independent code review initially found weak image/report binding, caller-owned array receipts, invalid review ranges, and insufficient cross-protocol grid checks. These issues were fixed and covered by counterexample tests. Final review found no critical/high issue. Extra dimension/grid rejection test coverage remains an optional extension; it is not claimed as tested here.

## Verification evidence

Existing remote environment: `/data/guanchenhao/envs/bpp-cu128/bin/python`. CUDA was disabled for this stage; bytecode writing was disabled; CPU thread counts were two. Local bundled Python lacks matplotlib, so no successful local scientific-runtime test is claimed.

- Remote implementation discovery: `Ran 269 tests in 41.567s`, `OK`, exit 0. The interface retained the terminal summary but truncated the middle; a complete raw discovery log was not saved. The earlier failed discovery log remains intact.
- New diagnostic tests: `Ran 10 tests in 0.015s`, `OK`, exit 0. Full output is saved as `1441_observation_tool_tests.log`.
- Real diagnostic: exit 0, `diagnostic_complete_semantic_quality_not_validated`, `labels_generated=false`.
- Some native tests run tiny synthetic optimizer/resume fixtures in temporary directories. They are not formal policy training or simulator success evaluations.

Inputs:

| Protocol | Existing manifest under `/data/guanchenhao/ts_bpp/audit/` | SHA-256 |
|---|---|---|
| CLS | `weak_stove_three_demo_features_cpu_20261001/manifest.json` | `64ccf66b770abaceb35be31261062d9ae587953f0974988068b61f169ff65412` |
| Patch grid | `weak_stove_three_demo_patchgrid_cpu_20261001/manifest.json` | `e951a27157effcc3aa202b2f651671aae049ff88f3f3809968a4c706343b7a52` |

Output: `/data/guanchenhao/ts_bpp/audit/observation_feasibility_20261002_v1/`, mirrored locally under `audit/observation_feasibility_20261002_v1/`. Includes `report.json`, `cls_change_diagnostics.png`, and `patch_grid_change_diagnostics.png`.

## Observed result and scientific limit

Both protocols contain 117 observation windows, zero qualified windows, and zero accepted correspondence candidates. Pair-side reason counts reuse windows and must not be interpreted as independent annotation counts.

Ranks below refer to the deterministic near-onset window, among all windows in that episode. They are descriptive ranks, not accuracy or effect satisfaction.

| Episode | Onset frame | Selected window | CLS agent | CLS wrist | Patch agent | Patch wrist |
|---|---:|---|---:|---:|---:|---:|
| demo_33 | 68 | 64-71 | 2/36 | 2/36 | 6/36 | 9/36 |
| demo_14 | 78 | 74-81 | 1/41 | 19/41 | 4/41 | 17/41 |
| demo_35 | 75 | 70-77 | 2/40 | 29/40 | 11/40 | 29/40 |

The largest CLS agent-camera change contains the evaluated onset in two of three episodes; wrist-camera and patch-grid top-ranked changes do not in these samples. This does not establish a reliable detector or camera-wide performance estimate. The patch-grid change norm is not uniformly better here.

Earlier suat reports (`research/weak_stove_descriptor_diagnostic_20261001.md` and `research/weak_stove_patchgrid_descriptor_diagnostic_20261001.md`) selected the best rank among overlapping windows. Their numbers and the current deterministic-cut numbers answer different questions. This run reuses their episodes/features and must not be counted as independent evidence. Author-reported successful-demonstration provenance is known, but it does not supply dense per-window physical-effect supervision.

The scientific implication is limited but useful: generic motion magnitude cannot define requirement completion. Requirement-conditioned, object-local, sustained state evidence must be validated separately from path variation. Whether that representation improves closed-loop LIBERO success is still untested.

## Next acceptance gate

Continue with an explicit observable-state and quality contract, then validate localization and sustained effect evidence on disjoint episodes. Preserve the distinction between observation-only training signals, privileged diagnostic references, and runtime inputs. Do not promote this model-reviewed red-indicator reference or unknown visibility into training labels.

Only after nonzero justified supervision, active losses/gradients, and a working closed-loop policy runner are demonstrated should formal TS-BPP training and controlled recovery comparisons begin. The previous audit still governs missing stage/state/effect supervision, prompt/action integration readiness, calibration, logging and evaluation hooks. Passing unit tests does not close those scientific gaps.

Cleanup evidence is recorded separately in `1441_codex_temporary_cleanup_receipt.json`. Dataset files, feature bundles, historical results and failure evidence are preserved.
