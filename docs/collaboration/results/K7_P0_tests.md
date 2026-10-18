# K7 P0 — tests and data checks (KSP v7.2)

Executor run, 2026-10-12 (UTC 11:35–12:10). Runbook: `experiments/SSH_RUNBOOK_KSP7.md` Phase 0.
**Status: STOP. Two items need a method-side decision (§4). Everything else passes.**

## 0. Setup
| item | value |
|---|---|
| source | `cvpr27-dev` @ `9acaa7f` + 2 engineering commits `db8283a`, `f29c0db` (+ this report) |
| `$CODE` | `/home/guanchenhao/BPP_cvpr` (fresh clone of `cvpr27-dev`) |
| `BPP_ROOT` | `/home/guanchenhao/BPP` @ `ec29e62` + lifecycle hooks (`train_policy_workspace.py`, 20+/1− lines, kept) |
| python | `/data/guanchenhao/envs/bpp-cu128` (py 3.10.20, torch 2.8.0+cu128, accelerate 1.10.1), the R1 env |
| env | `/data/guanchenhao/ts_bpp/k7/env.sh` (PYTHONPATH = `$CODE/implementation:$CODE/tools:$BPP_ROOT:+LIBERO,robomimic`; R1 offline/thread vars) |
| R1 selection (Combination) | `--plan /data/guanchenhao/ts_bpp/audit/libero_formal_data_plan_200gb_20260930.json --sidecar /data/guanchenhao/ts_bpp/audit/source_protocol_snapshot_20261001_v1/manifest.json` (from the R1 run's `preparation.json → command`) |
| R1 selection (Chain) | `--plan /data/guanchenhao/ts_bpp/audit/chain311_preparation_20261001/scope_plan.json --sidecar /data/guanchenhao/ts_bpp/audit/source_protocol_chain311_20261001_v1/manifest.json` |
| R1 checkpoints | `/data/guanchenhao/ts_bpp/runs/bpp_r1_combination164_13epochs_seed0_20261001/checkpoints/latest.ckpt`, `/data/guanchenhao/ts_bpp/runs/bpp_r1_chain311_7epochs_seed0_20261001/checkpoints/latest.ckpt` (2.08 GB each) |
| note | the runbook names the paths under `audit/bpp_r1_*`; the plan/sidecar actually used by R1 are the files above (R1 launcher = `torch.distributed.run`, not `accelerate`) |

## 1. Tests (P0.1, P0.2)
| suite | command (in `$CODE/implementation`) | result @ `f29c0db` |
|---|---|---|
| regressions | `python -B -m unittest discover -s tests` (CPU) | 503 run: 4 fail + 3 error, **all pre-existing / environmental** (below) |
| pure KSP | `pytest -q ksp/tests ksp7/tests -k "not server"` | **190 passed** |
| KSP7 server | `pytest -q ksp7/tests/test_ksp7_server.py` (GPU 5 for the bf16 test) | **23/24 passed** incl. `test_bf16_cuda_end_to_end`; 1 fail `test_cumulative_link_properties` (§4.1) |
| eval | `KSP_BPP_ROOT=$BPP_ROOT pytest -q ksp/tests -k eval` | **92 passed** |
| new | `pytest -q ksp/tests/test_tagged_subset_server.py` | 3 passed (3 fail before the fix) |

Regression failures, classified: `test_temporal_visual` NCCL ×2 (ERROR) = CPU-only run; **pass with 2 GPUs (6/6 OK)**.
`test_canonical_libero_hooks::test_language_tokenizer_…` (asserts `CanonicalLiberoDataset` does not define `__getitem__`),
`test_history_matched_bpp` (1 fail, 1 error: `HistoryMatchedObsEncoder` has no `locator_source`), `test_training_reference` (2 fail):
**identical failures at `297f4ec` (before any KSP7 commit)** — legacy TS-BPP modules, not used by KSP7. Not touched.

## 2. Engineering fixes (one commit each, with test)
1. `db8283a` **fix(ksp7 data)**: real KSP7 training batches raised `KeyError: 'ksp_query_index'`. torch 2.8 `DataLoader`
   fetches through `Subset.__getitems__`, bypassing `_TaggedSubset.__getitem__` (the tag). Fix: `_TaggedSubset.__getitems__`
   → `[self[i] for i in indices]`. Data content unchanged. **Without it every KSP7 training run would crash at step 0.**
2. `f29c0db` **test(ksp7 server)**: 18/24 server tests crashed in the tiny-ViT fixture (`pretrained=False` → BPP `init_weights`
   → `Unaccounted module Conv2d`). Training uses the pretrained CLIP ViT where BPP skips `init_weights`; the fixture now
   keeps timm's random init. Test-only.

## 3. Data checks on real Combination data (P0.3) — `tools/ksp7/checks/k7_p0_data_checks.py`
Prepared (CPU, not trained) `train_ksp7.py --variant S2 --suite combination --smoke-steps 200` run dir; datasets built exactly
as `TrainPolicyWorkspace.run` inside `ksp7_workspace_scope`. Output `results/K7_P0/k7_p0_data_checks.json` + strips.
Warp config: p_warp 0.5, 2–5 segments, speed 0.5–2.5, pauses 1–3 × 0.5–3 s; plan: chunk 20, event_offset 4, dwell 0.1.

**a. 5 batches — PASS.** All batches: 100 queries, prompt episode never among query episodes, prompt actions `(1, n·20, 10)`,
obs F = n + #events (+1 when the last chunk's post frame is the last step); rgb float32 `(1, F, 3, 224, 224)` in [0.009, 0.999],
low-dim raw (ee_pos, ee_ori 6-d, gripper_states).

| batch | n | event frames | F | warp attempts |
|---|---|---|---|---|
| …wooden_cabinet → next_to_plate_3 | 12 | 4 | 16 | 0 |
| …stove → next_to_cookie_box | 9 | 5 | 14 | 0 |
| …cookie_box → next_to_plate_2 | 11 | 10 | 21 | 1 |
| …next_to_cookie_box → on_stove | 12 | 3 | 15 | 0 |
| …wooden_cabinet → on_ramekin | 14 | 6 | 20 | 1 |

Strips (`prompt_strip_{0,1}_{identity,warp}.png`): event frames sit at gripper closes/opens (+4 steps offset) and dwells.
Observation: when the +4 offset pushes a gripper event into the next chunk, that chunk's dwell often picks the same step, so one
frame is loaded twice (e.g. t=100 for chunks 4 and 5, t=220 for chunks 10 and 11 in strip 0). Allowed by `prompt_plan`
("clipped to the sequence, not to the chunk"); reported, not changed.

**b. padding — PASS.** 6 prompts × {identity, warp}: padded steps of the last chunk are exactly 0 (0–19 steps), real steps equal
the raw / warped actions (≤1e-6), n = ceil(T/20).

**c. DEFAULT_PLAN equal — PASS; identity eval prompt == training prompt — FAIL (§4.2).**

**d. BPP issue #3 — no overlap with our selection.** 164 training tasks (all `…_inverse_view`) vs 10 Combination test tasks
(`…selected_combinations_view`): no task-UID, language or file-stem overlap (also none after stripping `_N` suffixes).
Issue #3 itself reports that test task **"pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate"**
equals LIBERO-Spatial (pi05 `physical-intelligence/libero`) training task 31 — i.e. overlap with the *original* LIBERO data,
not with our 20+5 selection. Our selection contains two near-variants (same pick, different place):
`…top_drawer…_between_the_plate_and_the_ramekin`, `…top_drawer…_next_to_the_plate`. Phase 2 will report Combination
with and without this test task.

## 4. STOP items (need a method-side decision; nothing changed)
### 4.1 `test_cumulative_link_properties` (transient-key test) fails
`modules.cumulative_link` implements spec §3.7 exactly: p(z > i) = sigmoid(c − Σ_{j≤i} z_j softplus(d_j)). The test uses
d = [8, 8, 8, 8, −8, −8], c = 2 and expects mass on keys ≤ 2 < 0.05; under the spec formula large d *drops* survival at key 0,
so p = [0.992, 0.003, …] (mass ≤ 2 = 0.995). Flipping the test (d = [−8 ×4, 8, 8]) still gives p(z = 0) ≈ 1 − sigmoid(2) = 0.12
with c = 2. So either the test inputs/c are wrong or the intended semantics of "passed key" differ from §3.7. Code untouched.

### 4.2 Train/eval prompt alignment differs by one step
For the same training demo (3 demos checked), training prompt (R1 `time_protocol = r1_post_action`, `segment_raw_actions`)
vs eval prompt (`PromptSource` native replay + `build_ksp7_prompt`):
* T_train = T_eval − 1, and **train action[t] = eval action[t+1] exactly** (mean abs error 0 at shift −1; 0.012–0.018 at shift 0);
* observations at the same frame index are identical (low-dim and images: error 0) → training pairs o_t with a_{t+1}, eval with a_t;
* n and event/post indices matched for these 3 demos, changepoint features did not; in general events/last-frame can move by one step.

This is the R1 post-action protocol; the BPP R1 baseline was trained and is evaluated the same way, so paired comparisons stay
consistent. Whether KSP7 evaluation should construct prompts in the R1 alignment (drop the first action) is a data-protocol
question — not changed. Phase 1 can run as-is if the user/Fable/Opus confirm.

## 5. Artifacts, disk, time
* Server: `/data/guanchenhao/ts_bpp/k7/{env.sh,logs/,p0_data/}`; prepared check run `runs/k7_p0check_S2_comb` (config only, 4 files).
* Temporary files removed (worktree, caches, my pytorch error files). /data free ≈ 85 GB (98 % used) — each KSP7 run must keep
  only the final EMA checkpoint (R1 checkpoint ≈ 2.1 GB).
* GPU use: ≈ 0.05 GPU-h (tests). Wall ≈ 35 min.
* Deviations: none from the method. Push: the server has no GitHub credentials; commits are relayed by git bundle and pushed locally.
