# SSH 实验执行手册：KSP v10（WIBM，World-Indexed Behavior Memory）

> 给用户：把本文件**整份**交给能连 GPU 服务器的 SSH 代理（Code 模式）。它取代 KSP9 手册中 Phase 2 以后的全部内容；KSP9 手册的
> Phase 0–1（data256、Stage 0、G-a）与环境说明继续有效。每个阶段结束都提交结果并停下汇报；不允许自行修改方法。
> 方法规格：`docs/collaboration/design/v10_spec.md`（A/B/训练/评测的唯一权威）+ `v9_spec.md` §15.6–§15.13（Stage 0 与定位器）；
> 实现 brief：`experiments/KSP10_IMPLEMENTATION_BRIEF.md`；实现日志与 FABLE-REVIEW 清单：`worklog/2026-10-17_opus_ksp10.md`。

---

## PROMPT FOR THE SSH EXECUTOR (English, verbatim)

You are the experiment executor for KSP v10 (WIBM: world-indexed behavior memory on top of BPP, trained from scratch).

**Repository**: https://github.com/chengu-123/TS-BPP.git, branch **`cvpr27-v10`** (never `main`; `cvpr27-dev` is frozen
at v9.6 and is only read for the v9.6 ablation). Code reaches the servers only through the bundle relay in
`docs/collaboration/SERVER_ACCESS.md` §5; make a FRESH worktree `/home/guanchenhao/BPP_cvpr_k10` at the head of
`cvpr27-v10`. Commit results with clear messages (only docs / small JSON); large artifacts stay on the server (record
path + SHA256). Results go to `docs/collaboration/results/K10_<phase>_<name>.md` + a folder of JSON.

**Read first**: `docs/collaboration/ROLES.md`; `docs/collaboration/CORE.md`; `design/v10_spec.md` (all); `design/v9_spec.md`
§15.6–§15.16 (Stage 0, localiser, what failed before); `worklog/2026-10-17_opus_ksp10.md`; this runbook;
`docs/collaboration/SERVER_ACCESS.md`; the KSP9 runbook's environment section (paths, data256, R1 selection inputs,
launch pattern) — all of it still applies with `ksp9` → `ksp10` in tool paths.

**Rules** (unchanged): you run experiments and fix ENGINEERING bugs only (crashes, shapes, dtypes, OOM, paths, data keys);
never the method (losses, weights, schedules, architecture, augmentation ranges, data protocol, configs, thresholds).
If a fix would touch the method, or a decision rule below says STOP, stop and report. Each engineering fix = its own
commit with the symptom and a test. Never tune on held-out results. Single training seed 0; eval `--seed 2 --n-inits 50`
(500 episodes = 10 held-out tasks × 50 inits) unless stated. GPU rules as before (`free_gpus.sh`, one training per GPU
set, never touch other users' processes, `setsid nohup`, credentials never in repo / logs). Machines: 0414, 1012 and the
A100 box — use whichever is free; record the GPU set of every run. Storage: keep ≥ 60 GB free under `$RUNS` before any
training; delete superseded smoke run dirs after their report is committed (keep `latest.ckpt` + eval JSON).

**Change policy — what you fix yourself and what you hand to Fable (Fable 2026-10-17 08:50 PDT; supersedes the
one-line rule above where they differ).** The test is the EFFECT of a change, not the file it lives in:
*if the run had not crashed, would your change alter any number it produces (loss curve, success rate, K, p_t)?*
- **No → engineering: fix it yourself**, commit as `ksp10 fix (engineering): <symptom>` with a test, list it in the phase
  report, keep going. This covers: type / shape / dtype / device / None guards (e.g. the non-tensor
  `_extra_training_split_info` state entry, a CPU normaliser feeding a CUDA ViT), checkpoint load / save bookkeeping,
  data-file paths and key names, DataLoader / accelerate / DDP plumbing, OOM handling that keeps the effective batch
  identical (gradient accumulation; report it), logging / trace / JSON fields, eval-runner plumbing (rendering, mask
  orientation, manifests), test infrastructure, everything under `tools/`, numerically identical speed-ups (batching two
  forwards into one, caching), storage and timeouts.
- **Yes or unsure → not yours: STOP that step**, write `results/K10_P0_issue_<name>.md` (trace, root cause, suggested fix,
  not applied), continue the steps that do not depend on it, and report. This covers the method's mathematics and
  protocol: `attention.py` (RoPE, paired attention, decoder, self-encoder), `memory.py` (tokens, entries, u, n_dup,
  events), `layout.py` semantics, `policy.py` `compile_prompt` / `read` / `forward_train` / `compute_loss` logic, ksp9's
  plateau / localiser / world branch (frozen), losses, what is frozen or trainable, schedules, augmentation ranges and
  probabilities, config defaults and the ladder configs, thresholds and gates, the data protocol (low-data selection,
  splits, resolution, chunking), the perturbation and evaluation protocols (seeds, n_inits, checkpoint selection).
- **Grey zone → fix-and-flag, do not stop**: a crash INSIDE a method file whose fix is a mechanical guard with one
  obviously correct answer (a missing `is_tensor` check, a `.to(device)`, an off-by-one in a logging index): apply the
  minimal fix, tag the line `# EXEC-FIX 2026-10-17`, commit it separately, continue, and list it under "needs Fable's
  review" in the phase report — Fable accepts or reverts afterwards. Stop only when the fix needs a CHOICE that changes
  numbers (the RoPE-bypass case: "remove RoPE for the pass" vs "identity rotation only here" vs "route the dummy pass
  through ksp10" was Fable's to make).
- **Never**: change a config value or threshold to make a run pass; tune anything on held-out results; weaken or remove an
  assertion that checks the method (the strict "RoPE needs coordinates" check, the BPP-equivalence regression, K ≥ 2,
  the ladder configs differing only in the v10 switches); edit `implementation/ksp9/` (frozen); reorder or skip phases.
- **Format**: every fix = its own commit (`ksp10 fix (engineering): …` + symptom + root cause + test); every phase report
  has a "Fixes" table (commit, file, one line) and a "Needs Fable's review" table of `# EXEC-FIX` lines.

**References for every gate** (official 7-epoch schedule, ws6, epoch-2 EMA checkpoints, held-out Chain clean, P2d):
BPP R1@256 ep2 **57.6 %** (ep7 81.8 %), M0_tempo ep2 **60.0 %** (ep7 79.4 %); first sub-task 92.6 / 91.4 %.
E0 (BPP R1, no augmentation, Chain): pause_long 63.4, speed_0.5 64.0, mixed 70.4, retry 81.0, P2 26.8, P3 17.6, P4 20.8
(RSR 10.1 / 15.7 / 22.4 %).

---

### Phase 0 — tests + regression (≤ 2 h, g6 or any single GPU)
1. `pytest $CODE/implementation/ksp10/tests -q` (CPU) and the server test file on one GPU. All must pass.
2. Regression: `tools/ksp9/checks/k9_regression.py` adapted by Opus for ksp10 — `ksp10_bpp_regression` vs the BPP R1
   path on a fixed batch: same global cond (bf16 tolerance) and same loss. Report the max abs diff. **If it fails, STOP**
   (it is a method-equivalence bug, Opus fixes it).
3. 5-step smoke of `ksp10_L3_full` on 1 GPU (`--smoke-steps 5`): shapes, memory size M = 4 + n + K − 1, the resolved
   config printed, step time logged.
4. Resolved-config checklist for every ksp10 run (print and paste into the report): `mem_split, events, u_pe, dup_norm,
   rope, prompt_pe, query_world_token, query_coord_token, prompt_self_layers, bias, pt_jitter, dup_pos_tol_m,
   prompt_proprio=absolute, hsmm_trainable_stage1=off, stage1_event_losses=off, world_vit=frozen_copy,
   world_proj=fixed, patch_space=full, localizer=geometric, localizer_phase=static_only, localizer_metric=task_weighted,
   world_augment=off, world_image=invisible, aug.p_aug=0.5, partner=false`.
5. Fixed (K10 P0 issue, `rope: task` configs failed at construction in the `output_shape()` dummy pass): commit
   "ksp10 fix (engineering): RoPE bypass for the shape-only output_shape dummy pass" on top of bce090f — pull it and re-run step 1.

### Phase 1 — the ablation ladder (Chain, low-data R1, 2 epochs each, init = v92c Chain Stage 0) — run in parallel
Launch each ladder config exactly like the v9.6 smoke (`train_ksp10.py --config <cfg> --suite chain --out
$RUNS/k10_<cfg> --bpp-root $BPP_ROOT --plan <chain plan> --sidecar <chain sidecar> --data-root $DATA256 --world-size 6
--init-checkpoint $RUNS/k9_s0v92c_chain/checkpoints/latest.ckpt --stop-after-epoch 2`), one 6-GPU set per config:
- `ksp10_L3_full` (first; 0414 g0–5), `ksp10_L4_full_selfenc` (1012 g0–5 or the A100 box), then `ksp10_L2_B_pooled`
  and `ksp10_L1_A_abspe` as GPU sets free up. ≈ 3 h training each (expect ≈ 1.3 × the BPP step time).
- After each: evaluate the epoch-2 EMA checkpoint on held-out Chain **clean, pause_long, speed_0.5** (500 episodes
  each; `--ksp9-mask-flip vertical --image-root canonical=canonical_256`, world key `agentview_world_256`), then
  `tools/ksp10/k10_gate_b.py` → success + 95 % CI, first sub-task, success | first, per task, attention mass by entry
  type (chunk / event / sink) and on inserted chunks (pause_long), inference step time ratio measured on an IDLE GPU
  against BPP R1@256 (same GPU, same episodes).
- Report `results/K10_P1_ladder.md` with the table: rows L1–L4 (+ v9.6 50.0 / BPP@256 ep2 57.6 / M0_tempo ep2 60.0),
  columns clean / pause_long / speed_0.5 / first / success|first / step ratio.

**GPU availability rule (Fable 2026-10-17 09:45 PDT, answers `K10_P1_issue_fewer_gpus.md`).** The ladder is a screen,
not the paper's number, so it may run on fewer GPUs — but the gate must then be measured against a reference trained the
SAME way. Settings, in order of preference (take the best one available NOW; do not wait more than 30 min for a better one):
1. ws6 × batch 100 (official) — references BPP R1@256 ep2 57.6 %, M0_tempo ep2 60.0 %; pass line 58.0 %.
2. **ws4 × batch 150** (`--world-size 4` + `dataloader.batch_size: 150` at launch; ≈ 60 GB / GPU, fits an 80 GB A100): same
   global batch 600 and the same number of optimizer steps per epoch as the references (only the task-group composition
   of a step changes, 4 instead of 6). A GPU carrying another user's small job (< 2 GB, idle) may be used.
3. ws3 × batch 100 (global 300, 2 × the steps per epoch) — only if 4 GPUs cannot be had.
Rules for settings 2 and 3: (a) run the **matched reference** `m0_tempo --stop-after-epoch 2` under exactly the same
world size / batch (BPP R1 code path + `p_aug 0.5`; ≈ 3–4.5 h) — its clean success minus 2 points is the pass line for
every ladder run at that setting (the official 58.0 line is not used); the 54.0 floor becomes (reference − 6);
(b) every table carries `world_size` and `batch_size` columns; (c) order: `ksp10_L3_full` first, then the matched
reference, then L4, L2, L1; if a 6-GPU set frees up, the remaining runs switch to setting 1 (each run is judged against
the reference of its own setting; the ladder ranking across settings is reported as indicative); (d) **no gradient
accumulation** (option B is rejected: it changes the shared `tsbpp` workspace, doubles the wall time and is still not
identical); (e) the executor applies these launch overrides itself (they are the protocol decision made here, not a
method change) and records them in the resolved config and the report.
**Phase 2 main runs are NOT screens: ws6 × batch 100 only** (the 7-epoch references 81.8 / 79.4 are ws6). If no 6-GPU set is
free when Phase 2 is due, keep polling and ask the user to reserve one; do not start the main run on fewer GPUs.

**Decision rule (do not wait for Fable):**
- a. L3 or L4 clean ≥ **58.0 %** → the higher one is the MAIN configuration. Copy its switches into `ksp10_chain.yaml`
  and `ksp10_combination.yaml` (nothing else changes) and start Phase 2 immediately.
- b. Only L2 ≥ 58.0 → MAIN = L2 switches (A becomes an ablation). Start Phase 2.
- c. None ≥ 58.0, best ≥ 54.0 and its pause_long / speed_0.5 within 3 points of its clean → commit the report, post the
  table, do NOT start Phase 2; Fable decides.
- d. Best < 54.0 → STOP and report.
In every case also report whether pause_long and speed_0.5 stay within 3 points of clean for the best config, and the
step-time ratio (≤ 1.25 expected; > 1.4 is an engineering flag, not a method failure).

### Phase 1b — after the L3 / L4 results (Fable 2026-10-17 18:30 PDT; spec §14–§15). Supersedes the Phase 1 decision rule
L3 = 52.0 (rule c) and L4 collapsed (out of the main line: `prompt_self_layers: 0` everywhere). Do these, in this order,
and do NOT start Phase 2:

**1b.1 Recovery test on the EXISTING 2-epoch checkpoints (eval GPUs, start now; no training).** Checkpoints:
`ksp10_H_bias`-equivalent abs-PE + bias v9.6 cell (the K9 P2e "abs-PE + bias" 60.8 run), `m0_tempo` epoch-2 EMA
(60.0), BPP R1@256 epoch-2 EMA (57.6), and `ksp10_L3_full` epoch-2 EMA (52.0). Conditions, 500 episodes each, in this
priority: **P4, P2, P3** (E0 / K7 P1h protocol; `--perturbation P4|P2|P3`, `--log-attention`, policy kind of each
model as in K9 P2d / P2e). Report `results/K10_P1b_recovery.md`: success, RSR, time to recovery (chunks from the
perturbation to the first re-localisation = `ksp10_p_t` / v9 `p_t` within 0.25 of the pre-perturbation value, and to
task success), per task, paired differences vs BPP with the task-stratified bootstrap; plus the recovery curve
(`tools/ksp9/k9_recovery_curve.py`, all four models). Also the **sink / chunk / event attention mass** of BPP@256 ep2 and
M0_tempo ep2 on 50 clean trials (the calibration for L3's 0.75 sink mass). Post the P4 row as soon as it exists.

**1b.2 `ksp10_H_rope`, 2 epochs (first free 6-GPU set; ws rule above applies).** Diagnostic only: if H_rope ≥ 58.0 the
clean gap of L3 is the lost within-plateau order (slots restore it); if H_rope ≈ L3 it is coordinate noise. Clean +
pause_long + speed_0.5, gate row `--name H_rope`. Report in `results/K10_P1_ladder.md` (new row).

**1b.3 L3 to 4 epochs (next 6-GPU set).** Resume / rerun `ksp10_L3_full` with `--stop-after-epoch 4`, evaluating the
EMA checkpoint of EVERY epoch (2, 3, 4) on clean (500 episodes), and the epoch-4 one also on pause_long / speed_0.5.
Reference: the BPP R1@256 Chain run's epoch-3 and epoch-4 EMA checkpoints (evaluate them on clean if not yet done; the
run exists — do not retrain BPP) and M0_tempo epoch-3 / epoch-4 if present. Report `results/K10_P1b_curve.md` with the
per-epoch table (L3 / BPP@256 / M0_tempo × epoch 2, 3, 4) — the question is whether the L3–BPP gap closes with
training or stays ≈ 6 points. No 7-epoch runs in this phase.

**1b.4 v10.1 ego coordinate (code: `coord_scheme: ego_world`, brief `KSP10_1_EGO_BRIEF.md`; wait for the commit `ksp10.1 …`
on `cvpr27-v10` and Fable's go).**
1. Pull; `pytest -q ksp10/tests` (CPU + server; count must grow by the new ego tests; a failing server test is an issue
   file, not a fix, unless it is plainly engineering under the change policy).
2. **G-a(η) pre-check, 1 GPU, ≈ 20 min, BEFORE any training:** `tools/ksp10/k10_eta_check.py` on the R1 low-data Chain
   demos with `$S0_CHAIN` and config `ksp10_E_full` → `$AUD/k10_P1b/eta_check/eta_check.md`. Criteria (spec §15.4):
   (a) median within-plateau Spearman(η, time) ≥ 0.9; (b) pause insertion shifts η of the original chunks ≤ 0.05;
   (c) speed_0.5 / speed_2 shift ≤ 0.1; (d) cross-demo projection frac(|Δη| ≤ 0.25) ≥ 0.8. If (d) fails with
   `task_weighted` but passes with the `pooled` column → use `ksp10_E_pooled` below; if both fail → STOP, report, no
   training (Fable switches to the alignment fallback of spec §15.4).
3. 5-step 1-GPU smoke of `ksp10_E_full` (as Phase 0 item 3): warm_start.json unchanged in kind, `p_t_mean` now in
   [0, 2K − 1], `eta_t_mean` present, step time ≈ L3 + one frozen ViT pass on the wrist frames (≤ 1.3 × BPP).
4. `ksp10_E_full` (or `ksp10_E_pooled` per item 2), 2 epochs, first free 6-GPU set, clean + pause_long + speed_0.5
   + **P4** (500 each), gate row `--name E_full`. Pass line **58.0** (ws6) or the matched reference − 2.
   Decision: E ≥ 58.0 → MAIN candidate, Fable confirms, then Phase 2 with its switches (and `coord_scheme: ego_world`
   copied into `ksp10_chain.yaml` / `ksp10_combination.yaml`); 52 < E < 58 → report (Fable decides between the
   alignment fallback and the hybrid); E ≤ 52 → report and stop.
GPU priority when sets compete: 1b.1 (eval GPUs, always) > 1b.4 items 1–3 (1 GPU, the moment the code lands) >
1b.2 > 1b.3 > 1b.4 item 4 (a 6-GPU set as soon as items 2–3 pass; it then pre-empts 1b.3 if 1b.3 has not started).

### Phase 1c — after L2 = 61.2 and the recovery rows (Fable 2026-10-17 20:45 PDT; spec §16). Supersedes Phase 1b's order
Facts: L2 (B only) 61.2 ≥ 58.0 → Phase 1 rule **b**: MAIN = L2 switches. L3 52.0 (A hurts: sink 0.75, chunk 0.11), L4
collapsed. Recovery at 2 ep: the world term helps on P2 (+4.8 vs M0_tempo), not on P3 / P4; L3 no different from the
clock models. Therefore:
1. **Start Phase 2 now (Chain 7 ep, ws6 × 100 only)** with the L2 switch block copied into `ksp10_chain.yaml`
   (`mem_split: pooled, events: off, u_pe: off, dup_norm: on, rope: task, prompt_pe: none, query_world_token: on,
   query_coord_token: on, prompt_self_layers: 0, bias: off`); nothing else changes. Combination (`ksp10_combination`,
   same block, 13 ep) on the next 6-GPU set, after its Stage 0 exists.
2. Put the full L2 row into `results/K10_P1_ladder.md` (clean / pause_long / speed_0.5 / first / success|first / step
   ratio / world_size / batch) + its sink / chunk attention mass on 50 clean trials (as the calibration table) + **P2**
   (500) for L2. Then L2's P4 / P3 only if eval GPUs are idle.
3. **Cancel 1b.3** (L3 → 4 epochs). H_rope and L1: low priority (run only on otherwise idle 6-GPU sets; L1 answers
   "does A hurt even with the slots").
4. **E_full is rebased on L2** (`ksp10_E_full` / `ksp10_E_pooled` now = L2 + `coord_scheme: ego_world`; pull ≥ the
   commit "v10.1: E_full rebased on L2"). 1b.4 continues unchanged in order (tests → G-a(η) → smoke → 2 ep) but the
   judgement is against **L2**: clean ≥ 59.2 (L2 − 2), pause_long / speed_0.5 within 3 of clean, **P2 ≥ L2's P2 − 2**;
   P4 reported, not judged. Pass → E_full replaces L2 for the Combination run and the real-robot line; fail → L2 stays
   the main line everywhere and E goes to the real-robot line only.
   **G-a(η) gate semantics (Fable 2026-10-17 21:40 PDT, after the first run: (a) PASS, (b)/(c) FAIL on the per-demo max,
   (d) PASS 0.806 / pooled 0.877):** the GATE is (d) (cross-demo projection = the live use); (a)–(c) are stability
   diagnostics. The first run's (b)/(c) statistic (per-demo max) is dominated by plateau-EDGE chunks whose plateau
   membership moves by ±1 chunk when the HSMM re-segments the augmented prompt (the world layer's own jitter, shared
   with `coord_scheme: world`); the median over all compared chunks was 0.021 (speed_0.5) / 0.000 (speed_2). The tool
   (≥ this commit) now reports interior vs edge chunks and decides (b)/(c) on the interior p90 (≤ 0.05 / ≤ 0.1), prints
   PASS WITH NOTES when (d) passes but (b)/(c) fail, and names the failing items. **Do now (1 GPU, ~20 min each):**
   rerun `k10_eta_check.py` with the updated tool for `ksp10_E_full` AND `ksp10_E_pooled` → both reports into
   `results/K10_P1b_eta_check.md` (two sections). Then the 2-ep E run uses the metric with the better (d) and
   interior-(c) numbers (pooled unless task_weighted wins both); E_full's smoke result stays valid for E_pooled (same
   code path). No training before the rerun lands, but no 6-GPU set is needed for it.
5. A-ablations on the L2 base, 2 ep each, Chain, ONLY on idle 6-GPU sets after items 1 and 4 are running, in this
   order: `L2 + events: on`; `L2 + mem_split: paired`; `L2 + u_pe: on` (one switch each; configs = a copy of
   `ksp10_L2_B_pooled.yaml` with that switch flipped, names `ksp10_L2a_events` / `ksp10_L2a_paired` / `ksp10_L2a_upe`).
   Clean + attention mass each → `results/K10_P1c_A_ablation.md`. The question: which part of A makes the memory
   unreadable (sink mass ↑, chunk mass ↓).
6. Recovery reporting from now on: P2 is the headline recovery condition; P3 / P4 are reported as they are.
7. **η simplification sweep (1 GPU, ≈ 1.5 h, after the η rerun; Fable 2026-10-18 00:50 PDT):** `k10_eta_check.py --config
   ksp10_E_pooled --simplify-rel 0,0.1,0.2,0.3,0.5 …` → `OUT/simplify_sweep.md` (one row per value: (b)/(c) interior
   p90 + median, (d)). Diagnostic only: the running E_pooled keeps `ego_simplify_rel 0`; the smallest value whose (b)/(c)
   interior p90 pass without lowering (d) becomes the next E configs' value — only if E_pooled's pause_long / speed_0.5
   evaluation drops by > 3 vs its clean (otherwise record and move on).
GPU priority: item 1 > item 4 (1 GPU for G-a(η) / smoke, then one 6-GPU set) > item 2 evals > item 7 > item 5 > item 3.

### Phase 1d — two gates on the BASELINES, eval only (Fable 2026-10-18 03:00 PDT; PI-approved). Pre-empts items 5 and 7 of Phase 1c
Purpose: before the method is touched again, measure on **BPP R1@256 and M0_tempo** (the paper's references) whether the two
failure modes the paper wants to fix exist in LIBERO-Gen at all. **No training, no method change, no new configs.** The running
Chain 7 ep (0414 g0–5) and E_pooled (1010 g0–5) are not touched; Phase 1d uses idle GPUs only (1012, the A100 box, 0414/1010
leftovers). When they finish, their evals (Phase 1c items 1 and 4) keep priority over Phase 1d cells.

Models and checkpoints for every Phase 1d cell: **BPP R1@256 Chain epoch-7 EMA** (`k9_bppr1_256_chain`, 81.8; policy kind and
flags exactly as the K9 P2d `summary_k9_eval_bppr1_256_ep7_chain_clean50.json` run) and **M0_tempo Chain epoch-7 EMA**
(`k9_m0tempo_chain`, 79.4; as `summary_k9_eval_m0tempo_ep7_chain_clean50.json`). Their epoch-2 EMA checkpoints are optional
extra rows (only on otherwise idle GPUs). Held-out Chain, `--seed 2 --n-inits 50` (the SAME 500 inits as the clean references),
so every comparison below is **paired per (task, init)** with `tools/ksp/eval_analyze.py compare` (task-stratified bootstrap,
10 000 resamples, as E0), plus `taxonomy`, and the first-sub-task / success-given-first split (the K9 P2d / gate-b readout).
Reference cells = the existing epoch-7 clean evals of the two models (do not rerun them).

**D1 — redundant prompts that are NOT time warps (`results/K10_P1d_redundancy.md`).**
Question: does BPP + tempo augmentation (M0_tempo) still break when the prompt contains physically executed hesitation,
detours or re-grasps? (E0 already says `retry` does not hurt BPP; `pause_long` / `speed_0.5` are fixed by augmentation.)
1. Generator (`tools/liberogen/README.md`, run as written): tests → PILOT (1 task × 2 demos × type) → audit + the eval smoke.
   **Authorised addition (tools/ code, Fable's decision, not a method change):** a type `none` = the same generator subclass
   with ALL injections off (no holds, no hesitation, no detour, speed factor 1.0 everywhere, no regrasp; prefix untouched).
   It is the matched clean control: it tells us whether any drop comes from the redundancy or merely from our generator's
   demos differing from the task's original demos. If adding it needs more than ~1 h of tools work, run the six types first
   and add `none` afterwards. Decision after the pilot (**do not wait for Fable**): if ≥ 10 of the 12 (14 with `none`) pilot
   demos are `complete=true`, no "ambiguous move_to_pose" lines, and the eval smoke runs → go straight to FULL for every type
   that produced complete demos (10 tasks × 10 demos per type; `regrasp` may end with fewer — record `complete=false`
   counts). A type that fails systematically in the pilot is reported as a `results/K10_P1d_issue_<type>.md` and skipped;
   the others continue. Then `render256.py` (256 + masks + robot-invisible), `make_manifests.py`, `redundancy_audit.py`
   (→ `$GEN/audit.md`: steps / chunks / static fraction / path ratio per type vs the clean held-out demos).
2. Evals: for each type ∈ {none, pause, hesitate, detour, speed, regrasp, mixed} × model ∈ {BPP@256 ep7, M0_tempo ep7}:
   one `eval_run.py` call per type with that type's 10 manifests (`--split train` — the redundant episodes carry role
   `train`; add `--prompt-roles train` if the runner needs it), `--image-root $GEN=$GEN256`, `--log-attention` when the
   policy kind supports it, 500 episodes, `--label d1_<type>` → `$AUD/k10_P1d/d1/<model>/<type>`. 14 cells; order:
   `detour`, `regrasp`, `hesitate`, `mixed`, `none`, `pause`, `speed` (the three novel types first; `pause` / `speed` are the
   bridge to E0 and may run last). With 10 prompts per task each prompt is used by 5 inits (`init % slots % n_prompts`);
   record the prompt → init mapping in the report.
3. Read-out per cell: success + 95 % CI, paired Δ vs the model's own clean reference, Δ vs its `none` cell, taxonomy, first /
   second-step split (the injections live in the second sub-task; `pause` / `speed` / `mixed` also warp the prefix), and —
   if `plan.json` + the manifests let you mark the injected chunks (steps → 20-step chunks) — the attention mass on injected
   chunks vs their uniform share, exactly as E0 §4 (`k7/e0att.py`); otherwise write "inserted mass: not derivable" and move on.
4. **Gate D1 (judge on M0_tempo ep7; BPP@256 is the second row):** PASS if any of {hesitate, detour, regrasp, mixed} costs
   M0_tempo ≥ 10 points vs its clean reference with the CI excluding 0 AND the `none` cell is within 3 points of clean (so the
   cost is the redundancy, not the generator). FAIL if every one of the four types costs < 5 points. In between → report the
   numbers and the taxonomy; Fable decides. Post the first finished cell's numbers immediately, do not wait for all 14.

**D2 — spatial mismatch between the prompt's object layout and the rollout's (`results/K10_P1d_spatial.md`).**
Question: BPP conditions on a prompt recorded at a DIFFERENT object configuration (its §5 protocol). Does its success fall
when the prompt's layout is farther from the rollout's — i.e. is it copying the prompt's trajectory instead of grounding
on the current objects? Three parts, cheapest first.
- **D2a (CPU only, start now):** object-state sidecar for the held-out prompt demos: `tools/ksp7/gen_k8_world_sidecar.py
  --bpp-root $BPP_ROOT --manifest $CHAIN_TEST --roles test train --out $AUD/k10_P1d/prompt_sidecar` (frame 0 = the demo's
  initial object poses; the sidecar is analysis only, never a policy input). Rollout initial object poses: the 50 init states
  of each held-out task (`init_files`, the K9 inits) restored once in the KSP9 env (`InstrumentedControlEnv` rows[0]
  `obj_pos`), or read from the trial logs if a run already stores them. For every trial of the two epoch-7 clean evals
  (trial json has `task_uid`, `init_index`, `prompt_episode_uid`) compute the layout distance between the prompt's initial
  layout and the rollout's initial layout over the task's movable objects (the `movable` list `relocation_plan` uses):
  `d_max` = max over objects of the planar displacement, `d_mean`, and separately `d_ee` = the initial end-effector position
  difference. Report the distribution of `d_max` (median, p90 per task) and success by within-task tertile of `d_max`
  (near / mid / far), pooled with the task-stratified bootstrap, for both models. If p90(d_max) < 2 cm for most tasks, say
  so (then D2a has no power and D2b / D2c decide).
- **D2b (prompt selection, the clean test — same rollouts, only the prompt changes):** add an eval option
  `--prompt-assignment <json>` ({task_uid: {init_index: prompt_episode_uid}}) in `eval_run.py` / `libero_rollout.py`
  (eval-runner plumbing under the change policy; the default path must stay bit-identical: test). Build two assignments
  from the D2a distances: `nearest` (for each init the pool prompt with the smallest d_max) and `farthest`. Pool = the
  held-out task's test-role episodes; if a task's pool spread max−min of d_max is < 2 cm, use the train-role episodes of the
  held-out task as the pool as well (they are held-out demos, never trained on) and record the pool size and spread per
  task. Cells: {nearest, farthest} × {BPP@256 ep7, M0_tempo ep7}, 500 episodes each, `--label d2b_<which>` →
  `$AUD/k10_P1d/d2b/<model>/<which>`; read-out as D1 item 3 (taxonomy and the first / second-step split matter most:
  grasp failures and place inaccuracy are the expected signatures of copying).
- **D2c (relocation stress curve, confounded with coverage — report, do not gate on it):** `--relocation
  --relocation-param distance_m=<d>` with d ∈ {0.03, 0.05, 0.08} for both models, 500 episodes each, `--label d2c_<d>` →
  `$AUD/k10_P1d/d2c/<model>/<d>` (every movable task object is shifted at reset; the prompt still shows the original
  layout, and the rollout state also leaves the training distribution — hence confounded). Report success, first / second
  step, taxonomy, and `applied` counts from the `relocation` record.
- **Gate D2:** PASS if `farthest − nearest` ≤ −10 points with the CI excluding 0 for either model (D2b), or if D2a's
  far-tertile − near-tertile ≤ −10 for either model. FAIL if D2b's |farthest − nearest| < 4 for both models AND D2a is flat.
  In between → report; Fable decides. D2c is descriptive (the slope per cm and where the first sub-task starts failing).

**Order and GPUs.** D1 item 1 (generation, 6 EGL workers on idle GPUs) and D2a (CPU) start first; D2b plumbing while the
generator runs; D1 evals as soon as a type is rendered + manifested; D2b and D2c evals on remaining idle GPUs. Expected
load: 14 (D1) + 4 (D2b) + 6 (D2c) = 24 cells × 500 episodes; nothing is trained. Phase 1c items 5 (A-ablations) and 7
(η sweep) are parked until Phase 1d's cells are launched. Reporting: post each gate's headline table as soon as its cells
finish; the two report files hold the full tables, the commands, the GPU sets and the prompt / init mappings. Start the
status reply with the state of the Chain 7 ep and E_pooled runs (epoch, ETA, any issue files).

### Phase 1e — KSP v11 (key-state dual-anchor; Fable 2026-10-18 PDT, PI-approved 09:37). Pre-empts Phase 1c items 3, 5, 7; Phase 1d keeps running
**Trigger**: this section's commit on `cvpr27-v10` (message starts with `runbook Phase 1e`). Pull `cvpr27-v10` at or after it;
make a fresh worktree. Read: `design/v11_spec.md` (all), `worklog/2026-10-18_opus_ksp11.md` (A, B, C sections: FABLE-REVIEW
list, run commands), the ksp11 command appendix at the end of this file. Code: `implementation/ksp11/`, `tools/ksp11/`.
**None of the ksp11 torch code has run anywhere yet** — Phase 0 is its first execution; expect engineering bugs
(change policy as before: `ksp11 fix (engineering): …`, issue files `results/K11_P0_issue_<name>.md`). ksp9 / ksp10 /
upstream stay untouched; `implementation/ksp11/` method files (`matcher.py`, `policy.py`, `keyframes.py` semantics,
`config.py` defaults, `spatial.py` normalisation) are Fable's — the grey-zone rule applies (`# EXEC-FIX`, separate commit).
**Follow-up commit `ksp11: tools C2` has landed** (`tools/ksp11/checks/k11_regression.py`, `tools/ksp11/k11_gate_b.py`,
`implementation/ksp11/tests/test_configs.py`, worklog section C2 with the exact commands): Phase 0 can run in full. Known
tool bug (not fixed, frozen tool): `tools/ksp10/k10_gate_b.py:46` `summary()` raises KeyError on a per-task entry `{'trials': 0}`
(a task with no applicable trial under a transform); `k11_gate_b.py` works around it — if you need k10_gate_b on such an
eval, `if 'mean' in v` is the one-line EXEC-FIX.

**Weights (before Phase 0).** `KSP11_SPATIAL_WEIGHTS` = the local DINOv3 timm file
(`/data/guanchenhao/ts_bpp/weights/vit_base_patch16_dinov3.lvd1689m/model.safetensors`, relayed by the PI). Decision
rules: (a) if the DINOv3 file has not arrived when Phase 0 is ready to start, fetch `timm/vit_base_patch14_dinov2.lvd142m`
(Apache-2.0, ungated) over the local uplink, place it under `weights/vit_base_patch14_dinov2.lvd142m/`, and run EVERYTHING
below with `spatial_backbone: dinov2_b14, spatial_input: 196` (= the `ksp11_dinov2.yaml` switches applied to each config
by launch override; record it in every resolved config and report) until DINOv3 lands; (b) if the installed timm lacks
`vit_base_patch16_dinov3` (needs ≥ 1.0.20), do NOT upgrade timm in the shared env — run on dinov2_b14 and report the
timm version; (c) **the 7-ep main run uses whichever backbone is in place when it starts** and the other becomes a
2-ep ablation later — do not hold the main run for the weights. Write `results/K11_P0_weights.md`: timm version per
machine, which file loaded, 196 tokens confirmed, prefix count (DINOv3: 1 CLS + 4 registers).

**Phase 0 — tests, regressions, smoke (1 GPU, ≤ 3 h).**
1. `pytest -q implementation/ksp11/tests` (CPU parts + `test_ksp11_server.py` with `KSP11_SPATIAL_WEIGHTS` set so the
   real-backbone test runs) and `implementation/ksp10/tests`, `ksp9/tests` (unchanged, must still pass).
2. `tools/ksp11/checks/k11_regression.py` (both checks): `ksp11_l2_regression` — v11 (`ksp11_chain`, slow on, fresh init,
   seed 0) vs `ksp10_L2_B_pooled` from the same Stage 0 init on fixed batches: the first `cond_layout()['l2']` dims equal
   (bf16 2e-2 / fp32 1e-6), the rest exactly 0, loss equal after the U-Net cond-column copy; `ksp11_bpp_regression`
   (all switches off) vs BPP R1. **Either failing = STOP** (method-equivalence bug: issue file; Fable / Opus fix).
   One accepted exception (Fable, worklog C2 spec question 4): the v11 U-Net cond Linear layers have 14·D extra zero
   columns, which can change the fp32 GEMM accumulation order — if in fp32 ONLY `loss_rel_diff` exceeds 1e-6 while the
   cond's L2 dims pass at 1e-6, the slow + explicit dims are exactly 0, the RNG stream is equal and bf16 passes, re-run
   with `--tol-fp32 1e-5` and report both numbers; that is not a STOP. Everything else failing is.
3. 5-step smoke of `ksp11_chain` on 1 GPU (`--smoke-steps 5`, `--init-checkpoint $S0_CHAIN`): `warm_start.json`
   (new_keys: ksp10 / ksp11_slow / ksp11_spatial > 0; reshaped_reinitialised = U-Net cond tensors only; spatial_backbone
   weights_loaded true; cond_layout), train log rows (`ksp11_C`, `ksp11_C_wrist`, `ksp11_tokens`, `ksp11_budget`,
   `ksp11_n_transit`, `ksp11_g_*`, `ksp11_kappa_*`, `ksp11_a_1/a_2` = 0 at step 1, `ksp11_t_phi / t_matcher / t_readout`),
   loss finite, peak memory. Step time vs L2 on the same card (target ≤ 1.35× BPP; > 1.6× = engineering flag, report).
4. Eval plumbing (one task, 2 inits, `--policy-kind ksp11 --log-attention`, the smoke checkpoint): trial json carries
   `ksp11_summary`, npz carries `ksp11_*` keys; `--prompt-transform pause_long` once (attach_keyframes under a transform).
Report `results/K11_P0_phase0.md` (fixes table, EXEC-FIX table, numbers). Then Phase 1 and Phase 2 start **together**.

**Phase 1 — the full-module screen the PI asked for (first free 6-GPU set; ws6 × 100 only; ≈ 4 h + evals).**
`ksp11_chain` (slow on, all defaults), 2 epochs of the official 7-ep schedule, init = v92c Chain Stage 0, exactly the
ladder's launch. Epoch-2 EMA → held-out Chain, 500 episodes each: **clean, P2 (8 cm), pause_long**, and **D2b farthest**
+ **D2b nearest** when the Phase 1d assignment JSONs exist (else skip, say so). `k11_gate_b.py run --name V11` → row
with the slow-path statistics; references (2 ep Chain): L2 61.2 / P2 20.6 / pause 61.0, M0_tempo 60.0 / 18.6, BPP@256
57.6 / 17.6. Full-schedule bars (K10_P1d_spatial.md, K11_P0_comb_baseline.md): Chain 7 ep BPP@256 81.8 / M0_tempo 79.4 /
L2 81.6 (P2 22.2); Combination 13 ep BPP@256 61.4 / M0_tempo 73.0 / L2 66.4 (epoch 2: 32.6 / 36.2 / 46.6).
From the train log: a_1 / a_2 over steps, g by kind (event kinds vs `random`), κ by kind, attention mass by kind, budget
fraction, step time. Report `results/K11_P1_screen.md` **as soon as clean is in** (the other cells follow).
Reading (for the report, not a stop rule): clean ≥ 59.2 and P2 ≥ 23 → the slow path is being used and helps; clean in
[55.2, 59.2) → neutral at 2 ep (judge by the gates: if tanh(a_1), tanh(a_2) are still ≈ 0 the path has not switched on);
clean < 55.2 → see Phase 2's stop rule.

**Phase 2 — main runs (start the moment Phase 0 passes; do NOT wait for the Phase 1 evals).**
1. `ksp11_chain` **7 epochs**, ws6 × 100, next free 6-GPU set, checkpoint selection by `unseen_test_mean_score` (BPP
   protocol). **Stop rule**: if the Phase 1 epoch-2 clean comes in < 55.2 (L2 − 6) AND both gates are > 0.2 in
   magnitude (the path switched on and hurt), stop this run and report; otherwise let it finish. Eval the selected
   checkpoint: clean, P2, pause_long, speed_0.5, D2b nearest / farthest, relocation 0.05 → `results/K11_P2_main.md`
   with L2 7 ep / BPP@256 / M0_tempo rows (Chain bars 81.6 / 81.8 / 79.4; the paper's bar is the best of the three).
   Also evaluate the epoch-2 EMA of this run on clean (= a second sample of the Phase 1 screen; report both).
2. `ksp11_combination` 13 ep on the following 6-GPU set (the Combination Stage 0 `k9_s0v92c_comb` and the baselines
   exist: K11_P0_comb_baseline.md); evals on held-out Combination at the epoch-2 EMA (clean) and the epoch-13 EMA (clean,
   P2, relocation 0.05) → `results/K11_P2_comb.md` with the BPP@256 61.4 / M0_tempo 73.0 / L2 66.4 rows. **The bar on
   Combination is M0_tempo 73.0**, not BPP. Base question (Fable, after K11_P0_comb_baseline): the fast path L2 is level
   with BPP@256 at 7 ep on Chain and 6.6 below M0_tempo on Combination; Phase 1 / 2 run as planned on the L2 base (the
   code is L2-based, P7); any M0_tempo-base variant is a Fable decision after the 2-ep screen — do not start one yourself.
3. World-view protocol (PI decision: non-privileged is the main protocol): the Stage 0 in use was fitted on the
   robot-invisible render. Step 1 = evaluate the Phase 2 checkpoints additionally with `world_image: masked_plate`
   (`--ksp9-plate-dilate-px 7`, online per-env plate) on clean + P2. There is no eval-time switch for this yet (the view is
   read from the checkpoint's `ksp9_cfg`): add `--ksp9-world-image {invisible,masked_plate}` to `tools/ksp/eval_run.py`
   (after `load_policy`: set `policy.obs_encoder.ksp9_cfg['world_image']`, record the override in `run.json`; the prompt-side
   key swap to `agentview_plate_256` and the online plate then apply as for a plate-trained checkpoint) — a tools change,
   separate `EXEC-FIX` commit, CPU test for the flag. If the swap costs ≤ 3 points, the plate numbers
   are reported as the main protocol; if more, open `ksp11_chain_plate` (needs the plate Stage 0 `ksp9_stage0_plate`;
   run it if absent, 20 min) as a 7-ep run on the next free set.

4. **Relational relocation on Combination (spec §4.2; the spatial main figure next to the D2c curve; eval only; implement
   during the Phase 1 training wait, CPU tests first).** `--relocation --relocation-param mode=relational` (default mode
   `independent` = today's behaviour, every number unchanged): the movable set is the stage-1 grasp target **plus its
   landmark**, both shifted by the SAME displacement (one shared candidate list; the first candidate collision-free for
   both and in bounds; if none, record `applied: false, reason`); every other object stays (the distractor bowl keeps
   the demonstrated grasp location). Landmark = the object named after the first `on_the / next_to_the / in_the`
   of the task name, mapped to the env object (`plate_1`, `cookie_box_1`, `ramekin_1`, a second bowl); a fixture
   (`flat_stove_1`, `wooden_cabinet_1`) or `table_center` → no landmark → the grasp target moves alone (say so per
   task in the report; 6 of the 10 held-out Combination tasks have a movable landmark). Record the landmark, the
   displacement and both objects' before / after positions in the `relocation` trial record. Implement as an additive
   option (`relocation_plan(..., groups=...)` in `ksp9/eval.py` or a new `ksp11/relocation.py` called from the same
   reset hook — additive, default path byte-identical, CPU test for the plan with a fake spec), separate commit
   `eval (relational relocation): …`. Cells: d ∈ {0.03, 0.05, 0.08} × {v11 Combination main, L2 13 ep, M0_tempo 13 ep,
   BPP@256 13 ep} on held-out Combination, 500 each, `--label rel_<d>` → `results/K11_P2_relational.md`: success,
   first sub-task, **wrong_object / wrong_place counts** (the trajectory-copying signature), per task, paired vs the
   independent-mode cell of the same d where it exists.

**Phase 3 — spare GPUs, in this priority (each 2 ep, ws6 × 100, clean + P2; one 6-GPU set ≈ 4 h):**
1. `ksp11_gate_one` (P7 necessity), 2. `ksp11_no_explicit`, 3. `ksp11_synthicl` (the SynthICL-style control),
4. `ksp11_no_footprint`, 5. `ksp11_no_wrist`, 6. `ksp11_m3`, 7. the other backbone (`ksp11_dinov2` or DINOv3, whichever
is not the main). Report `results/K11_P3_ablations.md` (one row per run, the V11 and L2 rows repeated).
Eval-only cells on idle GPUs: (i) the C3 relocation curve for the v11 main checkpoint, 0.03 and 0.08 (0.05 is in
Phase 2) → the D2c table of K10_P1d_spatial.md gains a v11 column; (ii) D1 `pause` and `mixed` only (the two types that
hurt BPP@256: −13.0 / −20.0; M0_tempo is not hurt — K10_P1d_redundancy.md) for **L2 7 ep and the v11 main checkpoint**
(ksp11 evals of the liberogen prompts go through `attach_keyframes` automatically; `--split train`); the other D1 types
and D2a/b are not worth GPU time on v11 (D2b is flat for every model).

**CPU diagnosis while the GPUs train (any time, ≤ 2 h; Fable needs it for the base decision).** The L2 Combination
evals (`k10_comb` epoch-2 and epoch-13 EMA, clean, `--log-attention`) carry the ksp10 trace (`ksp10_summary`: p_t path,
static fraction, attention mass by entry type; npz `ksp10_p_t / ksp10_static / ksp10_K`). Per task and per epoch
report: mean static fraction, p_t monotonicity (fraction of control steps where p_t decreases by > 0.5), final p_t vs K,
attention mass sink / chunk, and the success rate; then contrast the two tasks whose L2 success falls from epoch 2 to 13
(`…next_to_the_cookie_box…in_the_black_bowl_next_to_the_ramekin` 46 → 38, `…on_the_plate…in_the_black_bowl_on_the_
table_center` 46 → 28; both have two identical bowls) with the tasks that improve. Question: does the world-coordinate
input (p_t) behave differently on the two-bowl tasks (non-monotone / stuck p_t, higher static fraction), and does that
worsen from epoch 2 to 13? → `results/K11_P0_comb_diag.md` (tables + a 5-line reading, no diagnosis beyond the numbers).

**Fable decision 2026-10-19 08:45 PDT on `K11_P1_screen_zw.md` (zero-weight screen: clean 52.6, g → 0).**
1. **STOP the 7-ep zero-weight main run now** (keep every checkpoint, log and eval). Diagnosis: the explicit correspondence
   never formed — κ sits at the uniform floor (1 / 49 = 0.020 under the 7 × 7 budget pooling; 0.040 ≈ 2× floor at init in
   the tanh run, 0.020 exactly after zero-weight training), i.e. the dual-softmax matrix is uniform before and after
   training; the slow slots are therefore noise, and the network silenced them through the only absolute-level path the
   gate has (g is an input feature of MLP_r; the attention bias is shift-invariant, so g → 0 for every kind costs nothing
   there). The run is an L2-at-ws8 with noise added; continuing it answers nothing. The stop rule's "gates > 0.2" clause is
   void under zero_weight — ignore it from now on; the clean threshold for ws8 screens is the ws8 tanh run (55.2).
2. **Protocol.** ws8 × 100 stays for 2-ep screens (reference row = the ws8 tanh run: clean 55.2 / P2 17.2 / pause 55.6 /
   D2b 56.0 / 59.6). Every 7-ep / 13-ep main run and everything compared to the full-schedule bars runs at **ws6 × 100**.
3. **D3 — frozen-correspondence diagnostic (1 GPU ≤ 2 h + CPU plots; decides the v11.1 design; it is also the first
   batch of the paper's "where" visualisations, keep the PNGs).** Question: does a dual softmax on the FROZEN DINOv3
   patch features (no W_in, no matcher, no PE / type terms) already localise the manipulated object, when the key-frame
   side is weighted by the world footprint ω? Data: 3 held-out Chain tasks (`put_the_bowl_on_the_plate…`,
   `put_the_wine_bottle_on_the_rack…`, `turn_on_the_stove…`) × 2 prompt demos each (held-out manifests, role test).
   Key frames: the prompt's grasp and release native frames (the `ksp11_kf` block built by `ksp11.eval.attach_keyframes`)
   and the transit_start / transit_end 1 Hz frames of the first transition; ω = softmax(α·F̂) with α = 2 from the world
   layer (`comp['kf']['F']` of the compiled prompt), plus the uniform ω as control. Current frames: (a) frames of a
   DIFFERENT demo of the same task at its steps 0, grasp − 20, grasp (the replay buffer; the object sits 1–4 cm away);
   (b) if the V11zw / V11 eval trials stored agentview frames (or via a 4-trial `--n-inits 2` rollout with the recorder
   dumping `agentview_rgb` at control steps 0, 40, 80, 120), the rollout's current frames — including the D2c 0.05 cells if
   they exist (objects moved 5 cm). Compute, for τ ∈ {0.1, 0.05, 0.02} and both ω: P = softmax_u · softmax_v on
   L2-normalised frozen features (14 × 14 both sides, no pooling), the ω-weighted current marginal q_u = Σ_v P_uv ω_v,
   κ = Σ_u q_u (floor 1 / 196 = 0.0051), the argmax patch of q and its entropy. Report per (task, kind, τ, ω): κ, and
   whether the argmax lies on the manipulated object (first by eye: save `key frame with ω overlay | current frame with
   q heat-map + argmax` PNGs to `$AUD/k11_D3/`; second, if ≤ 1 h extra, by projecting the object sidecar position with
   the agentview camera matrix — robosuite `get_camera_transform_matrix` — and reporting the patch distance). Repeat the
   same on the zero-weight checkpoint's MATCHER outputs (Qp / keys final, the learned path) for the same frames: κ and the
   heat-maps, to show the collapse. Results `results/K11_D3_correspondence.md` (table + 6 example figures inline).
   Fable's reading rule: frozen κ ≥ 0.25 at some τ with the argmax on the object in ≥ 2/3 of the cases → v11.1 =
   frozen correspondence (see item 4); otherwise an auxiliary correspondence loss with training-time object labels.
4. **v11.1 (Fable / Opus, after D3; expected within hours — do not implement the method change yourself):** the explicit
   readout runs the dual softmax on the frozen DINOv3 features with a fixed τ from D3 and full 14 × 14 resolution for the
   explicit kinds; g leaves MLP_r's inputs (it keeps the attention bias and the slot selection); the matcher stays only in
   front of the Perceiver. Then a 2-ep ws8 screen vs 55.2, then ws6 7 ep.
5. **Free GPUs meanwhile:** the Phase 2 items 3–4 plumbing (eval-time `--ksp9-world-image`, relational relocation) and the
   CPU diagnosis of the L2 Combination traces; no new v11 training.

**Fable 2026-10-19 10:05 PDT on `K11_D3_correspondence.md` — D3 did not test the mechanism; D3′ + label generation.**
D3's ω was uniform for grasp / release (the footprint code gives footprints only to the transit kinds, and its 0.1 floor
leaves 196 background patches dominant even there), so D3 measured whole-image-to-whole-image matching — the mass on the
cheese box / stove is expected. Two items now, in parallel; both are tools / data work (yours), the method code follows
from Fable / Opus (spec §2.9 revised).
1. **D3′ (1 GPU, ≤ 2 h; same frames and dumps as D3).** Recompute with: (a) **footprints**: from the compiled prompt's
   world patch features, D_i = |Ep_{i+1} − Ep_i| (14 × 14); for a transit run s..e: F_early = D_{s−1} + D_s, F_late = D_{e−1}
   + D_e; grasp → F_early of the first run starting after the grasp step; release → F_late of the last run ending before
   the release step; transit_start → F_early, transit_end → F_late; NO floor; F̂ = F / max; ω = softmax(α F̂) with α ∈ {4, 8}
   and the hard mask ω ∝ 1[F̂ ≥ 0.25]; (b) **key-frame image** = the robot-invisible world render at the key step
   (`obs/agentview_world_256` at the native step for grasp / release; the chunk's world image for transit kinds) vs the
   raw one (D3's); (c) **resolution** 224 (14 × 14) and 448 (28 × 28; DINOv3 handles it — set the backbone's input size /
   dynamic image size; footprint upsampled ×2 nearest); (d) τ ∈ {0.05, 0.02}; (e) **wrist view**: grasp / release wrist
   key frames (raw) vs the rollout's current wrist frames at calls 2, 5, 8, 12 with uniform ω, 224 and 448. Report κ, H and
   — now required — the **projection metric**: the manipulated object's sidecar position (the object nearest the EE at the
   key step; for transit kinds the object that moves in the run) projected with the agentview camera matrix
   (`robosuite.utils.camera_utils.get_camera_transform_matrix`, 256 px, then the BPP crop / flip to 224) → patch u*; report
   P(argmax within 1 patch of u*), mean patch distance, and q_{u*}/κ, per (view, kind, α / mask, key view, res, τ); plus 8
   figures (key frame with ω | current frame with q + argmax + u* marked). Reading rule: agentview argmax within 1 patch of u*
   in ≥ 2/3 of the cases at some setting → `corr: frozen` is viable (report the setting); else the adapter + auxiliary loss
   (`corr: learned_aux`) is the main line — in both cases the method code is being written now; D3′ only picks the switches.
   → `results/K11_D3b_correspondence.md`.
2. **Label generation for the auxiliary correspondence loss (CPU / EGL, start now; ≈ hours; needed by the v11.1 screen).**
   For every TRAINING demo of the Chain low-data plan (311 tasks × 20) and the held-out prompt demos: a sidecar with, per
   step, the 3D positions of every movable object (replay `states`, as `tools/ksp7/gen_k8_world_sidecar.py`), the EE
   position, and the agentview projection of every object: pixel (u, v) in the canonical 256 render frame **in the
   upright orientation the model sees** (apply the same vertical flip the dataset applies to `agentview_rgb`; u = column,
   v = row, float, origin top-left) + a visibility flag (inside the image). Store ALSO the 2D projection in the wrist
   camera when the per-step wrist camera matrix is available from the replayed sim (`robot0_eye_in_hand`), else omit. Camera matrix from robosuite for the task's agentview (constant per task; store it). Format:
   one HDF5 per manifest / one npz per demo keyed by episode uid, `obj_names (n_obj)`, `obj_pos (T, n_obj, 3)`, `obj_px (T, n_obj,
   2)`, `ee_pos (T, 3)`, `camera (4, 4) + intrinsics`. Document the exact file layout in `results/K11_labels.md` with a 5-demo
   sanity figure (projected points drawn on the frames). Combination plan after Chain. Fable's data agent will read this
   layout; do not change it once published.
3. GPUs otherwise idle until the v11.1 code lands (ETA tonight PDT); Phase 2 items 3–4 plumbing can continue.

**Reporting.** Post each gate / headline table the moment its cells finish; results files hold the full tables,
commands, GPU sets and resolved configs. Start every status reply with: Chain 7 ep L2 result (when in), Phase 1d
progress (D1 cells done / D2a numbers), weights state, then Phase 1e.

### Phase 1f — KSP v11.1 (explicit correspondence rebuilt; Fable 2026-10-19 11:40 PDT, PI-approved). Supersedes Phase 1e's Phase 1–3
**Trigger**: this section's merge commit on `cvpr27-v10` (message starts with `runbook Phase 1f`). Read: `design/v11_spec.md`
§2.9, worklog sections `## D (v11.1)` and `## M (v11.1)` (contracts, FABLE-REVIEW lists, what needs a GPU), the two spec-question
lists. Code: `implementation/ksp11/` (new defaults: `corr: frozen`, `corr_input 448`, `corr_key_view world`, `corr_tau 0.05`,
`corr_alpha 8`, `matcher_init zero_residual`, `readout_gate_input off`, `gate_init zero_weight`), `tools/ksp11/labels.py`
(reader + `check` CLI for your `gen_k11_labels.py` output — it understands `index.json` + `ep/<sha1>.npz`), new config
`ksp11_chain_aux.yaml` (= `ksp11_chain` with `corr: learned_aux`; prepared with `--labels-root $LABELS`). None of the v11.1
torch code has run; expect engineering bugs (same change policy; method files are Fable's). **Checkpoints of the earlier
v11 runs can only be evaluated with `corr: learned` in their encoder config** (the strict load says so).
**Phase 0′ (1 GPU, ≤ 3 h).** (1) CPU + server tests (`KSP11_SPATIAL_WEIGHTS` = DINOv3; the 448 real-backbone test), ksp10 /
ksp9 tests unchanged. (2) `k11_regression --check l2` on a fresh `ksp11_chain` (new defaults) vs the ksp10 twin — P7 must hold
exactly (zero U-Net columns), the slow dims are non-zero. (3) 5-step smoke at ws1: peak memory at 448 (two Φ passes per
prompt + two per step), step time vs the L2 twin (report the ratio; > 1.8× = engineering flag), `warm_start.json`, the train
log keys `ksp11_kappa_<kind>` (now expected ABOVE the floor 1/784 for the explicit kinds), `ksp11_H_<kind>`, `ksp11_g_<kind>`,
`corr_key_view_used` counts in the compiled info, `l_corr` = absent (no labels). (4) Eval plumbing (2 inits, `--log-attention`):
trial json `ksp11_summary` with kappa / H / m_hard by kind, `ksp11_kf.has_world` true. (5) When the label generation finishes:
`tools/ksp11/labels.py check --root $LABELS --from-run <a prepared Chain run> --roles train --strict` must pass; publish
`results/K11_labels.md` (layout + the sanity figure) if not yet; then a second 5-step smoke of `ksp11_chain_aux` with
`--labels-root $LABELS`: `corr_valid_frac` > 0.5, `l_corr` finite and falling over the 5 steps, memory. Report
`results/K11_P0b_phase0.md`.
**Screens (ws8 × 100, 2 ep, held-out Chain 500 / cell; reference row = V11 tanh ws8: clean 55.2 / P2 17.2 / pause 55.6 /
D2b 56.0 / 59.6; also report vs V11zw 52.6).**
- **Screen F** (first free 8-GPU set, right after Phase 0′ items 1–4): `ksp11_chain` (corr frozen). Evals clean, P2, pause_long,
  D2b farthest / nearest → `k11_gate_b.py run --name V111F` and `table` with the V11 / V11zw rows; slow-path statistics
  by kind: κ (vs floor), H, g event vs random, the m_hard spread; `results/K11_P1f_screen_F.md` as soon as clean is in.
- **Screen A** (the next free 8-GPU set, after Phase 0′ item 5): `ksp11_chain_aux` with `--labels-root $LABELS`. Same evals →
  `--name V111A`; plus the `l_corr` curve and `corr_valid_frac` from the train log → `results/K11_P1f_screen_A.md`.
- Reading (Fable decides; not a stop rule): a screen is "alive" if clean ≥ 57.2 (ws8 ref + 2) AND κ of the event kinds ≥ 3× the
  random kinds' κ; the better of F / A goes to ws6 × 7 ep (`ksp11_chain` / `ksp11_chain_aux`, `--init-checkpoint $S0_CHAIN`,
  labels for A) without waiting for Fable if it is alive by that rule; if neither is alive, stop and report (Fable).
**D3′** stays as specified (its τ / α / ω / key-view findings may change the defaults by a Fable commit before a screen
launches; never change the defaults yourself). If D3′ lands after a screen started, the screen continues.
**Free GPUs**: the Combination relational cells for BPP@256 / M0_tempo / L2 13 ep at d ∈ {0.03, 0.05, 0.08} (Phase 2 item 4,
the mode you implemented) → `results/K11_P2_relational_baselines.md`; the plate-view evals of L2 7 ep (Phase 2 item 3) with
your `--ksp9-world-image masked_plate` → `results/K11_P2_plate_L2.md`. Both are paper tables regardless of v11.1.

**Fable 2026-10-19 11:25 PDT (commit 748943d; the "12:40" stamp in its first version was a clock slip) on `K11_D3b_correspondence.md` + `K11_P0b_phase0.md`.** D3′ confirms the design (world key,
τ 0.05, α 8: grasp p_hit 0.53–0.61 at 224, chance 0.05) and rejects 448 → **default `corr_input` is now 224** (this commit;
config + every yaml; the 2.41× step time was the 448 cost). Actions: (1) **Screen F (448) on 1010 continues as the 448
ablation** (`--name V111F448`); (2) launch **Screen F224 = `ksp11_chain` with the new default on the free 0414 set now**
(`--name V111F`); (3) Screen A (`ksp11_chain_aux`, 224) on the first set that frees after the label `check` passes; (4) please
check why no `release` rows carry a u* in D3′ (the release label = nearest object to the EE at the release step; if the
object is "in the gripper" the nearest rule should still find it) and append the fix / finding to K11_D3b; (5) the spec's
"alive" rule and the ws6 × 7 ep hand-off stand for F224 / A, not for F448.

**Fable 2026-10-19 12:05 PDT on the D3b addendum (dc61cd1): v11.1b is coming — hold Screen A for it; stop F448.**
Your "release 1–2 chunks after the grasp" observation is real and the detector is at fault (zig-zag hysteresis with a
fixed 1 cm open threshold: a re-grip or a slip / rotation of the object in the fingers emits a spurious `release`, and if
the width stays up the REAL release is then missed). Together with it I am fixing a second, bigger semantic gap in the
explicit pathway: a `release` / `transit_end` candidate currently takes its key frame AT the release (object already at
the destination) and the aux target "the object's CURRENT pixel" — during the carry that trains object-following (the
object is in the gripper, known from proprioception) instead of locating the DESTINATION. Agent M2 is implementing
**v11.1b** on `cvpr27-v11` now (ETA ≈ 13:30 PDT, CPU-tested, then merged here as a TRIGGER): (i) `kf_event_rule: v11_1`
(open detection relative to the plateau the gripper closed from: `kf_grip_open_frac 0.5`, + a `kf_grip_min_dwell 10`
pair filter; `v11_0` = today's rule); (ii) `corr_dst_frame: run_start` — release / transit_end take the 1 Hz world frame
at the START of their footprint run (the destination region as it looks before the object arrives = what the policy sees
while carrying; footprint F_late unchanged); (iii) `corr_dst_target: next_rest` — the aux target of release / transit_end
= the object's pixel at its next rest after the current step (`tools/ksp11/labels.py DemoLabels.next_rest_step`; new batch
rows `ksp11_corr_px_dst / _vis_dst`). Grasp / transit_start are unchanged. Actions now:
1. **Stop Screen F448 on 1010** (keep its train log and the partial checkpoint; no evals; one line in K11_P1f_screen_F.md
   saying it was stopped for the v11.1b hand-off). The 448 ablation is not a 2026-11 priority (PI: full method first).
2. **Screen F224 continues** on 0414 (it is the frozen path with today's event rule / release semantics; its grasp /
   transit_start side is identical to v11.1b, so its clean / P2 / κ-by-kind reading stays informative). Report it as
   planned.
3. **Labels**: finish item 5's `check --strict` and `results/K11_labels.md`; do NOT launch Screen A with the current code.
4. While waiting: dump the gripper-width traces of the six D3′ held-out prompts (`gripper_states` → width, 20 Hz) with the
   detected events (onset, detected_at) to `$AUD/k11_D3b/width_traces/` (a png per demo + the npz), and say for trials 4 / 5
   whether the early opening is a full open (re-grip) or a partial rise (slip). This decides `kf_grip_open_frac` /
   `kf_grip_min_dwell` (defaults 0.5 / 10 until then).
5. **When v11.1b lands** (next TRIGGER here): pull; `pytest ksp11/tests`; `keyframes.event_rule_stats` over chain_train
   (events per demo under v11_0 vs v11_1: counts, how many demos changed, histogram of the dwell between consecutive
   onsets — one short table in `results/K11_P0c_events.md`); the `ksp11_chain_aux` 5-step smoke with `--labels-root`
   (`corr_valid_frac`, `corr_n_valid_dst` > 0, `l_corr` finite); then **Screen A on 1010** (`ksp11_chain_aux`, 224, ws8 × 100,
   2 ep; `--name V111A`). In parallel on one spare GPU: **D3″** = your `d3b_analyze.py` with `KF.corr_key_chunk(c, runs,
   'run_start')` for the release / transit_end key frame and the destination pixel (`next_rest_step`) as the target →
   the same p_hit / dist224 / κ table for the four kinds, v11.1 vs v11.1b semantics, appended to K11_D3b. If D3″ shows
   release / transit_end p_hit at run_start BELOW today's (0.23–0.30), say so at once; Screen A continues unless I stop it.
6. The alive rule (clean ≥ 57.2 AND κ events ≥ 3× random) and the ws6 × 7 ep hand-off stand for F224 / A.

**Fable 2026-10-19 12:50 PDT on 66d8899 (F448 stopped, F224 early reading, width traces, labels, relational baselines, plate).**
1. **Width traces: thank you — you were right the second time and I was wrong to call it a detector fault**: trials 4 / 5 are
   the real knob release of "turn on the stove" (a grasp with no carry). Consequence for v11.1b (M2 is amending it now, ETA ≈ 13:45 PDT):
   the event rule v11_1 stays only as a guard (it keeps all six real releases: rise ≥ 0.96, 34–114 steps after the close; your
   `event_rule_stats` over chain_train decides whether it changes anything at all), but the **footprint rule changes**: runs
   and gripper events do not always pair up — in trial 4 the knob grasp / release (chunks 2 / 3) were handed the bowl's runs —
   so native events now take their footprint from **their own hold** (grasp → release pair): grasp = the change rows inside
   the hold weighted toward its start, release = toward its end (`footprint_rule: v11_1b`, `footprint_tau_hold 2`); transit
   kinds keep F_early / F_late; the release / transit_end correspondence key frame = the hold's grasp chunk / the run's start
   (`corr_dst_frame: run_start`); the release / transit_end aux target = the object's next-rest pixel (`corr_dst_target:
   next_rest`). `v11_1` / `v11_0` stay reachable.
2. **Alive rule — the κ criterion was mis-specified by me, drop it.** κ = Σ_v ω_v · (Σ_u P_uv) is the ω-weighted *matchability*
   of the key patches, not localisation: an object patch is matched about as uniquely as an average patch, so κ_event ≈
   κ_random is expected and says nothing. Localisation is what H measures (events 0.50–0.59 vs random 0.92 = concentrated vs
   flat) and what D3′'s p_hit measured offline. **Alive = clean ≥ 57.2 AND H_event ≤ 0.7 · H_random (already true for F224).**
   For Screen A add the direct measure: eval with `--ksp11-labels $AUD/k11_labels/chain_heldout` and report p_hit (1 patch)
   by kind over the rollout steps (grasp / transit_start before the grasp, release / transit_end during the carry, against the
   destination pixel once v11.1b is in); the aux loss should lift grasp from D3′'s 0.37–0.43 to ≥ 0.7.
3. **g drifting down (0.119 → 0.110 for grasp) is the real signal and it is the same one as V11zw**: with frozen features the
   explicit coordinate is right only ≈ 40 % of the time (D3′), so for the diffusion head it is mostly noise and the gate learns
   to close. That is why Screen A (supervised precision) is the one that matters; F224 tells us the fast-path-at-ws8 number
   and the H / g dynamics only. Do not read a negative F224 as "the pathway is dead".
4. **Two additions to the Screen A (and, when 0414 frees, F224) evals** — both measure whether the head USES the explicit path:
   (a) relocation 3 cm and 5 cm on held-out Chain (`--relocation --relocation-param distance_m=0.03 / 0.05`, the D2c target-alone
   mode, same seed / inits as D2c) for the screen checkpoint AND for the V11 tanh ws8 epoch-2 EMA (`k11_chain`
   `epoch_0002_ema.ckpt` = the fast path at ws8) as its paired reference; (b) **a knockout eval**: please add an eval-only flag
   `--ksp11-knockout {none,Z,R,both}` to `tools/ksp/eval_run.py` → `KSP11Policy.read` (EXEC-FIX, additive: it zeroes the Z
   and / or R slot vectors before the concat, nothing else), and run clean with `R` knocked out on the screen checkpoint. If
   clean(knockout R) ≈ clean, the head ignores the explicit slots (then the next design step is on my side; I am preparing it).
5. **Plate renders**: yes — render `agentview_plate_256` for the 10 held-out Chain tasks with your replay loop (CPU, after the
   v11.1b smoke / Screen A launch; Combination held-out later the same way), re-run the two L2 cells, and keep
   `K11_P2_plate_L2.md` as the record of the fallback. Low priority relative to items 1–4.
6. Relational baselines: paper table, filed; the `…cookie_box → wooden_cabinet` grounding failure (two black bowls) is exactly
   the "which object" case the explicit pathway must answer — keep that task's wrong-object rate in every v11 Combination report.

### Phase 1g — KSP v11.1b (TRIGGER for the SSH executor; Fable 2026-10-19 12:50 PDT (clock-checked); code = this merge of `cvpr27-v11-m2`)
What changed (spec §2.9b, worklog section "M2 (v11.1b)"; CPU 154 passed / 6 skipped; **the torch paths have not run anywhere
yet** — your `pytest ksp11/tests` on the server is the first real run of the new policy / server tests, EXEC-FIX policy as usual):
`kf_event_rule v11_1` (+ `kf_grip_open_frac 0.5`, `kf_grip_min_dwell 10`; `keyframes.gripper_events_v111`, `event_rule_stats`),
`footprint_rule v11_1b` (+ `footprint_tau_hold 2`; `keyframes.hold_pairs`, `footprints(mode)`), `corr_dst_frame run_start`
(`keyframes.corr_key_chunk`; info `corr_key_chunk`), `corr_dst_target next_rest` (+ `corr_rest_window 20`, `corr_rest_eps 0.002`;
`labels.DemoLabels.next_rest_step / px_dst_at`, batch rows `ksp11_corr_px_dst / _vis_dst`, log `corr_n_valid_dst`). The ksp11_kf
block now carries an `event_rule` record that must equal the encoder's (`attach_keyframes` takes it from `make_engine`).
**Old checkpoints** (F224, V11zw, anything before this commit) store none of the nine new keys → the new code would evaluate them
with the v11.1b defaults (a train / eval mismatch). **Evaluate them from their frozen `run_sources/<run>/` code** (as before) or
pin `config.V11_1_VALUES` = {kf_event_rule v11_0, footprint_rule v11_1, corr_dst_frame event, corr_dst_target current} (the
encoder warns when the keys are missing). Steps, in order:
1. Pull; `cd $CODE/implementation && pytest -q ksp11/tests` (+ the DINOv3 real-weights test). Note: M2 pinned `corr_input: 448`
   in the two server tests that assert the 28 × 28 grid (they could not pass at 224 since 748943d) — fine.
2. **Events + rest-jitter check (CPU, 10 min)** → `results/K11_P0c_events.md`: `keyframes.event_rule_stats(width, 0.01, 0.5, 10)`
   over chain_train (6 220 demos): events per demo v11_0 vs v11_1 (counts, # demos that differ and how, histogram of
   onset-to-onset gaps for (grasp, release) and (release, grasp) pairs); and from the label root the per-step displacement
   of objects at rest (first 10 steps of each demo and the last 10) vs during carries — `corr_rest_eps` 2 mm/step must sit
   well above the at-rest jitter and well below carry speeds; also the camera: is `cam_agentview` (4 × 4) identical across
   all chain_train / chain_heldout episodes (max abs deviation)? — needed for v11.2 (spec §2.10). If v11_1 changes events in
   ≥ 1 % of demos, list 5 of them with their width traces before Screen A launches (I will decide the default in minutes).
3. **Aux smoke** (1010 g0, 5 steps, `ksp11_chain_aux --labels-root $LABELS`): `corr_valid_frac` > 0.5, `corr_n_valid_dst` > 0,
   `l_corr` finite; the compiled info's `corr_key_chunk` (−1 for grasp / transit_start / first / last / random, a chunk index for
   release / transit_end); step time vs the v11.1 smoke (should be equal). Then the eval plumbing: 2 inits, `--log-attention`,
   the `event_rule` record in `ksp11_kf`.
4. **Screen A on 1010** (`ksp11_chain_aux`, 224, ws8 × 100, 2 ep, `--name V111A`, seed 0, init v92c Chain Stage 0). Evals:
   clean, P2, pause_long, D2b farthest / nearest, **relocation 3 / 5 cm** (D2c independent mode, seed 2, 50 inits — the V11zw
   substitute reference is fine), **clean with `--ksp11-knockout R`** (and `both`); slow-path statistics by kind (κ, H, g, m_hard
   spread, `corr_key_chunk` histogram); the `l_corr` curve. **Alive = clean ≥ 57.2 AND H_event ≤ 0.7 · H_random**; alive → ws6 × 7 ep
   `ksp11_chain_aux` at once (as Phase 1f said). Report `results/K11_P1f_screen_A.md` as cells land (clean first).
5. **D3″ in parallel on a spare GPU** (1 card, ≈ 30 min): `d3b_analyze.py` switched to `KF.footprints(mode=footprint_rule,
   tau_hold)`, `KF.corr_key_chunk / corr_key_chunks` for the key frame and `DemoLabels.px_dst_at` for the release / transit_end
   target → the same p_hit / dist224 / κ / H table for the four kinds under v11.1 vs v11.1b semantics (224, world, τ 0.05, α 8),
   appended to K11_D3b. If release / transit_end p_hit at the destination is below v11.1's 0.23–0.30, say so at once.
6. **F224** (0414) continues; its evals from its own frozen code (item 0); add the knockout-R and relocation cells to it too
   when 0414 frees (they cost ≈ 40 min on 2 cards).
7. Plate renders (CPU, item 5 of 12:50 PDT) after 1–5 are launched.
8. Rollout-time p_hit (optional, only if ≤ 1 h of your time): per step, project the online simulator positions of the candidate
   object (grasp / transit_start) and of its next-rest pixel (release / transit_end; = the final position in a rollout) with your
   label projection and score `m_hard` within 1 patch → hit rate by kind over the rollout steps of the clean cell. Diagnostics
   only (privileged at eval, never fed to the policy; say so in the report).

**Fable 2026-10-19 13:05 PDT (clock-checked) — two no-regret items to queue behind Phase 1g, both CPU / idle-GPU:**
(a) **Combination labels now** (`gen_k11_labels.py` for the Combination train episodes of a prepared Combination run +
the 10 held-out Combination tasks × 50, same layout, `check --strict`), so the 13-ep Combination main run of whichever
screen wins is not blocked later; (b) **Screen B is coming** (v11.2, spec §2.10, agent M3 writing: `readout_offset: on` =
Fourier features of (matched location − end-effector pixel) in the readout, EE pixel from the labels in training and from
proprio `ee_pos` × a constant agentview camera matrix at eval; `train.obs_dropout 0.3` = zero the current agentview token
for 30 % of training rows so the head must route "where" through R; config `ksp11_chain_aux_v112`). Launch it as a 2-ep
ws8 screen (`--name V111B`, same evals as A incl. relocation 3 / 5 cm + knockout R) on the first 8-GPU set that frees
after Screen A is running — regardless of A's reading (B answers "does the head use R" either way). The camera-constancy
number from Phase 1g item 2 is needed before B: if `cam_agentview` is constant across chain_train / chain_heldout, write
it with the `labels.py camera` subcommand M3 adds; if it is NOT constant, say so and do not launch B (I will change the
EE-pixel source).

**Fable 2026-10-19 13:35 PDT (clock-checked) on K11_P0c_events (a98de3f): decisions — pull this commit before Screen A.**
1. **`kf_event_rule v11_1` stays the default** (release precision .948 → .964, recall .985 → .995 against the commanded
   channel; grasps neutral; the 285 changed demos are the fixes you show). Two small follow-ups in this commit, CPU 155 passed:
   (a) **end-of-trace release** — a trace that ends closed with the width ≥ δ above its minimum over the last 20 steps AND
   still rising over the last 3 steps emits a release (onset back-tracked; `raw[…]['end_of_trace']`), which recovers the 14
   `lost_release` demos without touching a plateaued slip; (b) **`next_rest_step(settle=10)`** — object motion in the first
   10 frames (reset settling, your 2b: 5.5 % of demos) is ignored when looking for an object's next motion, so a settling
   bowl does not make "its next rest" the origin for the rows before its carry. `corr_rest_eps 2 mm` / `window 20` stay.
2. The push tasks (60 demos, no gripper command, a noise pair under both rules): known, not fixed now — their key states are
   the transit candidates; note it in the paper's limitations list (`CORE.md` later).
3. Camera constant → Screen B's EE-pixel source is clean; M3's `labels.py camera` subcommand will write the npz.
4. Screen A: launch on this commit (re-run the aux smoke only if the smoke was on 78f44ae — 5 steps, 2 min). Nothing else changes.

### Phase 1h — v11.1c footprints + v11.2 switches (TRIGGER; Fable 2026-10-19 14:00 PDT; CPU 168 passed)
**On D3″ (9559d2c)**: thank you — the asymmetry is the footprint, not the key frame. transit_end uses the run's sharp F_late
(two arrival rows) and gained (0.39 → 0.67); the v11_1b release used the hold-smeared sum Σ e^{−(c_r−1−i)/2} D_i, which
puts 0.2–0.6 weight on mid-carry rows (the object's path through the air) and on the quiet rows after the object was set
down, so the destination region is diluted (0.28 → 0.06). **`footprint_rule: v11_1c` (new default, this commit)**: a grasp /
release whose own hold contains a transit run start (in [c_g, c_r − 1]) / end (in [c_g + 1, c_r]) takes that run's sharp
F_early / F_late — exactly what transit_end does — and its release key frame is that run's start; the hold-smeared sum is only
the fallback when no run lies inside the hold (knob turns, pushes; the open interval ends exclude a run that starts AT the
release chunk, D3′ trial 4). `v11_1b` stays reachable. Steps:
1. Pull; `pytest ksp11/tests` (M3's v11.2 server tests run here for the first time: `test_ksp11_server.py`, `test_data_eval.py`).
2. **D3‴ now** (spare GPU, 10 min): `D3_SEM=v11_1c` in your d3c_analyze.py (`KF.footprints(mode='v11_1c')`,
   `KF.corr_key_chunks(…, footprint_rule='v11_1c')`, same targets) → the same table. Expected: release (other demo) back to
   ≥ 0.25 and transit_end unchanged (0.67). Append to K11_D3b.
3. **Screen A**: if D3‴ gives release (other demo) ≥ 0.25 → **restart Screen A on this commit** (`ksp11_chain_aux`, v11_1c;
   keep the v11_1b run's train log as `k111_screen_A_v11_1b_partial`, no evals); if not → keep the running A and report.
4. **Screen B** (v11.2, `ksp11_chain_aux_v112` = chain_aux + `readout_offset: on` + `train.obs_dropout 0.3`, v11_1c) on 0414
   when F224's evals are done: first `python tools/ksp11/labels.py camera --root $AUD/k11_labels/chain_train --out
   $AUD/k11_labels/cam_agentview_chain.npz` (must print CONSTANT; compare with chain_heldout), then the prepare with
   `--labels-root … --corr-camera $AUD/k11_labels/cam_agentview_chain.npz --stop-after-epoch 2`; 5-step smoke first:
   `obs_dropout_frac ≈ 0.3`, `ksp11_e_from_labels` 1, `ksp11_e_valid_frac` ≫ 0, `ksp11_e_cam_err_px` ≲ 1 px, step time.
   Evals as A (+ `--ksp11-knockout R`, `Z`, `both`; relocation 3 / 5 cm) → `results/K11_P1f_screen_B.md`. B's training
   must start on 0414 (the eval machine needs the camera file at the pinned absolute path, which `$AUD` provides).
5. Knockout note: under obs_dropout the head may route "where" through Z (the Perceiver also reads the current frame's Φ
   tokens) rather than R — the three knockout cells say which; both are the slow pathway, so either counts as "uses the
   explicit path", but say which.
6. F224 evals (own frozen code) as before; plate renders and Combination labels when CPU is free.

**Fable 2026-10-19 14:12 PDT on D3‴ (c937a98): restart A.** v11_1c is the best rule pooled (0.40 / 0.39), on release-rollout
(0.33 / 0.37, above v11.1's 0.30 / 0.23) and on transit_end (0.67); the other-demo release 0.22 vs 0.28 is one hit in 18 with a
better mean distance (2.56 vs 3.50), i.e. noise at this n. My "≥ 0.25" line was too mechanical. **Restart Screen A on the
current `cvpr27-v10` (v11_1c; `ksp11_chain_aux`, same launch, `--name V111A`)**, keep the v11_1b partial log as
`k111_screen_A_v11_1b_partial` (no evals). Reason to pay the 50 min: A, B and the 7-ep main run must share one footprint
rule, so the alive reading transfers. The health you report (`l_corr` 2.86 → 1.21 over 540 steps, H_event 0.53 → 0.30,
H_random 0.83 → 0.49, corr_valid 0.67) is the first sign the supervised correspondence sharpens — keep logging those four
every 500 steps in the A report; g staying at 0.119 this early is expected (the zero columns have to grow first). The
test EXEC-FIX (c937a98) is right. Screen B as in Phase 1h item 4.

### Phase 1i — after Screens A / B (Fable 2026-10-19 22:00 PDT, decided with the PI): relocation-augmented training data, R as the only "where", step time
**Reading of A / B (K11_P1f_screen_A/B, K11_RESULTS_TABLE)**: the explicit slots R are never load-bearing (knockout R −0.6 / −2.6)
although the supervised correspondence is sharp; the Perceiver Z is (−15), because Z = the current frame's patch tokens
cross-attended to the key frames = a learned implicit correspondence that carries "where" too (v11.2's dropout only cut
BPP's agentview token, so the head routed through Z). Root cause (PI agrees): **the training distribution never needs
"where" from the prompt** — prompt and current demos of a task differ by 1–4 cm, the current image gives the object's
position, R is redundant; relocation (3–8 cm) exists only as an eval condition, never as a training demo. Structural fixes
alone cannot make R matter under relocation; the data must contain layouts where the image is unreliable and R is not.
**Decisions**: no 7-ep run of A or B; **1010 is not ours any more — use only 0414 and the A100**; three work items below.
Please also post the **online p_hit by kind** of Screen A's evals (`--ksp11-labels chain_heldout`; it is still missing from
K11_P1f_screen_A.md).

**Item 1 — tonight on 0414: Screen C = v11.3** (`z_source: off`: the Perceiver Z removed, R is the slow pathway's only
"where"; + readout_offset on + obs_dropout 0.3 = `ksp11_chain_aux_v113.yaml`; agent M4 is writing the switch, merged here
≈ 22:40 PDT as the next TRIGGER). Same launch as B (2 ep ws8, labels, camera), evals clean / reloc 3 / 5 cm / knockout R /
pause_long first (the rest after). Question it answers: with Z gone, does R carry anything (knockout R drop) — if not, the
coordinate-in-FiLM injection is too weak and v11.4 (heat maps as image channels into the obs encoder) follows.

**Item 2 — step time (with item 1 running; PI: BPP is 0.5 s/it, we are at 1.59, L2 ≈ 1.1; 50 of 80 GB used — spend memory
to avoid recomputation).** (a) First a full per-step profile at ws8 of `ksp11_chain_aux_v113`: dataloader wait, BPP
obs encoder + U-Net, world branch (prompt chunks vs current 2 frames), Φ prompt key frames vs current, matcher, correspondence,
readout, backward; one table. (b) Then, largest first, caches that do NOT change numbers (hard rule: loss bit-identical,
or ≤ 1e-5 rel in fp32, cache vs no cache on 3 batches — a check like k11_regression): the world branch's PROMPT features per
(demo uid, chunk) (ksp9 already has `world_cache` / `CachedWorld` — use it for training prompts); the frozen Φ tokens of the
key frames per (uid, step, view) for both the Perceiver path (raw 224, budget-pooled) and the correspondence path (world
view 224), fp16 in `/dev/shm` (≈ 30–40 GB for chain_train), the compiled prompt side resident on the GPU; with `z_source
off` skip the matcher blocks entirely; check bf16 + fused / flash attention for the frozen encoders and the matcher;
dataloader workers / prefetch for the 256 decodes. Target ≤ 0.7 s/it at ws8, stretch 0.5. Report each step's s/it and the
consistency check in `results/K11_P1i_speed.md`. Nothing in the method changes.

**Item 3 — relocation-augmented demos (CPU, from tomorrow morning, your replay loop; MimicGen-style, Mandlekar et al. 2023
— read `docs/literature` notes if any, else the paper's §3: object-centric subtask segments transformed to new object poses,
replayed closed-loop, kept only on success).** Pilot scope (PI): **20 TRAIN tasks** (choose tasks sharing objects / scenes
with the held-out Chain tasks — bowls, plates, stove, drawer, cabinet; list them in the report), every demo of each, **the
10 held-out tasks are never touched**. Spec:
1. Segment each source demo into subtasks by our gripper events (`keyframes.gripper_event_steps`, rule v11_1): subtask k =
   from the previous release (or t = 0) to release k; its object = the grasped object (labels `obj_idx` at the grasp);
   its destination landmark = the object named in the task's place clause (as in your relational relocation code) or none.
2. New episode: reset the env, move the subtask-1 object by Δ (|Δ| ∈ (3, 5, 8) cm, random planar direction, collision-free,
   seeded; 2 draws per distance per demo); **two modes** as in the eval: independent (object only) and relational (object +
   landmark by the same Δ). Also keep the source demo itself (Δ = 0) in the pool.
3. Transform the EE trajectory: the approach + grasp segment (start → grasp) is expressed relative to the object's initial
   pose in the source demo → add Δ (translation only in the pilot); the carry + place segment is relative to the landmark →
   add Δ_landmark (= Δ relational, 0 independent); between segments interpolate the EE target over the first ≈ 10 steps of
   the next segment (MimicGen's transition). Gripper actions copied verbatim with their timing.
4. Replay closed-loop: per step action = OSC_POSE delta toward the transformed target pose from the CURRENT EE pose (clipped
   to the action range; the controller the demos were recorded with), gripper from the source. Keep the episode only if the
   task's BDDL goal is satisfied at the end (the env's success flag) and every subtask's grasp happened (gripper width check
   as in the labels). Report the success rate per task / distance / mode.
5. Store successful episodes in the canonical_256 format (same keys: agentview_rgb_256, eye_in_hand_rgb_256, states, actions,
   gripper_states, ee_pos / ee_ori / joint_states, and **agentview_world_256 rendered the same way as the originals** —
   the world layer needs it), in a sibling root `data/canonical_256_aug/<task>/…` with the demo uid suffixed `_augNN`, plus
   the plate render later; then run the label generator and the Stage 0 segmentation (`ksp9_stage0` inference with the
   frozen Chain Stage 0, as for the originals) on them, and `labels.py check`.
6. Mixing: the augmented episodes join their task's demo pool as additional demos (prompt / query pairing unchanged —
   (original prompt, augmented current) is exactly the "image unreliable, R reliable" sample); a dataset flag
   `aug_roots: [path]` (data config) — the executor adds the plumbing in `tools/ksp11/train_ksp11.py --aug-root` and the ksp9
   dataset loader (additive, EXEC-FIX policy; say what you changed).
7. Screen D (as soon as the pilot data exist): two 2-ep ws8 runs on 0414, **ours (v11.3 or v11.4, whichever item 1 says) and
   the fast path L2 (`ksp10_L2_B_pooled`) on the SAME mixed data**; evals clean, relocation 3 / 5 cm (both modes), knockout R.
   Alive = knockout R drops ≥ 5 AND relocation 5 cm ≥ L2-aug + 5. Report `results/K11_P1i_aug_pilot.md` with the generation
   stats first (success rates per task / distance), then the screen.
Order: item 1 launch → item 2 profile → item 3 generator (CPU) while item 1 trains → item 2 caches when 0414 is free.

**TRIGGER — Screen C code (v11.3, Fable 2026-10-19 22:57 PDT; agent M4; CPU 172 passed).** `z_source: current | prompt | off`
(encoder key; `current` = today, bit-identical; `prompt` = Z from the key-frame tokens only, blind to the current frame;
`off` = Z exactly zero, cond layout unchanged). Configs `ksp11_chain_aux_v113.yaml` (= v112 + `z_source: off`) and
`ksp11_chain_aux_v113p.yaml` (`prompt`). Before launching: (1) `pytest -q implementation/ksp11/tests/test_ksp11_server.py`
(three new z_source tests + the shipped-config test); (2) **DDP check, required**: a few dozen steps of v113 on ≥ 2 GPUs with the
normal launcher — no "parameters that were not used in producing loss" (M4 keeps every slow parameter in the graph with
the existing 0 × sum trick; the Perceiver is untouched in `off`); (3) launch **Screen C = `ksp11_chain_aux_v113`** exactly like
B (`--labels-root`, `--corr-camera`, `--init-checkpoint`, `--stop-after-epoch 2`, `--name V111C`); evals clean, reloc 3 / 5 cm,
knockout R (knockout Z is a no-op under `off` — skip), pause_long, then the rest. Known and accepted: under `off` the
candidate gate g has no gradient path (it only ever entered the current-side cross-attention bias), so g stays at 0.119
and slot selection is argmax κ — fine for this screen. If v113 trains and 0414 is otherwise idle later, v113p (Z from the
prompt only) is the second screen, not before. Report `results/K11_P1f_screen_C.md`.

**Fable 2026-10-20 00:36 PDT on K11_P1i_aug_pilot (4f34bff): the pilot passes — go to 20 tasks. Answers to the five deviations
+ three additions.**
1. Numeric demo keys with `aug_name` kept: yes. 2. Grasp criterion (sim flag ≥ 5 steps OR width > 2 mm + lift ≥ 1 cm): yes —
**addition (a)**: a subtask whose object is a fixture (knob, drawer, door, lid: nothing to lift) counts as grasped by the gripper
event alone (width criterion, no lift), otherwise every "turn on the stove / open the drawer" chain is rejected. 3. Gain 2 +
the ≤ 20-step gripper gate (≤ 5 % longer demos): yes. 4. Reach check with the toward / sideways bias: yes for the pilot;
report the direction histogram per distance (the eval draws directions uniformly, so "away" stays under-represented — a
known limitation, written down). 5. Relational skipped for fixture landmarks: yes. **Δ = 0 replay failures (stove demo_42):
drop that source from augmentation, keep the original demo in the pool** — a source the controller cannot replay produces
unreliable children.
**Addition (b) — mixing weights (dataset plumbing, EXEC-FIX, additive)**: the augmented episodes can outnumber the originals
3–5×, so per task sample the QUERY demo from originals vs augmented with probability 0.5 / 0.5 (`aug_query_frac 0.5`) and the
PROMPT demo likewise (`aug_prompt_frac 0.5`; both pairings (original prompt, augmented current) and (augmented prompt,
original current) are "image unreliable, R reliable" samples); within each group uniform. Record both knobs in the run
protocol; `--aug-root`, `--aug-query-frac`, `--aug-prompt-frac` in `tools/ksp11/train_ksp11.py` and, for the L2 twin, in
`tools/ksp10`'s launcher ONLY if it is a pure CLI pass-through (otherwise run the L2 twin through train_ksp11 with the
ksp10 config, as the regression twin already does).
**Addition (c) — the 20 tasks**: train tasks of `selected_inverse_view` whose objects / scenes overlap the 10 held-out Chain
tasks (bowls, plates, stove, drawers, cabinet, wine bottle, cream cheese …); prefer 2-subtask chains with at least one
movable landmark; list them with their held-out overlap in the report. All train-role demos of each; v3 settings; Δ ∈ {3, 5,
8} cm × 2 draws × modes. Then render → labels → Stage 0 → `labels.py check` as in the pilot, and the per-task / distance /
mode success table + direction histogram → `K11_P1i_aug_pilot.md` (part 2). Screen D launches on 0414 as soon as (i) the
data + plumbing exist and (ii) Screen C has reported (its reading decides v11.3 vs v11.4 for "ours"): ours and the L2 twin
on the same mixed data, 2 ep ws8, evals clean / reloc 3 & 5 cm both modes / knockout R.

**Fable 2026-10-20 05:23 PDT on Screen C (a230d13), decided with the PI: Screen D protocol (TRIGGER once the augmented data exist).**
Reading of C: the structural fix worked (knockout R −4.8: R is load-bearing with Z off) but relocation did not move (5 cm 22.8),
which confirms the data diagnosis — with 1–4 cm training layouts, a forced R only learns that it equals the image inside
1–4 cm. The −5 clean of B and C comes from obs_dropout 0.3 (A 55.0 without it; B / C 49.4 / 50.0 with it, Z on or off), so
dropout is dropped now that the augmented data provide the incentive. v11.3 is not the base. Thank you for the paired
renders — keep `render_trial.py`; it is the figure tool for the paper's failure analysis.
**Screen D** (0414; all on the SAME mixed data = originals + the 20-task augmented set with `aug_query_frac 0.5`,
`aug_prompt_frac 0.5`; 2 ep; init v92c Chain Stage 0; labels + camera as before):
- **L2-aug**: the fast path (`ksp10_L2_B_pooled` via the twin route) — the fair reference; mandatory.
- **ours-aug**: `ksp11_chain_aux_v11D` (this commit: = v112 with obs_dropout 0.0; Z on, readout_offset on, v11.1c, learned_aux).
- (only if 0414 is otherwise idle afterwards) **ours-aug-Zoff**: v11D + `z_source: off` (an override; no new yaml) — a mechanism
  reading, not needed for the decision.
Run L2-aug and ours-aug **in parallel, 4 GPUs each (ws4 × 100, same for both; LR = base × 4 by the protocol)** so the pair is
under identical conditions; evals with your `--n-envs 25` once you have checked that per-trial outcomes do not depend on
the env count (seed-paired on 2 tasks). Cells: clean; relocation 3 / 5 cm independent AND relational (D2c + the relational
mode); **relocation 8 cm independent (never in the training mix: the extrapolation cell)**; knockout R (ours only); pause_long.
**Decision rule (fixed now)**: ours-aug ≥ L2-aug + 5 on relocation 5 cm (either mode) AND clean ≥ L2-aug − 2 → ws6 × 7 ep of
ours-aug (+ L2-aug 7 ep as the reference) at once; ours-aug ≈ L2-aug (within ±3 everywhere) → the gain is the data, not the
architecture — report it plainly, no 7 ep. Report `results/K11_P1i_screen_D.md`, table rows in K11_RESULTS_TABLE (a new
section "Chain, relocation-augmented training").
Before D: finish the 20-task generation (part 2 of K11_P1i_aug_pilot: tasks list with held-out overlap, success table,
direction histogram, Stage 0 consistency, `labels.py check`), the `--aug-root / --aug-query-frac / --aug-prompt-frac`
plumbing (EXEC-FIX, additive) with a 5-step smoke of v11D on the mix (`corr_valid_frac`, the aug fraction actually
sampled ≈ 0.5 / 0.5 logged as `aug_query_frac_seen` / `aug_prompt_frac_seen`), and the step-time profile (item 2) — the
caches can wait until D is running.

**Fable 2026-10-20 08:01 PDT — Screen D amendment (your 6.3 % point is right; I had not done the arithmetic).** With
task-balanced sampling the 20 augmented tasks give ≈ 5 % "image unreliable, R reliable" samples (6.3 % of batches × 0.75 of
pairs with an augmented side) — far too weak to move the routing. (1) **For Screen D: task sampling weight ×10 for the 20
augmented tasks** (`aug_task_weight 10`, a data-config knob; they then form ≈ 41 % of batches, R-needed ≈ 30 % of samples);
applied identically to L2-aug and ours-aug; log the realised fractions (`aug_task_frac_seen`, `aug_query_frac_seen`,
`aug_prompt_frac_seen`). Clean will dilute a little for both — the decision rule is relative, unchanged. Keep the 0.5 / 0.5
pair weights: (augmented prompt, original current) is also an R-needed pair (copying the prompt's trajectory goes to the
wrong place, the correspondence does not). (2) **In the background, extend the generation** to the next 60–80 train tasks
ordered by held-out overlap (the pilot chain took ≈ 4 h for 20 tasks; parallelise the Stage 0 check and the renders), so the
7-ep run can use ≈ 100 tasks with a milder weight (≈ ×3). (3) The step-time profile is still wanted during D.

**Fable 2026-10-20 15:29 PDT on Screen D (2161024): rule not met — HOLD on "ours"; no-regret work only until the PI decides.**
Reading: on identical data, steps and world size, the v11 slow pathway costs 5–9 points everywhere (clean 57.2 vs 64.0,
5 cm 26.2 / 34.6 vs 35.0 / 40.8; several gaps beyond the CI half-widths), with R load-bearing (knockout −4) and Z off no
better. Four screens (A, B, C, D) now agree: the explicit correspondence as an extra conditioning pathway does not help a
diffusion policy that already sees the current frame, and the relocation-augmented data is what moves the spatial numbers
(L2-aug 5 cm 35 / 41 are the best 2-ep Chain relocation cells to date; clean 64.0 > L2 61.2). This is a method-level
decision for the PI (back ≈ 18:00 PDT); I will not launch a 7-ep run of ours or change the method before that.
**Do now (no-regret, nothing that forecloses a decision):**
1. **Storage first**: runs/ at 383 / 400 GB — propose a deletion list (training_state of finished screens, smoke dirs, the
   superseded ×1 D attempt) to the PI; the next 7-ep run needs ≥ 60 GB free.
2. **Finish the 80-task augmented set** (render → labels → Stage 0 → `labels.py check`; the CPU-heavy steps while no
   training runs on 0414 — your own lesson from C's epoch 2) → part 3 of K11_P1i_aug_pilot (success table, direction
   histogram, Stage 0 consistency for the 100 tasks together).
3. **Prepare, do not launch**, the 7-ep runs the PI may call for in any framing: `L2-aug`, `BPP-aug` (BPP R1@256 on the mix),
   `M0_tempo-aug` (BPP + tempo augmentation on the mix), each ws4 × 100 with `aug_task_weight 3` over the 100 tasks (the
   milder weight once the set is 100 / 311), labels not needed for these; prepared run dirs + resolved configs + a 5-step
   smoke each, so that a go turns into a launch within minutes. Expected 7-ep time at ws4: ≈ 10 h per run, two in parallel.
4. **Caches / data wait** (item 2 b): the `/dev/shm` Φ token cache and the dataloader prefetch with the bit-identity check —
   on single GPUs while 0414 is free → `K11_P1i_speed.md`.
5. Eval non-determinism (your part-2 note): accepted — comparisons at the cell level with 500 trials; add one line to
   K11_RESULTS_TABLE's header stating it.

**Fable 2026-10-20 22:51 PDT on 676f451 (100-task set, prepared 7-ep aug baselines, internals figures).** All accepted.
1. The `/dev/shm` BPP copy for env-building jobs (labels, evals): yes — do the small-cell numeric check first (one task × 50
   inits, same checkpoint, NAS vs shm; cell-level agreement within the run-to-run spread you measured), then switch every
   eval to it. The D-state hangs were costing hours.
2. The 7-ep aug baselines stay prepared; **the launch and the tier 2–3 deletions are the PI's call** (storage is theirs) —
   my recommendation to the PI is to launch `k11G_l2_aug7` + `k11G_bpp_aug7` together as soon as the space is approved, then
   `k11G_m0_aug7`; they are needed under every framing still on the table. Note the smoke's prompt frac 0.29 for L2-aug (vs
   0.5 for the ksp9 runs): check it is the 44-batch noise and not a different code path in `train_ksp11.py` before the launch.
3. Internals figures: keep `viz_method.py`; two readings for the record — (a) the Stage-0 progress p_t tracks the sub-tasks
   while the prompt cross-attention of BOTH policies sits on a few chunks (the "when" signal lives in p_t, not in what the
   action head's attention reads — a point for the paper's analysis, and a reason the RoPE coordinates matter more than
   the attention map suggests); (b) under relocation the correspondence finds the moved object while the arm hovers and
   never grasps — localisation is right, execution does not use it. That is the cleanest statement yet of why an extra
   conditioning pathway cannot fix relocation and the data can.
4. Direction bias of the kept episodes (sideways 60–73 %, away 8–14 %): record it in the paper's data section; the eval
   draws uniformly, so "away" is the under-trained direction — report relocation results split by direction when the
   7-ep runs are evaluated.

**Fable 2026-10-21 09:08 PDT on the 7-ep midpoint (638ebfb) — decision for the 12:00 launch: M0_tempo-aug at `aug_task_weight 1`.**
BPP-aug −10 clean / −8 at 3 cm for +2.4 / +5.5 at 5 / 8 cm is a bad trade; at weight 3 the 100 aug tasks are 59 % of batches
over 7 epochs, so the other 211 train tasks (whose primitives the held-out tasks also compose) are starved, and the aug
episodes (controller replays, 1–1.2 cm tracking error, gated timing) are a slightly degraded behaviour style that 7 epochs
have time to learn. Weight 1 = the natural 32 % of batches; `aug_query_frac` / `aug_prompt_frac` stay 0.5. Launch
**`k11G_m0_aug7` with weight 1** at 12:00 as queued (change only that knob; say so in its run protocol). Then:
1. **`k11G_l2_aug7_w1`** (L2-aug at weight 1, everything else as `k11G_l2_aug7`) on the 4 GPUs that free after BPP-aug's evals —
   the dilution test at 7 ep (w3 vs w1 for the same model); start it as soon as those GPUs are idle, ≈ 10:00 PDT.
2. Two cheap diagnostics on BPP-aug's epoch-7 EMA, appended to the midpoint note: (a) held-out clean split by whether the
   task's two primitives both appear among the 100 aug tasks' primitives vs not (dilution shows up as the "not" group
   dropping more); (b) failure taxonomy of the clean failures (place_miss / grasp_miss / wrong object) vs BPP no-aug — a
   quality / precision effect shows up as place_miss.
3. Report the finals (`K11_7ep_aug.md`): L2-aug w3, BPP-aug w3, M0-aug w1, L2-aug w1, all cells incl. relocation split by
   direction (sideways / toward / away) and both modes; rows into K11_RESULTS_TABLE under "Chain, 7 ep, relocation-augmented".
The method decision (P1 / P3) is still the PI's; nothing here forecloses it.

**Fable 2026-10-21 09:50 PDT on the full-10-task update (4786b0e): M0_tempo-aug back to `aug_task_weight 3`.** −3.4 clean /
−3.4 at 3 cm for +9.4 / +11.6 at 5 / 8 cm is a trade worth having, and the three baselines must share one weight so the model
comparison is clean; the weight question is answered by the L2 w1 vs w3 pair alone. So: **launch `k11G_m0_aug7` at w3 at
12:00** (revert my 09:1x change; everything else as prepared), `k11G_l2_aug7_w1` on GPUs 4–7 as planned. The two
diagnostics on BPP-aug (primitive-coverage split, failure taxonomy) and the direction-split relocation cells stand.

**Fable 2026-10-21 12:01 PDT on the BPP-aug diagnostics (491246d).** Good analysis; two levers for the NEXT data round
(prepare, do not run until the PI picks the framing): (1) **placement-quality filter** for kept episodes — the placed
object's final pose relative to its landmark must be within the source demo's relative pose ± 1 cm (and the tracking error
over the carry < 8 mm), so the children do not teach a sloppier placement than the parents (your place_inaccuracy +8 on
bowl / cream-cheese stacking); report how many of the 11 375 survive. (2) **Articulation / push primitives**: the generator
skips those tasks because the Δ = 0 replay fails on the drawer / push segment; for chains whose FIRST primitive is such a
segment, replay that segment open-loop from the source actions (no transform, the fixture does not move) and transform
only the pick-place second segment — that restores those transitions to the aug mix (your step_transition +12). The
weight question waits for L2-aug w1 vs w3. Nothing launches on this note.

**Fable 2026-10-21 15:02 PDT on the next-round prep (859dcfe): filter (a); generate the open / push tasks now (CPU only).**
(1) Filter = **placement ≤ 1 cm alone** (6 973 episodes); the carry criterion is not task-neutral (it would delete the bowl-carry
family) and the lead-free variant needs a reference pass — drop it; record the placement distribution per target in the data
section (bowl 59 % / wine rack 38 % kept explains the stacking cost). (2) **Generate the 19 `open_*` + 8 `push_*` train tasks with
`--open-loop-first` now** (CPU; the usual chain: render → labels → Stage 0 → check), then build the filtered root
**`canonical_aug127_f`** = (aug-100 ∩ placement ≤ 1 cm) ∪ (the 27 new tasks ∩ placement ≤ 1 cm), hard-linked as before, merged
labels index, strict check; report counts per task family. No training launches on this note — the 7-ep batch runs to the
end (L2-aug w3 finals, M0-aug w3, L2-aug w1), and the next data round's use (P1 / P3, and which models) is the PI's call.

**Fable 2026-10-21 16:24 PDT on L2-aug w3 finals (7fa1f78) — this is the result; next no-regret items.** L2-aug w3 at 7 ep:
clean 85.4 (BPP 81.8, L2 81.6, BPP-aug 78.4), reloc 3 cm 73.2 / 79.4, 5 cm 53.4 / 62.0, 8 cm 28.6 (BPP 11.2, BPP-aug 22.8),
P2 39.6 (L2 22.2), pause 84.2, D2b 84.8 / 83.8. Same data, same steps: the world-coordinate prompt encoding gains +3.8 clean from
the augmented set while BPP's absolute slots lose 3.4, and it leads BPP-aug by 6–10 on clean / 3 cm / 8 cm / P2. That is the
architecture × data interaction the paper needs (the aug children are ≤ 5 % longer with gated waits — timing BPP is
sensitive to and the world coordinates are not; the relational cells are where the world layer matters). M0_tempo-aug is
the decisive remaining row (tempo augmentation alone may close part of BPP's gap). Pending the PI's framing, do now:
1. **Combination aug data** (CPU, needed under every framing): the generator on the Combination train tasks (pick-place
   primitives; `--open-loop-first` for articulation / push chains), placement ≤ 1 cm filter, render → labels → Stage 0 (the
   Combination Stage 0) → check → `canonical_aug_comb_f`; report as part 4 of K11_P1i_aug_pilot. The Combination 13-ep runs
   (L2-aug, M0-aug, BPP-aug; the line is M0 73.0) start when 0414 frees and the PI says go.
2. **Non-privileged plate view for L2-aug w3** (the PI's main protocol): clean + P2 + reloc 5 cm with `--ksp9-world-image
   masked_plate` and the rendered prompt plates (2 cards, ≈ 1.5 h) → a row in section 2.
3. Finals report `K11_7ep_aug.md` when M0-aug w3 and L2-aug w1 land: all cells, direction split, relational, the per-task table,
   and the three paired-render pairs (L2-aug vs BPP-aug at 5 cm / 8 cm) for the failure-analysis figure.
4. Keep every epoch-7 EMA of this batch (they are the paper's checkpoints); delete nothing from `k11G_*` without asking.

### Phase 2′ — P3 adopted (PI "听fable的", 00998bf; Fable 2026-10-21 17:15 PDT): the main line and the launch plan
**Main line = v10 world-coordinate prompt encoding (`ksp11_L2_regression` / the L2 twin) trained on the key-state-segmented
relocation-augmented mix.** Baselines BPP R1@256 and M0_tempo on the same mix. The v11 explicit correspondence stays as the
analysis section + one ablation row. Headline data set for Chain = the 100-task w3 set already used (L2-aug / BPP-aug done,
M0-aug tonight); the filtered round (`canonical_aug127_f`) is an upgrade attempt, not a replacement, unless it wins (rule
below). Launch plan, in order, 0414 only (4 + 4 unless stated):
1. **Tonight, when M0-aug w3 and L2-aug w1 finish**: finals report `K11_7ep_aug.md` (all cells, direction split, relational,
   per-task, paired renders L2-aug vs BPP-aug vs M0-aug at 5 / 8 cm).
2. **Then (≈ 22:00 PDT): Combination 13 ep, L2-aug + M0-aug in parallel** on `canonical_aug_comb_f` (placement ≤ 1 cm filter,
   `--open-loop-first` chains included), w3, aug query / prompt 0.5 / 0.5, ws4 × 100, the Combination Stage 0 init for L2;
   BPP-aug Combination right after. Evals: clean, relational relocation 3 / 5 / 8 cm (the paper's Combination spatial axis),
   P2, pause_long; the `…cookie_box → wooden_cabinet` wrong-object rate as its own line. The line to beat is M0 73.0.
3. **Chain upgrade attempt, after item 2 has its two runs going**: whenever 4 GPUs are idle, `L2-aug` 7 ep on `canonical_aug127_f`
   (w3). Rule: if it beats L2-aug w3 by ≥ 2 on clean and ≥ 0 on relocation 5 / 8 cm → it becomes the headline AND BPP-aug /
   M0-aug are rerun on the same filtered set (consistency over everything); otherwise the 100-task table stands and the
   filtered run is reported as a data-quality ablation.
4. **Paper evaluation matrix** on the final Chain checkpoints (L2-aug, BPP-aug, M0-aug; CPU-heavy, `/dev/shm` BPP, no training
   on 0414 at the same time): clean; tempo (pause_long, speed_0.5, mixed, retry); P2 recovery (success, RSR, time); relocation
   3 / 5 / 8 cm both modes with the direction split; D2b nearest / farthest; **non-privileged plate view for the main model**
   (clean, P2, reloc 5 cm) — the PI's main protocol — plus the privileged rows for reference.
5. **Ablation rows (Chain 7 ep, same mix)** when GPUs allow, by priority: (a) `ksp11_chain_aux_v11D`-aug 7 ep (the explicit
   correspondence added: the analysis-section row — expected ≤ L2-aug); (b) L2 without tempo augmentation on the mix
   (`p_aug 0`); (c) aug task weight w1 (have, from this batch). World-coordinates-off = BPP-aug (have); aug-off = L2 (have).
6. Keep: every epoch-7 / epoch-13 EMA of `k11G_*` and the Combination runs; the trial jsons / npz of the matrix (figures need
   them). Storage: ask the PI before deleting anything else.
Timeline: finals tonight → Combination main runs 10-22 / 23 → matrix + plate 10-24 / 25 → ablations 10-26 / 27 → writing from 10-27.

**Fable 2026-10-21 20:31 PDT on edf870b (plate view, aug127_f, Combination ETA).** (1) Plate view for L2-aug w3 — clean 84.6,
P2 35.6, reloc 5 cm 53.0 vs 85.4 / 39.6 / 53.4 privileged: the non-privileged protocol costs ≤ 1 on clean / relocation and 4 on P2;
**the plate numbers are the paper's primary rows for the main model**, privileged in the appendix. (2) `canonical_aug127_f`
(7 998) accepted; the 4 `open … and put X inside` tasks without a "then" are skipped (note it). (3) Order for tonight, since the
Combination data lands ≈ 03:00 and 0414 frees ≈ 00:30: finals report first; in the idle window run **evaluation-matrix cells on
the Chain checkpoints** (tempo: speed_0.5, mixed, retry; P2 recovery curve; D2b) for L2-aug w3, BPP-aug w3, M0-aug w3 — CPU-bound,
no training at the same time; **at ≈ 03:00 the Combination pair (L2-aug + M0-aug, 4 + 4) takes all of 0414**; the Chain upgrade
attempt (L2-aug on aug127_f) waits for the first 4 GPUs that free after that (≈ 10-22 evening), BPP-aug Combination after it.

**Fable 2026-10-25 00:16 PDT on the PI's request (18e10ed): B / D into the main method — analysis in
`design/v12_BD_analysis.md`; diagnostics to run as soon as a GPU is free (each ≤ 1 h, 1 card):**
- **D1 (zero-init chain)**: Frobenius norms of every MatcherBlock residual output projection in the epoch-1 / 2 EMAs of
  Screens A and B (expect ≈ 0 → the attention logits, and so `log g`, never got gradient); plus a 1-GPU 1 000-step rerun of
  `ksp11_chain_aux` with grad-norm logging of `CandidateGate.mlp[-1].bias`, the matcher residual projections and Z every
  100 steps → `results/K11_D1_gate_chain.md`.
- **D2 (oracle-R, diagnostic only, privileged)**: evaluate Screen D `k11E_ours_aug` on clean / reloc 5 cm / reloc 8 cm with m
  (soft and hard) replaced by the simulator's true pixel of the candidate's object (grasp / transit_start) or destination
  (release / transit_end) — an eval-only switch `--ksp11-oracle-m` (EXEC-FIX, additive; the online projection you already
  use for p_hit). No gain → the cond-vector injection is the bottleneck (expected; then v12-D's servo residual is the path);
  a gain → precision is the bottleneck → `results/K11_D2_oracle_m.md`.
- **D3 (readout noise)**: on 20 clean rollouts of `k11E_ours_aug`, the per-step variance of each R slot vs the L2 cond dims,
  and the per-step |m_soft − m_hard| → appended to K11_D2.
Code for v12-B (soft selection + g-scaled slots + the p_t-anchored BCE aux target + un-zeroing the matcher residuals) and
v12-D (zero-init linear servo residual on the action block from Δ = lift(m) − ee) comes from me after the PI confirms the
design; the evaluation protocol for D's contribution: aug at 3 / 5 cm only, test 8 / 10 cm and the "away" direction.
Combination 13 ep (L2-aug / M0-aug / BPP-aug) proceeds as planned when its filter is fixed and GPUs free.

**Fable 2026-10-25 00:20 PDT — PI approved v12 ("可以开始"). Agent M6 is writing v12-B (gate_mode v12: soft selection, g-scaled
slots, p_t-anchored BCE target, matcher residuals un-zeroed) and v12-D (servo_residual: zero-init linear shift of the action
block from the explicit slots' image-plane offsets, exact in the epsilon parameterisation). ETA ≈ 2 h, then a TRIGGER here.
Meanwhile, executor: (1) diagnostics D1–D3 as soon as a GPU is free; (2) **the v12 screen data**: build `canonical_aug100_35`
= the aug-100 set restricted to Δ ∈ {3, 5} cm (placement ≤ 1 cm filter), labels index merged, strict check — the v12 screens
train on it so that 8 / 10 cm and the "away" direction are untrained test cells; add a **reloc 10 cm independent** eval cell
(same D2c machinery, distance 0.10; check collision-free draws exist for the 10 held-out tasks); (3) prepare the Screen E
pair: `ksp11_chain_aux_v12` vs the L2 twin on `canonical_aug100_35` w3, 2 ep ws4 (4 + 4), evals clean / reloc 5 / 8 / 10 cm
(ind + rel) / knockout R / knockout servo / pause_long. Decision rule for Screen E (fixed now): v12 ≥ L2-aug35 + 5 on reloc 8 cm
OR 10 cm AND clean ≥ L2-aug35 − 2 → 7 ep of v12 on the full aug set + the same for L2; otherwise v12 is reported as the
analysis-section row and the main line stays L2-aug. Combination 13 ep proceeds in parallel as planned.

### Phase 1j — v12 code (TRIGGER; Fable 2026-10-25 00:49 PDT; agent M6 + my radius change; CPU 193 passed / 9 skipped; the torch
paths and 14 new server test cases have NOT run anywhere)
Switches (default off = bit-identical v11.3): `gate_mode: v11 | v12` (+ `gate_tau_sel 0.1`, train `gate_weight 0.1`),
`servo_residual: off | on`. Configs `ksp11_chain_aux_v12.yaml` (= v11D + gate_mode v12 + matcher_init default + servo on) and
`ksp11_chain_aux_v12_zoff.yaml`. Implementation notes you need: the servo shift W lives at `obs_encoder.ksp11_slow.servo.W.*`
(exactly 2 new state-dict keys; every `model.*` key unchanged) and is applied by a forward hook on the U-Net
(`matcher.apply_servo_shift`: epsilon → output − √ᾱ/√(1−ᾱ)·s, so the implied x0 moves by exactly s); the gate target is
|p_c − p_t| ≤ 0.5 in world coordinates (k + ρ; my change from M6's 1.0: the grasp of a carry is active in its first half, the
release in its second). Train-log keys: `l_gate`, `g_active_mean`, `g_inactive_mean`, `gate_active_frac`, `servo_W_norm`,
`servo_shift_rms`, `servo_phi_valid_frac`. Steps:
1. Pull; `pytest -q implementation/ksp11/tests/test_ksp11_server.py` (first `-k "v12 or servo or every_shipped or knockout or
   optimizer or warm_start"`, then the file). EXEC-FIX policy for engineering bugs; anything in `matcher.apply_servo_shift`,
   `gate_loss`, `select_explicit_soft` or `servo_phi` is method code → report, do not change.
2. Add `servo` to `--ksp11-knockout` choices in `tools/ksp/eval_run.py` (the encoder / policy side is done).
3. DDP smoke (≥ 2 GPUs, 30 steps) of `ksp11_chain_aux_v12` and `_zoff`: no unused-parameter error; `warm_start.json` lists exactly
   the 2 servo keys as missing; `validate_optimizer_parameters` passes; after ~200 steps `servo_W_norm` > 0 and
   `servo_shift_rms` > 0 (the hook fires under DDP), `gate_active_frac` in a sane range (0.2–0.6), `g_active_mean` >
   `g_inactive_mean` developing.
4. **Screen E** on `canonical_aug100_35` (w3; 3 / 5 cm only): `ksp11_chain_aux_v12` vs the L2 twin, 4 + 4, 2 ep ws4; evals
   clean / reloc 5, 8, 10 cm (ind + rel) / knockout R, knockout servo (v12 only) / pause_long → `results/K11_P1j_screen_E.md`,
   with the train curves of `l_gate`, `g_active/inactive`, `servo_W_norm`, `servo_shift_rms`, `l_diff`. Decision rule as in
   e886628. If 0414 is still occupied by the other user, run the DDP smoke on whatever 2 cards free first and say so.
Known risks (M6): the servo gradient is SNR-weighted (t = 0 carries ~half) — watch `l_diff` for noise; DDIM `clip_sample`
trims shifts near ±1 at inference only; L_gate is the only gradient on g until the R columns grow.

**Fable 2026-10-30 01:40 PDT — v13 approved by the PI (single seed, the usual screen protocol). Agent M7 is writing it
(`design/v13_servo_design.md` §3): `kf_select next` (progress-indexed key-state selection: the NEXT grasp while the gripper is
open, the NEXT release while closed — no learned gate), the v13 servo head (6-dim φ from the active key state's pixel offset
to the end effector; MLP with a zero-init last layer; the hook unchanged) **with its own regression loss L_servo = ‖s − mean
action of the chunk‖²**, and the lean slow path (`z_source off`, `matcher off`, `readout_offset off`, R slots as Screen A,
learned_aux kept). TRIGGER follows when it is merged (ETA ≈ 3 h). Prepare now: (1) `canonical_aug100_35` is the training set
(have); (2) the Screen F13 pair on 0414: `ksp11_chain_aux_v13` vs `ksp11_L2_regression`, same mix, w3, ws4 (4 + 4), 2 ep of the
7-ep schedule, seed 0, v92c Chain Stage 0; evals clean / reloc 5, 8, 10 cm (ind + rel) / the direction split at 8 cm /
P2 8 cm / pause_long / knockout servo / knockout R (v13 only) → `results/K11_P1k_screen_F13.md` with the train curves of
`l_servo` vs `l_servo_zero`, `servo13_W_norm`, `servo_shift_rms`, `servo_gain`, `servo_closed_frac`; (3) if the Combination 13-ep
pair is running, let it finish — the screen takes the first 8 free GPUs; if it has not started, the screen goes first.
Decision rule: v13 ≥ L2 + 5 on reloc 8 cm OR 10 cm (either mode) AND clean ≥ L2 − 2 AND knockout servo ≥ 5 below v13 at 8 cm →
7 ep of v13 on the full aug set (+ L2 reference exists); otherwise v13 is the analysis-section row.

**Fable 2026-10-30 02:25 PDT — run this NOW (CPU, no GPU; before the v13 TRIGGER): the v13 servo feasibility study**
(`tools/ksp11/servo_feasibility.py`, agent M8; worklog "M8"). It regresses "mean action of the next 16 steps" from the v13 servo
features built with the oracle labels (pixel offset from the end effector to the NEXT key state: the next grasp's object while
open, the hold's destination while closed), by task-split held-out R² / xy-cosine, for ridge / per-phase ridge / a 6→32→7 MLP on
pixel vs world features. `python tools/ksp11/servo_feasibility.py --labels-root $AUD/k11_labels/chain_train --canonical-root
/data/guanchenhao/ts_bpp/data/canonical --out $AUD/k13_servo_feas` (first `--max-demos 300` as a smoke; expect the h5py test in
`implementation/ksp11/tests/test_servo_feasibility.py` to pass on the server: 12 passed). Report `results/K13_servo_feasibility.md`
with: `r2_xy` and the cosines by phase × distance bin for mlp_pix vs mlp_world (the oblique-camera cost), `in_hold_open_frac` (carries
the 0.06 m gripper threshold would call "open": a wide object — if > 10 %, say so: v13's phase rule needs the threshold raised),
and the skipped-step reasons. Reading: mlp_pix R²_xy ≥ 0.5 and closed-phase cosine ≥ 0.6 → the servo premise holds; below → the
screen still runs but we expect little from the servo.

### Phase 1k — v13 code (TRIGGER; Fable 2026-10-30 03:03 PDT; agents M7 (v13) + M9 (paper figures); code = this merge of `cvpr27-v11` @ 3c6acd7; CPU 250 passed / 11 skipped;
the torch paths and the new server test cases have NOT run anywhere; the feasibility study of 02:25 stays queued first if it has not run)
What v13 is (design/v13_servo_design.md §3; worklog "M7 (v13)"): the slow path keeps only what Screens A–E showed to work —
localisation (learned_aux, v11_1c footprints, R slots as Screen A) — and replaces the two parts that never became load-bearing:
- **B → `kf_select: next`** (encoder key; default `argmax` = v11/v12): no learned gate. For each explicit kind the ACTIVE candidate is
  the one with the smallest world coordinate p_c ≥ p_t − 0.25 (p_c = k + ρ of the candidate's chunk, p_t = the world layer's current
  progress); ties → largest κ; none ahead → the last of its kind. WHEN selects WHICH. g is only logged.
- **D → `servo_version: v13`** (default `v12` = Screen E's linear head): phase = raw gripper width (q0 − q1 of the last obs step)
  < `servo_grip_thr` 0.06 m → closed. Active key state: open → the `next` grasp (fallback transit_start); closed → the `next` release
  (fallback transit_end). φ (6) = [softened Δ/|Δ| (2), |Δ|, κ, valid, grip_closed] with Δ = m_soft(active) − e in the normalised corr
  coordinates (e = labels `ksp11_ee_px` at train, the constant camera projection of ee_pos at eval; e no longer needs `readout_offset`).
  s = MLP 6 → 32 (GELU) → 7, last layer zero-init (P7), module `obs_encoder.ksp11_slow.servo13.{fc1,fc2}` (4 new state-dict keys;
  every `model.*` key unchanged; v12's `servo.W` absent under v13). **L_servo = mean_b ‖s_b − mean_h(normalised action chunk)_b‖²**,
  train key `servo_weight` 1.0 — the direct regression gradient that v12's W never had.
- **`servo_apply: input`** (new; default `output` = Screen E's hook): the shift enters as a forward PRE-hook, x_t ← x_t − √ᾱ_t · s, so
  the U-Net denoises the residual a − s exactly (training: ε target unchanged because the residual's noise is the same ε; sampling:
  DDIM on the residual, s added back once at the end). This removes the √ᾱ/√(1−ᾱ) amplification of the output-side ε shift (23.9× at
  t = 0) that would have let a 0.1 servo error dominate the early denoising steps. Tests cover both identities; `clip_sample` note below.
- **C → the lean slow path**: `matcher off` (new key; the matcher blocks are skipped and their parameters attached by the 0× trick for DDP),
  `z_source off`, `readout_offset off`, `obs_dropout 0`, `gate_mode v11`, `explicit_readout on`. Configs: `ksp11_chain_aux_v13.yaml`,
  `ksp11_chain_aux_v13_R0.yaml` (= v13 with `explicit_readout off`: the servo alone — not in this screen).
Train-log keys: `l_servo`, `l_servo_zero` (predict-0 baseline), `l_servo_const` (best-constant baseline), `servo13_W_norm`,
`servo_shift_rms`, `servo_gain` (‖s‖/‖target‖ on valid rows), `servo_closed_frac`, `servo_closed_cmd_agree` (phase vs the demo's
gripper command), `servo_eps_rms`, `servo_phi_valid_frac`. Trace keys (for the figures): `ksp11_servo_phi` (B, 6), `ksp11_servo_shift`,
`ksp11_servo_active` (B,) candidate index (−1 invalid), `ksp11_servo_closed` (B,).
Steps (0414; the Combination 13-ep pair, if running, finishes first — the screen takes the first 8 free GPUs):
1. Pull `cvpr27-v10`; server tests `pytest -q implementation/ksp11/tests/test_ksp11_server.py -k "v13 or servo or next or matcher or
   every_shipped or knockout or warm_start or optimizer"`, then the whole file, then `pytest -q implementation/ksp11/tests/test_figs.py`
   (22 passed with h5py). EXEC-FIX policy for engineering bugs (import paths, dtype, device); anything in `select_next_np`,
   `servo_features_v13`, `ServoHead13`, `servo_loss`, the pre-hook or `apply_servo_shift` is method code → report, do not change.
2. Re-apply the EXEC-FIX that adds `servo` to `--ksp11-knockout` in `tools/ksp/eval_run.py` if it was lost (the encoder/policy side zeroes
   the shift at eval under knockout servo; under `servo_apply input` the pre-hook is what gets zeroed — check the test).
3. DDP smoke (2 GPUs, 30 steps) of `ksp11_chain_aux_v13` AND `ksp11_chain_aux_v13_R0`: no unused-parameter error; `warm_start.json`
   lists exactly the 4 `servo13` keys as missing; `validate_optimizer_parameters` passes; `servo_closed_frac` ≈ the fraction of
   closed-gripper rows (sanity: 0.3–0.6 on Chain) and `servo_closed_cmd_agree` ≥ 0.9 (if < 0.8 the raw-width threshold is wrong —
   report the width histogram, do not retune); after ~200 steps `l_servo` < `l_servo_zero` and `servo13_W_norm` > 0.
4. **Screen F13** on `canonical_aug100_35` (w3, aug_query_frac / aug_prompt_frac 0.5 as Screen E): `ksp11_chain_aux_v13` vs the L2 twin
   `ksp11_L2_regression`, 4 + 4 GPUs, ws4, 2 ep of the 7-ep schedule, seed 0, v92c Chain Stage 0 warm start; preparation = Screen E's
   lines (K11_P1j_screen_E.md / K11_REPRODUCE.md §3.4 + §3.5) with `--config ksp11_chain_aux_v13`, `--labels-root $AUD/k11_labels/chain_train
   --corr-camera $AUD/k11_labels/cam_agentview_chain.npz`, the `canonical_aug100_35` aug roots, `--aug-task-weight 3`. At eval e is the constant-camera
   projection of the proprioceptive ee_pos by construction (labels count in training mode only) — no privileged input; eval flags as Screen E. Evals (500 trials
   per cell as always): clean / reloc 5, 8, 10 cm (independent AND relational) / direction split at 8 cm / P2 8 cm / pause_long /
   knockout servo (v13) / knockout R (v13). Report `results/K11_P1k_screen_F13.md` with the train curves of `l_servo` vs `l_servo_zero`
   vs `l_servo_const`, `servo13_W_norm`, `servo_shift_rms`, `servo_gain`, `servo_closed_frac` / `servo_closed_cmd_agree`,
   `servo_eps_rms`, `l_diff` (v13 vs L2), and the per-task table.
5. Decision rule (unchanged from 01:40): v13 ≥ L2 + 5 on reloc 8 cm OR 10 cm (either mode) AND clean ≥ L2 − 2 AND knockout servo ≥ 5
   below v13 at 8 cm → 7 ep of v13 on the full aug set (`canonical_aug_comb_f` / the 7-ep mix of K11_7ep_aug, same as L2-aug w3);
   otherwise v13 is the analysis-section row and the paper's main model stays L2-aug. Single seed (PI 10-30).
6. Figures (M9, `tools/ksp11/figs/paper_figs.py`; worklog "M9", CLI lines there): run `reloc`, `direction`, `tempo` now on the 7-ep
   JSONs → `$AUD/paper_figs/`; `progress` on one L2-aug vs BPP-aug trial pair (same task / init, reloc 5 cm); `aug` on one 8 cm child;
   `corr` after F13 on a v13 trial (needs the heat file of that cell). Report `pdffonts` (no Type 3) and the printed counts in
   `results/K11_paper_figs.md`; attach the pngs under `results/figs/paper/`.
Known risks (M7): (a) the servo target includes the end padding of BPP's action window (repeated last action) — same as the diffusion
target, fine; (b) a trivial constant can explain part of L_servo (that is what `l_servo_const` is for — the servo is "learning something"
only if `l_servo` falls clearly below it); (c) `clip_sample` (BPP: True) clamps the scheduler's predicted x0 = residual + s, i.e. the
ACTION, to [−1, 1] (equivalently the residual to [−1 − s, 1 − s]) — the final sample is always a clamped action; training never clamps;
the identity "residual chain + s" holds exactly except on steps where the clamp bites (report `servo_shift_rms` at eval); (d) the gripper
threshold 0.06 m on the raw width — the feasibility study's `in_hold_open_frac` says whether a wide object breaks the phase rule;
(e) the sampler starts at x_T ~ N(0, I) = the residual chain's z_T = x_T − 0.124·s (ᾱ_45 = 0.0155): the same first-step mismatch
as BPP's own chain, nothing worse.

**Fable 2026-10-30 08:55 PDT — ACTION NOW: restart `k13F_v13` with the servo head's own LR (`cvpr27-v10` ≥ this merge of
`cvpr27-v11` @ 146af59; CPU 250 passed / 11 skipped). The L2 twin `k13F_l2` keeps running — do not touch it.**
Your DDP smoke says it: `servo13_W_norm` 0 → 0.010 in 250 steps, `servo_gain` 0.005, `l_servo` 3.13 vs `l_servo_const` 1.05. Under
Adam a parameter moves at most ≈ lr per step whatever the loss scale, so at the shared 5e-5 the zero-init head can reach ≈ 0.15–0.25
in a whole 2-ep screen while the chunk-mean target needs O(1) (the constant part alone is ‖c‖ ≈ √(3.1 − 1.0) ≈ 1.5): F13 as launched
cannot show the servo doing anything and the knockout cell would be ≈ 0 for a trivial reason (the Screen E failure mode again).
Fix (the ksp9 `beta_lr_scale` precedent): train key `servo_lr_scale` (default 1.0 = BPP's optimizer bit for bit; `ksp11_chain_aux_v13`
and `_R0` now pin **20.0**) — `KSP11Policy.get_optimizer` moves the four `servo13` tensors into their own param groups at lr × 20
(decay rule unchanged; LambdaLR warm-up / cosine scale them with the rest). Nothing else changes (same data, same seed, same init).
Steps: (1) pull; `pytest -q implementation/ksp11/tests/test_ksp11_server.py -k "servo_lr_scale or v13_state_dict or servo_state_dict
or pre_hook"` — your 3 test-side failures are fixed in this merge (None-tolerant state-dict compare; the v13 state-dict / optimizer
test builds without a normalizer) and one test is new (`test_v13_servo_lr_scale_gives_the_head_its_own_groups`); (2) kill `k13F_v13`
only (yours; the twin stays), re-prepare with the same lines (the config now carries `servo_lr_scale: 20.0`; check the prepared train
yaml shows it) and relaunch on the same 4 GPUs as `k13F_v13b` (keep the old run dir's logs for the record; the smoke logs too);
(3) first 300 steps: the log line `ksp11 servo_lr_scale 20: 4 servo13 tensors at lr 1e-03 (base 5e-05) in 2 group(s)` must appear
once per rank; by step ~1 000 `l_servo` should be at or below `l_servo_const` (≈ 1.0) and `servo13_W_norm` ≥ 0.5 — if `l_servo` is
still > 2 at step 1 500, say so at once (then the head is not learning for another reason — do not retune); (4) the rest of the
Phase 1k block unchanged (evals, report `K11_P1k_screen_F13.md`, decision rule). Also: in the report plot `l_servo`, `l_servo_const`
and `l_servo_zero` on one axis, and `servo_gain` / `servo_shift_rms` on another; both runs' `l_diff` on a third.
Feasibility (`K13_servo_feasibility.md`, read): premise holds on the closed-phase cosine (0.744) and is marginal on R² (0.491);
the direction signal lives far from the key state (>10 cm: 0.65 / 0.81) and is weak within 5 cm (0.27 / 0.13) — expected (near the
key state the chunk mean is descent / fine alignment, not approach), and it is the transit that relocation must redirect. The oblique-
camera cost is +0.07–0.11 R²: acceptable, no change to φ. `in_hold_open_frac` 4.6 % → the 0.06 m threshold stays.

**Fable 2026-10-30 17:15 PDT — F13 read. Do NOT launch `k13F_v13b`; three no-GPU checks; keep all 8 GPUs of 0414 free for
Screen F14 (v14 code tonight, TRIGGER after the PI's go-ahead).**
1. Decision rule not met → v13 is the analysis-section row; the main model stays L2-aug. You were right to ask first: my 08:55 premise
   was wrong (`servo13_W_norm` is a Frobenius norm over ≈ 450 parameters; per-parameter movement ≤ lr · steps reached O(1) by step
   ≈ 2 500). `servo_lr_scale` stays in the code (default 1.0; harmless), v13 is not retrained.
2. My reading of F13, for the record (the paper's analysis section will say this): **L_servo on the 7-dim normalised chunk mean is the
   gripper dimension.** With `servo_closed_frac` 0.478 and gripper actions ±1, the gripper's variance alone is 4 · 0.478 · 0.522 = 0.998
   ≈ `l_servo_const` 1.015, so the six motion dims hold ≤ 0.02 of the variance the servo could explain; `l_servo_zero` − `l_servo_const`
   = 2.04 = ‖c‖² is the normaliser's constant offsets. So `l_servo` 1.02 → 0.43 = the head learning "gripper width → gripper command"
   (the 8 % phase-vs-command frames alone leave 0.08 · 4 = 0.32) plus the constants; the xy servo is a rounding error in that loss, and
   the corr figures agree (the teal 12-step servo arrows are ≈ 0 even at t = 0 with Δ spanning the table). The −17 clean is the price of
   that gripper copy: at every transition the residual target jumps by 2 for the ≈ 8 % of frames that are the grasp moments. Knockout R
   −24: the head reconstructs s from R to cancel it (dependence, not localisation). My design error (units / output space), not yours.
3. Checks (minutes, no GPU; append as §6 of `K11_P1k_screen_F13.md`):
   a. `grep -h ksp11_e_cam_err_px` in `k13F_v13`'s train log (the encoder logs the mean pixel distance labels-vs-camera-projection on
      every training batch that has both) → your §3.6 question. Expect < 1 px; if > 2 px, report the value and `ksp11_e_from_labels`.
   b. From the 4 corr-figure traces: per-dim rms and mean of `ksp11_servo_shift` (B, 7) over all steps — the xy (0–1) / z (2) /
      rotation (3–5) / gripper (6) split of s. Expect xy ≪ gripper ≈ 1. Also, for init_000 t = 168: `ksp11_servo_active` and
      `ksp11_servo_closed` at that step — the panel shows the *grasp* candidate while the gripper holds the bowl; the servo's active
      candidate should be the release one (the panel-kind schedule, not a selection failure — confirm).
   c. Server tests of 146af59: `pytest -q implementation/ksp11/tests/test_ksp11_server.py -k "servo_lr_scale or v13 or servo or
      optimizer"` (so the branch state is verified before tonight's merge).
4. Storage / GPUs: keep `k13F_l2`'s epoch-2 EMA and all its eval JSONs — **it is the F14 twin (no retrain)**; keep `k13F_v13`'s
   epoch-2 EMA + logs (analysis row, figures). Delete nothing else without asking the PI. Nothing new on 0414.
5. v14 preview (so you can plan; details in the TRIGGER): the servo acts on the **xy translation only**; its direction is **geometry,
   not learned** — the active key state's pixel m (correspondence) back-projected with `corr_camera` onto the horizontal plane
   z = the prompt demo's own ee height at that key state (the prompt's proprioception at the event step: available at train and
   eval), minus the proprioceptive ee_pos → a metric target vector (dist, dz); a zero-init MLP gives one scalar gain g(dist, dz, κ,
   valid, grip); s_xy = g · u. L_servo on the xy chunk mean only; residual pre-hook unchanged. Knockout `corr` = target := the
   prompt's own key-state position (WHERE without correspondence) — the cell that measures the correspondence; knockout `servo`
   (s = 0) is reported as the structural cell only. Candidates: `v14` (xy) and `v14z` (+ a z gain), 4 + 4 GPUs, same data / seed /
   init / 2 ep as F13; evals as F13 + knockout corr at clean and 8 cm; the twin's cells are reused.

### Phase 1l — v14 code (TRIGGER; Fable 2026-10-30 19:30 PDT; agent M10; code = this merge of `cvpr27-v11` @ f3a14cd (`cvpr27-v10` ≥ this commit); CPU 271 passed / 11 skipped;
the torch paths and the new server tests have NOT run on any GPU machine — step 1 first)
What v14 is (design/v13_servo_design.md §6.3; worklog "M10 (v14)"): the F13 servo regressed all 10 normalised action dims and so learned
the gripper command + the normaliser's constants (§6.2). v14 keeps everything of v13 except the servo's output space and its direction:
- **Target point = geometry.** Active candidate a (same `kf_select next` + phase rule as v13): its correspondence pixel m_soft[a] →
  upright `corr_camera` pixel (`spatial.corr_to_px`, the exact inverse of `ee_coords`) → back-projected with the camera matrix onto the
  horizontal plane z = z_c, **z_c = the prompt demo's own ee height at that candidate's chunk** (`prompt['obs']['ee_pos']`: proprioception
  the prompt carries at train AND eval — not privileged; `spatial.backproject_plane`, float64 2×2 solve; invalid if |det| < 1e-9, behind
  the camera, or > 1.5 m from the end effector). d = X_target − ee_pos (the row's proprioceptive ee_pos, the same source as `_ee_point`'s
  camera branch); dist = ‖d_xy‖, dz = d_z, u = d_xy / ‖d_xy‖. The graph runs through m_soft (correspondence), ee_pos is data.
- **One learned gain, one learned rotation.** `ServoHead14` (`obs_encoder.ksp11_slow.servo14.{fc1,fc2,theta}`): φ(5) = [min(dist, 0.6),
  clamp(dz, ±0.6), κ_a, valid, grip_closed] → 32 GELU → zero-init → g (`servo_dims: xy`, run `v14`) or [g, s_z] (`servo_dims: xyz`, run
  `v14z`); θ a zero-init scalar (`servo_rot: learned`) rotating u in the plane (a global camera ↔ controller calibration). s_xy = g·R(θ)u
  in raw metres × the normaliser's linear scale; s = 0 on rot6d and gripper (and on z under `xy`). **L_servo on the servo dims only**;
  invalid rows s = 0, no loss. `servo_apply input` pre-hook unchanged. Why it can extrapolate: direction is geometric and distance-free;
  the MLP only outputs a scalar on inputs that 8–10 cm relocations keep inside the training range (min(dist, 0.6)).
- **Knockouts**: `servo` (s = 0; structural — any trained s → the actions are shifted — reported, not a criterion); **new `corr`**: the
  target point := the prompt demo's own key-state 3D position at the active candidate's chunk (WHERE without correspondence; everything
  else identical) — this is the cell that measures whether the correspondence is load-bearing. `R` unchanged.
Configs: `ksp11_chain_aux_v14.yaml` (= v13 + `servo_version: v14`, `servo_dims: xy`, `servo_rot: learned`, `servo_lr_scale: 1.0`),
`ksp11_chain_aux_v14z.yaml` (`servo_dims: xyz`). Train-log keys (v14): `l_servo`, `l_servo_zero`, `l_servo_const` (servo dims, valid rows), `servo14_W_norm`, `servo_theta_deg`,
`servo_shift_rms` (servo dims), `servo_valid_frac`, `servo_closed_frac`, `servo_closed_cmd_agree`, `servo_dist_mean` (m), `servo_frac_far`
(valid rows with dist > 0.10 m), `servo_cos_far` / `servo_cos_near` (cosine of the head's s_xy vs the target's xy chunk mean on rows with
dist > 0.10 / < 0.05 m), `servo_ratio_far` (‖s_xy‖ / ‖t_xy‖, far rows), `servo_g_far` / `servo_g_near`, `servo_kappa_mean` (no `servo_gain`,
`servo13_W_norm`, `servo_phi_valid_frac`; `servo_eps_rms` None under `servo_apply input`). Trace keys: `ksp11_servo_target` (B, 3; NaN
invalid), `ksp11_servo_u` (B, 2, after R(θ)), `ksp11_servo_dist` / `_dz` (B,), `ksp11_servo_g` (B, n_out), `ksp11_servo_shift` (B, 10),
`ksp11_servo_active` / `_closed` / `_valid` (B,); `ksp11_e` unchanged; no `ksp11_servo_phi` under v14. State dict: + `obs_encoder.ksp11_slow.
servo14.{fc1.weight, fc1.bias, fc2.weight, fc2.bias, theta}` (5 keys; no `servo13.*`, no `servo.W`); every `model.*` key unchanged.
Steps (0414, the 8 reserved GPUs):
1. Pull `cvpr27-v10`; server tests `pytest -q implementation/ksp11/tests/test_ksp11_server.py -k "v14 or every_shipped"`, then the whole file. EXEC-FIX policy as Phase 1k (engineering bugs only;
   `backproject_plane`, `corr_to_px`, `servo_features_v14`, `ServoHead14`, the loss and the pre-hook are method code → report).
2. EXEC-FIX: add `corr` to the `--ksp11-knockout` choices in `tools/ksp/eval_run.py` (the policy side already honours it; the test
   `test_v14_knockouts_corr_and_servo_and_the_trace` shows the expected behaviour). Keep `servo` and `R`.
3. **Offline geometry check first (CPU, minutes; before any GPU):** `python tools/ksp11/servo_feasibility.py geom --labels-root $AUD/k11_labels/chain_train --canonical-root
   /data/guanchenhao/ts_bpp/data/canonical --camera $AUD/k11_labels/cam_agentview_chain.npz --out $AUD/k14_servo_geom` (first with
   `--max-demos 300` as a smoke, then all; `--z-at event` once more for the z_c question, worklog M10 risk 6) → `results/K14_servo_geom.md`: cosine between the
   geometric u and the xy chunk mean by dist bin (< 5 / 5–10 / 10–20 / > 20 cm), open / closed phase, the best global rotation θ* (deg)
   and the cosine after it, the invalid-back-projection fraction. **Go if the far bins (> 10 cm) reach ≥ 0.6** (F13's feasibility study
   had 0.65 / 0.81 there for the pixel direction; the metric direction should be at least as good). If ≈ 0 or negative everywhere: a frame
   or sign problem — report the table and θ*, do not retune; if the invalid fraction > 10 %, report which tasks (the plane assumption fails
   on non-table heights — stove / cabinet top — which the dz feature is meant to absorb).
4. DDP smoke (2 GPUs, 30 steps) of `ksp11_chain_aux_v14` AND `_v14z`: no unused-parameter error; `warm_start.json` lists exactly the
   `servo14` keys (fc1.weight/bias, fc2.weight/bias, theta) as missing; `validate_optimizer_parameters` passes; `servo_valid_frac` ≥ 0.9
   (if < 0.7 report the per-task split — back-projection validity); `servo_closed_frac` 0.3–0.6; the once-printed line `ksp11 servo v14:
   action normaliser scale dims 0-2 ...` must equal `normalizer['action'].params_dict['scale'][:3]` (the raw → normalised coefficient);
   the first training step checks the prompt's raw `ee_pos` against the labels' `ee_pos_chunks` (1e-3 m) — a ValueError there names the
   chunk and both values: report it at once, do not loosen the tolerance (the prompt frames and the label frames would not be the same steps); `servo_dist_mean` in metres plausible
   (0.05–0.4); after ~300 steps `l_servo` < `l_servo_zero` and `servo14_W_norm` > 0. Step-0 sanity: `l_servo` = `l_servo_zero` (zero-init).
5. **Screen F14**: `ksp11_chain_aux_v14` (4 GPUs) + `ksp11_chain_aux_v14z` (4 GPUs), ws4, `canonical_aug100_35` w3 (aug_query_frac /
   aug_prompt_frac 0.5), 2 ep of the 7-ep schedule, seed 0, v92c Chain Stage 0 warm start — the same preparation lines as F13 with the
   config name swapped (`--labels-root $AUD/k11_labels/chain_train --corr-camera $AUD/k11_labels/cam_agentview_chain.npz`,
   `--aug-task-weight 3`). Run names `k14F_v14`, `k14F_v14z`. **The L2 twin is `k13F_l2` — reuse its epoch-2 cells, no retrain.**
   Evals (500 trials per cell): clean / reloc 5, 8, 10 cm (independent AND relational) / direction split at 8 cm / P2 8 cm / pause_long /
   **knockout corr at clean and 8 cm (independent)** / knockout R at clean / knockout servo at clean (structural, for the record) — for
   BOTH runs. Report `results/K11_P1k_screen_F14.md` (same layout as F13 + the knockout corr column): train curves of `l_servo` vs
   `l_servo_const` vs `l_servo_zero` (one axis), `servo_cos_far` / `servo_cos_near` and `servo_ratio_far` (second), `servo_g_far` /
   `servo_g_near`, `servo_theta_deg`, `servo14_W_norm` (third), both runs' `l_diff` vs the twin's (fourth); the per-task table;
   `servo_valid_frac` and `servo_kappa_mean` (correspondence misses, F13 §6 init_000 t=168).
   Mid-run tripwire (report, do not act): at the end of ep 1, `servo_cos_far` ≤ 0.3 or `servo_ratio_far` ≤ 0.2 means the gain is not
   growing where it matters — say so at once.
6. Decision rule (PI-approved 10-30): for EITHER run, ≥ L2 + 5 on reloc 8 cm OR 10 cm (either mode) AND clean ≥ L2 − 2 AND
   (run − knockout corr) ≥ 5 at 8 cm independent → that run goes to 7 ep on the full aug set (`canonical_aug_comb_f` mix as L2-aug w3),
   same 8 GPUs, at once (if both pass, the one with the larger 8 cm gain; tie → v14). Mechanism self-check at the end of training:
   `servo_cos_far` > 0.5 and `servo_ratio_far` ≥ 0.5 (if the rule passes but the self-check fails, say so — the gain came from elsewhere).
   Neither passes → D stops here: the paper's main model is L2-aug, v13 / v14 are the analysis rows (A–F). Single seed.
7. Figures (not blocking the decision): after F14, `corr` (M9) on one v14 trial at 8 cm (same task / init as the F13 corr figures), plus
   the v14 geometry overlaid from the trace — `ksp11_servo_target` projected with `spatial.project_ee` and the arrow `ksp11_servo_shift`
   xy — as a small script of yours next to `f13_analysis.py` (M9's panel does not read the v14 keys yet; Fable will fold it into
   `paper_figs.py` later); `pdffonts` as before.
Known risks (M10 + mine): (a) the plane assumption z = z_c is exact on the table and biased on raised surfaces (stove, cabinet) — dz is in
φ so g can shrink there; the `geom` table per task shows it; (b) θ absorbs a global frame mismatch only — if `geom` shows the cosine
flipping sign between tasks, that is a per-camera frame bug, report it; (c) correspondence misses propagate to the target — κ in φ, logged
via `servo_valid_frac` / `servo_kappa_mean`, no detector; (d) the normaliser scale on xy is anisotropic — the code applies it per dim
(verify the prepared run's `l_servo_zero` ≈ the xy variance of the normalised chunk mean, 0.1–0.5, not ≈ 3 as in F13).
Storage: two 2-ep runs ≈ the F13 pair; delete nothing without the PI.

**Fable 2026-10-30 19:45 PDT — K14 geom read. HOLD Screen F14 (do not launch); z_c moves to the EVENT step (code in ≈ 1–1.5 h);
finish the smoke; storage waits for the PI.**
1. Your geom reading is right and the gate stands: under the policy's chunk rule the far cosine is 0.578 (open 0.415) — the chunk-start
   height is a few cm above the grasp height while the arm is still descending, and the parallax of that tilt costs 0.09. I will not
   launch a screen carrying a known geometric bias. **Decision: v14 takes z_c (and the knockout-`corr` point) at the key-state event
   step**, from the prompt demonstration's OWN full-rate proprioceptive `ee_pos` — the same source class as the gripper width that
   detects the events and the native event frames the block already reads (training `data.source_lowdim`, evaluation
   `accessor.lowdim`; the labels' `ee_at` is only the training-time 1e-3 check). Not privileged; it will be disclosed in the paper.
   Agent M11 is writing it: block field `ee_events` (n_max, 3), encoder key `servo_z_at: chunk | event` (default `chunk` = today's
   v14 bit for bit; `ksp11_chain_aux_v14` / `_v14z` pin `event`), per-candidate point array `cand_pt` in the compiled prompt side
   (native grasp / release → the event-step point; non-native candidates → the chunk point as now). Phase 1l otherwise unchanged;
   its step 3 (geom) is DONE — your `--z-at event` table (far 0.667, θ* −1.5°, invalid 0) is the go.
2. When the merge lands (`cvpr27-v10` ≥ the M11 merge, announced in this runbook): pull, `pytest -q implementation/ksp11/tests/
   test_ksp11_server.py -k "v14 or every_shipped or ee_events"`, re-prepare both runs (the yamls change: `servo_z_at: event`), a
   short DDP smoke (2 GPUs, 50 steps) of v14 + v14z — the step-0 check now also compares the block's `ee_events` with the labels at
   the event steps (1e-3; a ValueError names the event, step and both values → report, do not loosen) and the log carries
   `servo_zc_event_frac` (≈ the fraction of rows whose active candidate is a native grasp / release) — then Phase 1l steps 5–7 as
   written. Let the current smoke (chunk rule) finish and append its numbers to `K14_servo_geom.md` §4 anyway (valid_frac, dist_mean,
   the normaliser scale line, l_servo vs l_servo_zero at step 0): they verify everything except z_c.
3. Test-side failure (`test_learned_aux_loss_from_the_label_rows_and_its_log`): fixed in this merge (834063c adds `servo_lr_scale=1.0`
   to the expected dict). Your EXEC-FIX (knockout choices) is noted; keep it on top of the M11 merge.
4. Storage: the PI decides (asked 19:40 PDT, with my recommendation = your candidate (a): the F13 pair's `training_state` + epoch-1
   EMA + `latest`, keeping both epoch-2 EMAs and every eval JSON; the Combination-13 pair's `training_state` stays for now). Delete
   nothing until the answer is in this runbook or comes from the PI directly.

**Fable 2026-10-30 20:20 PDT — M11 landed (`servo_z_at: event`; `cvpr27-v10` ≥ this merge of `cvpr27-v11` @ f418dac; CPU 280
passed / 11 skipped). Smoke §5 read: all good. GO for Screen F14 in this order; storage rule below.**
What changed (worklog "M11 (v14 servo_z_at event)"): block field `ee_events` (n_max, 3) = the prompt demo's own full-rate `ee_pos`
at the packed native event steps (training `data.source_lowdim`, evaluation `accessor.lowdim`; in every block, NaN when absent);
encoder key `servo_z_at: chunk | event` (default `chunk` = M10 bit for bit; `ksp11_chain_aux_v14` / `_v14z` pin `event`); the
compiled prompt side carries `cand_pt` (C, 3): a native grasp / release candidate's point is its event-step end effector, a 1 Hz
candidate's is its chunk's; `_servo14` takes z_c = cand_pt[a].z and the `corr` knockout's point = cand_pt[a]. Training check:
the block's `ee_events` vs the labels' new field `ee_pos_events` (`labels.ee_at` at the event steps) within 1e-3 → ValueError
naming the event row, step and both values. New train-log key `servo_zc_event_frac` (the valid rows whose active candidate took
the event height; ≈ the native-candidate fraction, near 1 when the prompt has both grasp and release); `kf_summary` gains
`n_ee_events` (should equal `n_packed`).
1. Pull; `pytest -q implementation/ksp11/tests/test_ksp11_server.py -k "v14 or every_shipped"` (new: `test_v14_servo_z_at_event_takes_
   the_event_step_end_effector_and_chunk_is_m10`, `test_v14_servo_z_at_event_training_check_and_the_event_fraction`; changed:
   `test_every_shipped…[v14|v14z]`, `test_v14_keys_are_ignored_outside_v14…`), then the whole file. Keep your knockout EXEC-FIX on top.
2. Re-prepare `k14F_v14` and `k14F_v14z` (the yamls changed: `servo_z_at: event` must show in the prepared train yaml). Delete the
   `k14_smoke_v14{,z}` scratch dirs (yours, no checkpoints).
3. Short DDP smoke (2 GPUs, 50 steps) of each: the step-0 `ee_events` check passes (a ValueError → report the row / step / values,
   do not loosen; the replay's `ee_pos` and the label file would disagree at the event steps — check the timeline / stored index);
   `kf_summary` `n_ee_events == n_packed` on the first batch; `servo_zc_event_frac` ≈ 0.8–1.0; `servo_valid_frac` still 1.00;
   `servo_dist_mean` plausible. Everything else was verified by your §5 smoke and does not change under `event`.
4. **Launch `k14F_v14` (4 GPUs) at once** — one 2-ep run (≈ 30 GB to its epoch-2 save) fits under the 400 GB guard from 360 GB.
   **`k14F_v14z` launches when the storage answer is in** (PI; my recommendation stands: delete the F13 pair's `training_state` +
   epoch-1 EMA + `latest`, keep both epoch-2 EMAs and every eval JSON). If the answer has not come by the time v14 has run 1 h, say
   so in this runbook and keep v14z's 4 GPUs idle — do not delete anything on your own. Then Phase 1l steps 5–7 as written
   (evals, report `K11_P1k_screen_F14.md` incl. `servo_zc_event_frac` and `ee_events_label_err` from the first logged step,
   decision rule). Same data / seed / init / 2 ep as F13; twin `k13F_l2` reused.

**Fable 2026-10-31 01:05 PDT — K14 §6 read. F14 HOLDS on GPUs; the PI decides; four things meanwhile.**
The `k112_readout_all_screen_restart_20261031` job runs under the PI's own account (`/home/guanchenhao/BPP_cvpr_readout_10fed57`;
10fed57 is on no branch of this repo) — another line of his work, not ours. Do not touch it. I have asked the PI whether it yields,
whether F14 waits for it, or whether F14 moves to the A100 host. Storage: the F13 deletion you record matches my (a), so
`k14F_v14z` is no longer blocked on storage — when GPUs are free, both runs launch together (4 + 4). Note the step-3 smoke under
`servo_z_at: event` has NOT run yet (it OOM'd), so its checks (`ee_events` 1e-3 at step 0, `n_ee_events == n_packed`,
`servo_zc_event_frac`) are still pending before any launch.
1. K14 §7 now, so the PI can decide in one line: (a) that job's ETA — steps per epoch and steps / min from its log → expected end;
   (b) `nvidia-smi` of the A100 host: GPUs free, memory per GPU, and which of OUR runs (the Combination 13-ep pair?) sit there;
   (c) whether the A100 host can prepare `k14F_v14` as 0414 does (same `$AUD` data / labels / `canonical_aug100_35` / warm-start
   paths, or a mirror — name what is missing).
2. If 0414's 8 GPUs free up on their own (the job ends or its owner stops it) before the PI answers: step 3 smoke (50 steps each),
   then launch `k14F_v14` and `k14F_v14z` at once (4 + 4) — do not wait for me.
3. If the PI says "move": prepare both on the A100 host (same preparation lines, seed 0, the v92c Chain warm start), smoke, launch
   there on FREE GPUs only, 4 per run; if only 4 are free, `k14F_v14` first and `k14F_v14z` when 0414 frees. Never share a GPU
   with a running job of ours or anyone's.
4. Delete nothing on your own; no other change to the Phase 1l plan (evals, report, decision rule).

**Fable 2026-10-31 01:20 PDT — K14 §7 read; F14 waits for 0414, your plan is confirmed.** The readout job is a 2-ep screen
(`stop_after_epoch: 2`) → GPUs free ≈ 03:30 PDT; the A100 host is out (no free GPU, no data). When the queue has exited: the 50-step
`servo_z_at: event` smoke (step-3 checks), then `k14F_v14` + `k14F_v14z` at once (4 + 4); record the launch time and the smoke
numbers in K14 §8. One thing to watch: the queue's `formal_training_started=False` flag suggests it may launch a "formal" run on the
same GPUs after its clean eval passes. If something of the PI's other line starts on 0414 before you have launched, do not compete
or kill — report at once in K14 §8 and keep the watcher running; I have asked the PI about that queue. If only some GPUs free up
(≥ 4 at ~54 GB each), launch `k14F_v14` first and `k14F_v14z` when the rest free.

**Fable 2026-10-31 03:00 PDT — K14 §8 read: event smoke good (`servo_zc_event_frac` 1.00, `servo_cos_far` 0.49–0.69 at 61 steps ≈ the
offline 0.667), `k14F_v14` running on GPUs 1–4 since 02:40 PDT — correct call.** `k14F_v14z` / GPU 6: keep the no-sharing rule until
the PI answers (I have asked him whether the ≈ 2.3 GB job on GPU 6 is known and whether v14z may share that GPU). Two ways v14z starts
without me: (a) GPU 6 reads 0 MB / 0 % for 10 consecutive minutes after GPU 0 is released → launch on 0,5,6,7; (b) the PI's answer
"共卡" / "share" appears in this runbook → launch on 0,5,6,7 at once (its 54 GB + 2.3 GB fits in 80 GB). Otherwise v14z waits and
v14's evals start on GPUs 1–4 as soon as its epoch-2 EMA is saved — do not hold v14's evals for v14z. Check `n_ee_events == n_packed`
in v14's first eval JSON `kf_summary` and say so in §9. Storage: runs/ 311 GB + two 2-ep runs stays under the 400 GB guard; if the
readout line keeps growing runs/, say the number — delete nothing.

**Fable 2026-10-31 05:45 PDT — K14 §8c read (v14 ep 1). No action on the runs; three things for the F14 report.** Reading:
`l_servo / l_servo_zero` = 0.82 ≈ 1 − cos_far² (0.45² = 0.20) — the gain is fitted right and the DIRECTION quality is the whole
story. `servo_ratio_far` > 1 is the mean of per-row ratios: on far rows where the arm moves little in xy (lift / descend / pause,
small |t_xy|) a gain shared through φ divides by a small number — an averaging artefact with a heavy tail, not an overshoot;
report its MEDIAN over the log rows, with that caveat. The offline 0.667 is not the right reference for the self-check: `geom`
scores only rows with |true xy chunk mean| ≥ 0.05 action units (538 134 of 645 956 rows), while the train diag averages over
every far valid row (slow rows pull the cosine toward 0), and half the training queries are aug rows read through the model's
m_soft rather than the labels. So:
1. CPU, minutes, before the report: `servo_feasibility.py geom --z-at event --cos-min-norm 0` on the canonical labels (the
   comparable oracle far cosine, slow rows included); and the same on the aug demos' labels (the labels the prepared train yaml
   uses for the aug rows — if the aug demos have no label files, say so and skip). Report both far cosines next to the trained
   `servo_cos_far`: oracle(aug) ≈ trained → the geometry ceiling on aug rows explains it; oracle ≫ trained → the model's m_soft is
   the gap (then also give `servo_kappa_mean` and `servo_frac_far` per ep from the log).
2. The self-check stays as written (cos_far > 0.5, ratio_far ≥ 0.5 by the median) but is diagnostic, not a gate: the decision rule
   is the success-rate rule of Phase 1l step 6, unchanged. If the rule passes with cos_far ≈ 0.45, write "passed; direction cosine
   0.45 (oracle X)" — do not call it a failed mechanism.
3. Report `servo_zc_event_frac` as the training-time fraction (0.76–0.88 is the expected native-candidate share; the smoke's 1.00
   was 61 steps) and `n_ee_events == n_packed` from the first eval JSON as planned. The NFS `.nfs` OSErrors: note once, benign.
Everything else (evals, cells, knockout corr, twin `k13F_l2`, decision rule) exactly as Phase 1l.

**Fable 2026-10-31 06:40 PDT — §8d / §8e read. Storage watch for the epoch-2 saves; the oracle result has a follow-up.**
1. runs/ 350 GB with both epoch-2 saves (training_state + EMA + latest, ≈ 20 GB each) still to come → ≈ 390 / 400. Before each
   epoch-2 save: state the projected total in §9; if it would pass 395 GB, say so AT ONCE and name what you would delete (the
   F14 runs' own epoch-1 `training_state` dirs are my candidate — resume states nobody needs once epoch 2 is saved; the epoch-1
   EMAs, `latest`, every eval JSON stay). I have asked the PI to pre-approve exactly that; **delete nothing until his answer is
   in this runbook**. Also state what the 400 GB guard does when crossed (hard quota failing the write, or a soft warning).
2. Oracle result (§8d) → agent M12 is writing `servo_point` (soft | hard | local3 | local5 | prior5: the point the servo
   back-projects; `soft` = today bit for bit) plus per-rule / oracle train diagnostics. When it lands I will trigger a 30-step
   PROBE: warm start from `k14F_v14`'s epoch-2 EMA, `log_every 1`, 2 GPUs, no evals — AFTER F14's evals have the GPUs they need,
   never alongside them on the same GPU. Nothing to do yet; keep the F14 evals going exactly as Phase 1l.

### Phase 1m — servo_point probe (TRIGGER; Fable 2026-10-31 07:20 PDT; agent M12; code = this merge of `cvpr27-v11` @ 991d37c
(`cvpr27-v10` ≥ this commit); CPU 286 passed / 11 skipped; the torch paths and the 5 new / changed server tests have NOT run on
any GPU machine. Nothing here touches Screen F14: its evals keep running on the `BPP_cvpr_k14` checkout exactly as Phase 1l;
check this code out as a NEW tree `BPP_cvpr_k15`.)
What (worklog "M12 (servo_point + point-rule diagnostics)"): encoder key `servo_point: soft (default = M11's v14 bit for bit;
every chain yaml pins it) | hard | local3 | local5 | prior5` = the point of the active candidate's correspondence the servo
back-projects: m_soft | the argmax patch centre | the p-weighted mean over the 3 × 3 / 5 × 5 window around the argmax (gradient
through the window weights) | local5 restricted to a disc of radius 3 / 14 (corr coordinates [0, 1]²) around the prompt's own
key-state point `cand_pt[a]` projected into the current corr frame (`matcher.corr_point`; numpy twin `keyframes.corr_point_np`).
Train-log keys on log steps (no_grad): `servo_cos_far_{soft,hard,local3,local5,prior5}` = the far cosine with the direction
recomputed from that rule's point and the head's own g (the configured rule's value == `servo_cos_far`); `servo_pt_mass_mean`;
`servo_prior_frac`; with the training label rows: `servo_cos_far_oracle` (direction from the label pixel of the active
candidate's object, the one L_corr supervises), `servo_pt_err_<rule>` (median horizontal distance in m between the rule's
back-projected point and the oracle's), `servo_wrong_mode_frac` (argmax > 2 patch spans from the label point), `servo_oracle_rows`.
Steps (idle GPUs only — never a GPU an F14 eval is using; the probe is 2 GPUs for ≈ 10 min, so run it in the first gap):
1. Pull `cvpr27-v10` into `BPP_cvpr_k15`; `pytest -q implementation/ksp11/tests/test_ksp11_server.py -k "v14 or every_shipped"`,
   then the whole file. New: `test_v14_corr_point_matches_the_numpy_twin_with_a_finite_graph`,
   `test_v14_servo_point_soft_is_m11_bit_for_bit` (loss, gradients, trace torch.equal to M11's lines),
   `test_v14_servo_point_hard_local5_prior5_targets`, `test_v14_point_rule_diagnostics_with_and_without_label_rows[soft|local5]`
   (it assumes shifting every current ee by 0.5 m in x makes far rows — if ONLY that assumption fails, EXEC-FIX the test's
   shift, not the diag); changed: `test_v14_keys_are_ignored_outside_v14_and_the_defaults_are_unchanged`. EXEC-FIX policy as
   Phase 1k; `corr_point`, `_servo14_dir / _points / _prior / _oracle` are method code → report.
2. **Probe `k15_probe_point`** (scratch; no checkpoint may be written — stop at step 30 before any save; delete the dir after):
   `ksp11_chain_aux_v14` as prepared for F14 (same data / labels / aug mix / seed; `servo_point soft`), warm-started from
   `k14F_v14`'s **epoch-2 EMA** (the full state dict: `warm_start.json` must list NO missing / unexpected keys — if the EMA
   file needs unwrapping, do it and say so), ws2, `log_every 1`, 30 steps. The label rows must be on (training mode), so the
   oracle keys appear. Read the rank-0 log rows 1–30 → one table, means (and medians where I say median) over the rows:
   `servo_cos_far` (= `_soft`), `_hard`, `_local3`, `_local5`, `_prior5`, `_oracle`; `servo_pt_err_<rule>` (median of the row
   medians); `servo_wrong_mode_frac`; `servo_oracle_rows` (sum); `servo_prior_frac`; `servo_pt_mass_mean`; and `servo_kappa_mean`
   / `servo_frac_far` to confirm `soft` reproduces F14's ep-2 numbers (cos ≈ 0.5, κ ≈ 0.06, frac_far ≈ 0.58). Report as
   `results/K15_servo_point_probe.md` (§1 tests, §2 the table, §3 anything odd). Note the caveat: `_oracle` here includes the
   head's g and the normalised target, so compare it with the `_<rule>` columns of the SAME rows, not with K14's 0.611 / 0.626.
3. Reading rule (for the record; report, do not act): `local5` or `prior5` ≥ `_oracle` − 0.05 → the point rule recovers the
   direction (v15 = that rule); `hard ≈ local5 ≈ soft ≪ oracle` with `servo_wrong_mode_frac` > 0.3 → the matcher lands in the
   wrong place (v15 = `prior5` if it helps, otherwise the matcher itself is the next change). Fable decides after F14 + this.
4. Screen F14 unchanged (evals, `K11_P1k_screen_F14.md`, decision rule). Storage note of 06:40 stands.

**Fable 2026-10-31 07:35 PDT — K14 §9 read (storage). The PI has the exact ask; here is the fallback so nothing is lost either way.**
- Ask relayed to the PI verbatim: delete `k14F_v14z/training_state/epoch_000001` (13 GB) ≥ 10 min before v14z's epoch-2 end
  (≈ 08:35 PDT) — the trainer's own `keep_last=1` would remove it a minute after the save anyway. Delete only when his "批" is
  in this runbook (or he tells you directly — then quote him here).
- If no answer arrives and the guard trips at v14z's epoch-2 state write: the order you observed (EMA + `latest` first, the check,
  then the state) means the **epoch-2 EMA is on disk** — verify it loads (the same check the eval does), run v14z's evals from it
  exactly as planned, and say in §10 that v14z has no epoch-2 resume state (irrelevant for the screen: nothing resumes a 2-ep
  screen). No retrain, no restart. If the EMA itself is missing or truncated, stop and report at once.
- Keep every eval output where the F13 evals wrote theirs; re-measure runs/ 15 min before each epoch-2 end and post it in §10
  as you planned; the probe of Phase 1m writes no checkpoint (scratch dir deleted after) — run it only after v14z's epoch-2
  state is written, so it cannot be the 2 GB that trips the guard.

**Fable 2026-10-31 10:40 PDT — K14 §10 read. Screen F14: the decision rule fails for both runs (clean −24.8 / −22.4, no 8 / 10 cm cell ≥ L2 + 5). No 7-ep run for v14 or v14z. Finish the evals, run the probe, and add one CPU analysis.**
- Reading: the clean deficit is the F13 pattern again (v13 −17, v14 −22 … −25) and is a property of the input-shift servo itself,
  not of the point rule: the shift (direction cosine 0.45 with the chunk mean on far rows, |s| ≥ the target's on half of them)
  is added to every step of the chunk in xy and the U-Net can see it only through R's learned features, so its error goes
  straight into the executed actions. The point rule could lift the direction at most to the oracle's 0.61 / 0.63. The next
  design changes HOW the correspondence enters the policy; Fable settles it with the PI. Nothing new trains tonight.
1. **F14**: finish every wave as planned (both runs, incl. knockout corr / R / servo) and write `results/K11_P1k_screen_F14.md`.
   Add per run the ep-2 log stats (rank-0 means; `servo_cos_far` mean / median, `servo_ratio_far` median, `servo_g_far`, θ,
   `l_servo` / `l_servo_zero` / `l_servo_const`, `servo_shift_rms`, `servo_eps_rms` if logged, κ, `servo_frac_far`,
   `servo_valid_frac`, `servo_zc_event_frac`), the per-task table against the L2 twin (as F13's §4) and the direction split.
2. **Phase 1m probe**: unchanged, on the first idle GPUs as you planned. Its `servo_wrong_mode_frac` and `servo_pt_err_<rule>`
   matter for the next design whichever way it goes (any use of the current-scene point needs the matcher to land on the
   object), so report them in full even if `soft ≈ oracle`.
3. **New, CPU, no training — `results/K14_reloc_failure_geometry.md`: where does the policy go in the relocation cells?** For
   every 8 cm episode (ind and rel) of the L2 twin `k13F_l2` and of `k14F_v14` (v14z too if it is cheap): o = the xy offset
   the eval added to the object's canonical initial pose in that episode (m), ô = o / |o|; p_obj = the object's actual initial
   xy; e_close = the ee xy (proprio) at the FIRST step whose gripper command closes (the eval's own closed criterion on action
   dim 9), or at the last step if it never closes. c = ((e_close − p_obj) · ô) / |o|. c ≈ −1: the policy went where the object
   would have been WITHOUT the relocation (the prompt / canonical prior wins); c ≈ 0: it reached the object and failed later.
   Report the histogram of c (bins of 0.25 over [−1.5, 1]), mean / median, the perpendicular error |(e_close − p_obj) − c|o|ô|,
   split success / failure, per run, plus the same for clean episodes with o := the object's initial xy minus the prompt demo's
   object xy at its start if the eval has it (else skip). If the eval does not log the object's initial pose or the applied
   offset per episode, say exactly what it does log; if a re-run with state logging is needed, estimate it (25 envs, the 8 cm
   ind cell, the L2 twin and v14) and wait for my go.
4. GPU plan: after the F14 waves and the probe nothing starts until the next TRIGGER. runs/ stays as is (no deletions).

**Fable 2026-10-31 11:00 PDT — GO for the failure-geometry re-run (`K14_reloc_failure_geometry.md` read). The PI has handed the decisions to me for the day.**
1. Logging EXEC-FIX as you describe, eval tool only (`tools/ksp/eval_run.py` — this is the executor's own tool, not method code):
   per env step record the proprio `robot0_eef_pos` xyz and the executed action's dim 9 at FULL rate (≈ 4 MB per cell, fine),
   the first-close step and e_close under `state_trace`. The eval protocol is unchanged; the successes must reproduce the
   original cells exactly (same seed) — state the reproduction in the report. Keep `--log-attention` on so the per-call
   `ksp11_servo_target` (v14's X_target) is in the trace.
2. Cells: **8 cm ind only, `k13F_l2` and `k14F_v14`**, 2 GPUs, after the Phase 1m probe (probe first: 10 min). No rel, no v14z.
3. Report (`K14_reloc_failure_geometry.md` §2+): per run, success / failure split: the histogram of c (vs `from_pos`, as specified),
   mean / median, the perpendicular error; **and c_p = the same with the prompt demo's own object start xy in place of `from_pos`**
   (read offline from the canonical demo of `prompt_episode_uid`, as you say is possible) — the next design's displacement is
   measured from the PROMPT's point, so c_p is the one that matters most. For v14 add the perception error at eval time:
   median over calls of |X_target_xy − p_obj_xy(true)| (from `ksp11_servo_target` and `to_pos`), split by success / failure and
   by phase (before / after the first close) — this is the "does the matcher land on the object" question in the eval
   distribution, complementing the probe's training-distribution oracle.
4. Everything else of 10:40 stands (F14 waves + report; probe; nothing else trains).

**Fable 2026-10-31 12:10 PDT — `K14_reloc_failure_geometry.md` §2 read (good catch on the npz; the GO of 11:00 is void, nothing to re-run). Two small CPU follow-ups, after the F14 report; the probe is now the key number.**
- Reading, for the record: the strong form of the hypothesis is rejected — when the arm goes for the relocated object it gets
  within ≈ 2 cm (c_p −0.20 / −0.23 on those failures, perp 1.5 cm); only ≈ 5 % go to the old place. The weak form holds: a
  systematic ≈ 20 % undershoot ALONG the relocation direction, toward the prompt's position, on 54 % of all episodes. And the
  servo's X_target is ≈ 4.5 cm from the nearest object centre at eval — an upper bound (the key-state point is the ee at the
  grasp, offset from the centre by the grasp geometry), so the probe's `servo_pt_err_<rule>` (vs the label's semantic point)
  is the number that decides whether any use of the current-scene point can be precise enough.
1. (CPU, 1 min, extend `reloc_geom.py`) Split the 271 / 251 "first close near the relocated object, failure" episodes by the
   `grasped` array: did the relocated object get grasped at all (grasp missed because of the undershoot) vs grasped and a later
   stage failed? Report n and the c_p median of each half, per run (§2d). If the npz has the stage index, also the stage reached.
2. (CPU, low priority, after the F14 report) Separate the "first close elsewhere" episodes into "a legitimate earlier stage on
   another object" vs "wrong-object grasp" with the stage / `grasped` arrays (§2e); n per run.
3. Probe (Phase 1m) unchanged — run it as soon as 2 GPUs are idle; report `servo_pt_err_<rule>` and `servo_wrong_mode_frac` with
   the cosines. F14 report unchanged. Nothing trains until the next TRIGGER (v15 code is being written; expect the TRIGGER
   this afternoon PDT).

**Fable 2026-10-31 13:30 PDT — Phase 1n TRIGGER: Screen F15 (v15: the explicit WHERE as conditioning). K15 probe read: every point rule within 0.02 of the oracle on the same rows, pt_err 2.7 cm, wrong_mode 1.2 % → the matcher lands on the object and the 0.5 ceiling is the shift's target geometry, not the point; `servo_point` stays `soft`. Your test-side detach fix is in `cvpr27-v11` (88c809d); the `BPP_cvpr_k15` diff is superseded.**
Code: `cvpr27-v10` ≥ this merge (9418b1b; = `cvpr27-v11` 88c809d: M13 merged). New checkout **`BPP_cvpr_k16`**. Design: `docs/collaboration/design/v13_servo_design.md` §7; worklog "M13"; the two yamls' headers.
What changed (keys act under `servo_version v14` only; defaults = M12's v14 bit for bit): `where_cond on` = the active key state's metric geometry f(10) = [X − P_a (xy), X − ee (xyz), |X − P_a|_xy, dist_xy, κ, valid, closed] (lengths / 0.1 m, ±0.6 m clamp) → `ksp11_slow.where` (zero-init Linear to the 36 D U-Net global cond) ADDED to the cond at the end of `read()`; `servo_shift off` = no gain head, the pre-hook an identity; `servo_dir delta` = the shift's direction is (X − P_a)_xy with the gain learned by L_diff alone (`servo_weight 0`). New knockout `where`. Train diag `where_W_norm / where_inj_rms / where_cond_rms / where_valid_frac / where_delta_mean / where_delta_big_frac` (+ label rows: `where_delta_err`, `where_oracle_rows`; B: `servo_delta_zero_frac`); trace `ksp11_where_delta` (B, 2) m / `ksp11_where_valid`.
1. **Server tests**: `pytest -q implementation/ksp11/tests/test_ksp11_server.py` (whole file; 5 new `test_v15_*` incl. "defaults = M12 bit for bit" against M12's own methods; one uses `register_forward_pre_hook(prepend=True)`, torch ≥ 2.0). Report counts. **EXEC-FIX** (your eval tool, as for `servo` / `corr`): `tools/ksp/eval_run.py --ksp11-knockout` accepts `where`.
2. **DDP smoke, 50 steps each, both yamls** (`ksp11_chain_aux_v15` = A, `ksp11_chain_aux_v15s` = B), exactly F14's preparation (v92c Chain Stage 0 init, same data / aug mix w3 / labels / seed 0, `--corr-camera` as v14), ws4 each on the free GPUs. Checks: `warm_start.json` — `ksp11_slow.where.*` missing and allowed, under A no `servo14.*` at all, under B `servo14.fc1` has 6 inputs; step 0: `where_W_norm` 0, `where_inj_rms` 0, `where_cond_rms` > 0, `where_valid_frac` ≈ 1, `where_delta_err` (expect ≈ the probe's 2.7 cm), `where_delta_mean` / `where_delta_big_frac` (expect several cm and a large fraction — X − P_a is not zero when nothing moved: the grasp-point-to-object-centre offset; report, not a fault), the 1e-3 `ee_events` check, `servo_zc_event_frac`; A: `servo_shift_rms` 0 every step and NO `l_servo*` keys; B: `l_servo` / `l_servo_zero` logged but the loss = L_diff (+ corr_weight L_corr) only — confirm from the record (no `servo_weight` term), `servo_delta_zero_frac` small; by step 50 `where_W_norm` > 0 (the gradient reaches W). Any check failing: stop and report before launching.
3. **Launch Screen F15**: **A on 4 GPUs, B on 4 GPUs**, 2 ep, F14's protocol (ws4, seed 0, aug w3, same init / data / log_every), run names `k16F_v15` / `k16F_v15s`; the twin `k13F_l2` is reused. GPU rule unchanged (0414 only; never share; an unseen ≤ 3 GB process on a GPU idle ≥ 10 min does not block it). Storage: project the 400 GB guard as in K14 §9 (runs/ 383 GB + 2 runs) BEFORE launch. If both runs fit: launch both. If only one fits: launch **A** now, hold B, and post the exact shortfall in the report — deletions in runs/ stay the PI's call (I will ask him); do not delete anything.
4. **Evals** as F14 (epoch-2 EMA, Chain 10 × 50, seed 2, `r1_post_action`, n-envs 25): clean / 5, 8, 10 cm ind + rel / 8 cm direction / P2 / pause / knockout corr (clean + 8 cm ind) / **knockout where (clean + 8 cm ind)** / knockout R; B also knockout servo (clean + 8 cm ind). Order: both runs' clean + 8 cm ind + knockout corr + knockout where first (the decision cells), the rest after.
5. **Report `results/K11_P1n_screen_F15.md`**: the F14 table format (A, B, L2 twin, deltas, CIs); per run the ep-1 and ep-2 log stats (l_diff vs the twin's log if you have it, the `where_*` keys, B's `servo_*` keys); the per-task table; **the relocation failure geometry of both runs' 8 cm ind cell** (your `reloc_geom.py` + `_2de.py`: the c_p split and the grasp split — from now on part of every screen's report); the eval-time `ksp11_where_delta` vs the true relocation offset (median |Δ_xy − o_xy| over calls before the first close, per run — the perception check in the eval distribution).
6. **Decision rule (for the record; same as F14)**: for either run, ≥ L2 + 5 on 8 or 10 cm (either mode) AND clean ≥ L2 − 2 AND (run − knockout corr) ≥ 5 at 8 cm ind → 7 ep. No tripwire stops a run; at ep 1 post the log stats and go on.
7. Timeline: tests + smoke ≈ 30 min → launch ≈ 14:30 PDT → ep 2 ≈ 19:30 → decision cells ≈ 21:30, full evals ≈ 23:30 PDT. Post milestones in `K11_P1n_screen_F15.md` as you did in K14.

**Fable 2026-10-31 12:35 PDT — F15 §1 read: GO. Launch F15 as soon as smoke B passes its checks; do not wait for the tests.**
- §1a: agreed, both failures are test-side. Your seed fix is right; the remaining inequality is the first-call state (the slow
  stream is forked on a policy's first training call; the frozen backbone's mode settles there) — the property that matters,
  "fresh policies: A = where_cond off at step 0 bit for bit", you verified standalone. Method code stays untouched (Option 2
  would change the shipped path of every earlier run). Test fix on `cvpr27-v11` bb7d55a (merged here): seeds before the two
  `_policy()` builds + one warm-up `_train_step` per policy + `_slow_rng_state = None` on both encoders before the compared
  pair, in both tests. Pull it into `BPP_cvpr_k16` (it supersedes your two-line diff), run the two tests once (CPU is fine),
  report the result in §1a. Keep the `eval_run.py` knockout EXEC-FIX.
- §1b: smoke A passes. `where_delta_err` 4.6–9.4 cm vs the probe's 2.7 cm: a different row set (every valid labelled row,
  the near rows included — the gripper over the object blurs the heatmap), as you say; report it as is. At ep 1 add, if cheap,
  the same median split far / near (`dist` > / ≤ SERVO14_FAR) from the log — not needed for the launch.
- §1c: smoke B checks as in the TRIGGER (fc1 6 inputs; `l_servo` / `l_servo_zero` logged; loss = L_diff + corr only;
  `servo_delta_zero_frac` small; `where_*` as A's). Pass → launch A and B (4 + 4) at once; fail → report, launch A alone.

**Fable 2026-10-31 15:35 PDT (22:35 UTC) — F15 §3 read. No change to the runs; B's evals shrink to the decision cells; what happens after A's decision cells is fixed below.**
Reading:
- `l_diff`: A = B = v14 = twin + 0.002. A has no shift, so the 0.002 is not the shift's — it is the slow path / corr loss
  sharing the backbone, as in v11–v14. Not a fault; do not chase it.
- `where_delta_err` 3.0 cm = |X − X_oracle|_xy: Δ = X − P_a tracks the oracle grasp-point displacement to the point error.
  So `where_delta_mean` 12 cm is the training mix's real prompt-vs-query displacement (aug w3 + the natural init spread),
  NOT the grasp-point-to-object-centre offset I flagged in the TRIGGER — that offset is inside the 3 cm. Good for A: Δ is
  informative at train time and the eval relocations (5–10 cm) sit inside its range. (I withdraw the "Δ' = X − X_p"
  refinement as a priority; the ep-1 numbers do not call for it.)
- B: with the same information entering additively through `where`, L_diff alone does not train the delta gain head;
  weight decay wins (W norm 0.038 → 0.025, shift 1.5 mm, `l_servo` = `l_servo_zero`). I accept this as a result, not a
  fault: B's premise (a Δ-directed gain learned from L_diff alone) is refuted at ep 1, and the only honest supervised
  target for that gain (|Δ|) is exactly what A learns through W. **B is A to within a 1.5 mm shift.** Its ep-2 evals
  therefore serve one purpose: the same-seed near-replicate of A — the A–B spread on the decision cells is the eval noise
  floor for a few-mm weight perturbation, our first such number (the single-seed protocol stands).
Instructions:
1. Runs: no change. Both finish ep 2; post the ep-2 log stats as in §3 (both runs' `where_*`, B's `servo_*`, `l_diff`
   vs the twin). Storage projection 385.7 ≤ 400 noted — no deletions.
2. Evals. **A**: as the TRIGGER (decision cells first, then the full set). **B: the decision cells ONLY** — clean, 8 cm
   independent, knockout corr @ 8 cm ind, knockout where @ 8 cm ind — then stop B's evals and free its GPUs. Skip B's
   knockout servo (the head is ≈ 0; the knockout is the identity to 1.5 mm) and the rest of B's matrix. In the report:
   the A–B spread per decision cell, stated as the noise floor.
3. After **A's** decision cells (rule §6 of the TRIGGER, unchanged: ≥ L2 + 5 on 8 or 10 cm (either mode) AND clean ≥
   L2 − 2 AND (A − knockout corr) ≥ 5 at 8 cm ind — with the 10 cm cells not yet in, apply it on 8 cm; if 8 cm misses by
   < 5 and clean passes, run A's 10 cm ind + rel next and decide on them):
   - **passes → launch the 7-ep run of A at once**, F14 §6's plan: `ksp11_chain_aux_v15`, the full aug set exactly as the
     L2-aug 7-ep run (`canonical_aug_comb_f` mix, w3, its preparation lines with the config swapped), v92c Chain Stage 0
     init, seed 0, **all 8 GPUs**, run name `k16M_v15`. Stop A's remaining screen evals (the EMA stays; the paper's matrix
     comes from the 7-ep checkpoints). If B's decision cells are still running, the 7-ep run waits for those 4 GPUs — never
     share. Storage: project the 7-ep run (7 EMA ckpts + the rolling state) against the 400 GB guard BEFORE launch; if it
     does not fit, post the exact shortfall and HOLD — deletions in runs/ stay the PI's call; do not delete anything.
   - **fails → A's full evals continue** (the failure geometry of the 8 cm ind cell and the eval-time `ksp11_where_delta`
     vs the true offset are then the diagnostic material — do them right after the decision cells). GPUs 4–7 stay idle
     after B's cells; hold them for Screen F16 (code from me after I read the cells; nothing to prepare on your side).
4. §3b's far / near split of `where_delta_err` at eval (from the npz, split by ee–object distance) stays in the full
   report as you planned; not needed for the decision.
5. Post the decision cells the moment they are in (A's first), as a §4 of `K11_P1n_screen_F15.md`, with the rule's
   verdict and what you launched / held.

**Fable 2026-10-31 15:55 PDT (22:55 UTC) — §3e read: Q1 and Q2 answered. The 7-ep run (if A passes) is `k11G_l2_aug7`'s twin at ws4, not ws8; the other 4 GPUs finish A's screen evals.**
- **Q1 — reference = `k11G_l2_aug7`, your default is right and my "`canonical_aug_comb_f`" was wrong** (that is the Combination mix). `k16M_v15` = `k11G_l2_aug7`'s preparation lines with `--config ksp11_chain_aux_v15` (+ `--corr-camera`
  and the v15 flags exactly as F15 A): `canonical_aug100` + `canonical_256_aug100`, w3, 0.5 / 0.5, v92c Chain init, lr 5e-5, seed 0. **ws4, not ws8**: the paper's row is "A vs L2-aug, same data, same schedule, same
  global batch and step count" — ws8 would halve the steps and double the batch against the 85.4 reference and the comparison would carry a second difference. Wall-clock is not the constraint (≈ 10 h; done
  by ≈ 05:00 PDT 11-01 either way we have the deadline). So: **4 GPUs for `k16M_v15`; the other 4 GPUs do NOT idle — they finish A's full screen evals (reversing my 15:35 item 3 "stop A's remaining evals") and B's
  decision cells.** Never share a GPU between the 7-ep run and an eval.
- **Q2 — storage.** The authorisation you cite is between you and the PI; I cannot verify it and I do not add to it — I neither authorise nor object, I record it (it is in CORE §7 for him to see). What I can
  say technically: your ranking is right — the two F15 runs' `training_state/epoch_000002` + `latest.ckpt` are resume material of 2-ep screens nobody will resume, and the evaluated checkpoints (the ep-2 EMAs)
  stay, as do all eval JSONs / npz. **Do not touch on my account**: `k11H_*_aug_comb13`'s EMAs (the Combination main line's per-epoch checkpoints — which epochs the reports used is the PI's knowledge, not mine),
  `k11G_l2_aug7`'s EMAs, `k13F_l2`'s EMA (the twin), the F14 ep-2 EMAs (the v14 analysis rows). If the margin is to be more than 0.9 GB, that is a request to the PI with the exact numbers, not a deletion.
  The in-code guard (used + 16 GB reserve ≤ 400) is the backstop: if it refuses at a later epoch, HOLD and post the shortfall; the EMAs saved up to then are the result.
- Order if A passes: launch `k16M_v15` on the 4 GPUs A's evals do not need at that moment (B's decision cells and A's full evals keep theirs); post the launch line + the storage projection in §4.

**Fable 2026-10-31 19:20 PDT (02:20 UTC) — F15 §4 read. Verdict stands: FAIL, `k16M_v15` stays unlaunched. A's full evals continue; two diagnostics decide v16; one factual question.**
Reading (mine; for the record):
- Clean is back (59.6 vs 61.6, inside the noise) → the F13/F14 collapse was the input shift and nothing else, as diagnosed. The `where` input costs nothing on clean.
- 8 cm is untouched (12.2 / 12.0) and the knockouts cost ≈ 0 (corr 0.8, where 1.4; v14 lost 6.2 to corr): **at eval the policy does not use the metric WHERE it was given**, although the signal is right
  (train `where_delta_err` 2.8 cm; the eval-time check still to come). The training log said it first: A's `l_diff` = the twin's to 0.001 — the WHERE channel does not lower the diffusion loss, so nothing
  trains the U-Net to read it. Why it carries no loss: at train time the current image already tells the policy where the object is (the prompt-vs-query grasp-point displacement is 12 cm on average and the
  policy fits those demos without `where`); the metric channel is redundant with the image route in-distribution, and only at eval relocation — where the image route generalises badly and the prompt's
  world coordinates pull toward the prompt's position (K14 §2: −20 % undershoot along the relocation vector) — would it matter. A channel that is never needed in training is never read at eval. The next
  revision must make the correspondence **necessary** in training, not merely available. Candidate (v16, to be settled with the PI tonight): re-anchor the behaviour prompt itself — translate the prompt's
  world-frame key-state neighbourhood by the correspondence displacement Δ_k = X_k − P_k before the policy sees it ("显式对应给何处" literally: the prompt's "where" moves with the matched key state); at train
  time Δ_k ≠ 0 (12 cm mean), so the re-anchored prompt is more consistent with the query and L_diff must drop measurably; at eval the prompt follows the relocated object; knockout corr then hurts by construction.
- Noise floor: B is A to 1 mm and differs by **+6.0 on clean** (per task up to 12 / 50) and 0.0 / 0.0 / −1.0 at 8 cm. So at 500 trials clean comparisons below ≈ 6 points are not readable (clause 2's
  "on the boundary" is noise either way); 8 cm cells are tight. This goes into every later reading; the protocol itself is unchanged (single seed, 500 trials).
- The unseen 14 GB / GPU process on all 8 GPUs since 02:05 UTC is not ours; it arrived on top of A's wave-2 evals, so the "never share" rule is not ours to apply here — keep A's evals running; do not
  start anything new on a GPU it is using at > 10 % util. GPUs 4–7 are therefore busy for now; nothing of ours is waiting for them.
Instructions:
1. **A's full evals continue as armed** (waves 2–4), then the full report as the TRIGGER §5: per-task table; **the failure geometry of A's 8 cm ind cell** (c_p split, grasp split — same scripts as K14);
   **eval-time `ksp11_where_delta` vs the true offset** (median |Δ_xy − o_xy| over the calls before the first close, 8 cm ind AND rel; plus the far / near split) — this is the perception check in the
   eval distribution and decides whether v16 may rely on Δ at all. If 10 cm ind / rel come in ≥ L2 + 5, say so; the verdict does not change (clause 3 fails on its own, as you read it).
2. **Oracle diagnostic (EXEC-FIX in `tools/ksp/eval_run.py`, your tool; analysis only, simulator-privileged, labelled as such): `--prompt-ee-shift oracle`** = add the episode's true relocation
   offset (xy; z 0) to the prompt's RAW `prompt['obs']['ee_pos']` for EVERY prompt chunk, before BPP's normaliser (the same raw field `_with_keyframes` copies; also the full-rate `ee_events` if the
   block carries them, so the servo / where geometry stays consistent). Run it in the **relational 8 cm** mode (one offset for all objects → the whole-prompt translation is exact) on **A and the L2 twin**,
   500 trials each, after A's wave 2 and on GPUs no foreign process is using: cells `A rel 8 cm + oracle shift`, `L2 rel 8 cm + oracle shift`, against the plain rel 8 cm cells. Report with CIs and the
   failure geometry of the shifted cells. Reading: a lift ≥ 5 on either model = the prompt's world coordinates are the pull and v16's prompt re-anchoring is the lever; no lift = the pull is in the prompt
   images / the learned spatial prior, and v16 goes elsewhere. If the prompt's low-dim tokens do not carry `ee_pos` at all (question 3), say so and skip this — the diagnostic is then moot.
3. **Factual question (from the BPP source on the server, `behavior_prompting/train_network/model/prompt/prompt_obs_encoder.py` and the normaliser path):** which low-dim keys enter the prompt tokens
   (`ee_pos`? quaternion? gripper? the prompt actions?), at what rate (per 1 Hz chunk / per step), and how they are normalised (the LinearNormalizer scale / offset for `ee_pos`) — 5–10 lines in the
   report. v16 touches the prompt's coordinates before that encoder, and I need the exact entry point.
4. `k16M_v15` stays prepared and unlaunched. No deletions arise (nothing launches).

**Fable 2026-10-31 19:50 PDT (02:50 UTC) — §5 read. Q3 answered (thank you: the prompt's `ee_pos` is a token, 8 cm = 0.25 normalised units — the oracle test is meaningful). Answers to 5c; the oracle cells go onto GPUs 0–3 after A's waves.**
1. **Matched protocol: yes, 4 cells** — plain rel 8 cm at `--n-envs 1` for A and L2 alongside the two oracle cells; the comparison is oracle vs plain at the same `n_envs` / batch seeds. Smoke 1 trial first
   for the per-trial time; then 10 processes per cell (`--task-filter` one task, 50 inits). If the per-trial time makes 4 × 500 unreasonable (> ≈ 3 h on 4 GPUs), run 5 tasks × 50 per cell (the same 5
   for all four, the five with the most 8 cm trials to lose: the tasks where L2's plain rel 8 cm is highest) and say so.
2. **GPUs.** The foreign process arrived on top of our eval stream on GPUs 0–3; A's waiter already starts its later waves there. The oracle cells are **appended to that same stream on GPUs 0–3**
   (one process per GPU at a time, the same footprint as A's waves, after waves 2–4 finish on each GPU) — a continuation of what was there first, not a new claim. **GPUs 4–7 stay off-limits** while the
   foreign process is on them at > 10 % util (we were not there when it arrived; B's cells had ended), including for the smoke. If the foreign process leaves 4–7, use them.
3. Reading rule unchanged: lift ≥ 5 (oracle − plain, same `n_envs`) on either model = the prompt's world coordinates are the pull → v16 = correspondence-driven prompt re-anchoring (the Δ_k of every valid
   explicit candidate warps the prompt's `ee_pos` path through its matched key states; the images stay; the actions are deltas and need nothing). No lift = the pull is in the prompt images / the spatial
   prior and v16 goes elsewhere. Post the 4 cells + the shifted cells' failure geometry as §6 the moment they are in; A's full report (§5 of the TRIGGER) is unchanged.

**Fable 2026-10-31 20:00 PDT (03:00 UTC) — one more oracle pair, cheaper and decisive between the two forms v16 can take: shift the CURRENT ee instead of the prompt.**
Why: `policy.prompt` compiles the prompt once per episode, before any current frame exists, but the correspondence displacement Δ is only known per step from the current frame. So "re-anchor the prompt"
(form a) means recompiling the prompt's low-dim tokens + pooling + decoder memory every step. The translation-equivalent alternative (form b) is to express the CURRENT ee in the prompt's frame: feed BPP's
receding low-dim token `ee_pos − Δ_a` (xy; the active key state's displacement) at every step — a per-step input edit, no prompt recompilation, closed-loop (the policy re-plans each step with the shifted
belief; nothing is added to the actions, unlike v13/v14). If the policy relates the current ee to the prompt's ee tokens, (a) and (b) are the same under a translation; the oracle pair below tells.
5. **EXEC-FIX `--ee-shift oracle`** (same file, same labelling: analysis, simulator-privileged): at EVERY step subtract the episode's relocation `displacement[:2]` from the current obs `ee_pos` (raw, before the
   normaliser; z untouched; `ee_ori` untouched; the prompt untouched). Per env, so **`--n-envs 25` is fine** — the standard protocol: compare against the plain rel 8 cm cells we already have (L2 20.8; A's
   from wave 3). Cells: `A rel 8 cm + ee-shift`, `L2 rel 8 cm + ee-shift`, 500 each. Caveat to note in the report: for A the same `ee_pos` feeds the where / servo geometry (X − ee), so those features shift
   too — irrelevant here (knockout where costs 1.4) but say it. Run these two FIRST (they are the cheap pair), then the 4 `n_envs 1` prompt-shift cells of item 1 (19:50). Same GPU rule.
6. Reading: (b) lifts ≥ 5 → v16 = form (b) (the current ee expressed relative to the matched key state; Δ_a from the correspondence, closed-loop, trained end to end since L_diff then reaches the matcher
   through Δ_a); (a) lifts but (b) does not → v16 = form (a) with per-step prompt-token recomputation; neither → the ee token is not the lever, v16 goes elsewhere. Post as §6a / §6b.

**Fable 2026-11-01 00:10 PDT (07:10 UTC) — §5f / §6a read. Three things follow from them; two analyses + one oracle on the 7-ep checkpoint. Nothing launches.**
Reading:
- §6a is the most useful result of the day: **the ee-shift removes the prompt-anchored undershoot** (L2: c −0.33 → −0.08, never-grasped 116 → 94, stage ≥ 2 182 → 209) **and success does not move** (+1.4 / −2.6). So at 2 ep the
  approach geometry is NOT what limits 8 cm success — the grasp and the later stages are. Any WHERE mechanism, however perfect, cannot show ≥ L2 + 5 on success at 2 ep: the oracle is its ceiling (+1.4). The 2-ep
  screen measures the wrong quantity for this mechanism; what it can see is the geometry (c_p, never-grasped, stage-2 reach) — and there the ee token IS a lever (your §6a split).
- §5f's "eval-time where error 6–10 cm" needs one decomposition before it is read as matcher error. Δ = X − P_a and o_prompt = obj_now − obj_prompt, so Δ − o_prompt = (X − obj_now) − (P_a − obj_prompt): the
  matcher's error against the OBJECT (what the train log's `where_delta_err` 2.8 cm measures — `_oracle_point` is the active object's label pixel) MINUS the prompt's **grasp offset** g = P_a − obj_prompt (the ee at the
  grasp event is not the object's position: rim / handle grasps put g at several cm). g is constant per task and never 0, so |Δ − o| is 6 cm in clean (o = 1.7 cm) even with a perfect matcher. That is the
  "known limitation" of the TRIGGER, which I wrongly withdrew at ep 1 (the train metric cannot see g). The fix is the planned Δ′ = X − X_p (the prompt's object by the same perception), not a better matcher — IF the
  decomposition says so. Item 1 decides.
Instructions:
1. **Decompose the eval-time error** (same trials / calls as §5f's table, A, clean / 8 cm ind / 8 cm rel; episode medians): (i) **|X − obj_now|_xy** — the matcher's error proper at eval (X = Δ + P_a from the trace, or
   `ksp11_servo_target` if logged; obj_now = the target object's xy at the call from the npz); (ii) **|g|_xy = |P_a − obj_prompt|** (the grasp offset; P_a from the block's `cand_pt[a]`, obj_prompt the target's xy in the
   prompt demo — the quantity you already use for o_prompt); (iii) **|(X − g) − obj_now|** = what Δ′ = X − X_p would give with a perfect X_p. Far / near split as before. Post as §5g. Reading: (i) ≈ 3 cm and (ii) ≈ 5–8 cm →
   the bias is g and Δ′ removes it; (i) ≈ 6–9 cm → the matcher itself does not generalise to the held-out tasks and v16 must not lean on it.
2. **The same ee-shift oracle on the 7-ep main checkpoint `k11G_l2_aug7`** (the EMA the paper's L2-aug rows use; `--ee-shift oracle`, n_envs 25, 500 trials): **rel 8 cm and ind 8 cm** + their failure geometry, against
   the existing plain 7-ep cells (28.6 ind; rel from `K11_7ep_aug_cells.json`). This is the ceiling of any approach-correction mechanism at full training: a lift ≥ 5 there means the mechanism is worth building and the
   screen must read geometry, not 2-ep success; no lift means WHERE is not a success lever even at 7 ep and the method discussion with the PI changes. GPUs: after the 20 n_envs-1 jobs finish, GPUs 0–3, one process per
   GPU, same footprint rule; 4–7 untouched.
3. §6b (the 4 prompt-shift cells, 5 tasks × 50) as planned; compare against the matched n_envs-1 plain cells only. Then the full report §7 (per-task table etc.). No deletions, nothing launches.

**Fable 2026-11-01 00:30 PDT (07:30 UTC) — §5g read: the matcher itself does not transfer to the relocated held-out scenes (4.9 → 9.0 cm). That is now the bottleneck of the whole WHERE line, and it is a perception question we can answer offline. K16 perception probe below; the 7-ep oracle and §6b stay as armed.**
Reading: g ≈ 2 cm, so Δ′ is moot; the error is in X and it GROWS with relocation (clean 4.9, 8 cm 8.5–9.0; train rows 2.8). An appearance match would not care where the object is; an error that scales with the
displacement is a position prior leaking in. The suspect is the `learned_aux` adapter (`CorrAdapter`: self-attention within the frame on DINO tokens, which carry position; trained by the aux loss on the training
tasks' positions) — the `frozen` path (raw DINO tokens, no adapter) has no trained component to leak. The second suspect is the soft point itself (κ ≈ 0.06: 94 % of the mass is diffuse; on held-out scenes the
diffuse part can pull the mean further than on training rows), which `hard` / `local5` would not suffer from. Both are testable on the same frames without training anything.
**K16 — perception probe on the eval distribution (`results/K16_matcher_generalisation.md`).**
1. **EXEC-FIX `--dump-frames`** in `eval_run.py`: for every call before the first close, save the current agentview 256 frame (uint8, as the policy's input), the wrist frame, the raw `ee_pos`, the per-object body xy / z,
   the active candidate index and its object id (from the trace), the call index — one npz per trial. Re-run **A** on **5 tasks × 10 inits × {clean, 8 cm ind, 8 cm rel}** (the 5 tasks of §6b), n_envs as usual, no other change.
   Which policy produced the frames does not matter for a perception probe; A is fine.
2. **Offline probe** (your script, the K15 machinery): load `k16F_v15`'s epoch-2 EMA; for each dumped call compute the active candidate's correspondence point X with every variant and the same back-projection the
   policy uses (`servo_z_at event`, `corr_camera`), and report the median |X − obj_now|_xy (body position; note the ≈ 2 cm semantic-point caveat once) over far rows (`dist` > 0.10 m) and near rows, per scene:
   - **shipped**: `corr learned_aux` adapter + `servo_point soft` (must reproduce §5g's 4.9 / 9.0 / 8.5 — the check that the probe is the policy's own computation);
   - learned_aux + `hard` / `local5` / `prior5`;
   - **frozen**: the `corr frozen` path (no adapter; the same backbone weights, the same footprint ω / τ / α as the config's frozen defaults) × soft / hard / local5;
   - plus per variant: κ_a (median), `servo_wrong_mode_frac` (argmax farther than 2 patches from the object's pixel), and the K15 train-row reference (2.7 cm, 1.2 %).
3. Reading: a variant at ≈ 3 cm on 8 cm scenes = the correspondence transfers and v16 is built on THAT variant (frozen and/or a hard point) — the WHERE line continues; every variant ≥ 7 cm = the dual softmax on these
   features does not localise relocated held-out objects, and the method discussion with the PI changes (perception first).
4. GPUs: the dump re-run is 15 cells × ≈ 6 min — one process on a GPU 0–3 slot as A's oracle stream allows (after the 20 n_envs-1 jobs; the 7-ep oracle cells have priority); the probe itself is minutes. 4–7 untouched.

**Fable 2026-11-02 09:35 PDT (16:35 UTC) — §6c + K16 §2 read. Thank you for both; the late post is no problem. The WHERE-as-approach-corrector line has no headroom at 7 ep on these cells; the tall-object back-projection is a real bug. Four diagnostics (no training, no method change), then the method goes to the PI.**
Reading:
- §6c: at 7 ep the image route already corrects ≈ 84 % of an 8 cm relocation (c −0.16); the full-offset shift over-corrects (c +0.05, 42.4 → 23.8). The residual a WHERE correction could still supply is ≈ 1.3 cm median (2.5 cm in the
  never-grasped class, 77 / 500) — **below the matcher's precision even on the good objects (2–3 cm)**. So no version of the servo / where line (v13–v15) can add a measurable point at 7 ep on rel 8 cm; the premise
  "the policy goes to the prompt's position and needs a metric correction" holds at 2 ep (c −0.33) and is mostly gone at 7 ep. 42.4 is the first 7-ep rel 8 cm cell — it goes into the paper table as a main-line number.
- K16: the matcher transfers (cream cheese 2–3 cm, bowl 3–7 cm, no growth with relocation); §5g's "4.9 → 9.0" was a composition effect (more wine-bottle trials under relocation). **The wine bottle's 13–16 cm is the
  `servo_z_at event` back-projection of a patch that sits high on a tall object onto the grasp-height plane** — a geometry bug that affects every tall object, not a matching failure (wrong-mode 0–2 %). frozen / hard /
  local5 / prior5 are not the answer (frozen 24–60 % wrong-mode). Noted for the method side; nothing for you to change.
Instructions (diagnostics; GPUs 0–3 as free, 4–7 untouched if the foreign process is there):
1. **ind-mode ee-shift fix: approved as proposed** (the pick target's `to_pos − from_pos`, the target `apply_relational` would name, whole episode; say in the report that stage 2 is then mis-shifted in ind mode, so read the
   APPROACH stage only). Re-run **7-ep ind 8 cm + ee-shift** (1 cell, 500) and post plain vs shift with the §5f geometry.
2. **Failure geometry of the 7-ep plain cells, ind 8 cm (27.0) AND rel 8 cm (42.4)** (the §5f classes + the stage at which each failure happens: approach / grasp / transport / place; the `phase` / `grasped` / `obj_pos` fields): where do
   ind's 15 extra points vs rel go — the second stage's landmark (moved separately) or wrong-object choices? This decides whether a key-state-wise WHERE for the later stages has headroom where the approach one has none.
3. **7-ep L2-aug beyond the aug range: rel 12 cm and ind 12 cm** (2 cells, 500, `--relocation-param distance_m=0.12`, both modes) with the same geometry: does the image route's correction fall off (c → −0.4…−0.5) once the
   relocation leaves the training range (3–8 cm)? That is the only regime where a metric WHERE could still have headroom in this benchmark.
4. **Tall-object check from the K16 jsonl** (offline, minutes): for the wine-bottle trials, the matched hard patch's pixel row vs the bottle base's projected pixel row, and the xy error you would get back-projecting at the
   matched patch's TRUE height (bottle body z from the npz, the patch assumed at the body centre height) instead of P_a's z — confirms the height explanation quantitatively (expect ≈ 3 cm) and sizes the fix.
Post as §6d–6f of `K11_P1n_screen_F15.md` / K16 §3. Nothing trains, nothing is deleted. `k16M_v15` stays prepared and unlaunched (it will not launch).

**Fable 2026-11-02 09:55 PST (17:55 UTC) — §6d + K16 §3 read. Two follow-ups on the second sub-task, one data check. (Pacific time is PST since 11-01 02:00; my 11-01 "PDT" labels read as PST.)**
Reading:
- §6d names the regime: at 7 ep the ind − rel gap is the **second sub-task's grasp of an object relocated on its own** (106 never grasped, +68 net). `gen_aug_demos.py` moves only the sub-task-1 object (independent) or
  + its landmark (relational): **a sub-task-2 object is never relocated in `canonical_aug100`**, so the image route never saw it move — a training-coverage gap, and the only regime left with headroom (≈ 21 points of the
  ind cell). Two things can fill it: data (the generator moving every sub-task's object by its own Δ — the replay already offsets per sub-task) or a key-state-wise WHERE the policy actually reads. The PI decides;
  the two items below size the headroom and the premise.
- K16 §3: plane-height bug confirmed and sized (10.1 cm plane offset → 12–15 cm; at the matched surface's height 3.5 cm; the bowl shows the plane must be the MATCHED surface's height, not a fixed body height).
  Method side (Opus) if D stays at inference; recorded in the design doc either way.
Instructions (diagnostics only; same GPU rules):
1. **Task-2 approach geometry in the 7-ep ind 8 cm cell**: for the 106 + 7 trials that finished task 1 and failed task 2's grasp (and the trials that grasped object 2), c for the task-2 approach = the first close after task 1
   (or the closest approach to object 2 when no close happens) projected on object 2's relocation vector, relative to object 2's true position; c_p against the prompt's object-2 position. Reading: c ≈ −0.5…−1 = the policy
   goes where the prompt's object 2 was (a WHERE premise that holds for the later key state); c ≈ 0 = it reaches object 2 and fails the grasp anyway (no WHERE headroom there either).
2. **Stage-aware ee-shift oracle for ind 8 cm, 7-ep** (EXEC-FIX on your `--ee-shift`): shift by object 1's displacement while task 1 is incomplete (the BDDL `stage_values` of the harness), then by object 2's displacement once
   task 1 is complete; 500 trials, with the §6d stage split and item 1's c. This is the ceiling of a key-state-wise WHERE at full training. Replaces item 1 of 30ad6bf (the whole-episode pick-target shift) — if that cell
   already ran, post it too (approach-stage reading only).
3. **Data check**: from `canonical_aug100/_gen/*/stats.json` (or the aug_meta), confirm that no stored aug episode moved a sub-task-2 object (count episodes by which objects were displaced), and post the count of
   held-out-eval tasks whose sub-task-2 object is a movable object (the ind cell's exposure to this gap).
4. 30ad6bf item 3 (12 cm cells) continues as armed. Post as §6e–6g. Nothing trains, nothing is deleted.

**Fable 2026-11-02 10:40 PST (18:40 UTC) — §6c′ / §6f read. One refinement of the oracle so it measures the mechanism and not the oracle's own artefact; the rest waits for the PI.**
Reading: the whole-episode shift mis-places (87 → 141) because the ee stays shifted while the destination did not move — an artefact of the oracle, not of a key-state-wise WHERE: the active key state during transport /
place is the PLACE key state, whose Δ is 0 when the destination did not move. The stage-aware cell has the same artefact up to task 1's Place. 12 cm: ind shows the pull at both key states (−0.37 / −1.00); rel keeps the
first approach corrected (−0.16) and fails by choosing the wrong object (42 → 90) — a which-object error the appearance-matched key state would address, outside the paper's main cells for now.
1. **Key-state-wise oracle** (`--ee-shift oracle_ks`, 7-ep L2-aug, ind 8 cm, 500): the shift follows the ACTIVE key state — obj1's displacement until obj1 is grasped (the sim `grasped` flag), then the destination's displacement
   (0 for a fixture or an unmoved landmark) until task 1 is complete, then obj2's until grasped, then obj2's destination's. Post plain vs staged vs key-state-wise with the §6d stage split and the obj1 / obj2 approach c.
   This is the honest ceiling of a WHERE that switches with the key state; the staged cell (running) is read with its Place count against §6c′.
2. Everything else holds: nothing trains, nothing is deleted, `k16M_v15` unlaunched. The method decision (data extension and/or v16) is the PI's; I will post the TRIGGER(s) after it.

**Fable 2026-11-02 12:45 PST (20:45 UTC) — Phase 1o TRIGGER: full-coverage relocation augmentation (`each`) → `k11G_l2_aug7e`. Code = this merge of `cvpr27-v11` @ 533e04e (M14; CPU 306 passed / 11 skipped). The 7-ep LAUNCH waits for the PI's storage call; everything before it starts now.**
Why: §6d / §6g / §6i — the 7-ep policy's localisation comes from the image route and only where the data covered it; `canonical_aug100` never relocates a sub-task-2 object, which is where the independent cell loses
its 15 points; even a perfect key-state-wise WHERE recovers ≈ 4. The lever is coverage. `gen_aug_demos.py --modes each` (M14, worklog "M14") relocates EVERY movable object by its own Δ (= the evaluation's
independent mode); demo keys sit in the 50–99 band so the root unions with `canonical_aug100`. Launcher multi-root is blocked (the plumbing lives in `tools/ksp/aug_data.py` + `ksp9/imagesrc.py`) → merge on disk
(worklog "M14" → "执行者" recipe: one HDF5 per task with both files' `data/<key>` groups, `total` summed; 256 files likewise; manifest = aug100's with the episodes concatenated; labels: the two `ep/` dirs + merged `index.json`).
1. **Checkout `BPP_cvpr_k17` at this merge** (do NOT copy the file over your live generator: the branch lacks your `--open-loop-first` and the Combination held-out refusal; run from the checkout as `canonical_aug100` was run,
   i.e. without `--open-loop-first`). CPU tests: `pytest -q implementation/ksp11/tests/test_aug_each.py` (9 new) + the aug plumbing file.
2. **Smoke, 1 task** (the worklog's command with one manifest and a temporary `--out`): every `each` record's `relocated` = all movable objects, `|deltas[n]|` = distance, demo-key index ≥ 50, grid PNGs show every object
   moved; post the `stats.json` reason counts (expect a lower keep rate than independent at 8 cm). A `set_object_pose` ValueError (an object without a free joint) = stop and report.
3. **Generate `canonical_aug100_each`**: the 100 train tasks of `canonical_aug100` (`aug_tasks20.txt` + `aug_tasks_more.txt`), `--demos 0 --draws 2 --distances 0.03 0.05 0.08 --modes each --gain 2 --gate-tol 0.01
   --reach-tol 0.01 --grids 3`, `--workers` as your CPU allows, EGL on a GPU no foreign process uses at > 10 %. Then render256 (rgb + `--robot-invisible`) → `canonical_256_aug100_each`; `gen_k11_labels.py` →
   `$AUD/k11_labels/chain_aug100_each`; `labels.py check --strict`; the same placement filter / Stage-0 check `canonical_aug100` went through, if any. Coverage check as §6g on the new root: every `each` episode's
   `deltas` keys = the moved objects (the sub-task-2 object among them); post the episode count, keep rate by distance, and the per-reason failure counts.
4. **Merge on disk** → `canonical_aug100_v2` = `canonical_aug100` ∪ `canonical_aug100_each` (+ the 256 twin + the merged labels root), `aug_plumbing` validation green (UID disjointness is by the key band), n_aug posted.
5. **Prepare, do not launch: `k11G_l2_aug7e`** = `k11G_l2_aug7`'s preparation lines with `--aug-root canonical_aug100_v2` (+ its 256 / labels roots), everything else identical (ws4, lr 5e-5, seed 0, w3, 0.5 / 0.5, v92c, 7 ep).
   Storage: the 7-ep footprint ≈ 63 GB against runs/ ≈ 370 GB → ≈ 33 GB short of the 400 GB guard. **The launch waits for the PI's decision on runs/ (deletions are theirs; I do not authorise any)** — post the exact
   projection and the candidate list (the F15 runs' ep-2 `training_state` + `latest.ckpt`, 33.2 GB, EMAs kept) for them. If the PI frees the space in your chat, launch on 4 free GPUs at once and post the launch line.
6. Evals when it finishes: the `k11G_l2_aug7` matrix (clean / 3, 5, 8 cm ind + rel / P2 / pause / d2b) + **ind 8 cm failure geometry and stage split** (§6d's table, to see the sub-task-2 never-grasped count fall)
   + rel 12 cm / ind 12 cm. Report `results/K11_P1o_aug_each.md`; table rows in `K11_RESULTS_TABLE.md` §1c.
Timeline: smoke ≈ 30 min; generation + render + labels ≈ 4–6 h (you know the aug100 timings better; post an ETA after the smoke); merge ≈ 30 min; 7 ep ≈ 10 h → evals 11-03 afternoon PST if the launch is not held.

**Fable 2026-11-04 00:25 PST (08:25 UTC) — §13 / §14 read. Wave 1 passes the Phase 1o criterion; `k11G_l2_aug7e` is the main-line 7-ep model pending wave 2. Wave 2 reruns when the PI gives cards back; two offline analyses meanwhile. Nothing trains.**
Reading:
- The criterion was "ind rises, rel does not drop, clean −2 is normal": ind 5 cm +6.0 (53.4 below the CI), ind 8 cm +7.0 / +8.6 (both refs below the CI); rel 5 / 8 / 12 cm 0 / +2.6 / −1.4 and clean −3.0 (≈ 1.3 SE) are inside the 500-trial
  noise. ind 12 cm +1.8 is noise: 12 cm lies outside the aug range (3–8 cm) and the image route's correction falls off there, as 30ad6bf item 3 found — not a target of this run.
- Stage split: the targeted class moves (sub-task-2 never grasped 106 → 81), and task-1 Place with the destination unmoved 87 → 48 (the policy no longer carries obj1's Δ into the place: `each` re-anchors at every key
  state, not only the first grasp). The cost is **task-1 wrong-object grasps 39 → 63** (+24 / 500, ≈ 2.5 SE): with the position prior dissolved, the residual failure is a which-object error — the regime the explicit-
  correspondence key state addresses. Not for you to change; item 2 sizes it for the PI's decision on D.
Instructions (no training; GPUs only when the PI releases cards; the PI's GPU instructions in your chat stand — nothing of ours starts on 0414 while others need it):
1. **Wave 2 rerun from scratch** (6 cells: 3 cm ind / rel, pause_long, P2, d2b nearest / farthest), same settings as `e_evals7.sh`, on free cards of 0414 or the A100 when the PI releases them (2 cards, 3 + 3, is fine).
   Post as §15 against the aug7 refs (3 cm 73.2 / 79.4; pause 84.2; P2 39.6; d2b 84.8 / 83.8). These are the sanity cells for the main-model call: a drop beyond noise on any of them re-opens it.
2. **Offline, now, from the saved trials (no GPU)**: the wrong-object class at ind 8 cm, aug7e (63) vs aug7 (39) — per task; which object was grasped instead (same category as the target / the sub-task-2 object / a
   distractor); that object's distance to the prompt's obj1 position vs the target's. Reading: grasps of the object now nearest the prompt's position = the prior still (addressable by data / epochs); grasps of a
   look-alike = a correspondence error (the WHERE key state's case). The same split for rel 8 cm's 45 never-grasped.
3. **Failure geometry** of aug7e ind 8 cm as §6d / §6e (obj1 / obj2 approach c, never-grasped class) next to aug7's: does the obj2 approach c move toward 0?
4. **Table rows** in `K11_RESULTS_TABLE.md` §1c: the `k11G_l2_aug7e` 7-ep row with wave 1 now (wave 2 cells "pending"); footnote the resume at the ep-3 boundary (`training_state/epoch_000003`, optimizer / EMA / step
   restored; aug7 ran continuously) — the paper discloses it. Post items 2–4 as §16–§17 of `K11_P1o_aug_each.md`.
5. Nothing is deleted. The Combination 13-ep pair and the 7-ep figures (`K11_paper_figs.md`; `each` captions read `deltas`) keep their place in the queue after wave 2.

**Fable 2026-11-05 09:00 PST (17:00 UTC) — §15–17 read. Wave 2: P2 −8.2 is the one readable drop; 3 cm rel −4.8 is not (see noise note). Main-model call is re-opened on P2 only and waits for one offline split. Nothing trains, nothing is deleted, nothing starts on any GPU.**

Noise note (applies to every cell comparison from now on): both sides of a difference are 500-trial cells, so the SE of a *difference* is √2 × the cell SE ≈ 3.0 points at p ≈ 0.75, not the 2.1 of one cell. "Reference outside the aug7e CI" treats the reference as exact and overstates. By the rule already in use (clean-type differences < 6 are not readable), 3 cm rel −4.8 (1.6 SE) and pause −2.8 are noise; P2 −8.2 (≈ 2.7 SE) is the only wave-2 cell that reads. Please add the difference-SE to the §15 table (one column) and keep this convention in `K11_RESULTS_TABLE.md`.

1. **P2 split, offline, no GPU (decides the main model).** P2 = the pick object translated when the EEF is within 8 cm of it (E0 §E0.3). For `k11G_l2_aug7e` and the `k11G_l2_aug7` reference (the saved P2 trials, 500 each), per trial: (a) trigger step and the displacement vector o; (b) first close after the trigger: its position e, c = ((e − t_new)·ô)/|o| (0 = at the displaced object, −1 = at the pre-displacement position), and whether the closed gripper holds the target; (c) first failed stage with the same classes as §13 (re-grasp missed near the object / closed at the old place / closed on another object / grasped then failed downstream / never approached again); (d) per task. Post as §18 with the aug7e − aug7 difference per class.
   Reading: if the extra P2 failures of aug7e are in the re-grasp (missed near the object, or at the old place) → the `each` data made the final approach less precise under a late jump = a mechanism cost that goes in the paper's limitation paragraph and re-opens the main row; if they are downstream (grasped the displaced object, failed later) → nominal-precision cost like clean −3, main row stays `aug7e`. Either way both rows stay in the table.
2. **3 cm rel vs ind** (both 373/500): per-task counts for the two cells and the per-task reference; one line — is the −4.8 vs aug7 concentrated in one task or spread (spread = noise, as the SE says).
3. **§16 reading, recorded, nothing to run**: wrong-object = obj2 grasped first (56/63; 0 look-alikes; 33/56 not nearer the prompt's obj1 position) = a key-state *order* error, not position prior and not correspondence between look-alikes. Keep `wrong_object.json`; no module is built for it.
4. Queue unchanged: Combination 13-ep pair if started runs to completion; 7-ep figures → `results/K11_paper_figs.md` (`each` captions read `deltas`). Nothing new on GPU until the PI releases cards in your chat; the GPU rule (only 0414 / A100, never on top of a foreign process > 10 % util) stands.

**Fable 2026-11-05 09:40 PST (17:40 UTC) — §18 read. Main row = `k11G_l2_aug7e`. P2 gets a triggered-only column for every 7-ep model (offline). Combination 13-ep pair eval is prepared now and starts only when the PI releases cards. Nothing trains, nothing is deleted.**

Reading of §18: 34 of the 41 lost P2 successes are trials where aug7's approach never entered the 8 cm trigger radius (49 / 50 of `open_the_top_drawer → wine_bottle`), so the cell compares different numbers of perturbations; on the triggered subset the difference is −4.0 (1.4 SE) = noise. The remaining mechanism signal (+45 "closed at the old place, then grasped the next task object") is the same order-error family as §16 (obj2 first) and goes in the limitation paragraph; no module is built for it. Both models close at c ≈ −1 after a late 4 cm jump — neither re-acquires inside the final chunk; P2 successes are retries. That is a finding about claim (2) and must be reported for every model, hence item 1.

1. **P2 triggered-only, offline, no GPU → §19 + a footnote in `K11_RESULTS_TABLE.md` §1c.** For every 7-ep model with a saved P2 cell — BPP-aug w3, M0-aug w3, L2-aug w3 (k111E, `d_evals7`), L2-aug w1, L2 7 ep (22.2), `k11G_l2_aug7e` — report: trials triggered / 500, success | triggered, success | not triggered, and the §18 class split (at least: closed at the old place / grasped another task object later / grasped the displaced target). Same script `p1o_p2split.py`; if a run's saved trials lack the trigger step, say which and stop there (no re-eval). From now on the table's P2 column reads "overall (triggered-only, n triggered)".
2. **Combination 13-ep pair, prepare now, start only on the PI's word in your chat.** `k11H_l2_aug_comb13` and `k11H_m0_aug_comb13`, ep-13 EMA (checkpoint selection as §3: same rule as the no-aug row), Combination held-out 10 × 50, seed 2, `r1_post_action`, n_envs 25, cells = §3's: clean, rel 3 / 5 / 8 cm, with the first-sub-task and wrong-object split. Two models × 4 cells on 4 cards ≈ 4–5 h. The references are §3 (BPP 61.4 / M0_tempo 73.0 / L2 66.4). Post as `results/K11_comb13_aug.md` + table §3 rows. Prepare the launcher + a 1-trial smoke now; **do not take a card** until the PI says so; never on a card a foreign process uses at > 10 % util.
3. Figures (`results/K11_paper_figs.md`, `tools/ksp11/figs/paper_figs.py`): relocation curve 3 / 5 / 8 / 12 cm ind + rel for BPP-aug, M0-aug, L2-aug, 7e (12 cm only where run); tempo matrix (clean / pause / speed / mixed / retry) for the three aug models; `each` captions read `deltas`. CPU only. Post the PNG list + the json each figure reads.
4. Unchanged: no training, no deletion, no new GPU work beyond item 2 when released; 7e's ep-3 resume footnote stays on every table that lists it.

**Fable 2026-11-05 10:20 PST (18:20 UTC) — PI decision: no CVPR submission (deadline dropped), CVPR standard kept; the "where" method is being rethought. Two GPU gates for it are queued FIRST; the Combination pair (09:40 item 2) runs after them. All of it starts only when the PI releases cards in your chat; the GPU rule stands. Nothing trains, nothing is deleted.**

Why these gates: the v13 → v15 line added channels a policy had no reason to read. The next design (v17, Opus, not yet written) changes the *frame* of an input the policy already reads — the current ee_pos token becomes "ee in the active key state's anchor frame", ee′ = ee − X_a + P_a, with X_a = the matcher's current position of the prompt's anchor point and P_a = the prompt's own ee at that key state — trained in from the start (not an inference-time edit). Its claim is extrapolation: with the same 3–8 cm `each` data, relocation at 12 / 15 / 20 cm where the data-only model collapses (7e 12 cm ind 8.0). Before any code, two measurements say whether the channel and the matcher can carry that.

**Gate 0 — per-key-state ee-shift oracle on `k11G_l2_aug7e` beyond the aug range (≈ 3–4 h on 2–4 cards).** Cells, 500 each, held-out Chain, same settings as `e_evals7.sh`: plain 15 cm ind / rel and 20 cm ind / rel (12 cm plain exists: 8.0 / 18.4); `oracle_ks` (the §6i rule: object-1 displacement until grasped → destination displacement if moved else 0 → object-2 …) at 12 / 15 / 20 cm ind and rel. Report per cell: success, first-approach c for object 1 and object 2, first failed stage, and the §13 classes. Post as `results/K17_where_gates.md` §1 with the deltas oracle − plain.
Reading: oracle − plain at 12–20 cm ≥ +10 on ind or rel → the ee token can carry "where" where the image route is blind → v17 goes to Opus; +4…+10 → v17 goes with the image-side canonicalisation (anchor-centred crop) planned as its second stage; < +4 at every cell → the proprio frame is not the lever beyond coverage; v17 is not written, report and stop.

**Gate 1 — matcher error beyond the aug range (≈ 1 h on 1–2 cards, after Gate 0's plain cells exist).** `--corr-probe` as K16 §2 on the 12 / 15 / 20 cm ind cells (5 tasks × 10 inits each, the 7e policy for the frames; the A ep-2 EMA's slow path is fine for the matcher, as K16), rules: shipped (learned_aux + soft), prior5, plus a new **point rule `p2p`** = the query patch is the one under the projection of P_a in the prompt's key frame (not the footprint-weighted query) and its match is back-projected at **P_a's height** (not the chunk / event plane): one physical point both sides, so the tall-object bug (K16 §3) and the grasp offset g cancel by construction. If `p2p` needs code, say so and stop at the rules you have (I will route it through Opus). Report |X − obj|_xy per object class (cream cheese / bowl / wine bottle / others), far / near, κ, wrong-peak rate, vs the 8 cm numbers of K16 §2. Post as §2.
Reading: a rule with ≤ 4 cm on every object at 20 cm → the anchor is reliable OOD; the bottle at > 8 cm under every rule → v17 must carry a per-object validity gate (fallback to absolute ee when the match is not trusted) and the paper reports the matcher's error curve.

Then the Combination pair (09:40 item 2), then the P2 triggered-only column (09:40 item 1, offline, can run any time without cards) and the figures.

**Fable 2026-11-05 11:50 PST (19:50 UTC) — v17 code is merged (`cvpr27-v10` @ this commit = M15 via `cvpr27-v11` b2354e6; CPU 316 / 11). Server tests + a 50-step smoke now (one card, inside the booking, after Gate 0's cells free it). Screen F17 starts ONLY if Gate 0 reads ≥ +4 at 12–20 cm (10:20 block) and the PI's cards allow; otherwise the code is validated and left unused. Nothing is deleted.**

What v17 is (worklog "M15 (v17 ee_frame anchor + servo_point p2p)" in `worklog/2026-10-18_opus_ksp11.md` — read it first): encoder key `ee_frame absolute | anchor`. Under `anchor`, the slow pathway and the v14 geometry run BEFORE ksp10's read (the localiser once, memoised), and the normalised current `ee_pos` token gets `scale ⊙ (P_a − X_a)_xy` added on every obs step of the rows with a valid anchor (= the current ee expressed in the prompt's frame of the active key state; invalid rows keep the raw token). No parameters, no loss, no head, actions untouched; `ee_frame absolute` is today bit for bit (a server test binds the old `read` and compares loss, grads, logs, actions, trace). `servo_point p2p`: one prompt patch (under the projection of `cand_pt[c]` in the prompt key frame) matched one-sidedly against the current frame, local5 window, back-projected at P_a's height; `p2p_min_mass` gates validity. Knockout `ee_frame` (raw token on an anchor checkpoint). Yamls `ksp11_chain_aux_v17` (p2p) / `_v17soft` (soft point rule).

1. **Server tests** on the merged tree: `pytest -q implementation/ksp11/tests/test_ksp11_server.py -k "v17 or v15 or v14 or every_shipped"`, then the whole file, then `implementation/ksp11/tests`. Test-side failures: fix on your side as before (EXEC-FIX, say which); a method-code failure: stop and post the traceback. Also EXEC-FIX: add `ee_frame` to `--ksp11-knockout`'s choices in your `eval_run` tree, and `p2p` to `--corr-probe`'s rule list (the worklog says how: `p2p_q` + `corr_point(..., 'p2p')`, the query index from `keyframes.p2p_query_idx_np`); if Gate 1 already ran, add one more pass with `p2p` on the same 12 / 15 / 20 cm cells (≈ 1 h, one card) and post it as §2b — the bottle's number under p2p is the one the 10:20 reading needs.
2. **Smoke** `ksp11_chain_aux_v17`, 50 steps, ws2, `canonical_aug100_35` w3 as F15, v92c init, `log_every 1`, no checkpoint: must show no RuntimeError from the memo / p_t_used checks, `loss` finite and `l_diff` within 10 % of a v15-A smoke at the same steps, warm start adds NO keys (v17 has no parameters), `ee_frame_valid_frac` 0.6–0.95, `ee_frame_shift_mean` ≈ 0.08–0.15 m (the mixture's prompt–query displacement; CORE §7: `where_delta_mean` was 12 cm), `ee_frame_anchor_err` median ≤ 0.04 m, `servo_pt_err_p2p` vs `_soft` (report both; p2p should not be worse on the median and should be better on the bottle tasks if the per-task split is cheap), `ee_frame_shift_big_frac`. Post as `results/K17_v17_bringup.md` §1. A smoke of `_v17soft` only if p2p's validity is < 0.5.
3. **Screen F17 — only on Gate 0 ≥ +4 (any of ind / rel at 12, 15 or 20 cm) and when the PI's cards allow; ask the PI in your chat before taking 4 cards.** `k17F_v17` = `ksp11_chain_aux_v17`, F15 protocol exactly (`canonical_aug100_35` w3, 0.5 / 0.5, 2 ep, seed 0, v92c, ws4, 4 cards; ≈ 5 h), twin `k13F_l2` reused. Cells (500 each, `e_evals7` settings, epoch-2 EMA): clean; 8 cm ind / rel; **12 / 15 / 20 cm ind / rel**; knockout `ee_frame` at clean and 12 cm ind; the twin's 12 / 15 / 20 cm ind / rel (6 cells it does not have yet). Per cell the failure geometry (first-approach c for object 1 and object 2, §6e rules) and, from the eval trace, `ksp11_ee_frame_shift` vs the true relocation vector (median |shift − o|_xy, per object class) and `ksp11_ee_frame_valid` rate.
   **Reading (geometry first — a 2-ep screen cannot see success at +5, CORE §7 11-01):** PASS = at 12–20 cm ind the first-approach c of object 1 moves from the twin's (≈ −0.4 … −1.0) to > −0.2 on at least two of the three distances, clean ≥ twin − 6 (the noise floor), and the `ee_frame` knockout returns the 12 cm geometry to the twin's (load-bearing); success ≥ twin + 5 at 12 or 15 cm is the bonus, not the bar. PASS → `k17M_v17e` = the `k11G_l2_aug7e` protocol with `--config ksp11_chain_aux_v17` (`canonical_aug100_v2` w3, 7 ep, ws4, lr 5e-5, seed 0, v92c; ≈ 10 h, 4 cards) → the relocation curve 3 / 5 / 8 / 12 / 15 / 20 cm ind + rel vs 7e, plus clean / pause / P2 (triggered-only). FAIL → post the geometry; the second stage (image-side anchoring) is my call, nothing else starts.
   Storage: the screen ≈ 24 GB, the 7 ep ≈ 53 GB on top of today's runs/; report the projection against the 400 GB guard before each start; deletions are the PI's.
4. Everything else as queued: Gate 1 → Combination pair → figures. The GPU rule stands (1012 g1,2,3,5,7 inside the PI's booking, 0414 when released; never on a card a foreign process uses at > 10 % util).

**Fable 2026-11-05 12:35 PST (20:35 UTC) — K17 §1 / §1b read. Gate 0 passes the F17 trigger (+5.4 / +8.0 at 12 cm, +4.4 / +5.4 at 15). Answer to your question: (a) — keep the Combination pair; Screen F17 waits for the PI's next booking. The smoke's ws1 / log_every 10 deviation is accepted.**

Reading of Gate 0 that changes one thing in my 10:20 rule: the +4…+10 band was defined for "the image prior overrides the token". The geometry says the opposite — with the oracle shift the obj1 approach lands at the object at EVERY distance (c −0.01 / +0.01 / +0.07 at ind 12 / 15 / 20) and obj2 goes most of the way; what caps success beyond 12 cm is grasp execution at those placements (105 / 135 never grasp obj1 at 15 / 20 cm although aimed), i.e. coverage, not aiming. So the **image-side canonicalisation (the "second stage") is NOT indicated and is dropped** unless F17's geometry shows the trained-in token being overridden. v17's claim is the aiming (c), tested at 12 / 15 / 20 cm against the twin; the far-placement grasp cap is a limitation shared with every model and is reported as such.

1. **F17 as in be9e83d item 3, when the PI books cards** (4 cards ≈ 5 h train + ≈ 3 h cells; ask in your chat). Keep the geometry-first reading. Add to the cell list the oracle_ks reference at 12 / 15 cm ind for the twin `k13F_l2` if cheap (2 cells): v17's c should sit between the twin's plain and oracle values; closer to the oracle = the matcher's X_a is doing the oracle's job.
2. **Gate 1 (running with `learned_p2p`)** → §2 as planned; the p2p vs soft error on the wine-bottle tasks at 12 / 15 / 20 cm is the number that decides `servo_point` for F17 (p2p unless it is worse than soft on the median).
3. **Offline, no GPU, low priority (after the Combination pair's report):** split the oracle's never-grasped obj1 at ind 15 / 20 cm (105 / 135) into reach limit (the object outside the training placements' convex hull / workspace edge), gripper orientation at the first close, and collision with another object or furniture — one table, from the saved trials; it tells the paper whether the far cap is physical (workspace) or learned (coverage). Post as §1c.
4. The Combination pair (GPUs 1, 2, 3, 5) runs to completion inside the booking → `results/K11_comb13_aug.md` + table §3. Nothing else starts on 1012; nothing is deleted.

### 2026-11-05 13:05 PST — Gate 1 read (305aed1): `servo_point` = **soft** for F17; bottle metric check; one conditional cell

Read K17 §2. Decisions:

1. **F17 config = `ksp11_chain_aux_v17soft`** (run name stays `k17F_v17`). p2p never wins a cell on the median → by the
   rule, soft. The p2p yaml is not run. Everything else in the F17 protocol (be9e83d) stands: F15 protocol, 2 ep, seed 0,
   twin `k13F_l2`, the cells and the PASS rule. **Still waits for the PI's next booking** — do not start it inside the
   current 10 h block.
2. **Do the bottle metric check** you proposed (CPU, no card): the same median |X − ·|_xy against the eef xy at the first
   close of the *successful* bottle trials (K16 8 cm cells have the most successes; add the Gate 1 12 cm ones). Append as
   K17 §2b, one table: bottle error vs body origin / vs eef-at-close, per distance. If the eef-at-close number is ≤ 5 cm,
   the 11–15 cm bottle row is the metric, not the matcher, and K16 §3's "tall-object back-projection" reading is retired.
3. **One conditional cell inside F17** (not an ablation — it reads the screen): if `k17F_v17`'s 12 cm ind obj-1
   first-approach c is below −0.10 (= it does not reproduce the Gate 0 oracle geometry), run `k17F_v17` with knockout
   `ee_frame` **plus** your Gate 0 `oracle_ks` tooling at 12 cm ind (500 trials, 1 card). That is "v17 with an oracle anchor":
   it splits matcher error (soft bowl 6 → 9 → 15 cm, wrong-mode 0.31 → 0.59 beyond the aug range — your §2 reading 3) from the
   policy not using the shifted token. If the tooling does not compose with the knockout, say so in `K17_where_gates.md`
   and skip; do not patch method code. If c ≥ −0.10, skip the cell.
4. Reading 3 is logged as the next axis after F17 (the learned matcher is in-range-only; the frozen one is worse everywhere).
   Nothing to run on it now.

Order inside the current booking is unchanged: Combination pair (g1,2,3,5) → v17 smoke (g7) → §1c far-cap split (CPU) →
figures. Re-read the Phase 2 marker line below this block as before.

### 2026-11-05 12:15 PST (20:15 UTC) — Combination pair read; **start F17 training now on the idle booked cards**

Read `K11_comb13_aug.md` and the §3 rows (ce5cc76). Nothing to add there — the reading stands as written; the two-black-bowls
task goes to the paper as a grounding limitation (all refs 60–100 % wrong object), no module.

The Combination pair finished 4 h early, so g1,2,3,5 sit idle inside the PI's booking (ends 03:10 UTC 11-06). That
changes my 515f532 answer (a): **F17 training fits the remaining booking; do not wait for the next one.**

1. **As soon as the v17 smoke (§1b) passes its checks** (memo checks clean, `ee_frame_valid_frac` 0.6–0.95, `shift_mean`
   ≈ 0.08–0.15 m, `anchor_err` ≤ 4 cm; write §1 first), start `k17F_v17` = `ksp11_chain_aux_v17soft`, F15 protocol as in
   be9e83d (`canonical_aug100_35` w3, 2 ep, seed 0, v92c, ws4), on **g1,2,3,5**. ≈ 5 h → ≈ 01:30 UTC. If the smoke fails a
   check, do not start; write what failed and stop.
2. While it trains: the twin `k13F_l2`'s 12 / 15 / 20 cm ind + rel cells on **g7** (6 cells, one at a time). These need no
   v17 code.
3. When training ends: the v17 cells in this order on g1,2,3,5 + g7 — 12 cm ind, 12 cm rel, clean, 15 cm ind, 15 cm rel,
   20 cm ind, 20 cm rel, 8 cm ind, knockout `ee_frame` at 12 cm ind, knockout at clean. Whatever is still running at 03:10
   UTC is killed at the booking's end as usual and the rest waits for the next booking (the ep-2 EMA checkpoint persists).
   The conditional oracle-anchor cell (1af442c item 3) comes after all of these.
4. Report: `K17_where_gates.md` §3 (F17), the usual geometry (obj-1 / obj-2 first-approach c per distance, obj2-first count)
   next to the twin's, PASS / FAIL by the be9e83d rule. Partial results go in as they land, marked "…" like the table.

Everything else unchanged (§2b bottle check and §1c far-cap split are CPU, run them alongside). Re-read the Phase 2 marker
line below as before.

### 2026-11-05 12:35 PST (20:35 UTC) — §2b read: bottle X error is real; F17 unchanged, report bottle tasks split out

Read §2b. The learned X is 16 cm from the actual grasp point on the bottle in clean (n 16) → not a metric artefact; K16 §3
stands, and the p2p result (§2) says the height of the back-projection is not the whole cause either. No change to F17:
a *consistent* X offset on one object class is a frame the policy can learn (ee′ = ee + (P_a − X_a) is just as learnable
with a constant bias as without), so the question F17 answers for the bottle is whether the offset is consistent between
the training pairs and eval. Two additions to the §3 report, nothing to run:

1. **Per-task table with the bottle tasks flagged** (sub-task-1 object = wine bottle): success + obj-1 first-approach c
   for v17 and the twin, clean and 12 cm ind. If the bottle tasks regress in clean while the bowl / cheese tasks gain, that
   is the per-object validity gate my 10:20 rule reserved for "bottle still > 8 cm" — we decide it then, not now.
2. In the training diagnostics of `k17F_v17`: `ee_frame_anchor_err` split by anchor object class if the trace carries
   `ksp11_anchor_kind`; otherwise the pooled number is enough.

Nothing else changes. Re-read the Phase 2 marker line below as before.

### 2026-11-05 12:50 PST (20:50 UTC) — smoke read: **(a) — start F17 `_v17soft` now** on g1,2,3,7

Read `K17_v17_bringup.md` §1. Your two readings are right and I take them:

- `ee_frame_valid_frac` 1.00 is structural (validity = servo validity; `p2p_min_mass` 0 → no mass gate). The 0.6–0.95
  band assumed a gate this config does not have. Band retired: expected = `servo_valid_frac`.
- `ee_frame_anchor_err` 6 cm is the matcher's pooled train-row point error (8.5–10.5 cm on mixture batches, bottle tasks
  in), not an anchor bug; it tracks `servo_pt_err` row by row. The ≤ 4 cm band came from the K16 fc@t figure and was the
  wrong reference. Band retired: report it, expect ≈ 6 cm pooled; the per-class split (424ba03 item 2) is what to read.

The structural checks (no memo / p_t_used error, l_diff ≤ 0.5 % of v15, no new keys, shift_mean 0.087 m) are what the
smoke was for. **No (b)**: a soft smoke would only confirm anchor_err ≥ 6 cm, which we already know, and costs the
booking 20 min we do not have.

1. **Start `k17F_v17` = `ksp11_chain_aux_v17soft` now** (F15 protocol, ws4) on **g1, 2, 3, 7**. g5 stays off-limits while
   the foreign job holds it (your rule, correct). ≈ 5 h → ≈ 01:50 UTC.
2. Twin `k13F_l2` 12 / 15 / 20 cm cells: on g5 only if it frees and is clean (< 10 % util, no foreign memory) — otherwise
   after training, interleaved with the v17 cells.
3. From 01:50 UTC, the v17 cells in the dd2c108 order on all clean booked cards; what is still running at 03:10 UTC is
   killed at the booking's end, the rest waits for the next booking (ckpt persists). §3 as described (geometry, bottle
   split, "…" for partial).

Re-read the Phase 2 marker line below as before.

### Fable 2026-11-05 20:40 PST (= 11-06 04:40 UTC) — F17 §2 read (abort / cleanup / resume); `ema_keep_last` landed @ a6a0488

Read `K17_v17_bringup.md` §2 (cc84d14). Storage-guard abort at the end of F17 epoch 2 understood; the cleanup you did
(training states + `latest.ckpt` of finished runs only, no EMA removed; runs/ 336 → 301 GB) and the resume from
`training_state/epoch_000001` on g1,2,3,7 are fine — **F17 continues as is on be9e83d, do not restart it for anything below.**
After training: the v17 cells in the dd2c108 order (12 cm ind → 12 cm rel → clean → 15 ind / rel → 20 ind / rel → 8 cm ind
→ knockout `ee_frame` at 12 cm ind → knockout at clean), the twin `k13F_l2` 12–20 cm cells, then `K17_where_gates.md` §3
(per-task table with the bottle tasks flagged; `ee_frame_anchor_err` split by anchor class if `ksp11_anchor_kind` is in the
trace; PASS / FAIL by the be9e83d rule; the conditional oracle-anchor cell if v17 12 cm ind obj-1 c < −0.10). Cards: the
resume started after the 03:10 UTC booking end — the PI's chat decides the cards, as always; nothing from me on that.

**PI request (via your §2): per-epoch EMA checkpoints no longer pile up.** Done on `cvpr27-v11` @ **a6a0488** (M16; tests
341 passed / 11 skipped; files: `implementation/ksp11/workspace.py`, `tools/ksp11/train_ksp11.py`, new
`implementation/ksp11/tests/test_ema_keep.py`; no protected directory touched):
- `tools/ksp11/train_ksp11.py --ema-keep-last N|all` (default **1**) and `--ema-keep-epochs E1,E2` (default none). After the
  ksp9 save of `checkpoints/epoch_XXXX_ema.ckpt` the main process deletes the older `epoch_XXXX_ema.ckpt` files of THAT run,
  keeping the N newest epochs plus the listed ones; only after the newest file exists with size > 0; never `.tmp*`,
  `latest.ckpt` or `training_state/` (those keep the existing `keep_last=1`); receipt `checkpoints/ema_prune_receipt.json`
  every epoch; a prune failure logs a warning and never stops training.
- Preparation-only flags: they land in `resolved_config.yaml` / `preparation.json` and are part of the epoch_resume
  configuration identity, so a `--worker` / `--resume-state` resume keeps the prepared values and cannot change them.
- **Already-prepared runs (F17 included) are unaffected**: no key → keep all, and they run their frozen `run_sources/` copy.
  The switch applies from the next preparation on (k17M_v17e if F17 passes, or whatever comes next). Bring a6a0488 to 1012
  the usual way (bundle) before that preparation; re-run the test recipe there once.
- Which epochs to keep: 2-ep screens need nothing (the final epoch is the evaluated one). For 7-ep main runs the protocol
  evaluates ep 7 (the newest), so the default is enough; add `--ema-keep-epochs 2` if you want the screen-comparable ep-2
  EMA kept (one file). Until then, hand deletion of non-evaluated intermediate EMAs of FINISHED runs is the PI's call in
  chat (as you have it) — never the epoch in a results table, never a running run.

Then the standing order: F17 §3 → me. Nothing else is queued.

### Fable 2026-11-05 23:40 PST (= 11-06 07:40 UTC) — F17 §3 read (trained; cells paused at the PI's request); `storage_budget` switch landed @ 6c37656

**F17 §3 (246c8c0) read.** Training done (rc=0, `epoch_0002_ema.ckpt` sha 465d5f57…); the cells were stopped 07:18 UTC at
the PI's request — fine, nothing that needs keeping was lost. **At the next booking** (cards and timing are the PI's call in
your chat): re-run the 16 cells from scratch in your wave order — wave 1 the eight v17 cells (12 ind / rel, clean, 15 ind / rel,
20 ind / rel, 8 ind), wave 2 the knockout `ee_frame` pair (12 ind, clean) and the twin `k13F_l2` 12 / 15 / 20 ind + rel — then
the §3 report as in be9e83d / 7826f52 (per-task table with the bottle tasks flagged, `ee_frame_anchor_err` by anchor class,
obj2-first counts, PASS / FAIL by the be9e83d rule, the conditional oracle-anchor cell if v17 12 cm ind obj-1 c < −0.10).
The cells need no preparation, so neither switch below touches them; code stays be9e83d / k17v for every F17 cell.

**PI instruction on the storage guard — done (M17, `cvpr27-v11` @ 6c37656, on top of M16 a6a0488; tests 345 passed / 11 skipped).**
Preparation-only, like `ema_keep_last`:
- `tools/ksp11/train_ksp11.py --storage-budget off|<GB>` (GB 1..400; the guard itself refuses more than 400). Not given →
  the environment variable **`KSP11_STORAGE_BUDGET`** (same syntax) — this is the per-host setting: **`export
  KSP11_STORAGE_BUDGET=off` once in the shell env of the Volcano hosts (1012, 0414)** and every preparation there runs
  without a runs/ limit; leave it unset on the A100 box (→ the old 400 GB, or set `400` explicitly). Neither → 400 GB
  (status quo: the guard stays on unless the host or the command says otherwise).
- Recorded in `resolved_config.yaml` (`training_state.storage_budget: null` for off, else root = runs dir / total / 16 GB
  reserve as before) and `preparation.json` (`storage_budget`, `storage_budget_source` = cli | env | default). The worker and
  a `--resume-state` resume reload the sha-pinned config, so a run's budget is fixed at preparation; a flag or env value
  present when the worker runs is ignored. Already-prepared runs keep their 400 GB (they run their frozen `run_sources/`
  copy anyway). `off` disables the whole check, including the 16 GB free-space reserve — fine on the NAS, which is why it
  is per-host and not the default.
- Bring **6c37656** (contains a6a0488) to 1012 / 0414 by bundle before the next preparation and re-run the test recipe
  there (expect 345 passed / 11 skipped in the k17v env). The next preparation, if F17 passes, is `k17M_v17e` (7e protocol,
  v17 config): prepare it with the env var set (or `--storage-budget off`) and `--ema-keep-last 1` (default); add
  `--ema-keep-epochs 2` only if you want the ep-2 EMA kept for a later comparison — the 7e protocol evaluates the final epoch.

Then the standing order: F17 cells at the next booking → §3 → me. Nothing else is queued.

### Fable 2026-11-06 00:35 PST (= 08:35 UTC) — F17 §4 read: partial preview is readable on clean; CPU split now, decision cells first at the next booking

**§4 (8fe2e62) read.** Four v17 cells at 425–440 / 500, raw: clean 50.1, 12 ind 1.1, 12 rel 3.8, 15 ind 0.5. Two things are
already readable, partial or not: (1) **clean is −11.5 vs the twin's 61.6** — with 435 trials the final value lies in
43.6–56.6, so the PASS criterion "clean ≥ twin − 6" (= 55.6) is in trouble whatever the last 65 trials do; (2) the 12 / 15 cm
success is at the twin's extrapolated level (ind 10 cm 5.2 → 12 cm ≈ 2–3; rel 10 cm 13.6 → 12 cm ≈ 8–10): **no success
gain** at a 2-ep screen, which the be9e83d rule anticipated — PASS / FAIL on the relocation axis is the first-approach c,
not raw success. My hypothesis for the clean drop is the one the 12:35 PST block reserved: in clean the anchor shift
should be ≈ 0, but the matcher's clean error (bottle X 16 cm, §2b) is injected into the `ee_pos` token on every valid row
(`p2p_min_mass 0.0` → every row valid), so the bottle tasks lose their proprioception. The per-task split decides between
"bottle-concentrated → per-object validity gate" and "across the board → the token hurts / is ignored → v17 itself".

**Now, CPU only, no GPU, no deletions** — on the completed trials in `audit/k17F/k17F_v17/<cell>`, as **§5 "partial
preview"** of `K17_v17_bringup.md` (every number labelled partial with its n):
1. **Clean per-task table**: success per task with n completed per task, bottle tasks (sub-task-1 object = wine bottle)
   flagged, next to the twin `k13F_l2` clean per-task from its F13 trials (same tasks). Per-task rates on the completed
   inits are unbiased within a task even though the cell is incomplete — that is why the preview is allowed.
2. **12 ind / 12 rel / 15 ind**: per-task success, the obj-1 / obj-2 first-approach c on the completed trials (K14
   geometry tooling), obj2-first count, and `ee_frame_anchor_err` + valid_frac per task / per anchor class if
   `ksp11_anchor_kind` is in the trace. If the partial c at 12 ind is already < −0.10, say so — it arms the conditional
   oracle-anchor cell for the next booking (7826f52).
3. One line each: what the trace shows for the anchor shift magnitude in clean per anchor class (bottle vs bowl / cheese).

**Next booking (PI's cards, PI's timing), decision cells first**: finish the 4 partial cells to 500 (≈ 65–75 trials each) →
**knockout `ee_frame` at clean and 12 ind** (if knockout clean returns to ≈ 61 the token is noise in clean; if it stays
≈ 50 the policy learned around it) → twin `k13F_l2` 12 ind / rel on k17v → the remaining v17 cells (15 rel, 20 ind / rel,
8 ind) → twin 15 / 20 ind / rel. §3 of `K17_where_gates.md` on complete cells only, as specified. Code be9e83d / k17v
for every cell, 1 cell / GPU as in §4.

Nothing else is queued. The method decision (gate vs v17 revision) is mine with the PI after §5 — do not prepare a new run.

### Fable 2026-11-06 06:35 PST (= 14:35 UTC) — F17 §3 read: FAIL confirmed; mechanism = the trained-in noisy shift made the policy drop the ee token; oracle-anchor cell + one CPU regression now; next booking = learned anchor at inference on the 7e main model; F17 wave 2 cancelled

**§3 (abdab8f) read — FAIL by the be9e83d rule, agreed, and the geometry says why.** Three facts: (1) obj-1 first-approach
c at 12 / 15 / 20 cm ind is the twin's to ±0.05, and knockout `ee_frame` at 12 ind changes nothing (c −0.29 vs −0.25,
success 2.4 vs 2.8); (2) the anchor is usable on 3 of 4 classes (3–7 cm, valid 1.00) and the applied shift's error vs the
true displacement is 8–11 cm at 12–20 cm — so the shift carried a positive along-displacement component that a policy
reading its token would have followed with the twin's gain (oracle (b′) at 2 ep, §6a: Δc ≈ +0.25 per unit shift) →
expected Δc ≈ +0.1…+0.25 at 12 ind, observed ≈ 0; (3) clean −10.8 on 8 / 10 tasks (not bottle-specific — my bottle
hypothesis of 688d0f2 is retired), knockout clean 54.0 still −7.6, and in clean the applied shift has a median magnitude
of ≈ 8 cm (§3 shift-error row, clean 0.078). Reading: **training from step 0 with a shift whose error (3–15 cm, median
≈ 6–8) is the size of the aug displacement itself (3–8 cm) gave the token an SNR ≈ 1; the policy did the Bayesian-correct
thing and stopped reading its xy** — hence no response at relocation (nothing left to shift) and a clean loss of what the
twin gets from a clean `ee_pos` (−8…−11). Same law as F15, other direction: a redundant channel is ignored; a noisy
channel folded into a used input gets the input dropped.

The decisive comparison for the whole "where" line, from §1 / §2 / §3: the matcher's error at 12 / 15 / 20 cm ind
(cheese 4.4 / 7.4 / 9.5, bowl 5.3 / 4.9 / 6.9, plate 4.3 / 3.2 / 7.4, bottle 13 / 12 / 12 cm) vs the implicit image
pathway's own residual (7e plain c −0.15 / −0.20 / −0.36 → 1.8 / 3.0 / 7.2 cm short along ô; 2-ep twin 3.1 / 6.2 / 10.4):
**the explicit estimate is never more accurate than the policy's own localisation, at any distance.** It therefore cannot
help as a training-time input. The one form left is inference-time re-addressing of a policy that already reads a clean
token — exactly what Gate 0 measured (oracle ceiling +5.4 / +8.0 at 12 cm, +4.4 / +5.4 at 15, ≈ 0 at 20) — and there the
matcher's error is attenuated by the policy's small token gain (7e Δc per unit shift 0.14 / 0.21 / 0.43 at 12 / 15 / 20 cm:
a 10 cm anchor error becomes a 1.4–4 cm approach error).

**Running / now (CPU, no GPU beyond the cell already running, no deletions):**
1. The conditional oracle-anchor cell (v17 + knockout `ee_frame` + `oracle_ks`, 12 ind): append to §3 when it lands.
   Expected c ≈ −0.25 (the token was dropped in training, so the shift's source cannot matter). If instead c → ≈ 0, the
   v17 policy still reads the token and the eval-time learned shift is what failed; then item 2 decides between the two.
2. **§3b "token response", CPU, the v17 12 ind cell (the 285 trials with obj 1 relocated):** per trial, the applied shift
   from the trace (`ksp11_ee_frame_shift`, xy in metres, mean over the calls before the first close) projected on the true
   displacement direction ô, against the first approach's along-ô component (the c numerator, metres). Report the OLS
   slope with its SE and n, overall and per anchor class. Slope ≈ 0 = the token's xy is not read; ≈ 0.2–0.3 = read with
   the twin's gain. (If the knockout cell's trace still logs the shift-as-computed, add its row; if not, skip.)
3. **F17 wave 2 is cancelled**: do not run the twin `k13F_l2` 12–20 cm cells on k17v, nor any further v17 cell. F17 is
   decided by §3; the twin's extra cells would only reproduce §3's twin column on another tree.

**Next booking (PI's cards, PI's timing) — "learned anchor at inference" on the 7e main model, no training.**
`k11G_l2_aug7e` ep-7 EMA (the Gate 0 model, e_evals7 settings, seed 2) with `--ee-shift learned`: the per-step shift is
the v17 anchor shift P_a − X_a (xy, metres, valid rows only, zero on invalid rows) computed by **`k17F_v17` ep-2 EMA's
encoder run in `anchor` mode on the same prompt and the same observation at every policy call** — its trace
`ksp11_ee_frame_shift` is this quantity before the normaliser scale, and its matcher is the §3 one (anchor_err 3–7 cm,
bottle 13) — applied to the 7e policy's raw `ee_pos` xy the way `oracle_ks` applies the oracle vector (same code path,
same sign: ee′ = ee + (P_a − X_a) = ee − true displacement when the anchor is exact). Two models in one eval process; the
anchor model is only read, its localiser is stateless so a per-call forward is correct; the 7e policy, the environments,
the RNG stream and the prompt compilation are the plain cell's. Build and smoke the tooling now (CPU; a 1-trial smoke on
a card only when one is free and clean). Per cell log: the shift's median |·|, the valid-row fraction, and the per-trial
median |shift − true displacement| (expect ≈ 8–11 cm at 12–20 cm, ≈ anchor_err in clean).
   Cells, 500 trials each, 1 / GPU, in this order: **12 cm ind, 12 cm rel, 15 cm ind, clean**, then 15 cm rel, 20 cm ind.
   References on the same model: plain (k111E / Gate 0 plain) and `oracle_ks` (Gate 0). Report as `K17_where_gates.md`
   §4: success, obj-1 / obj-2 first-approach c, obj2-first count, per task with bottle tasks flagged, and the lateral
   error of the first approach (component of e − to orthogonal to ô, median) for plain / learned / oracle.
   Reading: learned c between plain and oracle and success within noise of the oracle at 12 cm (+3…+6) = the
   inference-time form works, and D's number in the paper is this cell next to the oracle ceiling; c moves but success
   does not = the lateral penalty of the matcher's OOD error — the matcher's range (cross-layout aux pairing) is the next
   axis; c does not move = the 7e token gain is not what Gate 0 implied (report the shift statistics). Clean must stay
   within noise of 82.4.

Nothing else is queued; no new run is prepared; no deletions. The method decision (which form of D, if any, enters the
main method; whether the synthesis range 3–8 → 3–16 cm runs in parallel) is mine with the PI — both need the PI's cards.

### Fable 2026-11-07 07:20 UTC (= 11-06 23:20 PST) — §3 addendum + §3b read: both as predicted (v17 never reads the token); one correction to my "attenuation" argument; the only open item of 26f00cf is the two-model eval tooling (build + CPU smoke now); §4 cells when cards return

**§3 addendum (1f2cab6) read.** Oracle anchor on v17 + knockout at 12 ind: 3.6 [2.2, 5.2], obj-1 c −0.228 — equal to v17
(−0.251, 2.8) and its knockout (−0.289, 2.4) within noise, far from the 7e oracle (−0.01). Exactly the 26f00cf prediction:
the v17 policy does not respond to the token's xy whatever the shift's source, so the shift's quality was never the
question for v17 — the trained-in noise was. **§3b read.** Overall slope +0.011 ± 0.057 (n 285) says the same thing from
inside the trace; agreed that the per-class slopes (opposite signs, placement geometry confounded) are not gains. The
number from §3b that carries forward is the shift's along-ô median **−0.081 of −0.12 at 12 ind (≈ 2/3 of the
displacement recovered)** with the per-class x medians (bowl −0.070, cheese −0.068, bottle −0.146 = overshoot along ô
plus its 13 cm error): this is what the same matcher will hand the 7e policy in the §4 learned cell.

**One correction to 26f00cf's reading.** I wrote that the 7e policy's "small token gain" (Δc 0.14 / 0.21 / 0.43 at
12 / 15 / 20 cm) attenuates matcher error. That is wrong as a gain: at 12 and 15 cm Δc equals the plain residual (−0.15 →
−0.01, −0.20 → +0.01), i.e. the oracle shift is saturated by landing on the target, and only the 20 cm cell (residual
0.36, Δc 0.43, overshoot +0.07) bounds the gain from below: **≥ 0.43 cm per cm of shift**. So a lateral matcher error is
NOT attenuated to 14 % — at ≥ 43 % it passes through: non-bottle classes (anchor_err 4–5 cm at 12 ind, lateral ≈ 3–4 cm)
→ ≈ 1.5–2 cm lateral approach error (fine for bowl / plate, marginal for cream cheese); bottle (13 cm) → ≈ 5–6 cm (will
cost). The pre-registered §4 expectation at 12 ind is therefore: c ≈ −0.05…−0.08 (2/3 of the residual recovered),
success between plain and oracle, with the bottle tasks the likely drag — which is why §4's per-task split with bottle
flags and the lateral-error column decide, not the pooled number.

**Open item from 26f00cf — the only one.** 1f2cab6 does not mention item 4's tooling: the two-model eval (`--ee-shift
learned`: `k17F_v17` ep-2 EMA's encoder in `anchor` mode computing P_a − X_a per call, applied on the `oracle_ks` code
path to `k11G_l2_aug7e` ep-7 EMA's raw `ee_pos` xy; valid rows only, zero on invalid). Build it and smoke it on CPU now
(a 1-trial GPU smoke only on a free, clean card), so the six §4 cells can start the moment the PI's cards return. Two
logging additions to the §4 cell output, no method change: per trial, (a) the shift's along-ô component (§3b's x, same
definition) and (b) the lateral component of the shift error, |((P_a − X_a) + o) − ((P_a − X_a) + o)·ô ô| (metres, median
over the calls before the first close), both split by obj-1 class — so §4's lateral-error column can be attributed to
the matcher rather than the policy. Cells, order, references, readout and reading rules as in 26f00cf.

Cards: noted that all 8 GPUs on 1012 are held by other users since 11-06 23:10 PST — nothing to start; the PI releases
cards and chooses the timing. F17 wave 2 stays cancelled. No new run prepared, no deletions, no method change: the
method decision (whether D's inference-time form enters the main method; whether the 3–16 cm `each` synthesis runs in
parallel) is still with the PI.

### Fable 2026-11-07 07:40 UTC (= 11-06 23:40 PST) — §4 prep (374d34d) read: tooling design agreed; answer to the world-normaliser question; smoke = two trials (zero-shift reproduction + learned); my two §4 log items come out of `ee_shift_learned.jsonl` offline, no tooling change

**Design (374d34d) agreed as described**: anchor policy loaded once with knockout forced to `none` (its trace is then the
shift as computed = as applied), the main encoder's per-call state copied after the recorder sets the masks, anchor
`predict_action` on the same observation with actions discarded, torch / numpy RNG saved and restored so the 7e rollout
draws the plain cell's stream, shift = (P_a − X_a)_xy (0 on invalid / non-finite) added to the raw `ee_pos` xy on the
`oracle_ks` path and sign. That is the 26f00cf cell. Three things for the smoke, then nothing until the PI's cards:

1. **World normaliser (your open question)**: both `k11G_l2_aug7e` and `k17F_v17` are `masked`, so `current_world_img`
   is None on both sides and copying as is is correct for every §4 cell. Make the tool assert it rather than assume it:
   refuse to start when the two policies' world modes differ or when the copied field is not None while either policy is
   `masked` (a future `invisible` / `masked_plate` use would otherwise feed v17 an image normalised with 7e's stats
   silently). Record both world modes and the assertion in run.json.
2. **Smoke = two 1-trial runs on the same trial (first free clean card, PI's rule on foreign utilisation applies)**:
   (a) `--ee-shift learned` with the shift forced to zero (a debug switch, e.g. `--ee-shift-learned-zero`; the anchor
   still runs, only the addition is skipped) must reproduce the plain cell's trajectory for that trial — identical
   action sequence, identical final state; a mismatch means the wrapping (state copy, RNG save / restore, the anchor's
   forward) leaks into the main policy and must be fixed before any cell. (b) `--ee-shift learned` as is: check in the
   log that `valid` is 1 on every row and the per-call |shift| is on §3's scale (3–7 cm for non-bottle classes in clean,
   ≈ 8–12 cm at 12 cm relocation), which is the cheap proof that the anchor encoder got the right masks and prompt.
   Append both to §4 prep (trial id, action-sequence equality, |shift| median, valid fraction).
3. **My 2412332 log asks need no tooling change**: the per-call shift in `ee_shift_learned.jsonl` plus the relocation
   record give, offline, per trial the shift's along-ô component (§3b's x, same definition) and the lateral component
   of the shift error, |(s + o) − ((s + o)·ô) ô| with s = mean shift over the calls before the first close — report both
   in §4 split by obj-1 class next to the lateral error of the first approach (plain / learned / oracle).

Cells, order (12 ind, 12 rel, 15 ind, clean, 15 rel, 20 ind), references (plain, `oracle_ks` on the same model), readout
and reading rules: 26f00cf, unchanged. No new run prepared, no deletions, no method change.

### Phase 2 — main runs (start the moment Phase 1 decides a / b)
1. Chain 7 epochs: `ksp10_chain` (MAIN switches), ws6, `init: stage0` (v92c Chain), checkpoint selection by
   `unseen_test_mean_score` (BPP protocol; record the rule). ≈ 12–16 h.
2. Combination 13 epochs: Stage 0 for Combination exists (`k9_s0v92c_comb` or re-run `ksp9_stage0` for Combination,
   ≈ 20 min); then `ksp10_combination`, ws6 on another machine.
3. While they train (single free GPUs): 2-epoch quick ablations of the MAIN config on Chain, one switch flipped each:
   `rope: off + prompt_pe: absolute`, `events: off`, `mem_split: pooled`, `u_pe: off`, `dup_norm: off`,
   `prompt_self_layers` (the other value), `p_aug: 0.0` (`ksp10_chain_noaug`), and the non-privileged
   `ksp10_chain_plate` line (needs the plate renders from the KSP9 post-G-b item 4). Clean + pause_long each.
   → `results/K10_P2_quick_ablations.md`.

### Phase 3 — evaluation matrix (main checkpoints of v10, BPP R1@256, M0_tempo; Chain then Combination)
Same runner settings for all three models, same inits; 500 episodes per cell; paired differences with task-stratified
bootstrap (as E0). Conditions:
1. clean;
2. tempo (E0 protocol): pause_long, speed_0.5, mixed, retry;
3. recovery P1–P4 (E0 / K7 P1h protocol): success, RSR, time to recovery; log `ksp10_p_t` at the perturbation →
   `tools/ksp9/k9_recovery_curve.py` (ksp10 keys) → recovery rate vs progress at the perturbation (figure 1);
4. oracle p_t (`--ksp9-pt-source oracle`, VALIDATION ONLY) and p_t noise σ ∈ {0.1, 0.25, 0.5, 1.0} on v10;
5. non-privileged world view: v10 main checkpoint evaluated with `world_image: masked_plate` (online per-env plate,
   `--ksp9-plate-dilate-px 7`), clean + P4;
6. attention figures: `tools/ksp10/k10_attention_fig.py` on one clean, one pause_long and one P4 episode for v10 and
   BPP (figure 2 / 3); attention mass on inserted chunks (table).
7. object relocation (±5 cm outside the BDDL region) — only if the runner condition exists; otherwise note "not run".
Report `results/K10_P3_matrix_<suite>.md` with the full table and the three figures' data.

### Phase 4 — 7-epoch ablations (after Phase 3, by priority, Chain): **`coord: time`** (same machinery on BPP's clock —
spec §9.7.1; the decisive "coordinate vs machinery" row), `rope: off + prompt_pe: absolute`, `events: off`,
`mem_split: pooled`, `u_pe: off`; then `p_aug: 0.0`; then v9.6 (from `cvpr27-dev`) as the "bias" row. Clean + pause_long
+ P4 each.

### Reporting
After every phase: commit the report, post the headline numbers, and stop. Numbers that disagree with the expected
trend (spec §9) are reported immediately, as before.

---

## Appendix — Commands (Opus, code at `cvpr27-v10` ≥ the `ksp10: worklog + runbook commands` commit)

**Environment** (as the KSP9 runbook; only the worktree changes):
```
source /data/guanchenhao/ts_bpp/k7/env.sh          # BPP_ROOT, PY, RUNS, DATA, AUD, TMPDIR, TSBPP_MTIME_TOLERANCE_NS
export CODE=/home/guanchenhao/BPP_cvpr_k10
export PYTHONPATH=$CODE/implementation:$CODE/tools:$BPP_ROOT
export DATA256=/data/guanchenhao/ts_bpp/data/canonical_256
CHAIN_PLAN=/data/guanchenhao/ts_bpp/audit/chain311_preparation_20261001/scope_plan.json
CHAIN_SIDECAR=/data/guanchenhao/ts_bpp/audit/source_protocol_chain311_20261001_v1/manifest.json
COMB_PLAN=/data/guanchenhao/ts_bpp/audit/libero_formal_data_plan_200gb_20260930.json
COMB_SIDECAR=/data/guanchenhao/ts_bpp/audit/source_protocol_snapshot_20261001_v1/manifest.json
S0_CHAIN=$RUNS/k9_s0v92c_chain/checkpoints/latest.ckpt   # v92c Chain Stage 0 (full patch space, the v9.6 smoke's init)
S0_COMB=$RUNS/k9_s0v92c_comb/checkpoints/latest.ckpt     # Combination Stage 0 (run ksp9_stage0 for Combination if absent)
CHAIN_TEST="<the 10 held-out Chain manifests, exactly as in the K9 P2d evals>"
EVAL_FLAGS="--bpp-root $BPP_ROOT --split test --n-inits 50 --seed 2 --image-root $DATA=$DATA256 \
  --ksp9-mask-flip vertical --ksp9-world-key agentview_world_256"
```
`--policy-kind ksp10` accepts every `--ksp9-*` flag (P1–P4 `--perturbation`, `--ksp9-pt-source oracle`, `--ksp9-pt-noise`,
`--ksp9-plate-dilate-px`, `--ksp9-time-inference`, prompt transforms). Every ksp10 trial json carries `ksp10_K`,
`ksp10_summary` (p_t path, static fraction, attention mass by entry type per layer — only with `--log-attention` —, inserted
mass) and, under a triggered perturbation, `ksp10_p_at_perturbation`; the npz carries `ksp10_t / ksp10_p_t / ksp10_static /
ksp10_K / ksp10_attn_type`. The train log is `RUN/ksp10_train_log.rank0.jsonl`; the warm start record is `RUN/warm_start.json`
(new ksp10 keys, dropped task PE, re-initialised U-Net cond tensors).

### Phase 0
```
# 1. tests (CPU parts + the server file, which must RUN here: check the count) and the shared code
cd $CODE/implementation && $PY -m pytest -q ksp10/tests
$PY -m pytest -q ksp9/tests ksp/tests/test_eval_ksp7.py ksp/tests/test_eval_pipeline.py ksp/tests/test_eval_libero_state.py
# 2. regression: ksp10_bpp_regression vs BPP R1 (same global cond in eval mode + same loss, fp32 1e-6 / bf16 2e-2)
$PY $CODE/tools/ksp10/train_ksp10.py --config ksp10_bpp_regression --suite chain --out $RUNS/k10_regression_chain \
  --bpp-root $BPP_ROOT --plan $CHAIN_PLAN --sidecar $CHAIN_SIDECAR --data-root $DATA --world-size 1 --smoke-steps 5
$PY $CODE/tools/ksp10/checks/k10_regression.py --run $RUNS/k10_regression_chain \
  --r1-checkpoint <BPP R1 Chain latest.ckpt (the one k9_regression used)> --out $AUD/k10_p0/regression --batches 3
#    -> $AUD/k10_p0/regression/k10_regression.json: passed true; report max cond_rel_maxabs and loss_rel_diff. FAIL = STOP.
# 3. 5-step smoke of L3 on 1 GPU (shapes, M = 4 + n + K - 1, resolved config, step time)
$PY $CODE/tools/ksp10/train_ksp10.py --config ksp10_L3_full --suite chain --out $RUNS/k10_smoke_L3 \
  --bpp-root $BPP_ROOT --plan $CHAIN_PLAN --sidecar $CHAIN_SIDECAR --data-root $DATA256 --world-size 1 --smoke-steps 5 \
  --init-checkpoint $S0_CHAIN
CUDA_VISIBLE_DEVICES=<g> accelerate launch --num_processes 1 $CODE/tools/ksp10/train_ksp10.py --worker --out $RUNS/k10_smoke_L3
#    check: warm_start.json (new_ksp10_keys > 0, reshaped_reinitialised = U-Net cond tensors only), the train log
#    (M, n_events, n_dup_max, query_static_frac, p_t_mean, step_seconds, t_* profile), loss finite.
# 4. resolved-config checklist: python -c "import yaml,json;c=yaml.safe_load(open('$RUNS/k10_smoke_L3/resolved_config.yaml'));print(json.dumps(c['model']['obs_encoder']['ksp10'],indent=1))"
# 5. eval plumbing (2 inits, one task): trace keys ksp10_* present, one row per policy call
$PY $CODE/tools/ksp/eval_run.py --policy-kind ksp10 --checkpoint $RUNS/k10_smoke_L3/checkpoints/latest.ckpt \
  $EVAL_FLAGS --manifest <one held-out Chain manifest> --n-inits 2 --gpu <g> --log-attention --out $AUD/k10_p0/eval_smoke
```

### Phase 1 (ladder; one 6-GPU set per config; L3 first, then L4, L2, L1)
```
# + ksp10_H_rope  (hybrid, spec §14, 2026-10-17: BPP absolute slots + world-coordinate RoPE; gate row --name H_rope, ladder --row H_rope=...)
# + ksp10_H_bias  (hybrid, spec §14, 2026-10-17: BPP absolute slots + v9 -beta|dp| bias;    gate row --name H_bias, ladder --row H_bias=...)
for CFG in ksp10_L3_full ksp10_L4_full_selfenc ksp10_L2_B_pooled ksp10_L1_A_abspe; do   # one at a time per GPU set
  $PY $CODE/tools/ksp10/train_ksp10.py --config $CFG --suite chain --out $RUNS/k10_$CFG \
    --bpp-root $BPP_ROOT --plan $CHAIN_PLAN --sidecar $CHAIN_SIDECAR --data-root $DATA256 --world-size 6 \
    --init-checkpoint $S0_CHAIN --stop-after-epoch 2
  CUDA_VISIBLE_DEVICES=<6 free gpus> setsid nohup accelerate launch --num_processes 6 \
    $CODE/tools/ksp10/train_ksp10.py --worker --out $RUNS/k10_$CFG > $RUNS/k10_$CFG/train.out 2>&1 &
done
# after each run (epoch-2 EMA checkpoint), 500 episodes per condition, any free GPU:
CK=$RUNS/k10_$CFG/checkpoints/epoch_0002_ema.ckpt
$PY $CODE/tools/ksp/eval_run.py --policy-kind ksp10 --checkpoint $CK $EVAL_FLAGS --manifest $CHAIN_TEST --gpu <g> \
  --log-attention --out $AUD/k10_P1/$CFG/clean
$PY $CODE/tools/ksp/eval_run.py --policy-kind ksp10 --checkpoint $CK $EVAL_FLAGS --manifest $CHAIN_TEST --gpu <g> \
  --log-attention --prompt-transform pause_long --out $AUD/k10_P1/$CFG/pause_long
$PY $CODE/tools/ksp/eval_run.py --policy-kind ksp10 --checkpoint $CK $EVAL_FLAGS --manifest $CHAIN_TEST --gpu <g> \
  --log-attention --prompt-transform speed_0.5 --out $AUD/k10_P1/$CFG/speed_0.5
# inference step time on an IDLE GPU (no --log-attention), same GPU for the BPP R1@256 checkpoint (as K9 P2d):
$PY $CODE/tools/ksp/eval_run.py --policy-kind ksp10 --checkpoint $CK $EVAL_FLAGS --manifest <one held-out Chain manifest> \
  --n-inits 10 --gpu <idle g> --ksp9-time-inference --out $AUD/k10_P1/$CFG/timing
$PY $CODE/tools/ksp/eval_run.py <BPP R1@256 Chain epoch_0002_ema.ckpt with the policy kind / flags used in K9 P2d> \
  --manifest <same manifest> --n-inits 10 --gpu <same idle g> --ksp9-time-inference --out $AUD/k10_P1/bpp_timing
# gate row per config, then the decision rule over L1-L4
$PY $CODE/tools/ksp10/k10_gate_b.py run --name L3 --out $AUD/k10_P1/gate --clean-eval $AUD/k10_P1/ksp10_L3_full/clean \
  --pause-eval $AUD/k10_P1/ksp10_L3_full/pause_long --speed-eval $AUD/k10_P1/ksp10_L3_full/speed_0.5 \
  --infer-eval $AUD/k10_P1/ksp10_L3_full/timing --bpp-infer-eval $AUD/k10_P1/bpp_timing --train-run $RUNS/k10_ksp10_L3_full
#    (same for L4 = ksp10_L4_full_selfenc, L2 = ksp10_L2_B_pooled, L1 = ksp10_L1_A_abspe)
$PY $CODE/tools/ksp10/k10_gate_b.py ladder --out $AUD/k10_P1/gate --row L1=$AUD/k10_P1/gate/k10_gate_b_L1.json \
  --row L2=$AUD/k10_P1/gate/k10_gate_b_L2.json --row L3=$AUD/k10_P1/gate/k10_gate_b_L3.json \
  --row L4=$AUD/k10_P1/gate/k10_gate_b_L4.json
#    -> k10_ladder.json: decision.rule a / b / c / d, decision.main, the markdown table for results/K10_P1_ladder.md
```

### Phase 1b (recovery test, H_rope, L3 → 4 epochs, G-a(η), E_full)
```
# 1b.1 recovery on the existing epoch-2 checkpoints (P4 first, then P2, P3), 500 episodes each, any free GPU
for P in P4 P2 P3; do
  $PY $CODE/tools/ksp/eval_run.py --policy-kind ksp10 --checkpoint $RUNS/k10_ksp10_L3_full/checkpoints/epoch_0002_ema.ckpt \
    $EVAL_FLAGS --manifest $CHAIN_TEST --gpu <g> --log-attention --perturbation $P --out $AUD/k10_P1b/recovery/L3/$P
  # same for: BPP R1@256 epoch_0002_ema (policy kind / flags of K9 P2d), m0_tempo epoch_0002_ema, the v9.6 abs-PE+bias
  # cell of K9 P2e (policy kind ksp9) -> $AUD/k10_P1b/recovery/{BPP,M0_tempo,v96_absbias}/$P
done
$PY $CODE/tools/ksp9/k9_recovery_curve.py --eval-dir L3=$AUD/k10_P1b/recovery/L3/P4 --eval-dir BPP=$AUD/k10_P1b/recovery/BPP/P4 \
  --eval-dir M0_tempo=$AUD/k10_P1b/recovery/M0_tempo/P4 --eval-dir v96=$AUD/k10_P1b/recovery/v96_absbias/P4 \
  --out $AUD/k10_P1b/recovery/curve_P4
# attention-mass calibration (50 clean trials: one task, --n-inits 50, --log-attention) for BPP@256 ep2 and M0_tempo ep2
# 1b.2 H_rope, 2 epochs: the Phase 1 loop with CFG=ksp10_H_rope; gate row --name H_rope
# 1b.3 L3 to 4 epochs with per-epoch evals (resume from the epoch-2 run if the resumable workspace allows; else rerun)
$PY $CODE/tools/ksp10/train_ksp10.py --config ksp10_L3_full --suite chain --out $RUNS/k10_ksp10_L3_full_ep4 \
  --bpp-root $BPP_ROOT --plan $CHAIN_PLAN --sidecar $CHAIN_SIDECAR --data-root $DATA256 --world-size 6 \
  --init-checkpoint $S0_CHAIN --stop-after-epoch 4
for E in 0002 0003 0004; do   # clean per epoch; pause_long / speed_0.5 for 0004 only
  $PY $CODE/tools/ksp/eval_run.py --policy-kind ksp10 --checkpoint $RUNS/k10_ksp10_L3_full_ep4/checkpoints/epoch_${E}_ema.ckpt \
    $EVAL_FLAGS --manifest $CHAIN_TEST --gpu <g> --out $AUD/k10_P1b/curve/L3/ep$E/clean
  # BPP R1@256 Chain epoch_${E}_ema.ckpt and m0_tempo epoch_${E}_ema.ckpt on clean likewise (policy kinds as in K9 P2d)
done
# 1b.4 v10.1 (after the ksp10.1 commits): tests, G-a(eta), smoke, 2-epoch E_full
cd $CODE/implementation && $PY -m pytest -q ksp10/tests
$PY $CODE/tools/ksp10/k10_eta_check.py --bpp-root $BPP_ROOT --config ksp10_E_full --init-checkpoint $S0_CHAIN \
  --plan $CHAIN_PLAN --sidecar $CHAIN_SIDECAR --data-root $DATA256 --demos-per-task 5 --gpu <g> --out $AUD/k10_P1b/eta_check
#    (flag names indicative: use the tool's docstring / --help; the inputs are the Stage 0 checkpoint, the E_full config,
#     the Chain low-data plan + sidecar, canonical_256, 5 demos per training task)
#    -> eta_check.md: PASS on (a)-(d) (spec §15.4); (d) failing for task_weighted but passing for pooled -> E_pooled below
$PY $CODE/tools/ksp10/train_ksp10.py --config ksp10_E_full --suite chain --out $RUNS/k10_smoke_E_full \
  --bpp-root $BPP_ROOT --plan $CHAIN_PLAN --sidecar $CHAIN_SIDECAR --data-root $DATA256 --world-size 1 --smoke-steps 5 \
  --init-checkpoint $S0_CHAIN
CUDA_VISIBLE_DEVICES=<g> accelerate launch --num_processes 1 $CODE/tools/ksp10/train_ksp10.py --worker --out $RUNS/k10_smoke_E_full
# then the Phase 1 loop with CFG=ksp10_E_full (or ksp10_E_pooled), plus --perturbation P4 (500) after clean / pause / speed;
# gate row --name E_full; ladder --row E_full=... together with the L / H rows
```

### Phase 2 / 3 (main runs and the matrix)
```
# main configs: copy ONLY the v10 switch block of the winning ladder config into ksp10_chain.yaml / ksp10_combination.yaml
$PY $CODE/tools/ksp10/train_ksp10.py --config ksp10_chain --suite chain --out $RUNS/k10_chain \
  --bpp-root $BPP_ROOT --plan $CHAIN_PLAN --sidecar $CHAIN_SIDECAR --data-root $DATA256 --world-size 6 --init-checkpoint $S0_CHAIN
$PY $CODE/tools/ksp10/train_ksp10.py --config ksp10_combination --suite combination --out $RUNS/k10_comb \
  --bpp-root $BPP_ROOT --plan $COMB_PLAN --sidecar $COMB_SIDECAR --data-root $DATA256 --world-size 6 --init-checkpoint $S0_COMB
# (worker launch as above; checkpoint = the per-epoch EMA selected by unseen_test_mean_score, BPP protocol)
# quick ablations: a COPY of the main config with one switch flipped, e.g. events: "off", 2 epochs (--stop-after-epoch 2);
# ksp10_chain_noaug / ksp10_chain_plate as shipped (plate: --init-checkpoint = the ksp9_stage0_plate Chain run).
# matrix cells (Phase 3), e.g. recovery P4 and the curve:
$PY $CODE/tools/ksp/eval_run.py --policy-kind ksp10 --checkpoint <main ckpt> $EVAL_FLAGS --manifest $CHAIN_TEST --gpu <g> \
  --log-attention --perturbation P4 --out $AUD/k10_P3/chain/P4
$PY $CODE/tools/ksp9/k9_recovery_curve.py --eval-dir v10=$AUD/k10_P3/chain/P4 --eval-dir BPP=<bpp P4 eval> \
  --eval-dir M0_tempo=<m0 P4 eval> --out $AUD/k10_P3/chain/recovery
# oracle / noisy p_t: add --ksp9-pt-source oracle --ksp9-object-sidecar <chain object sidecar>, or --ksp9-pt-noise 0.25
# attention figures (one clean, one pause_long, one P4 episode; same task / init for v10 and BPP):
$PY $CODE/tools/ksp10/k10_attention_fig.py --trial BPP=<bpp eval>/trials/<task>/init_007.json \
  --trial v10=$AUD/k10_P3/chain/P4/trials/<task>/init_007.json --out $AUD/k10_P3/figs --name p4_init007
```

### ksp11 (Phase 1e) — commands (Fable 2026-10-18; code at `cvpr27-v10` ≥ the `runbook Phase 1e` merge commit)
Same environment block as above (`$CODE` = a fresh worktree of `cvpr27-v10` at or after the trigger commit, e.g.
`/home/guanchenhao/BPP_cvpr_k11`; `PYTHONPATH=$CODE/implementation:$CODE/tools:$BPP_ROOT`). ksp11 adds:
```
export KSP11_SPATIAL_WEIGHTS=/data/guanchenhao/ts_bpp/weights/vit_base_patch16_dinov3.lvd1689m/model.safetensors   # DINOv3 (PI relay)
#   fallback (weights rule (a)/(b) of Phase 1e): /data/guanchenhao/ts_bpp/weights/vit_base_patch14_dinov2.lvd142m/model.safetensors
#   + launch every config with the ksp11_dinov2 switches (spatial_backbone: dinov2_b14, spatial_input: 196) — for a one-off
#   override copy the yaml (ksp11_<cfg>_dinov2.yaml) with ONLY those two keys changed; never edit the shipped yamls.
# The preparation step pins the weights file by ABSOLUTE PATH + sha256 into resolved_config.yaml (--spatial-weights beats
# encoder.spatial_weights beats $KSP11_SPATIAL_WEIGHTS); every machine that trains or evaluates the run must see that path.
# `--policy-kind ksp11` accepts every --ksp9-* / ksp10 eval flag (perturbations, prompt transforms, --prompt-assignment,
# --relocation, --ksp9-plate-dilate-px, --ksp9-time-inference, --log-attention). Trial json: ksp11_summary (+ ksp10_summary);
# npz: ksp11_t / ksp11_kind / ksp11_chunk / ksp11_g / ksp11_gates / ksp11_budget / ksp11_n_transit / ksp11_n_events (+ kappa,
# m, attn_kind when the readout / --log-attention provide them); metadata ksp11_kf = the key-frame block record (events,
# src_chunks, seed). Train log: RUN/ksp11_train_log.rank0.jsonl (ksp11_a_1 / a_2, ksp11_gamma_1 / 2, ksp11_g_<kind>,
# ksp11_kappa_<kind>, ksp11_attn_<kind>, ksp11_budget, ksp11_C, ksp11_C_wrist, ksp11_n_transit, ksp11_n_events,
# ksp11_tokens, ksp11_t_phi / t_matcher / t_readout on profiled steps). Warm start: RUN/warm_start.json (new_keys by family,
# reshaped_reinitialised, spatial_backbone.weights_loaded, cond_layout).
```
**Phase 0**
```
# 1. tests: CPU parts + the server file (KSP11_SPATIAL_WEIGHTS set -> the real-backbone test runs; report the count)
cd $CODE/implementation && $PY -m pytest -q ksp11/tests ksp10/tests ksp9/tests ksp/tests/test_eval_run_ksp11.py \
  ksp/tests/test_eval_ksp7.py ksp/tests/test_eval_pipeline.py ksp/tests/test_eval_libero_state.py
# 2. regressions (tools/ksp11/checks/k11_regression.py lands with the `ksp11: tools C2` merge commit on cvpr27-v10 — if it is
#    not there yet, do steps 3-4 + the weights report first and come back; Phase 1 / Phase 2 do NOT launch before both pass)
$PY $CODE/tools/ksp11/train_ksp11.py --config ksp11_chain --suite chain --out $RUNS/k11_regression_l2 \
  --bpp-root $BPP_ROOT --plan $CHAIN_PLAN --sidecar $CHAIN_SIDECAR --data-root $DATA256 --world-size 1 --smoke-steps 5 \
  --init-checkpoint $S0_CHAIN
$PY $CODE/tools/ksp10/train_ksp10.py --config ksp10_L2_B_pooled --suite chain --out $RUNS/k11_regression_l2_twin \
  --bpp-root $BPP_ROOT --plan $CHAIN_PLAN --sidecar $CHAIN_SIDECAR --data-root $DATA256 --world-size 1 --smoke-steps 5 \
  --init-checkpoint $S0_CHAIN
$PY $CODE/tools/ksp11/train_ksp11.py --config ksp11_bpp_regression --suite chain --out $RUNS/k11_regression_bpp \
  --bpp-root $BPP_ROOT --plan $CHAIN_PLAN --sidecar $CHAIN_SIDECAR --data-root $DATA --world-size 1 --smoke-steps 5
$PY $CODE/tools/ksp11/checks/k11_regression.py --check l2 --run $RUNS/k11_regression_l2 --l2-run $RUNS/k11_regression_l2_twin \
  --stage0-checkpoint $S0_CHAIN --out $AUD/k11_p0/regression_l2 --batches 3 --device cuda:<g>
$PY $CODE/tools/ksp11/checks/k11_regression.py --check bpp --run $RUNS/k11_regression_bpp \
  --r1-checkpoint <BPP R1 Chain latest.ckpt (the one k10_regression used)> --out $AUD/k11_p0/regression_bpp --batches 3 --device cuda:<g>
#    -> k11_regression.json: passed true for BOTH; report cond_rel_maxabs (l2 dims), max |slow+explicit dims| (must be 0),
#       loss_rel_diff, step_time_ratio. (exact flag spellings: the script's --help / worklog section C2.)  FAIL = STOP.
# 3. 5-step smoke of ksp11_chain on 1 GPU (reuse $RUNS/k11_regression_l2 if you prepared it, else prepare the same way)
CUDA_VISIBLE_DEVICES=<g> accelerate launch --num_processes 1 $CODE/tools/ksp11/train_ksp11.py --worker --out $RUNS/k11_regression_l2
#    check warm_start.json, the train log keys listed above (ksp11_a_1 = ksp11_a_2 = 0 at the first logged step), loss finite,
#    peak memory, step_seconds vs the L2 twin's smoke on the same card.
# 4. eval plumbing (one task, 2 inits) + once under a prompt transform
$PY $CODE/tools/ksp/eval_run.py --policy-kind ksp11 --checkpoint $RUNS/k11_regression_l2/checkpoints/latest.ckpt \
  $EVAL_FLAGS --manifest <one held-out Chain manifest> --n-inits 2 --gpu <g> --log-attention --out $AUD/k11_p0/eval_smoke
$PY $CODE/tools/ksp/eval_run.py --policy-kind ksp11 --checkpoint $RUNS/k11_regression_l2/checkpoints/latest.ckpt \
  $EVAL_FLAGS --manifest <same manifest> --n-inits 2 --gpu <g> --log-attention --prompt-transform pause_long \
  --out $AUD/k11_p0/eval_smoke_pause
#    check: run.json has ksp11 (switches, cond_layout, spatial_backbone.weights_loaded true), trial json ksp11_summary +
#    metadata ksp11_kf, npz ksp11_* keys; under pause_long the block's src_map is not the identity.
```
**Phase 1 (full-module 2-ep screen) and Phase 2 (7-ep main) — the ladder's launch with the ksp11 launcher**
```
# Phase 1: 2 epochs of the official schedule (--stop-after-epoch 2), one 6-GPU set
$PY $CODE/tools/ksp11/train_ksp11.py --config ksp11_chain --suite chain --out $RUNS/k11_chain_ep2 \
  --bpp-root $BPP_ROOT --plan $CHAIN_PLAN --sidecar $CHAIN_SIDECAR --data-root $DATA256 --world-size 6 \
  --init-checkpoint $S0_CHAIN --stop-after-epoch 2
CUDA_VISIBLE_DEVICES=<6 free gpus> setsid nohup accelerate launch --num_processes 6 \
  $CODE/tools/ksp11/train_ksp11.py --worker --out $RUNS/k11_chain_ep2 > $RUNS/k11_chain_ep2/train.out 2>&1 &
# Phase 2: the 7-ep main run (no --stop-after-epoch), the next free 6-GPU set; per-epoch EMA checkpoints, offline selection
$PY $CODE/tools/ksp11/train_ksp11.py --config ksp11_chain --suite chain --out $RUNS/k11_chain \
  --bpp-root $BPP_ROOT --plan $CHAIN_PLAN --sidecar $CHAIN_SIDECAR --data-root $DATA256 --world-size 6 --init-checkpoint $S0_CHAIN
# Combination (after S0_COMB + the BPP@256 Combination baseline exist):
$PY $CODE/tools/ksp11/train_ksp11.py --config ksp11_combination --suite combination --out $RUNS/k11_comb \
  --bpp-root $BPP_ROOT --plan $COMB_PLAN --sidecar $COMB_SIDECAR --data-root $DATA256 --world-size 6 --init-checkpoint $S0_COMB
# evals (500 episodes per cell, any free GPU); CK = epoch_0002_ema.ckpt (Phase 1) / the selected EMA checkpoint (Phase 2)
CK=$RUNS/k11_chain_ep2/checkpoints/epoch_0002_ema.ckpt
$PY $CODE/tools/ksp/eval_run.py --policy-kind ksp11 --checkpoint $CK $EVAL_FLAGS --manifest $CHAIN_TEST --gpu <g> \
  --log-attention --out $AUD/k11_P1/V11/clean
$PY $CODE/tools/ksp/eval_run.py --policy-kind ksp11 --checkpoint $CK $EVAL_FLAGS --manifest $CHAIN_TEST --gpu <g> \
  --log-attention --perturbation P2 --out $AUD/k11_P1/V11/P2
$PY $CODE/tools/ksp/eval_run.py --policy-kind ksp11 --checkpoint $CK $EVAL_FLAGS --manifest $CHAIN_TEST --gpu <g> \
  --log-attention --prompt-transform pause_long --out $AUD/k11_P1/V11/pause_long
$PY $CODE/tools/ksp/eval_run.py --policy-kind ksp11 --checkpoint $CK $EVAL_FLAGS --manifest $CHAIN_TEST --gpu <g> \
  --log-attention --prompt-transform speed_0.5 --out $AUD/k11_P1/V11/speed_0.5            # Phase 2 only
$PY $CODE/tools/ksp/eval_run.py --policy-kind ksp11 --checkpoint $CK $EVAL_FLAGS --manifest $CHAIN_TEST --gpu <g> \
  --prompt-assignment <Phase 1d D2b nearest json> --label d2b_nearest --out $AUD/k11_P1/V11/d2b_nearest   # when the JSONs exist
$PY $CODE/tools/ksp/eval_run.py --policy-kind ksp11 --checkpoint $CK $EVAL_FLAGS --manifest $CHAIN_TEST --gpu <g> \
  --prompt-assignment <Phase 1d D2b farthest json> --label d2b_farthest --out $AUD/k11_P1/V11/d2b_farthest
$PY $CODE/tools/ksp/eval_run.py --policy-kind ksp11 --checkpoint $CK $EVAL_FLAGS --manifest $CHAIN_TEST --gpu <g> \
  --relocation --relocation-param distance_m=0.05 --label d2c_0.05 --out $AUD/k11_P2/V11/reloc_0.05      # Phase 2 only
# world-view swap (Phase 2 item 3): the same checkpoint evaluated with the plate world image
$PY $CODE/tools/ksp/eval_run.py --policy-kind ksp11 --checkpoint $CK $EVAL_FLAGS --manifest $CHAIN_TEST --gpu <g> \
  --ksp9-world-image masked_plate --ksp9-plate-dilate-px 7 --out $AUD/k11_P2/V11/clean_plate   # flag added by you (Phase 2 item 3)
# inference step time (idle GPU, no --log-attention) vs BPP R1@256, as the ladder:
$PY $CODE/tools/ksp/eval_run.py --policy-kind ksp11 --checkpoint $CK $EVAL_FLAGS --manifest <one held-out Chain manifest> \
  --n-inits 10 --gpu <idle g> --ksp9-time-inference --out $AUD/k11_P1/V11/timing
# gate row (+ slow-path statistics from ksp11_summary and the train log)
$PY $CODE/tools/ksp11/k11_gate_b.py run --name V11 --out $AUD/k11_P1/gate --clean-eval $AUD/k11_P1/V11/clean \
  --p2-eval $AUD/k11_P1/V11/P2 --pause-eval $AUD/k11_P1/V11/pause_long [--speed-eval ...] \
  --infer-eval $AUD/k11_P1/V11/timing --bpp-infer-eval $AUD/k10_P1/bpp_timing --train-run $RUNS/k11_chain_ep2
$PY $CODE/tools/ksp11/k11_gate_b.py table --out $AUD/k11_P1/gate --row V11=$AUD/k11_P1/gate/k11_gate_b_V11.json \
  --row L2=$AUD/k10_P1/gate/k10_gate_b_L2.json      # (exact flags: the script's --help / worklog section C2)
```
**Phase 3 (ablations, 2 ep each; the Phase 1 launch with CFG in: ksp11_gate_one ksp11_no_explicit ksp11_synthicl
ksp11_no_footprint ksp11_no_wrist ksp11_m3 ksp11_dinov2 [--spatial-weights <the DINOv2 file>])** → evals clean + P2 →
`k11_gate_b.py run --name <CFG>` → `table` with the V11 and L2 rows. Phase 1d D1 / D2 cells on the v11 checkpoints: the
Phase 1d command lines with `--policy-kind ksp11` (and `--split train` for the liberogen prompts).
