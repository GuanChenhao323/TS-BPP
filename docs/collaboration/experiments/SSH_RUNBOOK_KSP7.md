# SSH 实验执行手册：KSP v7.2（Latent Key Programs + Relational Gap Reader，从头训练）

> **状态 2026-10-12：P1 冒烟出现隐变量坍缩 → 方法升级为 v7.3（`design/v7_3_spec.md`，代码 @ 7728437，Fable 审查无阻塞）。
> 顺序：Phase 1b 探针（v7.2 冒烟模型，可与下面并行）→ Phase 1c（v7.3 真实日程冒烟）→ 汇报 → 用户决定后 Phase 2。
> 2026-10-13：Phase 1c 未通过（不读目标）→ v7.4（本体感受 gap + 新鲜负样本）→ Phase 1d（主判据过，但读取在 scaffold 里、几何坏）
> → v7.5 → **Phase 1e（9 冒烟 + C0-full 同时跑）** → Phase 2。**
> 给用户：把本文件**整份**交给能连 GPU 服务器的 SSH 代理。它取代 v4/v5 手册。每个阶段结束都提交结果并停下汇报；不允许自行修改方法。
> 方法规格：`docs/collaboration/design/v7_2_FINAL_spec.md`；代码审查与修复：`design/review_v7_code_fable.md`；汇总：`docs/collaboration/CORE.md`。
> 用户决定：**单 seed（seed 0，BPP 官方训练 seed，与 R1 一致）**；低数据协议（每任务 20+5 条），BPP 与本方法都从头训练。

---

## PROMPT FOR THE SSH EXECUTOR (English, verbatim)

You are the experiment executor for KSP v7.2 (from-scratch latent key programs with a Relational Gap Reader).

**Repository**: https://github.com/chengu-123/TS-BPP.git (the repo moved; use this URL), branch `cvpr27-dev` (never `main`). Commit results with clear
messages; large artifacts stay on the server (record path + SHA256).

**Read first**: `docs/collaboration/ROLES.md`; `docs/collaboration/CORE.md`; `docs/collaboration/design/v7_2_FINAL_spec.md`;
`docs/collaboration/design/review_v7_code_fable.md`; this runbook; `implementation/ksp/eval/README.md` (section "KSP v7.2").

**Rules**
- You run experiments and fix ENGINEERING bugs (crashes, shapes, dtypes, OOM, paths). You must NOT change the method
  (losses, schedules, architecture, data protocol, variants, hyper-parameters). If a fix would touch the method, stop and
  report. Each engineering fix = its own commit with the symptom and a test.
- Never tune on held-out test results. Report negative results exactly; only native simulator success counts.
- Single seed: training seed 0 (BPP's official seed, as R1). Do not add seeds unless the user asks.
- Never kill other users' processes; GPUs 0–5 only, check `nvidia-smi`; credentials never in repo/logs/commits.

**Environment (verify every path)**
- `BPP_ROOT=/home/guanchenhao/BPP` (upstream ec29e62 + lifecycle hooks; keep them). Fresh clone of `cvpr27-dev` as `$CODE`.
- Canonical data `/data/guanchenhao/ts_bpp/data/canonical`. R1 selection inputs (`--plan`, `--sidecar`):
  `audit/bpp_r1_*_seed0_20261001/preparation.json`, `audit/chain311_preparation_20261001_metadata/prepared_run/preparation.json`.
- Baseline: BPP R1 (from scratch, same low-data protocol, seed 0): Chain 380/500 = 76.0%, Combination 303/500 = 60.6%;
  checkpoints under the R1 run directories (see `audit/formal_*_eval_*`). Also report the author checkpoint (86.8 / 78.4)
  and PACE's BPP (88.9 / 79.1) as different protocols.
- `PYTHONPATH=$CODE/implementation:$CODE/tools:$BPP_ROOT`, same conda env as R1. DataLoader workers must use `fork`.

---

### Phase 0 — tests and checks (≤ half a day)
1. Existing regressions: `cd $CODE/implementation && python -B -m unittest discover -s tests -v`; pure KSP tests
   `python -m pytest -q ksp/tests ksp7/tests -k "not server"`.
2. KSP7 server tests: `python -m pytest -q ksp7/tests/test_ksp7_server.py` (CPU tiny ViT + one CUDA bf16 test) and the
   eval tests `KSP_BPP_ROOT=$BPP_ROOT python -m pytest -q ksp/tests -k "eval"`. All must pass.
3. Data checks on real data (write a short script, commit it under `tools/ksp7/checks/`):
   a. build 5 training batches with `ksp7.data.KSP7CrossEpisodeBatchedByTaskDataset` (through the workspace scope) and
      print per batch: n, number of event frames, F, prompt obs shapes/dtypes/ranges, `ksp7_query` (t, episode),
      `ksp_warp_attempts`; save 2 prompts as image strips with first/event/post frames marked and the gripper command
      plotted (event frames must sit at gripper closes/opens and dwells);
   b. the last partial chunk's padded action steps are zeros;
   c. `ksp7/eval_prompt.py` DEFAULT_PLAN equals `ksp7.data.DEFAULT_PLAN`, and an identity eval prompt equals
      `ksp7.data.ksp7_prompt` for the same demo (no warp);
   d. BPP GitHub issue #3 (Combination test/train task overlap): check whether any Combination held-out test task UID /
      language equals a training task in our selection; report the exact overlap (task names) — all Combination results
      are later reported with and without it.
Commit `docs/collaboration/results/K7_P0_tests.md`. STOP on anything that is not a pure engineering fix.

### Phase 0b — re-check after the P0 decisions (2026-10-12; ≤ 2 h)
Decisions on the P0 STOP items (details: `docs/collaboration/results/K7_P0_decisions.md`):
1. Cumulative link: the TEST was wrong (sign semantics) AND the prior had a real floor (p(z=0) ≥ 12 %); fixed with a
   fixed gain 4 inside the sigmoid (`ksp7.prior_gain`). Re-run `pytest -q ksp7/tests/test_ksp7_server.py` → 24/24.
2. Prompt time domain: KSP7 eval prompts now use the R1 domain by default (`--prompt-time-protocol r1_post_action`,
   automatic for `--policy-kind ksp7`). Re-run check c of `tools/ksp7/checks/k7_p0_data_checks.py`
   (`--skip a,b,d`; default `--c-time-protocol r1_post_action`) → must PASS (actions, metadata, changepoint, obs equal).
3. Duplicate event frames: fixed in `ksp7/prompt_plan.py` (no dwell inside a gripper event's span; coinciding steps
   reuse the frame). Re-run check a (`--skip b,c,d`): frames unique, no `t` loaded twice in the strips.
Also re-run the pure tests (`pytest -q ksp/tests ksp7/tests -k "not server"`) and the eval tests. Commit
`docs/collaboration/results/K7_P0b.md`, then continue directly with Phase 1 (no need to stop if everything passes).

### Phase 1 — smoke (≤ 1 day)
Prepare + run on Combination, stage 1 and stage 2, `--smoke-steps 200` (the whole schedule runs inside the smoke):
```
python $CODE/tools/ksp7/train_ksp7.py --variant S2 --suite combination --out /data/guanchenhao/ts_bpp/runs/k7_smoke_S2_comb \
  --bpp-root $BPP_ROOT --plan <R1 combination plan> --sidecar <R1 combination sidecar> --world-size 6 --smoke-steps 200
accelerate launch --num_processes 6 $CODE/tools/ksp7/train_ksp7.py --worker --out /data/guanchenhao/ts_bpp/runs/k7_smoke_S2_comb
```
(same for `--variant S1`; launcher style as the R1 runs, `audit/chain_formal_launch_20261001/launch.py`). Report:
1. finite loss through the hard phase; step time vs BPP R1 (target ≤ 1.2x; spec ≈ +15%); peak GPU memory; if OOM, report
   the n (chunks) of the failing prompt — do not change the method; ask the user.
2. from `ksp7_train_log.rank0.jsonl`: `kept`/`n` (≈ n while lambda = 0, then decreasing), `expected_keys`, `H_q`, `H_p`,
   `agree`, `kl`, `l_cf` / `l_swap` vs `l_diff` (swap loss should exceed the true loss), `ego_fraction` per camera
   (wrist should be clearly > agentview), `conf`, `m_mean`, `transition` after 0.7T, `w_entropy`.
3. resume: stop after epoch 1 of a 2-epoch smoke and resume; `ksp_step` continues.
4. eval smoke with the smoke checkpoint: `eval_run.py --policy-kind ksp7` on 1 task x 2 inits (README "KSP v7.2" smoke);
   trace has one row per call, belief sums to 1, no mapping_error; `--key-swap` reproduces the same success/first action.
Commit `docs/collaboration/results/K7_P1_smoke.md`.

### Phase 1b — collapse probes (2026-10-12; diagnostics only, no method change; ≈ 3 GPU-h)
Context: `results/K7_P1_smoke.md` §4 and `design/v7_3_critique_fable.md` §4. Do NOT start Phase 2. Write the probe
script as `tools/ksp7/checks/k7_probes.py` (subcommands `pa`, `pb`, `pc`), commit it, report `results/K7_P1b_probes.md`.
Common: 200 TRAINING batches of Combination (fixed seed, warp off), eval mode, EMA weights; for every sample fix the
diffusion noise AND timestep once and reuse them across all conditions, so differences come only from the condition.
Report per condition the mean relative change Δ = (L − L_true) / L_true, split by query phase (t/T < 0.4 vs ≥ 0.4)
and by diffusion timestep (lowest 20 % of timesteps vs rest), with bootstrap 95 % CIs.
* **P-a (BPP R1 Combination `latest.ckpt`)**, prompt conditions: (1) true prompt; (2) same task, another demo;
  (3) same scene, other goal = the training task whose mean agentview first-frame CLIP CLS (frozen CLIP, offline) is
  nearest by cosine, excluding the task itself — print the 164 task → neighbour pairs and flag pairs whose BDDL init
  layout differs; (4) a random task from a different scene (cosine rank > 20).
* **P-d**: train BPP (R1 config, world size 1, seed 0) for 2600 steps (same as the KSP7 smokes), then P-a's conditions on it.
* **P-b (S2 and S1 smoke ckpts)**: true prompt, window forced to a one-hot on each kept key and on DONE (monkeypatch
  `KSP7ObsEncoder._window_source` to return the one-hot for w, w~ and the next-window shifted by one). Report the
  spread (max − min) / mean of L_diff across forced windows per sample, and for early queries which forced key gives
  the minimum vs the key whose post frame is temporally nearest after the query's normalised time.
* **P-c (S2 smoke ckpt)**: for agentview and wrist, the final IRLS weight map (7×7) and the per-cell residual |Δ|
  averaged over 200 (current, key) pairs; theta statistics (scale, rotation, translation); 4 overlays per camera.
Then STOP and report.

### Phase 1c — v7.3 real-schedule smoke (2026-10-12; after `git pull` to ≥ 7728437)
Spec `design/v7_3_spec.md` (§5 smoke protocol, §8 review deltas); review `design/review_v7_3_code_fable.md`.
1. Tests: `pytest -q ksp7/tests` (pure + server, incl. the new v7.3 tests and the CUDA bf16 test) and the eval tests;
   all must pass. Any failure that is not a pure engineering fix → STOP and report.
2. Hard negatives (once per suite): prepare any Combination run dir (CPU), then
   `python $CODE/tools/ksp7/hard_negatives.py --run <prepared dir> --out $K7/hard_negatives_combination.json`.
   Report: 10 example task → neighbours pairs with cosines, and the fraction of pairs whose task names / BDDL share the
   initial layout (spec target ≥ 80 %). If clearly < 80 %, STOP and report (do not tune k or the feature).
3. Smokes on the REAL schedule (no `--smoke-steps`): `--stop-after-epoch 2 --hard-negatives $K7/hard_negatives_combination.json`
   for **S2** and **S1** (Combination). World size = the GPUs the user grants (6 preferred; with 4 the epoch has 1.5×
   more steps per rank — fine, the schedule is relative; record it). One run at a time per GPU set.
4. BPP reference at the same point: a BPP R1-config Combination run (same selection, seed 0, same world size) stopped
   after epoch 2 (diagnostic only: copy the R1 launcher's prepared config and set
   `training_state.stop_after_epoch: 2`; the formal launcher forbids it, so mark the run `diagnostic`). This replaces
   P-d's compressed 2600-step BPP if P-d has not run yet.
5. Probes at the stop (scripts from Phase 1b): P-a (prompt conditions) on the BPP epoch-2 model AND on S2/S1; P-b
   (forced-window sweep) on S2/S1; P-c (IRLS weight maps + `static_map`) on S2.
6. Report `results/K7_P1c_v73_smoke.md`: per-decile-of-run tables (every 10 % of the 2 epochs) from
   `ksp7_train_log.rank0.jsonl` of: l_diff, l_swap, swap_ratio, use_s, use_unlock, nec_acc (+_hard/_rand, moving mean),
   l_flat, l_mono, l_rate, rank_phase_corr, rank_phase_corr_p, H_q, H_p, agree, kept/n, composer_tau, scaffold_drop,
   hard_used, bank_mb, e_att/e_ego/e_obj and ego_fraction per camera, static_map (wrist bottom-centre cells and
   agentview mean), l_diff_pw/l_diff_qw if present; step time vs v7.2 S2 and vs BPP; peak memory.
   Read-outs the spec asks for at ≈0.15T: S > 0.05 or rising; nec_acc > 0.6; rank_phase_corr_p > 0.5; H_q > 0.3;
   no DONE mass before the last chunk; wrist static_map bottom rows > 0.7, agentview mean > 0.8.
**Read-out amendments after P1b (critique §5, 2026-10-13):** judge the reader RELATIVE to BPP at the same step:
Δ_v7.3(same scene, late, low-t) ≥ 0.5 × Δ_BPP(same condition) and |Δ(same task, other demo)| < 2 %. If BPP's own
Δ(same scene, late, low-t) < 2 % at 2 epochs, the smoke cannot judge the reader: extend BOTH (v7.3 S2 and BPP) to 4
epochs before deciding. Do not read S_all < 0.05 at 0.15T as a failure when BPP is also weak there. P-b': repeat P-b
with `enc.probe_mix_window` set to the true-window weights (progress / ego fixed), so the spread measures key content.
**v7.3.1** (local soft-argmax, CF weighting, S_low unlock; spec §9) lands on `cvpr27-dev` after the running Phase 1c
started: report Phase 1c as is, then run a short S2 re-smoke (2 epochs) on ≥ v7.3.1 and repeat P-a/P-c' (expect
agentview θ scale 1 ± 0.02, wrist field no longer converging).
Then STOP and report (no Phase 2 before the user decides).

### Phase 1d — v7.4 diagnostics + parallel smoke matrix (2026-10-13; 16 A100s; ≈ 4.5 h)
Decision doc `design/v7_4_decision_fable.md` (§2 method, §3 matrix/criteria/decision table); spec delta `design/v7_4_spec.md`.
Code ≥ the v7.4 commit. First `pytest -q ksp7/tests` (incl. CUDA bf16 and the new v7.4 tests). Then start EVERYTHING at once:
* **Diagnostics (5 GPUs, ≤ 1 h)** — `k7_probes.py` extensions are yours to write (diagnostics only):
  D1 **P-e** on BPP R1 final and BPP@2ep: vs a same-scene/other-goal prompt, swap ONLY {proprio | images | actions},
  keep ONLY {proprio | images | actions}, and a current-pose shuffle across the batch; late/low-t group.
  D2 **P-a′** on the P1c S2/S1 checkpoints (and the v7.3.1 re-smoke checkpoint): `enc.progress` = the checkpoint's
  progress (0.154) so τ is the training τ (v7.4 code reads τ from progress in eval; for the v7.3 frozen code set the
  τ values explicitly), scaffold in training mode with p_drop = 0. D3 (CPU): mean true loss on late∧low-t for BPP@2ep /
  S2 / S1 from the P1c npz. D4: resume the P1c S2 ckpt 300 steps logging swap_ratio with the bank entry vs a fresh compile.
* **Smokes (11 GPUs, world size 1, real schedule, `--stop-after-epoch 2`, `--hard-negatives
  $K7/hard_negatives_combination.json`, seed 0 unless noted):** V1 `S2_fresh`; **V2 `S2` (candidate)**; V2b `S2 --seed 1`;
  V3 `S2_veldrop`; V4 `S2_gapdrop`; V5 `S1_fresh`; V6 `S1`; V7 `S1_abspose` (control only); V8 `S2 --no-warp`;
  V9 `S2_noaux`; V10 `S2_gapmin`. BPP@2ep reference = the existing `k7_v73_bppref_comb_ep2`.
  Watch at start-up: `bank` = number of tasks right after step 1 (pre-fill), `hard_used` ≈ 0.7 from decile 0, step time
  (≤ 1.25 × BPP), no h5py/fork errors from the pre-fill (if any: engineering fix, e.g. close the view after pre-fill).
* **Read-outs at the stop (§3.3):** P-a′ PRIMARY: Δ_ss(late, low-t) ≥ 26 % (= 0.5 × BPP@2ep 52.1 %), bootstrap lower
  bound ≥ 15 %, |Δ(same task, other demo)| < 2 %, true loss late∧low-t ≤ 1.05 × BPP@2ep. Health: s_hard ≥ 0.20 rising,
  nec_acc_hard ≥ 0.7, rank_phase_corr_p > 0.5, H_q ∈ [0.3, 1.8], DONE < 1 % early, agentview θ scale 1 ± 0.03, wrist
  static_map bottom rows > 0.7, agentview mean > 0.8. Also P-a (deployment protocol), P-b′, P-c′.
* Watch in the first 10 min of each run (Fable §5): `bank` = 164 after step 1, `hard_used` ≈ 0.7 in decile 0, `bank_mb`
  ≈ 650, step time ≤ 0.86 s, wrist `static_map` bottom rows rising within 500 steps, `s_hard_step` finite, no NaN in `l_cf`.
  Probe tool before the read-out: `k7_probes.py --progress <ckpt progress> --live-scaffold` (P-a′; it currently
  hard-codes `enc.progress = 1.0`). V7 (`S1_abspose`) uses pos·5, not BPP's range normalisation (control only).
Report `results/K7_P1d_v74_matrix.md` with one table row per variant and the §3.4 decision-table outcome; STOP.

### Phase 1e — v7.5 matrix + C0-full (2026-10-13; 16 A100s; decision in ≈ 4.5 h)
Decision doc `design/v7_5_decision_fable.md` (§4 matrix/criteria/decision table, §6 round-2 amendments); spec
`design/v7_5_spec.md`. First `pytest -q ksp7/tests` (CUDA bf16 + v7.5 tests). Then start at once:
* **C0-full (7 GPUs on one machine):** `--variant S2` at world size 6, official 13 epochs (no stop), hard negatives; keep
  a copy of `latest.ckpt` after epochs 4, 6, 8 (and the final) — engineering only — and run P-a″ (both windows), P-b′,
  P-c′ on each copy on the 7th GPU as they land. If C0 wins the matrix this run IS Phase 2.
* **Nine 2-epoch smokes (ws1, real schedule, `--stop-after-epoch 2`, hard negatives, seed 0 unless noted):**
  C0 `S2`; C0s1 `S2 --seed 1`; C-B `C_B`; C-I′ `C_I`; C-H′ `C_H`; C-vel `C_vel`; C-veldrop `C_veldrop`; C-nec `C_nec`;
  C-S1 `S1`. BPP@2ep reference reused.
* **Probe P-a″** (add to `k7_probes.py pa`): scaffold null (S2 default now), `--progress <ckpt>`, `--window posterior|prior`
  (prior = `read(..., actions=None)`); report Δ_ss(late, low-t) and the cell loss for both, and leak = L_p/L_q − 1.
* **Read-outs (2 epochs):** PRIMARY = q-window P-a″ Δ_ss(late, low-t) ≥ 26 %, CI lower ≥ 15 %, |other demo| < 2 %, cell
  loss ≤ 1.05 × BPP@2ep. Secondary flags: prior-window Δ < 0.5 × q Δ; leak > 10 %. Geometry (must hold): agentview
  conf ≥ 0.2, static_map mean ≥ 0.7, θ_av ∈ [0.93, 1.03], no constant θ; wrist conf ≥ 0.15, bottom-centre 3 cells ≥ 0.6
  (print the 7×7 maps). Meter: S_hard ≥ 0.15 and rising; nec_acc (meter) reported. H_q / agree / kept / P-b′ / VOC /
  transition are judged only in C0-full at ≥ 0.4T. C0-full first rollout eval: action jitter mean |a_t − a_{t−1}| ≤ 1.2 ×
  BPP R1, timeout/stop failure class not inflated.
Report `results/K7_P1e_v75_matrix.md` (one row per run + C0-full checkpoints + the §4.4 decision-table outcome); STOP.

### Phase 1f / Phase 2 start — 24-h schedule (rev. 2 2026-10-14; `design/v7_6_decision_fable.md` §4–§5 and **§7 round 3**)
**Single training seed (seed 0) everywhere (user decision).** Evidence comes from larger PAIRED evals instead (§7.1).
C0-full = v7.5 Combination seed 0, low data (20+5 demos/task), full official schedule (68.6 %). Machine A = 0414, B = 1012.
Code: C0 runs = exact checkout `0e9a10f` (own worktree); everything else ≥ the round-3 commit (`pytest -q ksp7/tests` first).

**Eval protocol for every headline number (§7.1):** final EMA only (chosen before eval); `--n-inits 100` × 10 held-out
tasks (= 1000 episodes) with `--seed 2` (the existing 500 + 500 new inits) AND a second init set `--seed 3`; BPP R1 re-run on
the SAME inits; `eval_analyze.py compare --ref <bpp> --runs <ours>` (task-stratified paired bootstrap; now prints
`per_task`, `tasks_improved/worse`) + `taxonomy` / `pace` per run. PACE 10×10 reported, never relied on.

| h | A (0414) | B (1012) |
|---|---|---|
| 0–5 | g0–5 **`E_comp_A`** (ws6, `--stop-after-epoch 6`) · g6 **BPP R1 Chain** paired eval (≈ 2 h) → **P1–P4 recovery eval on C0-full and BPP R1** (`eval_run.py --perturbation P1..P4`, ≈ 3 h; then `eval_analyze.py recovery` + `reloc`) · g7 **`E_geo`** (2 ep ws1) | g0–5 **C0 Chain seed 0** (`0e9a10f`, ws6, 7 ep; Chain data + `fix_mtimes` + sha256 first) · g6 **`E_geo_noise`** (2 ep ws1) · g7 free → see h 4 |
| 4–12 | | g6–7 **`E_comp_B`** (hard window; ws2, 6 ep) once E_geo_noise ends → gate **G-hw** (h ≈ 12) |
| 5–9 | g0–5 E_comp_A probes → **G-b** (h ≈ 7); then **full-data C0 Combination** (`0e9a10f`, 50 demos/task, ws6, 13 ep; prepare the selection on CPU NOW) · g7 E_geo / E_geo_noise probes → **G-a / G-a′** (h ≈ 5) | g0–5 Chain → 1000-episode paired eval (h ≈ 7–9) |
| 9–16 | full-data C0 cont. · g6–7 C0-full 1000-episode paired eval on the second init set + BPP on the new inits | g0–5 **v7.6 low-data Combination**: `S2` (or `S2_noise` if G-a′ passes), ws6, 13 ep → 1000 paired eval (h 14–16) |
| 16–27 | full-data C0 → eval (h 20–22) · then **v7.6 Chain** (same variant as B's run) | g0–5 **full-data v7.6 Combination** (+ hard window = `S2_hw` / `S2_noise_hw` if G-hw) if **G-c** · g6–7 P1–P4 on the v7.6 low-data checkpoint |

Gates (write `results/K7_P1f_<gate>.md`; STOP only on a failed gate):
* **G-a** (E_geo): agentview conf ≥ 0.25, static_map ≥ 0.7, no tie signature, wrist bottom-centre 3 ≥ 0.6, read ≥ 0.9 × C0's Δ,
  cell loss ≤ 1.03 × C0, L_fit (held-out) < 0.05; also log `log_scale_*`, `proj_c_norm_*` per decile.
  **G-a′** (E_geo_noise): noise adopted if its CLEAN probe read ≥ 0.9 × E_geo and clean cell loss ≤ 1.03 × E_geo.
* **G-b** (E_comp_A, ep 6): kept/n ∈ 0.4 ± 0.1 at 0.46T with `budget_lambda` < 10 (cap), `kept_event_recall` ≥ 0.8
  (grasp/release chunks among kept keys), cell loss ≤ 1.03 × C0-full@ep6, Δ_ss ≥ 0.9 × +236 %. If λ_d sits at the cap with
  ρ̂ > ρ* + 0.1 at pc 0.35 → rerun as **`E_comp_A_topk`** (straight-through top-⌈ρ* n⌉) and report.
  Watch (Fable review): if `budget_lambda` > 1 and `l_diff`, `log_scale_*` or `proj_c_norm_*` move > 20 % within 500 steps,
  restart as **`E_comp_A_cap1`** (budget_lambda_max 1.0) and report.
* **G-hw** (E_comp_B): H_q ≤ 1.5 and H_p ≤ 1.5 by 0.46T, P-b′ nearest-after ≥ 25 %, cell loss ≤ 1.03 × E_comp_A. If it fails
  on loss → **`E_comp_ent`** (entropy price β_H·H(q), 0 → 0.05 on the compression clock), judged the same way.
* **G-c** (v7.6 low data): ≥ 67.6 % (1000 paired), geometry alive at 1.0T, kept/n ∈ [0.3, 0.5]; the recovery claim also
  needs P1–P4 success ≥ BPP on ≥ 3 of 4 perturbations (else deferred to the hard-window run, not blocking the SOTA run).

### Phase 1g — after the G-b collapse (2026-10-14; `design/v7_6_decision_fable.md` §8, spec `design/v7_6_spec.md` items 10–12)
Single seed 0. Code ≥ the v7.7 commit; `pytest -q ksp7/tests` first (new: soft top-k exact budget, no-collapse Adam
simulation, first-hit weights, L_rec gradients). Runs prepared before v7.7 (E_geo, E_geo_noise, E_comp_A/B, S2_nc from
2009f4e) are rebuilt with their own gate automatically (no `cfg_version` → legacy); v7.5 (C0) checkpoints: probes with
`--legacy-v75`, evals from `0e9a10f`.
1. **Now — SOTA line does not wait:** start **`S2_nc`** (v7.6 without budget = E_geo config; ws6, 13 ep) on the first 6
   free GPUs → 1000-episode paired eval (protocol of Phase 1f) → gate **G-c** (≥ 67.6 %, geometry alive at 1.0T).
   If G-a′ passes later, the noise goes into the full-data run (`S2_nc_noise`), not into a restart of this one.
2. **Now — stop `E_comp_B`** (same budget, same flip; report its last decile in `K7_P1f_Gb.md`). Its GPUs:
   * T1/T2: `k7_probes.py pdrop --kind ksp7 --legacy-v75 --run <C0-full run> --ckpt <C0-full final> --clip <clip.json>
     --batches 100 --out results/k7_p1g/T1_pdrop_c0full.json` (per-key / event / non-event drop, goal-only, goal-read share);
   * T4: `k7_probes.py survivor --run <E_comp_A run> --ckpt <E_comp_A latest.ckpt> --progress 0.307 --out .../T4_survivor.json`;
   * then the 1000-episode paired eval queue.
   * T5 (CPU, ≈ 15 min): `rec_oracle.py --run <a Combination run dir> --out results/k7_p1g/T5_rec_oracle.json`.
   **(rev. round 5, §9)** T5/T6 are informational for the E_comp_C launch: if they are not finished when C0 Chain
   frees A g0–5, launch anyway (G-b′ (4) is the real test).
2b. **Round 5 tests (§9.3), in this order on free GPUs:**
   * **T7 first (≈ 20 min):** `k7_probes.py pmatch --run <E_comp_A run> --ckpt <E_comp_A latest (0.307T)>
     --ref-ckpt <C0-full epoch-4 state/ckpt (0.308T)> --ref-legacy-v75 --progress 0.307 --clip <clip.json> --batches 100`
     with `--window posterior` and again `--window prior` → `results/k7_p1g/T7_*.json` (matched loss + each model's Δ_ss:
     is the +33 % of T1 necessity or habit?). If no C0-full epoch-4 file exists, use the nearest saved epoch and say so.
   * **T6:** `k7_probes.py psubset --legacy-v75 --run <C0-full run> --ckpt <C0-full final> --clip <clip.json> --rho 0.4
     --batches 100 --greedy-batches 10 [--greedy-sets <T5 json>]`, and the same on E_geo@2ep (no legacy flag).
   * **T5:** rerun `rec_oracle.py` from this commit (adds the `greedy` key set and `greedy_sets` for T6; use
     `--skip-fixed` if the first run's all/events/uniform numbers are already in).
3. **When C0 Chain frees A g0–5 (≈ 14:10 UTC):** **`E_comp_C`** (v7.7: soft top-k + L_rec, smoke schedule, ws6,
   `--stop-after-epoch 6`) and **`E_comp_C_hw`** (+ hard window, ws2, 6 ep) on 2 more GPUs.
   **E_comp_C launch: choose `rec_weight` (round 6, §10):** if the L_rec-greedy row of T6 on C0-full (psubset
   `--greedy-sets` from T5) is ≤ the uniform row (+4.5 %) AND T5 `greedy_vs_random` ≤ 0.8 → `E_comp_C` (0.5); if the
   L_rec-greedy row is worse than events-first in the late∧low-t cell (> +8 %) → `E_comp_C_rec02` (0.2); otherwise 0.5.
   If T5/T6-L_rec are still missing when 6 GPUs are free, launch `E_comp_C` (0.5) and report.
   Gate **G-b′ (rev. round 6, §10)** (E_comp_C at 0.46T): (1) kept/n = 0.4 ± 0.05; (2) MATCHED action loss
   (`pmatch --ckpt <E_comp_C ep6> --ref-ckpt <C0-full ep6> --ref-legacy-v75`, both windows): all-sample ≤ 1.03 ×,
   late∧low-t ≤ 1.05 × C0-full@ep6 (pmatch now prints `goal_kept_rate` — must be 1.0 for E_comp_C); (2b) on E_comp_C's
   OWN checkpoint `k7_probes.py pown --run <E_comp_C run> --ckpt <ep6> --batches 100 --greedy-batches 10`:
   `learned_vs_random` ≤ −2 % and `greedy_batches.learned_vs_greedy` ≤ +2 %; report Jaccard, event/bend recall;
   (3) Δ_ss ≥ 0.9 × +236 %; (4) train log `rec_fidelity` ≤ 1.3 AND `rec_vs_random` ≤ 0.8; (5) reported: H_q, H_p.
   Miss (4) with (2)(3) → report (reconstructor inputs); miss (2)/(2b) with (4) → rerun `E_comp_C_rec02`.
   Note (§10): T7's one-key E_comp_A kept the FIRST chunk, i.e. it had no goal configuration; v7.7 always keeps the last.
   Gate **G-hw** (E_comp_C_hw): H_q ≤ 1.5 and H_p ≤ 1.5 by 0.46T, P-b′ nearest-after ≥ 25 %, cell loss ≤ 1.03 × E_comp_C;
   if it fails on loss → `E_comp_C_ent`.
4. Full data: **v7.6-nc full-data** (`S2_nc` or `S2_nc_noise`, 50 demos/task) when G-c passes; **v7.7 full-data** (`S2`
   or `S2_hw`) when G-b′ passes. Paper config = v7.7 if its success ≥ v7.6-nc − 1 pt, else v7.6-nc (compression reported
   at the ρ* where it is free). Full-data C0 (insurance) continues as scheduled.
Reports: `results/K7_P1g_<T1|T4|T5|Gbp|Ghw|Gc>.md`; STOP only on a failed gate.

### Phase 3 / v8.2 — one learned effect function (Fable §M, PI-approved 2026-10-15). E2 S8 keeps running (= the S82_rule row)
**Tempo leak (E1 2-ep S8, Chain): pause_long −3.2 pt (BPP −18), speed_0.5 −14.8 pt (BPP −17.4)** → the frames are
fine, the step-timed key ACTION chunk leaks tempo (§L). Fixed inside v8.2 (§M.11): key chunks are sampled by path
length (`chunk_mode: arc`, default; window W frozen per suite = `k8_world_stats` `arc_window_m`, passed as
`train_ksp7 --arc-window-m W`; every S82 run of a suite uses the same W), frames unchanged. Extra smoke gates:
S82 2-ep `speed_0.5` drop ≤ 5 pt and `pause_long` ≤ 3 pt (S8: −14.8 / −3.2). **S8_arc is cancelled** (v8.1 withdrawn, §L);
the 7-ep S8 tempo re-measure is not needed now (S8 = the rule row; its tempo rows come with E3). M0_tempo waits until
the S82 smoke has passed.
Code ≥ the v8.2 commit, FRESH worktree. CPU: `pytest -q ksp7/tests/test_world.py ksp7/tests/test_effects.py
ksp/tests/test_ksp8_reloc.py` (19 passed). GPU: `pytest -q ksp7/tests/test_ksp7_server.py -k "v82 or v8"`, then the full
`ksp7/tests`. Report any failure before launching anything.
1. **World sidecar (CPU, mujoco state replay; day 1).** Smoke first: `gen_k8_world_sidecar.py --bpp-root … --from-run
   <E2 S8 Chain run dir> --out <data>/k8_world/chain --workers 16 --limit 20`; report seconds/episode, failures and
   `object_names` / `joint_names` of 3 tasks. Then the full run with `--resume` (same --out), the Combination run's
   manifests into `<data>/k8_world/combination`, and the 10 held-out TEST-task manifests of each suite (the eval
   pool, `--manifest … --roles test`) into the same dirs. Failures are listed in index.json; > 1 % → stop and report.
2. **Teacher-key check (CPU):** `checks/k8_world_stats.py --run <a run dir whose ksp_data.plan is mode world, e.g. the
   S82 smoke run prepared in step 3 (prepare only, do not start)> --sidecar DIR --out …`. Report per task the kind
   sequences, label-valid fraction, `tasks_below_0_8`, `tasks_without_effect_keys`, n_cand. The non-gripper tasks
   (stove / knob, push, drawer) must have ≥ 1 effect key; label-valid ≥ 0.8 on every task. Send the JSON summary.
3. **S82 smoke (Chain, 2 ep, ws6, --no-warp, --world-sidecar <data>/k8_world/chain, --stop-after-epoch 2)** on the
   first 6 free GPUs. Log gates at the end of epoch 2: `g_acc ≥ 0.95`, `self_acc ≥ 0.95`, `change_bacc ≥ 0.95`,
   `j_mae ≤ 0.1`, training `key_precision/recall ≥ 0.9`, `l_diff ≤ 1.08 × BPP R1 Chain @ 2 ep` (same window as E1).
   Then `checks/k8_key_pr.py --ckpt <smoke ckpt> --sidecar … --manifest <10 test-task manifests> --roles test` and
   the same with the training manifests `--roles val` (if the manifests have no 'val' role use `--roles train
   --max-demos 3`): clean precision/recall ≥ 0.9 (per kind; report per task), invariance Jaccard ≥ 0.95 on
   pause_long / speed_0.5 / retry / mixed. Also one clean eval of the smoke ckpt (Chain, `--seed 2 --n-inits 50`).
4. **Pass →** main runs `S82` Chain (7 ep) and Combination (13 ep), ws6 each, then E3 on S82 (rows of §K: clean;
   pause_long / speed_0.5 / mixed; P2-8cm / P3 / P4 + `relocalize --sources ksp8_pending`; `--v8-history` on P3/P4;
   retry + natural-mess). **Fail →** report which gate, per kind and per task; E3 runs on S8 meanwhile; do not tune
   thresholds yourself.
5. Later (E4): `S82_nopersist` (persistence ablation), `M0_tempo` baseline (§K.5c), S2_nc.

### Phase 3 / after E0 (Fable §K, 2026-10-15) — E2 keeps running; four additions, nothing else new
Code ≥ the §K commit (fresh worktree; `pytest -q ksp7/tests/test_effects.py ksp/tests/test_ksp8_reloc.py` → 10 passed).
None of the changes touches a running job: v8.1 is behind `anchor='arc'` (default stays `'step'`).
1. **Chain gate (E1 2-ep S8 clean eval, already running on 0414):** ≥ 20 % → proceed; 5–20 % → E2 continues and the
   diagnostics below run in parallel; < 5 % → stop E2 Combination planning, diagnose Chain first. Diagnostics, in order:
   (i) `eval_analyze taxonomy` (wrong_object dominant = the pending key's object is not read); (ii) prompt sensitivity:
   the same checkpoint with `--wrong-task-prompt` (Δ ≈ 0 = S8 reads nothing from the prompt); (iii) report the 7-ep
   l_diff/BPP ratio trajectory (must keep falling below 1.08×). An oracle-progress eval is NOT implemented; ask first.
2. **Tempo-leak measurement (decides an E2 restart):** the same S8 checkpoint on `pause_long` and `speed_0.5` (Chain,
   `--seed 2 --n-inits 50`, paired with its clean). Drop ≤ 5 pt on both → no restart (v8.1 only in full-data/final
   runs). Drop > 5 pt on either → restart E2 Chain as **`S8_arc`** (or `S8_path_arc` if the §J path arm was adopted),
   same settings, and report. Re-measure on the E2 7-ep checkpoint when it lands; the 2-ep number is provisional.
3. **BPP + tempo augmentation baseline (Combination, the reviewer's first objection):**
   `python tools/ksp/train_ksp.py --variant M0_tempo --r1-protocol --suite combination --out RUN --bpp-root … --plan …
   --sidecar … --world-size 6` (from scratch, official epochs 13 and LR as R1; online prompt warp p 0.5, speeds
   0.5–2.5, 1–3 pauses of 0.5–8 s — covers pause_long / speed_0.5). Start when 6 GPUs are free AFTER E2 Combination.
   Sanity: its first-epoch train loss ≈ R1's (same data / LR / seed; only the prompt warp differs). Report
   `ksp_warp_attempts = -1` (fallback) rate.
4. **E3 additions (eval only, when the E2 checkpoints exist):** (a) `eval_analyze relocalize --sources ksp8_pending` on
   every P row (new v8 source: pending key round(j) → its event chunk → oracle stage; BPP n/a); v8 evals now log
   `ksp8_t / ksp8_progress / ksp8_effect`; (b) `--v8-history` on P3 and P4 (Chain) only; (c) natural-mess rows:
   `--prompt-pool natural_mess` (BPP and S8, both suites, clean otherwise) — only held-out prompt demos with real
   redundancy (rejected / merged contacts or a ≥ 2 s dwell); report per task how many demos qualified (`run.json`
   tasks[].natural_mess) and which tasks were skipped. `retry` stays as a no-regression row.
* C0-full is kept as a baseline row ("key selection without effect semantics"); C0 Chain is not reported (1.6 % clean).

### Phase 3 / E2 — start now (Fable §J, after G-E1; supersedes the E1 "STOP on loss")
* **G-E1's loss clause is waived for v8** (§J: the 1.03× gate assumed every chunk in memory; S8 keeps 2–4 keys; the
  ratio fell 1.28× → 1.08× and C0 Chain ran at 1.6×). All other G-E1 items passed.
* **Code:** ≥ the §J commit in a FRESH worktree (`pytest -q ksp7/tests/test_effects.py` → 7 passed; full `ksp7/tests` on
  GPU). Compiler changes: weak no-motion rule (reject a contact only if < 1 cm AND < 10° AND not the last contact;
  reason 'touch'), merge radius 10 cm (every merge logged with its distance), a terminal grasp never released always
  gets FINAL. Re-run `k8_effect_stats.py` (both suites) and report per-task kinds histograms + label-valid rates;
  if any Chain task's valid rate DROPS vs 32968cb because of a merge, set `ksp_data.plan.effect.merge_radius_m: 0.04`
  for Chain and say so.
* **E2 Chain now:** `S8` Chain, ws6, 7 ep, `--no-warp` on 1012 g0–5.
* **In parallel, 2-ep smoke of the inbound-path arm:** `S8_path` Chain, ws2 on 1012 g6–7, `--stop-after-epoch 2`,
  `--no-warp`; compare l_diff with E1 (S8) at the same steps. Adopt for **E2 Combination** (`S8_path` instead of `S8`)
  only if it closes the gap to ≤ 1.03 × BPP with g_acc unchanged; otherwise E2 Combination = `S8`, 13 ep, ws6, as soon
  as 6 GPUs are free.
* E0 continues; it decides the headline framing, not whether E2 runs.
* Engineering fix approved: point TMPDIR of training jobs to a local disk (the 94 dataloader-exit Tracebacks are NFS
  `Device or resource busy`), committed separately.

### Phase 3 / E1 — v8 smoke (after E0 is running; spec `design/v8_spec.md`)
1. `pytest -q ksp7/tests` (new: `test_effects.py`, v8 encoder/label tests in `test_ksp7_server.py`).
2. CPU: prepare a Chain run dir with `--variant S8 --no-warp` and run `tools/ksp7/checks/k8_effect_stats.py --run <dir>
   --out results/k8_e1/effect_stats_chain.json` (same for Combination). Report key-kind sequences per task, the
   label-valid fraction (must be ≥ 0.8 on average; list tasks below 0.8) and rejected-pair reasons.
3. GPU: `S8` Chain, ws6, `--stop-after-epoch 2`, `--no-warp`. Gate **G-E1**: `eff_valid` ≥ 0.8, `g_acc` ≥ 0.9 and
   `j_mae` ≤ 0.3 in the last 10 % of logs; cell / all-sample loss ≤ 1.03 × BPP R1 Chain @2 ep (pmatch-style or train
   log); no NaN. Report `results/K8_E1_smoke.md`. If it passes, start **E2** (`S8` Chain 7 ep and `S8` Combination
   13 ep, ws6 each, `--no-warp`).
4. **Compiler revision for E2 (Fable §I, after the effect stats):** rule (b) "no motion" DROPPED (knob turns / presses are
   effects), rule (d) "set down and picked up again" MERGES the two pairs into one effect, holding labels span both
   pairs. Before launching E2: `git pull` (≥ the §I commit), re-run `k8_effect_stats.py` on both suites from that
   commit and report the per-task label-valid fractions (expect mean ≥ 0.85; a report, not a gate — rows without valid
   labels simply train without L_g; never exclude tasks). E1 keeps running on the old compiler (it only tests whether
   g / j learn); E2 MUST be prepared from the new commit (fresh run dirs). Known Tier-1 limitation (stated in the
   paper): tasks whose first effect is not a gripper contact (push plate, hooked drawer) get no key for that step.

### Phase 3 / E0 — v8 falsification matrix (2026-10-14; `experiments/V8_PLAN.md`; START NOW, eval only)
PI decision: main line = v8 (EKP, `design/v8_insight_fable.md`). Only necessary experiments.
* **Stop:** `E_comp_C` (cancel), full-data C0 (cancel), `S2_nc --window-source prior` (skip). `E_comp_C_hw`: finish only if
  < 2 h left, no evals. Finish: S2_nc default eval, C0 Chain paired eval.
* **Code ≥ the commit adding `retry` / `retry_all` / `mixed` to `ksp.eval.prompt_transforms`** (`pytest -q
  ksp/tests/test_eval_prompt_transforms.py` first).
* **Models:** BPP R1 Combination, BPP R1 Chain, C0-full Combination (`--policy-kind ksp7 --ksp7-legacy-v75`),
  C0 Chain (`0e9a10f` checkpoint, same flag). Same inits (`--seed 2 --n-inits 50`, 500 episodes per condition),
  same prompt episodes, transform seed = default (paired).
* **Conditions:** `--prompt-transform` identity (reuse the existing paired clean runs if they used the same inits),
  `pause_long`, `speed_0.5`, `retry`, `mixed`; `--perturbation P2 --perturbation-param distance_m=0.08`, `P3`,
  and `P4` on Chain. (P1 and P2-4 cm on Combination exist from Phase 1h — do not rerun.)
* **Read-outs:** `eval_analyze.py compare --ref <model clean> --runs <model condition>` (paired drop), `taxonomy`,
  `recovery` / `reloc` for P-conditions, and for BPP `--log-attention` on `retry` and `pause_long` (attention mass on
  the inserted chunks). Report `results/K8_E0_falsification.md` with the GO / PARTIAL / NO-GO rule of V8_PLAN.md.

### Phase 1h — method review (2026-10-14; `design/v7_6_decision_fable.md` §11, Fable round 7)
Protocol unchanged (BPP's fixed LIBERO init states; no object-displacement eval for now — user decision).
Code ≥ the round-7 commit; `pytest -q ksp7/tests` first. Do NOT restart runs already going (S2_nc, E_comp_C, …).
1. **M1 test-time window:** v7.7 runs evaluate with the memoryless prior window by default (`eval_window='prior'`);
   pre-v7.7 runs keep the filter. `eval_run.py --window-source prior|filter` overrides; `--ksp7-legacy-v75` loads a
   v7.5 checkpoint (C0 / C0-full) on current code. **Now (≈ 2 GPU-h):** P1–P4 on C0-full with
   `--ksp7-legacy-v75 --window-source prior` and `--window-source filter` (same inits as the BPP P1–P4 baseline) →
   `results/K7_P1h_recovery.md` with `eval_analyze.py recovery` / `reloc` / `compare --ref <BPP>`. Reading:
   C0 ≥ BPP on P1/P3/P4 → Markov recovery works; C0 < BPP only with the filter → the filter is the cause.
   S2_nc's 1000-episode eval: default (filter) as the main number, plus `--window-source prior` on the same inits.
2. **M2 recipe:** v7.7 defaults now `beta_cf = 0`, `cf_every = 8` (swap read = necessity / S_hard meter only;
   ≈ −15 % wall time). Applies to new launches (E_comp_C_hw if not started, full-data v7.6-nc / v7.7); runs without
   `cfg_version` keep 0.2 / 2.
3. **M3:** the visual relational path stays in the model; its claim is scoped to P2 (target displaced), P3 and UMI.
   Report B1/B2 (relation off / difference off) honestly. Key-pose noise only if G-a′ clean cost ≤ 3 %.
4. **M4 SOTA row:** the better of S2_nc and v7.7 (ρ* 0.4) within 1 pt; otherwise report both rows.

### Phase 2 — main low-data runs (seed 0) — PRIORITY ORDER (user decision 2026-10-13: prove the full method works
and beats SOTA first; ablations, S1 and analysis come only after that)
1. **S2 Combination** full run (official 13 epochs), the full v7.3.1 method. Evaluate the final EMA: clean ≥ 500
   episodes (50 inits × 10 held-out tasks) and the PACE-matched 10 × 10 protocol.
   GO: Combination ≥ 67.2 (paired BPP R1 baseline 64.2 + 3) and train-log `agree` ≥ 0.70 in the last 10 %.
   If missed: do NOT switch to any older/simpler method (no v5, no fallback). Finish the evaluation, collect the
   diagnostics listed below, STOP and report; the method is revised by Fable/Opus with the user.
2. **On GO, immediately** (in parallel where GPUs allow): **S2 Chain** low-data (official 7 epochs, vs BPP R1 Chain
   evaluated with the identical protocol) and **Phase 5 full data** for S2 (Combination first, then Chain) — the SOTA
   comparison (author checkpoint 86.8 / 78.4; PACE 94.0 / 83.3 on its 10 × 10 protocol).
3. BPP R1 baselines with the identical protocol (≥ 500 and 10 × 10) under both prompt time domains, the higher one is
   the baseline (Combination done in P1b: 64.2 / 63.2; Chain still to do).
4. Deferred until the main result stands: S1 (= ablation B9), Phase 3 ablations, Phase 4 analyses.
Report per suite: success with Wilson 95% CI, paired difference vs BPP R1 (bootstrap), PACE taxonomy (wrong-stage /
wrong-target / wrong-grasp), kept fraction, event recall of the kept keys, VOC of prior and belief, Combination with and
without the overlapping task (P0.3d). Commit `docs/collaboration/results/K7_P2_main.md`.

### Phase 3 — ablations on Combination (seed 0, ≈ 4.3 h each; priority order)
`B7_cf_off`, `B6_ego_off`, `B1_relation_off`, `B2_difference_off`, `B5_hindsight_off`, `B4_window_off`, `B3_mlp_prior`,
`B8_event_off`, `B12_fine_off`, `B13_gate_off`, `B11_changepoint_keys` (with `--fixed-keep-fraction` = S2's mean kept
fraction over the last 10% of its log). S1 is ablation B9 (generic reader). B10 (Perceiver-K) is not implemented yet —
skip. Same evaluation as Phase 2 (≥ 500 clean). Alarm to report immediately (with diagnostics, not a kill):
B1 and B2 together change Combination by < 2 pt.

### Phase 4 — analysis evaluations (S2 checkpoints, BPP R1 as reference)
README "KSP v7.2": out-of-range tempo (0.25x–4x, long pauses) with BPP on the fair `--overlength resample` baseline;
P1–P4 injections (RSR, re-localization accuracy, time-to-relocalize); key-swap; crossover table; VOC. Commit tables.

### Phase 5 — full data (S2; starts right after the Combination GO — prepare the full-data selection NOW on CPU and
report its plan/sidecar paths, so no time is lost)
Full-data training (50 demos/task) needs a full-data selection (plan/sidecar); ask the user before preparing it.

### Reporting format (every phase)
`docs/collaboration/results/<phase>.md`: exact commands; source commit, config and checkpoint SHA256; tables with n,
success, 95% CI and paired differences; wall time and GPU hours; deviations; open issues. Small JSON summaries under
`docs/collaboration/results/<phase>/`. Then STOP and report to the user with a 5-line summary.
