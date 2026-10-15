# K8 E2 Chain diagnosis (Fable §N; D1–D6)

SSH executor, 2026-10-15 (UTC). All evals: LIBERO-Gen **Chain**, 10 held-out tasks × 50 inits (`--seed 2 --n-inits 50`,
500 ep) unless noted; 95 % CI = task-stratified bootstrap (10 000). Eval code **d9679a2** (worktree `BPP_cvpr_v8f`),
every v8 eval logs `ksp8_t / ksp8_progress / ksp8_effect` (0 trials without traces).

Checkpoints
* S8 7 ep (E2 Chain, code 4491f5d): `runs/k8_e2_S8_chain/checkpoints/latest.ckpt`, sha256 `4e63deae2fa99bea63d7a476d7728e0aa2d47599d43afa069e25a19062ada39a`
* S8 2 ep (E1, code 02d9386): `runs/k7_p1f_S8_chain_e1/checkpoints/latest.ckpt`, sha256 `587baf6ef691f8a1b811970dcdd3b91aecbc90f35a7f37b68c377ff0c9ef6145`
* BPP R1 Chain reference: `runs/k7_eval_r1chain_r0_s2_n50` (81.4 %).

GPU: 8 evals in parallel on 1012 g0–g7, 05:29 → 06:21 UTC (≈ 7 GPU-h). Tests: `pytest -q ksp7/tests/test_ksp7_server.py -k v8` → 7 passed (d9679a2).
Run dirs `runs/k8_diag_S8chain*_s2_n50`; jobs `k7/k8diag/`; analysis JSON `k7/k8diag/progress_diag.json`, `k7/k8diag/tax_*.json`,
`k7/k8diag/ldiff_ratio_e2chain.json`.

## 1. Headline

**j does not lag — it runs AHEAD of the true progress, and more so after 7 epochs than after 2.**
On the 6 tasks where keys and execution stages align (one key per stage), round(j) > true progress in 72 % of policy
calls at 7 ep (46 % at 2 ep); `lag` is only 0.02. At 7 ep the model's j already averages 0.9 on the first three
calls and 2.17 while no stage is achieved; 29 % of calls put round(j) at DONE (k − true = 4) before anything is done.
Per task, success tracks |j − true| (7 ep: abs_err 2.75–3.21 → 0–8 % success; 1.17–1.26 → 38–42 %).

* **D5 (window on the simulator's true progress): 29.0 % vs 15.6 %**, on the 6 aligned tasks **41 % vs 15 %**
  (BPP 81 % on the same 6). Gains are largest exactly where j ran furthest ahead (cream cheese → cabinet 0 → 58,
  bowl → cabinet 8 → 50). It does not close the gap to BPP.
* **D3 (uniform window, τ = 1e6): 2.0 %**; τ = 2: 10.6 %. Removing / softening the gating hurts.
* **D6 shift +1: 0.0 %**; shift −1: 13.8 % (≈ clean). The head does use the window (moving it forward kills every
  task); a −1 shift is too small to undo a j that is typically 2–4 keys ahead.
* **D2 (10 TRAINING chains, same first steps as the held-out ones): 8.8 %** — lower than the held-out 15.6 %; j is
  ahead there too (ahead 0.78). The failure is not specific to held-out compositions.
* **D2b (2 ep, with traces): 24.8 %** (E1 had 23.6 % / 23.4 %), abs_err 1.13 vs 2.12 at 7 ep.

None of the three pre-thought outcomes of §N matches cleanly: (i) assumed j lags on test only — j is ahead and it
fails on training tasks as well; (ii) assumed j is fine — it is not; (iii) assumed the uniform window recovers — it
drops to 2 %. The executor makes no method change; numbers below for the method decision.

## 2. Success (seed 2, 500 ep each)

| condition | success % | 95 % CI |
|---|---|---|
| BPP R1 | 81.4 | 78.2–84.4 |
| S8 7 ep clean (E2, eval code v8b) | 15.4 | 13.0–17.8 |
| D1 S8 7 ep clean + traces | 15.6 | 13.2–18.2 |
| **D5** oracle progress | **29.0** | 25.6–32.4 |
| **D3** window τ 1e6 (uniform) | **2.0** | 1.0–3.2 |
| D3′ window τ 2 | 10.6 | 8.2–13.0 |
| D6 window shift +1 | 0.0 | 0.0–0.0 |
| D6′ window shift −1 | 13.8 | 11.6–16.2 |
| D2b S8 2 ep clean + traces | 24.8 | 21.8–28.0 |
| D2 S8 7 ep, 10 training chains (`--split train`) | 8.8 | 6.6–11.0 |

D1 reproduces the v8b clean eval (15.6 vs 15.4), so eval code d9679a2 does not change S8 behaviour.

### Per task (held-out, %)

| task | BPP | S8 7ep | D1 | D5 | D3 τ1e6 | D3′ τ2 | D6 +1 | D6′ −1 | D2b 2ep |
|---|---|---|---|---|---|---|---|---|---|
| open middle drawer → cream cheese on stove ᵐ | 86 | 0 | 0 | 0 | 0 | 2 | 0 | 4 | 0 |
| open top drawer → wine bottle on cabinet ᵐ | 98 | 0 | 0 | 4 | 0 | 0 | 0 | 4 | 4 |
| push plate to stove front → bowl on plate ᵐ | 44 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 |
| bowl on plate → cream cheese in bowl | 74 | 0 | 0 | 8 | 2 | 0 | 0 | 0 | 14 |
| bowl on cabinet → cream cheese on plate | 80 | 8 | 8 | 50 | 2 | 8 | 0 | 6 | 30 |
| cream cheese on plate → bowl on cream cheese | 80 | 2 | 2 | 28 | 0 | 4 | 0 | 4 | 26 |
| cream cheese on cabinet → wine bottle in bowl | 86 | 0 | 0 | 58 | 0 | 0 | 0 | 0 | 24 |
| wine bottle in front of stove → bowl on stove | 98 | 30 | 38 | 52 | 2 | 24 | 0 | 30 | 32 |
| wine bottle on rack → bowl on cabinet | 70 | 40 | 42 | 50 | 14 | 28 | 0 | 18 | 28 |
| turn on stove → bowl on stove ᵐ | 98 | 74 | 66 | 40 | 0 | 40 | 0 | 72 | 88 |

ᵐ = key/stage mismatch (S8 has no rule key for open / push / turn-on, so #non-FINAL keys ≠ #stages). **Caveat for
D5 on these 4 tasks:** the oracle feeds the number of achieved *stages* as j, which on a mismatch task is offset by one
from the key index (after "turn on" the oracle says 1 = the place key, while the pending key is the grasp). D5 on
ᵐ tasks is therefore not a clean test (turn-on-stove drops 66 → 40); read D5 on the 6 aligned tasks.

### D2 per task (training chains, %)

| task | % |
|---|---|
| open middle drawer → cream cheese in front of stove | 0 |
| open top drawer → bowl in front of stove | 6 |
| push plate to stove front → bowl on cream cheese | 0 |
| bowl on plate → cream cheese in front of stove | 0 |
| bowl on cabinet → cream cheese in front of stove | 8 |
| cream cheese on plate → bowl in front of stove | 0 |
| cream cheese on cabinet → bowl in front of stove | 0 |
| wine bottle in front of stove → bowl on plate | 22 |
| wine bottle on rack → bowl in front of stove | 18 |
| turn on stove → bowl in front of stove | 34 |

Selection rule (fixed before running): for each held-out first step, the alphabetically first training chain
(`libero_goal_chain_selected_inverse_view`) with the same first step; prompts = training-role demos.

## 3. Progress diagnosis (`tools/ksp7/checks/k8_progress_diag.py`)

Compared = trials on tasks with one key per stage (6 held-out tasks = 300 trials; mismatch = 200). abs_err / lag /
ahead over calls with the task unfinished; stuck_share = share of trials where the true progress passed a boundary
and round(j) never followed; boundary b: never-share / median latency (steps).

| run | compared / mismatch | abs_err | lag | ahead | stuck (success) | stuck (failure) | b1 | b2 | b3 | b4 |
|---|---|---|---|---|---|---|---|---|---|---|
| D1 clean 7ep | 300/200 | 2.115 | 0.018 | 0.719 | 0.511 | 0.004 | 0.00/0 | 0.00/0 | 0.06/0 | 0.52/0 |
| D2b clean 2ep | 300/200 | 1.133 | 0.028 | 0.461 | 0.416 | 0.004 | 0.00/0 | 0.00/0 | 0.02/0 | 0.42/0 |
| D5 oracle | 300/200 | 0.830 | 0.044 | 0.424 | 0.374 | 0.006 | 0.00/0 | 0.00/0 | 0.09/0 | 0.38/0 |
| D3 τ 1e6 | 300/200 | 2.177 | 0.003 | 0.812 | 0.300 | 0.003 | 0.00/0 | 0.00/0 | 0.04/0 | 0.30/0 |
| D3′ τ 2 | 300/200 | 1.959 | 0.020 | 0.716 | 0.469 | 0.000 | 0.00/0 | 0.00/0 | 0.08/0 | 0.48/0 |
| D6 +1 | 300/200 | 2.357 | 0.001 | 0.864 | n/a | 0.000 | 0.00/0 | 0.00/0 | 0.00/0 | – |
| D6′ −1 | 300/200 | 1.764 | 0.024 | 0.676 | 0.724 | 0.007 | 0.00/0 | 0.00/0 | 0.08/0 | 0.72/0 |
| D2 train10 | 295/205 | 2.358 | 0.012 | 0.776 | 0.826 | 0.007 | 0.00/0 | 0.00/0 | 0.15/0 | 0.83/0 |

* Boundary latencies are 0 and failure-trial stuck_share ≈ 0 because round(j) is already past each boundary when the
  world reaches it. The b4 "never" / success stuck_share values are an artefact: the episode ends on success at the
  last boundary, so no later call exists (they are not stalls).
* In D5 the logged `ksp8_progress` is evidently still the model's own j (it differs from the oracle in 50 % of calls; the window uses the oracle), so its abs_err row
  describes the model's prediction along the oracle-driven trajectories.
* key_stage_mismatch tasks (held-out): open middle drawer → cream cheese on stove, open top drawer → wine bottle on
  cabinet, push plate → bowl on plate, turn on stove → bowl on stove (+ 5 of the D2 training chains).

Distribution of round(j) − true (share of calls, 6 aligned held-out tasks; extra script `k7/k8diag/kt.py`):

| run | −2 | −1 | 0 | +1 | +2 | +3 | +4 | mean j, first 3 calls | mean j while true = 0 |
|---|---|---|---|---|---|---|---|---|---|
| D1 7 ep | 0.004 | 0.013 | 0.237 | 0.076 | 0.196 | 0.180 | 0.293 | 0.90 | 2.17 |
| D2b 2 ep | 0.010 | 0.017 | 0.475 | 0.099 | 0.214 | 0.073 | 0.112 | 0.04 | 1.09 |
| D5 oracle (model j logged) | 0.010 | 0.031 | 0.505 | 0.185 | 0.181 | 0.052 | 0.035 | 0.88 | 1.29 |

Per aligned task, 7 ep: abs_err 2.75 / 2.85 / 1.45 / 3.21 / 1.17 / 1.26 ↔ success 0 / 8 / 2 / 0 / 38 / 42 %
(bowl→plate→cheese, bowl→cabinet→cheese, cheese→plate→bowl, cheese→cabinet→wine, wine→stove front→bowl, wine→rack→bowl).

## 4. Failure taxonomy (`eval_analyze taxonomy`, primary label, 500 ep each)

| condition | failures | primary |
|---|---|---|
| S8 7 ep clean (E2) | 423 | step_transition 284, stall_timeout 55, other 31, grasp_failure 18, knocked 13, place_inaccuracy 12, wrong_object 7, wrong_place 3 |
| D1 clean | 422 | step_transition 275, stall_timeout 53, other 35, grasp_failure 23, knocked 12, place_inaccuracy 12, wrong_object 9, wrong_place 3 |
| D5 oracle | 355 | step_transition 186, place_inaccuracy 66, wrong_object 47, other 34, grasp_failure 12, wrong_place 5, stall_timeout 3, knocked 2 |
| D3 τ 1e6 | 490 | step_transition 311, other 65, stall_timeout 30, wrong_object 23, grasp_failure 21, place_inaccuracy 18, wrong_place 14, knocked 8 |
| D3′ τ 2 | 447 | step_transition 339, other 30, place_inaccuracy 20, grasp_failure 17, stall_timeout 15, wrong_object 12, knocked 8, wrong_place 6 |
| D6 +1 | 500 | stall_timeout 176, step_transition 120, other 87, wrong_object 37, wrong_place 36, knocked 22, place_inaccuracy 21, grasp_failure 1 |
| D6′ −1 | 431 | step_transition 291, grasp_failure 52, other 21, place_inaccuracy 19, wrong_place 19, wrong_object 15, stall_timeout 13, knocked 1 |
| D2b 2 ep clean | 376 | step_transition 213, place_inaccuracy 57, other 34, grasp_failure 25, wrong_object 14, knocked 13, wrong_place 13, stall_timeout 7 |
| D2 train10 | 456 | step_transition 273, stall_timeout 82, other 32, place_inaccuracy 30, grasp_failure 18, wrong_object 11, knocked 8, wrong_place 2 |

With the oracle window, stall_timeout nearly disappears (53 → 3) and wrong_object appears (9 → 47); pushing the
window ahead (+1) turns failures into stalls (176). Both fit "a window on a later key than the pending one ⇒ the
policy acts as if the current object is done".

## 5. E2 Chain 7-ep l_diff / BPP R1 ratio (§K.1 iii)

Rank-0 `ksp7_train_log` (logged every 50 steps; ≈ 9 points per window) vs BPP R1 `observed_loss` (all ranks), same
global-step window = last 10 % before each half-epoch mark (4354 steps / epoch, ws6).

| epoch | 0.5 | 1.0 | 1.5 | 2.0 | 2.5 | 3.0 | 3.5 | 4.0 | 4.5 | 5.0 | 5.5 | 6.0 | 6.5 | 7.0 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S8 l_diff | .0363 | .0260 | .0225 | .0215 | .0193 | .0192 | .0188 | .0179 | .0176 | .0155 | .0151 | .0154 | .0149 | .0148 |
| BPP | .0302 | .0224 | .0209 | .0196 | .0177 | .0171 | .0166 | .0158 | .0144 | .0146 | .0137 | .0134 | .0129 | .0136 |
| ratio | 1.20 | 1.16 | 1.08 | 1.10 | 1.09 | 1.13 | 1.13 | 1.14 | 1.22 | 1.06 | 1.10 | 1.15 | 1.15 | 1.09 |

The ratio does not keep falling below 1.08× (§K.1 iii): it stays in 1.06–1.22× from epoch 1.5 on.

## 6. Other S8 7-ep E3 rows already finished (before §N deferred them; eval code 4dedc3d, seed 2)

| condition | success % |
|---|---|
| clean (v8b) | 15.4 |
| pause_long | 14.6 |
| speed_0.5 | 3.8 |
| mixed | 12.2 |
| retry | 16.2 |
| P2 8 cm | 5.6 |
| P3 | 3.6 |
| P4 | 0.8 |

Stopped and removed (deferred by §N): P3 / P4 `--v8-history`, natural_mess; the planned v8d clean re-check was not run (D1 covers it).

## 7. Deviations / open questions

1. D5 on the 4 key/stage-mismatch tasks feeds stage counts as key indices (see §2 caveat) — a D5 variant that maps
   the oracle stage count to the key index would be needed for those tasks (not implemented; executor did not change code).
2. D2 uses one training chain per held-out first step (rule above); training-role prompts, 50 inits.
3. Seed 3 was not run for the diagnosis (PI: single seed for now).
4. Still open: the S82 smoke (held until the v8.2 step-2 Combination issue is decided), Chain step 2 on a52792f
   (runs automatically when the Chain sidecar finishes).
