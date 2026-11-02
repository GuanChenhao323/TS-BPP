# K16: matcher generalisation probe on the eval distribution (executor, 2026-11-01)

Runbook 1164a42 (Fable 00:30 PDT). Milestones are appended below as they happen.

## 0. Setup (07:26 UTC)

**One change from the runbook: an online probe instead of `--dump-frames` + offline recompute. Same quantities, computed by the policy's own code on the policy's own inputs.**
- Recomputing X offline from dumped frames would mean rebuilding the compiled prompt side: key-frame tokens, footprints and candidate points of the prompt demo, for every trial.
- The probe instead taps the two tensors the variants need, at the moment the policy computes them.
- **EXEC-FIX `--corr-probe`** in `tools/ksp/eval_run.py` (`BPP_cvpr_k16`; analysis only, the policy's outputs are unchanged). It wraps, on the instances:
  - `ksp11_slow.corr.keys`: also keeps the prompt keys' **frozen** unit tokens `normalize(X_key)`, i.e. what `corr frozen` uses (no adapter).
  - `ksp11_slow.corr.correspond`: also computes **q_frozen** = `dual_softmax_q(normalize(X_cur), those keys, the same omega, tau)`. So the frozen path has the same backbone, crop, footprint ω (soft, α 8) and τ 0.05.
  - `encoder._servo14_geometry`: after the policy's own geometry, for the active agentview candidate a, it computes the point for each of {learned_aux q (shipped), q_frozen} × {soft, hard, local5, prior5}.
    - Points come from `encoder._servo14_points(…, exact_soft=False)`.
    - Each is back-projected with `encoder._servo14_dir`: the policy's `corr_to_px` + `backproject_plane` onto P_a's plane with the 1.5 m rule, i.e. `servo_z_at event`, `corr_camera`.
  - Logs one jsonl line per call (`<task_dir>/corr_probe.jsonl`) with, per env row:
    - active, valid, closed, ee, P_a, the shipped X;
    - every variant's X xy;
    - kappa_a (learned / frozen);
    - the hard point's corr coordinates, for the wrong-mode test against the object's projected pixel.
  - `engine.run_batch` is wrapped to log each batch's init indices (row b = the b-th trial).
  - Any probe exception is printed as a WARNING and never breaks a rollout.
- **Check that the probe is the policy's computation:** learned_aux + soft must equal the shipped X (`ksp11_servo_target` in the npz) per call, and reproduce §5g's 4.9 / 9.0 / 8.5 cm.
- **Cells** (`k7/k11/f16_k16.sh`):
  - A = `k16F_v15` ep-2 EMA, `--corr-probe`, the 5 tasks of F15 §6b × 10 inits × {clean, 8 cm ind, 8 cm rel}, n_envs 10.
  - First a 2-trial smoke on GPU 3, right after the n_envs-1 jobs.
  - The 3 cells run after the 7-ep oracle cells (priority) on GPUs 0–2, one process each. GPUs 4–7 are untouched.
- **Offline**: median |X − obj_now|_xy (body position; ≈ 2 cm semantic-point caveat) over far (`dist` > 0.10 m) / near rows per scene and variant; κ_a; the wrong-mode fraction; the K15 train-row reference (2.7 cm, 1.2 %).

## 1. Smoke (08:06–08:10 UTC, GPU 3, clean, turn on stove → bowl on stove, 2 trials): the probe is the policy's own computation

- 0 probe warnings, 2 / 2 successes.
- 46 probe lines for 46 encoder calls; per trial the call count equals the npz `ksp11_t` length (23 / 23).
- **Check:** the shipped X logged by the probe equals the trace's `ksp11_servo_target` to **5e-6 m** on every call. The probe's `learned_soft` equals the shipped X **exactly** on every valid row (servo_point soft). The recomputation path is the policy's.
- Camera / corr settings logged once:
  - crop box (212, 6), `corr_camera_size` 256, `corr_model_px` 224, `corr_input` 224;
  - τ 0.05, α 8, ω soft, mode `learned_aux`, `servo_point` soft;
  - corr grid 14 × 14.
- A first look at one call (not a result): κ_a learned 0.008 vs frozen 0.064, and the frozen point lands in a different place than the learned one. The numbers come from the 3 cells.
- Analysis script `k7/k11/k16/k16_an.py`, tested on the smoke files. It gives, per scene × variant: the median |X − obj_now| over far / near / all rows, κ_a, and the wrong-mode fraction (hard point > 2 patch spans of the 14-grid from the target's projected pixel, using the logged `corr_camera`). It reports both the first-close-at-target subset (as F15 §5g) and all trials.
- The 3 cells start after the 7-ep oracle cells (≈ 09:30 UTC).

## 2. Results (3 cells done 2026-11-01 12:08 UTC; posted late)

Success: clean 68 %, ind 8 cm 16 %, rel 8 cm 32 % (5 tasks × 10). The probe's shipped X = trace to 5e-6 m in all 150 trials (`k7/k11/k16/k16_an.json`).

**Overall** (first close at the target, as §5g; median over episodes of the per-episode median |X − obj_now|_xy, m):

| variant | clean | ind 8 cm | rel 8 cm |
|---|---|---|---|
| **learned_aux soft (shipped)** | 0.140 | 0.123 | 0.111 |
| learned hard / local5 / prior5 | 0.145 / 0.145 / 0.145 | 0.105 / 0.113 / 0.129 | 0.105 / 0.108 / 0.119 |
| frozen soft / hard / local5 / prior5 | 0.046 / 0.060 / 0.041 / 0.038 | 0.098 / 0.102 / 0.089 / 0.084 | 0.097 / 0.111 / 0.119 / 0.095 |
| κ_a learned / frozen | 0.016 / 0.097 | 0.013 / 0.052 | 0.016 / 0.052 |
| wrong-mode learned / frozen | **0.03** / 0.22 | **0.01** / 0.43 | **0.03** / 0.48 |

**These 5 tasks are not representative, and the error is object-specific.** Per target object on the full 10-task A cells (`f16_geom.json`, shipped X):

| target (task) | clean | 8 cm ind | 8 cm rel |
|---|---|---|---|
| cream cheese (3 tasks) | 0.022–0.030 | 0.027–0.033 | 0.025–0.056 |
| bowl (2–3 tasks) | 0.029–0.071 | 0.033–0.085 | 0.041–0.098 |
| **wine bottle (3 tasks: top drawer → bottle, bottle in front of stove, bottle on rack)** | **0.148–0.161** | **0.129–0.160** | **0.127–0.156** |

- **The matcher error does not grow with relocation within an object.**
  - Cream cheese: 2–3 cm in clean, 3 cm at 8 cm ind, near the train rows' 2.7 cm.
  - Wine bottle: 15 cm in clean and the same at 8 cm.
- §5g's "4.9 → 9.0 cm with relocation" is a composition effect. The first-close-at-target subset holds a different object mix in each cell: the wine-bottle trials make up more of it under relocation.
- 3 of K16's 5 tasks are wine-bottle tasks, which is why the overall numbers above are high.

**Per object in K16** (first close at target):

| variant | bowl clean / ind / rel (n 10 / 6 / 11) | wine bottle clean / ind / rel (n 29 / 27 / 27) |
|---|---|---|
| learned soft (shipped) | **0.034 / 0.029 / 0.060** | 0.159 / 0.133 / 0.138 |
| learned hard | 0.044 / 0.069 / 0.041 | 0.153 / 0.124 / 0.126 |
| learned prior5 | 0.037 / 0.097 / 0.052 | 0.154 / 0.129 / 0.130 |
| frozen soft | 0.043 / 0.204 / 0.099 | 0.052 / 0.080 / 0.096 |
| frozen prior5 | 0.041 / 0.196 / 0.112 | **0.038 / 0.083 / 0.093** |
| wrong-mode learned / frozen | 0.10 / 0.17 · 0.00 / 0.60 · 0.09 / 0.50 | 0.00 / 0.24 · 0.02 / 0.39 · 0.01 / 0.47 |

**Reading (executor).**
1. **Wine bottle: the learned matcher finds the bottle in the image but the back-projected X is 13–16 cm off.**
   - The wrong-mode fraction is 0–2 %: the hard point is within 2 patches of the bottle's projected body pixel.
   - So this is a **geometry problem, not a matching problem.** The bottle is tall. The matched patch sits high on the bottle, while P_a's plane is the prompt's grasp height. A point high on a tall object, back-projected onto a plane at another height, lands far away in xy.
   - The frozen path's points sit lower or differently on the bottle and happen to land closer (4–10 cm), but with 24–47 % wrong-mode.
   - This needs a per-object height check (the patch's 3-D point vs P_a z). It is a candidate bug in the `servo_z_at event` back-projection for tall objects. Not method code I touch; flagged for you.
2. **Non-tall objects:** learned_aux soft gives ≈ 3 cm in clean and 3–6 cm at 8 cm (bowl), and cream cheese is 2–3 cm on the full cells. This is the train-row level, and it does **not** degrade with relocation.
   - frozen is worse (bowl 4–20 cm, wrong-mode 17–60 %).
   - hard / local5 / prior5 do not beat soft.
3. By your rule, on non-tall objects the shipped variant is at ≈ 3 cm, so the correspondence transfers. The large overall error is the tall-object back-projection, not the matcher.
   - Caveat: K16's bowl n is small (6–11 trials).
   - The per-object table from the 10-task cells (cream cheese, bowl, wine bottle) is the more robust evidence.

## 3. 30ad6bf item 4: tall-object height check (offline, the K16 jsonl; `k7/k11/k16/k16_tall.py` → `k16_tall.json`)

Per call (valid, before the first close, target = the stage-1 pick target):
- the learned **hard** point m → pixel (`spatial.corr_to_px` with the logged camera / crop);
- back-projected (`keyframes.backproject_np`) onto Z = P_a z and onto Z = the target body's z from the npz;
- also: the pixel row of the hard patch vs the projected rows of the body position and of its base (table height).

Episode medians, all trials. The Z = P_a z back-projection equals the probe's `learned_hard` X exactly (check 0.0).

| target / cell | P_a z − body z | **err at P_a z** | **err at body z** | patch row − body-position row (px, 256 frame) |
|---|---|---|---|---|
| wine bottle, clean | **+0.101 m** | **0.153** | **0.036** | +5.3 |
| wine bottle, 8 cm ind | +0.101 | 0.125 | 0.036 | −1.5 |
| wine bottle, 8 cm rel | +0.101 | 0.121 | 0.035 | −1.2 |
| bowl, clean | +0.030 | 0.050 | 0.082 | −9.8 |
| bowl, 8 cm ind | +0.026 | 0.069 | 0.072 | −5.0 |
| bowl, 8 cm rel | +0.028 | 0.052 | 0.072 | −8.8 |

**Confirmed quantitatively, with one correction to my K16 §2 wording.**
- The wine bottle's body position is at its **base**: body z ≈ the table, `body_z − table_z` 0.000.
- The matched hard patch sits within 1–5 px of the base's projected row, i.e. **low** on the bottle, not high.
- P_a's plane is the prompt's grasp height, **10.1 cm above** that.
- Back-projecting a near-base pixel onto a plane 10 cm higher moves it ≈ 12–15 cm in xy along the viewing ray. At the body's own height the same pixel lands **3.5–3.6 cm** from the bottle: your expected ≈ 3 cm, and the cream-cheese / bowl level.
- **So the error is the plane height, not the match.** `servo_z_at event` uses the prompt's grasp-event ee height as the target plane. For a tall object grasped high (the bottle neck), the matched patch (the bottle's visible body near its base) lies far below that plane.
- Sizing the fix: back-projecting at the matched surface's own height (or at the object's base height and then lifting) would bring wine-bottle X from ≈ 13 cm to ≈ 3.5 cm.
- For the bowl (P_a 3 cm above its body z) the plane offset is small, and the body-z variant is slightly worse (7–8 vs 5–7 cm). So a fixed "body height" rule is not universally better; the plane should be the matched surface's height.
- Method side; nothing changed here.
