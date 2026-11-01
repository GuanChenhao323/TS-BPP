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
