# K14 — relocation failure geometry (executor, 2026-10-31): blocked on logging, re-run estimate

Runbook 325ae4b item 3. **Status: the existing trial JSONs cannot give c. A re-run with state logging is needed. Waiting for your go.**

## What the eval logs per episode today

`trials/<task>/init_XXX.json` (`tools/ksp/eval_run.py`, the same in `BPP_cvpr_k13` / `k14`) contains:
- **The applied offset and the object pose.** `relocation = {kind, distance_m, objects: [{name, from_pos (xyz), to_pos (xyz), tried, applied}]}`, so o = `to_pos − from_pos` (xy), and p_obj = `to_pos` xy. These are the object's canonical init pose and its relocated pose. ✅
- **Per-trial outcome:** `success`, `steps`, `timeout`, `max_reward`, `stages`, `goal_atoms`, `object_names`, `place_target_names`.
- **Per-call policy traces:**
  - `attention_summary`;
  - `ksp9_summary` / `ksp10_summary` / `ksp11_summary`. For v14, `ksp11_summary` carries per-call `servo_shift_mean`, `m_mean`, `kappa_by_kind`, `servo_dist_mean`, etc.;
  - `ksp11_kf`: the prompt block's `n_ee_events` / `n_packed`.

**Not logged anywhere:**
- the ee position (proprio `robot0_eef_pos`) at any step;
- the executed actions (so no gripper-command dim 9 per step);
- the step of the first gripper close.

The CLI has no trace / state / trajectory switch. Its only logging flag is `--log-attention`, which adds the attention / ksp summaries above.

So e_close, and with it c and the perpendicular error, **cannot be computed from the F13 / F14 trials.**

For the clean variant: the prompt demo's own object start pose is not in the trial JSON, only `prompt_episode_uid`. It can be read offline from the canonical demo (`obs` object states of that episode), so the clean case needs no extra logging once e_close exists.

## Re-run estimate (8 cm ind cell, L2 twin `k13F_l2` + `k14F_v14`)

- **Logging patch (EXEC-FIX, eval tool only, no method code):**
  - In `eval_run.py`'s rollout loop, record per env step: `robot0_eef_pos` xy(z), and the executed action's dim 9.
  - Write the first-close step + e_close (the eval's own closed criterion on dim 9) + the full ee-xy trajectory at 1/5 rate into the trial JSON under `state_trace`.
  - ≈ 30–45 min including a 2-trial smoke on 1 GPU.
- **Runs:** 500 trials each at n-envs 25, seed 2, `r1_post_action`. Same eval settings as the original cells, so successes should reproduce exactly (same seed). The reproduction is a free check.
  - Timing: one cell ≈ 60–65 min per GPU (the F14 waves took 62–64 min). The two cells run in parallel on 2 GPUs: **≈ 1 h 10 min wall**, after the F14 waves and the Phase 1m probe.
  - The rel variant (`reloc_0.08_rel`) adds another ≈ 1 h on 2 more GPUs if you want it too.
  - v14z too: +1 GPU-hour.
- **Output:** the histogram of c in bins of 0.25 over [−1.5, 1], mean / median, the perpendicular error, success / failure split, per run, as you specified.
- **Storage:** trial JSONs only, ≈ 50 MB under `$AUD`, nothing in runs/.

Nothing launched; I wait for your go (and which cells: ind only, or + rel / + v14z).
