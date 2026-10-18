# tools/liberogen — physically executed redundant demos (evaluation prompts)

Brief: `docs/collaboration/experiments/LIBEROGEN_REDUNDANCY_BRIEF.md`. Worklog:
`docs/collaboration/worklog/2026-10-17_opus_ksp10.md`, section "liberogen redundancy".

| file | what |
|---|---|
| `redundant_demos.py` | `RedundancyMixin` + `make_generator_class(upstream)` = a subclass of BPP's `TaskDemonstrationGenerator` (overrides `move_to_pose`, `grasp_object`, `release_object` only), the plan sampler, and the CLI (`--pilot`, `--dry-run`, `--workers`) |
| `make_manifests.py` | converter-style manifests per type and task (mirror the held-out record; episodes role `train`) |
| `redundancy_audit.py` | steps / chunks / static fraction / path ratio vs the clean held-out demos, injections and speed factors from `plan.json`, optional Stage 0 K agreement |
| `tests/` | CPU tests (no torch / mujoco / LIBERO / h5py); with `BPP_ROOT` set, one more test checks the upstream call sites the segment tags rely on |
| `../data256/render256.py plan --files` | the 256 / mask / world render of explicit files (stage `files`) |

Types: `pause`, `hesitate`, `detour`, `speed`, `regrasp`, `mixed` (one type per demo). Seeds: demo indices start at
1000; all redundancy draws of a demo come from one `default_rng(sha256([task, demo_idx, type]))`.

**Limits to know before reading the numbers:**
- All 10 held-out Chain tasks use `actions_from`. The first sub-task is replayed from a base `libero_goal` teleop demo
  (`demo_{demo_idx % 50}`), so redundancy is only injected in the scripted second sub-task (grasp + place). The plan
  stores `prefix_steps`.
  **Prefix redundancy (follow-up, default on; `--prefix-redundancy off` disables):** `pause`, `speed` and `mixed` also warp
  the replayed teleop prefix (subclass override of `copy_actions_from_hdf5`, upstream untouched): 1–2 holds (n ∈ {20, 40,
  60, 80}) outside the last 10 % of the prefix and one speed factor f ∈ {0.6, 1.0, 1.5} (`resample_speed`: per run of
  constant gripper command, summed delta preserved, flips never interpolated). A warped prefix that does not satisfy the
  prefix stages fails the demo (`prefix_ok=false`; per task `prefix_failures`). `hesitate` / `detour` / `regrasp` never
  touch the prefix (open-loop replay cannot react). plan.json records `prefix` (f, holds, executed steps, saturated rows).
- The initial state of each demo is the one in that teleop demo, not `env.seed(demo_idx)`. It therefore matches the
  initial state of some existing held-out demo. It never matches the rollout initial states, which come from
  `init_files`.

## Executor commands (server)

```bash
source /data/guanchenhao/ts_bpp/k7/env.sh                    # BPP_ROOT, PY, RUNS, DATA (= .../data/canonical), AUD
export CODE=<worktree at cvpr27-v10 >= the liberogen commits>
export PYTHONPATH=$CODE/implementation:$CODE/tools:$BPP_ROOT
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export DATA256=/data/guanchenhao/ts_bpp/data/canonical_256
CHAIN_TEST_GLOB="$DATA/libero_gen_goal_chain_hdf5/demonstration_data/libero_goal_chain_selected_view/*.manifest.json"
LIBERO_DATASETS=<dir holding libero_goal/<task>_demo.hdf5 (base LIBERO teleop; the actions_from prefix replays it)>
S0_CHAIN=$RUNS/k9_s0v92c_chain/checkpoints/latest.ckpt

# 0. tests + preflight (the generator also refuses to start without the teleop file)
cd $CODE && BPP_ROOT=$BPP_ROOT $PY -m pytest -q tools/liberogen/tests      # expect all passed (0 skipped on the server: h5py, BPP and BPP_ROOT present)
ls $LIBERO_DATASETS/libero_goal | head -3

# ---------- run the steps below twice: first PILOT (GEN=..._pilot, step 1a), then FULL (GEN=..., step 1b) ----------
GEN=/data/guanchenhao/ts_bpp/data/canonical_redundant_pilot          # FULL: /data/guanchenhao/ts_bpp/data/canonical_redundant
GEN256=${GEN/canonical_redundant/canonical_256_redundant}

# 1a. PILOT: 1 held-out task x 2 demos x 6 types (prints every demo's plan, injections and step counts)
$PY $CODE/tools/liberogen/redundant_demos.py --bpp-root $BPP_ROOT --libero-datasets $LIBERO_DATASETS \
    --tasks "$CHAIN_TEST_GLOB" --run-dir $GEN --pilot --egl-devices <g> 2>&1 | tee $GEN.log
#     check: OUT/<type>/datasets/libero_goal_chain_selected_view/<task>_demo.hdf5 for all 6 types, plans/*.json,
#     success / attempts per type in the last lines; any "ambiguous move_to_pose" line = report.
# 1b. FULL: 10 tasks x 6 types x 10 demos (60 jobs; regrasp may end with fewer, recorded as complete=false)
$PY $CODE/tools/liberogen/redundant_demos.py --bpp-root $BPP_ROOT --libero-datasets $LIBERO_DATASETS \
    --tasks "$CHAIN_TEST_GLOB" --run-dir $GEN --n-per-type 10 --workers 6 --egl-devices 0 1 2 3 4 5 2>&1 | tee $GEN.log

# 2. render 256 + robot masks, then the robot-invisible world view (same job list, stage files)
$PY $CODE/tools/data256/render256.py plan --out-root $GEN256 --files "$GEN/*/datasets/*/*_demo.hdf5" --files-root $GEN
for g in 0 1 2 3 4 5; do MUJOCO_EGL_DEVICE_ID=$g $PY $CODE/tools/data256/render256.py worker --stage files \
    --out-root $GEN256 --bpp-root $BPP_ROOT > $GEN256.render_$g.log 2>&1 & done; wait
$PY $CODE/tools/data256/render256.py status --stage files --out-root $GEN256           # failures 0
for g in 0 1 2 3 4 5; do MUJOCO_EGL_DEVICE_ID=$g $PY $CODE/tools/data256/render256.py worker --stage files \
    --robot-invisible --out-root $GEN256 --bpp-root $BPP_ROOT > $GEN256.world_$g.log 2>&1 & done; wait
$PY $CODE/tools/data256/render256.py status --stage files --robot-invisible --out-root $GEN256   # leak_demos 0

# 3. manifests (one per type and task: $GEN/<type>/manifests/<task>_demo.manifest.json)
$PY $CODE/tools/liberogen/make_manifests.py --gen-root $GEN --clean-manifests "$CHAIN_TEST_GLOB"

# 4. audit (-> $GEN/audit.md, audit.json); the Stage 0 part needs one GPU
$PY $CODE/tools/liberogen/redundancy_audit.py --gen-root $GEN --clean-manifests "$CHAIN_TEST_GLOB" \
    --stage0-checkpoint $S0_CHAIN --bpp-root $BPP_ROOT --image-root-redundant $GEN=$GEN256 \
    --image-root-clean $DATA=$DATA256 --device cuda:<g>

# 5. eval smoke: BPP R1@256 with the pause manifest as the prompt pool (one task, 2 inits). Use one eval_run call per
#    type (its records must share one demonstration_data root); --split train = prompt role train.
$PY $CODE/tools/ksp/eval_run.py <BPP R1@256 Chain epoch_0002_ema.ckpt with the policy kind / checkpoint flags used in K9 P2d> \
    --bpp-root $BPP_ROOT --split train --manifest $GEN/pause/manifests/<one task>_demo.manifest.json --n-inits 2 \
    --seed 2 --image-root $GEN=$GEN256 --gpu <g> --out $AUD/liberogen_pilot/eval_smoke_pause
#    check: 2 trials, prompt_episode_uid starts with liberogen_redundant/pause::, prompt length = the redundant demo's.
```

After the pilot: report `$GEN/audit.md`, the per-type success / attempts, and the smoke result. Then stop for Fable,
and run FULL only after that.
