# KSP evaluation and diagnostic tooling (`implementation/ksp/eval`, `tools/ksp/eval_*.py`)

Diagnostics E0.1–E0.5 on the author BPP checkpoints, plus the final KSP evaluations of design v4 §e–f (R-D curves,
out-of-range rhythm, recovery and re-localization, prompt surgery, event recall / MI). Nothing here trains or
changes a model; the native BPP runner, prompt dataset and model code are reused unchanged.

## Files

| file | runs where | what it does |
|---|---|---|
| `eval/prompt_transforms.py` | anywhere (numpy) | Raw prompt demo (full-rate 10-d actions + frame accessor) → BPP chunked prompt (`ChunkedPrompt`: obs frame per 1 Hz chunk, actions `(n,20,10)`, zero-padded last chunk exactly like `PromptActionChunker(pad_end_prompt_actions='zeros')`). Transforms: `identity`; `speed_{0.25,0.5,2,4}`; `piecewise_in` (2–5 segments, LogUniform 0.5–2.5) / `piecewise_out` (6–8 segments, 0.25–4); `pause_short` (2 × 1.5 s) / `pause_long` (2 × U(5,8) s) at transit steps; `delete_transit` / `delete_event` (equal counts k = min(round(0.3n), #event, #transit), event chunks = oracle events ±1 chunk; deleted chunks removed and the rest re-indexed = a shorter prompt); `keep` (fraction K of chunks by `uniform` / `random` / `gripper_event` / `bpp_attention`, applied by deletion for BPP or as a keep mask for KSP `set_keep_override`); `swap_transit` / `swap_keys` (surgery between two same-task demos; key chunks from oracle events or supplied masks, groups aligned by order, equal group counts required). Warping uses the shared `ksp.data.timewarp`. Deterministic given `transform_seed(seed, task_uid, episode_uid)`; every transform records its metadata (warp spec, kept/deleted chunks, output→source chunk map, surgery roles). |
| `eval/oracle_events.py` | anywhere; `replay_demo_oracle` server | Gripper close/open events (width zig-zag hysteresis, onset step; command-channel events with dwell), debounced BDDL predicate changes, contact onsets, ordered execution-stage achievement / next-unsatisfied stage / stage completion steps / stage chunk segments, events → 1 Hz chunks with ±1 tolerance, event recall/precision of a keep mask (±1 chunk ≡ ±1 s), MI(keep; event proximity) vs MI(keep; chunk index) (plug-in + Miller–Madow, within-prompt permutation null). `replay_demo_oracle` restores saved MuJoCo states of a canonical demo (no actions executed) and evaluates goal atoms / stage predicates / gripper contact per frame. |
| `eval/libero_state.py` | duck-typed (server for real use) | LIBERO state access: execution steps from `task_metadata.yaml`, goal atoms, stage predicates (grasp = `_check_grasp`, place = On or In, touch = gripper contact, others = `_eval_predicate`), object/site poses, free-joint teleport, articulation set/close values, stove off value, collision listing, and the per-step `ProbeSpec.probe` (EEF pose, gripper qpos, all movable object poses, grasped/contact flags, stage values, goal atoms, alternative (wrong-task) goal atoms, place-target positions, articulated joints). |
| `eval/perturbations.py` | trigger logic anywhere; `SimOps` server | P1 grasp slip (target grasped 6 consecutive steps = 0.3 s → gripper forced open 10 steps), P2 target displacement (EEF within 8 cm of the ungrasped pick object → object moved 4 cm, or U(3,8) cm with `distance_range_m=[0.03,0.08]`, first collision-free in-bounds direction), P3 drop during transport (grasped and lifted ≥ 5 cm → teleported to a free table spot at rest height + gripper forced open), P4 effect reversal (first persistent stage stable 1 s and EEF > 10 cm away or a later stage started → drawer re-closed / stove turned off / placed object returned to its initial pose). Fires once; records trigger step, details, stage values before/after, next unsatisfied stage. |
| `eval/attention.py` | anywhere | Reduces `prompt_with_obs_transfomer_attention_weights` (last layer, mean over heads and the 10 query rows) to per-chunk mass + sink mass; KSP column→chunk map (`ksp_memory_chunk_index`) and K-way readout (`ksp_readout_q`) mapping; per-call summaries; BPP-attention top-K scores. |
| `eval/stats.py` | anywhere | Stratified bootstrap CIs, paired bootstrap differences (pairs = task, init, prompt episode), unpaired differences, Spearman, slopes. |
| `eval/analysis.py` | anywhere | Failure taxonomy (E0.1), attention statistics + index-vs-content verdict (E0.4), RSR / time-to-recovery / re-localization accuracy / wrong-subgoal rate (E0.3, final recovery), paired comparisons (E0.2), rate-distortion table, prompt-surgery behaviour change / key-following, wrong-task statistics (E0.5). Reads `trials/` of one run or of `<run>/<shard>/trials`. |
| `eval/libero_rollout.py` | server | Instrumented `ControlEnvForRunner` subclass (probe + perturbation hook) injected by temporarily replacing `libero_image_runner.create_env` while the native `LiberoImageRunner` builds its AsyncVectorEnv; `PromptSource` (native prompt slots via `LiberoReplayImageDataset(only_prompt)` over a `tsbpp` `Hdf5ReplayView`, raw full-rate actions/frames, identity-prompt verification against the native dataset item); `RolloutEngine.run_batch` = the native `run()` loop + attention capture; policy loading (author: `author_model_config` restoration of `evaluate_author_bpp.py`; KSP: `cfg.model`, `state_dicts['ema_model']` if present). |
| `tools/ksp/eval_run.py` | server | The evaluation CLI (below). |
| `tools/ksp/eval_oracle_prompts.py` | server (`--no-sim`: anywhere with h5py) | Oracle events JSON for prompt demos. |
| `tools/ksp/eval_attention_scores.py` | server (GPU, no simulator) | Offline BPP-attention top-K scores (prompt e, queries = frames of the other same-task demos). |
| `tools/ksp/eval_analyze.py` | anywhere | `summary`, `compare`, `taxonomy`, `attention`, `recovery`, `rd`, `surgery`, `wrong-task`, `mi`, `attention-scores`. |

Tests (sandbox, no torch): `implementation/ksp/tests/test_eval_*.py`
```
cd implementation && PYTHONPATH=.:../tools python3 <minitest.py> ksp.tests.test_eval_prompt_transforms \
  ksp.tests.test_eval_oracle_events ksp.tests.test_eval_stats_attention ksp.tests.test_eval_perturbations \
  ksp.tests.test_eval_analysis ksp.tests.test_eval_libero_state ksp.tests.test_eval_pipeline
```
(they also run under pytest). `test_eval_libero_state.test_server_instrumented_env_class` checks the env subclass
when BPP/LIBERO are importable and prints SKIP otherwise.

## Protocol implemented by `eval_run.py`

* Trials: tasks × `--n-inits` (benchmark `init_states[0:n]`, native unseen-task runner: `env.seed(7)` →
  `reset` → `set_init_state`, 12-step open-gripper settling, horizon = checkpoint `task.env_runner.max_steps`).
* Prompt for init *i*: native slot `(i % 10) % n_prompts` of the native prompt dataset (seed 0, numeric demo order) —
  identical to the R0 reference runner with `n_envs = 10`. Before any rollout the identity prompt built from raw
  data is compared to the native dataset item for every used slot (must match to 1e-6, else abort).
* Pair key `(task_uid, init_index, prompt_episode_uid)`; transforms seeded by `(seed, task, prompt episode)`,
  perturbations by `(seed, task, init, kind)`, diffusion noise by `(seed, task, batch inits)` so paired conditions with
  identical batches start from identical noise.
* Batching: `native` (author BPP; 10 envs, one prompt per env, prompts collated/padded natively) or `by-prompt`
  (KSP default; envs of one batch share one prompt, broadcast from prompt batch 1, required for keep overrides).
* Prompt longer than the position table (`prompt_pos_emb`, 50 chunks): `--overlength skip` (default; trial recorded as
  `not_applicable`), `truncate`, or `error`. `summary.json` reports success over applicable trials and a strict rate
  counting not-applicable trials as failures.
* Per trial: `trials/<task>/init_XXX.json` (success, steps, transform record incl. output→source chunk map, prompt
  event mask and prompt oracle subset, keep event recall, perturbation record incl. next-unsatisfied sequence after
  the trigger, KSP compiled keep/log α, attention summary per policy call: argmax, argmax source chunk, sink mass,
  event-mass fraction, entropy) and `init_XXX.npz` (per control step: phase, t, EEF pose, gripper qpos, executed
  action, reward, all object poses, grasped/contact flags, stage/goal/alt-goal predicate values, place-target and
  articulated joint values, perturbation-active flag; `attn_t`, `attn_chunks (calls × n_chunks)`, `attn_sink`,
  `ksp_readout_chunks`; `first_action (16 × 10)` raw).

## Server commands

```bash
# ---- environment (paths from audit/author_*_reference_v1_20261001.launch.json; verify before use) ----
export TS=/home/guanchenhao/TS_BPP BPP=/home/guanchenhao/BPP PY=/data/guanchenhao/envs/bpp-cu128/bin/python
export PYTHONPATH=$BPP:$TS/implementation:$TS/tools HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
DATA=/data/guanchenhao/ts_bpp/data/canonical RUNS=/data/guanchenhao/ts_bpp/runs MOD=/data/guanchenhao/ts_bpp/models/author_libero_gen
CHAIN_M=$(ls $DATA/libero_gen_goal_chain_hdf5/demonstration_data/libero_goal_chain_selected_view/*.hdf5.manifest.json)
COMB_M=$(ls $DATA/libero_gen_spatial_combination_hdf5/demonstration_data/libero_spatial_selected_combinations_view/*.hdf5.manifest.json)
CHAIN_CK=$MOD/liberogen_goal_chain_behavior_prompting.ckpt;          CHAIN_SHA=f37e769c9460810be5f59b0ed77e1503c9dbbf2ed9780da85fe2760aac0ef7b4
COMB_CK=$MOD/liberogen_spatial_combination_behavior_prompting.ckpt;  COMB_SHA=74e0f841f3b86f1383adda23dab59fddee8806a4bcb5685ed7f826afb320c097
nvidia-smi   # GPUs 0-5 only, must be idle (eval_run checks with idle_gpu unless --allow-busy-gpu)

# shard SUITE NAME "GPUS" [eval_run args]: tasks round-robin over GPUs, outputs $RUNS/NAME/shardR (analysis reads all shards)
shard () {
  local suite=$1 name=$2; local gpus=($3); shift 3
  local M CK SHA; if [ "$suite" = chain ]; then M=($CHAIN_M); CK=$CHAIN_CK; SHA=$CHAIN_SHA; else M=($COMB_M); CK=$COMB_CK; SHA=$COMB_SHA; fi
  local n=${#gpus[@]} r i; mkdir -p $RUNS/$name
  for r in $(seq 0 $((n-1))); do
    local sub=(); for i in $(seq $r $n $((${#M[@]}-1))); do sub+=("${M[$i]}"); done
    $PY $TS/tools/ksp/eval_run.py --policy-kind bpp --checkpoint $CK --checkpoint-sha256 $SHA --bpp-root $BPP \
        --manifest "${sub[@]}" --wrong-task-pool ${M[@]} --gpu ${gpus[$r]} --out $RUNS/$name/shard$r "$@" \
        > $RUNS/$name/shard$r.log 2>&1 &
  done; wait
}

# ---- 0. smoke test (1 task, 2 inits, short horizon) and oracle prepass ----
$PY $TS/tools/ksp/eval_run.py --policy-kind bpp --checkpoint $CHAIN_CK --checkpoint-sha256 $CHAIN_SHA --bpp-root $BPP \
    --manifest $(echo $CHAIN_M | cut -d' ' -f1) --n-inits 2 --n-envs 2 --max-steps 60 --log-attention --gpu 0 --out $RUNS/e0_smoke
for s in chain comb; do M=$([ $s = chain ] && echo $CHAIN_M || echo $COMB_M)
  $PY $TS/tools/ksp/eval_oracle_prompts.py --bpp-root $BPP --manifest $M --roles test --out $RUNS/e0_oracle_$s.json; done

# ---- E0.1 (+E0.4 clean): clean, 50 inits x 10 tasks, attention logged; first measure wall time (run.json elapsed) ----
shard chain e0_chain_clean50 "0 1 2" --n-inits 50 --log-attention --prompt-oracle $RUNS/e0_oracle_chain.json
shard comb  e0_comb_clean50  "3 4 5" --n-inits 50 --log-attention --prompt-oracle $RUNS/e0_oracle_comb.json
# (compare overall success with the R0 reference 434/500 and 392/500 before trusting anything else)

# ---- E0.2 prompt perturbations, 20 inits x 10 tasks, paired with the 20-init clean run ----
for s in chain comb; do O=$RUNS/e0_oracle_$s.json
  shard $s e0_${s}_clean20 "0 1 2 3 4 5" --n-inits 20 --log-attention --prompt-oracle $O
  for T in speed_0.5 speed_2 piecewise_in pause_short delete_transit delete_event speed_0.25 speed_4 piecewise_out pause_long; do
    shard $s e0_${s}_$T "0 1 2 3 4 5" --n-inits 20 --prompt-transform $T --log-attention --prompt-oracle $O; done; done

# ---- E0.3 baseline recovery (P4 Chain only); P2 test-range variant optional ----
for s in chain comb; do O=$RUNS/e0_oracle_$s.json
  for P in P1 P2 P3 $([ $s = chain ] && echo P4); do
    shard $s e0_${s}_$P "0 1 2 3 4 5" --n-inits 20 --perturbation $P --log-attention --prompt-oracle $O; done; done
# P2 with 3-8 cm: add  --perturbation-param distance_range_m='[0.03,0.08]'

# ---- training-free pruning curves (author ckpt) ----
for s in chain comb; do CK=$([ $s = chain ] && echo $CHAIN_CK || echo $COMB_CK); M=$([ $s = chain ] && echo $CHAIN_M || echo $COMB_M)
  $PY $TS/tools/ksp/eval_attention_scores.py --policy-kind bpp --checkpoint $CK --bpp-root $BPP --manifest $M --gpu 0 \
      --out $RUNS/e0_${s}_bpp_attention_scores.json
  for K in 0.1 0.2 0.3 0.5; do for KM in uniform random gripper_event bpp_attention; do
    shard $s e0_${s}_keep_${KM}_$K "0 1 2 3 4 5" --n-inits 20 --keep-method $KM --keep-fraction $K \
        --keep-scores $RUNS/e0_${s}_bpp_attention_scores.json --prompt-oracle $RUNS/e0_oracle_$s.json; done; done; done
# (K=100% is the clean20 run; rollout-based scores instead: eval_analyze.py attention-scores $RUNS/e0_${s}_clean20)

# ---- E0.5 wrong-task prompt ----
for s in chain comb; do shard $s e0_${s}_wrongtask "0 1 2 3 4 5" --n-inits 20 --wrong-task-prompt; done

# ---- analysis (anywhere) ----
A="$PY $TS/tools/ksp/eval_analyze.py"; R=$TS/docs/collaboration/results/E0
for s in chain comb; do
  $A --out $R/${s}_e01_taxonomy.json taxonomy $RUNS/e0_${s}_clean50
  $A --out $R/${s}_e02_compare.json compare --ref $RUNS/e0_${s}_clean20 --runs $(ls -d $RUNS/e0_${s}_{speed,piecewise,pause,delete}_*)
  $A --out $R/${s}_e03_recovery.json recovery $(ls -d $RUNS/e0_${s}_P?)
  $A --out $R/${s}_e04_attention.json attention $RUNS/e0_${s}_clean50 $RUNS/e0_${s}_clean20
  $A --out $R/${s}_e04_speed2.json attention $RUNS/e0_${s}_speed_2 --clean $RUNS/e0_${s}_clean20 --speed 2
  $A --out $R/${s}_e04_speed05.json attention $RUNS/e0_${s}_speed_0.5 --clean $RUNS/e0_${s}_clean20 --speed 0.5
  $A --out $R/${s}_rd.json rd $RUNS/e0_${s}_clean20 $(ls -d $RUNS/e0_${s}_keep_*) --csv $R/${s}_rd.csv --plot $R/${s}_rd.png
  $A --out $R/${s}_e05_wrongtask.json wrong-task --correct $RUNS/e0_${s}_clean20 --wrong $RUNS/e0_${s}_wrongtask
done
```

### Final evaluations (KSP final-EMA checkpoints)

Same commands with `--policy-kind ksp --checkpoint <run>/<final_ema>.ckpt` (no SHA pin required; `--state-key`
defaults to `ema_model` if the payload has it, else `model`; batching defaults to `by-prompt`). Replace the
`shard` function's first line accordingly, e.g. `KCK=/data/.../ksp_A1_l3e-4/checkpoints/final.ckpt`:

* Clean held-out success: `--n-inits 50 --log-attention --prompt-oracle ...` (learned gate; `ksp_compiled.keep` and the
  K-way readout are logged per trial).
* R-D curve: learned gate = one point per λ checkpoint (`eval_analyze rd` groups `learned:<label>` by measured kept
  fraction); heuristic controls at the same K with the same ordinal PE = `--keep-method {uniform,random,gripper_event,
  bpp_attention} --keep-fraction K` (applied through `set_keep_override`).
* Event recall / MI go criterion: `eval_analyze mi <ksp clean run>` (MI(keep, event proximity) vs MI(keep, absolute
  chunk index), permutation p-values, mean ±1 s event recall).
* Out-of-range rhythm: `--prompt-transform speed_0.25|speed_4|piecewise_out|pause_long` vs clean (`compare`).
* Recovery: `--perturbation P2` (`distance_range_m='[0.03,0.08]'`), `P4` (Chain), plus P1/P3 on held-out tasks;
  `eval_analyze recovery` gives RSR and re-localization (readout/attention argmax vs the next unsatisfied stage segment).
* Prompt surgery: `--prompt-transform swap_transit` and `swap_keys` with `--log-attention --prompt-oracle ...`, then
  `eval_analyze surgery --ref <identity run> --swap <swap runs>`.
* Train tasks (optional): `--split train --manifest <train manifests>` (prompts from `train` episodes; benchmark init
  states of those tasks).

## What is NOT tested here (verify on the server, in this order)

1. **Nothing that imports torch / robosuite / LIBERO / BPP ran in this sandbox.** `libero_rollout.py`, `eval_run.py`
   (beyond `write_trial`/`summarize`), `eval_attention_scores.py`, `oracle_events.replay_demo_oracle` and
   `perturbations.SimOps` are unexecuted. Run the smoke command first.
2. **Reference reproduction**: the clean 50-init run must reproduce the R0 reference rates (Chain 434/500, Combination
   392/500) within noise. Differences to `evaluate_author_bpp.py`: own rollout loop (copy of `LiberoImageRunner.run`),
   instrumented env subclass, per-batch torch seeding, `use_cache=False` prompt dataset. If the rate differs, compare
   one batch step by step against `runner.run`.
3. **Identity prompt equality** is asserted at runtime (`run.json → tasks[].identity_verification`, must be 0).
4. **LIBERO state access** (from upstream LIBERO + BPP `generate_demonstrations.py`; the `deps/LIBERO` fork on the
   server was empty here): `objects_dict`, `object_sites_dict[*].joints`, `object_states_dict[*].set_joint/parent_name`,
   `obj_body_id`, `_check_grasp(gripper, obj)`, `check_contact(gripper, obj)`, `_eval_predicate` with lower-case names,
   `get_object(name).object_properties['articulation']['default_close_ranges'|'default_turnoff_ranges']`, free-joint
   names in `get_object(name).joints`, `sim.data.set_joint_qpos/qvel`, `sim.data.contact[:ncon]`,
   `model.geom_name2id/body_id2name/jnt_type`. Check `run.json`/trial `predicate_errors` (should be empty except for
   wrong-task alternative goals over absent objects) and that `stage_values` change in a successful clean trial.
5. **Stage predicates vs native success**: grasp/touch/place/open/turnon evaluation mirrors BPP's
   `check_predicate_success` without its per-object single-contact grasp configuration; verify on a few successful
   trials that the last stage becomes true when `success` is true. `Touch` = any gripper–object contact (assumption).
6. **Perturbation physics**: teleports set free-joint qpos and zero qvel between control steps; check visually /
   in logs that P2/P3 objects rest on the table (no interpenetration; `details.to_pos`, subsequent `obj_pos`), that P1's
   10-step forced open actually releases the object, that P4 re-closing a drawer the gripper still touches does not
   explode (the trigger waits until the EEF is 10 cm away). Table bounds are the bounding box of the initial object
   positions ±5 cm (a proxy for "reachable table area").
7. **Canonical data contents assumed**: `data/<demo>/{actions (T,7), states, obs/gripper_states, obs/joint_states}` and
   attr `model_file`; the oracle replay uses `states[t+1]` for observation frame t when `joint_states[t] ==
   states[t+1][1:8]` (post-action convention, as `prepare_original_physical_pilot.source_time_mapping` checks) and
   records which mapping was used (`post_action_state_mapping`). Test-split prompts use the R0 native time protocol only
   (no R1 eval-only causal sidecar support in this tool).
8. **Attention tensor layout**: BPP `need_weights=True, average_attn_weights=False` → `(layers, B, heads, 10, L)` with
   sinks removed (sink mass = 1 − Σ columns; padded columns of shorter prompts are masked ≈ 0). KSP: assumed the API in
   the task statement (`ksp_memory_chunk_index`, `ksp_readout_q`, `compiled_info`, `set_keep_override`), and that the
   KSP policy's `predict_action` returns `obs_encoder_metadata` like `DiffusionUnetPolicy` (fallbacks:
   `encoder_metadata` or the top-level dict). `average_attn_weights` is only passed if `predict_action` accepts it.
   KSP prompts are assumed to be single-prompt (batch 1) → `by-prompt` batching.
9. **KSP checkpoint format**: assumed `torch.load(dill)` payload with `cfg.model`, `cfg.shape_meta`, `cfg.task.env_runner`
   and `state_dicts['ema_model' or 'model']` (like BPP workspaces); align with `tools/ksp/train_ksp.py` when it lands.
10. **Not implemented**: stochastic-vs-deterministic gate rollout gap (needs an encoder flag), real-robot / UMI, R1 time
    protocol, absolute-action runners, language/goal-image policies, videos (n_test_vis = 0).
11. **Overlength**: 0.25× and long pauses often exceed 50 chunks; such trials are `not_applicable` by default — report
    their count next to every out-of-range number.
12. **Throughput**: by-prompt batching (KSP) runs ⌈n_inits/10⌉ envs per batch (2 for 20 inits) and is much slower than
    native batching; per-step probing adds predicate/contact checks every control step (no images).
