# KSP evaluation and diagnostic tooling (`implementation/ksp/eval`, `tools/ksp/eval_*.py`)

Diagnostics E0.1–E0.5 on the author BPP checkpoints, plus the final KSP evaluations of design v4 §e–f (R-D curves,
out-of-range rhythm, recovery and re-localization, prompt surgery, event recall / MI) and the v5 additions
(`docs/collaboration/design/v5_FINAL_key_belief_prompting.md` §4: arc-length-K / changepoint-K controls, fair tempo
baseline, key-belief logging and inference ablations, belief re-localization / time-to-relocalize, PACE taxonomy,
crossover table) and the KSP v7.2 additions (`docs/collaboration/design/v7_2_FINAL_spec.md` §5, §6, §8:
`--policy-kind ksp7` prompts with event frames, per-call belief / prior / window trace, re-localization, VOC,
key-swap). Nothing here trains or changes a model; the native BPP runner, prompt dataset and model code are
reused unchanged.

## Files

| file | runs where | what it does |
|---|---|---|
| `eval/prompt_transforms.py` | anywhere (numpy) | Raw prompt demo (full-rate 10-d actions + frame accessor) → BPP chunked prompt (`ChunkedPrompt`: obs frame per 1 Hz chunk, actions `(n,20,10)`, zero-padded last chunk exactly like `PromptActionChunker(pad_end_prompt_actions='zeros')`). Transforms: `identity`; `speed_{0.25,0.5,2,4}`; `piecewise_in` (2–5 segments, LogUniform 0.5–2.5) / `piecewise_out` (6–8 segments, 0.25–4); `pause_short` (2 × 1.5 s) / `pause_long` (2 × U(5,8) s) at transit steps; `delete_transit` / `delete_event` (equal counts k = min(round(0.3n), #event, #transit), event chunks = oracle events ±1 chunk; deleted chunks removed and the rest re-indexed = a shorter prompt); `keep` (fraction K of chunks by `uniform` / `random` / `gripper_event` / `bpp_attention` / `arclength` / `changepoint` — the last two are `ksp.heuristics.heuristic_keep` on the raw identity-chunked actions, exactly keep_count(n, K) chunks, first/last kept when k ≥ 2, identical to the training-side `fixed_keep_method` — applied by deletion for BPP or as a keep mask for KSP `set_keep_override`); overlength handling `handle_overlength` (`skip` / `truncate` / `resample` = uniform round(linspace) subsample to exactly the policy maximum, meta `resampled`, `n_chunks_before_resample`, `n_original_chunks`, `resample_kept_chunks`); every `ChunkedPrompt` also carries `step_frames (n, 20)` = source frame of every step slot (-1 = zero padding), the full-rate frame map KSP7 prompts need (not written to the transform record); `swap_transit` / `swap_keys` (surgery between two same-task demos; key chunks from oracle events or supplied masks, groups aligned by order, equal group counts required). Warping uses the shared `ksp.data.timewarp`. Deterministic given `transform_seed(seed, task_uid, episode_uid)`; every transform records its metadata (warp spec, kept/deleted chunks, output→source chunk map, surgery roles). |
| `eval/oracle_events.py` | anywhere; `replay_demo_oracle` server | Gripper close/open events (width zig-zag hysteresis, onset step; command-channel events with dwell), debounced BDDL predicate changes, contact onsets, ordered execution-stage achievement / next-unsatisfied stage / stage completion steps / stage chunk segments, events → 1 Hz chunks with ±1 tolerance, event recall/precision of a keep mask (±1 chunk ≡ ±1 s), MI(keep; event proximity) vs MI(keep; chunk index) (plug-in + Miller–Madow, within-prompt permutation null). `replay_demo_oracle` restores saved MuJoCo states of a canonical demo (no actions executed) and evaluates goal atoms / stage predicates / gripper contact per frame. |
| `eval/libero_state.py` | duck-typed (server for real use) | LIBERO state access: execution steps from `task_metadata.yaml`, goal atoms, stage predicates (grasp = `_check_grasp`, place = On or In, touch = gripper contact, others = `_eval_predicate`), object/site poses, free-joint teleport, articulation set/close values, stove off value, collision listing, and the per-step `ProbeSpec.probe` (EEF pose, gripper qpos, all movable object poses, grasped/contact flags, stage values, goal atoms, alternative (wrong-task) goal atoms, place-target positions, articulated joints). |
| `eval/perturbations.py` | trigger logic anywhere; `SimOps` server | P1 grasp slip (target grasped 6 consecutive steps = 0.3 s → gripper forced open 10 steps), P2 target displacement (EEF within 8 cm of the ungrasped pick object → object moved 4 cm, or U(3,8) cm with `distance_range_m=[0.03,0.08]`, first collision-free in-bounds direction), P3 drop during transport (grasped and lifted ≥ 5 cm → teleported to a free table spot at rest height + gripper forced open), P4 effect reversal (first persistent stage stable 1 s and EEF > 10 cm away or a later stage started → drawer re-closed / stove turned off / placed object returned to its initial pose). Fires once; records trigger step, details, stage values before/after, next unsatisfied stage. |
| `eval/attention.py` | anywhere | Reduces `prompt_with_obs_transfomer_attention_weights` (last layer, mean over heads and the 10 query rows) to per-chunk mass + sink mass; KSP column→chunk map (`ksp_memory_chunk_index`) and K-way readout (`ksp_readout_q`) mapping; per-call summaries; BPP-attention top-K scores; `summarize_belief_calls` (v5 key belief b / prior-free q0 over kept keys → prompt chunks via `kept_indices`, argmax key/chunk, entropy; float16); `summarize_ksp7_calls` (KSP7 `encoder.trace`: belief / prior / window (K+1) → prompt chunks via `kept_indices` with the done state separate, argmax key/chunk (-1 = done), entropy, expected key rank (VOC input), stage-2 match and ego fraction). |
| `ksp7/eval_prompt.py` (in `implementation/ksp7`) | anywhere (numpy) | KSP7 prompt from a transformed `ChunkedPrompt`: full-rate RAW (warped) actions + step→source-frame map (`full_rate_sequence`), `ksp7.prompt_plan.plan_prompt` in the transformed step domain, observations of the planned frames (chunk first frames, in-chunk event frames [, last step]) read at their SOURCE frames through the runner accessor(s); dict `obs (1, F, ...)`, `action (1, n·20, 10)` raw, `metadata` (`ksp7_n`, `ksp7_post_index`, `ksp7_event_index`, `ksp7_changepoint`, batch 1); plan config = `ksp7.data.DEFAULT_PLAN` + checkpoint `ksp_data.plan`. |
| `eval/stats.py` | anywhere | Stratified bootstrap CIs, paired bootstrap differences (pairs = task, init, prompt episode), unpaired differences, Spearman, slopes, Wilson score intervals, censored medians. |
| `eval/analysis.py` | anywhere | Failure taxonomy (E0.1), attention statistics + index-vs-content verdict (E0.4), RSR / time-to-recovery / re-localization accuracy / wrong-subgoal rate (E0.3, final recovery), paired comparisons (E0.2), rate-distortion table, prompt-surgery behaviour change / key-following, wrong-task statistics (E0.5). v5: per-source re-localization (`belief`, `q0`, `readout`, `attention`, `offline_filter`) + time-to-relocalize, PACE taxonomy, crossover table. v7.2: sources `ksp7_belief` / `ksp7_prior` / `ksp7_window` (done argmax = miss, `done_argmax_rate`), `trial_voc` / `voc_statistics`, `key_swap_change` / `key_swap_statistics`. Reads `trials/` of one run or of `<run>/<shard>/trials`. |
| `eval/libero_rollout.py` | server | Instrumented `ControlEnvForRunner` subclass (probe + perturbation hook) injected by temporarily replacing `libero_image_runner.create_env` while the native `LiberoImageRunner` builds its AsyncVectorEnv; `PromptSource` (native prompt slots via `LiberoReplayImageDataset(only_prompt)` over a `tsbpp` `Hdf5ReplayView`, raw full-rate actions/frames, identity-prompt verification against the native dataset item); `RolloutEngine.run_batch` = the native `run()` loop + attention capture; policy loading (author: `author_model_config` restoration of `evaluate_author_bpp.py`; KSP: `cfg.model`, `state_dicts['ema_model']` if present). |
| `tools/ksp/eval_run.py` | server | The evaluation CLI (below). |
| `tools/ksp/eval_oracle_prompts.py` | server (`--no-sim`: anywhere with h5py) | Oracle events JSON for prompt demos. |
| `tools/ksp/eval_attention_scores.py` | server (GPU, no simulator) | Offline BPP-attention top-K scores (prompt e, queries = frames of the other same-task demos). |
| `tools/ksp/eval_analyze.py` | anywhere | `summary`, `compare`, `taxonomy`, `attention`, `recovery`, `rd`, `surgery`, `wrong-task`, `mi`, `attention-scores`; v5: `relocalize`, `pace`, `crossover`; v7.2: `voc`, `key-swap` (and the KSP7 sources in `relocalize` / `crossover`). |

Tests (sandbox, no torch): `implementation/ksp/tests/test_eval_*.py`
```
cd implementation && PYTHONPATH=.:../tools python3 <minitest.py> ksp.tests.test_eval_prompt_transforms \
  ksp.tests.test_eval_oracle_events ksp.tests.test_eval_stats_attention ksp.tests.test_eval_perturbations \
  ksp.tests.test_eval_analysis ksp.tests.test_eval_libero_state ksp.tests.test_eval_pipeline \
  ksp.tests.test_eval_ksp7 ksp.tests.test_belief_numpy ksp.tests.test_timewarp ksp7.tests.test_prompt_plan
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
  `not_applicable`), `truncate`, `resample` (fair tempo baseline: uniformly subsample to exactly 50 chunks,
  round(linspace(0, n-1, 50)); the label gets `+resample`, the trial transform record `resampled`,
  `n_chunks_before_resample`, `resample_kept_chunks`), or `error`. `summary.json` reports success over applicable
  trials and a strict rate counting not-applicable trials as failures. (Gated KSP checkpoints admit 4×50 chunks.)
* Key belief (KSP v5 `use_belief` checkpoints: K1, K1_hist, M1_belief): `--belief-mode {filter,off,history}` (default:
  the checkpoint's `belief_eval_mode`) and repeatable `--belief-param key=JSON` (`p_stay, p_1, p_2, eps, kappa,
  q_floor, clip`) call `policy.obs_encoder.set_belief_filter(mode, **params)` once after loading. A belief flag on a
  BPP policy, on an encoder without `set_belief_filter`, or on a checkpoint trained without `use_belief` is an error.
  The settings go into the label (`…+belief-history,eps=0`; `belief-ckpt,…` when only params are given), `run.json →
  belief` and every trial (`belief_settings`: requested, effective `eval_mode`, merged `filter`). `off` = state-only
  (w forced 0, no prior-free pass, nothing logged); `history` = kappa 0 (filter ignores q0).
* Per trial: `trials/<task>/init_XXX.json` (success, steps, transform record incl. output→source chunk map, prompt
  event mask and prompt oracle subset, keep event recall, perturbation record incl. next-unsatisfied sequence after
  the trigger, KSP compiled keep/log α, attention summary per policy call: argmax, argmax source chunk, sink mass,
  event-mass fraction, entropy) and `init_XXX.npz` (per control step: phase, t, EEF pose, gripper qpos, executed
  action, reward, all object poses, grasped/contact flags, stage/goal/alt-goal predicate values, place-target and
  articulated joint values, perturbation-active flag; `attn_t`, `attn_chunks (calls × n_chunks)`, `attn_sink`,
  `ksp_readout_chunks`; `first_action (16 × 10)` raw). Belief models (every policy call, independent of
  `--log-attention`): npz `belief_t`, `belief_b`, `belief_q0` (calls × n_chunks, float16, 0 on dropped chunks; keys
  mapped through `compiled_info.kept_indices`), `belief_argmax_key/_chunk`, `belief_q0_argmax_key/_chunk`,
  `belief_entropy`, `belief_q0_entropy` (nats over keys), `belief_K`; JSON `belief_summary` (t, K, argmax key / chunk /
  source chunk, q0 argmax key / source chunk, entropy).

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

### v5 evaluations (W1–W4)

Metric definitions (`eval/analysis.py`):

* **Re-localization (per source)**: at every policy call the argmax prompt chunk of the source (attention
  `attn_chunks`, KSP readout q `ksp_readout_chunks`, belief b `belief_b`, prior-free q0 `belief_q0`, or
  `offline_filter` = `ksp.model.key_belief` forward filter run offline over the logged readout restricted to
  `ksp_compiled.kept_indices`) is mapped to its source chunk and counted correct when it lies in the prompt stage
  segment `stage_segments_chunks[k]` ±1 chunk of the oracle next-unsatisfied stage k at that call (the E0.3 readout
  rule, now applied to every source). `accuracy` = over all valid calls; `wrong_stage_rate` = calls inside another
  stage's segment; with an applied perturbation also `pre_accuracy`, `post_accuracy` (calls in (τ, τ+40]) and
  **time-to-relocalize** = policy (env) steps from the trigger τ to the first call after τ that is correct for
  `--sustain` consecutive calls (None = censored; medians treat censored as +∞ and are `null` when ≥ half are
  censored). `offline_filter` is exact for A1 (no belief weights, so the belief cannot change the pass that produced
  the readout) up to the readout averaging all query rows instead of the 10 BPP rows — this is the W2 "training-free
  filter on A1" gate.
* **PACE taxonomy** (failed trials): `wrong_stage` > `wrong_target` > `wrong_grasp` > `other`. Mapping from E0.1:
  step_transition → wrong_stage; wrong_object, wrong_place → wrong_target; grasp_failure, place_inaccuracy,
  knocked_objects → wrong_grasp; stall_timeout, other → other. In addition wrong_stage is raised by a stage-order
  violation: a grasp of an object that is the main object only of a LATER stage than the next-unsatisfied one at the
  step before the onset (out of order, e.g. Chain step 2 before step 1), or only of EARLIER already completed stages
  (a completed stage repeated; after a P4 reversal the stage is unsatisfied again, so redoing it is correct).
  `wrong_stage_rate` = wrong-stage failures / applicable trials.
* **Crossover table**: rows `clean` (no perturbation), `regression` (P1–P4 pooled, applied perturbations only unless
  `--include-not-applied`) and `regression:Pk`, `aliasing` (tasks whose stem contains `--aliasing-filter`, default
  `stove`: clean trials + applied `--aliasing-perturbations`, default P4); columns = `--col LABEL RUN...` (all runs of
  one model; duplicate trial keys are counted once). Cell: success with Wilson 95% CI, wrong-stage rate, mean per-trial
  re-localization accuracy (first available of `--reloc-sources`, default belief > readout > attention) and
  post-perturbation accuracy, censored median time-to-relocalize. Paired differences vs `--ref` (pairs = task, init,
  prompt episode, perturbation kind; task-stratified bootstrap) for success, wrong-stage and re-localization accuracy.

```bash
# ---- W1 (R0 author ckpt, training-free): pruning curves incl. arc-length-K / changepoint-K (no scores needed) ----
for s in chain comb; do O=$RUNS/e0_oracle_$s.json
  for K in 0.1 0.2 0.3 0.5; do for KM in arclength changepoint; do
    shard $s e0_${s}_keep_${KM}_$K "0 1 2 3 4 5" --n-inits 20 --keep-method $KM --keep-fraction $K --prompt-oracle $O
  done; done
  $PY $TS/tools/ksp/eval_analyze.py --out $R/${s}_rd.json rd $RUNS/e0_${s}_clean20 $(ls -d $RUNS/e0_${s}_keep_*) \
      --csv $R/${s}_rd.csv --plot $R/${s}_rd.png
done

# ---- W1 fair tempo baseline: overlength prompts resampled to exactly 50 chunks (vs the default skip runs) ----
for s in chain comb; do for T in speed_0.25 pause_long piecewise_out speed_0.5; do
  shard $s e0_${s}_${T}_resample "0 1 2 3 4 5" --n-inits 20 --prompt-transform $T --overlength resample \
      --log-attention --prompt-oracle $RUNS/e0_oracle_$s.json; done
  $PY $TS/tools/ksp/eval_analyze.py --out $R/${s}_tempo_fair.json compare --ref $RUNS/e0_${s}_clean20 \
      --runs $(ls -d $RUNS/e0_${s}_*_resample) $(ls -d $RUNS/e0_${s}_{speed_0.25,pause_long,piecewise_out,speed_0.5})
done
# M1 (dense KSP, 50-chunk table) gets the same flags through kshard below.

# ---- KSP shard helper: kshard SUITE NAME CKPT "GPUS" [eval_run args] ----
kshard () {
  local suite=$1 name=$2 ck=$3; local gpus=($4); shift 4
  local M; if [ "$suite" = chain ]; then M=($CHAIN_M); else M=($COMB_M); fi
  local n=${#gpus[@]} r i; mkdir -p $RUNS/$name
  for r in $(seq 0 $((n-1))); do
    local sub=(); for i in $(seq $r $n $((${#M[@]}-1))); do sub+=("${M[$i]}"); done
    $PY $TS/tools/ksp/eval_run.py --policy-kind ksp --checkpoint $ck --bpp-root $BPP \
        --manifest "${sub[@]}" --wrong-task-pool ${M[@]} --gpu ${gpus[$r]} --out $RUNS/$name/shard$r "$@" \
        > $RUNS/$name/shard$r.log 2>&1 &
  done; wait
}
# single-process run on a task subset (sharding a --task-filter subset can leave shards with no task)
ksubset () {  # ksubset SUITE NAME CKPT GPU FILTER [eval_run args]
  local suite=$1 name=$2 ck=$3 gpu=$4 filt=$5; shift 5
  local M; if [ "$suite" = chain ]; then M=($CHAIN_M); else M=($COMB_M); fi
  $PY $TS/tools/ksp/eval_run.py --policy-kind ksp --checkpoint $ck --bpp-root $BPP --manifest ${M[@]} \
      --wrong-task-pool ${M[@]} --task-filter $filt --gpu $gpu --out $RUNS/$name "$@" > $RUNS/$name.log 2>&1
}

# ---- W2/W3 belief evaluation: K1 (default filter) vs inference ablations, A1, K1_hist, M1(+belief) ----
# K1=<K1 final_ema.ckpt>  K1H=<K1_hist ckpt>  A1=<A1 ckpt>  M1=<M1 ckpt>  M1B=<M1_belief ckpt>  (one per suite)
s=chain; O=$RUNS/e0_oracle_$s.json; COMMON="--n-inits 50 --log-attention --prompt-oracle $O"
for COND in clean P1 P2 P3 P4; do
  PERT=$([ $COND = clean ] || echo "--perturbation $COND")
  kshard $s v5_${s}_K1_$COND        $K1  "0 1 2 3 4 5" $COMMON $PERT                                  # filter (ckpt)
  kshard $s v5_${s}_K1off_$COND     $K1  "0 1 2 3 4 5" $COMMON $PERT --belief-mode off                # state-only, w=0
  kshard $s v5_${s}_K1histk0_$COND  $K1  "0 1 2 3 4 5" $COMMON $PERT --belief-mode history            # kappa=0
  kshard $s v5_${s}_K1eps0_$COND    $K1  "0 1 2 3 4 5" $COMMON $PERT --belief-param eps=0             # monotone filter
  kshard $s v5_${s}_K1hist_$COND    $K1H "0 1 2 3 4 5" $COMMON $PERT --belief-param eps=0             # history-trusting variant
  kshard $s v5_${s}_A1_$COND        $A1  "0 1 2 3 4 5" $COMMON $PERT
  kshard $s v5_${s}_M1B_$COND       $M1B "0 1 2 3 4 5" $COMMON $PERT                                  # chunk-space belief
done
# aliasing subset (Chain stove tasks): extra inits clean + P4 (stove turned off after it was on)
for V in "K1:$K1:" "K1off:$K1:--belief-mode off" "K1hist:$K1H:--belief-param eps=0" "A1:$A1:"; do
  IFS=: read L CK X <<< "$V"
  for COND in clean P4; do PERT=$([ $COND = clean ] || echo "--perturbation $COND")
    ksubset chain v5_chain_${L}_stove_$COND $CK 0 stove --n-inits 100 --log-attention --prompt-oracle $O $PERT $X; done; done
# (combination: same loop without P4 / the stove subset; P2 test range: --perturbation-param distance_range_m='[0.03,0.08]')
# belief parameter tuning on TRAINING tasks only: --split train --manifest <train manifests> --belief-param eps=0.2 --belief-param kappa=2

# ---- analysis ----
A="$PY $TS/tools/ksp/eval_analyze.py"; R=$TS/docs/collaboration/results/v5
$A --out $R/chain_reloc_K1.json relocalize $(ls -d $RUNS/v5_chain_K1_*) --sources belief q0 readout attention
# W2 gate: training-free filter on A1 (offline over the logged readout) vs q0/readout after P1/P3
$A --out $R/chain_reloc_A1_offline.json relocalize $RUNS/v5_chain_A1_P1 $RUNS/v5_chain_A1_P3 \
    --sources readout offline_filter --offline-param eps=0.05 --offline-param kappa=1
$A --out $R/chain_pace.json pace $(ls -d $RUNS/v5_chain_*_{clean,P1,P2,P3,P4})   # keys: label@dir when labels repeat
cols () { local L=$1 P=$2; echo --col $L $(ls -d $RUNS/${P}_{clean,P1,P2,P3,P4} $RUNS/${P}_stove_* 2>/dev/null); }
$A --out $R/chain_crossover.json crossover --ref A1 --aliasing-filter stove --csv $R/chain_crossover.csv \
    --col BPP $RUNS/e0_chain_clean20 $(ls -d $RUNS/e0_chain_P?) \
    $(cols A1 v5_chain_A1) $(cols K1off v5_chain_K1off) $(cols K1hist v5_chain_K1hist) $(cols K1 v5_chain_K1) \
    $(cols M1B v5_chain_M1B)
```

### KSP v7.2 evaluations (`--policy-kind ksp7`)

Protocol differences (everything else = the paired protocol above; trials pair with BPP / KSP runs by
`(task_uid, init_index, prompt_episode_uid)`):

* **Loading**: like KSP (`state_dicts['ema_model']` if present; `cfg.model._target_` must be `ksp7.*`, the policy
  must be a `KSP7Policy` with a `KSP7ObsEncoder`). The prompt-plan config is `ksp7.data.DEFAULT_PLAN` updated with
  the checkpoint's `ksp_data.plan` (recorded in `run.json → ksp7` with the stage, `max_rank` and the transition
  statistics).
* **Prompt time domain** (`--prompt-time-protocol`, added 2026-10-12 after K7 P0): KSP7 and BPP R1 are TRAINED in
  the R1 domain (`r1_post_action`: logical step t = stored obs t with stored action t+1, L-1 steps; the only pairing
  `tsbpp.causal_replay` admits). KSP7 prompts default to `r1_post_action` so the eval prompt equals the training
  prompt. Other policies default to `r0_native` (stored pairing, the original R1 evaluation). BPP R1 is evaluated
  under BOTH and the higher success is its reported baseline (conservative). Recorded in `run.json →
  prompt_time_protocol`; identity verification checks the one-step action shift under R1.
* **Prompts**: the same canonical prompt episode / slot and the same transform (identity, `speed_*`, `piecewise_*`,
  `pause_*`, `delete_transit` / `delete_event`, `--keep-method {uniform,random,gripper_event,arclength,changepoint}`
  applied by deletion, surgery) as every other policy; the full-rate transformed RAW actions and their step →
  source-frame map come from `ChunkedPrompt.step_frames`, `plan_prompt` picks first / event / post frames in the
  transformed step domain (as training does on warped demos) and the observations are read at the mapped SOURCE
  frames through `PromptSource.accessor` (`ksp7/eval_prompt.py`). Per trial `ksp7_prompt` (n, #frames, #event
  frames, event / post / frame steps, source frames, changepoint feature, `exceeds_rank_table` = n > 50).
* **Not applicable** (clear CLI error): `--keep-application override`, `--keep-method bpp_attention`,
  `--log-attention` (the prompt is never attended), `--overlength` / `--max-prompt-chunks` (no 50-chunk limit; ranks
  clamp at `max_rank` = 50 inside the encoder; n and K are recorded, `ksp_compiled.rank_clamped`), `--belief-*`
  (v5 flags), `--batching native` (one prompt per batch: by-prompt only).
* **Logging** (every policy call; `policy.obs_encoder.trace` is read and cleared after each `predict_action`): npz
  `ksp7_t`, `ksp7_K`, `ksp7_{belief,prior,window}` (calls × n, float16, keys mapped to prompt chunks through
  `kept_indices`, 0 on dropped chunks), `ksp7_{belief,prior,window}_done`, `_argmax_key` (K = done) /
  `_argmax_chunk` (-1 = done), `ksp7_{belief,prior}_entropy` (nats over K+1 states), `ksp7_{belief,prior}_erank`
  (expected key rank, done = K+1), stage 2: `ksp7_match` (calls × n), `ksp7_ego_fraction` (calls × n × 2; NaN on
  dropped chunks). JSON `ksp7_summary` (argmax key / chunk / source chunk, done mass, entropy, expected ranks,
  per-trial `voc_belief` / `voc_prior`) and `ksp_compiled` (keep mask over the n chunks, kept_indices, K,
  `rank_clamped`, kept log α) — so `eval_analyze mi` / `ksp_keep_event_recall` work unchanged.
* **Key swap** (`--key-swap`, ksp7 only; uses the `--wrong-task-pool` derangement, i.e. the next task by sorted uid,
  recorded as `run.json → key_swap_mapping`): at the FIRST call of every batch the action chunk is also predicted
  with the other task's prompt (its slot for this init, same transform) from the same observation and the same
  diffusion noise (torch CPU/CUDA RNG restored); the true prompt's compiled keys / filter state are restored and the
  true action is executed, so the rollout equals the run without `--key-swap`. Trial `key_swap`: swap task /
  episode, `metrics` (`l2`, `rel_l2`, `l2_pos`, `mean_step_l2`, `cos_dir`, `angle_deg`, `gripper_flip_frac`),
  `first_call` expected ranks under both prompts; npz `key_swap_first_action`.
* **Metrics**: re-localization of `ksp7_belief` / `ksp7_prior` / `ksp7_window` = the E0.3 rule (argmax chunk →
  source chunk within the next-unsatisfied stage's prompt segment ±1); an argmax on the done state while the task is
  unfinished is a miss (`done_argmax_rate`); time-to-relocalize as in v5. **VOC** (GVL, arXiv 2411.04549) =
  Spearman(E_d[rank], call time) per clean rollout for d ∈ {prior p_t, belief b_t}, mean with a task-stratified CI.
  **Key-swap**: bootstrap means + fraction of trials with relative L2 change ≥ 0.3 (the spec's kill criterion).
  PACE taxonomy and the crossover table take KSP7 runs as columns (`ksp7_belief` is in the default
  `--reloc-sources` preference list after the v5 sources).

```bash
# ---- KSP7 shard helper: k7shard SUITE NAME CKPT "GPUS" [eval_run args] (full suite as key-swap pool) ----
k7shard () {
  local suite=$1 name=$2 ck=$3; local gpus=($4); shift 4
  local M; if [ "$suite" = chain ]; then M=($CHAIN_M); else M=($COMB_M); fi
  local n=${#gpus[@]} r i; mkdir -p $RUNS/$name
  for r in $(seq 0 $((n-1))); do
    local sub=(); for i in $(seq $r $n $((${#M[@]}-1))); do sub+=("${M[$i]}"); done
    $PY $TS/tools/ksp/eval_run.py --policy-kind ksp7 --checkpoint $ck --bpp-root $BPP \
        --manifest "${sub[@]}" --wrong-task-pool ${M[@]} --gpu ${gpus[$r]} --out $RUNS/$name/shard$r "$@" \
        > $RUNS/$name/shard$r.log 2>&1 &
  done; wait
}
# K7C=<Chain stage-2 final EMA ckpt>  K7M=<Combination stage-2 final EMA ckpt>
k7ck () { [ "$1" = chain ] && echo $K7C || echo $K7M; }

# ---- 0. smoke (1 task, 2 inits, short horizon, key swap on): check ksp7_t rows = calls, K = len(kept_indices) ----
$PY $TS/tools/ksp/eval_run.py --policy-kind ksp7 --checkpoint $K7C --bpp-root $BPP --manifest $(echo $CHAIN_M | cut -d' ' -f1) \
    --wrong-task-pool $CHAIN_M --n-inits 2 --max-steps 60 --key-swap --gpu 0 --out $RUNS/v7_smoke

# ---- clean: 50 inits x 10 tasks (500 episodes / suite) and PACE-matched 10 x 10 over 3 seeds ----
for s in chain comb; do O=$RUNS/e0_oracle_$s.json
  k7shard $s v7_${s}_clean50 $(k7ck $s) "0 1 2 3 4 5" --n-inits 50 --prompt-oracle $O
  for SEED in 2 3 4; do
    k7shard $s v7_${s}_pace10_s$SEED $(k7ck $s) "0 1 2 3 4 5" --n-inits 10 --seed $SEED --prompt-oracle $O; done
done

# ---- tempo sweep (in- and out-of-range), pauses, deletions: 20 inits, paired with the 20-init clean run ----
for s in chain comb; do O=$RUNS/e0_oracle_$s.json
  k7shard $s v7_${s}_clean20 $(k7ck $s) "0 1 2 3 4 5" --n-inits 20 --prompt-oracle $O
  for T in speed_0.25 speed_0.5 speed_2 speed_4 piecewise_in piecewise_out pause_short pause_long delete_transit delete_event; do
    k7shard $s v7_${s}_$T $(k7ck $s) "0 1 2 3 4 5" --n-inits 20 --prompt-transform $T --prompt-oracle $O; done
done
# (BPP fair tempo baseline: the W1 `--overlength resample` runs above; KSP7 never skips overlength prompts)

# ---- P1-P4 injections (P4 Chain only; P2 test range variant) ----
for s in chain comb; do O=$RUNS/e0_oracle_$s.json
  for P in P1 P2 P3 $([ $s = chain ] && echo P4); do
    k7shard $s v7_${s}_$P $(k7ck $s) "0 1 2 3 4 5" --n-inits 20 --perturbation $P --prompt-oracle $O; done
  k7shard $s v7_${s}_P2wide $(k7ck $s) "0 1 2 3 4 5" --n-inits 20 --perturbation P2 \
      --perturbation-param distance_range_m='[0.03,0.08]' --prompt-oracle $O
done

# ---- key swap (first call only; rollouts identical to clean20) ----
for s in chain comb; do
  k7shard $s v7_${s}_keyswap $(k7ck $s) "0 1 2 3 4 5" --n-inits 20 --key-swap --prompt-oracle $RUNS/e0_oracle_$s.json; done

# ---- analysis ----
A="$PY $TS/tools/ksp/eval_analyze.py"; R=$TS/docs/collaboration/results/v7
for s in chain comb; do
  $A --out $R/${s}_summary.json summary $RUNS/v7_${s}_clean50 $(ls -d $RUNS/v7_${s}_pace10_s?)
  $A --out $R/${s}_tempo.json compare --ref $RUNS/v7_${s}_clean20 \
      --runs $(ls -d $RUNS/v7_${s}_{speed,piecewise,pause,delete}_*)
  $A --out $R/${s}_recovery.json recovery $(ls -d $RUNS/v7_${s}_P?)
  $A --out $R/${s}_reloc.json relocalize $RUNS/v7_${s}_clean50 $(ls -d $RUNS/v7_${s}_P? $RUNS/v7_${s}_P2wide) \
      --sources ksp7_belief ksp7_prior ksp7_window
  $A --out $R/${s}_reloc_sustain3.json relocalize $(ls -d $RUNS/v7_${s}_P?) --sources ksp7_belief ksp7_prior --sustain 3
  $A --out $R/${s}_voc.json voc $RUNS/v7_${s}_clean50 $RUNS/v7_${s}_clean20 $(ls -d $RUNS/v7_${s}_{speed,piecewise,pause}_*)
  $A --out $R/${s}_keyswap.json key-swap $RUNS/v7_${s}_keyswap
  $A --out $R/${s}_mi.json mi $RUNS/v7_${s}_clean50                     # learned keep vs events / index
  $A --out $R/${s}_pace.json pace $RUNS/e0_${s}_clean50 $RUNS/v7_${s}_clean50 $(ls -d $RUNS/v7_${s}_P?)
  $A --out $R/${s}_crossover.json crossover --ref BPP --aliasing-filter stove --csv $R/${s}_crossover.csv \
      --reloc-sources ksp7_belief belief readout attention \
      --col BPP $RUNS/e0_${s}_clean20 $(ls -d $RUNS/e0_${s}_P?) \
      --col KSP7 $RUNS/v7_${s}_clean20 $(ls -d $RUNS/v7_${s}_P?)
done
```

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
13. **Belief logging (v5)**: `RolloutEngine` reads and clears `policy.obs_encoder.belief_trace` after every
    `predict_action` (assumes ONE encoder forward per predict call, i.e. the prompt is cached and the diffusion loop
    reuses the global condition). Check on the smoke run that `belief_t` has one row per call, `belief_K` equals
    `len(kept_indices)` and `belief_summary.mapping_error` is absent (it appears with native multi-prompt batching,
    where rows have different kept sets — use by-prompt batching for belief models). `set_belief_filter` is applied
    once after loading; the encoder resets the running filters on every `prompt()`/`reset()`.
14. **Stage-order violations / PACE** rely on `grasped` (probe `_check_grasp`) and stage predicates; a regrasp after
    a predicate flicker could be counted as a repeat — inspect `stage_order.repeat` evidence on a few trials.
15. **KSP7 (server only)**: `load_policy('ksp7')` (hydra instantiation of `ksp7.policy.KSP7Policy` from the checkpoint
    cfg, strict EMA load), `cfg.shape_meta` passing the pair / 20-action / zero-padding check, the
    `ksp7.data.DEFAULT_PLAN` == `ksp7.eval_prompt.DEFAULT_PLAN` cross-check, `KSP7Policy.num_available_actions()`
    (inherited), the dtype/device of the prompt tensors (`ksp7_prompt_to_torch`: rgb float32 [0,1] CHW, low-dim
    float32, metadata int64/float32 with batch 1) and that the compiled prompt matches a training prompt of the same
    demo (compare `ksp7_prompt` frames with `ksp7.data.ksp7_prompt` for an identity prompt). Smoke: `ksp7_t` has one
    row per call, `ksp7_K` = `ksp_compiled.K`, no `ksp7_summary.mapping_error`, `ksp7_belief` rows + done sum to 1.
    Key swap: the swap pass saves/restores `encoder.compiled / belief / transition / trace / progress` and the torch
    CPU + current-CUDA RNG — verify that a `--key-swap` run reproduces the success / `first_action` of the run without
    it (same seed) exactly.
