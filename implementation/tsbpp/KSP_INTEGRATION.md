# KSP generated data in the tsbpp data pipeline

This note covers training on KSP-generated data (EC recovery demos, B2 detour demos, Tier-2 feasibility labels; see `implementation/ksp/datagen/README.md`). It applies to:

* `hdf5_replay.py`
* `canonical_libero_dataset.py`
* `cross_episode_batching.py`

**Every new behaviour is opt-in.** With none of the new arguments set, and only natural manifests, the code runs exactly as before, bit for bit. The backward-compatibility argument is below.

## 1. Manifest fields and `EpisodeRef`

Generated canonical manifests (`ksp.datagen.publish`) carry two per-episode fields:

| manifest episode field | `EpisodeRef` field | default | meaning |
|---|---|---|---|
| `is_task_error_correction` | `is_error_correction` | `False` | EC recovery demo. **Query-only**: never a prompt (upstream sampler semantics). |
| `prompt_only` | `prompt_only` | `False` | B2 detour demo. **Prompt-only**: never a query row. |

Rules:
* The two flags are mutually exclusive.
* A flagged episode must have role `train`.
* Natural manifests never contain either field, so their refs are unchanged.

`Hdf5ReplayView` adds replay meta arrays (bool, in episode order, which is also task-segment order) **only when needed**:

* If any chosen episode is EC, it adds `meta['is_task_error_correction']` and `meta['is_episode_error_correction']`.
* If any chosen episode is prompt-only, it adds `meta['is_task_prompt_only']`.

A natural-only view therefore keeps `replay.is_task_error_correction is None`, and its meta dict is unchanged.

Once the EC array exists, the existing filters exclude EC segments from every prompt pool:

* the upstream `SequenceSampler` pair prompting, including `only_prompt` views;
* R1 `_distinct_episode_prompt_indices`;
* `CrossEpisodeBatchedByTaskDataset`.

There is one upstream side effect. EC segments use `action_padding_error_correction`, which `LiberoReplayImageDataset` never passes, so it is `False`. EC query windows near the end of a segment are therefore **not padded**: an EC segment of logical length L yields L − 15 query rows when the horizon is 16. This matches upstream's documented EC intent (`config/task/umi.yaml`).

The EC tail is not lost. Generated EC demos end with upstream's success settle plus 20 padding steps, so their final actions are still supervised inside earlier windows. Natural segments keep `action_padding` (`true` in `libero_defaults.yaml`).

## 2. New `CanonicalLiberoDataset` arguments (Hydra keys under `task.dataset`)

| key | default | effect |
|---|---|---|
| `generated_manifest_paths` | `None` | List of `{path, sha256}` for generated manifests. Each SHA256 is verified, and the manifest must be `ksp_generated` with split `train`. Their episodes are appended **after** the natural episodes, train role only. Manifests for tasks outside `task_uids` are ignored. `path_overrides` never applies to them. |
| `generated_train_episode_uids` | `None` | Optional subset of generated UIDs. `None` means all generated episodes of the selected tasks. |
| `extra_causal_sidecars` | `None` | R1 only. List of `{manifest, sha256}`. A bundle with `evidence_type == ksp_generated_post_action_v1` loads as `GeneratedPostActionContract`; any other as `CausalReplayContract`. All are united with the natural `causal_sidecar_manifest` via `MultiCausalReplayContract`. Its `.sha256` is a combined pin. Setting this key under R0 is an error. |
| `prompt_only_prompt_prob` | `None` | Prompt pool weighting, natural vs prompt-only. `None` is uniform over eligible prompt segments (today's rule). A value p in [0,1] draws prompt-only segments with total probability p and natural ones with 1−p, uniform within each pool. It falls back to uniform when a task lacks either pool. Used by R1 strict pairs (numpy RNG, same draw call) and by the R1 shared-prompt batching (torch RNG). The native R0 `BatchedByTaskDataset` stays uniform. |
| `feasibility_sidecar_manifest`, `feasibility_sidecar_sha256` | `None` | Tier-2 labels (`ksp.datagen.feasibility_sidecar`). Both are required together. When set, every query sample gets `action_feasible`; see §4. |
| `normalizer_episodes` | `"all"` | `"all"` fits the normalizer on every train episode, the current behaviour, which with generated data includes EC and B2. `"natural"` fits it on natural train episodes only, for both the train and val datasets. |
| `expected_train_demos` | `20` | Now also accepts `None`, which skips the train quota (Tier 2's variable per-task counts). Quotas count **natural** episodes only. Generated episodes never count, and must live in a different file from the natural canonical file, with the same language. |

The one-file / one-language check and the 20/5 natural quotas still apply to `manifest_paths`. Passing a manifest with EC or prompt-only episodes through `manifest_paths` is rejected.

Prompt-only rows are removed from `sampler.indices` whenever the rows are rebuilt:

* after `__init__`;
* in `shuffle_data_ordering`, on both the strict and the native pair paths.

Native row-aligned `prompt_indices` are filtered with the same mask. `only_prompt` views keep prompt-only segments as prompt candidates. Sequence prompting with prompt-only data raises `NotImplementedError`.

## 3. Shared-prompt batching (`CrossEpisodeBatchedByTaskDataset`)

The constructor now enforces three things:

* no query row is prompt-only;
* the query and prompt views have equal `prompt_only_prompt_prob`;
* per task, it precomputes weights only when weighting applies.

`__getitem__` draws the prompt through `_choose_prompt(task_name)`:

* Unweighted, it calls the same `torch.randint(0, len(prompt_indices), (1,))` as before.
* Weighted, it calls `torch.multinomial(weights, 1)`. This uses the same torch RNG.

**Action for `ksp/data/ksp_batching.py`.** `KSPCrossEpisodeBatchedByTaskDataset` copies `__getitem__`. It must:

1. replace its `torch.randint(...)` line with `choice = self._choose_prompt(task_name)`;
2. set `supports_weighted_prompt_choice = True`.

Until it does, constructing it with prompt weighting active raises a `ValueError`. It does not silently fall back to uniform. Without weighting it works unchanged.

## 4. `action_feasible` (Tier 2)

`action_feasible` is a float32 `(horizon,)` array per query sample, which the default and `collate_prompts` collation turn into `(B, 16)`. It is a top-level key next to `action`. Prompt-only views and goal-image samples do not get it. It is built as follows:

1. Build one logical bool array in replay order with `ksp.datagen.feasibility_sidecar.build_logical_feasibility`:
   * R0 takes the raw labels.
   * R1 takes `raw[act_source_index]`, exactly like the R1 `action` array.
   * Episodes absent from the sidecar are all-feasible (1).
   * The sidecar's `task_uid` and length are checked against each episode.
2. For a query row `(within, episode, task)`, take the native action window: `logical[s : min(e, s + (H−1)·down + 1) : down]` with `s = task_data_ends[task] − task_lengths[task] + within` and `e = task_data_ends[task]`.

**Padding decision.** Padded steps **repeat the last real label**; they are not forced to 0. BPP's `action_padding` repeats the last action, and the native loss supervises all 16 steps, padded ones included, with no pad mask. A padded step is that same last action again, so it gets that action's label.

Forcing padded steps to 0 would change the loss weighting relative to the unmasked baselines at every episode end, a confound unrelated to feasibility. With repetition, KSP's masked loss differs from BPP's only at infeasible actions. The cost is that a feasible last action counts up to 15 extra times near an episode end, exactly as it already does for every BPP baseline.

## 5. Selection: the same data for every method

`tools/trainers/train_bpp_formal.py` is unchanged. The KSP launcher extends its selection:

```python
from train_bpp_formal import selection_from_snapshot
from tsbpp.canonical_libero_dataset import extend_selection_with_generated, KSP_SELECTION_DATASET_KEYS

selected = extend_selection_with_generated(
    selection_from_snapshot(plan, natural_time_sidecar, suite),
    [{"path": f"{DATA}/ksp_gen/ec_v1/publication_ec.json", "sha256": EC_PUB_SHA},
     {"path": f"{DATA}/ksp_gen/b2_v1/publication_b2.json", "sha256": B2_PUB_SHA}])   # omit B2 if the probe said no-go
data = cfg.task.dataset
for key in ('manifest_paths', 'task_uids', 'train_episode_uids', 'expected_train_demos',
            'expected_val_demos', 'time_protocol', 'causal_sidecar_manifest', 'causal_sidecar_sha256'):
    data[key] = selected[key]                       # unchanged R1 keys
for key in KSP_SELECTION_DATASET_KEYS:              # generated_manifest_paths, generated_train_episode_uids,
    data[key] = selected[key]                       # extra_causal_sidecars (None when nothing applies)
data.prompt_only_prompt_prob = 0.5                  # design 50/50 natural/detour prompts (only matters with B2)
data.normalizer_episodes = 'all'                    # or 'natural': decide once, identical for every method
# Tier 2 only:
# data.feasibility_sidecar_manifest = f"{DATA}/ksp_gen/feasibility_comb_v1/manifest.json"
# data.feasibility_sidecar_sha256 = "<sha256 of that manifest>"
# data.expected_train_demos = None                  # if the Tier-2 subset has variable per-task counts
```

What `extend_selection_with_generated` does:

* re-hashes each publication file, each manifest it uses, and each time sidecar;
* uses only manifests of the selection's task UIDs;
* rejects UIDs that are not new train UIDs;
* records receipts in `generated_publications` and `generated_episode_counts`.

Use the **same extended selection for every KSP variant and every baseline**. Include it in `training_state.protocol.selection_sha256`.

Two more launcher notes:

* **Frozen sources.** `train_bpp_formal.prepare` copies only `implementation/tsbpp` into `run_sources/`. The new paths import `ksp.datagen.generated_time_contract`, `ksp.datagen.feasibility_sidecar` and `ksp.datagen.constants` lazily, only when the corresponding keys are set. The KSP launcher must freeze and pin `implementation/ksp/datagen` as well.
* **R1 contract pin.** With extra sidecars, `causal_contract.sha256` is the combined pin, not the natural sidecar SHA. Record both the natural `causal_sidecar_sha256` and the `extra_causal_sidecars` SHAs in the protocol.

## 6. Backward compatibility (R1 baseline reproducibility)

With every new key at its default and natural manifests only:

* `EpisodeRef` flags are `False`. Natural manifests have no such fields, and equality and hash are unchanged between refs built the same way. `generated_flag_meta` returns `{}`, so the replay meta and `is_task_error_correction` (`None`) are identical, and all upstream sampler branches are identical.
* `select_experiment_episodes` takes the original code path and returns the same tuple. The new checks only reject flagged refs, which natural manifests cannot produce. `expected_train_demos=None` was previously an error.
* No causal contract other than `CausalReplayContract(manifest, expected_sha256=...)` is built.
* `filter_prompt_only_queries` returns immediately when `is_task_prompt_only` is absent, so `sampler.indices` and native `prompt_indices` are untouched.
* `_distinct_episode_prompt_indices` makes the identical `rng.choice(eligible, size, replace=True)` call. It is unaffected by `prompt_only_prompt_prob` without prompt-only meta.
* `CrossEpisodeBatchedByTaskDataset._choose_prompt` makes the identical `torch.randint` call, so the torch RNG stream is unchanged.
* `__getitem__` adds no key.
* `get_normalizer` takes the original branches.
* Any ksp import happens only when a new key is set.

## 7. Tests (run on the server)

```bash
CODE=/home/guanchenhao/TS_BPP; BPP=/home/guanchenhao/BPP; PY=/data/guanchenhao/envs/bpp-cu128/bin/python
export PYTHONPATH=$CODE/implementation:$CODE/tools:$BPP:$BPP/deps/LIBERO:$BPP/deps/robomimic
# 1. the existing suite must still pass, i.e. same result as before this change (canonical hooks, cross-episode batching, causal replay, ...)
$PY -B -m unittest discover -s $CODE/implementation/tests -v
# 2. new numpy-only checks (also run in the sandbox with stubs) + server round trips (skip without h5py/torch/BPP/LIBERO)
cd $CODE/implementation && $PY -B -m pytest -q ksp/tests/test_tsbpp_integration_pure.py ksp/tests/test_tsbpp_integration_server.py
# 3. datagen tests, incl. the raw -> canonical -> sidecar -> Hdf5ReplayView R1 round trip
KSP_BPP_ROOT=$BPP $PY -m pytest -q $CODE/implementation/ksp/tests -k datagen
```

`test_tsbpp_integration_server.py` covers:

* natural-only views are unchanged in R0 and R1, strict and native pairs, across epoch shuffles, including the torch draw sequence;
* in R0 and R1, EC is never a prompt, prompt-only is never a query and still serves as a prompt, and EC rows are unpadded;
* validation views have no generated meta;
* weighted vs uniform prompt shares in the shared-prompt batching, plus the subclass guard;
* `action_feasible` alignment checked against the actual `action` values, including padding, in R0, R1 and the shared-prompt batches;
* `normalizer_episodes="natural"` equals the natural-only normalizer.

## 8. Relocation-augmented episodes (K11, EXEC-FIX aug plumbing, Fable 2026-10-20 b)

`tools/ksp11/train_ksp11.py --aug-root ROOT [--aug-256-root R256] [--aug-labels-root L] [--aug-query-frac 0.5]
[--aug-prompt-frac 0.5] [--aug-epoch-rows natural] [--aug-normalizer natural]` adds the episodes of
`ROOT/<rel>.manifest.json` (`tools/ksp11/gen_aug_demos.py`) for every selected train task through the generated-data
keys of §2 (run-local derived manifests with `ksp_generated: true`, sha256-pinned) plus four dataset keys, all `None` by
default (unchanged code path):

| key | effect |
|---|---|
| `aug_query_frac` | per task with both pools, each query row comes from the aug pool with this probability (`tsbpp.aug_pool.choose_query_rows`, torch RNG, uniform over the pool's eligible frames, unshuffled inner loader) |
| `aug_prompt_frac` | prompt pool weighting originals vs aug (`aug_choice_weights` -> `_choose_prompt`); cannot be combined with `prompt_only_prompt_prob` weighting on the same task |
| `aug_epoch_rows` | `natural`: the balanced epoch plan counts natural query rows only (same steps per epoch as without aug); `all`: native |
| `normalizer_episodes` | the launcher sets `natural` by default (normalizer of the run without aug) |

R1 time indices of the aug episodes come from a run-local `k11_relocation_aug_time_v1` bundle (`tsbpp.aug_time_contract`,
via `extra_causal_sidecars`; the natural reviewed sidecar is unchanged and still covers every original). The layout is
detected per aug file at preparation: `gen_aug_demos` records obs BEFORE the action (`obs_before_action`: obs t with
action t, L steps), the natural files obs AFTER it (post-action indices). Subclasses of
`CrossEpisodeBatchedByTaskDataset` that override `__getitem__` must draw query rows with `_choose_queries` and set
`supports_aug_query_choice = True` (ksp9 / ksp11 do); otherwise construction with aug rows raises.
