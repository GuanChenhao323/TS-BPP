"""Isolated native-BPP dataset hook for fixed canonical HDF5 partitions.

R0 retains the native BPP convention. R1 is an explicit, hash-pinned virtual
post-action view, limited to episodes present in its reviewed time sidecar.

Optional KSP generated data (see KSP_INTEGRATION.md) is strictly opt-in: with
none of the generated_*/extra_*/feasibility_*/prompt_only_* arguments set, every
code path below is the unchanged R0/R1 behaviour.
"""

import copy
import json
from numbers import Real
from pathlib import Path
from urllib.parse import quote

import numpy as np
import torch

from behavior_prompting.train_network.dataset.base_dataset import BaseDataset
from behavior_prompting.train_network.dataset.libero_replay_image_dataset import LiberoReplayImageDataset

from tsbpp.hdf5_replay import Hdf5ReplayView, episode_refs_from_manifests
from tsbpp.causal_replay import CausalReplayContract, TIME_PROTOCOLS, _verified_bytes
# EXEC-FIX aug plumbing (Fable 2026-10-20 b): relocation-augmented episodes as a second pool (pure numpy helpers)
from tsbpp.aug_pool import AUG_EPOCH_ROWS, validate_aug_frac, validate_aug_task_weight
from tsbpp.aug_time_contract import AUG_TIME_EVIDENCE_TYPE, AugTimeContract


PROMPT_ONLY_META = "is_task_prompt_only"
GENERATED_TIME_EVIDENCE_TYPE = "ksp_generated_post_action_v1"  # ksp.datagen.constants.TIME_EVIDENCE_TYPE
NORMALIZER_EPISODES = ("all", "natural")
# Dataset constructor keys added by extend_selection_with_generated; a launcher
# copies these from the extended selection into cfg.task.dataset.
KSP_SELECTION_DATASET_KEYS = ("generated_manifest_paths", "generated_train_episode_uids", "extra_causal_sidecars")


def _pinned_file(entry, key):
    """(path, sha256) from {key: path, 'sha256': digest} (dict/DictConfig) or a 2-sequence."""
    if hasattr(entry, "keys"):
        return str(entry[key]), str(entry["sha256"])
    if isinstance(entry, (str, bytes)) or len(entry) != 2:
        raise ValueError(f"Expected {{{key!r}: ..., 'sha256': ...}} or a (path, sha256) pair")
    return str(entry[0]), str(entry[1])


def _pinned_list(entries, name):
    if entries is None or isinstance(entries, (str, bytes)) or hasattr(entries, "keys"):
        raise ValueError(f"{name} must be a sequence of pinned (path, sha256) entries")
    return list(entries)


def generated_episode_refs(generated_manifest_paths):
    """EpisodeRefs from SHA256-pinned generated (ksp_generated) canonical manifests.

    Each entry is {'path': manifest, 'sha256': digest}. Relative canonical paths
    resolve beside their manifest. Natural path_overrides never apply here.
    """
    records = []
    for entry in _pinned_list(generated_manifest_paths, "generated_manifest_paths"):
        path, digest = _pinned_file(entry, "path")
        record = json.loads(_verified_bytes(path, digest))
        if record.get("ksp_generated") is not True or record.get("split") != "train":
            raise ValueError(f"Not a train-split ksp_generated canonical manifest: {path}")
        canonical = record.get("canonical_path") or record.get("canonical", {}).get("path")
        if not canonical:
            raise ValueError(f"No canonical HDF5 path in generated manifest {path}")
        canonical = Path(canonical)
        if not canonical.is_absolute():
            canonical = Path(path).resolve().parent / canonical
        records.append(dict(record, canonical_path=str(canonical)))
    return episode_refs_from_manifests(records)


def build_causal_contract(causal_sidecar_manifest, causal_sidecar_sha256, extra_causal_sidecars=None):
    """The reviewed natural contract, optionally united with further pinned sidecars.

    Extra bundles with evidence_type ksp_generated_post_action_v1 load as
    GeneratedPostActionContract, any other as a reviewed CausalReplayContract;
    all are combined with ksp.datagen MultiCausalReplayContract (disjoint UIDs,
    combined SHA pin). Without extras this is exactly the previous contract.
    """
    natural = CausalReplayContract(causal_sidecar_manifest, expected_sha256=causal_sidecar_sha256)
    if extra_causal_sidecars is None:
        return natural
    from ksp.datagen.generated_time_contract import GeneratedPostActionContract, MultiCausalReplayContract
    contracts = [natural]
    for entry in _pinned_list(extra_causal_sidecars, "extra_causal_sidecars"):
        path, digest = _pinned_file(entry, "manifest")
        evidence = json.loads(_verified_bytes(path, digest)).get("evidence_type")
        if evidence == AUG_TIME_EVIDENCE_TYPE:   # EXEC-FIX aug plumbing (Fable 2026-10-20 b)
            contracts.append(AugTimeContract(path, expected_sha256=digest))
            continue
        cls = GeneratedPostActionContract if evidence == GENERATED_TIME_EVIDENCE_TYPE else CausalReplayContract
        contracts.append(cls(path, expected_sha256=digest))
    return MultiCausalReplayContract(contracts)


def select_experiment_episodes(refs, *, task_uids, train_episode_uids,
                               expected_train_demos, expected_val_demos,
                               generated_refs=None, generated_train_episode_uids=None):
    """Validate explicit task/demo selection and fixed per-task quotas.

    ``refs`` are natural episodes: one canonical file and language per task and
    the fixed train/val quotas (``expected_train_demos=None`` skips the train
    quota, e.g. Tier 2's variable per-task counts). Optional ``generated_refs``
    (KSP EC / prompt-only demos) are train-role extras of the same task UIDs, in
    other files; they never count toward the natural quotas. They are appended
    after the natural episodes, optionally restricted to
    ``generated_train_episode_uids``.
    """
    if isinstance(task_uids, str) or not task_uids or len(set(task_uids)) != len(task_uids):
        raise ValueError("task_uids must be a nonempty sequence of distinct task UIDs")
    # expected_val_demos == 0 is a train-only selection (e.g. the full 50-demo pool); the
    # validation view is then the typed EmptyCanonicalValidationDataset, never a replay view.
    if (any(isinstance(n, bool) or not isinstance(n, int) or n < 1
            for n in ((expected_train_demos,) if expected_train_demos is not None else ()))
            or isinstance(expected_val_demos, bool) or not isinstance(expected_val_demos, int)
            or expected_val_demos < 0):
        raise ValueError("Expected train/val demo counts must be positive integers")
    if generated_refs is None and generated_train_episode_uids is not None:
        raise ValueError("generated_train_episode_uids requires generated manifests")
    tasks = set(task_uids)
    refs = tuple(e for e in refs if e.task_uid in tasks)
    if {e.task_uid for e in refs} != tasks:
        raise ValueError("Some requested task UIDs are absent from the manifests")
    if any(e.is_error_correction or e.prompt_only for e in refs):
        raise ValueError("EC/prompt-only episodes must be passed as generated manifests, not natural manifests")
    all_natural = refs
    if len({e.episode_uid for e in refs}) != len(refs):
        raise ValueError("Duplicate episode UID across manifest partitions")
    if len({(e.path, e.demo_key) for e in refs}) != len(refs):
        raise ValueError("A physical demonstration appears in multiple manifest entries")
    if train_episode_uids is not None:
        if isinstance(train_episode_uids, str) or len(set(train_episode_uids)) != len(train_episode_uids):
            raise ValueError("train_episode_uids must be a sequence of distinct episode UIDs or None")
        allowed = set(train_episode_uids)
        if not allowed <= {e.episode_uid for e in refs if e.role == "train"}:
            raise ValueError("Training filter contains an unknown, unselected-task, val, or test episode")
        refs = tuple(e for e in refs if e.role != "train" or e.episode_uid in allowed)
    for uid in task_uids:
        task_refs = [e for e in refs if e.task_uid == uid]
        if len({e.path for e in task_refs}) != 1 or len({e.language for e in task_refs}) != 1:
            raise ValueError("Each task UID must have one canonical file and one source language")
        roles = {e.role for e in task_refs}
        if "test" in roles and roles != {"test"}:
            raise ValueError("A task UID cannot belong to both training and held-out test partitions")
        if roles != {"test"}:
            for role, count in (("train", expected_train_demos), ("val", expected_val_demos)):
                if count is None:
                    continue
                actual = sum(e.role == role for e in task_refs)
                if actual != count:
                    raise ValueError(f"{uid}: expected {count} {role} episodes, found {actual}")
    if generated_refs is None:
        return refs
    generated = tuple(e for e in generated_refs if e.task_uid in tasks)
    for episode in generated:
        task_refs = [e for e in all_natural if e.task_uid == episode.task_uid]
        if episode.role != "train" or {e.role for e in task_refs} == {"test"}:
            raise ValueError(f"Generated episode {episode.episode_uid!r} must be train-role on a training task")
        if episode.path in {e.path for e in task_refs}:
            raise ValueError(f"Generated episode {episode.episode_uid!r} must live outside the natural canonical file")
        if episode.language != task_refs[0].language:
            raise ValueError(f"Generated episode {episode.episode_uid!r} has a different source language")
    if generated_train_episode_uids is not None:
        if (isinstance(generated_train_episode_uids, str)
                or len(set(generated_train_episode_uids)) != len(generated_train_episode_uids)):
            raise ValueError("generated_train_episode_uids must be a sequence of distinct episode UIDs or None")
        allowed = set(generated_train_episode_uids)
        if not allowed <= {e.episode_uid for e in generated}:
            raise ValueError("Generated training filter contains an unknown or unselected-task episode")
        generated = tuple(e for e in generated if e.episode_uid in allowed)
    if len({e.episode_uid for e in all_natural + generated}) != len(all_natural) + len(generated):
        raise ValueError("Duplicate episode UID across natural and generated manifests")
    combined = refs + generated
    if len({(e.path, e.demo_key) for e in combined}) != len(combined):
        raise ValueError("A physical demonstration appears in multiple manifest entries")
    return combined


def replay_options_from_shape_meta(shape_meta, max_open_files=8):
    rgb, lowdim = [], []
    for key, spec in shape_meta["obs"].items():
        if not spec.get("in_replay_buffer", True) or key == "task_language":
            continue
        (rgb if spec.get("type", "low_dim") == "rgb" else lowdim).append(key)
    return dict(rgb_keys=rgb, lowdim_keys=lowdim,
                include_abs_actions=shape_meta["action"]["rep"] != "delta",
                max_open_files=max_open_files)


def fixed_split_info(refs, sample_type):
    if sample_type not in {"task", "episode"}:
        raise ValueError("sample_type must be task or episode")
    return {quote(e.episode_uid, safe="/_-.") + ":" +
            (quote(e.task_uid, safe="/_-.") if sample_type == "task" else ""): e.role == "train"
            for e in refs if e.role in {"train", "val"}}


class _LanguageTokenizer:
    """Translate identity keys back to source language at the existing call site."""

    def __init__(self, tokenizer, languages):
        self.tokenizer, self.languages = tokenizer, languages

    def __call__(self, identity, *args, **kwargs):
        return self.tokenizer(self.languages[identity], *args, **kwargs)


def validate_prompt_only_prompt_prob(value):
    if value is not None and (isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value <= 1):
        raise ValueError("prompt_only_prompt_prob must be None or a probability in [0, 1]")
    return None if value is None else float(value)


def prompt_choice_weights(candidate_is_prompt_only, prompt_only_prompt_prob):
    """Prompt-choice probabilities over eligible candidates, or None for uniform.

    None (uniform, the native rule) unless a probability is configured AND the
    candidates contain both natural and prompt-only segments; then the two pools
    get (1 - p) : p, uniform within each pool (ksp.datagen.integration semantics).
    """
    if prompt_only_prompt_prob is None:
        return None
    flags = np.asarray(candidate_is_prompt_only, dtype=np.bool_)
    n_prompt_only = int(flags.sum())
    n_natural = len(flags) - n_prompt_only
    if n_prompt_only == 0 or n_natural == 0:
        return None
    weights = np.where(flags, prompt_only_prompt_prob / n_prompt_only, (1.0 - prompt_only_prompt_prob) / n_natural)
    return weights / weights.sum()


def filter_prompt_only_queries(sampler, is_task_prompt_only):
    """Drop sampler query rows whose segment is prompt-only (in place).

    Applies to native (N, 3) rows of query views; only_prompt / goal-image views
    have no query rows. Row-aligned native pair ``prompt_indices`` are filtered
    with the same mask, so every kept query keeps its native prompt.
    """
    if is_task_prompt_only is None or sampler.only_prompt or sampler.only_goal_image:
        return
    if sampler.use_prompting and sampler.prompt_sample_mode != "pair":
        raise NotImplementedError("Prompt-only episodes are supported with pair prompting only")
    indices = np.asarray(sampler.indices)
    if indices.ndim != 2 or indices.shape[1] != 3:
        raise ValueError("Expected native (N, 3) query rows")
    if not len(indices):
        return
    # Canonical views have one segment per episode, so task and episode indices agree.
    column = 2 if sampler.sample_type == "task" else 1
    keep = ~np.asarray(is_task_prompt_only, dtype=np.bool_)[indices[:, column].astype(np.int64)]
    prompt_indices = getattr(sampler, "prompt_indices", None)
    if sampler.use_prompting and prompt_indices is not None and len(prompt_indices) == len(indices):
        sampler.prompt_indices = np.asarray(prompt_indices)[keep]
    sampler.indices = indices[keep]


def _distinct_episode_prompt_indices(sampler, *, role, seed, prompt_only_prompt_prob=None):
    """R1 pair assignment over native query indices, with no data reads.

    Eligibility retains the native segment mask and full/non-EC prompt rule.
    Exclusion uses source episode UID, rather than segment index or language.
    Sampling is uniform over eligible segments, like the native pair sampler.
    Canonical LIBERO currently has exactly one full-task segment per episode.
    With prompt-only segments and prompt_only_prompt_prob set, the same numpy
    draw instead uses prompt_choice_weights (natural vs prompt-only pools).
    """
    replay = sampler.replay_buffer
    episode_uids = np.asarray(replay.meta["episode_uids"])
    episode_tasks = np.asarray(replay.meta["task_uids"])
    episode_roles = np.asarray(replay.meta["episode_roles"])
    task_to_episode = np.asarray(sampler.task_to_episode_idxs)
    mask = np.asarray(sampler.mask)
    if mask.dtype != np.bool_ or mask.shape != (replay.n_tasks,):
        raise ValueError("strict_distinct_episode requires a bool native task-segment mask")
    candidate_mask = mask & (episode_roles[task_to_episode] == role)
    is_ec = replay.is_task_error_correction
    if is_ec is not None:
        candidate_mask &= ~np.asarray(is_ec).astype(bool)
    indices = np.asarray(sampler.indices)
    prompt_indices = np.empty(len(indices), dtype=np.int64)
    if not len(indices):
        return prompt_indices
    query_episodes = indices[:, 1].astype(np.int64, copy=False)
    query_tasks = indices[:, 2].astype(np.int64, copy=False)
    if (not np.array_equal(task_to_episode[query_tasks], query_episodes)
            or not mask[query_tasks].all() or not (episode_roles[query_episodes] == role).all()):
        raise ValueError("Native query indices disagree with the selected episode role or segment mask")
    prompt_only = replay.meta.get(PROMPT_ONLY_META)
    if prompt_only is not None:
        prompt_only = np.asarray(prompt_only, dtype=np.bool_)
        if prompt_only[query_tasks].any():
            raise ValueError("Prompt-only segments must never be query rows")
    rng = np.random.default_rng(seed=seed)
    candidate_groups = {}
    eligible_by_episode = {}
    # Native queries are contiguous within each episode. Process runs rather
    # than expanding long Unicode task UIDs to millions of per-step entries.
    starts = np.r_[0, np.flatnonzero(query_episodes[1:] != query_episodes[:-1]) + 1]
    ends = np.r_[starts[1:], len(indices)]
    for start, end in zip(starts, ends):
        episode = query_episodes[start]
        task_uid = episode_tasks[episode]
        if task_uid not in candidate_groups:
            candidate_groups[task_uid] = np.flatnonzero(
                candidate_mask & (episode_tasks[task_to_episode] == task_uid))
        if episode not in eligible_by_episode:
            candidates = candidate_groups[task_uid]
            eligible_by_episode[episode] = candidates[
                episode_uids[task_to_episode[candidates]] != episode_uids[episode]]
        eligible = eligible_by_episode[episode]
        if not len(eligible):
            raise ValueError(
                f"strict_distinct_episode: task {task_uid!r}, role {role!r}, query episode "
                f"{episode_uids[episode]!r} has no different-UID prompt after the native mask "
                "and non-EC filters; provide another eligible episode in this task and role"
            )
        weights = (None if prompt_only is None else
                   prompt_choice_weights(prompt_only[eligible], prompt_only_prompt_prob))
        if weights is None:
            prompt_indices[start:end] = rng.choice(eligible, size=end - start, replace=True)
        else:
            prompt_indices[start:end] = rng.choice(eligible, size=end - start, replace=True, p=weights)
    return prompt_indices


def logical_action_feasibility(replay, feasibility_sidecar_manifest, feasibility_sidecar_sha256):
    """Per-step feasibility labels aligned with ``replay['action']`` (bool, logical order).

    Uses ksp.datagen.feasibility_sidecar: R0 takes the raw labels, R1 takes
    raw[act_source_index] exactly like the R1 action array; episodes absent from
    the sidecar are all-feasible.
    """
    from ksp.datagen.feasibility_sidecar import build_logical_feasibility, load_feasibility_sidecar
    sidecar = load_feasibility_sidecar(feasibility_sidecar_manifest, feasibility_sidecar_sha256)
    for episode in replay.episodes:
        row = sidecar.rows.get(episode.episode_uid)
        if row is not None and (row.get("task_uid", episode.task_uid) != episode.task_uid
                                or row["length"] != episode.length):
            raise ValueError(f"Feasibility sidecar disagrees with episode {episode.episode_uid!r}")
    logical = build_logical_feasibility(replay.episodes, sidecar, replay._causal_indices)
    if len(logical) != int(np.sum(replay.logical_episode_lengths)):
        raise ValueError("Feasibility labels are not aligned with the replay action array")
    return logical


def action_feasibility_window(logical, start, end, horizon, down_sample):
    """Mirror of the native sampler action slice + padding (repeat the last entry)."""
    stop = min(end, start + (horizon - 1) * down_sample + 1)
    window = logical[start:stop:down_sample]
    if len(window) < horizon:
        window = np.concatenate([window, np.repeat(window[-1:], horizon - len(window))])
    return window


class CanonicalLiberoDataset(LiberoReplayImageDataset):
    def __init__(self, *, manifest_paths, task_uids, role, train_episode_uids,
                 shape_meta, expected_train_demos=20, expected_val_demos=5,
                 path_overrides=None, max_open_files=8, replay_buffer=None,
                 training_split_info=None, val_ratio=0.0,
                 strict_distinct_episode=False, time_protocol="r0_native",
                 causal_sidecar_manifest=None, causal_sidecar_sha256=None,
                 generated_manifest_paths=None, generated_train_episode_uids=None,
                 extra_causal_sidecars=None, prompt_only_prompt_prob=None,
                 feasibility_sidecar_manifest=None, feasibility_sidecar_sha256=None,
                 normalizer_episodes="all", aug_query_frac=None, aug_prompt_frac=None, aug_epoch_rows=None,
                 aug_task_weight=None, **native_args):
        if time_protocol not in TIME_PROTOCOLS:
            raise ValueError("time_protocol must be r0_native or r1_post_action")
        prompt_only_prompt_prob = validate_prompt_only_prompt_prob(prompt_only_prompt_prob)
        # EXEC-FIX aug plumbing (Fable 2026-10-20 b): with any aug_* key set, the generated episodes ARE the
        # relocation-aug pool (every generated manifest must be an aug manifest); all None = the unchanged code path.
        aug_query_frac = validate_aug_frac(aug_query_frac, "aug_query_frac")
        aug_prompt_frac = validate_aug_frac(aug_prompt_frac, "aug_prompt_frac")
        aug_task_weight = validate_aug_task_weight(aug_task_weight)   # Screen D amendment (Fable 2026-10-20 08:01)
        if aug_task_weight is not None and aug_epoch_rows != "natural":
            raise ValueError("aug_task_weight needs aug_epoch_rows='natural' (fixed epoch length)")
        aug_active = aug_query_frac is not None or aug_prompt_frac is not None or aug_epoch_rows is not None
        if aug_active:
            if aug_epoch_rows not in AUG_EPOCH_ROWS:
                raise ValueError(f"aug_epoch_rows must be one of {AUG_EPOCH_ROWS} when aug sampling is configured")
            if generated_manifest_paths is None:
                raise ValueError("aug_* sampling keys require the aug manifests in generated_manifest_paths")
            for entry in _pinned_list(generated_manifest_paths, "generated_manifest_paths"):
                path, digest = _pinned_file(entry, "path")
                if not isinstance(json.loads(_verified_bytes(path, digest)).get("aug"), dict):
                    raise ValueError(f"aug_* sampling: {path} is not a relocation-aug manifest (no 'aug' record)")
        if normalizer_episodes not in NORMALIZER_EPISODES:
            raise ValueError("normalizer_episodes must be 'all' or 'natural'")
        if (feasibility_sidecar_manifest is None) != (feasibility_sidecar_sha256 is None):
            raise ValueError("A feasibility sidecar requires both its manifest and explicit SHA256")
        if time_protocol == "r0_native":
            if (causal_sidecar_manifest is not None or causal_sidecar_sha256 is not None
                    or extra_causal_sidecars is not None):
                raise ValueError("Causal sidecars require explicitly selecting r1_post_action")
            causal_contract = None
        else:
            if causal_sidecar_manifest is None or causal_sidecar_sha256 is None:
                raise ValueError("R1 requires a reviewed causal_sidecar_manifest and its explicit SHA256")
            goal_image = shape_meta["obs"].get("goal_image")
            if native_args.get("only_goal_image", False) or (goal_image is not None and not goal_image.get("ignore_by_policy", False)):
                raise ValueError("R1 goal-image sampling needs the independent terminal endpoint; native virtual-end goal images are unsupported")
            if extra_causal_sidecars is None:
                causal_contract = CausalReplayContract(causal_sidecar_manifest, expected_sha256=causal_sidecar_sha256)
            else:
                causal_contract = build_causal_contract(causal_sidecar_manifest, causal_sidecar_sha256,
                                                        extra_causal_sidecars)
        if not isinstance(strict_distinct_episode, bool):
            raise ValueError("strict_distinct_episode must be an explicit bool")
        if strict_distinct_episode:
            if (not shape_meta.get("use_prompting", False) or shape_meta.get("prompt_sample_mode") != "pair"
                    or native_args.get("sample_type", "episode") != "task"):
                raise ValueError("strict_distinct_episode requires task sampling with pair prompting")
            if native_args.get("only_prompt", False) or native_args.get("only_goal_image", False):
                raise ValueError(
                    "strict_distinct_episode requires query/prompt pairs; native only_prompt/shared-prompt "
                    "sampling cannot exclude query episodes and needs a batch-aware adapter"
                )
        if role not in {"train", "val"}:
            raise ValueError("Training dataset role must be train or val; runner owns test prompts")
        selection_args = dict(task_uids=task_uids, train_episode_uids=train_episode_uids,
                              expected_train_demos=expected_train_demos, expected_val_demos=expected_val_demos)
        generated_uids = frozenset()
        if generated_manifest_paths is not None:
            generated = generated_episode_refs(generated_manifest_paths)
            generated_uids = frozenset(e.episode_uid for e in generated)
            selection_args.update(generated_refs=generated,
                                  generated_train_episode_uids=generated_train_episode_uids)
        elif generated_train_episode_uids is not None:
            raise ValueError("generated_train_episode_uids requires generated_manifest_paths")
        refs = select_experiment_episodes(
            episode_refs_from_manifests(manifest_paths, path_overrides=path_overrides), **selection_args)
        generated_uids = generated_uids & {e.episode_uid for e in refs}
        if any(e.role == "test" for e in refs):
            raise ValueError("Held-out task UIDs must not appear in a training dataset")
        sample_type = native_args.get("sample_type", "episode")
        split = fixed_split_info(refs, sample_type)
        if training_split_info is not None and dict(training_split_info) != split:
            raise ValueError("Supplied training split disagrees with fixed manifest roles/selection")
        languages = {quote(e.task_uid, safe="/_-."): e.language for e in refs}
        if not shape_meta["obs"]["task_language"].get("ignore_by_policy", False):
            if any(language is None for language in languages.values()):
                raise ValueError("Language-conditioned training requires source language in every manifest")
        options = replay_options_from_shape_meta(shape_meta, max_open_files)
        options.update(time_protocol=time_protocol, causal_contract=causal_contract)
        expected_refs = tuple(e for e in refs if e.role == role)
        if replay_buffer is None:
            replay_buffer = Hdf5ReplayView(refs, roles=(role,), task_uids=task_uids, **options)
        elif not isinstance(replay_buffer, Hdf5ReplayView) or replay_buffer.episodes != expected_refs:
            raise ValueError("Reused replay buffer differs from the requested task/role/demo selection")
        elif (replay_buffer.time_protocol != time_protocol or (causal_contract is not None and
                replay_buffer.causal_contract.sha256 != causal_contract.sha256)):
            raise ValueError("Reused replay buffer differs from the requested time protocol or sidecar")
        elif causal_contract is not None:
            for episode in expected_refs:
                causal_contract.validate_episode(episode)
        self.role = role
        self.time_protocol = time_protocol
        self.strict_distinct_episode = strict_distinct_episode
        self._experiment_refs = refs
        self._fixed_split = split
        self._replay_options = options
        self._task_uids = tuple(task_uids)
        self._constructor = dict(manifest_paths=manifest_paths, task_uids=task_uids,
                                 train_episode_uids=train_episode_uids, shape_meta=shape_meta,
                                 expected_train_demos=expected_train_demos,
                                 expected_val_demos=expected_val_demos, path_overrides=path_overrides,
                                 max_open_files=max_open_files,
                                 time_protocol=time_protocol, causal_sidecar_manifest=causal_sidecar_manifest,
                                 causal_sidecar_sha256=causal_sidecar_sha256,
                                 strict_distinct_episode=strict_distinct_episode,
                                 generated_manifest_paths=generated_manifest_paths,
                                 generated_train_episode_uids=generated_train_episode_uids,
                                 extra_causal_sidecars=extra_causal_sidecars,
                                 prompt_only_prompt_prob=prompt_only_prompt_prob,
                                 feasibility_sidecar_manifest=feasibility_sidecar_manifest,
                                 feasibility_sidecar_sha256=feasibility_sidecar_sha256,
                                 normalizer_episodes=normalizer_episodes, **native_args)
        if aug_active:   # EXEC-FIX aug plumbing (Fable 2026-10-20 b): only then, so the natural constructor is unchanged
            self._constructor.update(aug_query_frac=aug_query_frac, aug_prompt_frac=aug_prompt_frac,
                                     aug_epoch_rows=aug_epoch_rows)
            if aug_task_weight is not None:
                self._constructor.update(aug_task_weight=aug_task_weight)
        self._generated_uids = generated_uids
        self.aug_query_frac, self.aug_prompt_frac = aug_query_frac, aug_prompt_frac
        self.aug_epoch_rows = aug_epoch_rows
        self.aug_task_weight = aug_task_weight
        self.prompt_only_prompt_prob = prompt_only_prompt_prob
        self.normalizer_episodes = normalizer_episodes
        # Each role already has its own logical buffer. Parent val_ratio=0 selects
        # every entry of that role; it never randomly repartitions the manifests.
        super().__init__(shape_meta=shape_meta, replay_buffer=replay_buffer,
                         training_split_info=None, val_ratio=0.0, **native_args)
        # None for natural-only views: no query row is ever removed.
        prompt_only = self.replay_buffer.meta.get(PROMPT_ONLY_META)
        self._is_task_prompt_only = None if prompt_only is None else np.asarray(prompt_only, dtype=np.bool_)
        filter_prompt_only_queries(self.sampler, self._is_task_prompt_only)
        # EXEC-FIX aug plumbing (Fable 2026-10-20 b): per replay task segment, True = relocation-aug episode (None
        # without aug keys). Read by CrossEpisodeBatchedByTaskDataset; the strict per-row pairs below stay uniform.
        self._is_task_aug = None
        if aug_active:
            episode_uids = np.asarray(self.replay_buffer.meta["episode_uids"])
            segments = episode_uids[np.asarray(self.sampler.task_to_episode_idxs, dtype=np.int64)]
            self._is_task_aug = np.fromiter((str(u) in generated_uids for u in segments), dtype=np.bool_,
                                            count=len(segments))
        if self.strict_distinct_episode:
            self.sampler.prompt_indices = _distinct_episode_prompt_indices(
                self.sampler, role=self.role, seed=self.sampler_kwargs["seed"],
                prompt_only_prompt_prob=self.prompt_only_prompt_prob)
        if self.using_language:
            self.clip_tokenizer = _LanguageTokenizer(self.clip_tokenizer, languages)
        self._action_feasible = (None if feasibility_sidecar_manifest is None else logical_action_feasibility(
            self.replay_buffer, feasibility_sidecar_manifest, feasibility_sidecar_sha256))

    def __getitem__(self, idx):
        item = super().__getitem__(idx)
        if getattr(self, "_action_feasible", None) is not None and "action" in item:
            item["action_feasible"] = torch.from_numpy(self.action_feasible_for_index(idx))
        return item

    def action_feasible_for_index(self, idx):
        """float32 (horizon,) feasibility mask for query row ``idx``, aligned with its 'action'.

        Same slice, down-sampling and end padding as the native action window:
        a padded step repeats the last real action, so it repeats that action's
        label (BPP supervises padded steps; the mask must not differ from the
        baseline loss anywhere except at infeasible actions).
        """
        within, episode, task = self.sampler.indices[idx]
        replay = self.replay_buffer
        if task is None:
            end, length = int(replay.episode_ends[int(episode)]), int(replay.logical_episode_lengths[int(episode)])
        else:
            end, length = int(replay.task_data_ends[int(task)]), int(replay.task_lengths[int(task)])
        window = action_feasibility_window(self._action_feasible, end - length + int(within), end,
                                           int(self.sampler.key_horizon["action"]),
                                           int(self.sampler.key_down_sample_steps["action"]))
        return window.astype(np.float32)

    def get_validation_dataset(self):
        if self._constructor["expected_val_demos"] == 0:
            return EmptyCanonicalValidationDataset(self)
        return type(self)(role="val", **self._constructor)

    def get_training_split_info(self):
        return dict(self._fixed_split)

    def shuffle_data_ordering(self, seed: int):
        if not self.strict_distinct_episode:
            result = super().shuffle_data_ordering(seed)
            # Rebuilt native rows include prompt-only segments again; drop them.
            filter_prompt_only_queries(self.sampler, getattr(self, "_is_task_prompt_only", None))
            return result
        # Reuse the original query construction but never reintroduce its
        # unrestricted pair assignment when refreshing an R1 epoch.
        self.sampler.setup_indices_without_prompting()
        # A failed refresh must not leave usable stale pairs from another mask.
        self.sampler.prompt_indices = np.empty(0, dtype=np.int64)
        filter_prompt_only_queries(self.sampler, getattr(self, "_is_task_prompt_only", None))
        self.sampler.prompt_indices = _distinct_episode_prompt_indices(
            self.sampler, role=self.role, seed=seed,
            prompt_only_prompt_prob=getattr(self, "prompt_only_prompt_prob", None))

    def set_ignore_prompt(self, ignore_prompt: bool):
        if self.strict_distinct_episode and ignore_prompt:
            raise ValueError(
                "strict_distinct_episode cannot ignore its paired prompt; native task-batch shared prompts "
                "bypass episode exclusion and require a batch-aware adapter"
            )
        return super().set_ignore_prompt(ignore_prompt)

    def get_all_actions(self):
        return torch.from_numpy(self.replay_buffer["action"][:])

    def get_normalizer(self, **kwargs):
        generated = getattr(self, "_generated_uids", frozenset())
        natural_only = getattr(self, "normalizer_episodes", "all") == "natural" and bool(generated)
        if self.role == "train" and not natural_only:
            return super().get_normalizer(**kwargs)
        refs = self._experiment_refs
        if natural_only:
            refs = tuple(e for e in refs if e.episode_uid not in generated)
        train_view = Hdf5ReplayView(refs, roles=("train",),
                                    task_uids=self._task_uids, **self._replay_options)
        train_dataset = copy.copy(self)
        train_dataset.replay_buffer = train_view
        try:
            return LiberoReplayImageDataset.get_normalizer(train_dataset, **kwargs)
        finally:
            train_view.close()


class EmptyCanonicalValidationDataset(BaseDataset):
    """Typed empty validation view of a train-only (expected_val_demos == 0) selection.

    The native workspace builds ``dataset.get_validation_dataset()`` unconditionally and already
    handles ``len(val_dataset) == 0`` (unshuffled empty loader, no validation loss, no val action
    MSE, train_loss checkpoint monitor). No replay view is built and no file is opened; every
    per-epoch hook is a no-op and any sample access fails.
    """

    def __init__(self, train_dataset):  # BaseDataset.__init__ only raises NotImplementedError
        if getattr(train_dataset, "role", None) != "train":
            raise ValueError("An empty validation view derives from a train-role dataset")
        self.role = "val"
        self.time_protocol = train_dataset.time_protocol
        self.strict_distinct_episode = train_dataset.strict_distinct_episode
        self.replay_buffer = None
        self._task_uids = tuple(train_dataset._task_uids)
        self._fixed_split = dict(train_dataset._fixed_split)
        self._ignore_prompt = False

    def __len__(self):
        return 0

    def __getitem__(self, idx):
        raise IndexError("Empty validation dataset (expected_val_demos == 0)")

    def get_validation_dataset(self):
        return self

    def get_training_split_info(self):
        return dict(self._fixed_split)

    def shuffle_data_ordering(self, seed: int):
        return None

    def requires_epoch_shuffle(self):
        return False

    def is_multi_task(self):
        return len(self._task_uids) > 1

    def get_unique_task_name_to_dataset_indices(self):
        return {}

    def set_ignore_prompt(self, ignore_prompt: bool):
        self._ignore_prompt = bool(ignore_prompt)

    def get_ignore_prompt(self):
        return self._ignore_prompt

    def get_normalizer(self, **kwargs):
        raise ValueError("The normalizer is fit on the training view, never on an empty validation view")

    def get_all_actions(self):
        return torch.empty(0)

    def close(self):
        return None


def extend_selection_with_generated(selection, publications):
    """Add pinned KSP generated data to an R1 selection, for every method alike.

    ``selection`` is e.g. tools/train_bpp_formal.selection_from_snapshot(...)
    (unchanged: natural 20/5 episodes, natural time sidecar). ``publications``
    is a sequence of {'path': publication_<mode>.json, 'sha256': digest} written
    by tools/ksp/gen_ksp_publish_canonical.py. Every manifest, and each
    publication's time sidecar, is re-hashed against the pinned SHA256s.

    Returns a new dict with all KSP_SELECTION_DATASET_KEYS (generated_manifest_paths,
    generated_train_episode_uids, extra_causal_sidecars; None when nothing applies,
    extra_causal_sidecars only for R1) plus receipts. Only manifests of the
    selection's task UIDs are used; a publication without such manifests adds nothing.
    """
    out = copy.deepcopy(dict(selection))
    if any(key in out for key in KSP_SELECTION_DATASET_KEYS):
        raise ValueError("Selection already contains generated data")
    tasks = set(selection["task_uids"])
    natural = set(selection.get("train_episode_uids") or ()) | set(selection.get("validation_episode_uids") or ())
    r1 = selection.get("time_protocol") == "r1_post_action"
    manifests, uids, sidecars, receipts, kinds = [], [], [], [], {}
    for entry in _pinned_list(publications, "publications"):
        path, digest = _pinned_file(entry, "path")
        index = json.loads(_verified_bytes(path, digest))
        used = 0
        for item in index["manifests"]:
            if item["task_uid"] not in tasks:
                continue
            record = json.loads(_verified_bytes(item["manifest_path"], item["manifest_sha256"]))
            if (record.get("ksp_generated") is not True or record.get("split") != "train"
                    or record.get("task_uid") != item["task_uid"] or record.get("status") != "success"
                    or record.get("verified") is not True or record.get("canonical_published") is not True):
                raise ValueError(f"Not a verified generated train manifest: {item['manifest_path']}")
            for episode in record["episodes"]:
                if episode["role"] != "train" or episode["episode_uid"] in natural:
                    raise ValueError(f"Generated episode {episode['episode_uid']!r} is not a new train UID")
                uids.append(episode["episode_uid"])
                kind = episode.get("ksp_data_kind", "unknown")
                kinds[kind] = kinds.get(kind, 0) + 1
            manifests.append({"path": str(item["manifest_path"]), "sha256": item["manifest_sha256"]})
            used += 1
        sidecar = index["time_sidecar"]
        if used and r1:
            _verified_bytes(sidecar["manifest"], sidecar["sha256"])
            sidecars.append({"manifest": str(sidecar["manifest"]), "sha256": sidecar["sha256"]})
        receipts.append({"path": path, "sha256": digest, "mode": index.get("mode"), "manifests_used": used,
                         "time_sidecar_sha256": sidecar["sha256"] if used and r1 else None})
    if len(set(uids)) != len(uids):
        raise ValueError("Duplicate generated episode UID across publications")
    # Always set every dataset key (None = natural-only default), so launchers copy them uniformly.
    out.update(generated_manifest_paths=manifests or None, generated_train_episode_uids=uids if manifests else None,
               extra_causal_sidecars=sidecars if manifests and r1 else None,
               generated_publications=receipts, generated_episode_counts=kinds)
    return out
