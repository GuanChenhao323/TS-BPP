"""Isolated native-BPP dataset hook for fixed canonical HDF5 partitions.

R0 retains the native BPP convention. R1 is an explicit, hash-pinned virtual
post-action view, limited to episodes present in its reviewed time sidecar.
"""

import copy
from urllib.parse import quote

import numpy as np
import torch

from behavior_prompting.train_network.dataset.libero_replay_image_dataset import LiberoReplayImageDataset

from tsbpp.hdf5_replay import Hdf5ReplayView, episode_refs_from_manifests
from tsbpp.causal_replay import CausalReplayContract, TIME_PROTOCOLS


def select_experiment_episodes(refs, *, task_uids, train_episode_uids,
                               expected_train_demos, expected_val_demos,
                               additional_train_episode_uids=None,
                               additional_val_episode_uids=None):
    """Validate fixed normal demos plus explicit error-correction episodes.

    The original 20/5 normal-demo contract remains unchanged. Additional
    recovery episodes must be explicitly marked is_error_correction in their
    published manifests and named in the additional UID allowlists. They may be
    query data but native/BPP prompt sampling excludes them.
    """
    if isinstance(task_uids, str) or not task_uids or len(set(task_uids)) != len(task_uids):
        raise ValueError("task_uids must be a nonempty sequence of distinct task UIDs")
    if any(isinstance(n, bool) or not isinstance(n, int) or n < 1
           for n in (expected_train_demos, expected_val_demos)):
        raise ValueError("Expected train/val demo counts must be positive integers")
    tasks = set(task_uids)
    refs = tuple(e for e in refs if e.task_uid in tasks)
    if {e.task_uid for e in refs} != tasks:
        raise ValueError("Some requested task UIDs are absent from the manifests")
    if len({e.episode_uid for e in refs}) != len(refs):
        raise ValueError("Duplicate episode UID across manifest partitions")
    if len({(e.path, e.demo_key) for e in refs}) != len(refs):
        raise ValueError("A physical demonstration appears in multiple manifest entries")

    normal = tuple(e for e in refs if not e.is_error_correction)
    recovery = tuple(e for e in refs if e.is_error_correction)
    if train_episode_uids is not None:
        if isinstance(train_episode_uids, str) or len(set(train_episode_uids)) != len(train_episode_uids):
            raise ValueError("train_episode_uids must be a sequence of distinct episode UIDs or None")
        allowed = set(train_episode_uids)
        if not allowed <= {e.episode_uid for e in normal if e.role == "train"}:
            raise ValueError("Training filter contains an unknown, EC, val, or test episode")
        normal = tuple(e for e in normal if e.role != "train" or e.episode_uid in allowed)

    extras = {}
    for role, values in (("train", additional_train_episode_uids),
                         ("val", additional_val_episode_uids)):
        values = () if values is None else tuple(values)
        if isinstance(values, str) or len(set(values)) != len(values):
            raise ValueError("Additional recovery UIDs must be distinct sequences")
        allowed = set(values)
        available = {e.episode_uid for e in recovery if e.role == role}
        if not allowed <= available:
            raise ValueError(f"Additional {role} recovery filter contains an unknown or wrong-role episode")
        extras[role] = allowed
    selected_recovery = tuple(e for e in recovery if e.episode_uid in extras.get(e.role, set()))
    selected = normal + selected_recovery

    for uid in task_uids:
        task_normal = [e for e in normal if e.task_uid == uid]
        task_all = [e for e in selected if e.task_uid == uid]
        if not task_normal:
            raise ValueError("Each task must retain its normal behavior-prompt demonstrations")
        if len({e.path for e in task_normal}) != 1:
            raise ValueError("Normal demonstrations for one task must share one canonical file")
        languages = {e.language for e in task_all}
        if len(languages) != 1:
            raise ValueError("Normal/recovery episodes of a task must share one source language")
        roles = {e.role for e in task_normal}
        if "test" in roles and roles != {"test"}:
            raise ValueError("A task UID cannot belong to both training and held-out test partitions")
        if roles != {"test"}:
            for role, count in (("train", expected_train_demos), ("val", expected_val_demos)):
                actual = sum(e.role == role for e in task_normal)
                if actual != count:
                    raise ValueError(f"{uid}: expected {count} normal {role} episodes, found {actual}")
        if any(e.role not in {"train", "val"} for e in task_all if e.is_error_correction):
            raise ValueError("Recovery episodes are training/validation query data only")
    return selected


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


def _distinct_episode_prompt_indices(sampler, *, role, seed):
    """R1 pair assignment over native query indices, with no data reads.

    Eligibility retains the native segment mask and full/non-EC prompt rule.
    Exclusion uses source episode UID, rather than segment index or language.
    Sampling is uniform over eligible segments, like the native pair sampler.
    Canonical LIBERO currently has exactly one full-task segment per episode.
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
        prompt_indices[start:end] = rng.choice(eligible, size=end - start, replace=True)
    return prompt_indices


class CanonicalLiberoDataset(LiberoReplayImageDataset):
    def __init__(self, *, manifest_paths, task_uids, role, train_episode_uids,
                 shape_meta, expected_train_demos=20, expected_val_demos=5,
                 additional_manifest_paths=None, additional_train_episode_uids=None,
                 additional_val_episode_uids=None,
                 path_overrides=None, max_open_files=8, replay_buffer=None,
                 training_split_info=None, val_ratio=0.0,
                 strict_distinct_episode=False, time_protocol="r0_native",
                 causal_sidecar_manifest=None, causal_sidecar_sha256=None, **native_args):
        if time_protocol not in TIME_PROTOCOLS:
            raise ValueError("time_protocol must be r0_native or r1_post_action")
        if time_protocol == "r0_native":
            if causal_sidecar_manifest is not None or causal_sidecar_sha256 is not None:
                raise ValueError("Causal sidecars require explicitly selecting r1_post_action")
            causal_contract = None
        else:
            if causal_sidecar_manifest is None or causal_sidecar_sha256 is None:
                raise ValueError("R1 requires a reviewed causal_sidecar_manifest and its explicit SHA256")
            goal_image = shape_meta["obs"].get("goal_image")
            if native_args.get("only_goal_image", False) or (goal_image is not None and not goal_image.get("ignore_by_policy", False)):
                raise ValueError("R1 goal-image sampling needs the independent terminal endpoint; native virtual-end goal images are unsupported")
            causal_contract = CausalReplayContract(causal_sidecar_manifest, expected_sha256=causal_sidecar_sha256)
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
        all_manifests = tuple(manifest_paths) + tuple(additional_manifest_paths or ())
        refs = select_experiment_episodes(
            episode_refs_from_manifests(all_manifests, path_overrides=path_overrides),
            task_uids=task_uids, train_episode_uids=train_episode_uids,
            expected_train_demos=expected_train_demos, expected_val_demos=expected_val_demos,
            additional_train_episode_uids=additional_train_episode_uids,
            additional_val_episode_uids=additional_val_episode_uids)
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
                                 expected_val_demos=expected_val_demos,
                                 additional_manifest_paths=additional_manifest_paths,
                                 additional_train_episode_uids=additional_train_episode_uids,
                                 additional_val_episode_uids=additional_val_episode_uids,
                                 path_overrides=path_overrides,
                                 max_open_files=max_open_files,
                                 time_protocol=time_protocol, causal_sidecar_manifest=causal_sidecar_manifest,
                                 causal_sidecar_sha256=causal_sidecar_sha256,
                                 strict_distinct_episode=strict_distinct_episode, **native_args)
        # Each role already has its own logical buffer. Parent val_ratio=0 selects
        # every entry of that role; it never randomly repartitions the manifests.
        super().__init__(shape_meta=shape_meta, replay_buffer=replay_buffer,
                         training_split_info=None, val_ratio=0.0, **native_args)
        if self.strict_distinct_episode:
            self.sampler.prompt_indices = _distinct_episode_prompt_indices(
                self.sampler, role=self.role, seed=self.sampler_kwargs["seed"])
        if self.using_language:
            self.clip_tokenizer = _LanguageTokenizer(self.clip_tokenizer, languages)

    def get_validation_dataset(self):
        return type(self)(role="val", **self._constructor)

    def get_training_split_info(self):
        return dict(self._fixed_split)

    def shuffle_data_ordering(self, seed: int):
        if not self.strict_distinct_episode:
            return super().shuffle_data_ordering(seed)
        # Reuse the original query construction but never reintroduce its
        # unrestricted pair assignment when refreshing an R1 epoch.
        self.sampler.setup_indices_without_prompting()
        # A failed refresh must not leave usable stale pairs from another mask.
        self.sampler.prompt_indices = np.empty(0, dtype=np.int64)
        self.sampler.prompt_indices = _distinct_episode_prompt_indices(self.sampler, role=self.role, seed=seed)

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
        if self.role == "train":
            return super().get_normalizer(**kwargs)
        train_view = Hdf5ReplayView(self._experiment_refs, roles=("train",),
                                    task_uids=self._task_uids, **self._replay_options)
        train_dataset = copy.copy(self)
        train_dataset.replay_buffer = train_view
        try:
            return LiberoReplayImageDataset.get_normalizer(train_dataset, **kwargs)
        finally:
            train_view.close()
