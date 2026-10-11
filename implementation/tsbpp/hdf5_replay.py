"""Read-only, role-filtered LIBERO replay views over canonical HDF5 files.

Add the original BPP checkout to PYTHONPATH. No RGB cache is created. Actions
and proprioception are small in-memory arrays; RGB frames are read on demand.
Task identity is independent of language: native ``task_names`` contain escaped
task UIDs, while ``meta['task_languages']`` contains the original text.

The isolated Hydra hooks live in canonical_libero_dataset/canonical_libero_runner.
They keep train-only normalization and never tokenize task UIDs as natural text.
"""

from collections import OrderedDict
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
from typing import Mapping, Sequence
from urllib.parse import quote

import h5py
import numpy as np

from behavior_prompting.common.replay_buffer import ReplayBuffer
from behavior_prompting.train_network.model.common.rotation_transformer import RotationTransformer
from tsbpp.causal_replay import CausalReplayContract, TerminalObservation, TIME_PROTOCOLS


ROLES = frozenset({"train", "val", "test"})
# Manifest episode fields written by ksp.datagen.publish (generated manifests only).
EC_FLAG = "is_task_error_correction"
PROMPT_ONLY_FLAG = "prompt_only"


@dataclass(frozen=True)
class EpisodeRef:
    path: str
    task_uid: str
    demo_key: str
    episode_uid: str
    role: str
    length: int
    language: str | None = None
    # KSP generated-data flags (absent from natural manifests, so always False there).
    # EC episodes are query-only (upstream sampler semantics: never a prompt);
    # prompt-only episodes (B2 detours) are never sampled as queries.
    is_error_correction: bool = False
    prompt_only: bool = False

    def __post_init__(self):
        if self.role not in ROLES:
            raise ValueError(f"Unknown episode role: {self.role!r}")
        if not isinstance(self.is_error_correction, (bool, np.bool_)) or not isinstance(self.prompt_only, (bool, np.bool_)):
            raise TypeError("is_error_correction and prompt_only must be bools")
        if self.is_error_correction and self.prompt_only:
            raise ValueError("An episode cannot be both error-correction (query-only) and prompt-only")
        if (self.is_error_correction or self.prompt_only) and self.role != "train":
            raise ValueError("Error-correction and prompt-only episodes must have role 'train'")
        if isinstance(self.length, bool) or not isinstance(self.length, (int, np.integer)) or self.length <= 0:
            raise ValueError("Episode length must be a positive integer")
        if not self.task_uid or not self.episode_uid or not self.path:
            raise ValueError("Path, task UID and episode UID are required")
        if not self.demo_key or "/" in self.demo_key or self.demo_key in {".", ".."}:
            raise ValueError("demo_key must be a single HDF5 group name")
        if self.language is not None and not isinstance(self.language, str):
            raise TypeError("language must be text or None")


def episode_refs_from_manifests(manifests, *, path_overrides=None) -> tuple[EpisodeRef, ...]:
    """Read converter records; SHA verification belongs to acquisition, not workers.

    An explicit override maps task UID to the *already verified* final HDF5 path
    when acquisition moves the file. Relative paths resolve beside the manifest.
    """
    refs = []
    overrides = {} if path_overrides is None else path_overrides
    for source in manifests:
        if isinstance(source, Mapping):
            record, base = source, Path.cwd()
        else:
            source = Path(source).resolve()
            with source.open() as stream:
                record = json.load(stream)
            base = source.parent
        if (record.get("status") != "success" or record.get("verified") is not True
                or record.get("canonical_published") is not True):
            raise ValueError("Only successfully verified converter manifests are accepted")
        task_uid = record["task_uid"]
        path = overrides.get(task_uid, record.get("canonical_path") or record.get("canonical", {}).get("path"))
        if not path:
            raise ValueError(f"No canonical HDF5 path for {task_uid}")
        path = Path(path)
        if not path.is_absolute():
            path = base / path
        for item in record["episodes"]:
            refs.append(EpisodeRef(str(path.resolve()), task_uid, item["demo_key"],
                                   item["episode_uid"], item["role"], item["length"],
                                   record.get("language"),
                                   is_error_correction=item.get(EC_FLAG, False),
                                   prompt_only=item.get(PROMPT_ONLY_FLAG, False)))
    return tuple(refs)


def generated_flag_meta(episodes) -> dict:
    """Optional replay meta arrays for KSP flags, in episode (= task segment) order.

    Returns an empty dict for natural-only selections, so their meta, and hence
    ``replay.is_task_error_correction is None``, stay exactly as before. With any
    EC episode the native EC arrays are added; the upstream sampler and the R1
    pairing code then exclude EC segments from every prompt pool. With any
    prompt-only episode ``is_task_prompt_only`` is added; CanonicalLiberoDataset
    then removes those segments from the query rows.
    """
    meta = {}
    ec = np.array([e.is_error_correction for e in episodes], dtype=np.bool_)
    prompt_only = np.array([e.prompt_only for e in episodes], dtype=np.bool_)
    if ec.any():
        meta.update(is_task_error_correction=ec, is_episode_error_correction=ec.copy())
    if prompt_only.any():
        meta["is_task_prompt_only"] = prompt_only
    return meta


class _FilePool:
    """Bounded read-only handles; neither fork nor pickle reuses parent handles."""

    def __init__(self, capacity):
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
            raise ValueError("max_open_files must be a positive integer")
        self.capacity = capacity
        self.pid = os.getpid()
        self.handles = OrderedDict()

    def get(self, path):
        if self.pid != os.getpid():
            self.close()
            self.pid = os.getpid()
        handle = self.handles.pop(path, None)
        if handle is None:
            # Evict before opening, so even the transient count respects the cap.
            if len(self.handles) == self.capacity:
                _, old = self.handles.popitem(last=False)
                old.close()
            handle = h5py.File(path, "r")
        self.handles[path] = handle
        return handle

    def close(self):
        for handle in self.handles.values():
            handle.close()
        self.handles.clear()

    def __getstate__(self):
        return {"capacity": self.capacity}

    def __setstate__(self, state):
        self.__init__(state["capacity"])

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass  # Interpreter shutdown may have already torn down h5py.


def _local_dataset(file, path):
    """Canonical sources must be self-contained, including intermediate groups."""
    node = file
    for part in path.split("/"):
        if not part or part in {".", ".."}:
            raise ValueError(f"Invalid dataset path: {path}")
        if not isinstance(node.get(part, getlink=True), h5py.HardLink):
            raise ValueError(f"Missing or nonlocal HDF5 link: {path}")
        node = node[part]
    if not isinstance(node, h5py.Dataset) or node.is_virtual or node.external:
        raise ValueError(f"Expected a self-contained dataset: {path}")
    return node


class _EpisodeArray:
    """One-dimensional time indexing over files; trailing axes are unchanged."""

    def __init__(self, episodes, dataset_path, tail_shape, dtype, pool, source_indices=None):
        self.episodes = episodes
        self.dataset_path = dataset_path
        self.source_indices = source_indices
        lengths = [e.length for e in episodes] if source_indices is None else [len(a) for a in source_indices]
        self.ends = np.cumsum(lengths, dtype=np.int64)
        self.starts = np.concatenate(([0], self.ends[:-1]))
        self.shape = (int(self.ends[-1]), *tail_shape)
        self.dtype = np.dtype(dtype)
        self.ndim = len(self.shape)
        self.pool = pool

    def __len__(self):
        return self.shape[0]

    def __array__(self, dtype=None, copy=None):
        raise TypeError("Full RGB materialization is disabled; request explicit frame indices")

    def __getitem__(self, index):
        if isinstance(index, tuple):
            raise IndexError("Index the time axis first, then the returned image axes")
        if index is Ellipsis:
            index = slice(None)
        scalar = isinstance(index, (int, np.integer)) and not isinstance(index, (bool, np.bool_))
        if scalar:
            indices = np.asarray([index])
        elif isinstance(index, slice):
            indices = np.arange(*index.indices(len(self)), dtype=np.int64)
        else:
            indices = np.asarray(index)
            if indices.ndim != 1:
                raise IndexError("Expected an integer, slice, or one-dimensional index array")
            if indices.dtype == np.bool_:
                if len(indices) != len(self):
                    raise IndexError("Boolean index length does not match the time axis")
                indices = np.flatnonzero(indices)
            elif indices.size and indices.dtype.kind not in "iu":
                raise IndexError("Frame indices must be integers")
        if indices.size and ((indices >= len(self)).any() or (indices < -len(self)).any()):
            raise IndexError("Frame index out of range")
        indices = indices.astype(np.int64, copy=True)
        indices[indices < 0] += len(self)
        result = np.empty((len(indices), *self.shape[1:]), dtype=self.dtype)
        episode_indices = np.searchsorted(self.ends, indices, side="right")
        for episode_idx in np.unique(episode_indices):
            positions = np.flatnonzero(episode_indices == episode_idx)
            local = indices[positions] - self.starts[episode_idx]
            if self.source_indices is not None:
                local = self.source_indices[episode_idx][local]
            unique, inverse = np.unique(local, return_inverse=True)
            episode = self.episodes[episode_idx]
            array = self.pool.get(episode.path)[f"data/{episode.demo_key}/{self.dataset_path}"]
            # h5py requires increasing unique fancy indices. Restore duplicates
            # and caller order after reading, including cross-episode requests.
            if unique[-1] - unique[0] + 1 == len(unique):
                values = array[int(unique[0]):int(unique[-1]) + 1]
            else:
                values = array[unique]
            result[positions] = values[inverse]
        return result[0] if scalar else result


class _SliceCopyArray(np.ndarray):
    """Keep lowdim storage immutable; slices own memory like native Zarr reads."""

    def __getitem__(self, index):
        value = super().__getitem__(index)
        return np.asarray(value).copy() if isinstance(value, np.ndarray) else value


def _native_lowdim_values(key, values, transformer):
    """Same cast-before-rotation conversion used by the native LIBERO dataset."""
    values = values.astype(np.float32)
    if key in {"action", "abs_action"}:
        if values.ndim != 2 or values.shape[1] != 7:
            raise ValueError("LIBERO raw actions must have shape (T, 7)")
        values = np.concatenate((values[:, :3], transformer.forward(values[:, 3:6]),
                                 values[:, 6:]), axis=-1).astype(np.float32)
    elif key == "ee_ori":
        if values.ndim != 2 or values.shape[1] != 3:
            raise ValueError("LIBERO ee_ori must have shape (T, 3)")
        values = transformer.forward(values).astype(np.float32)
    return values


class Hdf5ReplayView(ReplayBuffer):
    """Native ReplayBuffer read API with explicit episode-role selection.

    ``roles`` has no default: callers must choose train, val, train+val, or test.
    This performs no random split. ``select`` can only narrow the current view.
    UID escaping preserves the native ':'-delimited training-split dictionary.
    """

    def __init__(self, episodes: Sequence[EpisodeRef], *, roles: Sequence[str],
                 task_uids=None, rgb_keys=("agentview_rgb", "eye_in_hand_rgb"),
                 lowdim_keys=("ee_pos", "ee_ori", "gripper_states"),
                 include_abs_actions=False, field_paths=None, max_open_files=8,
                 time_protocol="r0_native", causal_contract=None):
        if isinstance(roles, str) or not roles or not set(roles) <= ROLES:
            raise ValueError("roles must be a nonempty sequence of train/val/test")
        if isinstance(task_uids, str):
            raise TypeError("task_uids must be a sequence, not a string")
        wanted_tasks = None if task_uids is None else set(task_uids)
        chosen = tuple(replace(e, path=str(Path(e.path).resolve())) for e in episodes
                       if e.role in roles and (wanted_tasks is None or e.task_uid in wanted_tasks))
        if not chosen:
            raise ValueError("No episodes selected; refusing an empty replay view")
        if wanted_tasks is not None and {e.task_uid for e in chosen} != wanted_tasks:
            raise ValueError("Some requested task UIDs have no episodes in the requested roles")
        if len({e.episode_uid for e in chosen}) != len(chosen):
            raise ValueError("Duplicate episode UID in replay view")
        if len({(e.path, e.demo_key) for e in chosen}) != len(chosen):
            raise ValueError("The same physical demo appears more than once in the replay view")
        if time_protocol not in TIME_PROTOCOLS:
            raise ValueError("time_protocol must be r0_native or r1_post_action")
        if time_protocol == "r0_native" and causal_contract is not None:
            raise ValueError("A causal contract requires explicitly selecting r1_post_action")
        if time_protocol == "r1_post_action" and not isinstance(causal_contract, CausalReplayContract):
            raise ValueError("R1 requires a verified CausalReplayContract")
        self.time_protocol, self.causal_contract = time_protocol, causal_contract
        self._causal_indices = (None if causal_contract is None else
                               tuple(causal_contract.validate_episode(e) for e in chosen))
        logical_lengths = ([e.length for e in chosen] if self._causal_indices is None else
                           [record.logical_length for record in self._causal_indices])
        self.logical_episode_lengths = np.asarray(logical_lengths, dtype=np.int64)
        self.logical_episode_lengths.setflags(write=False)
        self.episodes = chosen
        self.rgb_keys = tuple(rgb_keys)
        self.lowdim_keys = tuple(lowdim_keys)
        keys = self.rgb_keys + self.lowdim_keys + ("action",) + (("abs_action",) if include_abs_actions else ())
        if len(set(keys)) != len(keys):
            raise ValueError("RGB, lowdim, and action keys must be distinct")
        paths = {key: f"obs/{key}" for key in self.rgb_keys + self.lowdim_keys}
        paths.update(action="actions", abs_action="abs_actions")
        paths.update({} if field_paths is None else field_paths)
        self._options = dict(rgb_keys=self.rgb_keys, lowdim_keys=self.lowdim_keys,
                             include_abs_actions=include_abs_actions,
                             field_paths=paths, max_open_files=max_open_files,
                             time_protocol=time_protocol, causal_contract=causal_contract)
        self._pool = _FilePool(max_open_files)
        transformer = RotationTransformer(from_rep="axis_angle", to_rep="rotation_6d")
        shapes, dtypes = {}, {}
        lowdim_parts = {key: [] for key in keys if key not in self.rgb_keys}
        # Only chosen episodes are opened. Images are inspected, never loaded here.
        for episode_idx, episode in enumerate(chosen):
            with h5py.File(episode.path, "r") as file:
                for key in keys:
                    source = _local_dataset(file, f"data/{episode.demo_key}/{paths[key]}")
                    if not source.shape or source.shape[0] != episode.length:
                        raise ValueError(f"Manifest length mismatch for {episode.episode_uid}/{key}")
                    if key in self.rgb_keys:
                        if source.ndim != 4 or source.shape[-1] != 3 or source.dtype != np.uint8:
                            raise ValueError(f"Expected THWC uint8 RGB: {episode.episode_uid}/{key}")
                        tail, dtype = source.shape[1:], source.dtype
                    else:
                        source_slice = slice(None)
                        if self._causal_indices is not None:
                            record = self._causal_indices[episode_idx]
                            indices = (record.act_source_index if key in {"action", "abs_action"}
                                       else record.obs_source_index)
                            source_slice = slice(int(indices[0]), int(indices[-1]) + 1)
                        values = _native_lowdim_values(key, source[source_slice], transformer)
                        tail, dtype = values.shape[1:], values.dtype
                        lowdim_parts[key].append(values)
                    if key in shapes and (shapes[key] != tail or dtypes[key] != dtype):
                        raise ValueError(f"Inconsistent shape/dtype across episodes for {key}")
                    shapes[key], dtypes[key] = tail, dtype
        obs_indices = (None if self._causal_indices is None else
                       tuple(record.obs_source_index for record in self._causal_indices))
        data = {key: _EpisodeArray(chosen, paths[key], shapes[key], dtypes[key], self._pool, obs_indices)
                for key in self.rgb_keys}
        data.update({key: np.concatenate(parts, axis=0).view(_SliceCopyArray)
                     for key, parts in lowdim_parts.items()})
        ends = np.cumsum(logical_lengths, dtype=np.int64)
        meta = dict(episode_ends=ends, task_data_ends=ends.copy(), task_labels_ends=ends.copy(),
                    task_lengths=np.array(logical_lengths, dtype=np.int64),
                    episode_names=np.array([quote(e.episode_uid, safe="/_-.") for e in chosen]),
                    task_names=np.array([quote(e.task_uid, safe="/_-.") for e in chosen]),
                    episode_uids=np.array([e.episode_uid for e in chosen]),
                    task_uids=np.array([e.task_uid for e in chosen]),
                    task_languages=np.array([e.language for e in chosen], dtype=object),
                    episode_roles=np.array([e.role for e in chosen]))
        if self._causal_indices is not None:
            meta.update(raw_episode_lengths=np.array([e.length for e in chosen], dtype=np.int64),
                        terminal_obs_source_indices=np.array(
                            [record.terminal_obs_source_index for record in self._causal_indices], dtype=np.int64))
        meta.update(generated_flag_meta(chosen))
        for array in [*meta.values(), *data.values()]:
            if isinstance(array, np.ndarray):
                array.setflags(write=False)
        super().__init__({"data": data, "meta": meta, "labels": {}})

    @classmethod
    def from_manifests(cls, manifests, *, roles, path_overrides=None, **kwargs):
        refs = episode_refs_from_manifests(manifests, path_overrides=path_overrides)
        return cls(refs, roles=roles, **kwargs)

    def select(self, *, roles, task_uids=None):
        return type(self)(self.episodes, roles=roles, task_uids=task_uids, **self._options)

    def get_causal_indices(self, episode_uid):
        """Raw source indices, separately from native virtual sampler metadata."""
        if self._causal_indices is None:
            raise ValueError("Causal indices are available only for explicit R1 views")
        for episode, record in zip(self.episodes, self._causal_indices):
            if episode.episode_uid == episode_uid:
                return record
        raise KeyError(episode_uid)

    def get_terminal_observation(self, episode_uid):
        """Read the real archived endpoint, never append it to query histories.

        RGB remains uint8 THWC without the leading time axis, lowdim values use
        native BPP transforms. No sensor timestamp or completion label is inferred.
        """
        episode = next((e for e in self.episodes if e.episode_uid == episode_uid), None)
        if episode is None:
            raise KeyError(episode_uid)
        terminal = (episode.length - 1 if self._causal_indices is None else
                    self.get_causal_indices(episode_uid).terminal_obs_source_index)
        transformer = RotationTransformer(from_rep="axis_angle", to_rep="rotation_6d")
        obs = {}
        file = self._pool.get(episode.path)
        for key in self.rgb_keys + self.lowdim_keys:
            source = _local_dataset(file, f"data/{episode.demo_key}/{self._options['field_paths'][key]}")
            values = source[terminal:terminal + 1]
            if key not in self.rgb_keys:
                values = _native_lowdim_values(key, values, transformer)
            obs[key] = values[0]
        return TerminalObservation(episode_uid, terminal, obs)

    def fixed_training_split_info(self, sample_type="task"):
        if "test" in self.meta["episode_roles"]:
            raise ValueError("Test episodes must never appear in a training split")
        if sample_type not in {"task", "episode"}:
            raise ValueError("sample_type must be task or episode")
        return {name + ":" + (task if sample_type == "task" else ""): e.role == "train"
                for name, task, e in zip(self.episode_names, self.task_names, self.episodes)}

    def validate_role_counts(self, expected: Mapping[str, int]):
        for task_uid in set(e.task_uid for e in self.episodes):
            for role, count in expected.items():
                actual = sum(e.task_uid == task_uid and e.role == role for e in self.episodes)
                if actual != count:
                    raise ValueError(f"{task_uid}: expected {count} {role} episodes, found {actual}")

    def close(self):
        self._pool.close()

    def _readonly(self, *args, **kwargs):
        raise TypeError("Hdf5ReplayView is read-only; change the episode selection instead")

    create_attribute = append_attribute = add_episode = drop_episode = pop_episode = _readonly
    extend = set_chunks = set_compressors = _readonly
