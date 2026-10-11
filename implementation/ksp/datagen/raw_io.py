"""Raw generated HDF5 (LIBERO-Gen source layout) writer/reader + pure span planning.

Raw file = exactly what compact_libero_hdf5.py ingests from LIBERO-Gen:
  /data attrs: env_name, problem_info, macros_image_convention, bddl_file_name,
               bddl_file_content, env_args, num_demos, total (+ ksp_* provenance)
  /data/demo_<int>/{actions, abs_actions, states, robot_states, rewards, dones,
                    obs/{agentview_rgb, eye_in_hand_rgb, ee_pos, ee_ori, ee_states,
                         gripper_states, joint_states}}
     attrs: num_samples, model_file, init_state, seed (+ ksp_* attrs)
  /data/demo_<int>/ksp/* per-step analysis arrays (never policy inputs)
Storage: gzip-4 + shuffle, one-frame RGB chunks (same policy as compact_libero_hdf5),
so the canonical publish step is a verified copy (plus an optional EC time slice).
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from .constants import CAP_INDEX, KIND_B2, KIND_EC_P1, KIND_EC_P3

REQUIRED_DEMO_KEYS = ("actions", "abs_actions", "states", "robot_states", "rewards", "dones",
                      "obs/agentview_rgb", "obs/eye_in_hand_rgb", "obs/ee_pos", "obs/ee_ori",
                      "obs/ee_states", "obs/gripper_states", "obs/joint_states")


def dataset_options(array: np.ndarray) -> dict:
    shape = array.shape
    if not shape or not all(shape):
        return {}
    row_bytes = math.prod(shape[1:]) * array.dtype.itemsize if len(shape) > 1 else array.dtype.itemsize
    rgb = len(shape) == 4 and shape[-1] in (3, 4)
    rows = 1 if rgb else min(shape[0], max(1, 1024 * 1024 // max(row_bytes, 1)))
    return {"chunks": (rows, *shape[1:]), "compression": "gzip", "compression_opts": 4, "shuffle": True}


# ----------------------------------------------------------------------------
# pure: EC episode span
# ----------------------------------------------------------------------------


def ec_span(length: int, perturbation: dict, mode: str = "recovery") -> Tuple[int, int]:
    """[start, stop) raw-index span of the canonical EC episode.

    'full'     : the whole recorded episode.
    'recovery' : from the observation that shows the failure state onward:
                 start = (perturbation end rollout step) - CAP_INDEX - 1, i.e.
                 the slice's obs[0] is the observation after the LAST
                 perturbation action, so under R1 (obs[k-1] -> action[k]) the
                 first supervised action is the first planner action after the
                 perturbation. Perturbation actions are never supervised.
    """
    if mode == "full":
        return 0, int(length)
    if mode != "recovery":
        raise ValueError("mode must be 'recovery' or 'full'")
    end = perturbation.get("end")
    if end is None:
        raise ValueError("Perturbation end step missing")
    start = int(end) - CAP_INDEX - 1
    if not 0 <= start < length - 1:
        raise ValueError(f"Recovery span start {start} invalid for length {length}")
    return start, int(length)


def demo_key_for(kind: str, index: int) -> str:
    from .constants import DEMO_KEY_OFFSET
    return f"demo_{DEMO_KEY_OFFSET[kind] + int(index)}"


# ----------------------------------------------------------------------------
# h5py writer / reader (server)
# ----------------------------------------------------------------------------


class RawTaskWriter:
    """Writes one task file as <path>.partial and publishes with an atomic no-replace link."""

    def __init__(self, path, data_attrs: Dict[str, object]):
        import h5py
        self.path = Path(path)
        self.partial = self.path.with_name(self.path.name + ".partial")
        if self.path.exists():
            raise FileExistsError(self.path)
        self.partial.parent.mkdir(parents=True, exist_ok=True)
        if self.partial.exists():
            self.partial.unlink()  # owned stale partial from a crashed run
        self.file = h5py.File(self.partial, "x")
        self.group = self.file.create_group("data")
        for key, value in data_attrs.items():
            self.group.attrs[key] = value
        self.n_demos, self.total = 0, 0

    def add_demo(self, demo_key: str, arrays: Dict[str, np.ndarray], attrs: Dict[str, object]):
        missing = [k for k in REQUIRED_DEMO_KEYS if k not in arrays]
        if missing:
            raise ValueError(f"Missing arrays {missing}")
        T = len(arrays["actions"])
        for key, value in arrays.items():
            if len(value) != T:
                raise ValueError(f"{key} length {len(value)} != {T}")
        demo = self.group.create_group(demo_key)
        for key, value in arrays.items():
            value = np.ascontiguousarray(value)
            demo.create_dataset(key, data=value, **dataset_options(value))
        demo.attrs["num_samples"] = T
        demo.attrs["init_state"] = np.asarray(arrays["states"][0])
        for key, value in attrs.items():
            demo.attrs[key] = value
        self.n_demos += 1
        self.total += T
        self.file.flush()

    def close(self, publish: bool = True) -> Optional[Path]:
        self.group.attrs["num_demos"] = self.n_demos
        self.group.attrs["total"] = self.total
        self.file.close()
        if not publish or self.n_demos == 0:
            self.partial.unlink(missing_ok=True)
            return None
        with self.partial.open("rb") as handle:
            os.fsync(handle.fileno())
        os.link(self.partial, self.path)
        self.partial.unlink()
        return self.path


def read_attr_json(attrs, key, default=None):
    if key not in attrs:
        return default
    value = attrs[key]
    if isinstance(value, bytes):
        value = value.decode()
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return value
