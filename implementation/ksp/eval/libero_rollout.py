"""Server-only LIBERO rollout machinery for KSP/BPP evaluation (needs torch, robosuite, LIBERO, BPP).

Reuses, unchanged, the native BPP LIBERO pieces:
    * LiberoImageRunner.__init__ (env construction, AsyncVectorEnv workers, init-state dill functions,
      seeds: env.seed(7) then set_init_state, open-gripper settling steps, max_steps + settling),
    * LiberoReplayImageDataset(only_prompt=True, sample_type='task', seed=0, val_ratio=0) over a
      tsbpp Hdf5ReplayView (the same construction as tsbpp/libero_epoch_evaluation.py) for prompt slots,
      prepared replay-buffer arrays, and `_receding_rgb_numpy_thwc_to_float_chw` image preprocessing,
    * collate_prompts, policy.reset/prompt/predict_action, runner.transform_action_for_policy.
The rollout loop itself mirrors LiberoImageRunner.run (lines "init envs" .. "collect data for this round")
with three additions: per-trial configuration of an instrumented env (per-step state probe +
perturbation hook), per-call attention capture, and arbitrary prompts per batch.

The instrumented env is injected by temporarily replacing `libero_image_runner.create_env` while the
runner (and its forked AsyncVectorEnv workers) is constructed; the subclass keeps
`isinstance(env, ControlEnvForRunner)` true so native init functions are untouched.
"""

from __future__ import annotations

import contextlib
import functools
import math
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

from ksp.eval import attention as att
from ksp.eval import prompt_transforms as pt

# ----------------------------------------------------------------------------
# instrumented env (defined lazily so this module imports without BPP)
# ----------------------------------------------------------------------------

_INSTRUMENTED_CLASS = None


def instrumented_env_class():
    global _INSTRUMENTED_CLASS
    if _INSTRUMENTED_CLASS is not None:
        return _INSTRUMENTED_CLASS
    from behavior_prompting.train_network.env.libero.env_wrapper import ControlEnvForRunner
    from ksp.eval.libero_state import ProbeSpec
    from ksp.eval.perturbations import Perturber, PerturbationPlan, SimOps

    class InstrumentedControlEnv(ControlEnvForRunner):
        """ControlEnvForRunner + per-step simulator probe + perturbation hook (one trial at a time)."""

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self._trial = None
            self._rows: List[dict] = []
            self._phase, self._t = 0, -1
            self._spec = self._perturber = self._ops = None
            self._anchor = None
            self._short_history = None
            self._short_history_last_obs = None

        def configure_short_history(self, frames, seconds, dt, keys):
            from ksp11.history import ObservationHistory
            frequency = getattr(self.env, 'control_freq', None)
            if frequency is not None and not np.isclose(float(dt), 1.0 / float(frequency)):
                raise ValueError('short-history dt differs from the environment control period')
            self._short_history = ObservationHistory(frames, seconds, dt, keys)

        def get_short_history(self):
            if self._short_history is None:
                raise ValueError('short history was not configured')
            return self._short_history.sample()

        def configure_trial(self, cfg: Optional[dict]) -> None:
            self._trial = None if cfg is None else dict(cfg)
            self._rows = []

        def reset(self):
            obs = super().reset()
            if getattr(self, '_short_history', None) is not None:
                self._short_history.reset()
                self._short_history_last_obs = obs
            self._rows, self._phase, self._t = [], 0, -1
            self._spec = self._perturber = self._ops = self._anchor = None
            if self._trial is not None:
                self._spec = ProbeSpec(self.env, self._trial.get("stages") or [], self._trial.get("alt_goal_atoms"))
                self._ops = SimOps(self.env, self._spec)
                plan = self._trial.get("perturbation")
                if plan:
                    try:
                        self._perturber = Perturber(PerturbationPlan(**plan), self._spec.stages, self._spec.objects)
                        self._anchor = self._perturber.anchor_name()
                    except Exception as exc:  # e.g. no suitable stage: record, run unperturbed
                        self._spec.errors["perturbation_setup"] = f"{type(exc).__name__}: {exc}"
                        self._perturber = None
                self._record(obs, np.zeros(7), 0.0, False)
            return obs

        def begin_policy_phase(self) -> None:
            self._phase, self._t = 1, 0
            if self._short_history is not None:
                self._short_history.reset(self._short_history_last_obs)

        def step(self, action):
            action = np.array(action, dtype=np.float64, copy=True)
            active = False
            if self._perturber is not None and self._phase == 1 and self._rows:
                snap = self._rows[-1]
                if self._anchor is not None:
                    snap = dict(snap, anchor_pos=self._ops.entity_position(self._anchor))
                override = self._perturber.step(self._t, snap, self._ops)
                if override is not None:
                    action[-1] = override
                    active = True
            obs, reward, done, info = super().step(action)
            if self._trial is not None:
                self._record(obs, action, reward, active)
            if self._phase == 1:
                self._t += 1
            if self._short_history is not None:
                self._short_history_last_obs = obs
                if self._phase == 1:
                    self._short_history.append(self._t, obs)
            return obs, reward, done, info

        def _record(self, obs, action, reward, active) -> None:
            row = self._spec.probe(self.env, obs)
            row.update(action=np.asarray(action, np.float64), reward=np.float64(reward),
                       phase=np.int64(self._phase), t=np.int64(self._t if self._phase == 1 else -1),
                       perturb_active=np.bool_(active))
            self._rows.append(row)

        def get_trial_log(self) -> Optional[dict]:
            if self._trial is None or not self._rows:
                return None
            keys = self._rows[0].keys()
            arrays = {k: np.stack([np.asarray(r[k]) for r in self._rows]) for k in keys}
            return dict(arrays=arrays, describe=self._spec.describe(), errors=dict(self._spec.errors),
                        perturbation=None if self._perturber is None else self._perturber.record)

    _INSTRUMENTED_CLASS = InstrumentedControlEnv
    return InstrumentedControlEnv


def instrumented_create_env(bddl_file_name, camera_heights, camera_widths, control_delta, enable_render=True,
                            render_size=None, render_gpu_device_id=-1):
    """Drop-in replacement of libero_image_runner.create_env (same signature and settings)."""
    cls = instrumented_env_class()
    env = cls(bddl_file_name=bddl_file_name, camera_heights=camera_heights, camera_widths=camera_widths,
              has_offscreen_renderer=enable_render, has_renderer=False, use_camera_obs=enable_render,
              control_delta=control_delta, render_size=render_size, render_gpu_device_id=render_gpu_device_id)
    env.metadata = None  # needed for AsyncVectorEnv
    return env


@contextlib.contextmanager
def patched_create_env():
    from behavior_prompting.train_network.env_runner import libero_image_runner as lir
    original = lir.create_env
    lir.create_env = instrumented_create_env
    try:
        yield
    finally:
        lir.create_env = original


# functions executed inside the env workers through MultiStepWrapper.run_dill_function
def _env_configure(env, cfg):
    env.env.env.configure_trial(cfg)


def _env_begin_policy(env):
    env.env.env.begin_policy_phase()


def _env_get_log(env):
    return env.env.env.get_trial_log()


def _env_true_progress(env):
    """v8 diagnosis D5: number of leading execution stages achieved in the CURRENT sim state (grasp stages count
    while held or once the next stage holds; place / open / turn-on while their predicate holds)."""
    from ksp.eval.oracle_events import stage_achievement, transient_flags
    inner = env.env.env
    rows, spec = getattr(inner, "_rows", None), getattr(inner, "_spec", None)
    if not rows or spec is None or not spec.stages:
        return 0
    ach = stage_achievement(np.asarray(rows[-1]["stage_values"], bool)[None], transient_flags(spec.stages))[0]
    bad = np.flatnonzero(~ach)
    return int(bad[0]) if bad.size else int(len(ach))


# ----------------------------------------------------------------------------
# prompt source (native prompt slots + raw full-rate access)
# ----------------------------------------------------------------------------


PROMPT_TIME_PROTOCOLS = ("r0_native", "r1_post_action")


class PromptSource:
    """Native prompt pool of one task (one canonical HDF5) with raw full-rate access.

    Slot s of the native runner (prompt for env index s, padded by repetition) is dataset item s % len, i.e.
    replay-buffer task index `sampler.prompt_indices[s % len]` (native numeric demo order)."""

    def __init__(self, record: dict, shape_meta, *, roles: Sequence[str], cache_dir, max_open_files: int = 8,
                 time_protocol: str = "r0_native"):
        import torch  # noqa: F401
        if time_protocol not in PROMPT_TIME_PROTOCOLS:
            raise ValueError(f"time_protocol must be one of {PROMPT_TIME_PROTOCOLS}")
        # r1_post_action: the prompt is built in the R1 training time domain (tsbpp.causal_replay contract, which
        # admits exactly obs_source_index = arange(L-1), act_source_index = obs + 1): logical step t pairs stored
        # observation t with stored action t+1; the logical episode has L-1 steps. r0_native: stored pairing.
        self.time_protocol = time_protocol
        self._shift = 1 if time_protocol == "r1_post_action" else 0
        from behavior_prompting.train_network.dataset.libero_replay_image_dataset import (
            LiberoReplayImageDataset, _receding_rgb_numpy_thwc_to_float_chw)
        from tsbpp.canonical_libero_dataset import replay_options_from_shape_meta
        from tsbpp.hdf5_replay import Hdf5ReplayView, episode_refs_from_manifests

        refs = [r for r in episode_refs_from_manifests([record]) if r.role in set(roles)]
        if not refs:
            raise ValueError(f"no {roles} episodes for {record['task_uid']}")
        refs = sorted(refs, key=lambda r: int(r.demo_key[5:]))  # native LIBERO numeric demo order
        path = Path(refs[0].path)
        self.task_uid = record["task_uid"]
        self.hdf5_path = str(path)
        self.split, self.stem = path.parent.name, path.stem
        self.view = Hdf5ReplayView(refs, roles=tuple(sorted(set(roles))), task_uids=(self.task_uid,),
                                   **replay_options_from_shape_meta(shape_meta, max_open_files))
        self.dataset = LiberoReplayImageDataset(
            shape_meta=shape_meta, dataset_splits=[self.split], dataset_name=self.split, replay_buffer=self.view,
            action_padding=False, use_cache=False, overwrite_cache=False, cache_dir=str(cache_dir), seed=0,
            val_ratio=0, sample_type="task", only_prompt=True, max_segments=-1, name_suffix=self.stem,
            include_file_filters=[self.stem], training_split_info=None)
        self.sampler = self.dataset.sampler
        self._rgb_fn = _receding_rgb_numpy_thwc_to_float_chw
        if int(self.sampler.key_down_sample_steps["action"]) != 1:
            raise ValueError("prompt transforms assume full-rate (down_sample_steps == 1) actions")
        rb = self.sampler.replay_buffer
        self.task_indices = np.asarray(self.sampler.prompt_indices, dtype=np.int64)
        self.n_prompts = len(self.task_indices)
        self.rgb_keys = {k for k, v in shape_meta["obs"].items() if v.get("type", "low_dim") == "rgb"}
        native0 = self.dataset[0]["obs"]["prompt"]
        self.prompt_obs_keys = list(native0["obs"].keys())
        for key in self.prompt_obs_keys:
            if hasattr(rb, "is_key_upsampled") and rb.is_key_upsampled(key):
                raise ValueError(f"upsampled replay key {key} unsupported")
        self._rb = rb

    def close(self):
        self.view.close()

    # -- slot / episode bookkeeping ---------------------------------------------------------------
    def prompt_index_for_init(self, init_index: int, prompt_slots: int) -> int:
        return (init_index % prompt_slots) % self.n_prompts

    def _bounds(self, prompt_index: int):
        tidx = int(self.task_indices[prompt_index])
        end = int(self._rb.task_data_ends[tidx])
        length = int(self._rb.task_lengths[tidx])
        return tidx, end - length, end

    def episode_uid(self, prompt_index: int) -> str:
        tidx = int(self.task_indices[prompt_index])
        pos = int(self.sampler.task_to_episode_idxs[tidx])
        return self.view.episodes[pos].episode_uid

    def demo_key(self, prompt_index: int) -> str:
        pos = int(self.sampler.task_to_episode_idxs[int(self.task_indices[prompt_index])])
        return self.view.episodes[pos].demo_key

    def raw_actions(self, prompt_index: int) -> np.ndarray:
        _, s, e = self._bounds(prompt_index)
        return np.asarray(self.sampler.prepared_replay_buffer["action"][s + self._shift:e], dtype=np.float32)

    def accessor(self, prompt_index: int):
        _, s, e = self._bounds(prompt_index)
        e = e - self._shift                      # R1: the last stored observation has no following action
        prepared = self.sampler.prepared_replay_buffer

        def get(frames):
            idx = s + np.asarray(frames, dtype=np.int64)
            if idx.size and (idx.min() < s or idx.max() >= e):
                raise IndexError("prompt frame outside its episode")
            out = {}
            for key in self.prompt_obs_keys:
                value = np.asarray(prepared[key][idx])
                out[key] = self._rgb_fn(value) if key in self.rgb_keys else value.astype(np.float32)
            return out
        return get

    def raw_lowdim(self, prompt_index: int, key: str) -> np.ndarray:
        _, s, e = self._bounds(prompt_index)
        return np.asarray(self.sampler.prepared_replay_buffer[key][s:e - self._shift])

    # -- prompt construction ----------------------------------------------------------------------
    def build_item(self, cp: pt.ChunkedPrompt, prompt_indices: Sequence[int]) -> dict:
        """Dataset-item-shaped prompt {'obs': {'prompt': {...}}, 'metadata': {}} for collate_prompts.
        prompt_indices[src] = prompt index of source demo src (surgery uses two)."""
        import torch
        obs = pt.materialize(cp, [self.accessor(i) for i in prompt_indices])
        tidx = int(self.task_indices[prompt_indices[0]])
        prompt = dict(obs={k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in obs.items()},
                      action=torch.from_numpy(np.ascontiguousarray(cp.actions.astype(np.float32))),
                      metadata=dict(task_indices=torch.from_numpy(np.array([tidx])),
                                    episode_indices=torch.from_numpy(np.array([int(self.sampler.task_to_episode_idxs[tidx])]))))
        return {"obs": {"prompt": prompt}, "metadata": {}}

    def native_item(self, prompt_index: int) -> dict:
        return self.dataset[int(prompt_index)]

    def verify_identity(self, prompt_index: int) -> dict:
        """Max abs difference between our identity prompt and the native dataset prompt (expected 0).
        r1_post_action: actions must equal the native actions shifted by one step (mine[t] == native[t+1]) and the
        chunk first-frame observations must equal the native ones on the common chunks."""
        mine = self.build_item(pt.chunk_identity(self.raw_actions(prompt_index)), [prompt_index])["obs"]["prompt"]
        native = self.native_item(prompt_index)["obs"]["prompt"]
        if not self._shift:
            diffs = {"action": float((mine["action"] - native["action"]).abs().max())
                     if mine["action"].shape == native["action"].shape else float("inf")}
            for k in self.prompt_obs_keys:
                a, b = mine["obs"][k], native["obs"][k]
                diffs[k] = float((a.float() - b.float()).abs().max()) if a.shape == b.shape else float("inf")
            return diffs
        _, s, e = self._bounds(prompt_index)
        T = e - s
        ma = mine["action"].reshape(-1, mine["action"].shape[-1])
        na = native["action"].reshape(-1, native["action"].shape[-1])
        diffs = {"action": float((ma[:T - 1] - na[1:T]).abs().max()) if len(ma) >= T - 1 and len(na) >= T
                 else float("inf")}
        for k in self.prompt_obs_keys:
            a, b = mine["obs"][k], native["obs"][k]
            m = min(a.shape[0], b.shape[0])
            diffs[k] = (float((a[:m].float() - b[:m].float()).abs().max())
                        if m > 0 and a.shape[1:] == b.shape[1:] and abs(a.shape[0] - b.shape[0]) <= 1 else float("inf"))
        return diffs


def collate_items(items: List[dict], device):
    from behavior_prompting.common.pytorch_util import move_batch_to_device
    from behavior_prompting.train_network.utils.prompt_util import collate_prompts
    batch = collate_prompts(items)
    return move_batch_to_device(batch, device=device)["obs"]["prompt"]


# ----------------------------------------------------------------------------
# policy loading and capability probes
# ----------------------------------------------------------------------------


V75_ENC_DEFAULTS = dict(goal_unbiased=False, eq_enable=False, gate_mode="hc", rec_enable=False, eval_window="filter")
V75_MISSING_BUFFERS = ("budget_lambda", "budget_rho_ema")   # added after v7.5, unused at inference


def load_policy(kind: str, checkpoint, bpp_root, *, state_key: str = "auto", ksp7_legacy_v75: bool = False):
    """Author BPP: cfg.model + author_model_config restoration (tools/evaluation/evaluate_author_bpp.py), strict load of
    state_dicts['model']. KSP / KSP7: cfg.model instantiated as saved (its _target_ must be a ksp.* / ksp7.* class;
    implementation/ is put on sys.path so hydra can import them); state_dicts['ema_model'] if present else
    ['model'] (state_key overrides). Returns (policy, cfg, info)."""
    import sys
    import dill
    import hydra
    import torch
    impl = str(Path(__file__).resolve().parents[2])
    if impl not in sys.path:
        sys.path.insert(0, impl)
    payload = torch.load(str(checkpoint), map_location="cpu", pickle_module=dill)
    cfg = payload["cfg"]
    states = payload["state_dicts"]
    target = str(cfg.model.get("_target_", "")) if hasattr(cfg.model, "get") else ""
    if kind == "ksp9" and not target.startswith("ksp9."):
        raise ValueError(f"--policy-kind ksp9 but the checkpoint model targets {target!r} (expected ksp9.policy.KSP9Policy)")
    if kind == "ksp10" and not target.startswith("ksp10."):
        raise ValueError(f"--policy-kind ksp10 but the checkpoint model targets {target!r} (expected ksp10.policy.KSP10Policy)")
    if kind == "ksp7" and not target.startswith("ksp7."):
        raise ValueError(f"--policy-kind ksp7 but the checkpoint model targets {target!r} (expected ksp7.policy.KSP7Policy)")
    if kind == "ksp" and target.startswith("ksp7."):
        raise ValueError(f"checkpoint model targets {target!r}: use --policy-kind ksp7")
    if state_key == "auto":
        state_key = "ema_model" if (kind in ("ksp", "ksp7", "ksp9", "ksp10") and "ema_model" in states) else "model"
    overrides = []
    model_config = cfg.model
    if kind == "bpp":
        from tools.evaluation.evaluate_author_bpp import author_model_config
        model_config, overrides = author_model_config(cfg.model, states["model"], Path(bpp_root))
    filled = []
    if ksp7_legacy_v75:
        # v7.5 (C0 / C0-full) checkpoint on current code: rebuild with the v7.5 encoder defaults, fill post-v7.5 buffers
        if kind != "ksp7":
            raise ValueError("ksp7_legacy_v75 needs kind='ksp7'")
        import ksp7.encoder as _E
        saved = dict(_E.DEFAULT_KSP7)
        try:
            _E.DEFAULT_KSP7.update(V75_ENC_DEFAULTS)
            policy = hydra.utils.instantiate(model_config)
        finally:
            _E.DEFAULT_KSP7.clear()
            _E.DEFAULT_KSP7.update(saved)
        sd = dict(states[state_key])
        fresh = policy.state_dict()
        filled = sorted(set(fresh) - set(sd))
        if any(k.split(".")[-1] not in V75_MISSING_BUFFERS for k in filled):
            raise ValueError(f"ksp7_legacy_v75: unexpected missing keys {filled}")
        sd.update({k: fresh[k] for k in filled})
        keys = policy.load_state_dict(sd, strict=True)
    else:
        policy = hydra.utils.instantiate(model_config)
        keys = policy.load_state_dict(states[state_key], strict=True)
    info = dict(kind=kind, state_key=state_key, model_config_overrides=overrides, model_target=target,
                ksp7_legacy_v75=bool(ksp7_legacy_v75), filled_buffers=filled,
                strict_loading=dict(missing=list(keys.missing_keys), unexpected=list(keys.unexpected_keys)),
                checkpoint_task=str(cfg.task.name))
    del payload
    return policy, cfg, info


def max_prompt_chunks(policy, default: int = 50) -> int:
    enc = policy.obs_encoder
    cfg = getattr(enc, "ksp_cfg", None)
    if isinstance(cfg, dict) and (cfg.get("use_gate") or cfg.get("fixed_keep_method")):
        # gated KSP: ranks are bounded by the kept count, so longer prompts are admissible
        return 4 * int(enc.prompt_pos_emb.shape[1])
    for name in ("prompt_pos_emb",):
        p = getattr(enc, name, None)
        if p is not None and hasattr(p, "shape") and len(p.shape) == 3:
            return int(p.shape[1])
    for name in ("max_prompt_chunks", "max_candidates", "n_max_chunks"):
        v = getattr(enc, name, None)
        if isinstance(v, int):
            return v
    return default


def supports_keep_override(policy) -> bool:
    return callable(getattr(policy.obs_encoder, "set_keep_override", None))


def supports_belief(policy) -> bool:
    """KSP v5 encoder with an inference-time key-belief filter (use_belief checkpoints)."""
    enc = policy.obs_encoder
    cfg = getattr(enc, "ksp_cfg", None)
    return callable(getattr(enc, "set_belief_filter", None)) and isinstance(cfg, dict) and bool(cfg.get("use_belief"))


def take_belief_trace(policy) -> Optional[dict]:
    """Read and clear encoder.belief_trace (dict(q0=[(K,)...], b=[(K,)...], steps)) written by the last
    predict_action; None for non-belief models / belief mode 'off'. Clearing guarantees a stale trace from a
    previous call is never logged twice."""
    enc = policy.obs_encoder
    tr = getattr(enc, "belief_trace", None)
    if tr is None:
        return None
    enc.belief_trace = None
    return dict(q0=[np.asarray(_to_numpy(x), np.float64).reshape(-1) for x in tr.get("q0") or []],
                b=[np.asarray(_to_numpy(x), np.float64).reshape(-1) for x in tr.get("b") or []],
                steps=int(tr.get("steps") or 0))


def _to_numpy(x):
    if x is None:
        return None
    if hasattr(x, "detach"):
        return x.detach().float().cpu().numpy()
    return np.asarray(x)


def is_ksp7(policy) -> bool:
    enc = getattr(policy, "obs_encoder", None)
    return callable(getattr(enc, "compile_prompt", None)) and hasattr(enc, "trace") and hasattr(enc, "compiled")


def ksp7_prompt_to_torch(prompt: dict, device) -> dict:
    """ksp7.eval_prompt numpy prompt dict (batch dim 1) -> torch tensors on `device`."""
    import torch

    def conv(v):
        return torch.from_numpy(np.ascontiguousarray(v)).to(device)
    return dict(obs={k: conv(v) for k, v in prompt["obs"].items()}, action=conv(prompt["action"]),
                metadata={k: conv(v) for k, v in prompt["metadata"].items()})


def ksp7_compiled_info(policy, n_chunks: int) -> Optional[dict]:
    """Kept keys of the compiled KSP7 prompt (encoder.compiled after policy.prompt, compact): keep mask over the n
    prompt chunks, kept_indices, K and whether K exceeds the ordinal-rank table (ranks clamp at max_rank)."""
    enc = policy.obs_encoder
    comp = getattr(enc, "compiled", None)
    if not comp or comp.get("kept_indices") is None:
        return None
    kept = np.asarray(_to_numpy(comp["kept_indices"]), dtype=np.int64).reshape(-1)
    if comp.get("key_steps") is not None:          # v8.2: kept_indices index CANDIDATES, not prompt chunks
        return dict(kept_indices=kept.tolist(), K=int(len(kept)), n_chunks=int(n_chunks),
                    key_steps=[int(x) for x in np.asarray(comp["key_steps"]).reshape(-1)],
                    key_kinds=[int(x) for x in np.asarray(comp["key_kinds"]).reshape(-1)],
                    n_candidates=int(comp.get("n_candidates", 0)))
    keep = np.zeros(int(n_chunks), bool)
    keep[kept[(kept >= 0) & (kept < n_chunks)]] = True
    max_rank = int((getattr(enc, "cfg", None) or {}).get("max_rank", 50))
    out = dict(keep=keep.tolist(), kept_indices=kept.tolist(), n_chunks=int(n_chunks), K=int(len(kept)),
               max_rank=max_rank, rank_clamped=bool(len(kept) > max_rank))
    if comp.get("log_alpha") is not None:
        out["log_alpha_kept"] = [round(float(x), 4) for x in np.asarray(_to_numpy(comp["log_alpha"])).reshape(-1)]
    return out


def take_ksp7_trace(policy) -> Optional[dict]:
    """Read and clear encoder.trace written by the last KSP7 predict_action: prior / belief / window (B, K+1),
    kept_indices (K,), optional match (B, K) and ego_fraction (B, K, 2), as numpy."""
    enc = policy.obs_encoder
    tr = getattr(enc, "trace", None)
    if tr is None:
        return None
    enc.trace = None
    return {k: np.asarray(_to_numpy(v)) for k, v in tr.items() if v is not None}


def compiled_info(policy) -> Optional[dict]:
    info = getattr(policy.obs_encoder, "compiled_info", None)
    if not info:
        return None
    out = {}
    for k in ("keep", "log_alpha", "kept_indices"):
        if k in info and info[k] is not None:
            v = _to_numpy(info[k])
            out[k] = v.astype(bool).tolist() if k == "keep" else v.tolist()
    if "n_chunks" in info:
        out["n_chunks"] = int(info["n_chunks"])
    return out


# ----------------------------------------------------------------------------
# rollout engine
# ----------------------------------------------------------------------------


class RolloutEngine:
    """Runs batches of trials on one native LiberoImageRunner (one task)."""

    def __init__(self, runner, policy, *, log_attention: bool, attention_layer: int = -1):
        self.runner, self.policy = runner, policy
        self.log_attention = log_attention
        self.layer = attention_layer
        if runner.use_goal_image or runner.using_language:
            raise NotImplementedError("goal-image / language conditioned runners are not supported here")
        if runner.prompt_sample_mode != "pair":
            raise NotImplementedError("only pair prompting is supported")

    def _prepare_obs(self, obs, device, horizons=None):
        """Copy of LiberoImageRunner.run.prepare_obs_dict (policy part; no goal image, no language)."""
        import torch
        import torch.nn.functional as F
        from behavior_prompting.common.pytorch_util import dict_apply
        r = self.runner
        vis = dict(obs)
        for img_key in r.sim_rgb_keys:
            rk = r.obs_key_to_runner_key[img_key]
            vis[rk] = (vis[rk] / 255).transpose(0, 1, 4, 2, 3)
        for k in list(vis.keys()):
            vis[r.runner_key_to_obs_key[k]] = vis.pop(k)
        if "ee_ori" in vis:
            quat_wxyz = vis["ee_ori"][..., [3, 0, 1, 2]]
            vis["ee_ori"] = r.rotation_transformer_quatwxyz_to_rot6d.forward(quat_wxyz)
        pod = dict_apply(vis, lambda x: torch.from_numpy(x).to(device=device))
        for k in pod.keys():
            pod[k] = pod[k][:, -(r.key_horizon[k] if horizons is None else horizons[k]):]
        for rgb_key in r.sim_rgb_keys:
            B, T, C, H, W = pod[rgb_key].shape
            pod[rgb_key] = F.interpolate(pod[rgb_key].reshape(B * T, C, H, W), size=(224, 224), mode="bilinear",
                                         align_corners=False).view(B, T, C, 224, 224)
        return pod

    def run_batch(self, init_indices: Sequence[int], prompt_batch, trial_cfgs: Sequence[dict], *,
                  n_chunks: Sequence[int], batch_seed: int, keep_override: Optional[np.ndarray] = None,
                  swap_prompt=None, swap_n_chunks: Optional[int] = None) -> List[dict]:
        """Run len(init_indices) <= n_envs trials. prompt_batch: collated prompt on device with batch n_envs
        or 1 (broadcast); for KSP7 the ksp7.eval_prompt dict (batch 1) on device. Returns one result dict per active
        env. KSP7: the encoder trace is logged at every call. swap_prompt (KSP7 key swap): at the FIRST call the
        action is additionally predicted with this (other-task) prompt from the same observation and the same
        diffusion noise (torch CPU/CUDA RNG state restored), then the true prompt's compiled keys / filter state are
        restored and the true action is executed (the rollout is identical to a run without the swap)."""
        import dill
        import torch
        r, policy = self.runner, self.policy
        env = r.env
        n_envs = len(r.env_fns)
        n_active = len(init_indices)
        if not 1 <= n_active <= n_envs:
            raise ValueError("bad batch size")
        fns = [r.env_init_fn_dills[i] for i in init_indices]
        fns += [r.env_init_fn_dills[init_indices[0]]] * (n_envs - n_active)
        env.call_each("run_dill_function", args_list=[(x,) for x in fns])
        cfgs = list(trial_cfgs) + [None] * (n_envs - n_active)
        env.call_each("run_dill_function",
                      args_list=[(dill.dumps(functools.partial(_env_configure, cfg=c)),) for c in cfgs])
        torch.manual_seed(int(batch_seed) % (2 ** 63))
        np.random.seed(int(batch_seed) % (2 ** 32))
        device = policy.device
        H = r.exec_action_horizon
        policy.reset(action_exec_horizon=H)
        if keep_override is not None:
            policy.obs_encoder.set_keep_override(np.asarray(keep_override, dtype=bool))
        elif supports_keep_override(policy):
            policy.obs_encoder.set_keep_override(None)
        policy.prompt(prompt_batch)
        ksp7 = is_ksp7(policy)
        compiled = ksp7_compiled_info(policy, int(n_chunks[0])) if ksp7 else compiled_info(policy)
        available = policy.num_available_actions()

        obs = env.reset()
        if r.action_rep != "delta":
            raise NotImplementedError("absolute-action runners are not supported by this evaluator")
        open_gripper = np.zeros((n_envs, H, 7))
        open_gripper[:, :, 6] = -1
        waited = 0
        while waited < r.num_open_gripper_steps:
            obs, reward, done, info = env.step(open_gripper)
            waited += H
        env.call_each("run_dill_function", args_list=[(dill.dumps(_env_begin_policy),)] * n_envs)
        pod = self._prepare_obs(obs, device)

        calls: List[dict] = []
        belief_calls: List[dict] = []
        log_belief = supports_belief(policy)
        if log_belief:
            policy.obs_encoder.belief_trace = None
        first_action = None
        done = False
        pred_steps = 0
        kwargs = self._predict_kwargs() if self.log_attention else {}
        ksp7_calls: List[dict] = []
        swap = None
        if ksp7:
            policy.obs_encoder.trace = None
        while not done:
            if ksp7 and swap_prompt is not None and first_action is None:
                swap = self._ksp7_swap_call(pod, swap_prompt, swap_n_chunks)
            if ksp7 and getattr(policy.obs_encoder, "v8_oracle", False):
                prog = env.call_each("run_dill_function", args_list=[(dill.dumps(_env_true_progress),)] * n_envs)
                policy.obs_encoder.v8_oracle_j = torch.as_tensor(np.asarray(prog, np.float32), device=device)
            with torch.inference_mode():
                ad = policy.predict_action(pod, **kwargs)
            if ksp7:
                tr = take_ksp7_trace(policy)
                if tr is not None:
                    ksp7_calls.append(dict(t=int(pred_steps), **tr))
            if log_belief:
                trace = take_belief_trace(policy)
                if trace is not None:
                    belief_calls.append(dict(t=int(pred_steps), **trace))
            raw = ad["action"].detach().to("cpu").float().numpy()
            if first_action is None:
                first_action = raw[:n_active].copy()
            if self.log_attention:
                calls.append(self._attention(ad, n_active, n_chunks, pred_steps))
            action = r.transform_action_for_policy(raw, undo=True)[:, :H]
            obs, reward, done_vec, info = env.step(action)
            done_vec = np.asarray(done_vec).copy()
            for i in range(len(reward)):
                if reward[i] == 1:
                    done_vec[i] = True
            done = bool(np.all(done_vec))
            pod = self._prepare_obs(obs, device)
            pred_steps += action.shape[1]
            if available is not None and pred_steps >= available:
                done = True
        rewards = env.call("get_attr", "reward")
        logs = env.call_each("run_dill_function", args_list=[(dill.dumps(_env_get_log),)] * n_envs)
        policy.reset(action_exec_horizon=H)
        results = []
        for b in range(n_active):
            rw = np.asarray(rewards[b], dtype=np.float64)
            res = dict(success=bool(len(rw) and rw.max() == 1), max_reward=float(rw.max()) if len(rw) else 0.0,
                       env_steps_total=int(len(rw)), log=logs[b], first_action=first_action[b],
                       ksp_compiled=compiled, num_available_actions=available)
            if self.log_attention:
                res["attn_t"] = np.asarray([c["t"] for c in calls], np.int64)
                res["attn_chunks"] = np.stack([c["chunks"][b] for c in calls]).astype(np.float32) if calls else np.zeros((0, n_chunks[b]), np.float32)
                res["attn_sink"] = np.asarray([c["sink"][b] for c in calls], np.float32)
                if calls and calls[0].get("readout") is not None:
                    res["ksp_readout_chunks"] = np.stack([c["readout"][b] for c in calls]).astype(np.float32)
            if ksp7_calls:
                kept = ksp7_calls[0].get("kept_indices")
                rows = [{k: c[k][b] for k in ("prior", "belief", "window", "match", "ego_fraction")
                         if k in c and len(c[k]) > b} for c in ksp7_calls]
                res["ksp7"] = att.summarize_ksp7_calls([c["t"] for c in ksp7_calls], rows, kept, int(n_chunks[b]))
                if ksp7_calls[0].get("progress") is not None:
                    # v8 (§K.5a): progress j (pending key = round(j), n = done) and effect probabilities per call
                    res["ksp8"] = dict(t=np.asarray([c["t"] for c in ksp7_calls], np.int32),
                                       progress=np.asarray([np.asarray(c["progress"]).reshape(-1)[b] for c in ksp7_calls],
                                                           np.float32),
                                       effect=np.stack([np.asarray(c["effect"])[b].reshape(-1) for c in ksp7_calls]
                                                       ).astype(np.float16))
            if swap is not None:
                res["key_swap"] = dict(first_action=swap["action"][b], compiled=swap["compiled"],
                                       trace={k: (v[b] if k != "kept_indices" else v) for k, v in (swap["trace"] or {}).items()})
            if belief_calls:
                kept = (compiled or {}).get("kept_indices")
                rows = [c for c in belief_calls if b < len(c["b"])]
                res["belief"] = att.summarize_belief_calls([c["t"] for c in rows], [c["q0"][b] for c in rows],
                                                           [c["b"][b] for c in rows], kept, int(n_chunks[b]))
            results.append(res)
        return results

    def _ksp7_swap_call(self, pod, swap_prompt, swap_n_chunks) -> dict:
        """First-call key swap (KSP7): predict with the other-task prompt, then restore the true prompt state."""
        import torch
        policy = self.policy
        enc = policy.obs_encoder
        saved = (enc.compiled, enc.belief, enc.transition, enc.trace, getattr(enc, "progress", 1.0))
        cpu_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state() if torch.cuda.is_available() else None
        try:
            policy.prompt(swap_prompt)
            compiled = ksp7_compiled_info(policy, int(swap_n_chunks or 0)) if swap_n_chunks else None
            with torch.inference_mode():
                ad = policy.predict_action(pod)
            trace = take_ksp7_trace(policy)
        finally:
            enc.compiled, enc.belief, enc.transition, enc.trace, enc.progress = saved
            torch.set_rng_state(cpu_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state(cuda_rng)
        action = ad["action"].detach().to("cpu").float().numpy()
        return dict(action=action, trace=trace, compiled=compiled)

    def _predict_kwargs(self) -> dict:
        """need_weights=True; average_attn_weights=False only if predict_action accepts it (BPP does; the KSP
        policy API is specified as predict_action(obs, need_weights=True))."""
        import inspect
        try:
            params = inspect.signature(self.policy.predict_action).parameters
        except (TypeError, ValueError):
            params = {}
        kw = dict(need_weights=True)
        if "average_attn_weights" in params or any(p.kind == p.VAR_KEYWORD for p in params.values()):
            kw["average_attn_weights"] = False
        return kw

    def _attention(self, ad: dict, n_active: int, n_chunks: Sequence[int], t: int) -> dict:
        meta = ad.get("obs_encoder_metadata") or ad.get("encoder_metadata") or ad
        w = _to_numpy(meta.get("prompt_with_obs_transfomer_attention_weights"))
        if w is None:
            raise RuntimeError("policy returned no prompt cross-attention weights with need_weights=True")
        per_col = att.reduce_cross_attention(w, layer=self.layer)
        colmap = _to_numpy(meta.get("ksp_memory_chunk_index"))
        sink = 1.0 - per_col.sum(axis=1)
        chunks = [att.columns_to_chunks(per_col[b:b + 1], int(n_chunks[b]), colmap)[0] for b in range(n_active)]
        readout = None
        q = _to_numpy(meta.get("ksp_readout_q"))
        info = getattr(self.policy.obs_encoder, "compiled_info", None) or {}
        kept = _to_numpy(info.get("kept_indices")) if info else None
        if q is not None and kept is not None:
            readout = [att.readout_to_chunks(q[min(b, len(q) - 1)], kept, int(n_chunks[b])) for b in range(n_active)]
        return dict(t=int(t), chunks=chunks, sink=sink[:n_active], readout=readout)


def build_runner(*, canonical_path: str, shape_meta, out_dir, n_inits: int, n_envs: int, max_steps: int,
                 exec_action_horizon: int, render_gpu_device_id: int, cache_dir):
    """Native LiberoImageRunner with instrumented envs (unseen-task init states init_states[0:n_inits])."""
    from behavior_prompting.train_network.env_runner.libero_image_runner import LiberoImageRunner
    with patched_create_env():
        runner = LiberoImageRunner(
            dataset_path=str(canonical_path), output_dir=str(out_dir), shape_meta=shape_meta, cache_dir=str(cache_dir),
            n_envs=n_envs, n_train=0, n_train_vis=0, n_test=n_inits, n_test_vis=0, max_steps=max_steps,
            exec_action_horizon=exec_action_horizon, vis_prompt=False, vis_actions_rollout=False,
            vis_proprio_rollout=False, vis_trajectory_video=False, vis_attention_map=False, is_seen=False,
            render_gpu_device_id=render_gpu_device_id)
    return runner


def env_batch_size(n_inits: int, n_envs: int) -> int:
    return max(1, min(n_envs, n_inits))


def ceil_div(a: int, b: int) -> int:
    return int(math.ceil(a / b))
