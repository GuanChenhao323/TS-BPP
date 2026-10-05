"""Callable closed-loop LIBERO integration with explicit caller-owned contracts.

The caller supplies an instantiated evaluation policy, a reviewed FULL prompt
encoding, an observation-only checker, and the native environment factory/clock.
This module does not load checkpoints, select test tasks, calibrate thresholds,
generate supervision, or implement recovery controls. Every trial is sequential
and has a fresh belief registry. Evaluator rewards never enter policy inputs.
"""
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import time
from typing import Callable

import h5py
import numpy as np
import torch
from torch.nn import functional as F

from behavior_prompting.train_network.model.common.rotation_transformer import RotationTransformer
from .prompt_structure import StructureEncoding
from .structured_inference import online_step
from .structured_obs_encoder import PromptCacheKey, StructuredContext
from .structured_runtime import StructuredRuntime
from .structured_training import JointStructuredDiffusionPolicy


RAW_KEYS = ("agentview_image", "robot0_eye_in_hand_image", "robot0_eef_pos",
            "robot0_eef_quat", "robot0_gripper_qpos")
POLICY_KEYS = ("agentview_rgb", "eye_in_hand_rgb", "ee_pos", "ee_ori", "gripper_states")


@dataclass(frozen=True)
class ObservationChecks:
    quality: float
    history_sufficient: bool
    condition_check_supports_rollback: bool
    recoverable: bool

    def __post_init__(self):
        if isinstance(self.quality, bool) or not math.isfinite(self.quality) or not 0 <= self.quality <= 1:
            raise ValueError("Checker quality must be explicit and finite in [0,1]")
        if any(type(value) is not bool for value in (self.history_sufficient,
                self.condition_check_supports_rollback, self.recoverable)):
            raise ValueError("Checker decisions must be explicit bool values")


def encoding_sha256(encoding):
    """Bind all structure tensors and diagnostics, without reducing the prompt."""
    digest = hashlib.sha256()
    def add(name, value):
        digest.update(name.encode("ascii"))
        if torch.is_tensor(value):
            value = value.detach().contiguous().cpu()
            digest.update(str((value.dtype, tuple(value.shape))).encode("ascii"))
            digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif value is None:
            digest.update(b"None")
        elif isinstance(value, dict):
            for key in sorted(value, key=lambda item: (type(item).__name__, str(item))):
                add(name + "." + json.dumps(key, ensure_ascii=True), value[key])
        elif isinstance(value, (tuple, list)):
            for index, item in enumerate(value):
                add(name + "." + str(index), item)
        else:
            digest.update(json.dumps(value, sort_keys=True, allow_nan=False).encode("ascii"))
    for name, value in vars(encoding.structure).items():
        add(name, value)
    add("diagnostics", encoding.diagnostics)
    return digest.hexdigest()


@dataclass(frozen=True)
class ReviewedPrompt:
    encoding: StructureEncoding
    key: PromptCacheKey
    source_sha256: str
    time_contract_sha256: str
    full_source_observations: int
    full_source_actions: int
    source_role: str
    review_receipt: str

    def __post_init__(self):
        if not isinstance(self.encoding, StructureEncoding) or not isinstance(self.key, PromptCacheKey):
            raise ValueError("Supply the reviewed structured encoding and explicit version key")
        if any(re.fullmatch(r"[0-9a-f]{64}", value) is None
               for value in (self.source_sha256, self.time_contract_sha256)):
            raise ValueError("Prompt source and time contract require SHA256 identifiers")
        if self.source_role not in {"train", "test"} or not self.review_receipt:
            raise ValueError("A reviewed TRAIN or held-out TEST behavior prompt source is required")
        if any(type(value) is not int or value <= 0
               for value in (self.full_source_observations, self.full_source_actions)):
            raise ValueError("Full prompt source lengths must be positive explicit counts")

    def receipt(self):
        return {**vars(self.key), "source_sha256": self.source_sha256,
                "time_contract_sha256": self.time_contract_sha256,
                "full_source_observations": self.full_source_observations,
                "full_source_actions": self.full_source_actions,
                "source_role": self.source_role, "review_receipt": self.review_receipt,
                "encoding_sha256": encoding_sha256(self.encoding),
                "full_source_binding": "caller-reviewed; runner does not reopen source demonstrations"}


@dataclass(frozen=True)
class LiberoTrial:
    uid: str
    task_name: str
    family: str
    role: str
    init_state_index: int
    init_state: np.ndarray
    prompt: ReviewedPrompt

    def __post_init__(self):
        if re.fullmatch(r"[A-Za-z0-9_-]+", self.uid) is None:
            raise ValueError("Trial UID must be a safe unique path component")
        if not self.task_name or not self.family or self.role not in ("test", "engineering"):
            raise ValueError("Explicit task, family and TEST/engineering role are required")
        if type(self.init_state_index) is not int or self.init_state_index < 0:
            raise ValueError("Initial-state source index must be explicit")
        if (not isinstance(self.init_state, np.ndarray) or self.init_state.ndim != 1
                or not len(self.init_state) or not np.isfinite(self.init_state).all()):
            raise ValueError("Supply the actual finite native initial state")


def create_native_environment(*, bddl_file_name, action_rep, camera_heights,
                              camera_widths, render_gpu_device_id, render_size=None):
    """Native BPP wrapper: upright returned RGB and unchanged OSC_POSE controls."""
    from behavior_prompting.train_network.env.libero.env_wrapper import ControlEnvForRunner
    if action_rep not in ("delta", "abs"):
        raise ValueError("Native action representation must be delta or abs")
    return ControlEnvForRunner(bddl_file_name=bddl_file_name,
        camera_heights=camera_heights, camera_widths=camera_widths,
        control_delta=action_rep == "delta", has_renderer=False,
        has_offscreen_renderer=True, render_size=render_size,
        render_gpu_device_id=render_gpu_device_id)


class _Trace:
    """Append-only T+1 observations, issued/acknowledged controls and JSON events."""
    def __init__(self, directory, *, record_rgb=True):
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=False)
        self.file = h5py.File(directory / "trace.hdf5", "x")
        self.events = (directory / "events.jsonl").open("x", encoding="ascii", newline="\n")
        self.record_rgb = record_rgb
        self.file.attrs['rgb_recorded'] = record_rgb
        self.file.attrs["time_convention"] = "live T+1: obs[k] -> action[k] -> obs[k+1]"
        self.file.attrs["rgb_orientation"] = "native ControlEnvForRunner upright; no additional flip"
        self.file.attrs["observation_time"] = "caller-declared native control clock at observation availability"

    def append(self, name, value):
        value = np.asarray(value)
        if name not in self.file:
            self.file.create_dataset(name, shape=(0, *value.shape), maxshape=(None, *value.shape),
                                     dtype=value.dtype, chunks=True, compression="gzip")
        dataset = self.file[name]
        dataset.resize(len(dataset) + 1, axis=0)
        dataset[-1] = value

    def event(self, **event):
        self.events.write(json.dumps(event, sort_keys=True, allow_nan=False) + "\n")
        self.events.flush()
        self.file.flush()

    def observation(self, obs, clock, wall):
        for key in RAW_KEYS:
            if self.record_rgb or key not in RAW_KEYS[:2]:
                self.append("observations/" + key, obs[key])
        self.append("observations/control_time", np.float64(clock))
        self.append("observations/availability_wall_time", np.float64(wall))

    def close(self):
        self.events.close()
        self.file.close()


class _ObservedHistory:
    def __init__(self, runner):
        self.runner = runner
        self.observations, self.times, self.actions, self.action_times = [], [], [], []

    def append_observation(self, raw, clock):
        raw = {key: np.array(raw[key], copy=True) for key in RAW_KEYS}
        if (not math.isfinite(clock) or (self.times and clock <= self.times[-1])
                or any(not np.isfinite(value).all() for value in raw.values())):
            raise ValueError("Actual observation values/clock must be finite and strictly ordered")
        for key in RAW_KEYS[:2]:
            if raw[key].dtype != np.uint8 or raw[key].ndim != 3 or raw[key].shape[-1] != 3:
                raise ValueError("Native RGB must be uint8 HWC")
        if any(raw[key].shape != shape for key, shape in zip(RAW_KEYS[2:], ((3,), (4,), (2,)))):
            raise ValueError("Native proprioception has incompatible dimensions")
        self.observations.append(raw)
        self.times.append(float(clock))

    def append_action(self, action, clock):
        if (len(self.actions) != len(self.observations) - 2
                or clock != self.times[-1] or clock <= self.times[-2]):
            raise ValueError("Acknowledged action must bind consecutive actual T+1 observations")
        self.actions.append(self.runner.to_policy_action(action))
        self.action_times.append(float(clock))

    def tensors(self, *, reference_index=None):
        """Same real-clock anchor selection as causal_history, without future targets."""
        runner = self.runner
        times = np.asarray(self.times)
        now, index = times[-1], len(times) - 1
        candidates = np.flatnonzero(times >= now - runner.history_seconds)
        sparse = runner.policy.obs_encoder.locator_source == 'native_current'
        if sparse:
            previous = max(0, index - 1)
            first = previous if reference_index is None else min(previous, reference_index)
            if not 0 <= first <= index or runner.history_steps < 3:
                raise ValueError('Sparse online history needs a real causal attempt and at least three lowdim slots')
            grid = np.linspace(times[first], now, runner.history_steps - 2)
            candidates = np.unique(np.r_[np.searchsorted(times, grid, side='right') - 1, previous, index])
        elif len(candidates) > runner.history_steps:
            grid = np.linspace(times[candidates[0]], now, runner.history_steps)
            chosen = np.searchsorted(times[candidates], grid, side="right") - 1
            candidates = np.unique(candidates[chosen])
            candidates[-1] = index
        anchors = np.full(runner.history_steps, candidates[0], dtype=np.int64)
        valid = np.zeros(runner.history_steps, dtype=bool)
        anchors[-len(candidates):], valid[-len(candidates):] = candidates, True
        pairs = np.stack((np.maximum(anchors - 1, 0), anchors), axis=-1)
        first_valid = (pairs[:, 0] < anchors) & (times[pairs[:, 0]] >= now - runner.history_seconds)
        pairs[~first_valid, 0] = anchors[~first_valid]
        pair_valid = np.stack((first_valid & valid, valid), -1)
        actions = np.zeros((runner.history_steps, 10), dtype=np.float32)
        action_valid = np.zeros(runner.history_steps, dtype=bool)
        action_offsets = np.zeros(runner.history_steps, dtype=np.float64)
        action_times = np.asarray(self.action_times)
        for slot in np.flatnonzero(valid):
            executed = np.flatnonzero((action_times <= times[anchors[slot]])
                                     & (action_times >= (times[candidates[0]] if sparse else now - runner.history_seconds)))
            if len(executed):
                action_id = executed[-1]
                actions[slot] = self.actions[action_id]
                action_valid[slot] = True
                action_offsets[slot] = action_times[action_id] - now
        current_ids = np.array([max(0, index - 1), index])
        current = runner.prepare_observations({key: np.stack([self.observations[i][key]
                                               for i in current_ids])[None] for key in RAW_KEYS})
        history_obs = runner.prepare_observations({key: np.stack([self.observations[i][key]
            for i in pairs.reshape(-1)])[None].reshape(1, runner.history_steps, 2,
                    *self.observations[0][key].shape) for key in (RAW_KEYS[2:] if sparse else RAW_KEYS)})
        tensor = lambda value: torch.as_tensor(value, device=runner.policy.device)
        history = dict(history_obs=history_obs,
            history_pair_valid=tensor(pair_valid[None]),
            history_offsets=tensor((times[anchors] - now)[None]),
            history_action_exec=tensor(actions[None]).to(runner.policy.dtype),
            history_action_valid=tensor(action_valid[None]),
            history_action_offsets=tensor(action_offsets[None]))
        if sparse:
            slots = np.full(runner.history_steps, -1, dtype=np.int64)
            slots[valid & (anchors == current_ids[0])] = 0
            slots[valid & (anchors == current_ids[1])] = 1
            history['current_feature_indices'] = tensor(slots[None])
            history['history_rgb_valid'] = tensor((slots >= 0)[None])
        return current, history, {"observation_index": index, "observation_time": float(now),
            "current_indices": current_ids.tolist(), "history_pairs": pairs.tolist(),
            "history_pair_valid": pair_valid.tolist(), "history_action_valid": action_valid.tolist()}


class LiberoJointRunner:
    """Sequential native trials; stopped/blocked/error trials retain their denominator."""
    def __init__(self, policy, *, shape_meta, env_factory: Callable,
                 observation_clock: Callable, clock_id: str, quality_checker: Callable,
                 quality_checker_id: str, exec_action_horizon=12, max_steps=550,
                 history_steps=8, history_seconds=2.0):
        if not isinstance(policy, JointStructuredDiffusionPolicy) or policy.training:
            raise ValueError("Supply an instantiated JointStructuredDiffusionPolicy in eval mode")
        if not callable(quality_checker) or not quality_checker_id:
            raise ValueError("Explicit observation-only quality checker and its provenance are required")
        if not callable(env_factory) or not callable(observation_clock) or not clock_id:
            raise ValueError("Explicit native factory and actual observation clock are required")
        if set(shape_meta["obs"]) != set(POLICY_KEYS) or any(
                shape_meta["obs"][key]["horizon"] != 2 for key in POLICY_KEYS):
            raise ValueError("This runner requires the native five-modality two-frame LIBERO contract")
        if (shape_meta["action"]["shape"] != [10] or policy.action_dim != 10
                or shape_meta["action"]["horizon"] != policy.action_horizon):
            raise ValueError("Explicit native action metadata must match the instantiated policy")
        if shape_meta["action"].get("rep") not in ("delta", "abs"):
            raise ValueError("Explicit native delta/abs action representation is required")
        if (tuple(policy.obs_encoder.current_keys) != tuple(POLICY_KEYS)
                and set(policy.obs_encoder.current_keys) != set(POLICY_KEYS)):
            raise ValueError("Policy current keys differ from native LIBERO")
        # The adapter stores the exact native tokenizer/current encoder metadata.
        native_shapes = policy.obs_encoder.current_encoder.shape_meta["obs"]
        if any(tuple(shape_meta["obs"][key]["shape"]) != tuple(native_shapes[key]["shape"])
               for key in POLICY_KEYS):
            raise ValueError("Explicit observation shapes differ from the policy's native encoder")
        if any(type(value) is not int or value <= 0 for value in (exec_action_horizon, max_steps, history_steps)):
            raise ValueError("Execution and history counts must be positive integers")
        if exec_action_horizon > policy.action_horizon or not math.isfinite(history_seconds) or history_seconds <= 0:
            raise ValueError("Execution prefix/history duration is incompatible")
        self.policy, self.shape_meta = policy, shape_meta
        self.env_factory, self.observation_clock, self.clock_id = env_factory, observation_clock, clock_id
        self.quality_checker, self.quality_checker_id = quality_checker, quality_checker_id
        self.exec_action_horizon, self.max_steps = exec_action_horizon, max_steps
        self.history_steps, self.history_seconds = history_steps, float(history_seconds)
        self.settling_steps = math.ceil(10 / exec_action_horizon) * exec_action_horizon
        self.total_budget = max_steps + self.settling_steps
        self.rotation = RotationTransformer(from_rep="axis_angle", to_rep="rotation_6d")
        self.quaternion_rotation = RotationTransformer(from_rep="quaternion", to_rep="rotation_6d")
        self.quaternion_matrix = RotationTransformer(from_rep="quaternion", to_rep="matrix")
        self.axis_matrix = RotationTransformer(from_rep="axis_angle", to_rep="matrix")

    def to_native_action(self, action):
        action = np.asarray(action)
        if action.shape[-1] != 10 or not np.isfinite(action).all():
            raise ValueError("Policy action must be finite native 10D")
        return np.concatenate((action[..., :3], self.rotation.inverse(action[..., 3:9]), action[..., -1:]), -1)

    def to_policy_action(self, action):
        action = np.asarray(action)
        if action.shape[-1] != 7 or not np.isfinite(action).all():
            raise ValueError("Executed native action must be finite 7D")
        return np.concatenate((action[..., :3], self.rotation.forward(action[..., 3:6]), action[..., -1:]), -1)

    def prepare_observations(self, raw):
        """Native RGB range/resize and xyzw->wxyz->6D; wrapper already flips RGB."""
        result = {}
        for raw_key, policy_key in zip(RAW_KEYS, POLICY_KEYS):
            if raw_key not in raw:
                continue
            value = np.asarray(raw[raw_key])
            if policy_key.endswith("rgb"):
                leading = value.shape[:-3]
                value = torch.as_tensor(value, device=self.policy.device, dtype=self.policy.dtype)
                value = value.reshape(-1, *value.shape[-3:]).permute(0, 3, 1, 2) / 255
                size = self.shape_meta["obs"][policy_key]["shape"][-2:]
                value = F.interpolate(value, size=size, mode="bilinear", align_corners=False)
                result[policy_key] = value.reshape(*leading, *value.shape[-3:])
            else:
                if policy_key == "ee_ori":
                    value = self.quaternion_rotation.forward(value[..., [3, 0, 1, 2]])
                result[policy_key] = torch.as_tensor(value, device=self.policy.device, dtype=self.policy.dtype)
        return result

    def settling_action(self, raw):
        if self.shape_meta["action"]["rep"] == "delta":
            return np.array([0., 0., 0., 0., 0., 0., -1.])
        matrix = self.quaternion_matrix.forward(raw["robot0_eef_quat"][[3, 0, 1, 2]])
        angle = -np.pi / 2
        matrix = matrix @ np.array([[np.cos(angle), -np.sin(angle), 0],
                                   [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
        return np.concatenate((raw["robot0_eef_pos"], self.axis_matrix.inverse(matrix), [-1.]))

    @torch.no_grad()
    def run(self, trials, output_dir, *, generator=None, rgb_trace_trials=None):
        if self.policy.training:
            raise ValueError("Policy must remain in eval mode before native initialization")
        trials = tuple(trials)
        if not trials or any(not isinstance(trial, LiberoTrial) for trial in trials):
            raise ValueError("Supply a nonempty explicit trial plan")
        if len({trial.uid for trial in trials}) != len(trials):
            raise ValueError("Trial UIDs must be unique")
        if len({trial.role for trial in trials}) != 1:
            raise ValueError("Engineering and TEST trials require separate result denominators")
        rgb_uids = {trial.uid for trial in trials} if rgb_trace_trials is None else set(rgb_trace_trials)
        if not rgb_uids <= {trial.uid for trial in trials}:
            raise ValueError('RGB trace selection contains an unplanned trial')
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=False)
        plan = {"planned_trials": len(trials), "clock_id": self.clock_id,
                "quality_checker_id": self.quality_checker_id, "execution_horizon": self.exec_action_horizon,
                "base_action_budget": self.max_steps, "native_settling_budget": self.settling_steps,
                "total_action_budget": self.total_budget, "shape_meta": self.shape_meta,
                "history_steps": self.history_steps, "history_seconds": self.history_seconds,
                "rgb_trace_trials": sorted(rgb_uids),
                "trials": [{"uid": t.uid, "task_name": t.task_name, "family": t.family,
                    "role": t.role, "init_state_index": t.init_state_index,
                    "init_state_sha256": hashlib.sha256(t.init_state.tobytes()).hexdigest(),
                    "prompt": t.prompt.receipt()} for t in trials]}
        (output / "plan.json").write_text(json.dumps(plan, indent=2, allow_nan=False) + "\n", encoding="ascii")
        results = [self._run_trial(trial, output, generator=generator,
                                 record_rgb=trial.uid in rgb_uids) for trial in trials]
        report = {"role": trials[0].role, "planned_trials": len(trials), "recorded_trials": len(results),
                  "native_successes": sum(result["native_success"] is True for result in results),
                  "native_success_rate_all_planned": sum(result["native_success"] is True
                                                          for result in results) / len(trials),
                  "status_counts": {status: sum(r["status"] == status for r in results)
                                    for status in sorted({r["status"] for r in results})}, "trials": results}
        (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="ascii")
        return report

    def _run_trial(self, trial, output, *, generator, record_rgb=True):
        trace = _Trace(output / trial.uid, record_rgb=record_rgb)
        env, acknowledged, issued, settling_count = None, 0, 0, 0
        native_success, max_reward, status, reason = None, None, "error", "trial_not_initialized"
        runtime = StructuredRuntime(self.policy.runtime_config, training=False,
                                    history_steps=self.history_steps, history_seconds=self.history_seconds)
        history = _ObservedHistory(self)
        prompt_hash = encoding_sha256(trial.prompt.encoding)
        pending_command = None
        failure_phase = "initialization"
        try:
            self.policy.reset(action_exec_horizon=self.exec_action_horizon)
            env = self.env_factory(trial)
            if trial.role == "test":
                from behavior_prompting.train_network.env.libero.env_wrapper import ControlEnvForRunner
                if not isinstance(env, ControlEnvForRunner):
                    raise ValueError("Formal TEST trials require the actual native ControlEnvForRunner")
            trace.event(kind="environment_created", role=trial.role,
                        environment_class=type(env).__module__ + "." + type(env).__name__)
            env.register_init_state(None)
            env.seed(7)
            env.reset()
            env.register_init_state(trial.init_state)
            raw = env.reset()
            clock = float(self.observation_clock(env))
            history.append_observation(raw, clock)
            trace.observation(history.observations[-1], clock, time.perf_counter())
            native_success, max_reward = False, 0.
            settle_action = self.settling_action(history.observations[0])
            done = False
            while acknowledged < self.total_budget and not done:
                phase = "settling" if settling_count < self.settling_steps else "policy"
                if phase == "settling":
                    controls = np.repeat(settle_action[None], self.exec_action_horizon, axis=0)
                    decision_event = None
                else:
                    failure_phase = "policy_inference"
                    if encoding_sha256(trial.prompt.encoding) != prompt_hash:
                        raise ValueError("Reviewed prompt encoding changed during the trial")
                    reference = (runtime.attempt_reference(trial.uid) if runtime.has_environment(trial.uid) else None)
                    current, past, indices = history.tensors(reference_index=(
                        None if reference is None else reference['observation_index']))
                    # Detached clones protect actual history from checker mutation.
                    checker_current = {key: value.detach().clone() for key, value in current.items()}
                    checker_history = {key: ({k: v.detach().clone() for k, v in value.items()}
                        if isinstance(value, dict) else value.detach().clone()) for key, value in past.items()}
                    checks = self.quality_checker(checker_current, checker_history)
                    if not isinstance(checks, ObservationChecks):
                        raise ValueError("Observation-only checker must return explicit ObservationChecks")
                    current_tokens = None
                    if self.policy.obs_encoder.locator_source == 'native_current':
                        current_tokens = self.policy.obs_encoder.encode_current_observation(
                            self.policy.normalizer.normalize(current))
                        native_features = current_tokens.reshape(1, 2, len(self.policy.obs_encoder.current_keys), -1)
                        slots = past['current_feature_indices']
                        past['rgb_features'] = {key:native_features[:, :, modality][
                            torch.arange(1, device=slots.device)[:, None], slots.clamp_min(0)].masked_fill(
                            (slots < 0)[..., None], 0) for modality,key in enumerate(self.policy.obs_encoder.current_rgb_keys)}
                    tokens, offsets, valid = self.policy.encode_history(past)
                    context = StructuredContext(tokens, offsets, valid,
                        torch.ones(1, dtype=torch.bool, device=tokens.device),
                        torch.zeros_like(offsets, dtype=torch.bool), encoding=trial.prompt.encoding,
                        current_tokens=current_tokens)
                    result = online_step(self.policy, runtime, context=context, current_obs=current,
                        env_ids=(trial.uid,), prompt_uid=trial.prompt.key.prompt_uid,
                        model_version=trial.prompt.key.model_version,
                        observation_index=torch.tensor([indices["observation_index"]], dtype=torch.long,
                                                       device=tokens.device),
                        observation_time=torch.tensor([indices["observation_time"]], dtype=torch.float64,
                                                      device=tokens.device),
                        quality=torch.tensor([checks.quality], device=tokens.device),
                        history_sufficient=torch.tensor([checks.history_sufficient], device=tokens.device),
                        condition_check_supports_rollback=torch.tensor([checks.condition_check_supports_rollback],
                                                                      device=tokens.device),
                        recoverable=torch.tensor([checks.recoverable], device=tokens.device), generator=generator)
                    decision = result["runtime_decisions"][0]
                    model_meta = result["obs_encoder_metadata"]
                    decision_event = dict(kind="decision", **indices, checks=asdict(checks),
                        runtime_state=asdict(decision.state), action_allowed=decision.action_allowed,
                        diffusion_rows=int(len(result["row_indices"])),
                        belief=decision.belief.cpu().tolist(), actor_beta=decision.actor_beta.cpu().tolist(),
                        effect_eligible=decision.effect_eligible.cpu().tolist(),
                        locator_probabilities=model_meta["locator_probabilities"][0].float().cpu().tolist(),
                        effect_logits=model_meta["effect_logits"][0].float().cpu().tolist(),
                        effect_probabilities=model_meta["effect_logits"][0].float().sigmoid().cpu().tolist(),
                        effect_valid=model_meta["effect_valid"][0].cpu().tolist(),
                        lookup_valid=bool(model_meta["valid_rows"][0]),
                        history_offsets=offsets.cpu().tolist(), history_token_valid=valid.cpu().tolist())
                    trace.event(**decision_event)
                    if not len(result["row_indices"]):
                        status = "model_completed" if decision.state.status == "completed" else "blocked"
                        reason = decision.state.reason
                        break
                    if result["env_ids"] != (trial.uid,) or result["row_indices"].tolist() != [0]:
                        raise RuntimeError("Online action row does not bind the current environment")
                    controls = self.to_native_action(result["action"][0].cpu().numpy())[:self.exec_action_horizon]
                macro_start, macro_done = acknowledged, False
                for control in controls:
                    if acknowledged >= self.total_budget:
                        break
                    issue_wall = time.perf_counter()
                    if control.shape != (7,) or not np.isfinite(control).all():
                        raise ValueError("Native controls must be finite 7D before dispatch")
                    failure_phase = "pre_issue_trace_persistence"
                    trace.event(kind="control_issued", command_index=issued, observation_index=len(history.times)-1,
                                phase=phase, issue_wall_time=issue_wall, action7=control.tolist())
                    pending_command = issued
                    issued += 1
                    failure_phase = "control_execution"
                    raw, reward, raw_done, info = env.step(control.copy())
                    completion_wall = time.perf_counter()
                    # A returned native step confirms execution independently
                    # of subsequent observation validation or trace persistence.
                    command_index = pending_command
                    pending_command = None
                    acknowledged += 1
                    settling_count += int(phase == "settling")
                    failure_phase = "returned_observation_validation"
                    reward = float(reward)
                    if not math.isfinite(reward) or type(raw_done) not in (bool, np.bool_):
                        raise ValueError("Native step returned invalid reward/done")
                    max_reward = max(max_reward, reward)
                    native_success = max_reward >= 1.
                    clock = float(self.observation_clock(env))
                    history.append_observation(raw, clock)
                    history.append_action(control, clock)
                    failure_phase = "trace_persistence"
                    trace.observation(history.observations[-1], clock, completion_wall)
                    trace.append("actions/native7", control)
                    trace.append("actions/policy10", history.actions[-1])
                    trace.append("actions/completion_control_time", np.float64(clock))
                    trace.append("actions/issue_wall_time", np.float64(issue_wall))
                    trace.append("actions/completion_wall_time", np.float64(completion_wall))
                    trace.append("actions/settling", np.bool_(phase == "settling"))
                    trace.append("evaluator/reward", np.float64(reward))
                    trace.append("evaluator/raw_done", np.bool_(raw_done))
                    trace.event(kind="control_acknowledged", command_index=command_index,
                                observation_index=len(history.times)-1, phase=phase,
                                completion_control_time=clock, completion_wall_time=completion_wall,
                                reward=reward, raw_done=bool(raw_done))
                    failure_phase = "macro_execution"
                    if raw_done or acknowledged >= self.total_budget:
                        macro_done = True
                        break
                trace.event(kind="macrostep", phase=phase, action_start=macro_start,
                            action_end=acknowledged, native_max_reward=max_reward,
                            raw_done_or_budget=macro_done)
                # Match native runner: reward success is decided after the entire
                # executed macro prefix, not injected into the actor or history.
                native_success = max_reward >= 1.
                if phase == "policy" and native_success:
                    status, reason, done = "native_success", "native_reward_at_macro_boundary", True
                elif macro_done:
                    status, reason, done = "native_done" if raw_done else "budget_exhausted", \
                                          "raw_environment_done" if raw_done else "total_native_budget", True
            if status == "error":
                status, reason = "budget_exhausted", "total_native_budget"
        except Exception as error:
            # One trial boundary preserves failed trials and never retries or
            # substitutes an action. A raised step leaves execution unknown.
            status, reason = "error", type(error).__name__ + ": " + str(error)
            trace.event(kind="error", reason=reason, failure_phase=failure_phase,
                        actions_acknowledged=acknowledged, unacknowledged_command_index=pending_command)
        finally:
            if env is not None:
                try:
                    env.close()
                except Exception as error:
                    failure_phase = "environment_close"
                    status, reason = "error", "environment_close: " + type(error).__name__ + ": " + str(error)
                    trace.event(kind="error", reason=reason, unacknowledged_command_index=pending_command)
            trace.close()
        result = dict(uid=trial.uid, task_name=trial.task_name, family=trial.family, role=trial.role,
                      init_state_index=trial.init_state_index, status=status, reason=reason,
                      native_success=native_success, native_max_reward=max_reward,
                      commands_issued=issued, actions_acknowledged=acknowledged,
                      unacknowledged_command_index=pending_command, settling_actions=settling_count,
                      failure_phase=failure_phase if status == "error" else None,
                      policy_actions=acknowledged-settling_count, total_budget=self.total_budget,
                      prompt_encoding_sha256=prompt_hash)
        (output / trial.uid / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                                                        encoding="ascii")
        return result
