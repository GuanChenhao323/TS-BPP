"""Real native LIBERO dispatch for the independently named history control.

No trial is launched by importing this module. Raw sensor/physical-clock/history
and trace helpers are the same reviewed implementation used by the TS runner.
No privileged labels, rewards, native goal predicates or trial IDs enter actor
conditioning. The one trial exception boundary records errors without retries.
"""
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import time

import numpy as np
import torch

from behavior_prompting.train_network.env.libero.env_wrapper import ControlEnvForRunner
from behavior_prompting.train_network.model.common.rotation_transformer import RotationTransformer
from tsbpp.libero_joint_runner import RAW_KEYS, POLICY_KEYS, _ObservedHistory, _Trace

from .history_policy import HistoryMatchedDiffusionPolicy


def tensor_tree_sha256(value):
    digest = hashlib.sha256()
    def visit(item):
        if torch.is_tensor(item):
            item = item.detach().contiguous().cpu()
            digest.update(str((item.dtype, tuple(item.shape))).encode('ascii'))
            digest.update(item.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(item, dict):
            for key in sorted(item):
                digest.update(key.encode('ascii'))
                visit(item[key])
        else:
            raise ValueError('Reviewed prompt payloads contain only explicit tensor mappings')
    visit(value)
    return digest.hexdigest()


@dataclass(frozen=True)
class ReviewedControlPrompt:
    inputs: dict
    prompt_uid: str
    model_version: str
    normalizer_version: str
    source_sha256: str
    time_contract_sha256: str
    review_receipt: str
    source_role: str = 'train'

    def __post_init__(self):
        if (self.source_role != 'train' or not self.review_receipt
                or any(not isinstance(value, str) or not value for value in self.version)
                or any(re.fullmatch('[0-9a-f]{64}', value) is None
                       for value in (self.source_sha256, self.time_contract_sha256))):
            raise ValueError('Supply the reviewed complete TRAIN prompt and explicit source/version receipts')

    @property
    def version(self):
        return self.model_version, self.normalizer_version, self.prompt_uid

    def receipt(self):
        return dict(prompt_uid=self.prompt_uid, model_version=self.model_version,
            normalizer_version=self.normalizer_version, source_role=self.source_role,
            source_sha256=self.source_sha256, time_contract_sha256=self.time_contract_sha256,
            review_receipt=self.review_receipt, input_sha256=tensor_tree_sha256(self.inputs))


@dataclass(frozen=True)
class ControlTrial:
    uid: str
    task_name: str
    family: str
    role: str
    init_state_index: int
    init_state: np.ndarray
    prompt: ReviewedControlPrompt

    def __post_init__(self):
        if (re.fullmatch('[A-Za-z0-9_-]+', self.uid) is None or not self.task_name or not self.family
                or self.role not in ('test', 'engineering') or type(self.init_state_index) is not int
                or self.init_state_index < 0 or not isinstance(self.prompt, ReviewedControlPrompt)
                or not isinstance(self.init_state, np.ndarray) or self.init_state.ndim != 1
                or not len(self.init_state) or not np.isfinite(self.init_state).all()):
            raise ValueError('Require an explicit native trial, initial state and reviewed full prompt')


class LiberoHistoryControlRunner:
    def __init__(self, policy, *, shape_meta, env_factory, observation_clock, clock_id,
                 exec_action_horizon=12, max_steps=550, history_steps=8, history_seconds=2.0):
        if not isinstance(policy, HistoryMatchedDiffusionPolicy) or policy.training:
            raise ValueError('Supply an instantiated named control in eval mode')
        if not callable(env_factory) or not callable(observation_clock) or not clock_id:
            raise ValueError('Require an explicit native environment factory and physical clock')
        if (set(shape_meta['obs']) != set(POLICY_KEYS) or any(shape_meta['obs'][key]['horizon'] != 2 for key in POLICY_KEYS)
                or shape_meta['action']['shape'] != [10] or shape_meta['action']['horizon'] != policy.action_horizon
                or shape_meta['action'].get('rep') not in ('delta', 'abs')):
            raise ValueError('Require the same five-modality, two-frame, native 10D policy contract')
        if any(type(value) is not int or value < 1 for value in (exec_action_horizon, max_steps, history_steps)):
            raise ValueError('Action and history budgets must be explicit positive integers')
        if exec_action_horizon > policy.action_horizon or not math.isfinite(history_seconds) or history_seconds <= 0:
            raise ValueError('Invalid control prefix or physical history duration')
        native_shapes = policy.obs_encoder.current_encoder.shape_meta['obs']
        if any(tuple(shape_meta['obs'][key]['shape']) != tuple(native_shapes[key]['shape']) for key in POLICY_KEYS):
            raise ValueError('Runner camera/proprio shapes differ from the actual policy')
        self.policy, self.shape_meta = policy, shape_meta
        self.env_factory, self.observation_clock, self.clock_id = env_factory, observation_clock, clock_id
        self.exec_action_horizon, self.max_steps = exec_action_horizon, max_steps
        self.history_steps, self.history_seconds = history_steps, float(history_seconds)
        self.settling_steps = math.ceil(10 / exec_action_horizon) * exec_action_horizon
        self.total_budget = max_steps + self.settling_steps
        self.rotation = RotationTransformer(from_rep='axis_angle', to_rep='rotation_6d')
        self.quaternion_rotation = RotationTransformer(from_rep='quaternion', to_rep='rotation_6d')
        self.quaternion_matrix = RotationTransformer(from_rep='quaternion', to_rep='matrix')
        self.axis_matrix = RotationTransformer(from_rep='axis_angle', to_rep='matrix')

    def to_native_action(self, action):
        action = np.asarray(action)
        if action.shape[-1] != 10 or not np.isfinite(action).all():
            raise ValueError('Policy control must be finite native 10D')
        return np.concatenate((action[..., :3], self.rotation.inverse(action[..., 3:9]), action[..., -1:]), -1)

    def to_policy_action(self, action):
        action = np.asarray(action)
        if action.shape[-1] != 7 or not np.isfinite(action).all():
            raise ValueError('Executed native command must be finite 7D')
        return np.concatenate((action[..., :3], self.rotation.forward(action[..., 3:6]), action[..., -1:]), -1)

    def prepare_observations(self, raw):
        from torch.nn import functional as F
        result = {}
        for source, target in zip(RAW_KEYS, POLICY_KEYS):
            value = np.asarray(raw[source])
            if target.endswith('rgb'):
                leading = value.shape[:-3]
                value = torch.as_tensor(value, device=self.policy.device, dtype=self.policy.dtype)
                value = value.reshape(-1, *value.shape[-3:]).permute(0, 3, 1, 2) / 255
                value = F.interpolate(value, size=self.shape_meta['obs'][target]['shape'][-2:],
                                      mode='bilinear', align_corners=False)
                result[target] = value.reshape(*leading, *value.shape[-3:])
            else:
                if target == 'ee_ori':
                    value = self.quaternion_rotation.forward(value[..., [3, 0, 1, 2]])
                result[target] = torch.as_tensor(value, device=self.policy.device, dtype=self.policy.dtype)
        return result

    def settling_action(self, raw):
        if self.shape_meta['action']['rep'] == 'delta':
            return np.array([0., 0., 0., 0., 0., 0., -1.])
        matrix = self.quaternion_matrix.forward(raw['robot0_eef_quat'][[3, 0, 1, 2]])
        angle = -np.pi / 2
        matrix = matrix @ np.array([[np.cos(angle), -np.sin(angle), 0],
                                   [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
        return np.concatenate((raw['robot0_eef_pos'], self.axis_matrix.inverse(matrix), [-1.]))

    @torch.no_grad()
    def run(self, trials, output_dir, *, generator=None):
        trials = tuple(trials)
        if (not trials or self.policy.training or any(not isinstance(trial, ControlTrial) for trial in trials)
                or len({trial.uid for trial in trials}) != len(trials) or len({trial.role for trial in trials}) != 1):
            raise ValueError('Require a nonempty unique explicit trial plan and eval policy')
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=False)
        plan = dict(control='bpp_history_matched', planned_trials=len(trials), clock_id=self.clock_id,
            control_hz=20, execution_horizon=self.exec_action_horizon, base_action_budget=self.max_steps,
            native_settling_budget=self.settling_steps, total_action_budget=self.total_budget,
            history_steps=self.history_steps, history_seconds=self.history_seconds,
            trials=[dict(uid=t.uid, task_name=t.task_name, role=t.role, init_state_index=t.init_state_index,
                init_state_sha256=hashlib.sha256(t.init_state.tobytes()).hexdigest(), prompt=t.prompt.receipt()) for t in trials])
        (output / 'plan.json').write_text(json.dumps(plan, indent=2, allow_nan=False) + '\n', encoding='ascii')
        results = [self._run_trial(trial, output, generator) for trial in trials]
        count = sum(row['native_success'] is True for row in results)
        report = dict(control='bpp_history_matched', planned_trials=len(trials), recorded_trials=len(results),
            native_successes=count, native_success_rate_all_planned=count / len(trials),
            process_success_verified=False, trials=results)
        (output / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='ascii')
        return report

    def _run_trial(self, trial, output, generator):
        trace, history = _Trace(output / trial.uid), _ObservedHistory(self)
        env, acknowledged, issued, settling_count, pending = None, 0, 0, 0, None
        maximum, success, status, reason = 0., False, 'error', 'initialization'
        phase = 'initialization'
        payload_sha = tensor_tree_sha256(trial.prompt.inputs)
        try:
            self.policy.reset(action_exec_horizon=self.exec_action_horizon)
            self.policy.prompt_canonical(trial.prompt.inputs, model_version=trial.prompt.model_version,
                normalizer_version=trial.prompt.normalizer_version, prompt_uid=trial.prompt.prompt_uid)
            env = self.env_factory(trial)
            if trial.role == 'test' and not isinstance(env, ControlEnvForRunner):
                raise ValueError('TEST dispatch requires the real native ControlEnvForRunner')
            env.register_init_state(None)
            env.seed(7)
            env.reset()
            env.register_init_state(trial.init_state)
            raw = env.reset()
            history.append_observation(raw, float(self.observation_clock(env)))
            trace.observation(history.observations[-1], history.times[-1], time.perf_counter())
            settle = self.settling_action(raw)
            done = False
            while acknowledged < self.total_budget and not done:
                phase = 'settling' if settling_count < self.settling_steps else 'policy'
                if phase == 'settling':
                    commands = np.repeat(settle[None], self.exec_action_horizon, 0)
                else:
                    if tensor_tree_sha256(trial.prompt.inputs) != payload_sha:
                        raise ValueError('Reviewed complete prompt changed during dispatch')
                    current, past, indices = history.tensors()
                    result = self.policy.predict_history_action(current, past,
                        prompt_version=trial.prompt.version, generator=generator)
                    commands = self.to_native_action(result['action'][0].cpu().numpy())[:self.exec_action_horizon]
                    trace.event(kind='decision', **indices, control='ordinary_history_prompt_lookup')
                raw_done = False
                for command in commands:
                    if acknowledged >= self.total_budget:
                        break
                    if command.shape != (7,) or not np.isfinite(command).all():
                        raise ValueError('Finite native 7D commands are required before issue')
                    trace.event(kind='control_issued', command_index=issued, phase=phase,
                        action7=command.tolist(), observation_index=len(history.times) - 1)
                    pending, issued = issued, issued + 1
                    raw, reward, raw_done, info = env.step(command.copy())
                    acknowledged += 1
                    settling_count += int(phase == 'settling')
                    pending = None
                    # A valid returned reward is evaluator evidence even if a
                    # subsequent sensor/clock/trace operation fails. It never
                    # enters actor conditioning or authorizes another command.
                    if not math.isfinite(float(reward)) or type(raw_done) not in (bool, np.bool_):
                        raise ValueError('Native reward/done is invalid')
                    maximum = max(maximum, float(reward))
                    success = maximum >= 1.
                    clock = float(self.observation_clock(env))
                    if not np.isclose(clock - history.times[-1], .05, rtol=0, atol=1e-6):
                        raise ValueError('Returned physical observation clock must advance at actual 20Hz')
                    history.append_observation(raw, clock)
                    history.append_action(command, clock)
                    trace.observation(history.observations[-1], clock, time.perf_counter())
                    trace.append('actions/native7', command)
                    trace.append('actions/policy10', history.actions[-1])
                    trace.append('actions/completion_control_time', np.float64(clock))
                    trace.append('actions/settling', np.bool_(phase == 'settling'))
                    trace.append('evaluator/reward', np.float64(reward))
                    trace.append('evaluator/raw_done', np.bool_(raw_done))
                    trace.event(kind='control_acknowledged', command_index=issued - 1,
                        observation_index=len(history.times) - 1, phase=phase, completion_control_time=clock)
                    if raw_done:
                        break
                success = maximum >= 1.
                if phase == 'policy' and success:
                    status, reason, done = 'native_success', 'native_reward_at_macro_boundary', True
                elif raw_done or acknowledged >= self.total_budget:
                    status = 'native_done' if raw_done else 'budget_exhausted'
                    reason, done = 'raw_environment_done' if raw_done else 'total_native_budget', True
        except Exception as error:
            status, reason = 'error', type(error).__name__ + ': ' + str(error)
            trace.event(kind='error', reason=reason, phase=phase, actions_acknowledged=acknowledged,
                        unacknowledged_command_index=pending)
        finally:
            self.policy.reset(action_exec_horizon=self.exec_action_horizon)
            if env is not None:
                try:
                    env.close()
                except Exception as error:
                    status, reason = 'error', 'environment_close: ' + type(error).__name__ + ': ' + str(error)
                    trace.event(kind='error', reason=reason, phase='environment_close',
                                actions_acknowledged=acknowledged, unacknowledged_command_index=pending)
            trace.close()
        result = dict(uid=trial.uid, task_name=trial.task_name, role=trial.role, status=status, reason=reason,
            native_success=success, native_max_reward=maximum, commands_issued=issued,
            actions_acknowledged=acknowledged, unacknowledged_command_index=pending,
            settling_actions=settling_count, policy_actions=acknowledged - settling_count,
            total_budget=self.total_budget, prompt_input_sha256=payload_sha, process_success_verified=False)
        (output / trial.uid / 'result.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='ascii')
        return result
