"""Measured sensor integrity for normal-data privileged diagnostic rollouts.

These checks do not certify semantic visibility, grasp, or physical recovery.
Learned locator/verifier confidence remains responsible for semantic admission.
No native predicate, reward, task identifier, or simulator state is read.
"""
import torch

from .libero_joint_runner import ObservationChecks, POLICY_KEYS


class NativeObservationIntegrityChecks:
    def __call__(self, current, history):
        if set(current) != set(POLICY_KEYS):
            raise ValueError('Require exactly the native RGB and proprio observations')
        valid = True
        for key, value in current.items():
            if not torch.is_tensor(value) or value.shape[:2] != (1, 2):
                raise ValueError('Require the actual native two-frame current observation')
            valid &= bool(torch.isfinite(value).all())
            if key.endswith('rgb'):
                valid &= bool(((value >= 0) & (value <= 1)).all())
                # A completely constant camera contains no visual information.
                valid &= bool((value.flatten(2).amax(-1) > value.flatten(2).amin(-1)).all())
        pairs = history['history_pair_valid']
        offsets = history['history_offsets']
        if pairs.dtype != torch.bool or pairs.ndim != 3 or pairs.shape[0] != 1 or pairs.shape[-1] != 2:
            raise ValueError('Require actual causal two-frame history validity')
        present = pairs.any(-1)
        if offsets.shape != present.shape:
            raise ValueError('History clocks and observations disagree')
        causal = bool(torch.isfinite(offsets[present]).all() and (offsets[present] <= 0).all())
        causal &= bool(((offsets == 0) & present).any())
        for value in history['history_obs'].values():
            if value.shape[:3] != pairs.shape:
                raise ValueError('History observation and validity dimensions disagree')
            causal &= bool(torch.isfinite(value[pairs]).all())
        actions = history['history_action_exec']
        action_valid = history['history_action_valid']
        causal &= bool(torch.isfinite(actions[action_valid]).all())
        action_offsets = history['history_action_offsets'][action_valid]
        causal &= bool(torch.isfinite(action_offsets).all() and (action_offsets <= 0).all())
        healthy = valid and causal
        return ObservationChecks(float(healthy), healthy and bool(pairs.all(-1).any()),
            False, healthy)

