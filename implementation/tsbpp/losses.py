"""Masked objectives; labels are separate from inference inputs."""
import torch
from torch import Tensor
import torch.nn.functional as F


def weighted_bce(logits: Tensor, targets: Tensor, weights: Tensor) -> Tensor:
    if logits.shape != targets.shape or logits.shape != weights.shape:
        raise ValueError("BCE logits, targets and weights must have identical shapes")
    if (weights < 0).any() or not torch.isfinite(weights).all():
        raise ValueError("Supervision weights must be finite and nonnegative")
    targets, weights = targets.detach(), weights.detach()
    active = weights > 0
    if not active.any():
        # An empty reduction keeps a zero gradient without touching masked NaNs
        # or overflowing a sum of dtype-max replacements for +/-inf.
        return logits.reshape(-1)[:0].sum()
    return (F.binary_cross_entropy_with_logits(logits[active], targets[active], reduction="none")
            * weights[active]).sum() / weights[active].sum()


def masked_diffusion_mse(prediction: Tensor, noise_target: Tensor, action_valid: Tensor) -> Tensor:
    """Retain native epsilon target; exclude only explicitly invalid action steps."""
    if prediction.shape != noise_target.shape or action_valid.shape != prediction.shape[:2]:
        raise ValueError("Expected prediction/target [B,H,Da], validity [B,H]")
    if action_valid.dtype != torch.bool:
        raise TypeError("Action validity must be bool")
    if not action_valid.any():
        return prediction.reshape(-1)[:0].sum()
    return F.mse_loss(prediction[action_valid], noise_target.detach()[action_valid])


def soft_locator_loss(logits: Tensor, targets: Tensor, weights: Tensor, valid: Tensor) -> Tensor:
    if logits.shape != targets.shape or valid.shape != logits.shape or weights.shape != logits.shape[:1]:
        raise ValueError("Locator supervision has incompatible dimensions")
    if valid.dtype != torch.bool:
        raise TypeError("Locator validity must be bool")
    if (weights < 0).any() or not torch.isfinite(weights).all():
        raise ValueError("Supervision weights must be finite and nonnegative")
    targets, weights = targets.detach(), weights.detach()
    active = (weights > 0) & valid.any(-1)
    if not active.any():
        return logits.reshape(-1)[:0].sum()
    labels = targets[active]
    mask = valid[active]
    if (labels[~mask] != 0).any() or (labels < 0).any():
        raise ValueError("Locator target places mass on an invalid state")
    if not torch.allclose(labels.sum(-1), torch.ones_like(labels.sum(-1)), atol=1e-5):
        raise ValueError("Locator target distributions must sum to one")
    log_probs = logits[active].masked_fill(~mask, -torch.inf).log_softmax(-1).masked_fill(~mask, 0)
    values = -(labels * log_probs).sum(-1)
    return (values * weights[active]).sum() / weights[active].sum()
