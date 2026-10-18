"""Minimal numpy / torch operation shim so that the v9 event / localisation math is written ONCE: unit-tested on CPU
with numpy (no torch needed) and used with torch tensors (autograd) on the server. Only the handful of ops the v9
math needs; every function dispatches on the type of its first array argument."""

from __future__ import annotations

import math

import numpy as np

try:  # torch is optional for the pure-logic tests
    import torch
except ImportError:  # pragma: no cover - CPU test container without torch
    torch = None


def is_torch(x) -> bool:
    return torch is not None and isinstance(x, torch.Tensor)


def asarray_like(values, like):
    """values (python / numpy) as an array of `like`'s backend, dtype and device."""
    if is_torch(like):
        return torch.as_tensor(np.asarray(values), dtype=like.dtype, device=like.device)
    return np.asarray(values, dtype=like.dtype if hasattr(like, 'dtype') else np.float64)


def arange_like(n, like):
    if is_torch(like):
        return torch.arange(n, device=like.device, dtype=like.dtype)
    return np.arange(n, dtype=np.float64)


def zeros_like_shape(shape, like):
    if is_torch(like):
        return torch.zeros(shape, dtype=like.dtype, device=like.device)
    return np.zeros(shape, dtype=np.float64)


def ones_like_shape(shape, like):
    if is_torch(like):
        return torch.ones(shape, dtype=like.dtype, device=like.device)
    return np.ones(shape, dtype=np.float64)


def concat(xs, axis=0):
    if is_torch(xs[0]):
        return torch.cat(list(xs), dim=axis)
    return np.concatenate(list(xs), axis=axis)


def stack(xs, axis=0):
    if is_torch(xs[0]):
        return torch.stack(list(xs), dim=axis)
    return np.stack(list(xs), axis=axis)


def cumsum(x, axis):
    return torch.cumsum(x, dim=axis) if is_torch(x) else np.cumsum(x, axis=axis)


def cumprod(x, axis):
    return torch.cumprod(x, dim=axis) if is_torch(x) else np.cumprod(x, axis=axis)


def xsum(x, axis=None, keepdims=False):
    if is_torch(x):
        return x.sum() if axis is None else x.sum(dim=axis, keepdim=keepdims)
    return np.sum(x, axis=axis, keepdims=keepdims)


def xmean(x, axis=None, keepdims=False):
    if is_torch(x):
        return x.mean() if axis is None else x.mean(dim=axis, keepdim=keepdims)
    return np.mean(x, axis=axis, keepdims=keepdims)


def xmax(x, axis, keepdims=False):
    if is_torch(x):
        return x.max(dim=axis, keepdim=keepdims).values
    return np.max(x, axis=axis, keepdims=keepdims)


def argmax(x, axis):
    return x.argmax(dim=axis) if is_torch(x) else np.argmax(x, axis=axis)


def logsumexp(x, axis, keepdims=False):
    if is_torch(x):
        return torch.logsumexp(x, dim=axis, keepdim=keepdims)
    m = np.max(x, axis=axis, keepdims=True)
    out = m + np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True))
    return out if keepdims else np.squeeze(out, axis=axis)


def log_softmax(x, axis):
    return x - logsumexp(x, axis, keepdims=True)


def logaddexp(a, b):
    return torch.logaddexp(a, b) if is_torch(a) else np.logaddexp(a, b)


def log_sigmoid(x):
    if is_torch(x):
        return torch.nn.functional.logsigmoid(x)
    return -np.logaddexp(0.0, -np.asarray(x, dtype=np.float64))


def softplus(x):
    if is_torch(x):
        return torch.nn.functional.softplus(x)
    return np.logaddexp(0.0, np.asarray(x, dtype=np.float64))


def tanh(x):
    return torch.tanh(x) if is_torch(x) else np.tanh(x)


def median(x):
    """Median of a 1-d array (torch: lower median, as torch.median)."""
    return x.median() if is_torch(x) else np.median(x)


def softmax(x, axis):
    if is_torch(x):
        return torch.softmax(x, dim=axis)
    return np.exp(log_softmax(x, axis))


def sigmoid(x):
    return torch.sigmoid(x) if is_torch(x) else 1.0 / (1.0 + np.exp(-x))


def clip(x, lo, hi):
    return x.clamp(lo, hi) if is_torch(x) else np.clip(x, lo, hi)


def sqrt(x):
    return torch.sqrt(x) if is_torch(x) else np.sqrt(x)


def exp(x):
    return torch.exp(x) if is_torch(x) else np.exp(x)


def log(x):
    return torch.log(x) if is_torch(x) else np.log(x)


def xabs(x):
    return x.abs() if is_torch(x) else np.abs(x)


def sin(x):
    return torch.sin(x) if is_torch(x) else np.sin(x)


def cos(x):
    return torch.cos(x) if is_torch(x) else np.cos(x)


def where(cond, a, b):
    return torch.where(cond, a, b) if is_torch(a) else np.where(cond, a, b)


def einsum(eq, *xs):
    return torch.einsum(eq, *xs) if is_torch(xs[0]) else np.einsum(eq, *xs)


def transpose(x):
    """2-d transpose."""
    return x.transpose(0, 1) if is_torch(x) else x.T


def to_numpy(x) -> np.ndarray:
    if is_torch(x):
        return x.detach().float().cpu().numpy()
    return np.asarray(x)


def detach(x):
    return x.detach() if is_torch(x) else x


def topk_values(x, k, axis=-1):
    """Largest k values along `axis` (descending); k is clipped to the axis length."""
    n = x.shape[axis]
    k = max(0, min(int(k), int(n)))
    if is_torch(x):
        return x.topk(k, dim=axis).values
    return -np.sort(-x, axis=axis).take(np.arange(k), axis=axis)


def norm(x, axis=-1, keepdims=False):
    return x.norm(dim=axis, keepdim=keepdims) if is_torch(x) else np.linalg.norm(x, axis=axis, keepdims=keepdims)


def pairwise_dist(a, b, eps=1e-12):
    """(K, d), (K', d) -> (K, K') Euclidean distances (sqrt(. + eps) keeps the gradient finite at 0)."""
    d2 = xsum((a[:, None, :] - b[None, :, :]) ** 2, axis=-1)
    return sqrt(d2 + eps)


def bce(p, y, eps=1e-6):
    """Elementwise binary cross-entropy of probabilities p against soft targets y."""
    p = clip(p, eps, 1.0 - eps)
    return -(y * log(p) + (1.0 - y) * log(1.0 - p))


LOG2 = math.log(2.0)
