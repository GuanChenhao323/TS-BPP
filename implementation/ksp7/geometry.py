"""Torch geometry helpers for KSP v7.2: rot6d (pytorch3d row convention, as BPP's RotationTransformer), relative
proprioception, grid coordinates, and the weighted similarity fit with unrolled IRLS (spec §3.4)."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn.functional as F


def rot6d_to_matrix(d6: torch.Tensor) -> torch.Tensor:
    a1, a2 = d6[..., :3], d6[..., 3:6]
    b1 = F.normalize(a1, dim=-1)
    b2 = F.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-2)


def matrix_to_rot6d(m: torch.Tensor) -> torch.Tensor:
    return m[..., :2, :].reshape(*m.shape[:-2], 6)


def relative_pose(pos0: torch.Tensor, ori0: torch.Tensor, pos1: torch.Tensor, ori1: torch.Tensor) -> torch.Tensor:
    """[pos1 - pos0 (3), rot6d(R0^T R1) (6)] from absolute positions and rot6d orientations (no absolute pose kept)."""
    r0, r1 = rot6d_to_matrix(ori0.float()), rot6d_to_matrix(ori1.float())
    rel = matrix_to_rot6d(r0.transpose(-1, -2) @ r1)
    return torch.cat([(pos1 - pos0).float(), rel], dim=-1)


def gripper_width(g: torch.Tensor) -> torch.Tensor:
    """LIBERO gripper_states = [x, -y] finger positions -> opening width (...,)."""
    return (g[..., 0] - g[..., 1]).float()


def grid_coords(g: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """(g*g, 2) cell centres in [-1, 1]^2, row-major (y then x); returned as (x, y)."""
    c = (torch.arange(g, device=device, dtype=dtype) + 0.5) / g * 2 - 1
    yy, xx = torch.meshgrid(c, c, indexing='ij')
    return torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)


def similarity_apply(theta: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """theta (..., 4) = (a, e, tx, ty); x (N, 2) or (..., N, 2) -> (..., N, 2)."""
    a, e, tx, ty = (theta[..., k].unsqueeze(-1) for k in range(4))
    xs, ys = x[..., 0], x[..., 1]
    return torch.stack([a * xs - e * ys + tx, e * xs + a * ys + ty], dim=-1)


def _design(coords: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x, y = coords[:, 0], coords[:, 1]
    one, zero = torch.ones_like(x), torch.zeros_like(x)
    r1 = torch.stack([x, -y, one, zero], dim=-1)          # (N, 4) row producing the x output
    r2 = torch.stack([y, x, zero, one], dim=-1)           # (N, 4) row producing the y output
    xtx = r1.unsqueeze(-1) * r1.unsqueeze(-2) + r2.unsqueeze(-1) * r2.unsqueeze(-2)   # (N, 4, 4)
    return r1, r2, xtx


def fit_similarity_irls(mu: torch.Tensor, w0: torch.Tensor, coords: torch.Tensor, lam: float, sigma: torch.Tensor,
                        steps: int = 3) -> Tuple[torch.Tensor, torch.Tensor]:
    """Weighted least squares with Tikhonov-to-identity + `steps` unrolled Cauchy-IRLS re-weightings.

    mu (..., N, 2) target positions of the cells; w0 (..., N) initial weights >= 0; coords (N, 2); sigma scalar tensor.
    Returns theta (..., 4) and the final weights (..., N). Computed in float32 (closed form 4x4 solves).
    """
    with torch.autocast(device_type=mu.device.type, enabled=False):
        return _fit(mu.float(), w0.float(), coords.float(), lam, sigma.float(), steps)


def _fit(mu, w0, coords, lam, sigma, steps):
    coords = coords.to(mu)
    r1, r2, xtx = _design(coords)
    eye = torch.eye(4, device=mu.device, dtype=mu.dtype)
    theta_i = eye[0]                     # (1, 0, 0, 0) built on the device: torch.tensor(list) is a blocking H2D copy
    xtm = r1 * mu[..., 0:1] + r2 * mu[..., 1:2]                       # (..., N, 4)
    w = w0
    theta = None
    for _ in range(steps + 1):
        A = torch.einsum('...n,nij->...ij', w, xtx) + lam * eye
        rhs = (w.unsqueeze(-1) * xtm).sum(-2) + lam * theta_i
        # solve_ex = the same LU solve without the info check that blocks the host on every call. A = sum_n w_n X_n^T X_n
        # + lam I with w >= 0 and lam > 0 is symmetric positive definite, so it is never singular; a non-finite input
        # still reaches the loss and the launcher's non-finite-loss guard.
        theta = torch.linalg.solve_ex(A, rhs.unsqueeze(-1))[0].squeeze(-1)
        res = (similarity_apply(theta, coords) - mu).norm(dim=-1)
        w = w0 / (1.0 + (res / sigma.float().clamp_min(1e-4)) ** 2)
    return theta, w


def pose_gap(R_now: torch.Tensor, t_now: torch.Tensor, R_key: torch.Tensor, t_key: torch.Tensor,
             frame: str = 'base') -> Tuple[torch.Tensor, torch.Tensor]:
    """v7.4 proprioceptive gap of key configurations relative to the CURRENT end-effector pose, in the action frame.

    R_now (B, 3, 3), t_now (B, 3); R_key (n, 3, 3), t_key (n, 3) (rot6d_to_matrix = pytorch3d convention, column
    vectors: v_world = R v_local). Returns (dt (B, n, 3), dR (B, n, 3, 3)).
      frame 'base' (LIBERO OSC deltas in the base frame): dt = t_key - t_now, dR = R_key R_now^T
      frame 'ee'   (UMI, actions relative to the current EE): dt = (t_key - t_now) expressed in the EE frame,
                   dR = R_now^T R_key
    Zero translation and identity rotation when the current pose equals the key pose, in both frames."""
    dt = t_key.unsqueeze(0) - t_now.unsqueeze(1)                                   # (B, n, 3)
    Rn = R_now.unsqueeze(1)                                                         # (B, 1, 3, 3)
    Rk = R_key.unsqueeze(0)                                                         # (1, n, 3, 3)
    if frame == 'base':
        dR = Rk @ Rn.transpose(-1, -2)
    elif frame == 'ee':
        dt = torch.einsum('bnj,bnjk->bnk', dt, Rn.expand(-1, dt.shape[1], -1, -1))  # v_local = R_now^T v_world
        dR = Rn.transpose(-1, -2) @ Rk
    else:
        raise ValueError("gap frame must be 'base' or 'ee'")
    return dt, dR
