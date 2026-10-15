"""Synthetic world-vector demonstrations for the v9 pure tests (numpy only)."""

import numpy as np

D = 6


def basis(i, d=D):
    v = np.zeros(d)
    v[i] = 1.0
    return v


def path(points, steps):
    """Piecewise-linear trajectory through `points` with steps[j] chunks on segment j (end point excluded),
    plus the final point. -> (N, d)."""
    out = []
    for (a, b), n in zip(zip(points[:-1], points[1:]), steps):
        for t in range(n):
            out.append(a + (b - a) * t / n)
    out.append(points[-1])
    return np.asarray(out, dtype=np.float64)


def two_event_demo(n1=5, n2=5, pause=0):
    """origin -> e0 (event A) -> e0 + e1 (event B); optional pause chunks repeated at the start of event B."""
    p0, p1, p2 = np.zeros(D), basis(0), basis(0) + basis(1)
    W = path([p0, p1, p2], [n1, n2])
    if pause:
        W = np.concatenate([W[:n1 + 1], np.repeat(W[n1:n1 + 1], pause, 0), W[n1 + 1:]], 0)
    return W


def gate_logits_for(boundaries, N, on=8.0, off=-8.0):
    """Logits (N-1,) with gate j open iff j + 1 in boundaries (event starts at chunk j + 1)."""
    la = np.full(N - 1, off)
    for b in boundaries:
        la[b - 1] = on
    return la


CFG = dict(gate_beta=2.0 / 3.0, gate_gamma=-0.1, gate_zeta=1.1, force_last_gate=True, sigma_m=0.5, tau_s=2.0,
           lambda_g=0.01)
