"""Bootstrap confidence intervals, paired comparisons and rank correlation (pure numpy)."""

from __future__ import annotations

from typing import Dict, Hashable, List, Optional, Sequence, Tuple

import numpy as np


def _strata_index(strata: Optional[Sequence[Hashable]], n: int) -> List[np.ndarray]:
    if strata is None:
        return [np.arange(n)]
    s = np.asarray([str(x) for x in strata])
    return [np.flatnonzero(s == u) for u in np.unique(s)]


def bootstrap_mean_ci(x: Sequence[float], *, strata: Optional[Sequence[Hashable]] = None, n_boot: int = 10000,
                      seed: int = 0, alpha: float = 0.05) -> dict:
    """Mean with percentile bootstrap CI; resampling within strata (e.g. task) keeps stratum sizes fixed."""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n == 0:
        return dict(mean=float("nan"), lo=float("nan"), hi=float("nan"), n=0)
    groups = _strata_index(strata, n)
    rng = np.random.default_rng(seed)
    boots = np.zeros(n_boot)
    for g in groups:
        idx = rng.integers(0, len(g), size=(n_boot, len(g)))
        boots += x[g][idx].sum(axis=1)
    boots /= n
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return dict(mean=float(x.mean()), lo=float(lo), hi=float(hi), n=int(n), n_boot=int(n_boot),
                stratified=strata is not None)


def success_summary(successes: Sequence[bool], *, strata=None, n_boot: int = 10000, seed: int = 0) -> dict:
    s = np.asarray(successes, dtype=np.float64)
    out = bootstrap_mean_ci(s, strata=strata, n_boot=n_boot, seed=seed)
    out.update(successes=int(s.sum()), trials=int(len(s)))
    return out


def match_pairs(rows_a: Sequence[dict], rows_b: Sequence[dict], keys: Sequence[str]) -> List[Tuple[dict, dict]]:
    """Pair trial rows by identical key fields (e.g. task_uid, init_index, prompt_episode_uid)."""
    index: Dict[tuple, dict] = {}
    for r in rows_b:
        index[tuple(r.get(k) for k in keys)] = r
    return [(r, index[tuple(r.get(k) for k in keys)]) for r in rows_a if tuple(r.get(k) for k in keys) in index]


def paired_bootstrap_diff(a: Sequence[float], b: Sequence[float], *, strata=None, n_boot: int = 10000, seed: int = 0,
                          alpha: float = 0.05) -> dict:
    """mean(b - a) with a paired percentile bootstrap CI (pairs resampled within strata)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError("paired arrays must have equal shapes")
    d = b - a
    out = bootstrap_mean_ci(d, strata=strata, n_boot=n_boot, seed=seed, alpha=alpha)
    out.update(mean_a=float(a.mean()) if len(a) else float("nan"), mean_b=float(b.mean()) if len(b) else float("nan"),
               n_pairs=int(len(d)), discordant_a_only=int(((a > b)).sum()), discordant_b_only=int(((b > a)).sum()))
    return out


def unpaired_bootstrap_diff(x: Sequence[float], y: Sequence[float], *, n_boot: int = 10000, seed: int = 0,
                            alpha: float = 0.05) -> dict:
    """mean(y) - mean(x) with an independent-resampling bootstrap CI."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) == 0 or len(y) == 0:
        return dict(diff=float("nan"), lo=float("nan"), hi=float("nan"), n_x=int(len(x)), n_y=int(len(y)))
    rng = np.random.default_rng(seed)
    bx = x[rng.integers(0, len(x), size=(n_boot, len(x)))].mean(axis=1)
    by = y[rng.integers(0, len(y), size=(n_boot, len(y)))].mean(axis=1)
    lo, hi = np.quantile(by - bx, [alpha / 2, 1 - alpha / 2])
    return dict(diff=float(y.mean() - x.mean()), lo=float(lo), hi=float(hi), mean_x=float(x.mean()),
                mean_y=float(y.mean()), n_x=int(len(x)), n_y=int(len(y)))


def rankdata(x: Sequence[float]) -> np.ndarray:
    """Average ranks (1-based) with ties."""
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    sx = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sx[j + 1] == sx[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1
        i = j + 1
    return ranks


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 3 or len(x) != len(y):
        return float("nan")
    rx, ry = rankdata(x), rankdata(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def slope(x: Sequence[float], y: Sequence[float]) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 2 or np.ptp(x) == 0:
        return float("nan")
    return float(np.polyfit(x, y, 1)[0])
