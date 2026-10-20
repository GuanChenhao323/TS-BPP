"""Relocation-augmented episodes (K11 Phase 1i, MimicGen-style; tools/ksp11/gen_aug_demos.py) as a second sampling pool.

EXEC-FIX aug plumbing (Fable 2026-10-20 b). Pure numpy (no torch / behavior_prompting): the shared-prompt batching
(tsbpp.cross_episode_batching) draws its random numbers with the torch RNG and passes them in as callables, the CPU
tests pass numpy ones.

Per task with both pools present (originals = natural train episodes, augmented = the generated episodes of the
relocation-aug manifests):
  * QUERY rows: every row of the batch is drawn from the augmented pool with probability aug_query_frac, else from the
    originals (independent per row); within a pool the rows are uniform over its eligible query frames without
    replacement (the native rule: the inner DataLoader shuffles the eligible frames and takes the first batch).
  * PROMPT: the augmented pool with probability aug_prompt_frac, else the originals; uniform over the episodes of the
    chosen pool (prompt_choice_weights formula).
A task with only one pool samples exactly as before (natural-only tasks: no extra random draw).
"""

from __future__ import annotations

import math
from numbers import Real

import numpy as np

AUG_EPOCH_ROWS = ("natural", "all")


def validate_aug_frac(value, name):
    if value is not None and (isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value <= 1):
        raise ValueError(f"{name} must be None or a probability in [0, 1]")
    return None if value is None else float(value)


def aug_choice_weights(candidate_is_aug, aug_frac):
    """Prompt-choice probabilities over eligible candidates, or None for uniform (no fraction, or one pool empty):
    augmented candidates share aug_frac, originals 1 - aug_frac, uniform within each pool."""
    if aug_frac is None:
        return None
    flags = np.asarray(candidate_is_aug, dtype=np.bool_)
    n_aug = int(flags.sum())
    n_orig = len(flags) - n_aug
    if n_aug == 0 or n_orig == 0:
        return None
    weights = np.where(flags, aug_frac / n_aug, (1.0 - aug_frac) / n_orig)
    return weights / weights.sum()


def choose_query_rows(eligible, is_aug, aug_frac, batch_size, *, rand, randperm):
    """The query rows of one batch, or None when the eligible rows hold only one pool (caller: native draw).

    eligible: (N,) dataset indices of the eligible query rows (the prompt's episode already excluded); is_aug: (N,) bool.
    rand(n) -> n uniforms in [0, 1); randperm(n) -> a permutation of range(n). Returns min(batch_size, N) distinct
    indices in random order: k ~ Binomial(n, aug_frac) of them from the augmented rows (clipped to the pool sizes),
    the rest from the originals, each pool uniform without replacement."""
    eligible = np.asarray(eligible, dtype=np.int64)
    flags = np.asarray(is_aug, dtype=np.bool_)
    if flags.shape != eligible.shape:
        raise ValueError("eligible rows and aug flags differ in shape")
    aug, orig = eligible[flags], eligible[~flags]
    if not len(aug) or not len(orig):
        return None
    n = min(int(batch_size), len(eligible))
    k = int((np.asarray(rand(n), dtype=np.float64) < float(aug_frac)).sum())
    k = min(max(k, n - len(orig)), len(aug))
    rows = np.concatenate([aug[np.asarray(randperm(len(aug)), dtype=np.int64)[:k]],
                           orig[np.asarray(randperm(len(orig)), dtype=np.int64)[:n - k]]])
    return rows[np.asarray(randperm(n), dtype=np.int64)]


def epoch_task_order(row_counts, batch_size, balanced):
    """{batch index: task name}: the native BatchedByTaskDataset epoch plan (behavior_prompting batched_dataset.py)
    computed from `row_counts` {task name: rows} - with aug_epoch_rows 'natural' the NATURAL query rows per task, so an
    augmented run takes the same number of optimizer steps per epoch as the run without augmentation."""
    cap = max(row_counts.values()) if balanced else None
    out, index = {}, 0
    for task in sorted(row_counts):
        for _ in range(math.ceil((cap if balanced else row_counts[task]) / int(batch_size))):
            out[index] = task
            index += 1
    return out


def validate_aug_task_weight(value):
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Real) or not value >= 1:
        raise ValueError("aug_task_weight must be None or a number >= 1")
    return float(value)


def weighted_task_order(base_order, aug_tasks, weight):
    """Fable 2026-10-20 08:01 (Screen D amendment): the tasks with an aug pool are drawn `weight` times as often, at an
    UNCHANGED epoch length. base_order {batch index: task} (epoch_task_order); each task's batch count n_t becomes
    round(L * w_t n_t / sum_u w_u n_u) by largest remainder (sum = L exactly), w = weight for aug tasks, 1 otherwise.
    Returns a new {batch index: task} in the same sorted-task layout (the outer DataLoader shuffles the indices)."""
    if weight is None or float(weight) == 1.0:
        return dict(base_order)
    counts = {}
    for task in base_order.values():
        counts[task] = counts.get(task, 0) + 1
    total = len(base_order)
    raw = {t: c * (float(weight) if t in aug_tasks else 1.0) for t, c in counts.items()}
    norm = sum(raw.values())
    exact = {t: total * v / norm for t, v in raw.items()}
    alloc = {t: int(math.floor(x)) for t, x in exact.items()}
    rest = total - sum(alloc.values())
    for t in sorted(exact, key=lambda u: (-(exact[u] - alloc[u]), u))[:rest]:
        alloc[t] += 1
    out, index = {}, 0
    for task in sorted(alloc):
        for _ in range(alloc[task]):
            out[index] = task
            index += 1
    return out


__all__ = ["AUG_EPOCH_ROWS", "validate_aug_frac", "validate_aug_task_weight", "aug_choice_weights", "choose_query_rows",
           "epoch_task_order", "weighted_task_order"]
