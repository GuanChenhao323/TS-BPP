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


__all__ = ["AUG_EPOCH_ROWS", "validate_aug_frac", "aug_choice_weights", "choose_query_rows", "epoch_task_order"]
