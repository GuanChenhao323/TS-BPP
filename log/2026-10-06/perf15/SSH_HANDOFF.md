# PERF15: retained visual activations and reduced dispatch

## Scope and status

Base review commit: `9676e942e42aa433f4b24999a981bfe7f3b95e18`.
The user now explicitly requires visual recomputation OFF, including the current
training after a safe full-state transition, not only for future launches.
The former 15% adoption criterion does not override that decision.

Code changes are execution-only: retained visual path guard; batched visual
feature routing; bounded long/bool CRPA topology cache. Source identity checks,
augmentation draws/order, masks, exact posterior, losses, target-side detach,
query/prompt counts, batch, optimizer, EMA and epoch policy are not changed.
No GPU, SSH or NCCL execution was performed by the author of this patch.

## 1. Checkout and root documentation

Fetch the review branch into a clean worktree. Do not hot-edit a running frozen
source directory. Verify parent `9676e942` and record the new commit.
The two root specifications are updated, without rewriting their existing
content, by the exact-blob-checked companion command:

```bash
python tools/apply_perf15_root_docs.py
python tools/apply_perf15_root_docs.py --apply
```

This script defaults to check-only, backs up both original root documents and
refuses concurrent/unreviewed document revisions. Commit/sync the resulting root
MD changes; do not substitute this handoff for the main method/playbook.

## 2. No recomputation acceptance

The new visual report must contain:

```text
visual_activation_storage = retained
visual_activation_checkpointing = false
feature_routing = batched-index-v1
```

`checkpoint_frames=128` remains a historical name for execution chunk size only.
No checkpoint wrapper is called. Enabled inner backbone checkpoint flags fail
loudly. Do not enable checkpointing on OOM without discussion; report actual
source rows, shape, peak allocated/reserved and the failing operator instead.
Do not use a smaller scientific batch or delete the third prompt.

## 3. Execute existing and new tests

```bash
PYTHONPATH=implementation python -m unittest discover \
  -s implementation/tests -p 'test_perf15_execution.py' -v
```

Tests read exact old source Git blobs. If a shallow checkout lacks them, fetch
the known parent; do not replace the independent reference with current code.
The local result was 18 tests: 17 passed, 1 CUDA test skipped (CPU-only host).
These use real modified source modules with explicit toy vision fixtures, not
native BPP/LIBERO. CUDA must actually run on the server; do not count a skip as
acceptance. Also run the existing temporal-visual, CRPA, logical-gradient and
source-contract suites in the installed BPP environment. Preserve and separately
report any already-known failing fixtures.

## 4. Real native comparison and performance

On spare resources, compare the new version to the validated retained128 PERF13
source, not to an approximate replacement. Use the same real source batch100,
A/B/C, query rows, augmentation parameters, noise and RNG states. Check every
loss, effective denominator, raw/clipped gradient, parameter/AdamW/production
EMA update and RNG continuation against the project's existing tolerances.
Verify all valid branch features and absent-reference masks. Hook visual forward
calls across forward+backward: there must be no backward replay. Test the longest
prompts and largest unique-frame counts as well as the typical batch.

Measure the same configured world size and global batch. Keep profiler runs
separate from normal wall time; preserve all warmup/timing rows. Log aligned
rank intervals, median/mean/P90, max allocated/reserved, cache hit/miss/bytes,
index/select kernel counts and GPU idle gaps. Do not promise 2 seconds or 90%
GPU utilization from CPU tests. Dataset workers2/prefetch are already adopted;
do not explain this version using the old workers0 bottleneck.

## 5. Switch the current run, without faking a resume

The author's tools cannot control the SSH server. The SSH agent must apply the
user's OFF decision to the actual run, not merely print that GitHub is updated.

First inspect the live progress and complete published raw training states.
`epoch_resume.py` currently supports epoch or evaluation-pending boundaries and
binds config/source/run identity; it does NOT support arbitrary mid-epoch resume
or a changed-source resume automatically. Preserve all old states/config/logs.
Never edit old complete.json, weaken identity checks, initialize from EMA alone,
reset the optimizer/schedule, or count fresh training as continuation.

Use a validated explicit execution-only migration if the repository has one.
Otherwise implement and test that migration before switching: allow only the
reviewed execution-package changes; preserve raw model, optimizer, scheduler,
full EMA, all-rank RNG, native counters/phase, sampler boundary and world size;
produce separate old/new identity receipts; demonstrate a matched next update.
If no mid-epoch state can be captured correctly, switch at the next supported
published boundary rather than discarding progress. No new scientific approval
is needed for this already-authorized OFF change, but a state-integrity failure
must stop migration and be reported. The existing resumed epoch count remains
seven total, not seven additional epochs.

Do not keep recomputation merely because its speedup misses the obsolete 15%
criterion. Equally, do not claim live switching has happened without new PID,
source hash, restored counters and actual retained-path step receipts.

## 6. Remaining work, not claimed completed

Per-episode image augmentation fusion, multi-tensor gradient reductions and DDP
communication overlap are unchanged. The cached CRPA still iterates over
anti-diagonals and retains exact cubic endpoint outputs. Decide further fusion
from a NEW trace, not the old PERF10 kernel totals. None of these execution
results proves effect grounding, necessary/residual separation or recovery.
