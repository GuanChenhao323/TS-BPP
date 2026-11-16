# Tools

Tools are grouped by responsibility. Run commands from the repository root, or
use an absolute script path from another working directory. The former flat
`tools/<name>.py` entry points were removed on 2026-11-16; use the paths below.
Python imports use `tools.<category>.<module>`.

| Directory | Contents and common entry points |
| --- | --- |
| `data/` | Acquisition, HDF5 conversion, labels and temporal contracts: `acquire_libero.py`, `compact_libero_hdf5.py`, `prepare_*.py`, `causal_time_sidecar.py`. |
| `audits/` | Dataset, timing, supervision and replay audits: `audit_*.py`, `dataset_audit.py`, `libero_alignment_probe.py`, `run_libero_alignment_suite.py`. |
| `checks/` | Engineering checks and performance profiling: `check_*.py`, `profile_*.py`, `verify_training_reference.py`. |
| `evaluation/` | Evaluation, checkpoint compaction, summaries and figures: `evaluate_*.py`, `compact_bpp_inference_checkpoint.py`, `launch_author_reference.py`. |
| `trainers/` | BPP and TS training entry points: `train_bpp_formal.py`, `train_bpp_shared.py`, `train_ts_joint_fullscale.py`. |
| `ops/` | Remote execution, acquisition monitoring and run inspection: `remote_exec.py`, `watch_libero_acquisition.py`, `inspect_formal_training.py`. |
| `training/` | Unified launcher implementation used by the repository's `train.sh`. This directory contains orchestration code; trainable source remains under `trainers/`, model packages and the versioned tool families. |
| `experiments/` | Experiment locks, preflight checks, screening and evaluation orchestration. |
| `ksp/`, `ksp7/`, `ksp9/`, `ksp10/`, `ksp11/` | Existing version-specific training, evaluation and generation tools; their entry paths are retained. |
| `data256/`, `liberogen/`, `migrate/` | Rendering, LIBERO generation and transfer utilities; their entry paths are retained. |

Tests live in each category's `tests/` directory. `_snapshot.py` defines the
shared package files copied into newly prepared training snapshots.

## Commands

```bash
python tools/data/compact_libero_hdf5.py --help
python tools/audits/dataset_audit.py --help
python tools/checks/check_native_policy.py --help
python tools/evaluation/evaluate_formal_bpp.py --help
python tools/trainers/train_bpp_formal.py --help
python tools/ops/remote_exec.py --help
python tools/experiments/check_experiment_lock.py --help
TSBPP_PYTHON=python bash train.sh --help
```

These examples display command help only. Actual training and evaluation still
require the registered environment, input assets and checks in [AGENTS.md](../AGENTS.md).
The category change does not alter epochs, batch size, learning rate, sampling,
screening criteria or formal-training authorization.

For Python modules or test suites, include the repository and implementation
roots on the import path. Set `BPP_ROOT` to the external native BPP checkout when
running tests that require it:

```bash
PYTHONPATH="$PWD:$PWD/implementation:$PWD/implementation/tests:$BPP_ROOT:$BPP_ROOT/deps/LIBERO" \
  python -m pytest tools -q -p no:cacheprovider
```

Native vision and dataset tests need the upstream BPP dependencies, including
Open3D; Linux process-identity tests require `/proc`. Use the project's Zarr v2
environment for the storage tests.

## Frozen runs and source registration

Historical logs, audit artifacts, experiment registrations and existing frozen
source directories retain their original paths and bytes. Run an old job from
its recorded frozen source and original launcher; the new layout applies to this
checkout and newly created snapshots. The run inspector resolves the formal
training entry from the run's recorded source manifest, supporting both layouts.

New action-cross snapshots use
[`action_cross_registration_20261116_tools.json`](../docs/design/action_cross_registration_20261116_tools.json)
and the unified launcher uses
[`unified_launcher_registration_20261116_tools.json`](../docs/design/unified_launcher_registration_20261116_tools.json).
Both record their immutable parent registration and its hash. The experiment
checker accepts only explicitly registered source relocations with destination
hashes; missing, colliding and unregistered paths still fail. Old registrations
remain valid for their original snapshots.

Moving a trainer into `training/` would change the launcher's source-comparison
scope. Keep training entry points in `trainers/` so their contents remain part of
the training identity and input-equivalence cache key.
