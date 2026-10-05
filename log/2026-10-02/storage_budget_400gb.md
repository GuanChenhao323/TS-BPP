# Authorized project storage budget: 400 GB

The user explicitly raised the TS-BPP project peak storage limit from 200 GB to
400 GB on 2026-10-02. GB is decimal: 400,000,000,000 bytes. This change applies
to future mutable preparation and storage validation. It does not enlarge a
filesystem, delete data, or alter existing published training/data identities.

## Changed behavior

- `implementation/tsbpp/epoch_resume.py::check_state_storage_budget` accepts an
  explicit total up to 400,000,000,000 bytes. The existing complete-new-state
  reserve, aggregate project usage check, and actual filesystem-free check
  remain enforced before state publication.
- `tools/train_bpp_formal.py::prepare` records the 400 GB total in newly prepared
  training configurations. Its 16 GB complete-state reserve remains unchanged.
- `tools/acquire_libero.py::storage_limits` permits an explicitly supplied
  allocation up to 400 GB, bound to the unchanged acquisition plan SHA-256.
  Without an explicit allocation, the recorded plan categories and total remain
  unchanged. Staging capacity still cannot exceed the recorded plan staging
  allocation, and all category totals must sum to the explicit total.
- `tools/watch_libero_acquisition.py::continuation` now cites the authorized
  400 GB project cap in its future follow-up text. No active automation or
  historical run is updated by this source edit.

## Regression coverage

`implementation/tests/test_epoch_resume.py` covers an exact 400 GB
used-plus-reserved boundary, a one-byte aggregate excess, an explicit cap of
400 GB plus one byte, insufficient actual filesystem space, and unchanged
write-free preflight behavior. Large files are not allocated by these tests.

`tools/test_acquire_libero.py` covers an explicit 400 GB expansion while keeping
the original plan unchanged, one-byte excess rejection for both allocation and
recorded-plan input, original default preservation, plan hash binding, category
sum/type validation, and staging/category ceilings.

Remote CPU-only execution completed successfully: `python -B -m unittest -v`
`test_epoch_resume test_acquire_libero` ran 33 tests in 12.482 seconds, all
passing (exit 0). The six synchronized source hashes matched their receipts.
Remote evidence directory: `/data/guanchenhao/ts_bpp/audit/storage_budget_400gb_20261002_v1`.
Files: `tests.log` and `source_receipt.json`.
Independent mandatory code review approved the 400 GB update with no blocking
issue. Plan hash binding, default plan preservation, staging/category sums,
complete-state reserve, and actual filesystem-free checks remain intact.
Exact transfer script and expected source hashes are in
`audit/storage_budget_400gb_20261002_v1/sync_and_test.sh` and
`audit/storage_budget_400gb_20261002_v1/source_receipt_expected.json`.

## Preserved evidence

Existing published allocations, acquisition plans, run configurations, frozen
run-source snapshots, checkpoints, and historical logs were not edited. Dated
one-off tools `launch_r1_training_smoke_20261001.py` and
`prepare_chain311_time_contract.py` retain their historical 200 GB assumptions;
they must not be interpreted as new 400 GB launchers. The original BPP repository
was not changed. This budget work does not start or restart any experiment.
