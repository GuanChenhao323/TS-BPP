# Completed P checkpoint audit preparation and recurring access blocker

## Authoritative state observed in this continuation

The preceding continuation made progress by deriving module gradient coverage
from all 100 diagnostic loss records and checking all 32 local core TS sources
against the saved training report. It did not start full benchmark training.

One read-only SSH revalidation returned exit code 0. Subsequent live reads showed
all eight GPUs at 0 MiB and 0 percent utilization, no training process in the
guanchenhao process listing, and 180369462763 bytes under
/data/guanchenhao/ts_bpp. These observations describe that moment only.
The user's permission for background training on all idle GPUs remains valid;
the 200 GB project budget was not changed.

The original checkpoint audit tool upload succeeded. The remote directory
/data/guanchenhao/ts_bpp/audit/completed_P_checkpoint_load_20261002_v1 was created.
Before any audit or training process was launched, the first audit-report
upload failed with exit code 1 and Network error: Connection reset by peer.
Remote operations stopped immediately. No process handle exists for this audit,
so this is not a verified wait on a running job. No failed observation is treated
as evidence that an earlier training job failed; the previous P training had
already completed and retained its checkpoint.

## Concrete work completed locally

tools/audit_ts_pilot_checkpoint.py implements a bounded CPU load audit for the
existing, hash-pinned 100-update P diagnostic checkpoint. It reconstructs the
same parameter-bearing native TS model, registers the recorded TRAIN normalizer,
and loads model state strictly. It checks finite model tensors and verifies
optimizer topology, finite correctly shaped moments, nonnegative second moments
and finite integer Adam update counts. The pinned loss logs establish minimum
module-level optimizer state coverage. Actual imported top-level TS module paths
and hashes must match the training receipt.

The independent reviewer approved the revised audit after these import-identity
and optimizer checks were added. The local source SHA256 is
13ad47994d8c8f4d759d8f402db4aa91178918685e0d869287ca20ee289d5aa9.
Local syntax, --help, ASCII, LF and no-BOM checks passed. Native model imports,
checkpoint loading and optimizer validation have NOT executed. The server still
has the initially uploaded version; the corrected local tool is not synchronized.

The audit explicitly does not claim fixed-input output equivalence, CUDA RNG
replay, vendor-source attestation, EMA validation, a resumed training run or a
robot rollout. These remain required acceptance evidence where applicable.

## Remaining blockers and unchanged scientific scope

SSH closure/reset has recurred across multiple goal turns. The latest brief
recovery did not permit stable transfer and job launch. Current GPU/process
state after the reset is unverified. Local Torch/native dependencies are absent,
so the remaining actual model checks and full training cannot run locally.

The serious effect-label correspondence choice was presented to the user and
remains unanswered. Existing P authorization is retained. No effect criterion,
online quality threshold, inference input, ground-truth stage assignment or
training supervision scope was changed. Full LIBERO Chain/Combination joint
training, active prompt-to-actor learning, held-out failure re-identification,
requirement/path controls and successful recovery remain the intended goal.

The prepared audit has reached the limit of what can be verified locally.
Continuation requires stable server access for imports, actual checkpoint checks
and full training; the semantic effect-supervision direction needs user alignment
before changing that criterion. No benchmark or success-rate claim follows from
this preparation.

This log and corrected audit are local only. No new checkpoint was created or
downloaded. Previously blocked bytecode cleanup remains unperformed.

## User-requested access revalidation

After the user reported that SSH was accessible, a fresh GPU query authenticated
successfully and again showed all eight GPUs idle. The subsequent corrected-tool
upload failed with Connection reset by peer before the background audit launch
was reached. This demonstrates intermittent access, not permanent inability to
authenticate. The corrected tool remains local and the audit remains unlaunched.
The user requested an explanation of effect-label correspondence; no acceptance
of a changed mapping criterion is inferred from that question.
