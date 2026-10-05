# Private GitHub publication

Date: 2026-10-05 Asia/Shanghai.

The user authorized publication as `chengu-123/TS-BPP`, with private visibility.
The repository contains the existing implementation, tests, tools, method and
execution documents, research decisions, experiment metadata, logs and visuals.
The native BPP dependency remains external; its reference checkout is recorded
in `references/bpp_upstream.json`. Third-party licenses are preserved.

The six-GPU Chain v11 run configuration and existing epoch calibration/metric
JSON files are copied into `audit/github_chain_v11_snapshot_20261005`.
Its manifest records original server paths, capture time, sizes and SHA256 values.
These are existing run artifacts, not a new calibration experiment.
Raw calibration logits and per-sample labels were not persisted by that run and
are not included. Aggregate JSON files cannot reconstruct them.

Passwords, credentials, environment files, model/optimizer states, training
datasets and caches are excluded. No training implementation or running frozen
source is changed for publication. The README identifies the current native
evaluation failure and distinguishes diagnostic supervision from the intended
final research claims.

Verification covers credential exclusion, artifact hashes, preservation of the
critical source files, GitHub private visibility, the pushed commit and connector
read access. Publication itself is not validation of task success.

Repository: https://github.com/chengu-123/TS-BPP
