"""Source-file identity checks that survive filesystems with coarse timestamps.

The R1 time protocol pins every canonical source by (size, st_mtime_ns). Some network filesystems (e.g. the Volcano NAS,
NFS v4.1) keep only microseconds, so a faithful copy whose mtime was restored with os.utime(ns=...) reads back with the
last three digits zeroed and can never match exactly. With TSBPP_MTIME_TOLERANCE_NS set (e.g. 1000) an mtime that is
itself truncated (a multiple of 1000 ns) may differ from the recorded value by less than the tolerance. Default
(unset / 0): exact match, as before. Content must be verified separately (canonical sha256 in the manifest).
"""

from __future__ import annotations

import os


def mtime_tolerance_ns() -> int:
    try:
        return max(0, int(os.environ.get("TSBPP_MTIME_TOLERANCE_NS", "0")))
    except ValueError:
        return 0


def mtime_matches(actual_ns: int, expected_ns: int) -> bool:
    if int(actual_ns) == int(expected_ns):
        return True
    tol = mtime_tolerance_ns()
    return tol > 0 and int(actual_ns) % 1000 == 0 and abs(int(actual_ns) - int(expected_ns)) < tol
