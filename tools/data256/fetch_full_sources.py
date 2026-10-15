#!/usr/bin/env python3
"""data256 stage 2: fetch the full 50-demo source HDF5 of every R1 training task of a suite from the Hugging Face Hub
(the canonical/ files keep only the 25 R1 demos; the original staging files were deleted). Each file is downloaded at
the exact revision recorded in its canonical manifest and verified against the manifest's source_sha256.

Output: <out>/<repo-relative path> (e.g. .../source_fulldata50/libero_gen_goal_chain_hdf5/demonstration_data/<view>/<file>)
and <out>/fetch_status.json {path: {ok, sha256, bytes, seconds, error}}. Re-running skips verified files.
usage: fetch_full_sources.py --suite chain --out DIR [--workers 6]       (HF_ENDPOINT=https://hf-mirror.com on volc)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

RUNS = {"chain": "bpp_r1_chain311_7epochs_seed0_20261001", "combination": "bpp_r1_combination164_13epochs_seed0_20261001"}
REPOS = {"chain": "austinpatel/libero_gen_goal_chain_hdf5", "combination": "austinpatel/libero_gen_spatial_combination_hdf5"}
CANON = "/data/guanchenhao/ts_bpp/data/canonical"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=tuple(RUNS), required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--retries", type=int, default=8)
    args = ap.parse_args()
    from huggingface_hub import hf_hub_download
    repo = REPOS[args.suite]
    sel = json.loads(Path(f"/data/guanchenhao/ts_bpp/runs/{RUNS[args.suite]}/selection.json").read_text())
    todo = []
    for mp in sel["manifest_paths"]:
        m = json.loads(Path(mp).read_text())
        canon = Path(m.get("canonical_path") or m["canonical"]["path"])
        rel = str(canon.relative_to(Path(CANON) / repo.split("/")[1]))
        todo.append(dict(rel=rel, revision=m["source"]["revision"], sha=m["source_sha256"]))
    status_p = args.out / "fetch_status.json"
    status = json.loads(status_p.read_text()) if status_p.exists() else {}
    lock = threading.Lock()
    todo = [t for t in todo if not status.get(t["rel"], {}).get("ok")]
    print(json.dumps(dict(suite=args.suite, files_todo=len(todo), already_ok=sum(1 for v in status.values() if v.get("ok")))), flush=True)

    def one(t):
        t0 = time.time()
        err = None
        local = args.out / t["rel"]
        if local.exists() and sha256(local) == t["sha"]:   # already there (earlier / interrupted run): verify only
            return t["rel"], dict(ok=True, sha256=t["sha"], expected=t["sha"], bytes=local.stat().st_size,
                                  seconds=round(time.time() - t0, 1), revision=t["revision"], attempts=0)
        for attempt in range(1, args.retries + 1):    # the mirror drops connections; hf_hub_download resumes
            try:
                p = Path(hf_hub_download(repo, t["rel"], repo_type="dataset", revision=t["revision"],
                                         local_dir=args.out))
                got = sha256(p)
                ok = got == t["sha"]
                if not ok:
                    p.unlink()
                    err = f"sha256 mismatch {got}"
                    continue
                return t["rel"], dict(ok=True, sha256=got, expected=t["sha"], bytes=p.stat().st_size,
                                      seconds=round(time.time() - t0, 1), revision=t["revision"], attempts=attempt)
            except Exception as exc:
                err = f"{type(exc).__name__}: {exc}"[:500]
                time.sleep(10 * attempt)
        return t["rel"], dict(ok=False, error=err, seconds=round(time.time() - t0, 1), attempts=args.retries)

    done = 0
    with ThreadPoolExecutor(args.workers) as ex:
        for fut in as_completed([ex.submit(one, t) for t in todo]):
            rel, st = fut.result()
            done += 1
            with lock:
                status[rel] = st
                status_p.write_text(json.dumps(status, indent=1))
            print(json.dumps(dict(done=done, of=len(todo), rel=rel[-70:], ok=st["ok"], s=st["seconds"],
                                  err=st.get("error"))), flush=True)
    bad = [k for k, v in status.items() if not v.get("ok")]
    print(json.dumps(dict(FETCH_DONE=True, ok=sum(1 for v in status.values() if v.get("ok")), failed=len(bad))), flush=True)


if __name__ == "__main__":
    main()
