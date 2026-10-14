"""Start-up health check of the K7 Phase 1e runs (v7.5 watch list): one line per run."""
import glob
import json
import math
import os
import statistics

rows = []
for R in sorted(glob.glob("/data/guanchenhao/ts_bpp/runs/k7_v75_*")):
    name = os.path.basename(R)
    try:
        prog = json.load(open(R + "/progress.rank0.json"))
    except Exception as e:
        rows.append("%s: no progress file (%s)" % (name, e))
        continue
    path = R + "/ksp7_train_log.rank0.jsonl"
    L = [json.loads(line) for line in open(path)] if os.path.exists(path) else []
    st = [(b["time"] - a["time"]) / (b["step"] - a["step"]) for a, b in zip(L, L[1:]) if b["step"] > a["step"]]
    nonfinite = sum(1 for r in L for v in r.values() if isinstance(v, float) and not math.isfinite(v))

    def pick(k, last=True):
        v = [r[k] for r in L if r.get(k) is not None]
        return (v[-1] if last else v[0]) if v else None

    sm = pick("static_map")
    sm_s = None
    if sm:
        sm_s = "av_mean=%.3f wrist_bot2=%.3f" % (sum(sm[0]) / len(sm[0]), sum(sm[1][-14:]) / 14)
    rows.append("%s: status=%s step=%s err=%s bank(first)=%s bank(last)=%s hard_used=%s bank_mb=%s s_per_step=%s "
                "l_cf=%s s_hard_step=%s conf=%s static[%s] nonfinite=%d peak_alloc_GB=%.1f" % (
                    name, prog.get("status"), prog.get("gradient_steps"), prog.get("error"), pick("bank", False),
                    pick("bank"), pick("hard_used"), pick("bank_mb"), round(statistics.median(st[-50:]), 3) if st else None,
                    pick("l_cf"), pick("s_hard_step"), pick("conf"), sm_s, nonfinite,
                    (prog.get("peak_cuda_allocated_bytes") or 0) / 1e9))
os.makedirs("/data/guanchenhao/ts_bpp/k7/p1e", exist_ok=True)
with open("/data/guanchenhao/ts_bpp/k7/p1e/startup_check.txt", "w") as f:
    f.write("\n".join(rows) + "\n")
print("\n".join(rows))
