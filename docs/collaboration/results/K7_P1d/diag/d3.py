"""D3 (K7 Phase 1d): mean true loss per (phase x diffusion-noise) cell from the P1c P-a npz files (per-sample, same batches
and fixed noise for every model). Velocity-shortcut test: S2 <= 1.05 x BPP@2ep on late&low-t = fits without the goal."""
import json
import sys

import numpy as np

P = "/data/guanchenhao/ts_bpp/k7/p1c/"
res = {}
for n, f in (("BPP@2ep", "pa_bppref.npz"), ("S2 v7.3", "pa_S2.npz"), ("S1 v7.3", "pa_S1.npz")):
    z = np.load(P + f)
    L, ph, ts, b = z["L_true"], z["phase"], z["ts"], z["batch"]
    low, early = ts < 10, ph < 0.4
    cells = {"late&low": (~early) & low, "late&high": (~early) & ~low, "early&low": early & low,
             "early&high": early & ~low, "all": np.ones_like(low)}
    out = {}
    for k, m in cells.items():
        ids = np.unique(b[m])
        sums = np.array([L[m & (b == i)].sum() for i in ids])
        cnts = np.array([(m & (b == i)).sum() for i in ids])
        out[k] = dict(mean=float(L[m].mean()), n=int(m.sum()), sums=sums, cnts=cnts)
    res[n] = out
rng = np.random.default_rng(0)
report = {}
for n, r in res.items():
    report[n] = {k: dict(mean=round(v["mean"], 5), n=v["n"]) for k, v in r.items()}
    print(n, {k: round(v["mean"], 5) for k, v in r.items()}, "n_late_low", r["late&low"]["n"])
base = res["BPP@2ep"]
for n in ("S2 v7.3", "S1 v7.3"):
    rat = {}
    for k in base:
        a, c = res[n][k], base[k]
        est = a["mean"] / c["mean"]
        # same batches for both models (paired): bootstrap over batches
        bs = []
        for _ in range(2000):
            pick = rng.integers(0, len(a["sums"]), len(a["sums"]))
            bs.append((a["sums"][pick].sum() / a["cnts"][pick].sum()) / (c["sums"][pick].sum() / c["cnts"][pick].sum()))
        lo, hi = np.quantile(bs, [0.025, 0.975])
        rat[k] = (round(est, 3), round(float(lo), 3), round(float(hi), 3))
    report[n + " / BPP@2ep"] = rat
    print(n, "ratio to BPP@2ep (95% CI):", rat)
json.dump(report, open(P + "d3_cell_losses.json", "w"), indent=1)
print("saved", P + "d3_cell_losses.json")
