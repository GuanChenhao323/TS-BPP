import json

for n in ("R1final", "BPP2ep"):
    d = json.load(open(f"/data/guanchenhao/ts_bpp/k7/p1d/pe_{n}.json"))
    print("==", n, "mean true", round(d["mean_loss"]["true"], 4))
    full = d["delta"]["full_swap"]["late_low_t"]["delta"]
    for c, g in d["delta"].items():
        ll, el = g["late_low_t"], g["early_low_t"]
        print(f"  {c:22s} late_low {100 * ll['delta']:8.1f}% [{100 * ll['lo']:.1f},{100 * ll['hi']:.1f}]"
              f"  frac_of_full {ll['delta'] / full:6.2f}   early_low {100 * el['delta']:7.1f}%  all {100 * g['all']['delta']:7.1f}%")
