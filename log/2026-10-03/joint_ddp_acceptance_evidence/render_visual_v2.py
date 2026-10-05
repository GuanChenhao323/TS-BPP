from pathlib import Path
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

audit=Path(__file__).resolve().parent
report=json.loads((audit/"results/combined_report.json").read_text())
assert report["status"]=="passed_two_rank_full_model_engineering"
rows=[item["last_step"] for item in report["ranks"]]
figure,axes=plt.subplots(1,3,figsize=(11,3.8))
axes[0].bar(["rank0","rank1"],[r["allocated_bytes"]/2**30 for r in rows])
axes[0].set_ylabel("Allocated peak (GiB)")
axes[1].bar(["rank0","rank1"],[r["seconds"] for r in rows])
axes[1].set_ylabel("Update + exact audit (seconds)")
stages=["gradients","parameters","ema"]
axes[2].bar(stages,[rows[0]["rank_sync"][s]["tensors"] for s in stages])
axes[2].set_ylabel("Exactly equal tensor count")
for ax in axes:
 for bar in ax.patches:
  ax.annotate("%.2f" % bar.get_height() if ax is not axes[2] else str(int(bar.get_height())),
    (bar.get_x()+bar.get_width()/2,bar.get_height()),ha="center",va="bottom",fontsize=9)
 ax.set_ylim(top=ax.get_ylim()[1]*1.08)
figure.suptitle("Full TS model: two-rank NCCL / bf16 / real TRAIN B100 per rank\nUnknown scientific labels; one bounded engineering update",fontsize=11)
figure.tight_layout(rect=(0,0,1,.88))
figure.savefig(audit/"ddp_acceptance_v2.png",dpi=130)
plt.close(figure)
