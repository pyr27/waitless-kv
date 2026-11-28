import sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

out = sys.argv[1] if len(sys.argv) > 1 else "fig_h3.png"
lams = [0.5, 1, 2, 4, 8]
names = {"full": "Full (no eviction)", "h2o": "H2O b128", "random": "Random b128"}
colors = {"full": "#55A868", "h2o": "#4C72B0", "random": "#DD8452"}
pred = {"full": [18.6, 29.2, 51.9, 79.9, 99.2],
        "h2o": [30.7, 47.1, 73.5, 95.8, 100.0],
        "random": [26.8, 40.6, 66.9, 93.7, 100.0]}
ent = {"full": (17.23, [13.99, 9.28, 4.84, 1.06, 0.07]),
       "h2o": (11.43, [9.27, 6.98, 3.91, 1.10, 0.03]),
       "random": (13.58, [10.24, 7.20, 3.37, 0.74, 0.01])}
post = {"full": {42: (6222, 2306), 43: (11468, 2416)},
        "h2o": {42: (15133, 4142), 43: (14256, 5727)},
        "random": {42: (14668, 1326), 43: (10562, 1188)}}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
for m in names:
    base, ys = ent[m]
    ax1.plot(lams, [100 * (1 - y / base) for y in ys], "o-", color=colors[m], label=names[m])
    ax1.plot(lams, pred[m], "--", color=colors[m], alpha=0.6)
ax1.plot([], [], "k--", alpha=0.6, label="predicted (logit gap < λ)")
ax1.plot([], [], "ko-", label="observed (entries/1k drop)")
ax1.set_xscale("log", base=2); ax1.set_xticks(lams); ax1.set_xticklabels(["0.5", "1", "2", "4", "8"])
ax1.set_ylim(0, 105); ax1.set_xlabel("penalty strength λ"); ax1.set_ylabel("re-reasoning entries removed (%)")
ax1.set_title("Entry reduction: replay prediction vs generation")
ax1.legend(fontsize=8, loc="lower right")

x, w = 0, 0.35
ticks, labels = [], []
for m in names:
    for s in (42, 43):
        l0, l2 = post[m][s]
        ax2.bar(x - w / 2, l0 / 1000, w, color=colors[m], alpha=0.4)
        ax2.bar(x + w / 2, l2 / 1000, w, color=colors[m])
        ax2.text(x - w / 2, l0 / 1000 + 0.2, f"{l0/1000:.1f}", ha="center", fontsize=7)
        ax2.text(x + w / 2, l2 / 1000 + 0.2, f"{l2/1000:.1f}", ha="center", fontsize=7)
        ticks.append(x); labels.append(f"{names[m].split(' (')[0]}\nseed {s}")
        x += 1
ax2.set_xticks(ticks); ax2.set_xticklabels(labels, fontsize=8)
ax2.set_ylabel("chars thought after first correct answer (k, median)")
ax2.set_title("Re-checking after the answer (all p ≤ 0.010)")
ax2.legend(handles=[Patch(color="gray", alpha=0.4, label="λ = 0"), Patch(color="gray", label="λ = 2")], fontsize=8, loc="upper left")
fig.suptitle("Hesitation tokens win by a small logit margin, so a weak penalty removes re-reasoning entries", fontsize=11)
fig.tight_layout()
fig.savefig(out, dpi=200)
print("saved:", out)
