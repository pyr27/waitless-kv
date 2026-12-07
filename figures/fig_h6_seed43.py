import sys, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = sys.argv[1] if len(sys.argv) > 1 else "fig_h6_seed43.png"
lams = [0, 2, 4, 8, 16]
names = {"full": "Full (no eviction)", "h2o": "H2O b128", "random": "Random b128"}
colors = {"full": "#55A868", "h2o": "#4C72B0", "random": "#DD8452"}
nonterm = {42: {"full": [49, 23, 15, 14, 14], "h2o": [79, 44, 32, 28, 29], "random": [81, 58, 51, 47, 49]},
           43: {"full": [60, 25, 17, 13, 14], "h2o": [81, 48, 34, 32, 32], "random": [77, 59, 52, 51, 49]}}
acc = {42: {"full": [45, 54, 47, 51, 51], "h2o": [20, 30, 32, 34, 35], "random": [29, 29, 39, 29, 29]},
       43: {"full": [44, 46, 48, 52, 51], "h2o": [20, 30, 32, 32, 28], "random": [22, 32, 28, 30, 28]}}

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
for ax, data, title, yl in ((axes[0], nonterm, "Non-termination (of 100)", "non-terminated"),
                            (axes[1], acc, "Accuracy (math-verify, of 100)", "correct")):
    ax.axvspan(2.7, 4.3, color="gray", alpha=0.12)
    for m in names:
        ax.plot(range(len(lams)), data[42][m], "o--", color=colors[m], alpha=0.5, label=f"{names[m]}, seed 42")
        ax.plot(range(len(lams)), data[43][m], "s-", color=colors[m], label=f"{names[m]}, seed 43")
    ax.set_xticks(range(len(lams))); ax.set_xticklabels([str(l) for l in lams])
    ax.set_xlabel("penalty strength λ"); ax.set_title(title); ax.set_ylabel(yl)
axes[0].legend(fontsize=7)
fig.suptitle("Seed 43 repeats seed 42: non-termination stops falling at λ=8 (shaded: λ 8–16)", fontsize=11)
fig.tight_layout()
fig.savefig(out, dpi=200)
print("saved:", out)
